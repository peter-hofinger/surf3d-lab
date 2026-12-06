"""Headless normal-shaded & error-heatmap rendering and manifest verification tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from surf3d.metrics import SurfaceRepresentation, evaluate_surface_pair
from surf3d.render import (
    BlankRenderError,
    SceneVisualInput,
    render_run_visuals,
    verify_non_blank_image,
    verify_visual_manifest,
)


def _make_cube_mesh() -> SurfaceRepresentation:
    verts = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [2, 6, 7],
            [2, 7, 3],
            [0, 3, 7],
            [0, 7, 4],
            [1, 5, 6],
            [1, 6, 2],
        ],
        dtype=np.int64,
    )
    return SurfaceRepresentation.from_mesh(verts, faces)


def test_render_comparison_panel_and_manifest(tmp_path: Path) -> None:
    gt = _make_cube_mesh()
    assert gt.faces is not None
    raw = SurfaceRepresentation.from_mesh(gt.points * 1.04 + 0.02, gt.faces)
    baseline = SurfaceRepresentation.from_mesh(gt.points * 1.02 + 0.01, gt.faces)
    candidate = SurfaceRepresentation.from_mesh(gt.points * 1.005, gt.faces)

    m_raw = evaluate_surface_pair(raw, gt, n_samples=1500, seed=0)
    m_base = evaluate_surface_pair(baseline, gt, n_samples=1500, seed=0)
    m_cand = evaluate_surface_pair(candidate, gt, n_samples=1500, seed=0)

    scene_in = SceneVisualInput(
        scene_id="cube_01",
        raw=raw,
        baseline=baseline,
        candidate=candidate,
        gt=gt,
        raw_metrics=m_raw,
        baseline_metrics=m_base,
        candidate_metrics=m_cand,
        raw_time_s=0.1,
        baseline_time_s=0.2,
        candidate_time_s=0.2,
    )

    out_dir = tmp_path / "visuals" / "run_vis_01"
    manifest = render_run_visuals(
        run_id="run_vis_01",
        output_dir=out_dir,
        scene_inputs=[scene_in],
        regime_label="test::backbone::k4::surface_mesh",
        panel_size=(160, 120),
    )

    assert len(manifest.render_files) == 1
    png_path = out_dir / manifest.render_files[0]
    assert png_path.is_file()
    assert (out_dir / "manifest.json").is_file()

    with Image.open(png_path) as img:
        w, h = img.size
        arr = np.asarray(img.convert("RGB"), dtype=np.float64)
    assert w > 640 and h > 480
    assert float(np.std(arr)) > 10.0

    ok, reasons = verify_visual_manifest(manifest)
    assert ok, f"Unexpected visual verification failure: {reasons}"

    # Tampering with the PNG must fail SHA-256 verification.
    png_path.write_bytes(b"corrupted-png-bytes")
    ok_tampered, reasons_tampered = verify_visual_manifest(manifest)
    assert not ok_tampered
    assert any("SHA-256 mismatch" in r for r in reasons_tampered)


def test_verify_non_blank_image_rejects_uniform_image(tmp_path: Path) -> None:
    blank_path = tmp_path / "blank.png"
    Image.new("RGB", (64, 64), (30, 30, 30)).save(blank_path, format="PNG")
    with pytest.raises(BlankRenderError):
        verify_non_blank_image(blank_path)
