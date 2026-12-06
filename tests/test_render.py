"""Headless normal-shaded & error-heatmap rendering and manifest verification tests."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from surf3d.metrics import SurfaceRepresentation, evaluate_surface_pair
from surf3d.render import (
    BlankRenderError,
    CameraSpec,
    SceneVisualInput,
    render_comparison_panel,
    render_run_visuals,
    render_surface_view,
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


def test_surfel_zbuffer_near_occludes_far() -> None:
    cam = CameraSpec("t", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), 60.0, 64, 64)
    focal = 0.5 * float(cam.height) / float(np.tan(np.radians(cam.fov_deg) * 0.5))
    # Near point at center (32, 32) with high error (t=1.0 -> red [180, 18, 38]);
    # Far point shifted 1px left/up at z=5.0 with zero error (t=0.0 -> dark [48, 18, 59]).
    pts = np.array(
        [
            [0.0, 0.0, 1.0],
            [-5.0 / focal, 5.0 / focal, 5.0],
        ],
        dtype=np.float64,
    )
    norms = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float64), (2, 1))
    surf = SurfaceRepresentation.from_surfels(pts, norms)
    img = render_surface_view(
        surf,
        cam,
        mode="error",
        point_errors=np.array([0.05, 0.0], dtype=np.float64),
        error_vmax=0.05,
    )
    # Near point's Turbo red channel (180) must occlude far point's dark purple (48).
    assert int(img[32, 32, 0]) > 150


def test_outlier_proof_focus_and_multi_scene_camera_hash(tmp_path: Path) -> None:
    gt = _make_cube_mesh()
    xs = np.linspace(-0.5, 0.5, 20, dtype=np.float64)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    norms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (pts.shape[0], 1))
    # Inject a single extreme outlier far outside scene bounds.
    pts_outlier = np.vstack([pts, np.array([[50.0, 50.0, 50.0]], dtype=np.float64)])
    norms_outlier = np.vstack([norms, np.array([[0.0, 0.0, 1.0]], dtype=np.float64)])
    raw_surf = SurfaceRepresentation.from_surfels(pts_outlier, norms_outlier)
    gt_surf = SurfaceRepresentation.from_surfels(pts, norms)
    m_raw = evaluate_surface_pair(raw_surf, gt_surf, n_samples=400, seed=0)
    m_gt = evaluate_surface_pair(gt_surf, gt_surf, n_samples=400, seed=0)
    cams = render_comparison_panel(
        SceneVisualInput(
            "outlier", raw_surf, gt_surf, gt_surf, gt_surf, m_raw, m_gt, m_gt, 0.1, 0.1, 0.1
        ),
        tmp_path / "outlier.png",
        "reg",
        panel_size=(120, 90),
    )
    focus = np.array(cams[2].target, dtype=np.float64)
    assert float(np.linalg.norm(focus)) < 2.0

    assert gt.faces is not None
    m = evaluate_surface_pair(gt, gt, n_samples=1000, seed=0)
    s1 = SceneVisualInput("a", gt, gt, gt, gt, m, m, m, 0.1, 0.1, 0.1)
    s2a = SceneVisualInput("b", gt, gt, gt, gt, m, m, m, 0.1, 0.1, 0.1)
    gt_big = SurfaceRepresentation.from_mesh(gt.points * 3.0, gt.faces)
    s2b = SceneVisualInput("b", gt_big, gt_big, gt_big, gt_big, m, m, m, 0.1, 0.1, 0.1)

    man1 = render_run_visuals("r1", tmp_path / "r1", [s1, s2a], "reg", panel_size=(120, 90))
    man2 = render_run_visuals("r2", tmp_path / "r2", [s1, s2b], "reg", panel_size=(120, 90))
    assert man1.camera_spec_hash != man2.camera_spec_hash


def test_realistic_scale_render_speed_200k_mesh_and_100k_surfels(tmp_path: Path) -> None:
    n = 317
    xs = np.linspace(-1.5, 1.5, n, dtype=np.float64)
    ys = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    z = 0.25 * np.sin(2.0 * gx) + 0.15 * np.cos(3.0 * gy)
    verts = np.stack([gx.ravel(), gy.ravel(), z.ravel()], axis=1)
    idx = np.arange(n * n, dtype=np.int64).reshape(n, n)
    f1 = np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel()], axis=1)
    f2 = np.stack([idx[:-1, :-1].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], axis=1)
    faces = np.concatenate([f1, f2], axis=0)
    mesh = SurfaceRepresentation.from_mesh(verts, faces)
    m = evaluate_surface_pair(mesh, mesh, n_samples=10_000, seed=0)

    t0 = time.perf_counter()
    man_mesh = render_run_visuals(
        "bench_mesh",
        tmp_path / "bench_mesh",
        [SceneVisualInput("s1", mesh, mesh, mesh, mesh, m, m, m, 0.1, 0.1, 0.1)],
        "bench::mesh",
    )
    mesh_elapsed = time.perf_counter() - t0
    ok_m, _ = verify_visual_manifest(man_mesh)
    assert ok_m
    assert mesh_elapsed < 2.0, f"200k-tri render took {mesh_elapsed:.3f}s"

    rng = np.random.default_rng(1)
    pts_100k = rng.uniform(-1.0, 1.0, size=(100_000, 3))
    norms_100k = rng.normal(size=(100_000, 3))
    norms_100k /= np.linalg.norm(norms_100k, axis=1, keepdims=True)
    surf = SurfaceRepresentation.from_surfels(pts_100k, norms_100k)
    t1 = time.perf_counter()
    man_surf = render_run_visuals(
        "bench_surf",
        tmp_path / "bench_surf",
        [SceneVisualInput("s1", surf, surf, surf, surf, m, m, m, 0.1, 0.1, 0.1)],
        "bench::surfel",
    )
    surf_elapsed = time.perf_counter() - t1
    ok_s, _ = verify_visual_manifest(man_surf)
    assert ok_s
    assert surf_elapsed < 2.0, f"100k-surfel render took {surf_elapsed:.3f}s"
