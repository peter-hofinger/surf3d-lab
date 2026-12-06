"""Deterministic zero-X11 headless normal-shaded and error-heatmap comparison renderer."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from surf3d.metrics import SurfaceRepresentation, sample_surface_deterministic
from surf3d.schema import SurfaceMetrics, VisualArtifactManifest

FloatArray = NDArray[np.float64]
UInt8Array = NDArray[np.uint8]
RenderMode = Literal["normal", "error"]

RENDER_BACKEND_NAME = "numpy_zbuffer_pillow_headless"


class BlankRenderError(ValueError):
    """Raised when a rendered image is blank or uniform."""


@dataclass(frozen=True)
class CameraSpec:
    """Deterministic pinhole camera specification."""

    name: str
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float]
    fov_deg: float
    width: int
    height: int


@dataclass(frozen=True)
class SceneVisualInput:
    """All four surfaces and metrics required to render a comparison plate."""

    scene_id: str
    raw: SurfaceRepresentation
    baseline: SurfaceRepresentation
    candidate: SurfaceRepresentation
    gt: SurfaceRepresentation
    raw_metrics: SurfaceMetrics
    baseline_metrics: SurfaceMetrics
    candidate_metrics: SurfaceMetrics
    raw_time_s: float
    baseline_time_s: float
    candidate_time_s: float


def compute_camera_spec_hash(cameras: tuple[CameraSpec, ...]) -> str:
    """Compute deterministic SHA-256 hash of a tuple of CameraSpecs."""
    payload = [
        {
            "name": c.name,
            "eye": [round(v, 6) for v in c.eye],
            "target": [round(v, 6) for v in c.target],
            "up": [round(v, 6) for v in c.up],
            "fov_deg": round(c.fov_deg, 6),
            "width": c.width,
            "height": c.height,
        }
        for c in cameras
    ]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def canonical_cameras(
    bounds_min: FloatArray,
    bounds_max: FloatArray,
    focus_point: FloatArray,
    width: int = 320,
    height: int = 240,
) -> tuple[CameraSpec, CameraSpec, CameraSpec]:
    """Generate two oblique overview cameras plus one high-error boundary zoom camera."""
    center = 0.5 * (bounds_min + bounds_max)
    diag = max(float(np.linalg.norm(bounds_max - bounds_min)), 1e-3)

    def _cam(name: str, offset: FloatArray, target: FloatArray, fov: float) -> CameraSpec:
        eye = target + offset
        return CameraSpec(
            name=name,
            eye=(float(eye[0]), float(eye[1]), float(eye[2])),
            target=(float(target[0]), float(target[1]), float(target[2])),
            up=(0.0, 1.0, 0.0),
            fov_deg=fov,
            width=width,
            height=height,
        )

    cam1 = _cam(
        "oblique_1",
        np.array([0.85 * diag, 0.55 * diag, 0.95 * diag], dtype=np.float64),
        center,
        48.0,
    )
    cam2 = _cam(
        "oblique_2",
        np.array([-0.90 * diag, 0.65 * diag, -0.75 * diag], dtype=np.float64),
        center,
        48.0,
    )
    cam_zoom = _cam(
        "boundary_zoom",
        np.array([0.28 * diag, 0.22 * diag, 0.34 * diag], dtype=np.float64),
        focus_point,
        40.0,
    )
    return (cam1, cam2, cam_zoom)


def _turbo_colormap(t_norm: FloatArray) -> UInt8Array:
    """Deterministic piecewise-linear Turbo-inspired RGB colormap for t in [0, 1]."""
    anchors_t = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    anchors_rgb = np.array(
        [
            [48.0, 18.0, 59.0],
            [40.0, 145.0, 225.0],
            [112.0, 224.0, 82.0],
            [248.0, 175.0, 35.0],
            [180.0, 18.0, 38.0],
        ],
        dtype=np.float64,
    )
    clamped = np.clip(t_norm, 0.0, 1.0)
    r = np.interp(clamped, anchors_t, anchors_rgb[:, 0])
    g = np.interp(clamped, anchors_t, anchors_rgb[:, 1])
    b = np.interp(clamped, anchors_t, anchors_rgb[:, 2])
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(rgb), 0.0, 255.0).astype(np.uint8)


def _look_at_matrix(camera: CameraSpec) -> tuple[FloatArray, FloatArray, FloatArray]:
    eye = np.array(camera.eye, dtype=np.float64)
    target = np.array(camera.target, dtype=np.float64)
    up_hint = np.array(camera.up, dtype=np.float64)

    forward = target - eye
    f_norm = float(np.linalg.norm(forward))
    forward = np.array([0.0, 0.0, -1.0], dtype=np.float64) if f_norm <= 1e-9 else forward / f_norm

    right = np.cross(forward, up_hint)
    r_norm = float(np.linalg.norm(right))
    if r_norm <= 1e-9:
        fallback_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, fallback_up)
        r_norm = max(float(np.linalg.norm(right)), 1e-9)
    right = right / r_norm
    true_up = np.cross(right, forward)
    # Camera basis: +X right, +Y down in image space, +Z forward (depth).
    cam_rot = np.stack([right, -true_up, forward], axis=0)
    focal = 0.5 * float(camera.height) / np.tan(np.radians(camera.fov_deg) * 0.5)
    intrinsics = np.array([focal, 0.5 * camera.width, 0.5 * camera.height], dtype=np.float64)
    return cam_rot, eye, intrinsics


def _project_points(
    points: FloatArray,
    cam_rot: FloatArray,
    eye: FloatArray,
    intrinsics: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    rel = points - eye[None, :]
    cam_pts = rel @ cam_rot.T
    depth = cam_pts[:, 2]
    safe_z = np.where(depth > 1e-5, depth, 1e-5)
    focal, cx, cy = float(intrinsics[0]), float(intrinsics[1]), float(intrinsics[2])
    u = focal * (cam_pts[:, 0] / safe_z) + cx
    v = focal * (cam_pts[:, 1] / safe_z) + cy
    return u, v, depth


def _compute_normal_rgb(normals: FloatArray, camera: CameraSpec) -> UInt8Array:
    eye = np.array(camera.eye, dtype=np.float64)
    target = np.array(camera.target, dtype=np.float64)
    light_dir = eye - target
    l_norm = float(np.linalg.norm(light_dir))
    light_dir = light_dir / l_norm if l_norm > 1e-9 else np.array([0.0, 1.0, 0.0])

    # Flip backfacing normals only for shading intensity while preserving world normal RGB.
    diffuse = 0.72 + 0.28 * np.abs(np.sum(normals * light_dir[None, :], axis=1))
    base_rgb = 0.5 * (normals + 1.0)
    shaded = np.clip(base_rgb * diffuse[:, None], 0.0, 1.0)
    return np.clip(np.round(shaded * 255.0), 0.0, 255.0).astype(np.uint8)


def _rasterize_triangles(
    vertices: FloatArray,
    faces: NDArray[np.int64],
    face_colors: UInt8Array,
    cam_rot: FloatArray,
    eye: FloatArray,
    intrinsics: FloatArray,
    width: int,
    height: int,
) -> tuple[UInt8Array, FloatArray]:
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    zbuf = np.full((height, width), np.inf, dtype=np.float64)

    u, v, z = _project_points(vertices, cam_rot, eye, intrinsics)
    tri_z = z[faces]
    valid_tri = np.all(tri_z > 1e-4, axis=1)
    if not np.any(valid_tri):
        return canvas, zbuf

    valid_idx = np.flatnonzero(valid_tri)
    u0, u1, u2 = u[faces[valid_idx, 0]], u[faces[valid_idx, 1]], u[faces[valid_idx, 2]]
    v0, v1, v2 = v[faces[valid_idx, 0]], v[faces[valid_idx, 1]], v[faces[valid_idx, 2]]
    z0, z1, z2 = z[faces[valid_idx, 0]], z[faces[valid_idx, 1]], z[faces[valid_idx, 2]]

    area2 = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
    non_deg = np.abs(area2) > 1e-4

    for k in np.flatnonzero(non_deg):
        f_id = int(valid_idx[k])
        ax, ay, az = float(u0[k]), float(v0[k]), float(z0[k])
        bx, by, bz = float(u1[k]), float(v1[k]), float(z1[k])
        cx, cy, cz = float(u2[k]), float(v2[k]), float(z2[k])
        denom = float(area2[k])

        min_x = max(0, int(np.floor(min(ax, bx, cx))))
        max_x = min(width - 1, int(np.ceil(max(ax, bx, cx))))
        min_y = max(0, int(np.floor(min(ay, by, cy))))
        max_y = min(height - 1, int(np.ceil(max(ay, by, cy))))
        if min_x > max_x or min_y > max_y:
            continue

        xs = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :] + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None] + 0.5

        w0 = ((bx - xs) * (cy - ys) - (by - ys) * (cx - xs)) / denom
        w1 = ((cx - xs) * (ay - ys) - (cy - ys) * (ax - xs)) / denom
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        px_z = w0 * az + w1 * bz + w2 * cz
        sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        closer = inside & (px_z < sub_z)
        if np.any(closer):
            sub_z[closer] = px_z[closer]
            sub_img = canvas[min_y : max_y + 1, min_x : max_x + 1]
            sub_img[closer] = face_colors[f_id]

    return canvas, zbuf


def _rasterize_surfels(
    points: FloatArray,
    colors: UInt8Array,
    cam_rot: FloatArray,
    eye: FloatArray,
    intrinsics: FloatArray,
    width: int,
    height: int,
    splat_radius: int = 2,
) -> UInt8Array:
    canvas = np.full((height, width, 3), 24, dtype=np.uint8)
    u, v, z = _project_points(points, cam_rot, eye, intrinsics)
    px = np.rint(u).astype(np.int64)
    py = np.rint(v).astype(np.int64)
    in_view = (z > 1e-4) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
    if not np.any(in_view):
        return canvas

    idx = np.flatnonzero(in_view)
    # Sort far-to-near with mergesort for deterministic painter's order.
    order = idx[np.argsort(-z[idx], kind="mergesort")]
    px_s = px[order]
    py_s = py[order]
    col_s = colors[order]

    for dy in range(-splat_radius, splat_radius + 1):
        for dx in range(-splat_radius, splat_radius + 1):
            if dx * dx + dy * dy > splat_radius * splat_radius + 1:
                continue
            tx = px_s + dx
            ty = py_s + dy
            valid = (tx >= 0) & (tx < width) & (ty >= 0) & (ty < height)
            canvas[ty[valid], tx[valid]] = col_s[valid]
    return canvas


def render_surface_view(
    surface: SurfaceRepresentation,
    camera: CameraSpec,
    mode: RenderMode = "normal",
    point_errors: FloatArray | None = None,
    error_vmax: float = 0.05,
) -> UInt8Array:
    """Render a single deterministic RGB view (H, W, 3) of a mesh or surfel surface."""
    cam_rot, eye, intrinsics = _look_at_matrix(camera)

    if (
        surface.kind == "mesh"
        and surface.faces is not None
        and surface.face_normals is not None
        and surface.faces.shape[0] <= 5000
    ):
        if mode == "normal":
            face_colors = _compute_normal_rgb(surface.face_normals, camera)
        else:
            if point_errors is None or point_errors.shape[0] != surface.points.shape[0]:
                raise ValueError("point_errors matching vertices required for mesh error mode")
            face_err = np.mean(point_errors[surface.faces], axis=1)
            face_colors = _turbo_colormap(face_err / max(error_vmax, 1e-9))
        canvas, _ = _rasterize_triangles(
            vertices=surface.points,
            faces=surface.faces,
            face_colors=face_colors,
            cam_rot=cam_rot,
            eye=eye,
            intrinsics=intrinsics,
            width=camera.width,
            height=camera.height,
        )
        return canvas

    if surface.kind == "mesh":
        sampled = sample_surface_deterministic(surface, n_samples=35_000, seed=0)
        pts = sampled.points
        norms = sampled.normals
        if mode == "error":
            if point_errors is None:
                raise ValueError("point_errors required for error mode")
            if point_errors.shape[0] == surface.points.shape[0] and surface.faces is not None:
                # Approximate vertex error on sampled points via source face mean error.
                face_err = np.mean(point_errors[surface.faces], axis=1)
                errs = face_err[sampled.source_indices]
            elif point_errors.shape[0] == pts.shape[0]:
                errs = point_errors
            else:
                raise ValueError("point_errors length incompatible with surface")
            colors = _turbo_colormap(errs / max(error_vmax, 1e-9))
        else:
            colors = _compute_normal_rgb(norms, camera)
    else:
        pts = surface.points
        norms = surface.normals
        if mode == "error":
            if point_errors is None or point_errors.shape[0] != pts.shape[0]:
                raise ValueError("point_errors matching surfels required for error mode")
            colors = _turbo_colormap(point_errors / max(error_vmax, 1e-9))
        else:
            colors = _compute_normal_rgb(norms, camera)

    return _rasterize_surfels(
        points=pts,
        colors=colors,
        cam_rot=cam_rot,
        eye=eye,
        intrinsics=intrinsics,
        width=camera.width,
        height=camera.height,
    )


def _pointwise_error_and_focus(
    raw: SurfaceRepresentation,
    baseline: SurfaceRepresentation,
    candidate: SurfaceRepresentation,
    gt: SurfaceRepresentation,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    gt_pts = (
        sample_surface_deterministic(gt, n_samples=25_000, seed=7).points
        if gt.kind == "mesh"
        else gt.points
    )
    gt_tree = cKDTree(gt_pts)

    def _surface_errs(surf: SurfaceRepresentation) -> FloatArray:
        pts = (
            surf.points
            if (surf.kind == "surfel" or (surf.faces is not None and surf.faces.shape[0] <= 5000))
            else sample_surface_deterministic(surf, n_samples=35_000, seed=0).points
        )
        dists, _ = gt_tree.query(pts, k=1, workers=-1)
        return np.asarray(dists, dtype=np.float64)

    raw_err = _surface_errs(raw)
    base_err = _surface_errs(baseline)
    cand_err = _surface_errs(candidate)

    raw_pts = (
        raw.points
        if (raw.kind == "surfel" or (raw.faces is not None and raw.faces.shape[0] <= 5000))
        else sample_surface_deterministic(raw, n_samples=35_000, seed=0).points
    )
    focus_idx = int(np.argmax(raw_err))
    focus_pt = raw_pts[focus_idx]
    return raw_err, base_err, cand_err, focus_pt


def _draw_colorbar_panel(width: int, height: int, error_vmax: float) -> Image.Image:
    img = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.text((14, 14), "Error Heatmap Scale (Pred -> GT)", fill=(235, 235, 235), font=font)

    bar_left = 30
    bar_right = width - 30
    bar_top = height // 2 - 18
    bar_bottom = height // 2 + 18
    for x in range(bar_left, bar_right):
        t = float(x - bar_left) / float(max(bar_right - bar_left - 1, 1))
        rgb_arr = _turbo_colormap(np.array([t], dtype=np.float64))[0]
        color = (int(rgb_arr[0]), int(rgb_arr[1]), int(rgb_arr[2]))
        draw.line([(x, bar_top), (x, bar_bottom)], fill=color)
    draw.rectangle([(bar_left, bar_top), (bar_right, bar_bottom)], outline=(200, 200, 200))
    draw.text((bar_left, bar_bottom + 8), "0.0", fill=(220, 220, 220), font=font)
    draw.text(
        (bar_right - 46, bar_bottom + 8),
        f"{error_vmax:.4f}",
        fill=(220, 220, 220),
        font=font,
    )
    return img


def render_comparison_panel(
    scene_input: SceneVisualInput,
    out_path: Path,
    regime_label: str,
    error_vmax: float = 0.05,
    panel_size: tuple[int, int] = (320, 240),
) -> tuple[CameraSpec, ...]:
    """Render a deterministic 4-column x 4-row comparison plate PNG."""
    pw, ph = panel_size
    gt_pts = scene_input.gt.points
    bounds_min = np.min(gt_pts, axis=0)
    bounds_max = np.max(gt_pts, axis=0)

    raw_err, base_err, cand_err, focus_pt = _pointwise_error_and_focus(
        scene_input.raw,
        scene_input.baseline,
        scene_input.candidate,
        scene_input.gt,
    )
    cameras = canonical_cameras(bounds_min, bounds_max, focus_pt, width=pw, height=ph)

    header_h = 44
    row_label_w = 132
    gutter = 6
    total_w = row_label_w + 4 * pw + 5 * gutter
    total_h = header_h + 4 * ph + 5 * gutter

    sheet = Image.new("RGB", (total_w, total_h), (14, 16, 20))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    draw.text(
        (10, 6),
        f"Scene: {scene_input.scene_id} | Regime: {regime_label} | Backend: {RENDER_BACKEND_NAME}",
        fill=(240, 240, 240),
        font=font,
    )

    def _col_summary(name: str, m: SurfaceMetrics, t_s: float) -> str:
        first_f = next(iter(m.f_score.values()))
        return (
            f"{name}\n"
            f"F:{first_f:.3f} N:{m.normal_angle_mean_deg:.1f}d "
            f"B:{m.boundary_accuracy_mean:.4f} {t_s:.2f}s"
        )

    col_labels = [
        _col_summary("Raw Prediction", scene_input.raw_metrics, scene_input.raw_time_s),
        _col_summary(
            "Strongest Baseline",
            scene_input.baseline_metrics,
            scene_input.baseline_time_s,
        ),
        _col_summary("Candidate", scene_input.candidate_metrics, scene_input.candidate_time_s),
        "Ground Truth\n(Reference)",
    ]
    for col_idx, text in enumerate(col_labels):
        x0 = row_label_w + gutter + col_idx * (pw + gutter)
        draw.text((x0 + 4, 20), text, fill=(210, 225, 245), font=font)

    row_names = [
        "Oblique 1\n(Normals)",
        "Oblique 2\n(Normals)",
        "Boundary Zoom\n(Normals)",
        "Error Heatmap\n(Oblique 1)",
    ]
    surfaces = [
        scene_input.raw,
        scene_input.baseline,
        scene_input.candidate,
        scene_input.gt,
    ]
    errs: list[FloatArray | None] = [raw_err, base_err, cand_err, None]

    for row_idx in range(4):
        y0 = header_h + gutter + row_idx * (ph + gutter)
        draw.text((8, y0 + ph // 2 - 12), row_names[row_idx], fill=(220, 220, 220), font=font)
        for col_idx in range(4):
            x0 = row_label_w + gutter + col_idx * (pw + gutter)
            if row_idx < 3:
                arr = render_surface_view(
                    surfaces[col_idx],
                    cameras[row_idx],
                    mode="normal",
                )
                tile = Image.fromarray(arr, mode="RGB")
            else:
                if col_idx < 3:
                    arr = render_surface_view(
                        surfaces[col_idx],
                        cameras[0],
                        mode="error",
                        point_errors=errs[col_idx],
                        error_vmax=error_vmax,
                    )
                    tile = Image.fromarray(arr, mode="RGB")
                else:
                    tile = _draw_colorbar_panel(pw, ph, error_vmax)
            sheet.paste(tile, (x0, y0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=".tmp_", suffix=".png")
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        sheet.save(tmp_path, format="PNG")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    verify_non_blank_image(out_path)
    return cameras


def verify_non_blank_image(image_path: Path, min_std: float = 2.0) -> None:
    """Verify an image file exists, decodes cleanly, and is not blank/uniform."""
    if not image_path.is_file():
        raise BlankRenderError(f"Rendered image missing: {image_path}")
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float64)
    if arr.size == 0:
        raise BlankRenderError(f"Rendered image is empty: {image_path}")
    std_val = float(np.std(arr))
    if std_val < min_std:
        raise BlankRenderError(
            f"Rendered image appears blank/uniform (std={std_val:.3f} < {min_std}): {image_path}"
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def render_run_visuals(
    run_id: str,
    output_dir: Path,
    scene_inputs: list[SceneVisualInput] | tuple[SceneVisualInput, ...],
    regime_label: str,
    error_vmax: float = 0.05,
    panel_size: tuple[int, int] = (320, 240),
) -> VisualArtifactManifest:
    """Render standardized comparison plates for all scenes and write manifest.json."""
    if not scene_inputs:
        raise ValueError("scene_inputs must not be empty")

    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(scene_inputs, key=lambda s: s.scene_id)
    render_files: list[str] = []
    sha_map: dict[str, str] = {}
    first_cam_hash: str | None = None

    for item in ordered:
        filename = f"{item.scene_id}_comparison.png"
        out_png = output_dir / filename
        cams = render_comparison_panel(
            scene_input=item,
            out_path=out_png,
            regime_label=regime_label,
            error_vmax=error_vmax,
            panel_size=panel_size,
        )
        cam_hash = compute_camera_spec_hash(cams)
        if first_cam_hash is None:
            first_cam_hash = cam_hash
        render_files.append(filename)
        sha_map[filename] = _sha256_file(out_png)

    assert first_cam_hash is not None
    manifest = VisualArtifactManifest(
        run_id=run_id,
        output_dir=str(output_dir),
        render_files=tuple(render_files),
        sha256_by_file=sha_map,
        camera_spec_hash=first_cam_hash,
    )
    _atomic_write_json(output_dir / "manifest.json", manifest.model_dump_json(indent=2) + "\n")
    return manifest


def verify_visual_manifest(manifest: VisualArtifactManifest) -> tuple[bool, list[str]]:
    """Verify manifest.json, rendered PNG existence, non-blank pixels, and SHA-256 digests."""
    reasons: list[str] = []
    out_dir = Path(manifest.output_dir)
    manifest_file = out_dir / "manifest.json"
    if not manifest_file.is_file():
        reasons.append(f"Missing manifest.json at {manifest_file}")
    else:
        try:
            loaded = VisualArtifactManifest.model_validate_json(
                manifest_file.read_text(encoding="utf-8")
            )
            if loaded != manifest:
                reasons.append("manifest.json contents do not match ledger VisualArtifactManifest")
        except Exception as exc:
            reasons.append(f"Invalid manifest.json: {exc}")

    for filename in manifest.render_files:
        file_path = out_dir / filename
        if not file_path.is_file():
            reasons.append(f"Missing visual artifact file: {file_path}")
            continue
        actual_sha = _sha256_file(file_path)
        expected_sha = manifest.sha256_by_file[filename]
        if actual_sha != expected_sha:
            reasons.append(
                f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
            )
            continue
        try:
            verify_non_blank_image(file_path)
        except BlankRenderError as exc:
            reasons.append(str(exc))

    return (len(reasons) == 0, reasons)
