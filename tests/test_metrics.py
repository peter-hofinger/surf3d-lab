"""Analytic geometry, alignment, boundary detection, CI, and speed tests for metrics.py."""

from __future__ import annotations

import time

import numpy as np
import pytest
from numpy.typing import NDArray

from surf3d.metrics import (
    SurfaceRepresentation,
    detect_gt_boundary_mask,
    evaluate_surface_pair,
    paired_bootstrap_ci,
    resolve_alignment,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _make_dense_plane(
    n_side: int = 80,
    z_offset: float = 0.0,
    normal_tilt_deg: float = 0.0,
) -> SurfaceRepresentation:
    xs = np.linspace(-0.5, 0.5, n_side, dtype=np.float64)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack(
        [gx.ravel(), gy.ravel(), np.full(gx.size, z_offset, dtype=np.float64)],
        axis=1,
    )
    rad = np.radians(normal_tilt_deg)
    n_vec = np.array([np.sin(rad), 0.0, np.cos(rad)], dtype=np.float64)
    norms = np.tile(n_vec[None, :], (pts.shape[0], 1))
    return SurfaceRepresentation.from_surfels(pts, norms)


def _make_step_crease_surface(n_side: int = 80, step_height: float = 0.25) -> SurfaceRepresentation:
    xs = np.linspace(-0.5, 0.5, n_side, dtype=np.float64)
    gx, gy = np.meshgrid(xs, xs)
    x_flat = gx.ravel()
    y_flat = gy.ravel()
    # Folded V-shaped crease along x = 0 with +/- 35 degree slope.
    slope = np.tan(np.radians(35.0)) * (step_height / 0.25)
    z_flat = np.abs(x_flat) * slope
    pts = np.stack([x_flat, y_flat, z_flat], axis=1)
    nx: FloatArray = np.full(x_flat.shape, slope, dtype=np.float64)
    nx[x_flat >= 0.0] = -slope
    raw_n: FloatArray = np.stack([nx, np.zeros_like(nx), np.ones_like(nx)], axis=1)
    raw_n = raw_n / np.linalg.norm(raw_n, axis=1, keepdims=True)
    return SurfaceRepresentation.from_surfels(pts, raw_n)


def test_identical_mesh_and_exact_normal_perturbation() -> None:
    # Simple unit-square quad mesh split into two triangles.
    verts: FloatArray = np.array(
        [
            [-0.5, -0.5, 0.0],
            [0.5, -0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    faces: IntArray = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    mesh = SurfaceRepresentation.from_mesh(verts, faces)

    identical = evaluate_surface_pair(pred=mesh, gt=mesh, n_samples=4000, seed=42)
    assert identical.normal_angle_mean_deg == pytest.approx(0.0, abs=1e-6)
    assert identical.normal_within_11_25_pct == pytest.approx(100.0)
    assert identical.f_score["tau_0.02"] > 0.99

    # Tilt all predicted normals by exactly 15 degrees (between 11.25 and 22.5).
    gt_plane = _make_dense_plane(n_side=60, z_offset=0.0, normal_tilt_deg=0.0)
    pred_tilted = _make_dense_plane(n_side=60, z_offset=0.0, normal_tilt_deg=15.0)
    res = evaluate_surface_pair(pred=pred_tilted, gt=gt_plane, n_samples=3600, seed=0)
    assert res.chamfer_l1 == pytest.approx(0.0, abs=1e-9)
    assert res.normal_angle_mean_deg == pytest.approx(15.0, abs=1e-3)
    assert res.normal_angle_median_deg == pytest.approx(15.0, abs=1e-3)
    assert res.normal_within_11_25_pct == pytest.approx(0.0, abs=1e-6)
    assert res.normal_within_22_5_pct == pytest.approx(100.0, abs=1e-6)


def test_boundary_mask_detects_crease_and_boundary_error_drop() -> None:
    gt_surf = _make_step_crease_surface(n_side=60)
    b_mask = detect_gt_boundary_mask(gt_surf.points, gt_surf.normals)
    assert np.any(b_mask)
    # Points near x = 0 (the sharp crease) must be flagged.
    crease_pts = np.abs(gt_surf.points[:, 0]) < 0.03
    assert float(np.mean(b_mask[crease_pts])) > 0.8

    # Perturb predicted points on the detected boundary mask while keeping interior exact.
    pred_pts = gt_surf.points.copy()
    pred_pts[b_mask, 2] += 0.08
    pred_surf = SurfaceRepresentation.from_surfels(pred_pts, gt_surf.normals)

    clean_m = evaluate_surface_pair(
        pred=gt_surf,
        gt=gt_surf,
        boundary_mask=b_mask,
        n_samples=gt_surf.points.shape[0],
        seed=0,
    )
    distorted_m = evaluate_surface_pair(
        pred=pred_surf,
        gt=gt_surf,
        boundary_mask=b_mask,
        n_samples=gt_surf.points.shape[0],
        seed=0,
    )
    assert distorted_m.boundary_accuracy_mean > clean_m.boundary_accuracy_mean + 0.02
    assert distorted_m.boundary_f_score < clean_m.boundary_f_score - 0.2


def test_alignment_recovers_sim3_and_rotates_normals() -> None:
    # Curved asymmetric 3D surface manifold so rigid/Sim(3) ICP has an unambiguous optimum.
    xs = np.linspace(-1.2, 1.2, 40, dtype=np.float64)
    ys = np.linspace(-0.7, 0.7, 30, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    x_f, y_f = gx.ravel(), gy.ravel()
    z_f = 0.25 * np.sin(2.0 * x_f) + 0.15 * np.cos(3.0 * y_f) + 0.2 * x_f * x_f
    gt_pts = np.stack([x_f, y_f, z_f], axis=1)
    nx_f = -(0.5 * np.cos(2.0 * x_f) + 0.4 * x_f)
    ny_f = 0.45 * np.sin(3.0 * y_f)
    gt_norms = np.stack([nx_f, ny_f, np.ones_like(nx_f)], axis=1)
    gt_norms /= np.linalg.norm(gt_norms, axis=1, keepdims=True)

    # Known proper rotation R around Z by 20 deg, scale s=2.4, translation t=[0.4, -0.3, 0.2].
    theta = np.radians(20.0)
    rot_true = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scale_true = 2.4
    trans_true = np.array([0.4, -0.3, 0.2], dtype=np.float64)

    # Pred is inverse-transformed so alignment must recover GT frame.
    inv_rot = rot_true.T
    pred_pts = ((gt_pts - trans_true) / scale_true) @ inv_rot.T
    pred_norms = gt_norms @ inv_rot.T

    umeyama = resolve_alignment(
        pred_points=pred_pts,
        gt_points=gt_pts,
        pred_normals=pred_norms,
        mode="sim3_umeyama",
    )
    assert umeyama.scale == pytest.approx(scale_true, rel=1e-5)
    assert np.allclose(umeyama.rotation, rot_true, atol=1e-5)
    assert np.allclose(umeyama.points, gt_pts, atol=1e-5)
    assert umeyama.normals is not None
    assert np.allclose(umeyama.normals, gt_norms, atol=1e-5)

    # Rigid ICP with pure rigid transform (scale=1.0).
    pred_rigid_pts = (gt_pts - trans_true) @ inv_rot.T
    rigid_res = resolve_alignment(
        pred_points=pred_rigid_pts,
        gt_points=gt_pts,
        pred_normals=pred_norms,
        mode="rigid_icp",
        max_iters=40,
    )
    assert rigid_res.scale == pytest.approx(1.0)
    assert rigid_res.inlier_rmse < 0.05

    # Trimmed Sim(3) ICP.
    trimmed_res = resolve_alignment(
        pred_points=pred_pts,
        gt_points=gt_pts,
        pred_normals=pred_norms,
        mode="sim3_trimmed_icp",
        max_iters=40,
        trim_ratio=0.85,
    )
    assert trimmed_res.inlier_rmse < 0.05
    assert trimmed_res.scale == pytest.approx(scale_true, rel=0.02)
    assert trimmed_res.normals is not None


def test_paired_bootstrap_ci_determinism_and_direction() -> None:
    cand = [0.010, 0.012, 0.009, 0.011, 0.013, 0.008, 0.010, 0.011]
    ctrl = [0.020, 0.022, 0.019, 0.021, 0.023, 0.018, 0.020, 0.021]

    r1 = paired_bootstrap_ci(cand, ctrl, n_boot=2000, seed=7, direction="lower_is_better")
    r2 = paired_bootstrap_ci(cand, ctrl, n_boot=2000, seed=7, direction="lower_is_better")
    assert r1 == r2
    assert r1.mean_diff == pytest.approx(-0.01, abs=1e-9)
    assert r1.ci_high < 0.0
    assert r1.win_rate == pytest.approx(1.0)


def test_50k_surface_evaluation_speed_benchmark() -> None:
    rng = np.random.default_rng(99)
    gt_pts = rng.uniform(-1.0, 1.0, size=(50_000, 3))
    gt_norms = rng.normal(size=(50_000, 3))
    gt_norms /= np.linalg.norm(gt_norms, axis=1, keepdims=True)
    pred_pts = gt_pts + rng.normal(scale=0.003, size=(50_000, 3))
    pred_norms = gt_norms.copy()

    gt_surf = SurfaceRepresentation.from_surfels(gt_pts, gt_norms)
    pred_surf = SurfaceRepresentation.from_surfels(pred_pts, pred_norms)

    t0 = time.perf_counter()
    res = evaluate_surface_pair(pred=pred_surf, gt=gt_surf, n_samples=50_000, seed=0)
    elapsed_s = time.perf_counter() - t0

    assert res.n_pred_elements == 50_000
    assert res.n_gt_elements == 50_000
    assert elapsed_s < 2.0, f"50k vs 50k evaluation took {elapsed_s:.3f}s (must be < 2.0s)"


def test_umeyama_reflection_rejection_and_planar_recovery() -> None:
    rng = np.random.default_rng(77)
    pts = rng.uniform(-1.0, 1.0, size=(400, 3))
    reflected = pts.copy()
    reflected[:, 0] *= -1.0
    res_ref = resolve_alignment(reflected, pts, mode="sim3_umeyama")
    assert float(np.linalg.det(res_ref.rotation)) == pytest.approx(1.0, abs=1e-6)

    planar = np.column_stack([rng.uniform(-1.0, 1.0, size=(400, 2)), np.zeros(400)])
    planar_target = 2.0 * planar + np.array([1.0, -2.0, 3.0], dtype=np.float64)
    res_planar = resolve_alignment(planar, planar_target, mode="sim3_umeyama")
    assert float(np.linalg.det(res_planar.rotation)) == pytest.approx(1.0, abs=1e-6)
    assert res_planar.scale == pytest.approx(2.0, abs=1e-6)
    assert res_planar.inlier_rmse < 1e-10


def test_sim3_trimmed_icp_large_rotations_and_gross_outliers() -> None:
    rng = np.random.default_rng(11)
    xs = np.linspace(-1.2, 1.2, 35, dtype=np.float64)
    ys = np.linspace(-0.7, 0.7, 25, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    x_f, y_f = gx.ravel(), gy.ravel()
    z_f = 0.25 * np.sin(2.0 * x_f) + 0.15 * np.cos(3.0 * y_f) + 0.2 * x_f * x_f
    gt_pts = np.stack([x_f, y_f, z_f], axis=1)
    nx_f = -(0.5 * np.cos(2.0 * x_f) + 0.4 * x_f)
    ny_f = 0.45 * np.sin(3.0 * y_f)
    gt_norms = np.stack([nx_f, ny_f, np.ones_like(nx_f)], axis=1)
    gt_norms /= np.linalg.norm(gt_norms, axis=1, keepdims=True)

    scale_true = 1.8
    trans_true = np.array([0.5, -0.4, 0.3], dtype=np.float64)

    for deg in (75.0, 140.0):
        th = np.radians(deg)
        rot_true = np.array(
            [
                [np.cos(th), -np.sin(th), 0.0],
                [np.sin(th), np.cos(th), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        pred_pts = ((gt_pts - trans_true) / scale_true) @ rot_true
        pred_norms = gt_norms @ rot_true
        res = resolve_alignment(
            pred_pts, gt_pts, pred_normals=pred_norms, mode="sim3_trimmed_icp", max_iters=40
        )
        assert res.scale == pytest.approx(scale_true, rel=1e-3)
        assert res.inlier_rmse < 1e-3
        assert res.normals is not None
        assert np.allclose(res.normals, gt_norms, atol=1e-2)

    # 75 deg rotation + 15% gross far-away outliers.
    th75 = np.radians(75.0)
    rot75 = np.array(
        [
            [np.cos(th75), -np.sin(th75), 0.0],
            [np.sin(th75), np.cos(th75), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pred_clean = ((gt_pts - trans_true) / scale_true) @ rot75
    n_out = int(0.15 * pred_clean.shape[0])
    outliers = rng.uniform(-5.0, 5.0, size=(n_out, 3))
    pred_with_outliers = np.vstack([pred_clean, outliers])
    res_out = resolve_alignment(
        pred_with_outliers, gt_pts, mode="sim3_trimmed_icp", max_iters=40, trim_ratio=0.80
    )
    assert res_out.scale == pytest.approx(scale_true, rel=0.02)
    assert res_out.inlier_rmse < 0.02


def test_flipped_normals_exposed_in_oriented_mode() -> None:
    gt = _make_dense_plane(n_side=30, z_offset=0.0, normal_tilt_deg=0.0)
    flipped = SurfaceRepresentation.from_surfels(gt.points, -gt.normals)

    oriented = evaluate_surface_pair(
        flipped, gt, n_samples=900, seed=0, normal_sign_mode="oriented"
    )
    unsigned = evaluate_surface_pair(
        flipped, gt, n_samples=900, seed=0, normal_sign_mode="unsigned"
    )
    assert oriented.normal_angle_mean_deg == pytest.approx(180.0, abs=1e-6)
    assert oriented.normal_within_22_5_pct == pytest.approx(0.0)
    assert unsigned.normal_angle_mean_deg == pytest.approx(0.0, abs=1e-6)


def test_boundary_mask_on_closed_sphere_noisy_wall_and_empty_mask() -> None:
    rng = np.random.default_rng(5)
    # Closed smooth unit sphere: should have near-zero boundary false positives.
    u = rng.uniform(0.0, 2.0 * np.pi, size=4000)
    v = np.arccos(rng.uniform(-1.0, 1.0, size=4000))
    sph_pts = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)], axis=1)
    sph_mask = detect_gt_boundary_mask(sph_pts, sph_pts)
    assert float(np.mean(sph_mask)) < 0.02

    # Noisy flat wall: interior < 1% false positives, true perimeter > 95% recall.
    wx, wy = np.meshgrid(np.linspace(-1.0, 1.0, 60), np.linspace(-1.0, 1.0, 60))
    wall_pts = np.stack(
        [wx.ravel(), wy.ravel(), rng.normal(0.0, 0.002, size=wx.size)],
        axis=1,
    )
    wall_norms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (wall_pts.shape[0], 1))
    wall_mask = detect_gt_boundary_mask(wall_pts, wall_norms)
    interior = (np.abs(wall_pts[:, 0]) < 0.88) & (np.abs(wall_pts[:, 1]) < 0.88)
    perimeter = (np.abs(wall_pts[:, 0]) > 0.98) | (np.abs(wall_pts[:, 1]) > 0.98)
    assert float(np.mean(wall_mask[interior])) < 0.01
    assert float(np.mean(wall_mask[perimeter])) > 0.95

    # Explicit empty boundary_mask falls back cleanly without error.
    plane = _make_dense_plane(n_side=20)
    empty_mask = np.zeros(plane.points.shape[0], dtype=np.bool_)
    res = evaluate_surface_pair(
        plane, plane, boundary_mask=empty_mask, n_samples=plane.points.shape[0]
    )
    assert res.boundary_accuracy_mean == pytest.approx(res.accuracy_mean)
    assert res.boundary_f_score == pytest.approx(1.0)


def test_realistic_200k_triangle_mesh_benchmark() -> None:
    n = 317
    xs = np.linspace(-1.5, 1.5, n, dtype=np.float64)
    ys = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    z = 0.25 * np.sin(2.0 * gx) + 0.15 * np.cos(3.0 * gy) + 0.1 * np.abs(gx)
    verts = np.stack([gx.ravel(), gy.ravel(), z.ravel()], axis=1)
    idx = np.arange(n * n, dtype=np.int64).reshape(n, n)
    f1 = np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel()], axis=1)
    f2 = np.stack([idx[:-1, :-1].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], axis=1)
    faces = np.concatenate([f1, f2], axis=0)

    rng = np.random.default_rng(0)
    gt_mesh = SurfaceRepresentation.from_mesh(verts, faces)
    pred_mesh = SurfaceRepresentation.from_mesh(
        verts + rng.normal(scale=0.005, size=verts.shape), faces
    )

    t0 = time.perf_counter()
    res = evaluate_surface_pair(pred_mesh, gt_mesh, n_samples=100_000, seed=0)
    elapsed_s = time.perf_counter() - t0
    assert res.n_gt_elements == faces.shape[0]
    assert elapsed_s < 3.0, f"200k-tri / 100k-sample evaluation took {elapsed_s:.3f}s"
