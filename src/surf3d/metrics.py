"""Fast, deterministic surface-native geometry, alignment, boundary, and CI primitives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from surf3d.schema import AlignmentMode, MetricDirection, NormalSignMode, SurfaceMetrics

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


def _normalize_vectors(vectors: FloatArray, eps: float = 1e-12) -> FloatArray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    out = vectors / safe_norms
    # Fallback to +Z for degenerate zero vectors so normals remain unit length.
    zero_mask = norms[:, 0] <= eps
    if np.any(zero_mask):
        out = out.copy()
        out[zero_mask] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return out


def _as_float_nx3(arr: FloatArray, name: str) -> FloatArray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 2 or out.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {out.shape}")
    if out.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values")
    return out


def _as_int_mx3(arr: IntArray, n_vertices: int) -> IntArray:
    out = np.asarray(arr, dtype=np.int64)
    if out.ndim != 2 or out.shape[1] != 3:
        raise ValueError(f"faces must have shape (M, 3), got {out.shape}")
    if out.shape[0] == 0:
        raise ValueError("faces must not be empty")
    if np.any(out < 0) or np.any(out >= n_vertices):
        raise ValueError("faces contain out-of-range vertex indices")
    return out


def _compute_mesh_normals_and_areas(
    vertices: FloatArray,
    faces: IntArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    double_areas = np.linalg.norm(cross, axis=1)
    face_areas = 0.5 * double_areas
    face_normals = _normalize_vectors(cross)

    vertex_accum = np.zeros_like(vertices, dtype=np.float64)
    weighted_cross = cross
    np.add.at(vertex_accum, faces[:, 0], weighted_cross)
    np.add.at(vertex_accum, faces[:, 1], weighted_cross)
    np.add.at(vertex_accum, faces[:, 2], weighted_cross)
    vertex_normals = _normalize_vectors(vertex_accum)
    return face_normals, vertex_normals, face_areas


@dataclass(frozen=True)
class SurfaceRepresentation:
    """Unified immutable container for a triangle mesh or oriented surfel cloud."""

    kind: str
    points: FloatArray
    normals: FloatArray
    faces: IntArray | None = None
    face_normals: FloatArray | None = None
    face_areas: FloatArray | None = None

    @classmethod
    def from_mesh(
        cls,
        vertices: FloatArray,
        faces: IntArray,
        vertex_normals: FloatArray | None = None,
        face_normals: FloatArray | None = None,
    ) -> SurfaceRepresentation:
        """Construct a validated triangle-mesh SurfaceRepresentation."""
        verts = _as_float_nx3(vertices, "vertices")
        tris = _as_int_mx3(faces, verts.shape[0])
        comp_face_normals, comp_vertex_normals, face_areas = _compute_mesh_normals_and_areas(
            verts, tris
        )
        if np.sum(face_areas) <= 0.0:
            raise ValueError("Mesh has zero total surface area")
        if vertex_normals is not None:
            v_norms = _normalize_vectors(_as_float_nx3(vertex_normals, "vertex_normals"))
            if v_norms.shape[0] != verts.shape[0]:
                raise ValueError("vertex_normals length must match vertices")
        else:
            v_norms = comp_vertex_normals

        if face_normals is not None:
            f_norms = _normalize_vectors(_as_float_nx3(face_normals, "face_normals"))
            if f_norms.shape[0] != tris.shape[0]:
                raise ValueError("face_normals length must match faces")
        else:
            f_norms = comp_face_normals

        return cls(
            kind="mesh",
            points=verts,
            normals=v_norms,
            faces=tris,
            face_normals=f_norms,
            face_areas=face_areas,
        )

    @classmethod
    def from_surfels(
        cls,
        points: FloatArray,
        normals: FloatArray,
    ) -> SurfaceRepresentation:
        """Construct a validated oriented surfel/point-cloud SurfaceRepresentation."""
        pts = _as_float_nx3(points, "points")
        norms = _normalize_vectors(_as_float_nx3(normals, "normals"))
        if pts.shape[0] != norms.shape[0]:
            raise ValueError("points and normals must have identical length")
        return cls(kind="surfel", points=pts, normals=norms)

    @property
    def n_elements(self) -> int:
        """Return face count for meshes or point count for surfels."""
        if self.faces is not None:
            return int(self.faces.shape[0])
        return int(self.points.shape[0])


@dataclass(frozen=True)
class SampledSurface:
    """Deterministically sampled oriented points from a SurfaceRepresentation."""

    points: FloatArray
    normals: FloatArray
    source_indices: IntArray


def sample_surface_deterministic(
    surface: SurfaceRepresentation,
    n_samples: int,
    seed: int = 0,
) -> SampledSurface:
    """Sample oriented points deterministically with area-weighted mesh barycentrics."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be > 0, got {n_samples}")

    rng = np.random.default_rng(seed)

    if surface.kind == "mesh":
        if surface.faces is None or surface.face_areas is None or surface.face_normals is None:
            raise ValueError("Mesh representation is missing faces or face_areas")
        total_area = float(np.sum(surface.face_areas))
        probs = surface.face_areas / total_area
        face_idx = rng.choice(
            surface.faces.shape[0],
            size=n_samples,
            replace=True,
            p=probs,
        ).astype(np.int64)

        r1 = np.sqrt(rng.random(n_samples))
        r2 = rng.random(n_samples)
        w0 = 1.0 - r1
        w1 = r1 * (1.0 - r2)
        w2 = r1 * r2

        tri = surface.faces[face_idx]
        p0 = surface.points[tri[:, 0]]
        p1 = surface.points[tri[:, 1]]
        p2 = surface.points[tri[:, 2]]
        pts = w0[:, None] * p0 + w1[:, None] * p1 + w2[:, None] * p2

        n0 = surface.normals[tri[:, 0]]
        n1 = surface.normals[tri[:, 1]]
        n2 = surface.normals[tri[:, 2]]
        interp_n = w0[:, None] * n0 + w1[:, None] * n1 + w2[:, None] * n2
        # Guard against zero interpolated vertex normals by falling back to face normal.
        interp_len = np.linalg.norm(interp_n, axis=1)
        fallback = interp_len <= 1e-12
        if np.any(fallback):
            interp_n = interp_n.copy()
            interp_n[fallback] = surface.face_normals[face_idx[fallback]]
        norms = _normalize_vectors(interp_n)
        return SampledSurface(points=pts, normals=norms, source_indices=face_idx)

    n_pts = surface.points.shape[0]
    if n_pts == n_samples:
        idx = np.arange(n_pts, dtype=np.int64)
    elif n_pts > n_samples:
        idx = rng.choice(n_pts, size=n_samples, replace=False).astype(np.int64)
        idx.sort()
    else:
        idx = rng.choice(n_pts, size=n_samples, replace=True).astype(np.int64)
    return SampledSurface(
        points=surface.points[idx].copy(),
        normals=surface.normals[idx].copy(),
        source_indices=idx,
    )


@dataclass(frozen=True)
class AlignmentResult:
    """Output of deterministic 3D surface alignment."""

    points: FloatArray
    normals: FloatArray | None
    rotation: FloatArray
    translation: FloatArray
    scale: float
    inlier_rmse: float
    n_iterations: int


def _fit_umeyama_or_rigid(
    src: FloatArray,
    dst: FloatArray,
    with_scale: bool,
) -> tuple[FloatArray, FloatArray, float]:
    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    cov = (dst_c.T @ src_c) / float(src.shape[0])
    u_mat, singular_vals, vt_mat = np.linalg.svd(cov)
    d_sign = np.ones(3, dtype=np.float64)
    if float(np.linalg.det(u_mat) * np.linalg.det(vt_mat)) < 0.0:
        d_sign[2] = -1.0
    rot = u_mat @ np.diag(d_sign) @ vt_mat

    if with_scale:
        src_var = float(np.mean(np.sum(src_c * src_c, axis=1)))
        if src_var <= 1e-12:
            scale = 1.0
        else:
            scale = float(np.sum(singular_vals * d_sign)) / src_var
            if scale <= 1e-9:
                scale = 1.0
    else:
        scale = 1.0

    trans = dst_mean - scale * (rot @ src_mean)
    return rot, trans, scale


def _kdtree_query_1nn(tree: cKDTree, pts: FloatArray) -> tuple[FloatArray, IntArray]:
    raw_dists, raw_idx = tree.query(pts, k=[1], workers=-1)
    dists = np.asarray(raw_dists, dtype=np.float64).reshape(-1)
    idx = np.asarray(raw_idx, dtype=np.int64).reshape(-1)
    return dists, idx


def _kdtree_query_knn(tree: cKDTree, pts: FloatArray, k: int) -> tuple[FloatArray, IntArray]:
    raw_dists, raw_idx = tree.query(pts, k=list(range(1, k + 1)), workers=-1)
    dists = np.asarray(raw_dists, dtype=np.float64).reshape(pts.shape[0], k)
    idx = np.asarray(raw_idx, dtype=np.int64).reshape(pts.shape[0], k)
    return dists, idx


def _pca_core_frame(
    pts: FloatArray,
    filter_gross_outliers: bool = True,
) -> tuple[FloatArray, FloatArray, float]:
    """Compute outlier-resistant centroid, right-handed PCA basis, and RMS radius."""
    if filter_gross_outliers and pts.shape[0] >= 8:
        med = np.median(pts, axis=0)
        d = np.linalg.norm(pts - med, axis=1)
        med_d = float(np.median(d))
        if med_d > 1e-9:
            keep = d <= 2.5 * med_d
            core = pts[keep] if int(np.sum(keep)) >= 6 else pts
        else:
            core = pts
    else:
        core = pts
    center = np.mean(core, axis=0)
    centered = core - center
    cov = (centered.T @ centered) / float(core.shape[0])
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    basis = evecs[:, order]
    if float(np.linalg.det(basis)) < 0.0:
        basis[:, 2] *= -1.0
    rms_rad = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    return center, basis, rms_rad


def resolve_alignment(
    pred_points: FloatArray,
    gt_points: FloatArray,
    pred_normals: FloatArray | None = None,
    mode: AlignmentMode = "none",
    max_iters: int = 30,
    trim_ratio: float = 0.8,
    tol: float = 1e-6,
) -> AlignmentResult:
    """Deterministically align pred_points (and rotate pred_normals) to gt_points."""
    src = _as_float_nx3(pred_points, "pred_points")
    dst = _as_float_nx3(gt_points, "gt_points")
    norms: FloatArray | None = None
    if pred_normals is not None:
        norms = _normalize_vectors(_as_float_nx3(pred_normals, "pred_normals"))
        if norms.shape[0] != src.shape[0]:
            raise ValueError("pred_normals length must match pred_points")

    eye = np.eye(3, dtype=np.float64)
    zero_t = np.zeros(3, dtype=np.float64)

    if mode == "none":
        tree = cKDTree(dst)
        dists, _ = _kdtree_query_1nn(tree, src)
        rmse = float(np.sqrt(np.mean(np.square(dists))))
        return AlignmentResult(
            points=src.copy(),
            normals=None if norms is None else norms.copy(),
            rotation=eye,
            translation=zero_t,
            scale=1.0,
            inlier_rmse=rmse,
            n_iterations=0,
        )

    if mode == "sim3_umeyama":
        if src.shape[0] != dst.shape[0]:
            raise ValueError("sim3_umeyama requires equal-length paired point arrays")
        rot, trans, scale = _fit_umeyama_or_rigid(src, dst, with_scale=True)
        aligned = scale * (src @ rot.T) + trans
        aligned_norms = None if norms is None else _normalize_vectors(norms @ rot.T)
        rmse = float(np.sqrt(np.mean(np.sum(np.square(aligned - dst), axis=1))))
        return AlignmentResult(
            points=aligned,
            normals=aligned_norms,
            rotation=rot,
            translation=trans,
            scale=scale,
            inlier_rmse=rmse,
            n_iterations=1,
        )

    if not (0.1 <= trim_ratio <= 1.0):
        raise ValueError(f"trim_ratio must be in [0.1, 1.0], got {trim_ratio}")

    with_scale = mode == "sim3_trimmed_icp"
    effective_trim = trim_ratio if mode == "sim3_trimmed_icp" else 1.0

    # Deterministic multi-start PCA + outlier-filtered initialization across proper rotations.
    src_c, src_e, src_r = _pca_core_frame(src, filter_gross_outliers=with_scale)
    dst_c, dst_e, dst_r = _pca_core_frame(dst, filter_gross_outliers=with_scale)
    init_scale = (dst_r / max(src_r, 1e-9)) if (with_scale and src_r > 1e-9) else 1.0

    signs = (
        np.diag(np.array([1.0, 1.0, 1.0], dtype=np.float64)),
        np.diag(np.array([1.0, -1.0, -1.0], dtype=np.float64)),
        np.diag(np.array([-1.0, 1.0, -1.0], dtype=np.float64)),
        np.diag(np.array([-1.0, -1.0, 1.0], dtype=np.float64)),
    )
    init_rots: list[FloatArray] = [eye.copy()] + [dst_e @ s_mat @ src_e.T for s_mat in signs]

    dst_tree = cKDTree(dst)
    max_coarse_pts = 1500
    if src.shape[0] > max_coarse_pts:
        step_c = max(1, src.shape[0] // max_coarse_pts)
        src_coarse = src[::step_c][:max_coarse_pts]
    else:
        src_coarse = src

    best_score = float("inf")
    cur_rot = eye.copy()
    cur_scale = init_scale
    cur_trans = dst_c - init_scale * src_c
    n_keep_coarse = (
        max(4, int(np.floor(effective_trim * src_coarse.shape[0])))
        if effective_trim < 1.0
        else src_coarse.shape[0]
    )

    for r0 in init_rots:
        t0 = dst_c - init_scale * (r0 @ src_c)
        cr = r0.copy()
        ct = t0.copy()
        cs = init_scale
        for ci in range(8):
            tr = cs * (src_coarse @ cr.T) + ct
            c_dists, c_idx = _kdtree_query_1nn(dst_tree, tr)
            if effective_trim < 1.0:
                c_order = np.argsort(c_dists, kind="mergesort")[:n_keep_coarse]
                c_src = src_coarse[c_order]
                c_dst = dst[c_idx[c_order]]
            else:
                c_src = src_coarse
                c_dst = dst[c_idx]
            if with_scale and ci >= 3:
                cr, ct, cs = _fit_umeyama_or_rigid(c_src, c_dst, with_scale=True)
            else:
                cr, ct, _ = _fit_umeyama_or_rigid(cs * c_src, c_dst, with_scale=False)

        tr_eval = cs * (src_coarse @ cr.T) + ct
        eval_dists, _ = _kdtree_query_1nn(dst_tree, tr_eval)
        if effective_trim < 1.0:
            kept_c = np.partition(eval_dists, n_keep_coarse - 1)[:n_keep_coarse]
            score = float(np.sqrt(np.mean(np.square(kept_c))))
        else:
            score = float(np.sqrt(np.mean(np.square(eval_dists))))
        if score < best_score:
            best_score = score
            cur_rot, cur_trans, cur_scale = cr, ct, cs

    # Subsample deterministically during ICP refinement if dense, then apply exact transform.
    max_icp_pts = 8000
    if src.shape[0] > max_icp_pts:
        step = max(1, src.shape[0] // max_icp_pts)
        src_sub = src[::step][:max_icp_pts]
    else:
        src_sub = src

    prev_rmse = float("inf")
    iters_done = 0

    for it in range(1, max_iters + 1):
        iters_done = it
        transformed = cur_scale * (src_sub @ cur_rot.T) + cur_trans
        dists, nn_idx = _kdtree_query_1nn(dst_tree, transformed)
        if effective_trim < 1.0:
            n_keep = max(4, int(np.floor(effective_trim * src_sub.shape[0])))
            order = np.argsort(dists, kind="mergesort")[:n_keep]
            src_matched = src_sub[order]
            dst_matched = dst[nn_idx[order]]
            inlier_dists = dists[order]
        else:
            src_matched = src_sub
            dst_matched = dst[nn_idx]
            inlier_dists = dists

        rmse = float(np.sqrt(np.mean(np.square(inlier_dists))))
        cur_rot, cur_trans, cur_scale = _fit_umeyama_or_rigid(
            src_matched, dst_matched, with_scale=with_scale
        )
        if it > 2 and abs(prev_rmse - rmse) <= tol:
            prev_rmse = rmse
            break
        prev_rmse = rmse

    final_pts = cur_scale * (src @ cur_rot.T) + cur_trans
    final_norms = None if norms is None else _normalize_vectors(norms @ cur_rot.T)
    final_dists, _ = _kdtree_query_1nn(dst_tree, final_pts)
    if effective_trim < 1.0:
        n_keep_full = max(4, int(np.floor(effective_trim * final_pts.shape[0])))
        kept = np.partition(final_dists, n_keep_full - 1)[:n_keep_full]
        final_rmse = float(np.sqrt(np.mean(np.square(kept))))
    else:
        final_rmse = float(np.sqrt(np.mean(np.square(final_dists))))

    return AlignmentResult(
        points=final_pts,
        normals=final_norms,
        rotation=cur_rot,
        translation=cur_trans,
        scale=float(cur_scale),
        inlier_rmse=final_rmse,
        n_iterations=iters_done,
    )


def detect_gt_boundary_mask(
    gt_points: FloatArray,
    gt_normals: FloatArray,
    k: int = 20,
    normal_discontinuity_deg: float = 25.0,
    curvature_quantile: float = 0.92,
    max_gap_deg: float = 145.0,
) -> BoolArray:
    """Deterministically flag crease, occlusion-edge, and high-curvature GT surface points."""
    pts = _as_float_nx3(gt_points, "gt_points")
    norms = _normalize_vectors(_as_float_nx3(gt_normals, "gt_normals"))
    if pts.shape[0] != norms.shape[0]:
        raise ValueError("gt_points and gt_normals must have identical length")
    if pts.shape[0] < 6:
        return np.zeros(pts.shape[0], dtype=np.bool_)

    k_eff = min(max(6, k), pts.shape[0])
    tree = cKDTree(pts)
    dists, nn_idx = _kdtree_query_knn(tree, pts, k_eff)

    # 1. Sharp crease detection via max normal angle in local neighborhood.
    nbr_norms = norms[nn_idx[:, 1:]]
    dots = np.clip(np.sum(nbr_norms * norms[:, None, :], axis=2), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))
    max_angles = np.max(angles_deg, axis=1)
    crease_mask = max_angles >= normal_discontinuity_deg

    # 2. Open-surface / occlusion boundary detection via tangent-plane angular-gap test.
    z_axis = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    x_axis = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    use_z = np.abs(norms[:, 2:3]) < 0.9
    ref = np.where(use_z, z_axis, x_axis)
    t1 = _normalize_vectors(np.cross(norms, ref))
    t2 = np.cross(norms, t1)

    rel = pts[nn_idx[:, 1:]] - pts[:, None, :]
    proj_normal = np.sum(rel * norms[:, None, :], axis=2)
    u_coord = np.sum(rel * t1[:, None, :], axis=2)
    v_coord = np.sum(rel * t2[:, None, :], axis=2)
    azim = np.sort(np.arctan2(v_coord, u_coord), axis=1)
    interior_gaps = np.diff(azim, axis=1)
    wrap_gap = (azim[:, 0] + 2.0 * np.pi) - azim[:, -1]
    max_azim_gap_deg = np.degrees(np.maximum(np.max(interior_gaps, axis=1), wrap_gap))
    open_edge_mask = max_azim_gap_deg >= max_gap_deg

    # 3. High local surface variation (height above tangent plane relative to neighborhood scale).
    mean_nbr_dist = np.maximum(np.mean(dists[:, 1:], axis=1), 1e-9)
    tangent_variation = np.sqrt(np.mean(np.square(proj_normal), axis=1)) / mean_nbr_dist
    high_var_thresh = max(0.18, float(np.quantile(tangent_variation, curvature_quantile)))
    curvature_mask = tangent_variation >= high_var_thresh

    combined: BoolArray = np.asarray(crease_mask | open_edge_mask | curvature_mask, dtype=np.bool_)
    return combined


def _compute_normal_angles_deg(
    src_normals: FloatArray,
    dst_normals: FloatArray,
    sign_mode: NormalSignMode,
) -> FloatArray:
    dots = np.sum(src_normals * dst_normals, axis=1)
    if sign_mode == "unsigned":
        dots = np.abs(dots)
    clipped = np.clip(dots, -1.0, 1.0)
    return np.degrees(np.arccos(clipped)).astype(np.float64)


def _f_score_at_tau(acc_dists: FloatArray, comp_dists: FloatArray, tau: float) -> float:
    precision = float(np.mean(acc_dists <= tau))
    recall = float(np.mean(comp_dists <= tau))
    denom = precision + recall
    if denom <= 1e-12:
        return 0.0
    return 2.0 * precision * recall / denom


def evaluate_surface_pair(
    pred: SurfaceRepresentation,
    gt: SurfaceRepresentation,
    taus: tuple[float, ...] = (0.005, 0.01, 0.02),
    boundary_mask: BoolArray | None = None,
    alignment_mode: AlignmentMode = "none",
    n_samples: int = 50_000,
    seed: int = 0,
    normal_sign_mode: NormalSignMode = "oriented",
    normalize_taus_by_extent: bool = True,
    boundary_tau: float | None = None,
) -> SurfaceMetrics:
    """Evaluate predicted vs. GT surface accuracy, completeness, F-scores, normals, and edges."""
    if not taus:
        raise ValueError("taus must not be empty")
    for t in taus:
        if t <= 0.0:
            raise ValueError(f"All tau thresholds must be > 0.0, got {t}")

    pred_sampled = sample_surface_deterministic(pred, n_samples=n_samples, seed=seed)
    gt_sampled = sample_surface_deterministic(gt, n_samples=n_samples, seed=seed + 1)

    gt_min = np.min(gt_sampled.points, axis=0)
    gt_max = np.max(gt_sampled.points, axis=0)
    scene_extent = max(float(np.linalg.norm(gt_max - gt_min)), 1e-9)

    aligned = resolve_alignment(
        pred_points=pred_sampled.points,
        gt_points=gt_sampled.points,
        pred_normals=pred_sampled.normals,
        mode=alignment_mode,
    )
    pred_pts = aligned.points
    pred_norms = aligned.normals if aligned.normals is not None else pred_sampled.normals

    gt_pts = gt_sampled.points
    gt_norms = gt_sampled.normals

    gt_tree = cKDTree(gt_pts)
    pred_tree = cKDTree(pred_pts)

    acc_dists, acc_idx = _kdtree_query_1nn(gt_tree, pred_pts)
    comp_dists, comp_idx = _kdtree_query_1nn(pred_tree, gt_pts)

    acc_mean = float(np.mean(acc_dists))
    acc_median = float(np.median(acc_dists))
    comp_mean = float(np.mean(comp_dists))
    comp_median = float(np.median(comp_dists))
    chamfer_l1 = 0.5 * (acc_mean + comp_mean)

    tau_scale = scene_extent if normalize_taus_by_extent else 1.0
    f_score_map: dict[str, float] = {}
    for tau in taus:
        eff_tau = tau * tau_scale
        f_score_map[f"tau_{tau:g}"] = _f_score_at_tau(acc_dists, comp_dists, eff_tau)

    angles_p2g = _compute_normal_angles_deg(pred_norms, gt_norms[acc_idx], normal_sign_mode)
    angles_g2p = _compute_normal_angles_deg(gt_norms, pred_norms[comp_idx], normal_sign_mode)
    all_angles = np.concatenate([angles_p2g, angles_g2p])

    normal_mean = float(np.mean(all_angles))
    normal_median = float(np.median(all_angles))
    normal_11_25 = float(np.mean(all_angles <= 11.25) * 100.0)
    normal_22_5 = float(np.mean(all_angles <= 22.5) * 100.0)

    if boundary_mask is not None:
        if boundary_mask.shape[0] != gt_pts.shape[0]:
            raise ValueError(
                f"boundary_mask length ({boundary_mask.shape[0]}) must match "
                f"sampled GT length ({gt_pts.shape[0]})"
            )
        b_mask = np.asarray(boundary_mask, dtype=np.bool_)
    else:
        b_mask = detect_gt_boundary_mask(gt_pts, gt_norms)

    eff_bnd_tau = (
        boundary_tau * tau_scale
        if boundary_tau is not None
        else taus[min(1, len(taus) - 1)] * tau_scale
    )

    if np.any(b_mask):
        b_comp_dists = comp_dists[b_mask]
        # Predicted points whose nearest GT neighbor lies on the GT boundary zone.
        p_on_bnd = b_mask[acc_idx]
        if np.any(p_on_bnd):
            b_acc_dists = acc_dists[p_on_bnd]
            bnd_acc_mean = float(np.mean(b_acc_dists))
            bnd_f_score = _f_score_at_tau(b_acc_dists, b_comp_dists, eff_bnd_tau)
        else:
            bnd_acc_mean = float(np.mean(b_comp_dists))
            bnd_f_score = 0.0
    else:
        bnd_acc_mean = acc_mean
        bnd_f_score = _f_score_at_tau(acc_dists, comp_dists, eff_bnd_tau)

    return SurfaceMetrics(
        accuracy_mean=acc_mean,
        accuracy_median=acc_median,
        completeness_mean=comp_mean,
        completeness_median=comp_median,
        chamfer_l1=chamfer_l1,
        f_score=f_score_map,
        normal_angle_mean_deg=normal_mean,
        normal_angle_median_deg=normal_median,
        normal_within_11_25_pct=normal_11_25,
        normal_within_22_5_pct=normal_22_5,
        boundary_accuracy_mean=bnd_acc_mean,
        boundary_f_score=bnd_f_score,
        scene_extent=scene_extent,
        n_pred_elements=pred.n_elements,
        n_gt_elements=gt.n_elements,
        normal_sign_mode=normal_sign_mode,
    )


@dataclass(frozen=True)
class BootstrapResult:
    """Deterministic paired bootstrap summary across scenes."""

    mean_diff: float
    ci_low: float
    ci_high: float
    win_rate: float
    n_scenes: int


def paired_bootstrap_ci(
    values_a: FloatArray | tuple[float, ...] | list[float],
    values_b: FloatArray | tuple[float, ...] | list[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    direction: MetricDirection = "lower_is_better",
) -> BootstrapResult:
    """Compute paired bootstrap CI of (values_a - values_b) and scene win rate of A over B."""
    arr_a = np.asarray(values_a, dtype=np.float64)
    arr_b = np.asarray(values_b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or arr_a.shape[0] != arr_b.shape[0]:
        raise ValueError("values_a and values_b must be 1D arrays of equal length")
    n_scenes = int(arr_a.shape[0])
    if n_scenes == 0:
        raise ValueError("values_a and values_b must not be empty")
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    diffs = arr_a - arr_b
    mean_diff = float(np.mean(diffs))

    if direction == "lower_is_better":
        win_rate = float(np.mean(arr_a < arr_b))
    else:
        win_rate = float(np.mean(arr_a > arr_b))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_scenes, size=(n_boot, n_scenes))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return BootstrapResult(
        mean_diff=mean_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        win_rate=win_rate,
        n_scenes=n_scenes,
    )


def aggregate_surface_metrics(per_scene: dict[str, SurfaceMetrics]) -> SurfaceMetrics:
    """Deterministically average per-scene SurfaceMetrics into an aggregate record."""
    if not per_scene:
        raise ValueError("per_scene must not be empty")
    ordered = [per_scene[sid] for sid in sorted(per_scene.keys())]
    n = float(len(ordered))
    tau_keys = list(ordered[0].f_score.keys())
    agg_f_score: dict[str, float] = {}
    for key in tau_keys:
        agg_f_score[key] = sum(m.f_score[key] for m in ordered) / n

    return SurfaceMetrics(
        accuracy_mean=sum(m.accuracy_mean for m in ordered) / n,
        accuracy_median=sum(m.accuracy_median for m in ordered) / n,
        completeness_mean=sum(m.completeness_mean for m in ordered) / n,
        completeness_median=sum(m.completeness_median for m in ordered) / n,
        chamfer_l1=sum(m.chamfer_l1 for m in ordered) / n,
        f_score=agg_f_score,
        normal_angle_mean_deg=sum(m.normal_angle_mean_deg for m in ordered) / n,
        normal_angle_median_deg=sum(m.normal_angle_median_deg for m in ordered) / n,
        normal_within_11_25_pct=sum(m.normal_within_11_25_pct for m in ordered) / n,
        normal_within_22_5_pct=sum(m.normal_within_22_5_pct for m in ordered) / n,
        boundary_accuracy_mean=sum(m.boundary_accuracy_mean for m in ordered) / n,
        boundary_f_score=sum(m.boundary_f_score for m in ordered) / n,
        scene_extent=sum(m.scene_extent for m in ordered) / n,
        n_pred_elements=round(sum(m.n_pred_elements for m in ordered) / n),
        n_gt_elements=round(sum(m.n_gt_elements for m in ordered) / n),
        normal_sign_mode=ordered[0].normal_sign_mode,
    )
