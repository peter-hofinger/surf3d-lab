"""Immutable research harness: disk guards, provenance, regime checks, and promotion gates."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from surf3d.metrics import (
    SurfaceRepresentation,
    aggregate_surface_metrics,
    evaluate_surface_pair,
    paired_bootstrap_ci,
)
from surf3d.render import (
    SceneVisualInput,
    render_run_visuals,
    verify_visual_manifest,
)
from surf3d.schema import (
    AlignmentMode,
    BackboneProvenance,
    ComponentProvenance,
    ComputeProfile,
    GateCheckItem,
    HypothesisPreReg,
    LedgerEntry,
    LiteratureEntry,
    NoiseFloorRecord,
    NormalSignMode,
    PromotionGateReport,
    RegimeKey,
    RegimeRegistry,
    RunStatus,
    SplitName,
    SurfaceMetrics,
    VisualArtifactManifest,
)
from surf3d.state import (
    append_ledger_entry,
    noise_floor_storage_key,
    register_noise_floor,
)

DEFAULT_NVME_BUDGET_GB = 150.0
DEFAULT_HDD_BUDGET_GB = 1000.0
DEFAULT_MIN_FREE_GB = 20.0
DEFAULT_EVAL_COMPUTE_CAP = 1.15
DEFAULT_DEV_COMPUTE_MARGIN = 1.08
DEFAULT_FLOOR_SAFETY_FACTOR = 1.25

_GIB_BYTES = float(1024**3)
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


class HarnessError(RuntimeError):
    """Base exception for research harness invariant violations."""


class CacheBudgetExceededError(HarnessError):
    """Raised when disk footprint exceeds budget or free space falls below safety floor."""


class ContaminationError(HarnessError):
    """Raised when eval provenance is unknown or overlaps training datasets/scenes."""


class RegimeMismatchError(HarnessError):
    """Raised when comparing metrics or noise floors across different RegimeKeys."""


class PromotionGateError(HarnessError):
    """Raised when attempting sealed eval promotion without passing the dev gate."""


class VisualArtifactError(HarnessError):
    """Raised when mandatory comparison renders are missing, tampered, or blank."""


class ComputeBudgetExceededError(HarnessError):
    """Raised when an eval run exceeds the allowed compute ratio cap."""


@dataclass(frozen=True)
class DiskHeadroomReport:
    """Measured directory footprint and filesystem free space in GiB."""

    nvme_root: Path
    nvme_used_gb: float
    nvme_free_gb: float
    hdd_root: Path | None
    hdd_used_gb: float | None
    hdd_free_gb: float | None


def _dir_size_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    if root.is_file():
        return root.stat().st_size

    total = 0
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def enforce_disk_headroom(
    nvme_root: Path,
    hdd_root: Path | None = None,
    nvme_budget_gb: float = DEFAULT_NVME_BUDGET_GB,
    hdd_budget_gb: float = DEFAULT_HDD_BUDGET_GB,
    min_free_gb: float = DEFAULT_MIN_FREE_GB,
    require_hdd_mount: bool = False,
) -> DiskHeadroomReport:
    """Enforce NVMe and HDD directory budgets plus minimum filesystem free space."""
    if not nvme_root.exists():
        raise CacheBudgetExceededError(f"NVMe root does not exist: {nvme_root}")

    nvme_used_gb = _dir_size_bytes(nvme_root) / _GIB_BYTES
    nvme_free_gb = shutil.disk_usage(nvme_root).free / _GIB_BYTES

    if nvme_used_gb > nvme_budget_gb:
        raise CacheBudgetExceededError(
            f"NVMe footprint {nvme_used_gb:.2f} GiB exceeds budget {nvme_budget_gb:.2f} GiB "
            f"at {nvme_root}"
        )
    if nvme_free_gb < min_free_gb:
        raise CacheBudgetExceededError(
            f"NVMe free space {nvme_free_gb:.2f} GiB below safety floor {min_free_gb:.2f} GiB "
            f"at {nvme_root}"
        )

    hdd_used_gb: float | None = None
    hdd_free_gb: float | None = None
    if hdd_root is not None:
        if not hdd_root.exists():
            raise CacheBudgetExceededError(f"HDD root does not exist or is unmounted: {hdd_root}")
        if require_hdd_mount and not os.path.ismount(hdd_root):
            raise CacheBudgetExceededError(f"HDD root is not a mounted filesystem: {hdd_root}")
        hdd_used_gb = _dir_size_bytes(hdd_root) / _GIB_BYTES
        hdd_free_gb = shutil.disk_usage(hdd_root).free / _GIB_BYTES
        if hdd_used_gb > hdd_budget_gb:
            raise CacheBudgetExceededError(
                f"HDD footprint {hdd_used_gb:.2f} GiB exceeds budget {hdd_budget_gb:.2f} GiB "
                f"at {hdd_root}"
            )
        if hdd_free_gb < min_free_gb:
            raise CacheBudgetExceededError(
                f"HDD free space {hdd_free_gb:.2f} GiB below safety floor {min_free_gb:.2f} GiB "
                f"at {hdd_root}"
            )

    return DiskHeadroomReport(
        nvme_root=nvme_root,
        nvme_used_gb=nvme_used_gb,
        nvme_free_gb=nvme_free_gb,
        hdd_root=hdd_root,
        hdd_used_gb=hdd_used_gb,
        hdd_free_gb=hdd_free_gb,
    )


def _tokenize_identifier(raw: str) -> list[str]:
    prepped = raw.lower().replace("++", "pp")
    return [tok for tok in _TOKEN_SPLIT_RE.split(prepped) if tok]


def _normalize_identifier(raw: str) -> str:
    return "".join(_tokenize_identifier(raw))


def verify_eval_unseen(
    provenance: BackboneProvenance,
    eval_dataset: str,
    eval_scene_ids: Sequence[str],
) -> None:
    """Fail loudly if any pipeline component has unknown provenance or dataset/scene overlap."""
    if not provenance.components:
        raise ContaminationError("BackboneProvenance has no components; cannot certify eval.")

    eval_tokens = set(_tokenize_identifier(eval_dataset))
    norm_eval_ds = _normalize_identifier(eval_dataset)
    norm_scenes = {_normalize_identifier(sid): sid for sid in eval_scene_ids}

    for comp in provenance.components:
        if comp.unknown_provenance:
            raise ContaminationError(
                f"Component {comp.name!r} ({comp.role}) has unknown_provenance=True; "
                "cannot certify zero-shot eval unseen status."
            )
        for train_ds in comp.train_datasets:
            train_tokens = set(_tokenize_identifier(train_ds))
            norm_train = _normalize_identifier(train_ds)
            if not norm_train:
                continue
            ds_overlap = (
                norm_train == norm_eval_ds
                or (
                    len(norm_eval_ds) >= 3
                    and len(norm_train) >= 3
                    and (norm_eval_ds in norm_train or norm_train in norm_eval_ds)
                )
                or (len(norm_eval_ds) >= 3 and norm_eval_ds in train_tokens)
                or (len(norm_train) >= 3 and norm_train in eval_tokens)
            )
            if ds_overlap:
                raise ContaminationError(
                    f"Component {comp.name!r} trained on {train_ds!r}, which overlaps "
                    f"eval dataset {eval_dataset!r}."
                )
            if norm_train in norm_scenes:
                raise ContaminationError(
                    f"Component {comp.name!r} training entry {train_ds!r} matches "
                    f"eval scene {norm_scenes[norm_train]!r}."
                )


def mutually_unseen_eval_scenes(
    provenances: Sequence[BackboneProvenance],
    dataset: str,
    candidate_scene_ids: Sequence[str],
) -> tuple[str, ...]:
    """Return candidate scenes that are certifiably unseen across every pipeline provenance."""
    if not provenances:
        raise ValueError("provenances must not be empty")
    for prov in provenances:
        verify_eval_unseen(prov, eval_dataset=dataset, eval_scene_ids=())

    seen_ids: set[str] = set()
    for prov in provenances:
        for comp in prov.components:
            for ds in comp.train_datasets:
                seen_ids.add(_normalize_identifier(ds))

    unseen: list[str] = []
    for sid in candidate_scene_ids:
        if _normalize_identifier(sid) not in seen_ids:
            unseen.append(sid)
    return tuple(unseen)


def verify_regime_floor(
    registry: RegimeRegistry,
    regime: RegimeKey,
    metric_name: str,
) -> NoiseFloorRecord:
    """Return the exact NoiseFloorRecord for (regime, metric_name) or raise RegimeMismatchError."""
    key = noise_floor_storage_key(regime, metric_name)
    if key not in registry.noise_floors:
        same_metric = [
            rec.regime.canonical_key
            for rec in registry.noise_floors.values()
            if rec.metric_name == metric_name
        ]
        hint = (
            f" Registered regimes for {metric_name!r}: {same_metric}"
            if same_metric
            else " No noise floor registered for this metric."
        )
        raise RegimeMismatchError(f"Missing exact RegimeKey noise floor for {key!r}.{hint}")
    record = registry.noise_floors[key]
    if record.regime != regime:
        raise RegimeMismatchError(
            f"Stored noise floor regime {record.regime.canonical_key!r} does not match "
            f"requested regime {regime.canonical_key!r}."
        )
    return record


def _check_single_control(
    candidate_entry: LedgerEntry,
    control_entry: LedgerEntry,
    label: str,
) -> tuple[bool, float, float, float, float, float, str]:
    prereg = candidate_entry.prereg
    if control_entry.prereg.regime != prereg.regime:
        raise RegimeMismatchError(
            f"{label} regime {control_entry.prereg.regime.canonical_key!r} differs from "
            f"candidate regime {prereg.regime.canonical_key!r}"
        )
    if set(control_entry.scene_ids) != set(candidate_entry.scene_ids):
        raise RegimeMismatchError(
            f"{label} scene_ids differ from candidate scene_ids; paired evaluation required."
        )
    ordered_scenes = sorted(candidate_entry.scene_ids)
    cand_vals = [
        candidate_entry.per_scene_metrics[sid].extract_metric(prereg.primary_metric)
        for sid in ordered_scenes
    ]
    ctrl_vals = [
        control_entry.per_scene_metrics[sid].extract_metric(prereg.primary_metric)
        for sid in ordered_scenes
    ]
    boot = paired_bootstrap_ci(
        values_a=cand_vals,
        values_b=ctrl_vals,
        n_boot=10_000,
        alpha=0.05,
        seed=0,
        direction=prereg.direction,
    )
    if prereg.direction == "lower_is_better":
        effect = -boot.mean_diff
        ci_excludes_zero = boot.ci_high < 0.0
    else:
        effect = boot.mean_diff
        ci_excludes_zero = boot.ci_low > 0.0

    majority_won = boot.win_rate > 0.5
    passed = ci_excludes_zero and majority_won and effect > 0.0
    detail = (
        f"effect={effect:.6f}, ci=[{boot.ci_low:.6f}, {boot.ci_high:.6f}], "
        f"win_rate={boot.win_rate:.3f} ({boot.n_scenes} scenes)"
    )
    return (
        passed,
        effect,
        boot.ci_low,
        boot.ci_high,
        boot.win_rate,
        float(boot.n_scenes),
        detail,
    )


def check_promotion_gate(
    candidate_dev_entry: LedgerEntry,
    non_semantic_dev_entry: LedgerEntry,
    null_control_dev_entry: LedgerEntry | None,
    registry: RegimeRegistry,
    required_visuals: bool = True,
    dev_compute_margin: float = DEFAULT_DEV_COMPUTE_MARGIN,
    floor_safety_factor: float = DEFAULT_FLOOR_SAFETY_FACTOR,
    tracked_regime_regressions: Sequence[tuple[RegimeKey, str, float]] | None = None,
    literature_entries: Sequence[LiteratureEntry] | None = None,
    require_literature_linkage: bool = True,
) -> PromotionGateReport:
    """Enforce all margin-buffered sealed-eval promotion criteria on paired dev runs."""
    prereg = candidate_dev_entry.prereg

    # Strict regime check before evaluating anything else.
    if non_semantic_dev_entry.prereg.regime != prereg.regime:
        raise RegimeMismatchError(
            f"Candidate regime {prereg.regime.canonical_key!r} does not match "
            f"non-semantic control regime {non_semantic_dev_entry.prereg.regime.canonical_key!r}"
        )
    if null_control_dev_entry is not None and null_control_dev_entry.prereg.regime != prereg.regime:
        raise RegimeMismatchError(
            f"Candidate regime {prereg.regime.canonical_key!r} does not match "
            f"null control regime {null_control_dev_entry.prereg.regime.canonical_key!r}"
        )

    floor_record = verify_regime_floor(registry, prereg.regime, prereg.primary_metric)
    required_threshold = floor_record.floor_value * floor_safety_factor

    checks: list[GateCheckItem] = []
    reasons: list[str] = []

    split_ok = (
        candidate_dev_entry.split == "dev"
        and non_semantic_dev_entry.split == "dev"
        and (null_control_dev_entry is None or null_control_dev_entry.split == "dev")
    )
    checks.append(
        GateCheckItem(
            name="dev_split_only",
            passed=split_ok,
            detail="All inputs must originate from split='dev'",
        )
    )
    if not split_ok:
        reasons.append("Promotion gate inputs must all be dev split entries.")

    scenes_match = set(candidate_dev_entry.scene_ids) == set(non_semantic_dev_entry.scene_ids) and (
        null_control_dev_entry is None
        or set(candidate_dev_entry.scene_ids) == set(null_control_dev_entry.scene_ids)
    )
    checks.append(
        GateCheckItem(
            name="paired_scene_ids",
            passed=scenes_match,
            detail=f"n_scenes={len(candidate_dev_entry.scene_ids)}",
        )
    )
    if not scenes_match:
        reasons.append("Scene IDs do not match across candidate and required controls.")

    needs_two_controls = prereg.role in ("semantic_candidate", "hybrid_candidate")
    has_null_if_needed = (not needs_two_controls) or (null_control_dev_entry is not None)
    checks.append(
        GateCheckItem(
            name="two_control_requirement",
            passed=has_null_if_needed,
            detail=f"role={prereg.role}, null_control_present={null_control_dev_entry is not None}",
        )
    )
    if not has_null_if_needed:
        reasons.append(
            f"Role {prereg.role!r} requires both non-semantic and null-semantic dev controls."
        )

    if scenes_match:
        (
            ctrl_passed,
            effect_non_sem,
            ci_low,
            ci_high,
            win_rate_non_sem,
            _,
            ctrl_detail,
        ) = _check_single_control(
            candidate_dev_entry, non_semantic_dev_entry, "non_semantic_control"
        )
    else:
        ctrl_passed = False
        effect_non_sem = 0.0
        ci_low = 0.0
        ci_high = 0.0
        win_rate_non_sem = 0.0
        ctrl_detail = "Skipped due to scene mismatch"

    floor_cleared = effect_non_sem > required_threshold
    checks.append(
        GateCheckItem(
            name="noise_floor_margin",
            passed=floor_cleared,
            detail=(
                f"effect={effect_non_sem:.6f} vs required={required_threshold:.6f} "
                f"(floor={floor_record.floor_value:.6f} * {floor_safety_factor:.2f})"
            ),
        )
    )
    if not floor_cleared:
        reasons.append(
            f"Effect {effect_non_sem:.6f} does not exceed noise floor threshold "
            f"{required_threshold:.6f}."
        )

    ci_ok = (
        (ci_high < 0.0) if prereg.direction == "lower_is_better" else (ci_low > 0.0)
    ) and scenes_match
    checks.append(
        GateCheckItem(
            name="bootstrap_ci_excludes_zero",
            passed=ci_ok,
            detail=ctrl_detail,
        )
    )
    if not ci_ok:
        reasons.append(f"Paired 95% bootstrap CI [{ci_low:.6f}, {ci_high:.6f}] does not exclude 0.")

    majority_ok = (win_rate_non_sem > 0.5) and scenes_match
    checks.append(
        GateCheckItem(
            name="scene_majority_vs_non_semantic",
            passed=majority_ok,
            detail=f"win_rate={win_rate_non_sem:.3f} (requires > 0.500)",
        )
    )
    if not majority_ok:
        reasons.append(
            f"Win rate vs non-semantic control is {win_rate_non_sem:.3f} (must exceed 0.500)."
        )

    win_rate_null: float | None = None
    if null_control_dev_entry is not None and scenes_match:
        null_passed, effect_null, _, _, win_rate_null, _, null_detail = _check_single_control(
            candidate_dev_entry, null_control_dev_entry, "null_control"
        )
        null_floor_ok = effect_null > required_threshold
        null_all_ok = null_passed and null_floor_ok
        checks.append(
            GateCheckItem(
                name="beats_null_control",
                passed=null_all_ok,
                detail=f"{null_detail}; floor_req={required_threshold:.6f}",
            )
        )
        if not null_all_ok:
            reasons.append(
                f"Candidate failed to decisively beat null-semantic control ({null_detail})."
            )
    elif needs_two_controls:
        checks.append(
            GateCheckItem(
                name="beats_null_control",
                passed=False,
                detail="Missing null_control_dev_entry",
            )
        )

    base_total_s = max(non_semantic_dev_entry.compute.total_s, 1e-6)
    compute_ratio = candidate_dev_entry.compute.total_s / base_total_s
    compute_ok = compute_ratio <= dev_compute_margin
    checks.append(
        GateCheckItem(
            name="dev_compute_safety_margin",
            passed=compute_ok,
            detail=(
                f"ratio={compute_ratio:.4f}x vs dev_margin={dev_compute_margin:.4f}x "
                f"(eval_cap={DEFAULT_EVAL_COMPUTE_CAP:.2f}x)"
            ),
        )
    )
    if not compute_ok:
        reasons.append(
            f"Dev compute ratio {compute_ratio:.4f}x exceeds buffered dev margin "
            f"{dev_compute_margin:.4f}x."
        )

    regression_ok = True
    if tracked_regime_regressions:
        for other_regime, other_metric, regression_val in tracked_regime_regressions:
            other_floor = verify_regime_floor(registry, other_regime, other_metric)
            if regression_val > other_floor.floor_value:
                regression_ok = False
                reasons.append(
                    f"Regression {regression_val:.6f} on {other_regime.canonical_key} "
                    f"({other_metric}) exceeds its noise floor {other_floor.floor_value:.6f}."
                )
    checks.append(
        GateCheckItem(
            name="zero_cross_regime_regression",
            passed=regression_ok,
            detail=f"checked={len(tracked_regime_regressions or ())} tracked regimes",
        )
    )

    if required_visuals:
        if candidate_dev_entry.visual_manifest is None:
            vis_ok = False
            vis_detail = "candidate_dev_entry.visual_manifest is None"
            reasons.append("Mandatory visual artifact manifest is missing.")
        else:
            vis_ok, vis_reasons = verify_visual_manifest(candidate_dev_entry.visual_manifest)
            vis_detail = (
                f"verified {len(candidate_dev_entry.visual_manifest.render_files)} render(s)"
                if vis_ok
                else "; ".join(vis_reasons)
            )
            if not vis_ok:
                reasons.extend(vis_reasons)
    else:
        vis_ok = True
        vis_detail = "visuals not required"

    checks.append(GateCheckItem(name="verified_visual_artifacts", passed=vis_ok, detail=vis_detail))

    needs_lit = prereg.role in ("geometric_candidate", "semantic_candidate", "hybrid_candidate")
    if needs_lit and require_literature_linkage:
        if not prereg.prior_art_ids:
            lit_ok = False
            lit_detail = "prior_art_ids must be non-empty for candidate promotion"
            reasons.append("Candidate pre-registration has empty prior_art_ids.")
        elif literature_entries is None:
            lit_ok = False
            lit_detail = "literature_entries not provided to verify prior_art_ids"
            reasons.append("Literature ledger must be provided to verify candidate prior_art_ids.")
        else:
            known_ids = {item.paper_id for item in literature_entries}
            missing_ids = [pid for pid in prereg.prior_art_ids if pid not in known_ids]
            if missing_ids:
                lit_ok = False
                lit_detail = f"unknown prior_art_ids: {missing_ids}"
                reasons.append(f"Phantom prior_art_ids not in literature.jsonl: {missing_ids}")
            else:
                lit_ok = True
                lit_detail = f"linked {len(prereg.prior_art_ids)} prior_art_id(s)"
    else:
        lit_ok = True
        lit_detail = "literature linkage not required"
    checks.append(GateCheckItem(name="literature_linkage", passed=lit_ok, detail=lit_detail))

    all_passed = all(c.passed for c in checks) and ctrl_passed
    return PromotionGateReport(
        passed=all_passed,
        candidate_run_id=candidate_dev_entry.run_id,
        non_semantic_control_run_id=non_semantic_dev_entry.run_id,
        null_control_run_id=(
            None if null_control_dev_entry is None else null_control_dev_entry.run_id
        ),
        regime=prereg.regime,
        primary_metric=prereg.primary_metric,
        dev_compute_ratio=compute_ratio,
        dev_compute_margin=dev_compute_margin,
        effect_vs_non_semantic=effect_non_sem,
        required_floor_threshold=required_threshold,
        bootstrap_ci_low=ci_low,
        bootstrap_ci_high=ci_high,
        win_rate_vs_non_semantic=win_rate_non_sem,
        win_rate_vs_null=win_rate_null,
        checks=tuple(checks),
        reasons=tuple(reasons),
    )


@dataclass(frozen=True)
class ScenePairData:
    """In-memory scene inputs for pipeline evaluation and comparison rendering."""

    scene_id: str
    raw_surface: SurfaceRepresentation
    gt_surface: SurfaceRepresentation
    baseline_surface: SurfaceRepresentation | None = None
    baseline_time_s: float = 0.0


def evaluate_surface_pipeline(
    scenes: Sequence[ScenePairData],
    predict_fn: Callable[[ScenePairData], SurfaceRepresentation],
    taus: tuple[float, ...] = (0.005, 0.01, 0.02),
    alignment_mode: AlignmentMode = "none",
    n_samples: int = 50_000,
    seed: int = 0,
    normal_sign_mode: NormalSignMode = "oriented",
    normalize_taus_by_extent: bool = True,
    setup_s: float = 0.0,
    train_s: float = 0.0,
    peak_vram_gb: float = 0.0,
) -> tuple[
    dict[str, SurfaceMetrics],
    SurfaceMetrics,
    dict[str, SurfaceRepresentation],
    ComputeProfile,
]:
    """Run a surface predictor/refiner deterministically across scenes and score all metrics."""
    if not scenes:
        raise ValueError("scenes must not be empty")

    per_scene: dict[str, SurfaceMetrics] = {}
    pred_surfaces: dict[str, SurfaceRepresentation] = {}
    infer_total = 0.0

    for idx, scene in enumerate(sorted(scenes, key=lambda s: s.scene_id)):
        t0 = time.perf_counter()
        pred_surf = predict_fn(scene)
        infer_total += time.perf_counter() - t0
        pred_surfaces[scene.scene_id] = pred_surf
        per_scene[scene.scene_id] = evaluate_surface_pair(
            pred=pred_surf,
            gt=scene.gt_surface,
            taus=taus,
            alignment_mode=alignment_mode,
            n_samples=n_samples,
            seed=seed + idx * 17,
            normal_sign_mode=normal_sign_mode,
            normalize_taus_by_extent=normalize_taus_by_extent,
        )

    agg = aggregate_surface_metrics(per_scene)
    compute = ComputeProfile(
        setup_s=setup_s,
        train_s=train_s,
        infer_s=infer_total,
        total_s=setup_s + train_s + infer_total,
        peak_vram_gb=peak_vram_gb,
    )
    return per_scene, agg, pred_surfaces, compute


def _derive_run_status(
    prereg: HypothesisPreReg,
    cand_per_scene: dict[str, SurfaceMetrics],
    base_per_scene: dict[str, SurfaceMetrics],
    registry: RegimeRegistry | None,
) -> RunStatus:
    if prereg.role == "baseline":
        return "baseline"
    if prereg.role == "diagnostic":
        return "diagnostic"

    ordered_scenes = sorted(cand_per_scene.keys())
    cand_vals = [
        cand_per_scene[sid].extract_metric(prereg.primary_metric) for sid in ordered_scenes
    ]
    base_vals = [
        base_per_scene[sid].extract_metric(prereg.primary_metric) for sid in ordered_scenes
    ]
    boot = paired_bootstrap_ci(
        values_a=cand_vals,
        values_b=base_vals,
        n_boot=10_000,
        alpha=0.05,
        seed=0,
        direction=prereg.direction,
    )
    if prereg.direction == "lower_is_better":
        effect = -boot.mean_diff
        ci_good = boot.ci_high < 0.0
        ci_bad = boot.ci_low > 0.0
    else:
        effect = boot.mean_diff
        ci_good = boot.ci_low > 0.0
        ci_bad = boot.ci_high < 0.0

    floor_val = 0.0
    if registry is not None:
        key = noise_floor_storage_key(prereg.regime, prereg.primary_metric)
        if key in registry.noise_floors:
            floor_val = registry.noise_floors[key].floor_value

    if effect > floor_val and ci_good and boot.win_rate > 0.5:
        return "supported"
    if effect <= 0.0 or ci_bad:
        return "unsupported"
    return "inconclusive"


def run_paired_experiment(
    run_id: str,
    split: SplitName,
    prereg: HypothesisPreReg,
    scenes: Sequence[ScenePairData],
    candidate_fn: Callable[[ScenePairData], SurfaceRepresentation],
    baseline_fn: Callable[[ScenePairData], SurfaceRepresentation],
    provenance: BackboneProvenance,
    eval_dataset: str,
    git_commit: str,
    config_hash: str,
    physical_diagnosis: str,
    ledger_path: Path,
    visuals_root: Path,
    registry: RegimeRegistry | None = None,
    non_semantic_dev_entry: LedgerEntry | None = None,
    null_control_dev_entry: LedgerEntry | None = None,
    candidate_dev_entry: LedgerEntry | None = None,
    baseline_provenance: BackboneProvenance | None = None,
    literature_entries: Sequence[LiteratureEntry] | None = None,
    tracked_regime_regressions: Sequence[tuple[RegimeKey, str, float]] | None = None,
    alignment_mode: AlignmentMode = "none",
    n_samples: int = 50_000,
    seed: int = 0,
    eval_compute_cap: float = DEFAULT_EVAL_COMPUTE_CAP,
    error_vmax: float = 0.05,
    setup_s: float = 0.0,
    train_s: float = 0.0,
    peak_vram_gb: float = 0.0,
    nvme_root: Path | None = None,
    hdd_root: Path | None = None,
) -> LedgerEntry:
    """Execute a paired surface experiment with provenance, visual rendering, and ledger logging."""
    if nvme_root is not None:
        enforce_disk_headroom(nvme_root=nvme_root, hdd_root=hdd_root)

    scene_ids = tuple(s.scene_id for s in sorted(scenes, key=lambda item: item.scene_id))

    if split == "eval":
        verify_eval_unseen(provenance, eval_dataset=eval_dataset, eval_scene_ids=scene_ids)
        if baseline_provenance is not None:
            verify_eval_unseen(
                baseline_provenance, eval_dataset=eval_dataset, eval_scene_ids=scene_ids
            )
        if registry is None or non_semantic_dev_entry is None or candidate_dev_entry is None:
            raise PromotionGateError(
                "Sealed eval runs require registry, candidate_dev_entry, "
                "and non_semantic_dev_entry."
            )
        gate = check_promotion_gate(
            candidate_dev_entry=candidate_dev_entry,
            non_semantic_dev_entry=non_semantic_dev_entry,
            null_control_dev_entry=null_control_dev_entry,
            registry=registry,
            required_visuals=True,
            tracked_regime_regressions=tracked_regime_regressions,
            literature_entries=literature_entries,
        )
        if not gate.passed:
            raise PromotionGateError(
                "Candidate failed dev promotion gate: " + "; ".join(gate.reasons)
            )

    cand_per_scene, cand_agg, cand_surfs, cand_compute = evaluate_surface_pipeline(
        scenes=scenes,
        predict_fn=candidate_fn,
        alignment_mode=alignment_mode,
        n_samples=n_samples,
        seed=seed,
        setup_s=setup_s,
        train_s=train_s,
        peak_vram_gb=peak_vram_gb,
    )
    base_per_scene, _, base_surfs, base_compute = evaluate_surface_pipeline(
        scenes=scenes,
        predict_fn=baseline_fn,
        alignment_mode=alignment_mode,
        n_samples=n_samples,
        seed=seed,
    )

    if split == "eval":
        ratio = cand_compute.total_s / max(base_compute.total_s, 1e-6)
        if ratio > eval_compute_cap:
            raise ComputeBudgetExceededError(
                f"Eval compute ratio {ratio:.3f}x exceeded cap {eval_compute_cap:.3f}x"
            )

    raw_per_scene, _, _, raw_compute = evaluate_surface_pipeline(
        scenes=scenes,
        predict_fn=lambda s: s.raw_surface,
        alignment_mode=alignment_mode,
        n_samples=n_samples,
        seed=seed,
    )

    vis_inputs: list[SceneVisualInput] = []
    n_scenes = float(len(scenes))
    for s in sorted(scenes, key=lambda item: item.scene_id):
        vis_inputs.append(
            SceneVisualInput(
                scene_id=s.scene_id,
                raw=s.raw_surface,
                baseline=base_surfs[s.scene_id],
                candidate=cand_surfs[s.scene_id],
                gt=s.gt_surface,
                raw_metrics=raw_per_scene[s.scene_id],
                baseline_metrics=base_per_scene[s.scene_id],
                candidate_metrics=cand_per_scene[s.scene_id],
                raw_time_s=raw_compute.total_s / n_scenes,
                baseline_time_s=base_compute.total_s / n_scenes,
                candidate_time_s=cand_compute.total_s / n_scenes,
            )
        )

    manifest: VisualArtifactManifest = render_run_visuals(
        run_id=run_id,
        output_dir=visuals_root / run_id,
        scene_inputs=vis_inputs,
        regime_label=prereg.regime.canonical_key,
        error_vmax=error_vmax,
    )
    vis_ok, vis_reasons = verify_visual_manifest(manifest)
    if not vis_ok:
        raise VisualArtifactError("; ".join(vis_reasons))

    status = _derive_run_status(prereg, cand_per_scene, base_per_scene, registry)
    entry = LedgerEntry(
        run_id=run_id,
        split=split,
        prereg=prereg,
        git_commit=git_commit,
        config_hash=config_hash,
        scene_ids=scene_ids,
        per_scene_metrics=cand_per_scene,
        aggregate_metrics=cand_agg,
        compute=cand_compute,
        provenance=provenance,
        visual_manifest=manifest,
        status=status,
        physical_diagnosis=physical_diagnosis,
        timestamp_utc=datetime.now(UTC).isoformat(),
    )
    append_ledger_entry(ledger_path, entry)
    return entry


def self_check() -> None:
    """Run deterministic self-checks across schema, metrics, renderer, state, and disk guards."""
    repo_root = Path(__file__).resolve().parents[2]
    hdd_path = Path("/mnt/hdd")
    disk_report = enforce_disk_headroom(
        nvme_root=repo_root,
        hdd_root=hdd_path if hdd_path.exists() else None,
    )

    # Synthetic oriented unit-plane surface pair verification.
    xs = np.linspace(-0.5, 0.5, 25, dtype=np.float64)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size, dtype=np.float64)], axis=1)
    norms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (pts.shape[0], 1))
    gt_surf = SurfaceRepresentation.from_surfels(pts, norms)
    pred_surf = SurfaceRepresentation.from_surfels(pts + np.array([0.0, 0.0, 0.002]), norms)

    metrics = evaluate_surface_pair(pred=pred_surf, gt=gt_surf, n_samples=500, seed=0)
    if metrics.chamfer_l1 <= 0.0 or metrics.normal_angle_mean_deg > 1e-6:
        raise HarnessError("Self-check surface metric invariant failed")

    # Round-trip schema & headless render check in a temporary directory.
    regime = RegimeKey(
        regime_id="self_check",
        backbone_id="synthetic",
        view_protocol="k4",
        metric_family="oriented_surfel",
    )
    prov = BackboneProvenance(
        components=(
            ComponentProvenance(
                name="synthetic_refiner",
                role="refiner",
                train_datasets=("synthetic_train",),
                unknown_provenance=False,
                citation_or_url="https://example.org/self-check",
            ),
        )
    )
    verify_eval_unseen(prov, eval_dataset="unseen_eval", eval_scene_ids=("scene_01",))

    with tempfile.TemporaryDirectory(prefix="surf3d_selfcheck_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        reg_path = tmp_path / "regime_registry.json"
        floor = NoiseFloorRecord(
            regime=regime,
            metric_name="chamfer_l1",
            floor_value=0.001,
            method="self_check",
            n_repeats=2,
            dev_scene_ids=("scene_01",),
            git_commit="selfcheck",
            timestamp_utc=datetime.now(UTC).isoformat(),
        )
        reg = register_noise_floor(reg_path, floor)
        verified_floor = verify_regime_floor(reg, regime, "chamfer_l1")
        if verified_floor.floor_value != 0.001:
            raise HarnessError("Noise floor verification mismatch")

        manifest = render_run_visuals(
            run_id="self_check_run",
            output_dir=tmp_path / "visuals",
            scene_inputs=[
                SceneVisualInput(
                    scene_id="scene_01",
                    raw=pred_surf,
                    baseline=pred_surf,
                    candidate=gt_surf,
                    gt=gt_surf,
                    raw_metrics=metrics,
                    baseline_metrics=metrics,
                    candidate_metrics=metrics,
                    raw_time_s=0.1,
                    baseline_time_s=0.2,
                    candidate_time_s=0.2,
                )
            ],
            regime_label=regime.canonical_key,
        )
        vis_ok, vis_reasons = verify_visual_manifest(manifest)
        if not vis_ok:
            raise VisualArtifactError("; ".join(vis_reasons))

    config_hash = hashlib.sha256(b"surf3d-self-check").hexdigest()[:12]
    print(
        "surf3d.harness self-check PASSED | "
        f"nvme_used={disk_report.nvme_used_gb:.2f}GiB "
        f"nvme_free={disk_report.nvme_free_gb:.1f}GiB "
        f"check={config_hash}"
    )


if __name__ == "__main__":
    self_check()
