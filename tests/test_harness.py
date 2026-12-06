"""Guardrail, provenance, RegimeKey isolation, promotion gate, and paired runner tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from surf3d.harness import (
    CacheBudgetExceededError,
    ContaminationError,
    PromotionGateError,
    RegimeMismatchError,
    ScenePairData,
    check_promotion_gate,
    enforce_disk_headroom,
    mutually_unseen_eval_scenes,
    run_paired_experiment,
    verify_eval_unseen,
    verify_regime_floor,
)
from surf3d.metrics import SurfaceRepresentation
from surf3d.render import SceneVisualInput, render_run_visuals
from surf3d.schema import (
    BackboneProvenance,
    ComponentProvenance,
    ComputeProfile,
    HypothesisPreReg,
    HypothesisRole,
    LedgerEntry,
    LiteratureEntry,
    NoiseFloorRecord,
    RegimeKey,
    RegimeRegistry,
    SurfaceMetrics,
    VisualArtifactManifest,
)
from surf3d.state import register_noise_floor


def _make_regime(regime_id: str = "scannetpp_dev") -> RegimeKey:
    return RegimeKey(
        regime_id=regime_id,
        backbone_id="bb_test",
        view_protocol="k4",
        metric_family="oriented_surfel",
    )


def _make_prov(
    unknown: bool = False, datasets: tuple[str, ...] = ("train_only",)
) -> BackboneProvenance:
    return BackboneProvenance(
        components=(
            ComponentProvenance(
                name="bb_test",
                role="backbone",
                train_datasets=datasets,
                unknown_provenance=unknown,
                citation_or_url="https://example.org/bb",
            ),
        )
    )


def _make_metrics(chamfer: float) -> SurfaceMetrics:
    return SurfaceMetrics(
        accuracy_mean=chamfer,
        accuracy_median=chamfer,
        completeness_mean=chamfer,
        completeness_median=chamfer,
        chamfer_l1=chamfer,
        f_score={"tau_0.01": max(0.0, min(1.0, 1.0 - chamfer))},
        normal_angle_mean_deg=5.0,
        normal_angle_median_deg=4.0,
        normal_within_11_25_pct=90.0,
        normal_within_22_5_pct=97.0,
        boundary_accuracy_mean=chamfer * 1.1,
        boundary_f_score=0.80,
        scene_extent=2.0,
        n_pred_elements=500,
        n_gt_elements=500,
    )


def _make_visuals_for_entry(
    tmp_path: Path, run_id: str, regime: RegimeKey
) -> VisualArtifactManifest:
    xs = np.linspace(-0.4, 0.4, 20, dtype=np.float64)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    norms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (pts.shape[0], 1))
    gt = SurfaceRepresentation.from_surfels(pts, norms)
    raw = SurfaceRepresentation.from_surfels(pts + np.array([0.0, 0.0, 0.02]), norms)
    m = _make_metrics(0.01)
    return render_run_visuals(
        run_id=run_id,
        output_dir=tmp_path / "vis" / run_id,
        scene_inputs=[
            SceneVisualInput(
                scene_id="s1",
                raw=raw,
                baseline=raw,
                candidate=gt,
                gt=gt,
                raw_metrics=m,
                baseline_metrics=m,
                candidate_metrics=m,
                raw_time_s=0.1,
                baseline_time_s=0.1,
                candidate_time_s=0.1,
            )
        ],
        regime_label=regime.canonical_key,
        panel_size=(120, 90),
    )


def _make_lit(paper_id: str = "p1") -> LiteratureEntry:
    return LiteratureEntry(
        paper_id=paper_id,
        title="Prior Work Surface Refiner",
        authors="A. Author",
        venue_or_arxiv="SIGGRAPH 2026",
        pub_date="2026-07-01",
        siggraph_cutoff_status="pre_cutoff",
        mechanism_family="bilateral",
        targeted_artifacts=("waviness",),
        uses_semantics=False,
        baseline_relevance="direct_baseline",
        notes="Baseline mechanism.",
        url="https://example.org/p1",
    )


def _make_dev_entry(
    run_id: str,
    regime: RegimeKey,
    role: HypothesisRole,
    per_scene_chamfer: dict[str, float],
    total_s: float,
    visual_manifest: VisualArtifactManifest | None,
) -> LedgerEntry:
    scene_ids = tuple(sorted(per_scene_chamfer.keys()))
    per_scene = {sid: _make_metrics(val) for sid, val in per_scene_chamfer.items()}
    mean_c = sum(per_scene_chamfer.values()) / float(len(per_scene_chamfer))
    return LedgerEntry(
        run_id=run_id,
        split="dev",
        prereg=HypothesisPreReg(
            hypothesis_id=f"hyp_{run_id}",
            regime=regime,
            role=role,
            targeted_bucket="waviness",
            prediction="Reduces chamfer_l1.",
            direction="lower_is_better",
            primary_metric="chamfer_l1",
            min_expected_delta=0.002,
            falsification_criterion="Delta <= floor",
            prior_art_ids=("p1",),
            non_semantic_control_id="ctrl_non_sem",
            null_control_id=(
                "ctrl_null" if role in ("semantic_candidate", "hybrid_candidate") else None
            ),
        ),
        git_commit="abc123",
        config_hash="cfg",
        scene_ids=scene_ids,
        per_scene_metrics=per_scene,
        aggregate_metrics=_make_metrics(mean_c),
        compute=ComputeProfile(
            setup_s=0.0,
            train_s=0.0,
            infer_s=total_s,
            total_s=total_s,
            peak_vram_gb=1.0,
        ),
        provenance=_make_prov(),
        visual_manifest=visual_manifest,
        status="supported",
        physical_diagnosis="Reduced surface error across scenes.",
        timestamp_utc="2026-12-06T09:10:00+00:00",
    )


def test_provenance_and_unseen_filters() -> None:
    with pytest.raises(ContaminationError):
        verify_eval_unseen(_make_prov(unknown=True), eval_dataset="dtu", eval_scene_ids=("scan24",))

    with pytest.raises(ContaminationError):
        verify_eval_unseen(
            _make_prov(unknown=False, datasets=("ScanNetPP_v2",)),
            eval_dataset="scannetpp",
            eval_scene_ids=("scene_01",),
        )

    unseen = mutually_unseen_eval_scenes(
        provenances=[_make_prov(datasets=("co3d", "scene_skip"))],
        dataset="eth3d",
        candidate_scene_ids=("courtyard", "scene_skip", "pipes"),
    )
    assert unseen == ("courtyard", "pipes")


def test_disk_headroom_budget_enforced(tmp_path: Path) -> None:
    payload = tmp_path / "big.bin"
    payload.write_bytes(b"x" * (2 * 1024 * 1024))  # 2 MiB
    with pytest.raises(CacheBudgetExceededError):
        enforce_disk_headroom(
            nvme_root=tmp_path,
            hdd_root=None,
            nvme_budget_gb=0.001,  # 1 MiB cap -> must fail
            min_free_gb=0.01,
        )

    with pytest.raises(CacheBudgetExceededError):
        enforce_disk_headroom(
            nvme_root=tmp_path,
            hdd_root=None,
            nvme_budget_gb=10.0,
            min_free_gb=1_000_000.0,  # impossible free space floor
        )


def test_regime_mismatch_raises_hard(tmp_path: Path) -> None:
    reg_a = _make_regime("regime_a")
    reg_b = _make_regime("regime_b")
    reg_path = tmp_path / "regime_registry.json"
    registry: RegimeRegistry = register_noise_floor(
        reg_path,
        NoiseFloorRecord(
            regime=reg_a,
            metric_name="chamfer_l1",
            floor_value=0.001,
            method="repeat",
            n_repeats=3,
            dev_scene_ids=("s1",),
            git_commit="abc",
            timestamp_utc="2026-12-06T09:00:00+00:00",
        ),
    )
    assert verify_regime_floor(registry, reg_a, "chamfer_l1").floor_value == pytest.approx(0.001)
    with pytest.raises(RegimeMismatchError):
        verify_regime_floor(registry, reg_b, "chamfer_l1")

    vis = _make_visuals_for_entry(tmp_path, "cand", reg_a)
    cand = _make_dev_entry("cand", reg_a, "geometric_candidate", {"s1": 0.01}, 1.0, vis)
    ctrl_b = _make_dev_entry("ctrl", reg_b, "control_non_semantic", {"s1": 0.02}, 1.0, None)
    with pytest.raises(RegimeMismatchError):
        check_promotion_gate(cand, ctrl_b, None, registry, literature_entries=[_make_lit()])


def test_promotion_gate_blocks_margin_missing_null_majority_and_visuals(tmp_path: Path) -> None:
    reg = _make_regime()
    reg_path = tmp_path / "regime_registry.json"
    registry = register_noise_floor(
        reg_path,
        NoiseFloorRecord(
            regime=reg,
            metric_name="chamfer_l1",
            floor_value=0.002,
            method="repeat",
            n_repeats=3,
            dev_scene_ids=("s1", "s2", "s3", "s4"),
            git_commit="abc",
            timestamp_utc="2026-12-06T09:00:00+00:00",
        ),
    )

    vis = _make_visuals_for_entry(tmp_path, "cand_ok", reg)
    scenes_cand = {"s1": 0.010, "s2": 0.011, "s3": 0.009, "s4": 0.012}
    scenes_ctrl = {"s1": 0.020, "s2": 0.021, "s3": 0.019, "s4": 0.022}
    lit = [_make_lit("p1")]

    cand_ok = _make_dev_entry("cand_ok", reg, "semantic_candidate", scenes_cand, 1.04, vis)
    ctrl_non_sem = _make_dev_entry(
        "ctrl_non_sem", reg, "control_non_semantic", scenes_ctrl, 1.00, None
    )
    ctrl_null = _make_dev_entry("ctrl_null", reg, "control_null_semantic", scenes_ctrl, 1.02, None)

    # Full pass when all checks including two-control + visuals + buffered compute + lit hold.
    ok_report = check_promotion_gate(
        cand_ok, ctrl_non_sem, ctrl_null, registry, literature_entries=lit
    )
    assert ok_report.passed

    # Razor's-edge compute ratio (1.12x <= eval 1.15x, but > dev 1.08x margin) MUST block.
    cand_slow = _make_dev_entry("cand_slow", reg, "semantic_candidate", scenes_cand, 1.12, vis)
    slow_report = check_promotion_gate(
        cand_slow, ctrl_non_sem, ctrl_null, registry, literature_entries=lit
    )
    assert not slow_report.passed
    assert any("buffered dev margin" in r for r in slow_report.reasons)

    # Missing null control for semantic candidate MUST block.
    no_null_report = check_promotion_gate(
        cand_ok, ctrl_non_sem, None, registry, literature_entries=lit
    )
    assert not no_null_report.passed
    assert any("null-semantic" in r for r in no_null_report.reasons)

    # Missing visuals MUST block.
    cand_no_vis = _make_dev_entry(
        "cand_no_vis", reg, "geometric_candidate", scenes_cand, 1.02, None
    )
    no_vis_report = check_promotion_gate(
        cand_no_vis, ctrl_non_sem, None, registry, literature_entries=lit
    )
    assert not no_vis_report.passed
    assert any("visual artifact" in r.lower() for r in no_vis_report.reasons)

    # Non-majority win rate (2/4 = 50% -> not strictly > 50%) MUST block.
    scenes_tie = {"s1": 0.010, "s2": 0.010, "s3": 0.025, "s4": 0.025}
    cand_tie = _make_dev_entry("cand_tie", reg, "geometric_candidate", scenes_tie, 1.02, vis)
    tie_report = check_promotion_gate(
        cand_tie, ctrl_non_sem, None, registry, literature_entries=lit
    )
    assert not tie_report.passed

    # Missing or phantom literature linkage MUST block.
    no_lit_report = check_promotion_gate(
        cand_ok, ctrl_non_sem, ctrl_null, registry, literature_entries=None
    )
    assert not no_lit_report.passed
    phantom_lit_report = check_promotion_gate(
        cand_ok, ctrl_non_sem, ctrl_null, registry, literature_entries=[_make_lit("other_paper")]
    )
    assert not phantom_lit_report.passed

    # Cross-regime regression beyond another regime's noise floor MUST block.
    other_reg = _make_regime("other_regime")
    reg_with_other = register_noise_floor(
        reg_path,
        NoiseFloorRecord(
            regime=other_reg,
            metric_name="chamfer_l1",
            floor_value=0.003,
            method="repeat",
            n_repeats=3,
            dev_scene_ids=("s1",),
            git_commit="abc",
            timestamp_utc="2026-12-06T09:05:00+00:00",
        ),
    )
    reg_report = check_promotion_gate(
        cand_ok,
        ctrl_non_sem,
        ctrl_null,
        reg_with_other,
        literature_entries=lit,
        tracked_regime_regressions=[(other_reg, "chamfer_l1", 0.010)],
    )
    assert not reg_report.passed
    assert any("other_regime" in r for r in reg_report.reasons)


def test_run_paired_experiment_end_to_end_and_gate_block(tmp_path: Path) -> None:
    reg = _make_regime("synth")
    xs = np.linspace(-0.4, 0.4, 20, dtype=np.float64)
    gx, gy = np.meshgrid(xs, xs)
    pts = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)
    norms = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (pts.shape[0], 1))

    scenes = [
        ScenePairData(
            scene_id=f"scene_{i}",
            raw_surface=SurfaceRepresentation.from_surfels(pts + np.array([0.0, 0.0, 0.05]), norms),
            gt_surface=SurfaceRepresentation.from_surfels(pts, norms),
        )
        for i in range(4)
    ]

    prereg = HypothesisPreReg(
        hypothesis_id="h_e2e",
        regime=reg,
        role="geometric_candidate",
        targeted_bucket="waviness",
        prediction="Shifts z closer to GT.",
        direction="lower_is_better",
        primary_metric="chamfer_l1",
        min_expected_delta=0.01,
        falsification_criterion="Delta <= floor",
        prior_art_ids=("p1",),
        non_semantic_control_id="base_run",
        null_control_id=None,
    )

    dev_log = tmp_path / "dev_log.jsonl"
    vis_root = tmp_path / "visuals"
    entry = run_paired_experiment(
        run_id="dev_run_1",
        split="dev",
        prereg=prereg,
        scenes=scenes,
        candidate_fn=lambda s: s.gt_surface,
        baseline_fn=lambda s: s.raw_surface,
        provenance=_make_prov(),
        eval_dataset="eth3d_eval",
        git_commit="abc",
        config_hash="cfg",
        physical_diagnosis="Removed z-bias.",
        ledger_path=dev_log,
        visuals_root=vis_root,
        n_samples=400,
    )
    assert entry.visual_manifest is not None
    assert (vis_root / "dev_run_1" / "manifest.json").is_file()

    # Sealed eval without passing gate must raise PromotionGateError.
    with pytest.raises(PromotionGateError):
        run_paired_experiment(
            run_id="eval_run_1",
            split="eval",
            prereg=prereg,
            scenes=scenes,
            candidate_fn=lambda s: s.gt_surface,
            baseline_fn=lambda s: s.raw_surface,
            provenance=_make_prov(),
            eval_dataset="eth3d_eval",
            git_commit="abc",
            config_hash="cfg",
            physical_diagnosis="Should be blocked.",
            ledger_path=tmp_path / "ledger.jsonl",
            visuals_root=vis_root,
            n_samples=400,
        )

    # Candidate strictly worse than baseline must be logged as status='unsupported'.
    assert entry.status == "supported"
    bad_entry = run_paired_experiment(
        run_id="dev_run_bad",
        split="dev",
        prereg=prereg,
        scenes=scenes,
        candidate_fn=lambda s: SurfaceRepresentation.from_surfels(
            s.raw_surface.points + np.array([0.0, 0.0, 0.1]), s.raw_surface.normals
        ),
        baseline_fn=lambda s: s.gt_surface,
        provenance=_make_prov(),
        eval_dataset="eth3d_eval",
        git_commit="abc",
        config_hash="cfg",
        physical_diagnosis="Worsened surface error.",
        ledger_path=dev_log,
        visuals_root=vis_root,
        n_samples=400,
    )
    assert bad_entry.status == "unsupported"


def test_provenance_aliases_and_unmounted_hdd_guard(tmp_path: Path) -> None:
    with pytest.raises(ContaminationError):
        verify_eval_unseen(
            _make_prov(datasets=("dtu_mvs",)), eval_dataset="dtu", eval_scene_ids=("s1",)
        )
    with pytest.raises(ContaminationError):
        verify_eval_unseen(
            _make_prov(datasets=("ScanNet++",)), eval_dataset="scannetpp", eval_scene_ids=("s1",)
        )
    # Short unrelated token must not false-trigger substring match.
    verify_eval_unseen(
        _make_prov(datasets=("a", "co3d")), eval_dataset="scannetpp", eval_scene_ids=("s1",)
    )

    missing_hdd = tmp_path / "unmounted_hdd"
    with pytest.raises(CacheBudgetExceededError, match="does not exist or is unmounted"):
        enforce_disk_headroom(nvme_root=tmp_path, hdd_root=missing_hdd)
