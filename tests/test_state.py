"""Atomic I/O, append-only ledgers, split routing, noise floor registry, and deliverables tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from surf3d.schema import (
    BackboneProvenance,
    ComponentProvenance,
    ComputeProfile,
    HypothesisPreReg,
    LedgerEntry,
    LiteratureEntry,
    NoiseFloorRecord,
    RegimeKey,
    RunStatus,
    SplitName,
    SurfaceMetrics,
)
from surf3d.state import (
    DuplicateEntryError,
    NonMonotonicTimestampError,
    SplitRoutingError,
    append_ledger_entry,
    append_literature_entry,
    atomic_write_text,
    load_ledger,
    load_regime_registry,
    register_noise_floor,
    update_deliverables,
)


def _regime() -> RegimeKey:
    return RegimeKey(
        regime_id="reg_a",
        backbone_id="bb_a",
        view_protocol="k4",
        metric_family="oriented_surfel",
    )


def _make_entry(
    run_id: str,
    split: SplitName,
    timestamp_utc: str,
    chamfer: float = 0.01,
    total_s: float = 1.0,
    hypothesis_id: str | None = None,
    status: RunStatus | None = None,
    boundary_f: float = 0.80,
) -> LedgerEntry:
    metrics = SurfaceMetrics(
        accuracy_mean=chamfer,
        accuracy_median=chamfer,
        completeness_mean=chamfer,
        completeness_median=chamfer,
        chamfer_l1=chamfer,
        f_score={"tau_0.01": 0.90},
        normal_angle_mean_deg=5.0,
        normal_angle_median_deg=4.0,
        normal_within_11_25_pct=90.0,
        normal_within_22_5_pct=98.0,
        boundary_accuracy_mean=chamfer * 1.2,
        boundary_f_score=boundary_f,
        scene_extent=2.0,
        n_pred_elements=1000,
        n_gt_elements=1000,
    )
    prereg = HypothesisPreReg(
        hypothesis_id=hypothesis_id or f"hyp_{run_id}",
        regime=_regime(),
        role="baseline" if run_id == "base" else "geometric_candidate",
        targeted_bucket="waviness",
        prediction="Improves surface.",
        direction="lower_is_better",
        primary_metric="chamfer_l1",
        min_expected_delta=0.001,
        falsification_criterion="Delta <= floor",
        prior_art_ids=("lit_01",),
        non_semantic_control_id=None if run_id == "base" else "base",
        null_control_id=None,
    )
    prov = BackboneProvenance(
        components=(
            ComponentProvenance(
                name="bb_a",
                role="backbone",
                train_datasets=("train_ds",),
                unknown_provenance=False,
                citation_or_url="https://example.org",
            ),
        )
    )
    resolved_status: RunStatus = status or ("baseline" if run_id == "base" else "supported")
    return LedgerEntry(
        run_id=run_id,
        split=split,
        prereg=prereg,
        git_commit="abc123",
        config_hash="cfg123",
        scene_ids=("s1",),
        per_scene_metrics={"s1": metrics},
        aggregate_metrics=metrics,
        compute=ComputeProfile(
            setup_s=0.1,
            train_s=0.0,
            infer_s=total_s - 0.1,
            total_s=total_s,
            peak_vram_gb=1.0,
        ),
        provenance=prov,
        visual_manifest=None,
        status=resolved_status,
        physical_diagnosis="Verified surface delta.",
        timestamp_utc=timestamp_utc,
    )


def test_atomic_write_and_split_routing(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "file.txt"
    atomic_write_text(target, "hello")
    assert target.read_text(encoding="utf-8") == "hello"

    dev_path = tmp_path / "dev_log.jsonl"
    eval_path = tmp_path / "ledger.jsonl"

    # Cross-routing must be rejected cleanly.
    with pytest.raises(SplitRoutingError):
        append_ledger_entry(dev_path, _make_entry("e1", "eval", "2026-12-06T09:00:00+00:00"))
    with pytest.raises(SplitRoutingError):
        append_ledger_entry(eval_path, _make_entry("d1", "dev", "2026-12-06T09:00:00+00:00"))

    append_ledger_entry(dev_path, _make_entry("d1", "dev", "2026-12-06T09:00:00+00:00"))
    first_line = dev_path.read_text(encoding="utf-8")

    # Duplicate run_id and non-monotonic timestamp guards.
    with pytest.raises(DuplicateEntryError):
        append_ledger_entry(dev_path, _make_entry("d1", "dev", "2026-12-06T09:01:00+00:00"))
    with pytest.raises(NonMonotonicTimestampError):
        append_ledger_entry(dev_path, _make_entry("d2", "dev", "2026-12-06T08:59:00+00:00"))

    append_ledger_entry(dev_path, _make_entry("d2", "dev", "2026-12-06T09:02:00+00:00"))
    assert dev_path.read_text(encoding="utf-8").startswith(first_line)
    assert len(load_ledger(dev_path)) == 2


def test_noise_floor_overwrite_protection(tmp_path: Path) -> None:
    reg_path = tmp_path / "regime_registry.json"
    r1 = NoiseFloorRecord(
        regime=_regime(),
        metric_name="chamfer_l1",
        floor_value=0.002,
        method="repeat",
        n_repeats=3,
        dev_scene_ids=("s1",),
        git_commit="abc",
        timestamp_utc="2026-12-06T09:00:00+00:00",
    )
    register_noise_floor(reg_path, r1)

    r_silent = NoiseFloorRecord(
        regime=_regime(),
        metric_name="chamfer_l1",
        floor_value=0.001,
        method="repeat",
        n_repeats=5,
        dev_scene_ids=("s1",),
        git_commit="def",
        timestamp_utc="2026-12-06T09:05:00+00:00",
    )
    with pytest.raises(DuplicateEntryError):
        register_noise_floor(reg_path, r_silent)

    r_supersede = NoiseFloorRecord(
        regime=_regime(),
        metric_name="chamfer_l1",
        floor_value=0.0015,
        method="repeat_5x",
        n_repeats=5,
        dev_scene_ids=("s1",),
        git_commit="def",
        timestamp_utc="2026-12-06T09:06:00+00:00",
        supersedes_reason="Increased repeat count from 3 to 5",
    )
    register_noise_floor(reg_path, r_supersede)
    loaded = load_regime_registry(reg_path)
    assert len(loaded.history) == 1
    assert loaded.history[0].floor_value == pytest.approx(0.002)


def test_literature_and_deliverables_generation(tmp_path: Path) -> None:
    lit_path = tmp_path / "literature.jsonl"
    ledger_path = tmp_path / "ledger.jsonl"

    lit = LiteratureEntry(
        paper_id="lit_01",
        title="Geometric Surface Smoothing",
        authors="B. Researcher",
        venue_or_arxiv="SIGGRAPH 2025",
        pub_date="2025-08-01",
        siggraph_cutoff_status="pre_cutoff",
        mechanism_family="bilateral_filtering",
        targeted_artifacts=("waviness",),
        uses_semantics=False,
        baseline_relevance="direct_baseline",
        notes="Core baseline.",
        url="https://example.org/lit_01",
    )
    append_literature_entry(lit_path, lit)
    with pytest.raises(DuplicateEntryError):
        append_literature_entry(lit_path, lit)

    append_ledger_entry(
        ledger_path,
        _make_entry("base", "eval", "2026-12-06T09:00:00+00:00", chamfer=0.02, total_s=1.0),
    )
    append_ledger_entry(
        ledger_path,
        _make_entry("cand", "eval", "2026-12-06T09:01:00+00:00", chamfer=0.01, total_s=1.05),
    )

    pareto_p, synth_p, lit_md_p = update_deliverables(ledger_path, lit_path, tmp_path)
    pareto_data = json.loads(pareto_p.read_text(encoding="utf-8"))
    assert _regime().canonical_key in pareto_data["regimes"]
    assert "cand" in synth_p.read_text(encoding="utf-8")
    assert "Geometric Surface Smoothing" in lit_md_p.read_text(encoding="utf-8")


def test_single_shot_eval_crashed_exclusion_and_atomic_safety(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger_path = tmp_path / "ledger.jsonl"
    lit_path = tmp_path / "literature.jsonl"

    append_ledger_entry(
        ledger_path,
        _make_entry(
            "eval_1",
            "eval",
            "2026-12-06T09:00:00+00:00",
            chamfer=0.02,
            total_s=1.0,
            hypothesis_id="h_single_shot",
            boundary_f=0.70,
        ),
    )
    # Second eval for the same hypothesis_id must fail even with a distinct run_id.
    with pytest.raises(DuplicateEntryError):
        append_ledger_entry(
            ledger_path,
            _make_entry(
                "eval_2",
                "eval",
                "2026-12-06T09:01:00+00:00",
                chamfer=0.01,
                total_s=1.0,
                hypothesis_id="h_single_shot",
            ),
        )

    # Crashed run must be excluded from pareto.json even with artificially low chamfer/time,
    # while high boundary_f_score keeps a non-dominated candidate on the 4D Pareto frontier.
    append_ledger_entry(
        ledger_path,
        _make_entry(
            "eval_crash",
            "eval",
            "2026-12-06T09:02:00+00:00",
            chamfer=0.001,
            total_s=0.2,
            hypothesis_id="h_crash",
            status="crashed",
        ),
    )
    append_ledger_entry(
        ledger_path,
        _make_entry(
            "eval_bnd",
            "eval",
            "2026-12-06T09:03:00+00:00",
            chamfer=0.02,
            total_s=1.1,
            hypothesis_id="h_bnd",
            boundary_f=0.95,
        ),
    )
    pareto_p, synth_p, _ = update_deliverables(ledger_path, lit_path, tmp_path)
    reg_frontier = json.loads(pareto_p.read_text(encoding="utf-8"))["regimes"][
        _regime().canonical_key
    ]
    frontier_ids = {item["run_id"] for item in reg_frontier}
    assert "eval_crash" not in frontier_ids
    assert "eval_1" in frontier_ids
    assert "eval_bnd" in frontier_ids
    assert "eval_crash" in synth_p.read_text(encoding="utf-8")

    # update_deliverables must reject a dev ledger.
    dev_path = tmp_path / "dev_log.jsonl"
    append_ledger_entry(dev_path, _make_entry("d1", "dev", "2026-12-06T09:00:00+00:00"))
    with pytest.raises(SplitRoutingError):
        update_deliverables(dev_path, lit_path, tmp_path)

    # Atomic write safety: simulate failure during os.replace -> original file intact, no temp left.
    safe_target = tmp_path / "protected.txt"
    atomic_write_text(safe_target, "original")

    def _boom(_src: Path | str, _dst: Path | str) -> None:
        raise OSError("simulated disk failure")

    monkeypatch.setattr("surf3d.state.os.replace", _boom)
    with pytest.raises(OSError, match="simulated disk failure"):
        atomic_write_text(safe_target, "corrupted")
    assert safe_target.read_text(encoding="utf-8") == "original"
    leftovers = [p for p in tmp_path.iterdir() if p.name.startswith(".protected.txt.")]
    assert leftovers == []
