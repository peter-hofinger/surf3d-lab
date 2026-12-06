"""Strict schema validation, RegimeKey, and JSON round-trip tests."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from surf3d.schema import (
    BackboneProvenance,
    ComponentProvenance,
    ComputeProfile,
    HypothesisPreReg,
    LedgerEntry,
    LiteratureEntry,
    NoiseFloorRecord,
    RegimeKey,
    SurfaceMetrics,
    VisualArtifactManifest,
)


def _sample_metrics() -> SurfaceMetrics:
    return SurfaceMetrics(
        accuracy_mean=0.004,
        accuracy_median=0.003,
        completeness_mean=0.005,
        completeness_median=0.004,
        chamfer_l1=0.0045,
        f_score={"tau_0.005": 0.85, "tau_0.01": 0.95},
        normal_angle_mean_deg=6.5,
        normal_angle_median_deg=4.2,
        normal_within_11_25_pct=88.0,
        normal_within_22_5_pct=96.0,
        boundary_accuracy_mean=0.007,
        boundary_f_score=0.72,
        scene_extent=2.0,
        n_pred_elements=1000,
        n_gt_elements=1000,
    )


def test_regime_key_canonical_and_validation() -> None:
    key = RegimeKey(
        regime_id="scannetpp_indoor",
        backbone_id="backbone_a",
        view_protocol="k8_wide",
        metric_family="surface_mesh",
    )
    assert key.canonical_key == "scannetpp_indoor::backbone_a::k8_wide::surface_mesh"

    with pytest.raises(ValidationError):
        RegimeKey(
            regime_id="bad::id",
            backbone_id="b",
            view_protocol="k4",
            metric_family="surface_mesh",
        )
    with pytest.raises(ValidationError):
        RegimeKey(
            regime_id="   ",
            backbone_id="b",
            view_protocol="k4",
            metric_family="surface_mesh",
        )


def test_strict_forbids_coercion_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ComputeProfile.model_validate(
            {
                "setup_s": "1.0",  # strict mode must reject string->float coercion
                "train_s": 0.0,
                "infer_s": 1.0,
                "total_s": 2.0,
                "peak_vram_gb": 1.5,
            }
        )

    with pytest.raises(ValidationError):
        ComponentProvenance.model_validate(
            {
                "name": "m",
                "role": "backbone",
                "train_datasets": ("ds1",),
                "unknown_provenance": False,
                "citation_or_url": "https://example.org",
                "unexpected_extra": 123,
            }
        )


def test_surface_metrics_range_and_extract() -> None:
    m = _sample_metrics()
    assert m.extract_metric("chamfer_l1") == pytest.approx(0.0045)
    assert m.extract_metric("f_score.tau_0.01") == pytest.approx(0.95)
    with pytest.raises(KeyError):
        m.extract_metric("nonexistent_metric")
    with pytest.raises(KeyError):
        m.extract_metric("f_score.tau_999")

    with pytest.raises(ValidationError):
        SurfaceMetrics(
            accuracy_mean=0.01,
            accuracy_median=0.01,
            completeness_mean=0.01,
            completeness_median=0.01,
            chamfer_l1=0.01,
            f_score={"tau_0.01": 1.2},  # invalid > 1.0
            normal_angle_mean_deg=5.0,
            normal_angle_median_deg=4.0,
            normal_within_11_25_pct=90.0,
            normal_within_22_5_pct=95.0,
            boundary_accuracy_mean=0.01,
            boundary_f_score=0.5,
            scene_extent=1.0,
            n_pred_elements=100,
            n_gt_elements=100,
        )


def test_visual_manifest_validation() -> None:
    valid_sha = "a" * 64
    manifest = VisualArtifactManifest(
        run_id="run_001",
        output_dir="/tmp/vis",
        render_files=("scene_01_comparison.png",),
        sha256_by_file={"scene_01_comparison.png": valid_sha},
        camera_spec_hash="b" * 64,
    )
    round_trip = VisualArtifactManifest.model_validate_json(manifest.model_dump_json())
    assert round_trip == manifest

    with pytest.raises(ValidationError):
        VisualArtifactManifest(
            run_id="run_001",
            output_dir="/tmp/vis",
            render_files=("scene_01_comparison.png",),
            sha256_by_file={"other.png": valid_sha},
            camera_spec_hash="b" * 64,
        )

    with pytest.raises(ValidationError):
        VisualArtifactManifest(
            run_id="run_001",
            output_dir="/tmp/vis",
            render_files=("scene_01_comparison.png",),
            sha256_by_file={"scene_01_comparison.png": "not_a_sha256"},
            camera_spec_hash="b" * 64,
        )


def test_ledger_entry_json_round_trip() -> None:
    regime = RegimeKey(
        regime_id="r1",
        backbone_id="b1",
        view_protocol="k4",
        metric_family="oriented_surfel",
    )
    prereg = HypothesisPreReg(
        hypothesis_id="h_001",
        regime=regime,
        role="geometric_candidate",
        targeted_bucket="waviness",
        prediction="Bilateral normal smoothing reduces normal angle error.",
        direction="lower_is_better",
        primary_metric="normal_angle_mean_deg",
        min_expected_delta=1.0,
        falsification_criterion="Does not beat baseline by > 1.25x noise floor.",
        prior_art_ids=("paper_1",),
        non_semantic_control_id="run_base",
        null_control_id=None,
    )
    prov = BackboneProvenance(
        components=(
            ComponentProvenance(
                name="b1",
                role="backbone",
                train_datasets=("ds_train",),
                unknown_provenance=False,
                citation_or_url="https://example.org/b1",
            ),
        )
    )
    m = _sample_metrics()
    entry = LedgerEntry(
        run_id="run_001",
        split="dev",
        prereg=prereg,
        git_commit="abc1234",
        config_hash="deadbeef",
        scene_ids=("s1", "s2"),
        per_scene_metrics={"s1": m, "s2": m},
        aggregate_metrics=m,
        compute=ComputeProfile(
            setup_s=0.1,
            train_s=0.0,
            infer_s=0.4,
            total_s=0.5,
            peak_vram_gb=1.2,
        ),
        provenance=prov,
        visual_manifest=None,
        status="supported",
        physical_diagnosis="Reduced high-frequency surface ripple.",
        timestamp_utc="2026-12-06T09:00:00+00:00",
    )
    json_str = entry.model_dump_json()
    restored = LedgerEntry.model_validate_json(json_str)
    assert restored == entry

    # Ensure LiteratureEntry and NoiseFloorRecord also survive strict JSON round-trip.
    lit = LiteratureEntry(
        paper_id="paper_1",
        title="Example Surface Refinement",
        authors="A. Author",
        venue_or_arxiv="SIGGRAPH 2026",
        pub_date="2026-07-01",
        siggraph_cutoff_status="pre_cutoff",
        mechanism_family="normal_integration",
        targeted_artifacts=("waviness", "normal_error"),
        uses_semantics=False,
        baseline_relevance="direct_baseline",
        notes="Strong geometric baseline.",
        url="https://example.org/paper_1",
    )
    assert LiteratureEntry.model_validate_json(lit.model_dump_json()) == lit

    floor = NoiseFloorRecord(
        regime=regime,
        metric_name="normal_angle_mean_deg",
        floor_value=0.25,
        method="bootstrap_sampling_repeat",
        n_repeats=5,
        dev_scene_ids=("s1", "s2"),
        git_commit="abc1234",
        timestamp_utc="2026-12-06T09:00:00+00:00",
    )
    assert NoiseFloorRecord.model_validate_json(floor.model_dump_json()) == floor

    # Confirm per_scene_metrics mismatch with scene_ids is rejected.
    bad_dict = json.loads(json_str)
    bad_dict["scene_ids"] = ["s1", "s3"]
    with pytest.raises(ValidationError):
        LedgerEntry.model_validate_json(json.dumps(bad_dict))


def test_adversarial_schema_rejects_nan_empty_provenance_and_single_repeat() -> None:
    with pytest.raises(ValidationError):
        BackboneProvenance(components=())

    with pytest.raises(ValidationError):
        ComputeProfile(
            setup_s=float("nan"),
            train_s=0.0,
            infer_s=1.0,
            total_s=1.0,
            peak_vram_gb=0.0,
        )

    with pytest.raises(ValidationError):
        SurfaceMetrics(
            accuracy_mean=float("inf"),
            accuracy_median=0.0,
            completeness_mean=0.0,
            completeness_median=0.0,
            chamfer_l1=0.0,
            f_score={"tau_0.01": 1.0},
            normal_angle_mean_deg=0.0,
            normal_angle_median_deg=0.0,
            normal_within_11_25_pct=100.0,
            normal_within_22_5_pct=100.0,
            boundary_accuracy_mean=0.0,
            boundary_f_score=1.0,
            scene_extent=1.0,
            n_pred_elements=10,
            n_gt_elements=10,
        )

    regime = RegimeKey(
        regime_id="r",
        backbone_id="b",
        view_protocol="k4",
        metric_family="surface_mesh",
    )
    with pytest.raises(ValidationError):
        NoiseFloorRecord(
            regime=regime,
            metric_name="chamfer_l1",
            floor_value=0.001,
            method="repeat",
            n_repeats=1,
            dev_scene_ids=("s1",),
            git_commit="abc",
            timestamp_utc="2026-12-06T09:00:00+00:00",
        )

    unsigned_metrics = SurfaceMetrics(
        accuracy_mean=0.01,
        accuracy_median=0.01,
        completeness_mean=0.01,
        completeness_median=0.01,
        chamfer_l1=0.01,
        f_score={"tau_0.01": 0.9},
        normal_angle_mean_deg=5.0,
        normal_angle_median_deg=4.0,
        normal_within_11_25_pct=90.0,
        normal_within_22_5_pct=98.0,
        boundary_accuracy_mean=0.01,
        boundary_f_score=0.85,
        scene_extent=1.0,
        n_pred_elements=100,
        n_gt_elements=100,
        normal_sign_mode="unsigned",
    )
    restored = SurfaceMetrics.model_validate_json(unsigned_metrics.model_dump_json())
    assert restored.normal_sign_mode == "unsigned"
