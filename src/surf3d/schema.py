"""Immutable, strictly-typed schemas for surf3d-lab research logs, regimes, and gates."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MetricFamily = Literal["surface_mesh", "oriented_surfel"]
ComponentRole = Literal["backbone", "semantic", "refiner"]
CutoffStatus = Literal["pre_cutoff", "post_cutoff", "unknown"]
BaselineRelevance = Literal["direct_baseline", "related_mechanism", "background"]
HypothesisRole = Literal[
    "diagnostic",
    "baseline",
    "geometric_candidate",
    "semantic_candidate",
    "hybrid_candidate",
    "control_non_semantic",
    "control_null_semantic",
]
MetricDirection = Literal["lower_is_better", "higher_is_better"]
SplitName = Literal["dev", "eval"]
RunStatus = Literal[
    "supported",
    "unsupported",
    "inconclusive",
    "diagnostic",
    "baseline",
    "crashed",
]
AlignmentMode = Literal["none", "rigid_icp", "sim3_umeyama", "sim3_trimmed_icp"]
NormalSignMode = Literal["oriented", "unsigned"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_STRICT_CONFIG = ConfigDict(frozen=True, extra="forbid", strict=True)


def _require_non_empty(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-empty string")
    return stripped


def _require_finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return value


class RegimeKey(BaseModel):
    """Canonical key isolating noise floors, ceilings, and baselines by exact regime."""

    model_config = _STRICT_CONFIG

    regime_id: str
    backbone_id: str
    view_protocol: str
    metric_family: MetricFamily

    @field_validator("regime_id", "backbone_id", "view_protocol")
    @classmethod
    def _validate_part(cls, value: str) -> str:
        cleaned = _require_non_empty(value, "RegimeKey field")
        if "::" in cleaned:
            raise ValueError("RegimeKey fields must not contain '::'")
        return cleaned

    @property
    def canonical_key(self) -> str:
        """Deterministic canonical string key for JSON dictionaries."""
        return f"{self.regime_id}::{self.backbone_id}::{self.view_protocol}::{self.metric_family}"


class ComponentProvenance(BaseModel):
    """Training provenance of a single model or prior component."""

    model_config = _STRICT_CONFIG

    name: str
    role: ComponentRole
    train_datasets: tuple[str, ...]
    unknown_provenance: bool
    citation_or_url: str

    @field_validator("name", "citation_or_url")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        return _require_non_empty(value, "ComponentProvenance field")

    @field_validator("train_datasets")
    @classmethod
    def _validate_datasets(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_require_non_empty(item, "train_datasets item") for item in value)


class BackboneProvenance(BaseModel):
    """Full pipeline provenance across backbone, semantic priors, and refiner modules."""

    model_config = _STRICT_CONFIG

    components: tuple[ComponentProvenance, ...]

    @field_validator("components")
    @classmethod
    def _validate_non_empty_components(
        cls, value: tuple[ComponentProvenance, ...]
    ) -> tuple[ComponentProvenance, ...]:
        if not value:
            raise ValueError("BackboneProvenance.components must not be empty")
        return value


class NoiseFloorRecord(BaseModel):
    """Measured dev noise floor bound strictly to a single RegimeKey and metric."""

    model_config = _STRICT_CONFIG

    regime: RegimeKey
    metric_name: str
    floor_value: float
    method: str
    n_repeats: int
    dev_scene_ids: tuple[str, ...]
    git_commit: str
    timestamp_utc: str
    supersedes_reason: str | None = None

    @field_validator("metric_name", "method", "git_commit", "timestamp_utc")
    @classmethod
    def _validate_str(cls, value: str) -> str:
        return _require_non_empty(value, "NoiseFloorRecord field")

    @field_validator("floor_value")
    @classmethod
    def _validate_floor(cls, value: float) -> float:
        _require_finite(value, "floor_value")
        if value < 0.0:
            raise ValueError("floor_value must be >= 0.0")
        return value

    @field_validator("n_repeats")
    @classmethod
    def _validate_repeats(cls, value: int) -> int:
        if value < 1:
            raise ValueError("n_repeats must be >= 1")
        return value

    @field_validator("dev_scene_ids")
    @classmethod
    def _validate_scenes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("dev_scene_ids must not be empty")
        return tuple(_require_non_empty(s, "dev_scene_ids item") for s in value)


class SurfaceMetrics(BaseModel):
    """Surface-native geometry, normal orientation, and boundary quality metrics."""

    model_config = _STRICT_CONFIG

    accuracy_mean: float
    accuracy_median: float
    completeness_mean: float
    completeness_median: float
    chamfer_l1: float
    f_score: dict[str, float]
    normal_angle_mean_deg: float
    normal_angle_median_deg: float
    normal_within_11_25_pct: float
    normal_within_22_5_pct: float
    boundary_accuracy_mean: float
    boundary_f_score: float
    scene_extent: float
    n_pred_elements: int
    n_gt_elements: int
    normal_sign_mode: NormalSignMode = "oriented"

    @field_validator(
        "accuracy_mean",
        "accuracy_median",
        "completeness_mean",
        "completeness_median",
        "chamfer_l1",
        "boundary_accuracy_mean",
    )
    @classmethod
    def _validate_non_negative(cls, value: float) -> float:
        _require_finite(value, "distance metric")
        if value < 0.0:
            raise ValueError(f"distance metric must be >= 0.0, got {value}")
        return value

    @field_validator("f_score")
    @classmethod
    def _validate_f_score_map(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("f_score dictionary must not be empty")
        for key, score in value.items():
            _require_non_empty(key, "f_score key")
            _require_finite(score, f"f_score[{key}]")
            if not (0.0 <= score <= 1.0):
                raise ValueError(f"f_score[{key}] must be in [0.0, 1.0], got {score}")
        return value

    @field_validator("boundary_f_score")
    @classmethod
    def _validate_unit_interval(cls, value: float) -> float:
        _require_finite(value, "boundary_f_score")
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"boundary_f_score must be in [0.0, 1.0], got {value}")
        return value

    @field_validator("normal_angle_mean_deg", "normal_angle_median_deg")
    @classmethod
    def _validate_angle_deg(cls, value: float) -> float:
        _require_finite(value, "normal_angle_deg")
        if not (0.0 <= value <= 180.0):
            raise ValueError(f"normal_angle_deg must be in [0.0, 180.0], got {value}")
        return value

    @field_validator("normal_within_11_25_pct", "normal_within_22_5_pct")
    @classmethod
    def _validate_pct(cls, value: float) -> float:
        _require_finite(value, "normal percentage")
        if not (0.0 <= value <= 100.0):
            raise ValueError(f"normal percentage must be in [0.0, 100.0], got {value}")
        return value

    @field_validator("scene_extent")
    @classmethod
    def _validate_extent(cls, value: float) -> float:
        _require_finite(value, "scene_extent")
        if value <= 0.0:
            raise ValueError(f"scene_extent must be > 0.0, got {value}")
        return value

    @field_validator("n_pred_elements", "n_gt_elements")
    @classmethod
    def _validate_positive_count(cls, value: int) -> int:
        if value <= 0:
            raise ValueError(f"element count must be > 0, got {value}")
        return value

    def extract_metric(self, metric_name: str) -> float:
        """Return a scalar metric value by field name or 'f_score.<tau_key>'."""
        if metric_name.startswith("f_score."):
            tau_key = metric_name.split(".", 1)[1]
            if tau_key not in self.f_score:
                raise KeyError(f"Unknown f_score threshold key: {tau_key!r}")
            return self.f_score[tau_key]
        scalar_map: dict[str, float] = {
            "accuracy_mean": self.accuracy_mean,
            "accuracy_median": self.accuracy_median,
            "completeness_mean": self.completeness_mean,
            "completeness_median": self.completeness_median,
            "chamfer_l1": self.chamfer_l1,
            "normal_angle_mean_deg": self.normal_angle_mean_deg,
            "normal_angle_median_deg": self.normal_angle_median_deg,
            "normal_within_11_25_pct": self.normal_within_11_25_pct,
            "normal_within_22_5_pct": self.normal_within_22_5_pct,
            "boundary_accuracy_mean": self.boundary_accuracy_mean,
            "boundary_f_score": self.boundary_f_score,
        }
        if metric_name not in scalar_map:
            raise KeyError(f"Unsupported metric_name: {metric_name!r}")
        return scalar_map[metric_name]


class ComputeProfile(BaseModel):
    """Wall-clock timing and peak GPU VRAM profile for a run."""

    model_config = _STRICT_CONFIG

    setup_s: float
    train_s: float
    infer_s: float
    total_s: float
    peak_vram_gb: float

    @field_validator("setup_s", "train_s", "infer_s", "total_s", "peak_vram_gb")
    @classmethod
    def _validate_non_neg(cls, value: float) -> float:
        _require_finite(value, "ComputeProfile field")
        if value < 0.0:
            raise ValueError(f"ComputeProfile values must be >= 0.0, got {value}")
        return value


class VisualArtifactManifest(BaseModel):
    """Checksummed manifest of deterministic headless comparison renders."""

    model_config = _STRICT_CONFIG

    run_id: str
    output_dir: str
    render_files: tuple[str, ...]
    sha256_by_file: dict[str, str]
    camera_spec_hash: str

    @field_validator("run_id", "output_dir")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        return _require_non_empty(value, "VisualArtifactManifest field")

    @field_validator("camera_spec_hash")
    @classmethod
    def _validate_cam_hash(cls, value: str) -> str:
        if not _SHA256_RE.match(value):
            raise ValueError("camera_spec_hash must be a 64-char lowercase hex sha256")
        return value

    @model_validator(mode="after")
    def _validate_files_and_hashes(self) -> VisualArtifactManifest:
        if not self.render_files:
            raise ValueError("render_files must not be empty")
        if set(self.render_files) != set(self.sha256_by_file.keys()):
            raise ValueError("sha256_by_file keys must match render_files exactly")
        for filename, digest in self.sha256_by_file.items():
            _require_non_empty(filename, "render file name")
            if not _SHA256_RE.match(digest):
                raise ValueError(f"Invalid sha256 digest for {filename!r}: {digest!r}")
        return self


class LiteratureEntry(BaseModel):
    """Structured prior-art record with SIGGRAPH Dec 14, 2026 cutoff classification."""

    model_config = _STRICT_CONFIG

    paper_id: str
    title: str
    authors: str
    venue_or_arxiv: str
    pub_date: str
    siggraph_cutoff_status: CutoffStatus
    mechanism_family: str
    targeted_artifacts: tuple[str, ...]
    uses_semantics: bool
    baseline_relevance: BaselineRelevance
    notes: str
    url: str

    @field_validator(
        "paper_id",
        "title",
        "authors",
        "venue_or_arxiv",
        "pub_date",
        "mechanism_family",
        "notes",
        "url",
    )
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        return _require_non_empty(value, "LiteratureEntry field")

    @field_validator("targeted_artifacts")
    @classmethod
    def _validate_artifacts(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("targeted_artifacts must not be empty")
        return tuple(_require_non_empty(item, "targeted_artifacts item") for item in value)


class HypothesisPreReg(BaseModel):
    """Pre-registered hypothesis specification before execution."""

    model_config = _STRICT_CONFIG

    hypothesis_id: str
    regime: RegimeKey
    role: HypothesisRole
    targeted_bucket: str
    prediction: str
    direction: MetricDirection
    primary_metric: str
    min_expected_delta: float
    falsification_criterion: str
    prior_art_ids: tuple[str, ...]
    non_semantic_control_id: str | None
    null_control_id: str | None

    @field_validator(
        "hypothesis_id",
        "targeted_bucket",
        "prediction",
        "primary_metric",
        "falsification_criterion",
    )
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        return _require_non_empty(value, "HypothesisPreReg field")

    @field_validator("min_expected_delta")
    @classmethod
    def _validate_delta(cls, value: float) -> float:
        _require_finite(value, "min_expected_delta")
        if value < 0.0:
            raise ValueError("min_expected_delta must be >= 0.0")
        return value

    @field_validator("prior_art_ids")
    @classmethod
    def _validate_prior_art(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_require_non_empty(pid, "prior_art_id") for pid in value)


class LedgerEntry(BaseModel):
    """Immutable run log entry for dev_log.jsonl or sealed ledger.jsonl."""

    model_config = _STRICT_CONFIG

    run_id: str
    split: SplitName
    prereg: HypothesisPreReg
    git_commit: str
    config_hash: str
    scene_ids: tuple[str, ...]
    per_scene_metrics: dict[str, SurfaceMetrics]
    aggregate_metrics: SurfaceMetrics
    compute: ComputeProfile
    provenance: BackboneProvenance
    visual_manifest: VisualArtifactManifest | None
    status: RunStatus
    physical_diagnosis: str
    timestamp_utc: str

    @field_validator("run_id", "git_commit", "config_hash", "physical_diagnosis", "timestamp_utc")
    @classmethod
    def _validate_non_empty(cls, value: str) -> str:
        return _require_non_empty(value, "LedgerEntry field")

    @field_validator("scene_ids")
    @classmethod
    def _validate_scene_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("scene_ids must not be empty")
        cleaned = tuple(_require_non_empty(sid, "scene_id") for sid in value)
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("scene_ids must be unique")
        return cleaned

    @model_validator(mode="after")
    def _validate_scene_map(self) -> LedgerEntry:
        if set(self.per_scene_metrics.keys()) != set(self.scene_ids):
            raise ValueError("per_scene_metrics keys must match scene_ids exactly")
        return self


class GateCheckItem(BaseModel):
    """Single named boolean predicate in a PromotionGateReport."""

    model_config = _STRICT_CONFIG

    name: str
    passed: bool
    detail: str


class PromotionGateReport(BaseModel):
    """Structured pass/fail report produced by the margin-buffered eval gate."""

    model_config = _STRICT_CONFIG

    passed: bool
    candidate_run_id: str
    non_semantic_control_run_id: str
    null_control_run_id: str | None
    regime: RegimeKey
    primary_metric: str
    dev_compute_ratio: float
    dev_compute_margin: float
    effect_vs_non_semantic: float
    required_floor_threshold: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    win_rate_vs_non_semantic: float
    win_rate_vs_null: float | None
    checks: tuple[GateCheckItem, ...]
    reasons: tuple[str, ...]


class RegimeRegistry(BaseModel):
    """Persistent registry keyed by RegimeKey.canonical_key."""

    model_config = _STRICT_CONFIG

    schema_version: str = "1.0"
    noise_floors: dict[str, NoiseFloorRecord] = Field(default_factory=dict)
    history: tuple[NoiseFloorRecord, ...] = ()
    error_bucket_ceilings: dict[str, dict[str, float]] = Field(default_factory=dict)
    strongest_non_semantic_baselines: dict[str, str] = Field(default_factory=dict)
