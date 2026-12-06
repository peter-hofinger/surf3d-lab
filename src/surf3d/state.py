"""Atomic I/O, append-only ledgers, regime registry, and deterministic deliverables."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

from surf3d.schema import (
    LedgerEntry,
    LiteratureEntry,
    NoiseFloorRecord,
    RegimeKey,
    RegimeRegistry,
    SplitName,
)


class StateError(RuntimeError):
    """Base exception for research ledger and registry state violations."""


class SplitRoutingError(StateError):
    """Raised when an entry is routed to the wrong split ledger file."""


class DuplicateEntryError(StateError):
    """Raised when appending an entry with an already-recorded identifier."""


class NonMonotonicTimestampError(StateError):
    """Raised when appending an entry whose UTC timestamp precedes the last entry."""


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a unique temp sibling, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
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


def _parse_utc(ts: str) -> datetime:
    normalized = ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp_utc must include timezone offset or 'Z': {ts!r}")
    return parsed


def _expected_split_for_path(path: Path) -> SplitName | None:
    name = path.name
    if name == "dev_log.jsonl":
        return "dev"
    if name == "ledger.jsonl":
        return "eval"
    return None


def load_ledger(path: Path) -> list[LedgerEntry]:
    """Load and validate all entries from a JSONL ledger file."""
    if not path.is_file():
        return []
    raw_text = path.read_text(encoding="utf-8")
    entries: list[LedgerEntry] = []
    for line_num, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            entries.append(LedgerEntry.model_validate_json(stripped))
        except Exception as exc:
            raise StateError(f"Corrupt ledger line {line_num} in {path}: {exc}") from exc
    return entries


def append_ledger_entry(path: Path, entry: LedgerEntry) -> None:
    """Append a LedgerEntry to a split-matched JSONL ledger atomically without altering history."""
    expected_split = _expected_split_for_path(path)
    if expected_split is not None and entry.split != expected_split:
        raise SplitRoutingError(
            f"Refusing to write split={entry.split!r} into {path.name} "
            f"(requires split={expected_split!r})"
        )

    existing_raw = path.read_text(encoding="utf-8") if path.is_file() else ""
    existing = load_ledger(path)

    for prev in existing:
        if prev.split != entry.split:
            raise SplitRoutingError(
                f"Mixed splits detected in {path}: existing={prev.split!r}, new={entry.split!r}"
            )
        if prev.run_id == entry.run_id:
            raise DuplicateEntryError(f"Duplicate run_id {entry.run_id!r} in {path}")
        if entry.split == "eval" and prev.prereg.hypothesis_id == entry.prereg.hypothesis_id:
            raise DuplicateEntryError(
                f"Sealed eval already recorded for hypothesis_id {entry.prereg.hypothesis_id!r} "
                "(single-shot policy)"
            )

    new_dt = _parse_utc(entry.timestamp_utc)
    if existing:
        last_dt = _parse_utc(existing[-1].timestamp_utc)
        if new_dt < last_dt:
            raise NonMonotonicTimestampError(
                f"timestamp_utc {entry.timestamp_utc!r} precedes previous "
                f"{existing[-1].timestamp_utc!r}"
            )

    new_line = entry.model_dump_json() + "\n"
    if existing_raw and not existing_raw.endswith("\n"):
        new_content = existing_raw + "\n" + new_line
    else:
        new_content = existing_raw + new_line
    atomic_write_text(path, new_content)


def load_literature(path: Path) -> list[LiteratureEntry]:
    """Load and validate all entries from literature.jsonl."""
    if not path.is_file():
        return []
    raw_text = path.read_text(encoding="utf-8")
    entries: list[LiteratureEntry] = []
    for line_num, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            entries.append(LiteratureEntry.model_validate_json(stripped))
        except Exception as exc:
            raise StateError(f"Corrupt literature line {line_num} in {path}: {exc}") from exc
    return entries


def append_literature_entry(path: Path, entry: LiteratureEntry) -> None:
    """Append a LiteratureEntry to literature.jsonl with duplicate paper_id protection."""
    existing_raw = path.read_text(encoding="utf-8") if path.is_file() else ""
    existing = load_literature(path)
    for prev in existing:
        if prev.paper_id == entry.paper_id:
            raise DuplicateEntryError(f"Duplicate paper_id {entry.paper_id!r} in {path}")

    new_line = entry.model_dump_json() + "\n"
    if existing_raw and not existing_raw.endswith("\n"):
        new_content = existing_raw + "\n" + new_line
    else:
        new_content = existing_raw + new_line
    atomic_write_text(path, new_content)


def load_regime_registry(registry_path: Path) -> RegimeRegistry:
    """Load and validate research/regime_registry.json (or return empty registry if absent)."""
    if not registry_path.is_file():
        return RegimeRegistry()
    return RegimeRegistry.model_validate_json(registry_path.read_text(encoding="utf-8"))


def noise_floor_storage_key(regime: RegimeKey, metric_name: str) -> str:
    """Return canonical registry key for a (RegimeKey, metric_name) pair."""
    return f"{regime.canonical_key}::{metric_name}"


def register_noise_floor(registry_path: Path, record: NoiseFloorRecord) -> RegimeRegistry:
    """Register a RegimeKey-bound noise floor, refusing silent overwrites."""
    registry = load_regime_registry(registry_path)
    key = noise_floor_storage_key(record.regime, record.metric_name)

    floors = dict(registry.noise_floors)
    history = list(registry.history)

    if key in floors:
        reason = record.supersedes_reason.strip() if record.supersedes_reason is not None else ""
        if not reason:
            raise DuplicateEntryError(
                f"Noise floor for {key!r} already exists; provide non-empty supersedes_reason "
                "to supersede it."
            )
        history.append(floors[key])

    floors[key] = record
    updated = RegimeRegistry(
        schema_version=registry.schema_version,
        noise_floors=floors,
        history=tuple(history),
        error_bucket_ceilings=registry.error_bucket_ceilings,
        strongest_non_semantic_baselines=registry.strongest_non_semantic_baselines,
    )
    atomic_write_text(registry_path, updated.model_dump_json(indent=2) + "\n")
    return updated


def _is_pareto_dominated(
    point: tuple[float, float, float, float],
    others: list[tuple[float, float, float, float]],
) -> bool:
    """Return True if another entry dominates (total_s, chamfer_l1, normal_deg, -boundary_f)."""
    t, ch, norm, neg_bf = point
    for ot, och, onorm, oneg_bf in others:
        if (ot <= t and och <= ch and onorm <= norm and oneg_bf <= neg_bf) and (
            ot < t or och < ch or onorm < norm or oneg_bf < neg_bf
        ):
            return True
    return False


def update_deliverables(
    ledger_path: Path,
    literature_path: Path,
    out_dir: Path,
) -> tuple[Path, Path, Path]:
    """Deterministically generate pareto.json, synthesis.md, and literature.md."""
    eval_entries = load_ledger(ledger_path)
    for entry in eval_entries:
        if entry.split != "eval":
            raise SplitRoutingError(
                "update_deliverables requires sealed eval entries only; "
                f"found split={entry.split!r}"
            )

    grouped: dict[str, list[LedgerEntry]] = {}
    for entry in eval_entries:
        rkey = entry.prereg.regime.canonical_key
        grouped.setdefault(rkey, []).append(entry)

    pareto_payload: dict[str, list[dict[str, object]]] = {}
    for rkey in sorted(grouped.keys()):
        entries = [e for e in grouped[rkey] if e.status != "crashed"]
        coords = [
            (
                e.compute.total_s,
                e.aggregate_metrics.chamfer_l1,
                e.aggregate_metrics.normal_angle_mean_deg,
                -e.aggregate_metrics.boundary_f_score,
            )
            for e in entries
        ]
        frontier: list[dict[str, object]] = []
        for idx, entry in enumerate(entries):
            others = [coords[j] for j in range(len(entries)) if j != idx]
            if not _is_pareto_dominated(coords[idx], others):
                frontier.append(
                    {
                        "run_id": entry.run_id,
                        "hypothesis_id": entry.prereg.hypothesis_id,
                        "role": entry.prereg.role,
                        "status": entry.status,
                        "total_s": entry.compute.total_s,
                        "peak_vram_gb": entry.compute.peak_vram_gb,
                        "chamfer_l1": entry.aggregate_metrics.chamfer_l1,
                        "normal_angle_mean_deg": entry.aggregate_metrics.normal_angle_mean_deg,
                        "boundary_accuracy_mean": entry.aggregate_metrics.boundary_accuracy_mean,
                        "boundary_f_score": entry.aggregate_metrics.boundary_f_score,
                        "f_score": entry.aggregate_metrics.f_score,
                    }
                )
        frontier.sort(key=lambda item: float(str(item["total_s"])))
        pareto_payload[rkey] = frontier

    out_dir.mkdir(parents=True, exist_ok=True)
    pareto_path = out_dir / "pareto.json"
    atomic_write_text(
        pareto_path,
        json.dumps({"regimes": pareto_payload}, indent=2, sort_keys=True) + "\n",
    )

    synth_lines: list[str] = [
        "# Sealed Eval Synthesis",
        "",
        "Auto-generated strictly from sealed `eval` entries in `ledger.jsonl`.",
        "",
    ]
    if not grouped:
        synth_lines.append("_No sealed `eval` runs recorded yet._")
    else:
        for rkey in sorted(grouped.keys()):
            synth_lines.append(f"## Regime: `{rkey}`")
            synth_lines.append("")
            synth_lines.append(
                "| Run ID | Role | Status | Chamfer L1 | Normal Mean (deg) | "
                "Boundary Acc | Boundary F | Total (s) | VRAM (GiB) |"
            )
            synth_lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for e in grouped[rkey]:
                m = e.aggregate_metrics
                synth_lines.append(
                    f"| `{e.run_id}` | `{e.prereg.role}` | `{e.status}` | "
                    f"{m.chamfer_l1:.6f} | {m.normal_angle_mean_deg:.2f} | "
                    f"{m.boundary_accuracy_mean:.6f} | {m.boundary_f_score:.4f} | "
                    f"{e.compute.total_s:.2f} | {e.compute.peak_vram_gb:.2f} |"
                )
            synth_lines.append("")
    synthesis_path = out_dir / "synthesis.md"
    atomic_write_text(synthesis_path, "\n".join(synth_lines) + "\n")

    lit_entries = load_literature(literature_path)
    lit_lines: list[str] = [
        "# Literature Ledger",
        "",
        "Auto-generated from `literature.jsonl` (SIGGRAPH 2027 published cut-off: Dec 14, 2026).",
        "",
    ]
    if not lit_entries:
        lit_lines.append("_No literature entries recorded yet._")
    else:
        by_family: dict[str, list[LiteratureEntry]] = {}
        for item in lit_entries:
            by_family.setdefault(item.mechanism_family, []).append(item)
        for family in sorted(by_family.keys()):
            lit_lines.append(f"## Mechanism Family: `{family}`")
            lit_lines.append("")
            lit_lines.append(
                "| Paper ID | Title | Venue / arXiv | Pub Date | Cut-off Status | "
                "Semantics | Relevance | Targeted Artifacts |"
            )
            lit_lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for item in sorted(by_family[family], key=lambda x: x.paper_id):
                artifacts = ", ".join(item.targeted_artifacts)
                lit_lines.append(
                    f"| `{item.paper_id}` | [{item.title}]({item.url}) | "
                    f"{item.venue_or_arxiv} | {item.pub_date} | "
                    f"`{item.siggraph_cutoff_status}` | "
                    f"{'yes' if item.uses_semantics else 'no'} | "
                    f"`{item.baseline_relevance}` | {artifacts} |"
                )
            lit_lines.append("")
    literature_md_path = out_dir / "literature.md"
    atomic_write_text(literature_md_path, "\n".join(lit_lines) + "\n")

    return pareto_path, synthesis_path, literature_md_path
