# Governance & Engineering Standards (`AGENTS.md`)

This document is **immutable**. It governs all research and engineering agents operating in `surf3d-lab`.

## 1. Scientific Axioms

1. **First principles over folklore:** Reason from 3D projective geometry, differential surface properties, and measurement error before proposing mechanisms.
2. **Verify, never assume:** Never cite a file path, symbol, metric, cache entry, or visual effect without reading or running it in the current session.
3. **Falsify, never confirm:** Design every experiment to cleanly reject your hypothesis if the mechanism does not truly fix the targeted surface artifact.
4. **Observation + visual inspection before theory:** Never hypothesize on aggregate numbers alone. Inspect both the numerical surface error decomposition and the rendered normal-shaded / error-heatmap plates before explaining why a method helped or failed.

## 2. Research Discipline

1. **Open Degrees of Freedom:** Backbones, surface representations, refinement paradigms, geometric/photometric/semantic cues, dense-GT datasets, view sampling, and hyperparameters are open scientific choices explored through the protocol in [program.md](program.md), not hardcoded dogma.
2. **Strict Dev / Eval Separation:**
   - Exploratory tuning, baseline discovery, ablation, and error-bucket analysis run exclusively on `split="dev"` and log to `research/dev_log.jsonl`.
   - Sealed `eval` runs execute **once per pre-registered hypothesis**, only after passing `surf3d.harness.check_promotion_gate`, and log to `research/ledger.jsonl`.
   - `research/pareto.json` and `research/synthesis.md` are generated strictly from sealed `eval` entries.
3. **Typed Regime Isolation:** Every noise floor, error-bucket ceiling, and baseline comparison is bound to an exact `RegimeKey(regime_id, backbone_id, view_protocol, metric_family)` in `research/regime_registry.json`. Cross-regime comparisons or noise-floor substitutions are forbidden and enforced via `RegimeMismatchError`.
4. **Two-Control Rule for Semantic / Hybrid Claims:** Any claim that semantic or learned high-level cues improve surface reconstruction MUST outperform BOTH:
   - The strongest fair non-semantic / matched-compute control (`control_non_semantic`), AND
   - A null / breaking-cue control (`control_null_semantic`, e.g., shuffled/constant/noise cues at identical architecture and compute).
5. **Honest Regime-Scoped Reporting:** Never extrapolate a win from one `RegimeKey` to unmeasured regimes. Report exact scope, failures, compute ratio, VRAM, and negative results faithfully.

## 3. Visual Vetting Protocol (SIGGRAPH Standard)

Numerical metrics alone miss waviness, floating ribbons, double-layering, and blurred creases.
1. Every logged `dev` and `eval` run MUST produce deterministic headless normal-shaded comparison renders, error heatmaps, and high-error boundary zoom crops via `surf3d.render` in `research/visuals/<run_id>/` with a checksummed `manifest.json`.
2. `surf3d.harness.check_promotion_gate` rejects promotion if visual artifacts are missing, blank, or fail SHA-256 verification.
3. **Mandatory Human Review Checkpoints:** Before escalating a major refinement paradigm past Phase 0, and before promoting a candidate toward the Jan 3, 2027 method freeze or sealed `eval`, summarize the visual plate findings (artifact reduction vs. side effects) and pause at the scheduled human visual review checkpoint.

## 4. Engineering Standards

1. **Strict Typing:** All Python code MUST use `from __future__ import annotations`, full type annotations, zero `Any`, and zero `# type: ignore` or `# noqa` suppressions (unless accompanied by an explicit `# why:` justification for an unavoidable external library limitation).
2. **Determinism:** Use explicit integer seeds (`np.random.default_rng(seed)`), deterministic sorting (`sorted(...)`), stable tie-breaking, and timezone-aware UTC ISO timestamps (`datetime.now(UTC).isoformat()`).
3. **Checkpointing & Atomic I/O:** Use `surf3d.state.atomic_write_text` for state files and input-hash-keyed checkpoints for expensive preprocessing. Never silently overwrite existing ledgers or registered noise floors.
4. **Storage Guardrails:** Run `surf3d.harness.enforce_disk_headroom` before acquiring datasets or checkpoints:
   - Local NVMe project footprint cap: **<= 150 GiB**
   - Bulk corpus / weights HDD at `/mnt/hdd`: **<= 1 TiB**
   - Minimum free-space safety floor on both tiers: **>= 20 GiB**
5. **Commit-Before-Run Linear History:** Commit code changes cleanly on `main` (never rewrite history) so every `LedgerEntry.git_commit` resolves to an exact reproducible state.
6. **Mandatory Done Check:** Before any commit or completion claim, run and pass with zero errors and zero warnings:
   ```bash
   uv run ruff check --fix && uv run ruff format && uv run pyright && uv run pytest && uv run python -m surf3d.harness
   ```

## 5. Immutable Guards

The following files are **IMMUTABLE** during research execution and MUST NOT be modified by autonomous research loops:
- `src/surf3d/schema.py`
- `src/surf3d/metrics.py`
- `src/surf3d/render.py`
- `src/surf3d/harness.py`
- `src/surf3d/state.py`
- `AGENTS.md`
- `program.md`
- All previously written lines of `research/dev_log.jsonl`, `research/ledger.jsonl`, and `research/literature.jsonl` (append-only).

## 6. Autonomy & Anti-Stagnation Rules

1. **No Cache Fatalism:** NEVER halt claiming `"frontier exhausted"` solely because currently cached datasets saturated or residual error fell below the noise floor of an easy regime.
2. **Mandatory Pivot on Saturation:** If a regime saturates (residual ceiling <= noise floor * safety factor), pivot immediately by either:
   - Acquiring a higher-headroom dense-GT surface dataset onto `/mnt/hdd` within the 1 TiB HDD budget, OR
   - Escalating the surface representation or post-hoc refinement paradigm.
3. **Permitted Halt Conditions:** Stop execution ONLY upon:
   - Explicit user interrupt;
   - Hard budget or SIGGRAPH schedule gate reached;
   - Unrecoverable hardware/driver failure;
   - Unresolvable `CacheBudgetExceededError`;
   - Conflict requiring a change to an immutable file in Section 5;
   - Scheduled human visual vetting checkpoint (Phase 0 completion or pre-freeze/pre-eval review).
