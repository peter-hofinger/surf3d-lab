# surf3d-lab

Autonomous 3D surface refinement research laboratory targeting SIGGRAPH 2027.

## Research Objective

Identify and rigorously falsify post-hoc surface refinement mechanisms for feed-forward multi-view 3D reconstruction across unseen scenes at modest compute—determining both what geometric/photometric mechanisms genuinely advance the surface-quality Pareto frontier and under what regimes semantic priors outperform the strongest matched-compute non-semantic baseline and null-cue controls.

## Repository Layout

```text
surf3d-lab/
├── pyproject.toml              # uv, Python >= 3.12, ruff, strict pyright, pytest
├── AGENTS.md                   # IMMUTABLE: governance, engineering, & anti-stagnation rules
├── program.md                  # IMMUTABLE: scientific protocol, Phase 0-2, sealed eval gate
├── scripts/
│   └── measure_env.py          # Hardware, storage budget, & read-only cache audit
├── src/surf3d/
│   ├── schema.py               # IMMUTABLE: strict Pydantic v2 models (zero Any)
│   ├── metrics.py              # IMMUTABLE: fast KD-tree surface/normal/boundary/CI primitives
│   ├── render.py               # IMMUTABLE: deterministic headless normal & error-heatmap renderer
│   ├── harness.py              # IMMUTABLE: disk guards, provenance, regime checks, eval gate
│   └── state.py                # IMMUTABLE: atomic I/O, append-only ledgers, deliverable builders
├── tests/                      # Unit & invariant verification suites
└── research/
    ├── environment.md          # Host hardware & cache inventory
    ├── regime_registry.json    # RegimeKey-bound noise floors & baselines
    ├── dev_log.jsonl           # Exploratory & control dev runs (append-only)
    ├── ledger.jsonl            # Single-shot sealed eval runs (append-only)
    ├── literature.jsonl        # Prior-art ledger with SIGGRAPH Dec 14, 2026 cut-off tags
    ├── diagnoses/              # Physical & visual artifact diagnoses
    └── visuals/                # Checksummed normal-shaded & error-map comparison plates
```

## Verification ("Done" Check)

Run the full verification suite cleanly with zero errors and zero warnings:

```bash
uv run ruff check --fix && uv run ruff format && uv run pyright && uv run pytest && uv run python -m surf3d.harness
```

Refresh the host hardware and cache audit at any time with:

```bash
uv run python scripts/measure_env.py
```

## Kicking Off Phase 0

1. Inspect [research/environment.md](research/environment.md) for verified hardware, storage budgets, and available read-only model caches.
2. Read [AGENTS.md](AGENTS.md) and [program.md](program.md).
3. Define your target `RegimeKey(regime_id, backbone_id, view_protocol, metric_family)` and execute Phase 0 (noise-floor measurement, visible surface error-bucket decomposition, strongest non-semantic baseline, deconfounded oracle ceilings, and human visual vetting plates) strictly on `split="dev"`.
