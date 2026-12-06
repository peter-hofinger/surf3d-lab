# Research Protocol (`program.md`)

This document is **immutable**. It defines the scientific objective, schedule, constraints, and multi-phase execution protocol for `surf3d-lab`.

## 1. Mission, Research Question & Hard Schedule

- **Target Venue:** SIGGRAPH 2027 (Technical Papers)
- **Milestones (Current Date: Dec 6, 2026):**
  - **Dec 14, 2026:** Published prior-work cut-off (all works before/after this date MUST be classified accurately in `research/literature.jsonl`).
  - **Jan 3, 2027:** Internal method freeze target.
  - **Jan 21, 2027:** Submission form deadline (title, abstract, authors).
  - **Jan 28, 2027:** Full paper, representative image, and supplemental video deadline.
- **Core Research Question:**
  *What post-hoc surface refinement mechanism most effectively fixes visible surface artifacts of feed-forward multi-view 3D reconstruction across unseen scenes at modest compute, and under what regimes do semantic cues genuinely improve surface quality over the strongest non-semantic post-hoc refinement at matched compute and data?*
- **Dual Scientific Mandate:**
  1. **Constructive graphics velocity:** Any principled post-hoc mechanism (geometric, photometric, semantic, or hybrid) that demonstrably fixes visible surface artifacts and advances the surface-quality vs. compute Pareto frontier is a first-class contribution.
  2. **Strict falsification discipline:** Every proposed component—especially semantic or high-level prior guidance—must earn its place via pre-registered hypotheses, exact regime comparability, registered noise floors, and the two-control rule.

## 2. Repository Artifacts

| Artifact | Purpose | Mutability |
| --- | --- | --- |
| `research/environment.md` | Measured host CPU/RAM/GPU/disk & read-only cache audit | Updated via `scripts/measure_env.py` |
| `research/regime_registry.json` | Typed `RegimeKey` noise floors, bucket ceilings, strongest baselines | Managed via `surf3d.state` |
| `research/literature.jsonl` | Structured prior-art ledger with SIGGRAPH cut-off classification | Append-only via `surf3d.state` |
| `research/literature.md` | Auto-generated table grouped by mechanism family & cut-off status | Auto-generated |
| `research/research_map.md` | Three-tier prioritized map of surface error buckets & hypotheses | Updated in Phase 1/2 |
| `research/dev_log.jsonl` | All Phase 0–2 exploratory, ablation, and control `dev` runs | Append-only via `surf3d.state` |
| `research/ledger.jsonl` | Single-shot sealed `eval` results post-promotion gate | Append-only via `surf3d.state` |
| `research/diagnoses/` | Per-run physical + visual artifact diagnoses | Appended per run |
| `research/visuals/<run_id>/` | Normal-shaded plates, error heatmaps, boundary crops, `manifest.json` | Immutable per run |
| `research/pareto.json` | Sealed `eval` Pareto frontier per `RegimeKey` | Auto-generated |
| `research/synthesis.md` | Sealed `eval` summary tables per `RegimeKey` | Auto-generated |

## 3. Open Degrees of Freedom

To preserve methodological purity, `program.md` fixes **rules of evidence**, never implementation choices. The following remain open Degrees of Freedom driven by empirical observations and visual inspection:
- **Feed-forward 3D reconstruction backbones** (any feed-forward multi-view predictor whose training provenance can be certified against eval benchmarks).
- **Surface representations** (triangle meshes, TSDF/neural fields, oriented surfels/Gaussians, or depth-normal maps lifted to continuous surfaces).
- **Post-hoc refinement paradigms** (local/non-local geometric filtering, normal-depth integration, multi-view photometric/feature consistency optimization, learned residual refinement, test-time adaptation, or hybrid cascades).
- **Geometric, photometric, and semantic cues** (surface curvature, confidence, view-ray residuals, appearance gradients, boundary/material/object/part priors).
- **Dense-GT evaluation datasets** (any benchmark with high-resolution ground-truth surface geometry and normals that fits within storage guardrails and is strictly disjoint from component training data).
- **View sampling protocols & hyperparameters** (sparse vs. dense view counts, camera baselines, sample counts, optimization schedules).

## 4. Four Non-Negotiable Constraints

1. **Zero-shot provenance:** Every `eval` run MUST pass `surf3d.harness.verify_eval_unseen`. Any component with `unknown_provenance=True` or dataset/scene overlap with the eval benchmark is rejected with `ContaminationError`.
2. **Exact comparability:** Paired comparisons MUST share the exact `RegimeKey`, identical `scene_ids`, deterministic sampling seeds, and identical alignment protocol (`surf3d.metrics.resolve_alignment`).
3. **Margin-buffered sealed `eval`:** Sealed `eval` is single-shot per hypothesis and mechanically gated by `surf3d.harness.check_promotion_gate` (strict compute safety margin on `dev` strictly below the `eval` compute cap, `RegimeKey` noise floor cleared with safety factor, 95% paired bootstrap CI excluding zero, strict majority of `dev` scenes improved against every required control, zero cross-regime regression beyond noise floor, and verified non-blank visual artifacts).
4. **Lean execution without cache fatalism:** Operate within the host GPU/RAM/NVMe/HDD budgets (`enforce_disk_headroom`). Never treat a small or saturated cached benchmark as the end of the frontier; acquire higher-headroom dense-GT data onto bulk HDD or escalate surface representation/paradigm when headroom collapses.

## 5. Standard Run Protocol

Every experiment (dev or eval) MUST follow this sequence:
1. **Pre-register:** Construct a `HypothesisPreReg` referencing `RegimeKey`, targeted surface error bucket, direction, `primary_metric`, `min_expected_delta`, `falsification_criterion`, linked `prior_art_ids` from `research/literature.jsonl`, and required control IDs.
2. **Commit before run:** Ensure code changes pass the full Done check and are committed so `git_commit` is exact.
3. **Execute & Score:** Run via `surf3d.harness` using deterministic `surf3d.metrics` primitives (accuracy, completeness, L1 Chamfer, multi-threshold F-scores, normal angular errors, boundary-zone metrics, compute profile).
4. **Render Visuals:** Generate standardized comparison plates and `manifest.json` via `surf3d.render`.
5. **Log & Diagnose:** Append atomically via `surf3d.state` (`dev` -> `dev_log.jsonl`; `eval` -> `ledger.jsonl`) and record a physical + visual diagnosis in `research/diagnoses/`.

## 6. Execution Phases

### Phase 0: Surface Baseline Anatomy (Time-Boxed)
For each chosen `(dataset, backbone, view_protocol, metric_family)` `RegimeKey`:
1. **Measure & Register Noise Floor:** Quantify run-to-run / sampling / alignment variance on `dev` and register in `research/regime_registry.json` via `register_noise_floor`.
2. **Decompose Visible Surface Error Buckets:** Quantify and visually classify failure modes on raw backbone predictions:
   - High-frequency surface noise / waviness
   - Surface normal orientation / smoothness error
   - Inter-view seams, ghosting, and double-layering
   - Occlusion and geometric boundary bleeding
   - Specular / textureless / planar surface breakdown
   - Missing surface coverage / holes
3. **Measure Free Geometric Signals:** Audit intrinsic signals already available without external learned priors (multi-view reprojection/depth consistency, backbone confidence, ray-grazing angle, local normal-position residual).
4. **Establish Strongest Non-Semantic Post-Hoc Baseline:** Implement and tune (via scene-disjoint `dev` cross-validation) the strongest fair non-semantic post-hoc refinement baseline for the regime.
5. **Measure Deconfounded Oracle Ceilings:** Measure upper-bound headroom per error bucket (e.g., GT-normal integration ceiling, GT-boundary-preserving filtering ceiling, GT-correspondence alignment ceiling) to locate where true signal remains above the noise floor.
6. **Human Visual Vetting Checkpoint:** Dump baseline comparison plates to `research/visuals/` and present visual anatomy findings for human vetting before locking Phase 1 priorities.

### Phase 1: Three-Tier Research Map & Literature Saturation
1. **Mandatory Literature Saturation:** Populate `research/literature.jsonl` covering relevant published and preprint mechanisms across every open surface error bucket. Accurately classify `siggraph_cutoff_status` (`pre_cutoff` vs `post_cutoff` relative to **Dec 14, 2026**), `uses_semantics`, `mechanism_family`, and `baseline_relevance`. Regenerate `research/literature.md`.
2. **Three-Tier Research Map:** Build `research/research_map.md` organizing candidate mechanisms into:
   - *Tier 1 (High-leverage geometric/photometric post-hoc refinements)*
   - *Tier 2 (Targeted boundary/planar/confidence-aware structural refinements)*
   - *Tier 3 (Semantic/material/part-guided or hybrid refinements subject to two-control falsification)*
3. **Prioritization Score:** Rank hypotheses by:
   `(Visual & Surface Impact * Novelty * Plausibility) / Cost to Falsify`

### Phase 2: Constructive + Falsification Dual Loop
1. Climb the complexity ladder strictly where both visual plates and deconfounded oracle ceilings confirm meaningful headroom above the `RegimeKey` noise floor.
2. **Constructive Track:** Any non-semantic geometric/photometric refinement that beats the current strongest non-semantic baseline and passes the `dev` gate advances the frontier (and upon single-shot `eval` confirmation becomes the **new strongest non-semantic baseline** that subsequent mechanisms must beat).
3. **Semantic / Hybrid Track (Two-Control Rule):** Every semantic or hybrid hypothesis MUST be tested on `dev` against both the current strongest non-semantic baseline (`control_non_semantic`) and a null/breaking-cue control (`control_null_semantic`) before seeking promotion.
4. **Method Freeze & Eval Checkpoints:** Conduct a scheduled human visual review of `dev` plates prior to promoting major paradigms to sealed `eval` and prior to the **Jan 3, 2027** method freeze.

## 7. Sealed `eval` Gate

Promotion from `dev` to sealed `eval` is blocked unless `surf3d.harness.check_promotion_gate` passes **all** checks:
1. Exact `RegimeKey` match and identical `scene_ids` across paired `dev` runs.
2. Exact `RegimeKey` noise floor registered and exceeded by the safety-buffered factor.
3. Paired 95% bootstrap CI over `dev` scenes excludes zero in the pre-registered direction.
4. Strict majority (`> 50%`) of held-out `dev` scenes improved against every required control.
5. `dev` compute ratio strictly within the buffered `dev` compute margin (providing headroom beneath the sealed `eval` compute cap).
6. Two-control satisfaction for `semantic_candidate` / `hybrid_candidate` roles.
7. Zero regression beyond the respective `RegimeKey` noise floor on any tracked regime.
8. Verified, non-blank, SHA-256-matched visual comparison plates in `research/visuals/<run_id>/`.
9. Non-empty `prior_art_ids` verified against `research/literature.jsonl` (rejecting phantom IDs) for candidate roles.
