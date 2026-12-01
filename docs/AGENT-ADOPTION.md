# Agent Adoption Guide: Applying Specialist Workshop 4.0 to Any Host System

This guide shows a coding agent how to apply **Specialist Workshop 4.0** (`workshop/preflight.py`, `workshop/conformal.py`, `workshop/listwise_gbdt.py`, `workshop/set_cover_search.py`, `workshop/off_policy.py`, `workshop/slice_finder.py`, `workshop/program_composer.py`, `workshop/twin_memory.py`, `workshop/residual_ranker.py`, `workshop/cascade.py`, `workshop/counterfactual.py`, `workshop/verifier_train.py`, `workshop/multimodal.py`, `workshop/edge_export.py`, and `skills/`) to an existing deterministic planner, solver, or decision host.

---

## 1. Install the Companion Agent Skills

Copy the three portable skills into `~/.claude/skills/` or `~/.codex/skills/` (or sync via `skill-sync`):

```sh
cp -R skills/first-slice skills/counterfactual-data-engine skills/invariant-cascade-bakeoff ~/.claude/skills/
```

- **`first-slice`:** Scout existing host constraints -> define the 3-layer depth stack -> run sequential `Systems Builder -> Craft Finisher -> Blind Breaker` passes.
- **`counterfactual-data-engine`:** Instrument multi-step hosts to log leak-free candidate sets `(group_id, state_features, candidates[], admissible_flags, violation_codes, downstream_outcome, repair_traces)` and pass the Step-0 preflight gate.
- **`invariant-cascade-bakeoff`:** Separate deterministic pre/post constraint guards from learned candidate ranking, enforce the Information Ceiling Law, and benchmark every model against lookup-table and tree baselines on end-to-end replay.

---

## 2. Six-Step Recipe for an Existing Host Codebase

### Step 0 — Run Mandatory Preflight Refusal Gate (`python -m workshop.preflight`)
Before training *anything* or claiming any benchmark score, run `CascadePreflightAuditor` (`workshop/preflight.py`) against your dataset and cascade config. In bare-pipeline evaluation mode, always pass `--bare-pipeline` (or `--bare-program`), and use `--write-sanitized <out.jsonl>` (`auto_remediate_records`) to automatically pool multi-row `job_id` records, collapse equivalent candidates, and demote `> 2%` false-veto rules:

```sh
python -m workshop.preflight records.jsonl --bare-pipeline --report-slices
python -m workshop.preflight dirty_records.jsonl --bare-pipeline --write-sanitized clean_records.jsonl
```

`CascadePreflightAuditor` refuses (`exit 1` / `PreflightRefusalError`) on **9 stubborn-agent pathologies** (plus `EMPTY_RECORDS`):
1. **`INVERTED_CASCADE_ORDER`:** Placing a learned/uncertain tier above a weaker deterministic fallback instead of `T0 -> T0.5 -> T1 -> T2 -> Top-2 Assist`.
2. **`CANDIDATE_BLIND_FEATURES`:** Missing per-candidate descriptors (`candidate_features[cid]` or inline candidate dicts), `> 5%` multi-candidate records with zero intra-case variance across candidates, partial missing spatial patches, or identical spatial patches copied across every candidate.
3. **`OVER_ZEALOUS_GUARD_FALSE_VETO`:** Deterministic `ConstraintGuard` pre-rules, `post_invariants`, `post_verifier`, or their **combined** guard vetoing `> 2%` of verified ground-truth targets; demote soft preference rules out of `ConstraintGuard` into numeric/boolean ranking features.
4. **`CORRELATED_SUB_UNIT_SPLITTING`:** Unpooled multi-row `job_id` records or split predictions inside a job (refused even if `decision_unit='job'` is claimed until rows are actually pooled).
5. **`UNCOLLAPSED_EQUIVALENCE_CLASSES`:** Scoring duplicate candidate IDs that share an `equivalence_key` or `< 1.0 deg` `embedding_vec` (fix in one line with `collapse_equivalent_candidates(records)`).
6. **`TINY_DEV_MARGIN_OVERFITTING`:** Grid-searching float abstention thresholds on `< 15` dev groups instead of using parameter-free `CommitteeDisagreementGate`.
7. **`INFORMATION_CEILING_ESCALATION`:** Escalating to an expensive text tier (`T3` / LLM) that consumes the same saturated scalar features without `has_deterministic_verifier`, `has_per_candidate_spatial_patch`, or `has_top2_human_assist`.
8. **`CANDIDATE_SOURCE_LEAKAGE`:** Missing `candidate_source` or allowing `candidate_source='human_authored'` / `is_human_override_hint=True` entries into bare-pipeline candidate pools.
9. **`BARE_PIPELINE_SNAPSHOT_LEAKAGE`:** Trap D fail-closed hermetic provenance failures in `--bare-pipeline` mode (missing `input_provenance`, `grouping_source='human_snapshot'`, `stripped_human_stages=False`, `stripped_human_hints=False`, `upstream_source='human_snapshot'` without `allow_oracle_ablation=True`, `eval_join_key='job_id'` instead of `node_fingerprint`, or unverified `>= 80%` exact `1.0` Jaccard match to human stage boundaries).

### Step 1 — Reconstruct Counterfactual Episodes (Even From Final-Only Snapshots)
If historical archives only store finished human outputs rather than live decision traces:
1. Extract the raw problem inputs (before human edits) and run your pure deterministic candidate generator offline to emit `(state_features, candidates[1..K], incumbent_choice)`.
2. Match the finished human choice against `candidates[]` (`human_in_candidates` audit catches candidate-generator blind spots immediately).
3. Wherever `incumbent_choice != human_choice`, run your deterministic verifier / simulator on **both** choices to distinguish **objective rescues** (`incumbent` failed verification while `human_choice` passed) from **valid style ties** (both passed cleanly).
4. Also log any pre-commit choices rejected or unticked in UI preview so survivorship bias never hides obvious planner misses.

### Step 2 — Mine Failure & State-Aliasing Slices (`workshop/slice_finder.py`)
Before adding model capacity, run `ResidualFailureSliceMiner` (`python -m workshop.preflight records.jsonl --report-slices --predictions preds.jsonl`) to surface human-readable conjunction rules (`predicate`, `support`, `groups_affected >= 2`, `slice_error_rate`, `lift_vs_overall`, `aliasing_warning`):
- **`aliasing_warning == True` (`extract_missing_feature`):** Identical or near-identical `state_features` vectors systematically diverge in verified outcomes (or fuse a candidate-projected `16x16` / `32x32` spatial patch via `workshop/multimodal.py`).
- **`calibrate_conformal_multi_choice`:** Multiple verified choices tie cleanly inside the slice; route to `GroupSplitConformalSet` (`operator_card`) and train with `MultiValidListwiseBoostedRanker(zero_tie_penalty=True)`.

### Step 3 — Wrap Decisions in the Guard Sandwich (`ConstraintGuard`)
Never rely on model weights to enforce hard domain invariants:
1. **Pre-mask (`legal_actions`):** Remove inadmissible candidates in deterministic code *before* scoring, and verify via Step 0 that accumulated user-taught rules keep combined `false_veto_rate <= 2%`.
2. **Fail-closed pins:** Verify schema/feature version and policy hash before scoring; fall back safely on any mismatch, and represent missing downstream verification joins explicitly as `UNVERIFIED` rather than `0` errors.
3. **Post-verify + bounded ranked recovery:** Validate the top pick deterministically (`Top2BatchVerifier`). On uncertain margins, if Candidate #1 fails deterministic verification, automatically rescue with Candidate #2 from the ranked admissible list while logging structured `RepairPair`s (`VerifierRewardTrainer`); on genuine equivalent ties (`margin < 0.25`), emit a 1-click `Top2OperatorCard`.

### Step 4 — Run the Mandatory 4-Way End-to-End Bakeoff (`GroupWalkForwardSplit`)
Partition strictly by top-level `group_id` (plus `cutoff_ts` + outcome-horizon purging for time series) and compare four policies side-by-side on end-to-end completion:
0. Current deterministic `incumbent` rule
1. Empirical bucket lookup table
2. `< 0.1 ms` regularized decision tree (`Tier0LookupTree`)
3. Calibrated **Abstention Cascade** (`Tier 0 Lookup/Tree -> Tier 0.5 Twin Memory -> Tier 1 Verifier-Trained Specialist -> Tier 2 Multi-View Committee / Top-2 Assist` via `ThreeTierCascade` / `CommitteeDisagreementGate`)

When evaluating shadow disagreements against a pre-filled UI default, report **Override Rescue Rate** (rows where the operator changed `incumbent`) alongside headless verification ties to avoid status-quo inertia bias.

### Step 5 — Compile Winners to Zero-Dependency Edge Code (`edge_export.py`)
Once a cascade beats simpler baselines on held-out replay, compile it into a `< 50 KB` standalone `.mjs`, C99 `.h`, or stdlib `.py` module (`python -m workshop.edge_export`) and assert `100%` bit-exact parity against Python evaluation before shipping.

### Step 6 — Multi-Stage Causal Synthesis, `T0.5` Twin Memory & Residual Sizing
When composing multi-stage execution pipelines end-to-end (`workshop/program_composer.py`, `workshop/twin_memory.py`, `workshop/residual_ranker.py`):
1. **5-stage bare-pipeline composer (`FullProgramComposer`):** `SubgoalGrouper` (raw operator-graph clustering) -> `PrimarySkeletonSelector` -> `PrecedenceDAGGuard` (hard `must_precede` ordering) -> `ScopedStrategyCascade` (`T0` uncontended `HASH_LOCAL` lock + `Upstream-Confidence Guard` + `T0.5` `TwinRevisionMemory` + `T1` tree + `T2` `CommitteeDisagreementGate`) -> `ResidualDeltaRanker` -> `Top2BatchVerifier`.
2. **Out-of-Sample Dual Reporting (`evaluate_oracle_vs_free_running_lofo` & stage-level LOFO vs Chronological `T0.5`):** Always evaluate strictly out-of-sample (Leave-One-Family-Out with `2,000`-resample family bootstrap CI) vs **Chronological Stream + `T0.5` `TwinRevisionMemory`** (scale-normalized descriptor lookup enforcing `captured_at < query_ts` and matching `part_signature`).
3. **Information Ceiling Law:** Never escalate to a text LLM on saturated scalar summaries without at least one strictly richer signal (`has_deterministic_verifier`, `has_per_candidate_spatial_patch`, or `has_top2_human_assist`).
4. **Transient Jitter Filtering (`>= 0.6`) & Allocation-Band Equivalence (`[0.55, 1.35]`):** `ResidualDeltaRanker` filters transient telemetry jitter spikes (`< 0.6` normalized units) via `effective_structural_floor` before computing `threads_to_floor_ratio`, predicts relative delta classes (`KEEP_DEFAULT`, `STEP_DOWN_CONCURRENCY`, `EXPAND_MEMORY_QUOTA`), and pairs with `score_resource_equivalence` (enforcing `0.55 <= pred_threads / shipped_threads <= 1.35`).
5. **Dual Chain & Node-Equivalence Grading (`ProgramEditScorer`):** Compare `oracle_upstream` against `free_running` (with `Upstream-Confidence Guard`) and `naive_unprotected_t0`, grading on `node_fingerprint` equivalence, `must_precede_violations == 0`, `verifier_pass_rate == 1.0`, `Top-2` assist clicks, and `auto_rescued_violations`.

### Step 7 — Workshop 4.0: Conformal Sets, 2-Margin GBDT, Cohesive Search & Off-Policy DR
1. **Cluster-weighted split conformal sets (`GroupSplitConformalSet` in `workshop/conformal.py`):** When calibrating abstention across $N_{\text{eff}} \approx 30$ correlated groups of unequal size, weight each group equally ($w_{g,i} = \frac{1}{G \cdot n_g}$, $\tau = \frac{(G+1)(1-\alpha)}{G}$). `predict_set` emits singleton `auto_apply`, size `2–3` `operator_card`, or empty `ood_abstain` sets with guaranteed $P(y^* \in C(x)) \ge 1 - \alpha$ on unseen groups.
2. **Tie-aware 2-margin listwise GBDT (`MultiValidListwiseBoostedRanker` in `workshop/listwise_gbdt.py`):** Train multi-output Newton CART trees under a 2-margin Plackett-Luce objective (`chosen_clean > unchosen_verified_clean >> verified_illegal`, with `0` penalty across `objective_tie_actions` when `zero_tie_penalty=True`). Export directly to `< 50 KB` `.json`, `.py`, `.mjs`, and C99 `.h` via `compile_gbdt_edge` / `verify_gbdt_edge_parity` (or inside `ThreeTierCascade` via `python -m workshop.edge_export`).
3. **Cohesive set-cover & copy-on-write beam search (`workshop/set_cover_search.py`):** Use `CohesiveSetCoverPlanner` to cover atomic workload elements without splitting connected dependency components across configs, and `CopyOnWriteBeamSearch` (`CoWExecutionState.checkpoint() / fork()`) to run Lagrangian budget-constrained multi-step search with `0` prefix recomputations.
4. **Doubly-Robust shadow/suggest debiasing (`DoublyRobustCascadeEvaluator` in `workshop/off_policy.py`):** Pair a `10%` randomized `no_suggestion_control` arm with logged propensities to measure UI status-quo anchoring (`measure_anchoring_bias`) and report group-cross-fitted Doubly-Robust (`dr_estimate`), `SNIPS`, and clipped `IPS` lift with `group_id` cluster-bootstrap 95% CIs.
