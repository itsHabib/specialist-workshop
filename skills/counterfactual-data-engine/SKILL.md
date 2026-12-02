---
name: counterfactual-data-engine
description: Instrument multi-step planners, solvers, or decision hosts to log leak-free counterfactual candidate sets, constraint-violation repair pairs, and group-split datasets for training specialist ranking and decision models.
---

# Counterfactual Data Engine

Turn a multi-step solver, planner, or decision host into a clean training-data generator for specialist models—avoiding the classic failures of naive behavioral cloning, leaked snapshots, and zero-variance candidate tables.

## 0. Mandatory Step 0 — Run Preflight Refusal Gate (`python -m workshop.preflight`)

Before training any ranker or reporting metrics, validate the dataset with `CascadePreflightAuditor`:

```sh
python -m workshop.preflight <records.jsonl> --bare-pipeline --report-slices
```

The preflight gate enforces four dataset laws up front:
1. **Per-candidate descriptor variance (`CANDIDATE_BLIND_FEATURES`):** Multi-candidate records must provide per-candidate projected features (`candidate_features[cid]` or inline candidate dicts with `uncontended_share`, `skew_score`, `contention_count`, `headroom_margin`) or candidate-projected spatial patches—never constant fields, partial missing patches, or identical patches across candidates.
2. **Equivalence & job pooling (`UNCOLLAPSED_EQUIVALENCE_CLASSES`, `CORRELATED_SUB_UNIT_SPLITTING`):** Collapse duplicate candidate IDs with `collapse_equivalent_candidates(records)` and pool multi-row `job_id` entries down to 1 row per `job_id` (`auto_remediate_records` / `--write-sanitized`).
3. **Guard false-veto audit (`<= 2%`, `OVER_ZEALOUS_GUARD_FALSE_VETO`):** Audit hard `ConstraintGuard` pre-rules, `post_invariants`, `post_verifier`, and their combined false-veto rate against verified targets so false vetoes stay `<= 2%`; demote soft preferences to ranking features.
4. **Bare-pipeline hermetic provenance (`CANDIDATE_SOURCE_LEAKAGE`, `BARE_PIPELINE_SNAPSHOT_LEAKAGE`):** Generate candidates from raw operator graphs (`CandidateStrategyProposer`), strip `human_snapshot` groupings/stages/hints and `human_authored` candidates, join evaluation on `node_fingerprint` / `node_id` (never `job_id`), and verify SLA/contention invariants via `Top2BatchVerifier`.

## 1. Why single-choice logs fail

Logging only `(state -> chosen_action)` from historical runs fails in two ways:
1. **Multi-modal ambiguity:** When multiple distinct choices are equally valid for the same input structure, standard supervised training averages conflicting choices or oscillates unpredictably.
2. **Missing negative and near-miss signal:** Because experts or tuned heuristics actively avoid bad choices, historical logs rarely show *which* alternative failed a hard constraint versus *which* alternative merely cost 15% more downstream effort.

## 2. Log counterfactual candidate sets per decision point

At each decision state $s$, have the deterministic host enumerate the candidate set $C(s) = \{a_1, \dots, a_k\}$ and evaluate multiple candidates through the deterministic constraint checker and simulator/scorer:

- **`group_id` (mandatory):** Top-level independent entity, service family, or time window that owns the entire multi-step trajectory. Every step from the same instance shares one `group_id`.
- **`state_features`:** Strictly causal invariants known *before* the choice is made (zero post-outcome or future-step fields).
- **`candidates[]`:** For each evaluated candidate $a_i$:
  - `id` / parameters + per-candidate projected descriptors (varying across $a_i$)
  - `admissible` (`bool`): whether deterministic pre-checks passed
  - `violated_constraints[]`: compact structured codes + numeric margins (`{code, margin}`) when `admissible == false`
  - `downstream_outcome`: verified end-to-end completion status and objective cost/score from replay or simulation
- **`repair_trace` (when an initial attempt fails verification):** Preserve `(failed_attempt, structured_violation_codes -> repaired_attempt, verified_outcome)` as an explicit first-class training pair (`RepairPair`).

## 3. Non-negotiable dataset hygiene checks

Before training or reporting any metric, enforce four automated checks on the dataset:

1. **Zero group & temporal leakage:** Partition `train`, `validation`, and `held_out_test` strictly by `group_id` (or strict walk-forward cutoff timestamp `captured_at < query_ts` for `T0.5` `TwinRevisionMemory` with scale-normalized descriptors). Assert `set(train.group_id) & set(test.group_id) == set()`. Never split individual steps from the same multi-step run across splits.
2. **Counterfactual coverage:** Verify what fraction of states have `>= 2` evaluated admissible candidates (plus recorded inadmissible near-misses). Where historical logs only executed one path, run offline shadow replays to fill in missing candidate outcomes before claiming counterfactual superiority.
3. **Causal feature audit:** Perturb post-decision outcomes in a unit test and assert `state_features` remain byte-identical so target leakage is impossible.
4. **Information Ceiling compliance:** Never escalate to an expensive text LLM on saturated scalar features without a strictly richer signal (`has_deterministic_verifier`, `has_per_candidate_spatial_patch`, or `has_top2_human_assist`).

## 4. Matching supervision to the logged signal

- **2-margin multi-valid listwise GBDT (`workshop/listwise_gbdt.py`):** When multiple candidates pass deterministic verification (`objective_tie_actions`), train `MultiValidListwiseBoostedRanker(zero_tie_penalty=True)` (`chosen_clean > unchosen_verified_clean >> verified_illegal` with `0` penalty among verified ties) and export directly to `< 50 KB` `.mjs` / C99 `.h` / `.py`.
- **Automated residual slice & aliasing mining (`workshop/slice_finder.py`):** Run `ResidualFailureSliceMiner` (`--report-slices`) over errors and high-entropy states to distinguish missing state invariants (`aliasing_warning == True`) from multi-valid ties (`GroupSplitConformalSet` calibration) and under-sampled regions.
- **Propensity & unanchored control logging (`workshop/off_policy.py`):** Log action propensities `logged_propensity` alongside a randomized `10%` `no_suggestion_control` arm so `DoublyRobustCascadeEvaluator` can debias status-quo UI anchoring.
- **Execution fidelity & coupled-repair hygiene (`workshop/apply_repair_ledger.py`, `workshop/fast_hist_gbdt.py`):** Partition `group_id`s with `SHA-256` `deterministic_group_folds` (never randomized `hash()`), reject `VACUOUS_PASS_ZERO_EFFECT` (`audit_vacuous_pass`), separate `MODEL_RANKING_MISS` (`train_eligible=True`) from `HOST_APPLY_DEFECT` and `UPSTREAM_ALREADY_SATISFIED` via `ExecutionFidelityClassifier`, and check retries with `CoupledRepairValidator` (`STALE_COUPLED_PARAMETER`).
- **Outcome-weighted / group-relative updates & repair conditioning:** Sample $G$ candidate completions per state, score all $G$ with the deterministic verifier, reinforce candidates that beat their group mean, and train explicitly on `(state, attempt_1, verifier_diff) -> attempt_2` (`RepairPair`).
