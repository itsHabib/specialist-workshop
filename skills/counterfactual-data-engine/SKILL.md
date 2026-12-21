---
name: counterfactual-data-engine
argument-hint: "[records.jsonl or solver path]"
user_invocable: true
description: Instrument multi-step planners, solvers, or decision hosts to log leak-free counterfactual candidate sets, constraint-violation repair pairs, and group-split datasets for training specialist ranking and decision models.
---

# Counterfactual Data Engine

Turn a multi-step solver, planner, or decision host into a clean training-data generator for specialist models—eliminating naive behavioral cloning ambiguity, leaked snapshots, high-cardinality ID memorization, and zero-variance candidate tables.

## 0. Step 0 — Preflight, Cryptographic Group Sealing & Pipeline Ceiling Gate

Before training any ranker or reporting metrics, run preflight validation and pipeline ceiling diagnosis:

```sh
python3 -m workshop.preflight <records.jsonl> --bare-pipeline --report-slices
python3 skills/counterfactual-data-engine/scripts/dataset_gate.py <records.jsonl>
python3 -m workshop ceiling <records.jsonl>
```

Enforce these intake and ceiling invariants up front:
1. **Cryptographic group sealing & holdout wear:** Partition `group_id` folds via keyed `CryptographicModuloGroupSealer` (`workshop/sealed_hash_ledger.py`, SHA-256 modulo—never randomized `hash()`) and meter evaluation reads with `AdaptiveHoldoutWearTracker` (`workshop/holdout_wear_budget.py`).
2. **Intake, namespace & upstream ceiling audits:** Sanitize intervals and catalog bindings via `ExtentSignAndCatalogSanitizer` (`workshop/intake_sanitizer.py`), verify cross-table foreign keys with `ShiftedNamespaceJoinAuditor` (`workshop/namespace_join_auditor.py`), and run `workshop/pipeline_ceiling.py` + `StageHandoffContractVerifier` to quarantine high-cardinality ID memorization (`HIGH_CARDINALITY_MEMORIZATION`) and catch dropped or collided upstream fields before training.
3. **Per-candidate variance, equivalence pooling & `<= 2%` guard false-veto rate:** Require varying per-candidate projected descriptors or structured 2D local grid patches (`CANDIDATE_BLIND_FEATURES`, `<= 5%` blind share), collapse duplicates via `collapse_equivalent_candidates` (`1` pooled row per `job_id`), keep `ConstraintGuard` / `post_verifier` false vetoes `<= 2%` (`OVER_ZEALOUS_GUARD_FALSE_VETO`), and strip `human_snapshot` leakage (`CandidateStrategyProposer` + `Top2BatchVerifier` joined on `node_fingerprint` / `node_id`).

## 1. Why Single-Choice Logs Fail

Logging only `(state -> chosen_action)` from historical runs fails in two ways:
1. **Multi-modal ambiguity:** When multiple distinct actions are equally valid, standard supervised objectives average conflicting choices or oscillate unpredictably.
2. **Missing negative and near-miss signal:** Because experts and tuned heuristics avoid bad states, single-path logs hide *which* unchosen option violated a hard invariant versus *which* option merely added `15%` downstream cost.

## 2. Log Counterfactual Candidate Sets & Repair Pairs

At each decision state $s$, enumerate candidate set $C(s) = \{a_1, \dots, a_k\}$ and evaluate candidates through the deterministic constraint checker and replay scorer:
- **`group_id` (mandatory):** Independent entity, service family, or episode window owning the full multi-step trajectory.
- **`state_features`:** Strictly causal invariants known *before* action selection (zero post-outcome, future-step, or unique request-ID fields).
- **`candidates[]`:** Per candidate $a_i$, log `id`/parameters + varying projected descriptors, `admissible` (`bool`), structured `violated_constraints[]` (`{code, margin}` when inadmissible), and `downstream_outcome` (`{passed, score, cost}`).
- **`repair_trace` (`RepairPair`):** When an initial attempt fails verification, log `(failed_attempt, structured_violation_codes -> repaired_attempt, verified_outcome)` as a first-class supervision pair.

## 3. Non-Negotiable Dataset Hygiene Checks

1. **Zero group & temporal leakage:** Assert `set(train.group_id) & set(test.group_id) == set()`, and enforce strict walk-forward ordering (`captured_at < query_ts`) for `T0.5` `TwinRevisionMemory` lookups.
2. **Counterfactual coverage:** Require `>= 2` evaluated admissible candidates (plus inadmissible near-misses) on target states; backfill single-path historical logs via offline shadow replay before claiming counterfactual lift.
3. **Causal perturbation invariance:** Project inputs through `allowlist_projector` and assert `audit_future_invariance`—perturbing post-decision or future archive fields must leave `state_features` byte-identical.
4. **Information Ceiling compliance:** Never escalate to a text LLM on saturated scalar summaries without a deterministic verifier, per-candidate local grid patch, or Top-2 human assist.

## 4. Supervision Matching & `@evaporate` Live Shadow Capture

- **Tie-aware listwise & histogram GBDTs (`workshop/listwise_gbdt.py`, `workshop/fast_hist_gbdt.py`):** Train `MultiValidListwiseBoostedRanker(zero_tie_penalty=True)` (`chosen_clean > unchosen_verified_clean >> verified_illegal`) or `ColumnMajorHistGBDT`, and mine residual errors with `ResidualFailureSliceMiner` (`aliasing_warning` vs `GroupSplitConformalSet` ties).
- **Debiased off-policy & execution-fidelity ledgers (`workshop/off_policy.py`, `workshop/apply_repair_ledger.py`):** Log `logged_propensity` with a `10%` `no_suggestion_control` arm for `DoublyRobustCascadeEvaluator`; filter `VACUOUS_PASS_ZERO_EFFECT` (`audit_vacuous_pass`), isolate `MODEL_RANKING_MISS` (`train_eligible=True`) from `HOST_APPLY_DEFECT` and `UPSTREAM_ALREADY_SATISFIED` via `ExecutionFidelityClassifier`, and audit retries with `CoupledRepairValidator`.
- **Online `@evaporate` shadow capture (`workshop/evaporate.py`):** Wrap live teacher fallbacks in `@evaporate` to record sealed-group `(raw_state, cell, teacher_action, tier0_verdict)` tuples and automatically distill into a verified local policy once finite-cell completeness and sealed holdout gates pass.

## No-shell / prose-only fallback

When running without shell execution: (1) verify every multi-step episode carries one `group_id` that never crosses train/test splits; (2) check that `state_features` exclude unique IDs and post-outcome fields while `candidates[]` expose varying per-option descriptors and `<= 2%` guard false vetoes; and (3) specify tie-aware listwise supervision plus explicit `(attempt_1, violation_diff) -> attempt_2` repair pairs.
