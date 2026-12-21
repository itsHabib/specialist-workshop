---
name: invariant-cascade-bakeoff
argument-hint: "[cascade, policy target, or bakeoff.jsonl]"
user_invocable: true
description: Design and evaluate constrained decision systems where deterministic pre/post guards enforce hard invariants, learned specialists rank or prune search, and every model claim is tested against lookup-table and tree baselines on end-to-end replay.
---

# Invariant Guard & Cascade Bakeoff

Build hybrid decision systems where **deterministic code owns hard correctness** and **learned specialists own fast search intuition**, graded on end-to-end completion, latency, and cost.

## 0. Step 0 — Preflight, Pipeline Ceilings & Incumbent AST X-Ray Gate

Before training or benchmarking any policy, run dataset preflight, pipeline ceiling diagnosis, and incumbent X-ray repair:

```sh
python3 -m workshop.preflight <records.jsonl> --bare-pipeline --report-slices
python3 skills/counterfactual-data-engine/scripts/dataset_gate.py <records.jsonl>
python3 -m workshop ceiling <records.jsonl>
python3 -m workshop xray <incumbent_policy.py>:<decide_fn> --actions <a0,a1,...> --out-policy tier0_verified.json
```

Refuse to proceed if any preflight or ceiling gate fails:
- **Per-candidate variance (`CANDIDATE_BLIND_FEATURES`):** Multi-candidate records must expose varying per-candidate projected descriptors (`uncontended_share`, `skew_score`, `contention_count`, `headroom_margin`) or structured 2D local grid patches (`<= 5%` blind share).
- **Guard false-veto rate (`<= 2%`, `OVER_ZEALOUS_GUARD_FALSE_VETO`):** Keep combined `ConstraintGuard`, `post_invariants`, and `post_verifier` false vetoes `<= 2%` on verified-good targets; demote soft preferences into ranking features.
- **Cascade order & Information Ceiling (`INVERTED_CASCADE_ORDER`, `INFORMATION_CEILING_ESCALATION`):** Order `T0 -> T0.5 -> T1 -> T2 -> Top-2 Assist`, use parameter-free `CommitteeDisagreementGate` on `< 15` dev groups (`TINY_DEV_MARGIN_OVERFITTING`), and never escalate to a text LLM on saturated scalars without a deterministic verifier, per-candidate local grid patch, or Top-2 human assist.
- **Bare-pipeline provenance & upstream ceilings (`workshop/pipeline_ceiling.py`):** Propose candidates from raw graphs (`CandidateStrategyProposer`), strip `human_snapshot` hints, evaluate on `node_fingerprint` / `node_id` (never `job_id`), verify upstream handoffs with `StageHandoffContractVerifier` so dropped discriminating fields are caught before ranker work, and repair `Tier 0` dead branches, IEEE-754 boundary bugs, and non-monotone cliffs via `workshop/ast_xray.py` + `cegis_repair.py` into a `< 15 KB` `VerifiedEdgePolicy` (never claim ML lift against an un-repaired buggy baseline).

## 1. The Guard Sandwich & Multi-Step Safe Rollout

At `99%` per-step accuracy, a `40`-step chain still fails `33%` of full runs. Separate legality from ranking:

1. **Deterministic Pre-Mask:** Compute admissible options and clip continuous bounds in code *before* model scoring.
2. **Specialist Ranking & Deadlock-Free Search:** Rank admissible options or prune branching chains via `CopyOnWriteBeamSearch` (`checkpoint() / fork()`) and specificity-ordered `FeasibilityReleasingClaimDAG` (`workshop/claim_fallback_dag.py`) so greedy multi-resource claims cannot deadlock downstream steps.
3. **Deterministic Post-Verifier & Safe Operator Handoff:** Validate every step with `Top2BatchVerifier` (rescuing with Candidate #2, returning `{constraint_id, observed, limit, step_index}` repair diffs, or emitting a `Top2OperatorCard` on `< 0.25` margin ties). Gate human-in-the-loop drafts with `PrimumNonNocereDraftFilter` (`workshop/clean_draft_quarantine.py`), respect `HUMAN_TAKEN_OVER_FREEZE` via `O(K)` dirty-readback reconciliation (`workshop/declarative_reconciler.py`), and test minute-zero missing telemetry with `workshop/plan_time_dropout.py`.

## 2. Mandatory 4-Way Baseline Bakeoff, Dominance Pruning & Holdout Wear

Partition evaluation groups via keyed `CryptographicModuloGroupSealer` (`workshop/sealed_hash_ledger.py`), prune monotone option catalogs with `workshop/dominance_quotient.py`, meter holdout reads via `AdaptiveHoldoutWearTracker` (`workshop/holdout_wear_budget.py`), and benchmark all four tiers side-by-side (reporting Unseen-Family LOFO vs Chronological Stream + `T0.5` Twin Memory):

| Tier | Policy | What It Tests |
|---|---|---|
| **0. Verified Baseline** | X-rayed incumbent heuristic (`VerifiedEdgePolicy`) | Bug-repaired deterministic starting bar |
| **1. Empirical Table** | Historical outcome lookup table (`0.01 ms`) | Whether counting captures the signal without tree/model complexity |
| **2. Tabular Specialist** | `< 1 ms` regularized tree / `MultiValidListwiseBoostedRanker` / `ColumnMajorHistGBDT` | Whether invariant descriptors solve ranking without cascade overhead |
| **3. Calibrated Cascade** | `T0 -> T0.5 Twin Memory -> T1 -> T2 Committee / GroupSplitConformalSet / Top-2 Assist` | Whether memory, conformal abstention, or bounded repair adds verified lift |

Enforce zero hard-invariant violations and Occam cluster-bootstrap lift before promoting a complex tier:

```sh
python3 skills/invariant-cascade-bakeoff/scripts/bakeoff_gate.py <bakeoff.jsonl> --claim <tier0|tier1|tier2|tier3> --min-lift 0.01
```

## 3. End-to-End Replay, 4-Target Proof-Carrying Edge & `@evaporate`

- **End-to-end replay & anchoring debiasing:** Compare `oracle_upstream` vs `free_running` (with `Upstream-Confidence Guard`) on held-out trajectories, and withhold suggestions on a `10%` `no_suggestion_control` arm scored by `DoublyRobustCascadeEvaluator` (`workshop/off_policy.py` with `group_id` cluster-bootstrap CIs).
- **Stage-scoped chains & online stability:** Enforce stage ownership with `ScopedChainRanker` (`workshop/scoped_objective.py`), calibrate binary `include / skip` gates via `AsymmetricBinaryGateCascade` (`workshop/binary_stage.py`), preserve cold-start dependency components with `CohesiveSetCoverPlanner`, and filter transient spikes via `TransientObservationGuard` (`workshop/transient_guard.py`).
- **4-target proof-carrying edge & `@evaporate` distillation:** Compile verified policies (`python3 -m workshop compile tier0_verified.json --out-dir dist/edge --targets py,mjs,go,c`, `workshop/proof_carrying_edge.py`) into `< 25 KB` zero-dependency `.py`, `.mjs`, `.go`, and zero-malloc C99 `.h` bundles carrying `certificate.json`, SHA-256 `.contract-lock.json`, OOD envelope alerts, and exact Fisher `lgamma` drift canaries. Wrap any expensive `Tier 3` teacher in `@evaporate` (`workshop/evaporate.py`, `python3 -m workshop evaporate-demo`) for 3-rung Occam distillation (`rung_0_lookup`, `rung_1_depth3_tree`, `rung_2_repaired_ensemble`) with drift auto-revert.

## No-shell / prose-only fallback

When running without shell execution: (1) inspect the `Tier 0` baseline by hand for unreachable branches, boundary off-by-ones, and non-monotone cliffs before comparing models; (2) write out the deterministic pre-mask, ranking features, and post-verifier contract explicitly; and (3) require leak-free `group_id` comparisons across `Tier 0..3`, recommending the simplest zero-violation tier unless a richer tier clears a meaningful lift margin across independent groups.
