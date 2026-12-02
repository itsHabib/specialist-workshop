---
name: invariant-cascade-bakeoff
description: Design and evaluate constrained decision systems where deterministic pre/post guards enforce hard invariants, learned specialists rank or prune search, and every model claim is tested against lookup-table and tree baselines on end-to-end replay.
---

# Invariant Guard & Cascade Bakeoff

Build reliable hybrid systems where **deterministic code owns hard correctness** and **learned specialists own fast search intuition**, graded honestly on end-to-end workflow completion, latency, and cost.

## 0. Mandatory Step 0 — Run Preflight Refusal Gate (`python -m workshop.preflight`)

Before training or benchmarking *any* policy, run the executable preflight auditor:

```sh
python -m workshop.preflight <records.jsonl> --bare-pipeline --report-slices
```

Refuse to proceed if any of the following fail:
- **Per-candidate descriptor variance (`CANDIDATE_BLIND_FEATURES`):** Multi-candidate records must expose per-candidate projected descriptors (`uncontended_share`, `skew_score`, `contention_count`, `headroom_margin`) or candidate-projected spatial patches with non-zero intra-case variance (`<= 5%` blind tolerance)—never identical patches, partial missing patches, or constant bookkeeping fields.
- **Guard false-veto audit (`<= 2%`, `OVER_ZEALOUS_GUARD_FALSE_VETO`):** Verify deterministic `ConstraintGuard` pre-rules, `post_invariants`, `post_verifier`, and their combined veto rate stay `<= 2%` on verified targets; demote soft preference rules out of `ConstraintGuard` into numeric/boolean ranking features (`auto_remediate_records` / `--write-sanitized`).
- **Cascade order & calibration (`INVERTED_CASCADE_ORDER`, `TINY_DEV_MARGIN_OVERFITTING`):** Keep `T0 -> T0.5 -> T1 -> T2 -> Top-2 Assist` ordered from highest-precision deterministic agreement down to abstaining specialists, and use parameter-free `CommitteeDisagreementGate` instead of tuning float cutoffs on `< 15` dev groups.
- **Information Ceiling Law (`INFORMATION_CEILING_ESCALATION`):** Never escalate to a text LLM on saturated scalar summaries without a strictly richer signal (`has_deterministic_verifier`, `has_per_candidate_spatial_patch`, or `has_top2_human_assist`).
- **Bare-pipeline provenance (`CANDIDATE_SOURCE_LEAKAGE`, `BARE_PIPELINE_SNAPSHOT_LEAKAGE`):** Generate candidates solely from raw operator graphs (`CandidateStrategyProposer`), strip all `human_snapshot` groupings/stages/hints, verify outputs with `Top2BatchVerifier`, and evaluate on `node_fingerprint` / `node_id` (never `job_id`).

## 1. The Guard Sandwich (Separate Legality from Intuition)

Never rely on prompt prose or model weights alone to satisfy strict domain invariants across multi-step sequences (at `99%` per-step accuracy, a `40`-step sequence still fails `33%` of full runs):

1. **Deterministic Pre-Mask (Before the Model):** Compute the admissible candidate set and clip continuous bounds in deterministic code *before* scoring. Never spend model capacity guessing rules that code already knows.
2. **Specialist Ranking / Search Pruning (The Model's Job):** Inside the admissible space, use the specialist to rank candidates or prune branching search (`beam search`, `MCTS`, or candidate ordering) toward paths less likely to stall downstream.
3. **Deterministic Post-Verifier + Structured Diagnostic (After the Model):** Validate the full step deterministically (`Top2BatchVerifier`). If a downstream constraint fails, rescue with Candidate #2 or return a compact machine-readable diff (`{constraint_id, observed, limit, step_index}`—never an unstructured prose paragraph) for a bounded repair retry, or emit a 1-click `Top2OperatorCard` on genuine `< 0.25` margin ties.

## 2. Mandatory 4-Way Baseline Bakeoff

Never propose shipping a neural model from an isolated accuracy number. On the exact same leak-free `group_id` held-out split, report all four tiers side-by-side (and for multi-revision hosts, report strictly out-of-sample **Unseen-Family LOFO** vs **Chronological Stream + `T0.5` Twin Memory**):

| Tier | Policy | What It Tests |
|---|---|---|
| **0. Current Baseline** | Existing production heuristic / default order | Real-world starting bar |
| **1. Empirical Table** | Simple historical success/error-rate lookup table | Whether plain counting captures most of the signal at `0.01 ms` |
| **2. Fast Tabular Specialist** | Regularized decision tree / gradient-boosted forest (`< 1 ms`) on invariant features | Whether compact numeric invariants solve ranking without neural overhead |
| **3. Structured / Cascade Policy** | Calibrated cascade (`T0 -> T0.5 Twin Memory -> T1 Specialist -> T2 Multi-View Committee / Top-2 Assist` with abstention) | Whether causal memory, multi-view abstention, or bounded verifier repair adds verified lift per millisecond and dollar |

If Tier 1 or Tier 2 ties Tier 3 on end-to-end outcomes, **recommend shipping the simpler, faster tier** and document what harder unresolved subset (and richer signal under the Information Ceiling Law) would justify escalating.

## 3. Grade the Whole Chain (Prevent the Upstream Shift Trap)

Improving an upstream classifier's isolated label accuracy often changes *which* edge cases arrive at downstream handlers—and can silently *lower* end-to-end completion:

- **Out-of-sample end-to-end replay is mandatory:** Always compare `oracle_upstream` vs `free_running` (with `Upstream-Confidence Guard`) on held-out LOFO trajectories (`must_precede_violations`, `verifier_pass_rate`, `estimated_operator_clicks`, `node_fingerprint` equivalence), never in-sample training folds or single-step label agreement alone.
- **Disagreement & status-quo anchoring audit (`workshop/off_policy.py`):** When evaluating shadow/suggest rollouts where operators keep pre-filled defaults `80%+` of the time, withhold suggestions on a `10%` `no_suggestion_control` arm and score policies with `DoublyRobustCascadeEvaluator` (`DR`, `SNIPS`, clipped `IPS`, `measure_anchoring_bias`, and `group_id` cluster-bootstrap CIs).
- **Group-weighted conformal sets & cohesive multi-step search (`workshop/conformal.py`, `workshop/set_cover_search.py`):** Replace ad-hoc float thresholds on correlated groups ($N_{\text{eff}} \approx 30$) with `GroupSplitConformalSet` (`auto_apply` singleton vs `operator_card` size `2–3` vs `ood_abstain`), use `CohesiveSetCoverPlanner` to preserve connected dependency components during cold-start grouping, and run `CopyOnWriteBeamSearch` (`checkpoint() / fork()`) for Lagrangian budget-constrained multi-step chains.
- **Offline Teacher -> Online Student Flywheel (`workshop/listwise_gbdt.py`, `workshop/fast_hist_gbdt.py`, `workshop/edge_export.py`):** Keep slow, high-compute search or frontier agents **out of the tight inner loop**. Partition groups via cross-language `SHA-256` `deterministic_group_folds`, train tie-aware `MultiValidListwiseBoostedRanker` or `O(bins)`-subtracted `ColumnMajorHistGBDT` (`examples/fast-hist-gbdt-golden-vectors.json`), and compile to `< 50 KB` zero-dependency `.mjs`, C99 `.h`, or stdlib `.py`.
- **Stage-scoped chains, asymmetric binary gates & transient control guards (`workshop/scoped_objective.py`, `workshop/binary_stage.py`, `workshop/transient_guard.py`):** Enforce `UNSCOPED_STAGE_OBJECTIVE` (`node_owner_stage == current_stage`), rank `1..K` chains via `ScopedChainRanker`, size discrete units with `RiskAndFrictionUnitSizer` + `FrictionDominanceGuard`, map binary `include / skip` choices by deployment regime (`AsymmetricBinaryGateCascade`), and guard online aborts with `TransientObservationGuard` + `CorroboratedAbortPolicy`.
