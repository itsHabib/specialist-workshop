---
name: invariant-cascade-bakeoff
description: Design and evaluate constrained decision systems where deterministic pre/post guards enforce hard invariants, learned specialists rank or prune search, and every model claim is tested against lookup-table and tree baselines on end-to-end replay.
---

# Invariant Guard & Cascade Bakeoff

Build reliable hybrid systems where **deterministic code owns hard correctness** and **learned specialists own fast search intuition**, graded honestly on end-to-end workflow completion, latency, and cost.

## 1. The Guard Sandwich (Separate Legality from Intuition)

Never rely on prompt prose or model weights alone to satisfy strict domain invariants across multi-step sequences (at `99%` per-step accuracy, a `40`-step sequence still fails `33%` of full runs):

1. **Deterministic Pre-Mask (Before the Model):** Compute the admissible candidate set and clamp continuous bounds in deterministic code *before* scoring. Never spend model capacity guessing rules that code already knows.
2. **Specialist Ranking / Search Pruning (The Model's Job):** Inside the admissible space, use the specialist to rank candidates or prune branching search (`beam search`, `MCTS`, or candidate ordering) toward paths less likely to stall downstream.
3. **Deterministic Post-Verifier + Structured Diagnostic (After the Model):** Validate the full step deterministically. If a downstream constraint fails, return a compact machine-readable diff (`{constraint_id, observed, limit, step_index}`—never an unstructured prose paragraph) for a bounded repair retry, or abstain cleanly to a fallback solver.

## 2. Mandatory 4-Way Baseline Bakeoff

Never propose shipping a neural model from an isolated accuracy number. On the exact same leak-free `group_id` held-out split, report all four tiers side-by-side:

| Tier | Policy | What It Tests |
|---|---|---|
| **0. Current Baseline** | Existing production heuristic / default order | Real-world starting bar |
| **1. Empirical Table** | Simple historical success/error-rate lookup table | Whether plain counting captures most of the signal at `0.01 ms` |
| **2. Fast Tabular Specialist** | Regularized decision tree / gradient-boosted forest (`< 1 ms`) on invariant features | Whether compact numeric invariants solve ranking without neural overhead |
| **3. Structured / Cascade Policy** | Calibrated cascade (`Table/Tree -> Verifier-Trained Specialist -> Offline/Fallback Teacher` with abstention) | Whether neural capacity or multi-turn repair adds verified lift per millisecond and dollar |

If Tier 1 or Tier 2 ties Tier 3 on end-to-end outcomes, **recommend shipping the simpler, faster tier** and document what harder unresolved subset would justify escalating.

## 3. Grade the Whole Chain (Prevent the Upstream Shift Trap)

Improving an upstream classifier's isolated label accuracy often changes *which* edge cases reach downstream handlers—and can silently *lower* end-to-end completion:

- **End-to-end replay is mandatory:** Always score complete multi-step trajectories (`completed_cleanly`, `total_check_budget_spent`, `p50/p95_latency`, `outcome_weighted_gain_vs_loss`), not single-step label agreement.
- **Disagreement audit:** When comparing against an existing expert or heuristic on historical logs, inspect both win count and **outcome-weighted impact** across *all* eligible disagreements (and check sensitivity to dropping the top 1–2 outlier cases).
- **Offline Teacher -> Online Student Flywheel:** Keep slow, high-compute search or frontier agents **out of the tight inner loop**. Run them offline on stalled held-out failures to discover admissible solutions, verify those solutions end-to-end, and fold them back into training data for Tier 1 & Tier 2.
