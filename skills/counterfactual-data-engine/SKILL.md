---
name: counterfactual-data-engine
description: Instrument multi-step planners, solvers, or decision hosts to log leak-free counterfactual candidate sets, constraint-violation repair pairs, and group-split datasets for training specialist ranking and decision models.
---

# Counterfactual Data Engine

Turn a multi-step solver, planner, or decision host into a clean training-data generator for specialist models—avoiding the classic failures of naive behavioral cloning and leaked train/test splits.

## 1. Why single-choice logs fail

Logging only `(state -> chosen_action)` from historical runs fails in two ways:
1. **Multi-modal ambiguity:** When multiple distinct choices are equally valid for the same input structure, standard supervised training averages conflicting choices or oscillates unpredictably.
2. **Missing negative and near-miss signal:** Because experts or tuned heuristics actively avoid bad options, historical logs rarely show *which* alternative failed a hard constraint versus *which* alternative merely cost 15% more downstream effort.

## 2. Log counterfactual candidate sets per decision point

At each decision state $s$, have the deterministic host enumerate the candidate set $C(s) = \{a_1, \dots, a_k\}$ and evaluate multiple candidates through the deterministic constraint checker and simulator/scorer:

- **`group_id` (mandatory):** Top-level independent entity, problem instance, or time window that owns the entire multi-step trajectory. Every step from the same instance shares one `group_id`.
- **`state_features`:** Strictly causal invariants known *before* the choice is made (zero post-outcome or future-step fields).
- **`candidates[]`:** For each evaluated candidate $a_i$:
  - `action_id` / parameters
  - `admissible` (`bool`): whether deterministic pre-checks passed
  - `violated_constraints[]`: compact structured codes + numeric margins (`{code, margin}`) when `admissible == false`
  - `downstream_outcome`: verified end-to-end completion status and objective cost/score from replay or simulation
- **`repair_trace` (when an initial attempt fails verification):** Preserve `(failed_attempt, structured_violation_codes -> repaired_attempt, verified_outcome)` as an explicit first-class training pair.

## 3. Non-negotiable dataset hygiene checks

Before training or reporting any metric, enforce three automated checks on the dataset:

1. **Zero group leakage:** Partition `train`, `validation`, and `held_out_test` strictly by `group_id` (or strict walk-forward cutoff timestamp for temporal series). Assert `set(train.group_id) & set(test.group_id) == set()`. Never split individual steps from the same multi-step run across splits.
2. **Counterfactual coverage:** Verify what fraction of states have `>= 2` evaluated admissible candidates (plus recorded inadmissible near-misses). Where historical logs only executed one path, run offline shadow replays to fill in missing candidate outcomes before claiming counterfactual superiority.
3. **Causal feature audit:** Perturb post-decision outcomes in a unit test and assert `state_features` remain byte-identical so target leakage is impossible.

## 4. Matching supervision to the logged signal

- **Pairwise / listwise value ranking:** Train fast tabular rankers or trees on `(state_features, candidate_features) -> expected_downstream_cost` over admissible candidates.
- **Outcome-weighted / group-relative updates:** For structured sequence generators, sample $G$ candidate completions per state, score all $G$ with the deterministic verifier + simulator, zero out inadmissible completions, and reinforce candidates that beat their state's group mean.
- **Multi-turn repair conditioning:** Train explicitly on `(state, attempt_1, verifier_diff) -> attempt_2` so bounded retries genuinely improve completion rather than repeating the first error.
