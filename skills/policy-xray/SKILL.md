---
name: policy-xray
argument-hint: "[rule module, pipeline JSONL, verified policy JSON, or slow oracle]"
user_invocable: true
description: Prove and repair branching rules via symbolic AST threshold harvesting, diagnose multi-stage pipeline information ceilings, compile 4-target proof-carrying edge bundles, and evaporate slow LLM or solver oracles into verified <1 ms policies.
---

# X-ray branching rules and pipeline ceilings before tuning models

Hand-written `if/else` policies accumulate unreachable branches, IEEE-754 float boundary slips, and non-monotone cliffs, while downstream rankers waste weeks chasing accuracy already destroyed by an upstream stage drop. Prove the finite decision grid and measure the stage-by-stage information upper bound before fitting or replacing a policy.

## 1. Symbolic AST Policy X-Ray & CEGIS Auto-Repair

Before rewriting or ML-replacing branching rules, harvest exact comparison splits across module constants, transitive pure helpers, affine `a * x + b` `Fraction` inversions, IEEE-754 `nextafter` neighbors, `abs` vertices, PEP 572 `:=` bindings, and Go/JS rule thresholds:

```sh
# Standalone zero-dependency check (Python 3.9+ stdlib, exit 2 on any policy defect)
python3 skills/policy-xray/scripts/policy_xray.py xray <module.py> --fn <decide> \
  --action-order BLOCK,THROTTLE,ALLOW --monotone priority_score:asc,error_rate:desc

# Specialist Workshop checkout with CEGIS <15 KB finite-cell auto-repair
python3 -m workshop xray <module.py>:<decide> --actions BLOCK,THROTTLE,ALLOW \
  --monotone priority_score:non_decreasing --monotone error_rate:non_increasing --out-policy verified.json
```

`xray` executes trusted local policy modules across the harvested finite grid and fails closed (`exit 2`) on totality exceptions, `SystemExit`, or invalid actions, adjacent-cell monotone cliffs, unreachable branch lines (`dead_branch_lines`), decorators, and unharvested nonlinear or external conditions unless explicitly waived. In a Specialist Workshop checkout, CEGIS repair synthesizes a `< 15 KB` verified finite-cell policy with zero tier-0 invariant violations and zero monotone inversions.

## 2. Multi-Stage Pipeline Information Ceilings & Hoare Stage Contracts

Before tuning a downstream ranker or classifier, compute exact equivalence-bucket plurality upper bounds across pipeline stages:

```sh
python3 skills/policy-xray/scripts/policy_xray.py ceiling <records.jsonl> \
  --stages intake:req_id,sla_tier,queue_band router:sla_tier,queue_band ranker:queue_band \
  --label outcome --drop-quarantined --max-stage-drop 0.05

# Specialist Workshop checkout (stage_states JSONL with binary filter bounds and rescue arity)
python3 -m workshop ceiling <stage_records.jsonl> --target-accuracy 0.95 --format text
```

- **Quarantine ID memorization:** Flags columns creating `> 85%` singleton buckets (`high_cardinality_memorization`) and exits `2` unless `--drop-quarantined` excludes them from ceiling and rescue scoring.
- **Separate drops from overwrites:** Evaluates `raw::<field>` restoration deltas, distinguishing `upstream_field_dropped` (field omitted downstream) from `stage_feature_collision` (same field name coarsened or overwritten in place) and `impossible_filter_bounds`.
- **Enforce boundary invariants:** Pair stage transitions with `StageHandoffContractVerifier` preconditions and postconditions so silent schema drift fails at the offending handoff.

## 3. 4-Target Proof-Carrying Edge Bundles & Live Drift Canaries

Compile verified finite-cell policies into `< 25 KB` zero-dependency `.py`, `.mjs`, `gofmt`-clean `.go`, and zero-malloc ISO C99 `.h` bundles:

```sh
python3 -m workshop compile <policy.json> --out-dir <dir> --targets py,mjs,go,c --verify-parity
```

Every bundle ships with `certificate.json`, a SHA-256-sealed `.contract-lock.json` verification bill of materials, cross-target execution parity checks, out-of-domain feature-envelope alerts (`ood_alert`), and rolling exact Fisher `lgamma` hypergeometric step-change drift canaries.

## 4. Live Self-Distilling `@evaporate` Teacher Flywheel

Wrap expensive LLM or solver calls with `@evaporate` (`workshop.evaporate`, or benchmark with `python3 -m workshop evaporate-demo --inject-drift`):

1. Partition live `(state, group_id)` traffic into open training groups and cryptographically sealed holdouts via `CryptographicModuloGroupSealer`.
2. Climb the 3-rung Occam complexity ladder (`lookup_table -> depth3_tree -> depth5_forest`) on open groups while budgeting sealed validation reads under `AdaptiveHoldoutWearTracker`.
3. Prove 100% finite-cell safety and `int`-vs-`float` boundary equivalence before hot-swapping out the slow oracle, and auto-revert to the teacher in `< 1 ms` on live step-change drift.

## No-shell / prose-only fallback

When no shell or Python runtime is available:

1. **Harvest splits:** List every input variable and collect all literal and affine `a * x + b <op> c` thresholds (`x = (c - b) / a`), string literals, and boolean flags across the function and its helpers.
2. **Build finite cells:** For each numeric variable with sorted splits $t_1 < \dots < t_k$, test $[t_1 - 1, t_1, (t_1+t_2)/2, \dots, t_k, t_k + 1]$; for strings, test every literal plus `"__other__"`; for booleans, test `(False, True)`.
3. **Audit cells & branches:** Trace adjacent cells along monotone axes to spot action inversions and mark any branch arm that no cell can enter.
4. **Hand-compute stage ceilings:** Drop unique ID/timestamp columns, group records by each stage's exact feature tuple, and sum `max_class_count_in_bucket / total_rows` per stage to find where signal disappears.
