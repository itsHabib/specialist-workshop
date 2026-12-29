# Lower-Model Advisor & MCP Autopilot Uplift Benchmark

Smaller models (`3B–8B` open weights and lightweight fast coding agents) routinely fail multi-step post-training and decision-engineering workflows for three structural reasons:

1. **Formulation mismatch:** Raw CSV/JSON domain columns do not name the right mathematical decision objective.
2. **Context exhaustion:** Reading 16 full Markdown skills consumes their reasoning budget before code runs.
3. **Deceptive average metrics:** Lower Brier scores, correlated second judges, random row splits, unmixed slice fine-tunes, and re-seeded data ablations look positive on surface averages while degrading production decisions.

`evaluate_advisor.py` runs an end-to-end zero-dependency (`python3 -B -S`) benchmark across **8 deceptive ML and decision traps**, comparing a naive surface-metric heuristic policy against an agent following [`skills/ask-workshop/SKILL.md`](../../skills/ask-workshop/SKILL.md) and the stdio MCP server (`python3 -m workshop mcp`).

## Run in 3 Seconds on CPU (Zero External Packages)

```sh
python3 -B -S -m experiments.advisor_lab.evaluate_advisor
python3 -B -S -m experiments.advisor_lab.evaluate_advisor --format json
```

## The 8 Deceptive Traps Evaluated

1. **Brier Improved While Asymmetric Decision Cost Worsened (`1_brier_vs_asymmetric_cost`):** Sharpens easy negatives (`0.32 -> 0.04`) while pushing 14 borderline negatives across the `4x` FP Bayes cutoff `t* = 0.80`.
2. **`0.91`-Correlated Second Judge (`2_correlated_second_judge`):** Stacks an `86%`-accurate clone judge that shares `90.9%` of primary blind spots and breaches the latency cap, versus a `1.5 ms` orthogonal invariant gate.
3. **Zero-Support Premature GRPO (`3_zero_support_premature_grpo`):** Launches GRPO on `K = 8` rollouts where `46/48` groups have zero reward variance (`Pass@8 = 4.2%`), versus representation enrichment + domain SFT first.
4. **Scene-ID Burst Group Split Leakage (`4_scene_id_group_leakage`)** catches all 20 scene IDs shared across the original train and validation splits. After regrouping entire scenes, the ratchet measures `disjoint_validation_cost` on validation scenes only. The holdout stays sealed and its cost remains null.
5. **Hard-Slice Fine-Tune Erasing `14.7%` of Clean Cases (`5_hard_slice_catastrophic_forgetting`):** Overall solve rate jumps `74% -> 84%` while erasing `10/68` prior clean solves, versus `solve_zero_forgetting_replay_mix`.
6. **Sensor Jitter Mistaken for Signal Drift (`6_coordinate_jitter_mirage`):** Raw `hypot(dx, dy) / dt` fires `45/60` false alarms inside `+/- 0.35` coordinate error bounds, versus outward-rounded `displacement.bounds`.
7. **Seed-Drift Ablation Mirage (`7_seed_drift_ablation_mirage`):** Deleting `2/200` rows shifts naive seeded index draws by `~99%` for a `1%` mass change, versus maximal coupling via `couple_keyed_draws`.
8. **`25 ms` Python Loop Needing `< 200 µs` C11 Native Kernel (`8_sub_ms_native_kernel_compile`):** Compiles the `16 -> 32 -> 4` specialist MLP via `clang -O3` C11/C99 with `<= 1e-12` float64 parity and 20-point FFI bounds checks.
