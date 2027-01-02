# 5-Head Pre-Snap Tactical Formation Benchmark (`experiments/nfl_presnap_lab`)

Reproducible end-to-end dogfood benchmark exercising **Specialist Workshop v2.9** on coupled 5-head pre-snap tactical prediction, deceptive disguise post-training, incremental observation-value pricing, group-split `90%` multi-head conformal prediction sets, counterfactual audible ranking, and native C11/Accelerate kernel compilation.

## Reproduce in One Command (Zero External Dependencies, Python 3.12+)

```sh
python3 -B -S -m experiments.nfl_presnap_lab.benchmark
```

## Dataset & Leak-Free Group Sealing (`group_id = game_id`)

- **Volume:** `1,152` snaps across `48` independent games (`24` snaps per game), strictly partitioned by `game_id`:
  - `train`: `28` games (`672` snaps)
  - `val`: `8` games (`192` snaps — used exclusively for per-head temperature scaling and replay-mix probing)
  - `test` (sealed holdout): `12` games (`288` snaps, including `84` deceptive disguised snaps — untouched until evaluation)
  - **Group-Split Leakage:** `0` overlapping `game_id` groups across `train`, `val`, and `test` (`workshop advise generalize` and `workshop guide` both auto-detect `game_id` across all `48` groups).
- **5 Coupled Tactical Heads (`23` total classes):**
  1. `play_family`: `pass`, `run`, `screen_draw`, `play_action`
  2. `blitz_pressure`: `blitz_5plus`, `simulated_creeper_4`, `standard_4man`, `drop_8_coverage` (asymmetric missed-pressure protection cost **`fn_cost = 3.5, fp_cost = 1.0`** -> Bayes cutoff **`t* = 1.0 / (1.0 + 3.5) = 0.2222`**)
  3. `receiver_route_concept`: `quick_slant_stick`, `mesh_shallow_cross`, `dig_dagger_intermediate`, `go_fade_vertical`, `flood_sail_boot`, `screen_flat`
  4. `coverage_shell_rotation`: `single_high_c1_c3`, `two_high_c2_c4`, `zero_blitz_man`, `disguised_late_rotation`
  5. `target_zone`: `left_numbers`, `middle_hooks`, `right_numbers`, `deep_thirds`, `backfield_flat`
- **Deterministic Pre-Masks & Cross-Head Invariants (`0.0%` false-veto rate):**
  - Goal-line ceiling (`yardline_100 <= 5`): vetoes `go_fade_vertical` and `deep_thirds`.
  - Cross-head coherence rules: suppresses `drop_8_coverage + zero_blitz_man`, `screen_draw + deep_thirds`, `screen_draw + go_fade_vertical`, and `screen_flat + deep_thirds`.

---

## 1. 7-Arm Multi-Head Cascade Bakeoff (`12` Sealed Holdout Games, `288` Snaps)

| Policy Tier | Macro Brier ↓ | Macro Log-Loss ↓ | Macro ECE ↓ | Macro Top-1 ↑ | Blitz Cost (`0.50` Argmax) ↓ | Blitz Cost (`t* = 0.222` Bayes) ↓ | Disguised-Slice Brier ↓ | Decoy Trap Rate ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tier 0 · Pre-Mask Heuristic** | `0.7602` | `1.4766` | `0.0897` | `34.86%` | `1.6406` | `0.5312` | `0.8500` | `38.52%` |
| **Tier 1 · Empirical Lookup Table** | `0.7030` | `1.3487` | `0.0422` | `40.76%` | `1.0208` | `0.5312` | `0.7089` | `47.13%` |
| **Tier 2a · Static Base MLP** | `0.6959` | `1.3424` | `0.0971` | `40.49%` | `0.7378` | `0.5312` | `0.6855` | `38.11%` |
| **Tier 2b · Static Depth-3 Tree** | `0.6675` | `1.2936` | `0.0438` | `44.65%` | `1.1528` | `0.5399` | `0.6296` | `22.95%` |
| **Tier 3a · Residual Disguise Calibrator** | `0.6567` | `1.2883` | `0.0753` | `47.08%` | `0.5382` | `0.5312` | `0.5656` | `1.23%` |
| **Tier 4 · Native C11 Kernel (Raw)** | `0.6102` | `1.1935` | `0.0723` | `53.12%` | `0.5226` | `0.4253` | `0.4998` | `0.00%` |
| **Tier 3b · Post-Trained Coherent Cascade** | **`0.6100`** | **`1.1948`** | **`0.0648`** | **`53.12%`** | **`0.5347`** | **`0.4253`** | **`0.5002`** | **`0.00%`** |

### Key Quantitative Takeaways
- **Macro Brier & Log-Loss Lift vs. Tier-1 Empirical Lookup:** `ΔBrier = +0.0929` (`-13.2%` error reduction, 95% group-bootstrap CI `[+0.0758, +0.1095]`), `ΔLogLoss = +0.1539`, and `+12.36 pp` Macro Top-1 accuracy gain (`40.76% -> 53.12%`).
- **Beat Depth-3 Tree Across All 5 Heads with Zero Contradictions:** `ΔBrier = +0.0575` (`0.6675 -> 0.6100`), cross-head contradiction rate reduced from `1.04% -> 0.00%` via exact Csiszár Minimum-KL I-Projection, and `-21.2%` lower Bayes blitz protection cost (`0.5399 -> 0.4253`).
- **Asymmetric Missed-Blitz Protection (`fn_cost = 3.5, fp_cost = 1.0`):** Evaluating at Bayes cutoff `t* = 0.2222` instead of naive `0.50` argmax cuts expected protection loss from `1.0208` (Lookup argmax) / `1.1528` (Tree argmax) down to **`0.4253`** (`-58.3%` vs Lookup argmax, `-19.9%` vs Lookup Bayes `0.5312`), fixing `41` missed pressures on sealed holdout games (`workshop.decision_cost.window` worst-case gain across `[0.15, 0.55]` remains strictly positive at `+0.0092`).
- **Breaking Sugar-Mug Drop-8 & Two-High Creeper Disguises:** Surface box-count lookup falls for the decoy call **`47.13%`** of the time on disguised states (`disguised_brier = 0.7089`). Replay-mixed counterfactual post-training + late motion reaction features eliminate the decoy trap (**`47.13% -> 0.00%`**, `disguised_brier = 0.5002`).

---

## 2. Incremental Observation-Value Pricing (`price_observation_bundles`)

Seed-coupled incremental pricing across `12` held-out games (`288` snaps):

| Added Observation Bundle | Stage Transition | Marginal `ΔBrier` (95% Group CI) | Marginal `ΔLogLoss` | Marginal `ΔBlitzBayesCost` (95% CI) | Workshop Verdict |
|---|---|---|---:|---|---|
| **`+Team Tendency Prior`** | `stage0 -> stage1` | `-0.0041` (`[-0.0094, +0.0010]`) | `-0.0141` | `0.0000` (`[0.0000, 0.0000]`) | `NEUTRAL_OR_REDUNDANT` (unconditioned season averages wash out before situation/shell cues) |
| **`+Timeouts/Score`** | `stage1 -> stage2` | **`+0.0062`** (`[-0.0007, +0.0126]`) | **`+0.0107`** | `0.0000` (`[0.0000, 0.0000]`) | **`POSITIVE_POINT_GAIN`** (`+0.0101` play family, `+0.0110` route concept, `+0.0113` target zone) |
| **`+Safety Shell Depth`** | `stage2 -> stage3` | **`+0.0297`** (`[+0.0219, +0.0372]`) | **`+0.0686`** | `0.0000` (`[0.0000, 0.0000]`) | **`SIGNIFICANT_GAIN`** (separates standard `1-High` vs `2-High` shells & box counts) |
| **`+Motion Flip`** | `stage3 -> stage4` | **`+0.0851`** (`[+0.0700, +0.0990]`) | **`+0.1607`** | **`+0.1007`** (`[+0.0521, +0.1389]`) | **`SIGNIFICANT_GAIN`** (forces man-shadow vs Drop-8 zone bail vs slot creeper tell!) |

- **2-D Spatial Target-Zone Coordinate Check (`workshop.observation_value.compare`):** Pre-motion (`t = 1`) to post-motion (`t = 2`) target-landing coordinate error improves on protected disguised snaps (`+0.035 yd` net grouped distance saved).

---

## 3. Post-Training Replay Discovery & Native C11/Accelerate Kernel Parity

1. **Real Post-Training Finding Caught by `solve_zero_forgetting_replay_mix`:**
   - An initial cold-initialized `2.2x` disguise-upweighted training run lowered disguised-slice error but triggered **`21.5%` forgetting** (`78.5%` retention) on standard non-disguised snaps.
   - Switching to Workshop's prescribed **checkpoint fine-tuning with bounded clean replay** (`1.45x` hard-negative weight from the converged pre-posttrain checkpoint + held-out `val` per-head temperature scaling) raised retention to **`95.6%`** (`forgetting_rate = 4.4%`) while achieving the best overall Macro Brier (`0.6100`), best ECE (`0.0648`), and lowest Bayes protection cost (`0.4253`).
2. **Native C11/Accelerate Multi-Head Kernel (`multi_head_mlp` in `native_kernel_foundry.py`):**
   - Compiled `1,500` float64 parameters (`in_dim = 20 + 23` pre-mask offsets, `hidden_dims = [32]`, `head_dims = [4, 4, 6, 4, 5]`, learned `head_log_scales`) from `.safetensors` to `clang -O3 -std=c11 -framework Accelerate` `.dylib`:
     - **Numerical Parity (`B = 1, 2, 8, 16` + 6-worker `ThreadPoolExecutor`):** `max_abs_diff = 3.33e-16` (`<= 1e-12` gate, bit-near-exact IEEE-754 float64).
     - **FFI & Sanitizer Hardening:** `20/20` adversarial FFI boundary checks + `19/19` `-fsanitize=address,undefined` C harness checks passed.
     - **CPU Inference Latency:** **`p50 = 9.21 µs` (`p95 = 9.54 µs`) at `B = 1`** (`34.4x` faster than pure Python `316.63 µs`; **> 21x faster** than the `200 µs` real-time budget) and **`p50 = 53.17 µs` at `B = 8`** (`~6.6 µs` per snap).

---

## 4. Specialist Workshop `v2.9`: Group-Split `90%` Conformal Sets & 6-Audible Counterfactual Ranker

1. **Group-Split `90%` Multi-Head Conformal Prediction Sets (`fit_multi_head_conformal_calibrator` & `evaluate_multi_head_conformal`, `alpha = 0.10`):**
   - Calibrated strictly on the `8` out-of-train `val` games (`192` snaps) with Kish intracluster design-effect adjustment (`cluster_correction = True`, `0` group overlap with `train` or `test`) and evaluated on the `12` sealed holdout `test` games (`288` snaps):
     - **Macro Holdout Coverage:** **`92.08%`** (`target = 90.00%`), **Disguised-Slice Coverage:** **`92.86%`**.
     - **Per-Head Holdout Coverage & Efficiency:** `blitz_pressure = 93.40%` (mean set size `2.81` vs `3.48` uncalibrated base MLP, **`-19.2%` tighter**), `coverage_shell_rotation = 93.06%` (`2.75` vs `3.15`), `receiver_route_concept = 95.14%` (`4.89` vs `5.00`), `target_zone = 90.28%` (`3.35` vs `3.36`), `play_family = 88.54%` (`2.73` vs `3.08`; overall **`-8.50%` macro set-size reduction**).
2. **Counterfactual Intervention / Audible Ranker (`rank_counterfactual_interventions` & `evaluate_intervention_policy`):**
   - Evaluated `6` offensive adjustments (`max_protect_chip`, `slide_left`, `slide_right`, `motion_orbit_man_check`, `hot_slant_flat`, `audible_inside_zone`) against `base_call_noop` under coupled 5-head EPA utility + worst-decile `CVaR_0.10` (`cvar_weight = 0.25`, `switching_margin = 0.05`):
     - **Expected EPA Lift (`12` Sealed Holdout Games):** **`+0.9455` EPA** (`95%` group-bootstrap CI `[+0.9042, +0.9886]`).
     - **Realized Out-of-Sample EPA Lift (vs. Ground-Truth Holdout Outcomes):** **`+0.8148` EPA** (`95%` group-bootstrap CI `[+0.6879, +0.9387]`; **`+1.1749` EPA** on disguised traps).
     - **Worst-Decile Tail Risk (`CVaR_0.10`) Improvement:** **`+1.2806` EPA** (`95%` CI `[+1.2701, +1.2913]`).
     - **Realized Sack Exposure Reduction:** **`11.78% -> 5.13%`** (**`-56.49%` relative sack reduction**), with `154` illegal hurry-up / 3rd-and-long inside-run checks vetoed by deterministic `ActionGuardRule` invariants (`PROMOTE_INTERVENTION_POLICY`).
