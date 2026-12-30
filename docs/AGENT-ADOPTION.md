# Give a small agent a checkable job

## One command at a time

An agent deciding whether to replace a routing rule needs an independent comparison. Give it a goal or the local file and ask it to follow only `next_command`, respect `blocked_now` and stop when the command is null. Run from the checkout root.

```sh
python3 -B -S -m workshop guide --input rows.jsonl --scope synthetic_lab --fp-cost 4 --fn-cost 1 --json
```

Without data, use `--goal "Flag late parcels"` for a five-line example to replace. In [stdio MCP](../.mcp.json), call `workshop_guide_me` with `{"goal":"Flag late parcels"}` or `{"input":"rows.jsonl","scope":"synthetic_lab"}`. The [agent skill](../skills/ask-workshop/SKILL.md) also covers the individual diagnostic tools.

**Decision rows.** Use CSV, a JSON array, a JSON object with `records`, or JSONL. Include a stable group ID, binary `y` or `label`, decision-time features and, if available, the old and proposed predictions. Keep repeated IDs together. Repeat the intake with `--group-key` to correct the suggestion before sealing. Treat fewer than 30 groups as exploratory.

```jsonl
{"route_id":"r1","features":{"distance":14},"label":1,"baseline":0,"p_new":0.9}
{"route_id":"r2","features":{"distance":3},"label":0,"baseline":0,"p_new":0.1}
```

The first command seals groups and checks the training feature ceiling. Preflight checks labels, feature types and any recorded verifier evidence. Without verifier observations the comparison is development-only. The five policies are the rule (always negative if omitted), training prevalence, exact lookup, gradient-boosted stumps and the proposal (a fitted tree if omitted). Ratchet compares the proposal to the cheapest baseline on development groups. A tie can keep the baseline. No sealed group is scored. The separate search-policy comparison below requires actual search costs.

**Resume.** Repeating a printed `--run` command is safe. A call with just `--state .workshop_playbook.json` advances one pending decision gate. Repeating the intake shows progress. The ledger binds completed gates to the file's SHA-256 and scope. Use a new `--state` for changed data or costs. Keep the ledger private. On Windows use `python`, `--shell powershell` for quoted paths and `--ascii` for older consoles.

**Rollouts.** Supply `candidate_losses` or `rollouts`, a group ID and an optional zero-based `selected_index` (default first). Loss at most 0.5 counts as solved unless a JSON envelope sets `solve_threshold`. Below 0.65 Pass@K the guide blocks DPO, GRPO and PPO. A follow-up can extract verified examples or draft a manifest. It never launches training. Only training rows enter a curriculum when split labels are present.

**Scope.** A product replay with 16% menu coverage says nothing about a separate synthetic dataset. Try the first check below to see `SCOPE_MISMATCH_UNMEASURED` (exit 2). The second measures the lab directly from the flags described under Readiness. Use `--target-dataset PATH --target-scope NAME` for an exact file comparison. Bare rates carry `dataset_sha256: unmeasured`. Pass the same `--dataset` and `--scope` when creating and validating a `posttrain manifest` or reusing an `advise ratchet` ledger.

```sh
python3 -B -S -m workshop advise preflight --menu-coverage 0.16 --scope product_replay --target-dataset synthetic_lab
python3 -B -S -m workshop advise preflight --dataset rows.jsonl --scope synthetic_lab
```

Use `synthetic_lab`, `product_replay`, `live_shadow` or `holdout_eval`. Holdout evaluation stays locked. On a file with explicit splits, preflight measures training rows only. Use a stable `case_id` on observations and scored rows so the ratchet can check their identity and labels. A file fingerprint alone cannot establish that predictions came from that file.

## Check verifier evidence and paired rollouts

Before retraining a parcel sorter, find out how well the checks catch mistakes, which shipments a repair would actually complete, and whether a free proposal can beat the available routes. Each command below runs with the Python 3.9+ standard library. Use `--demo` for synthetic observations or `--input file.jsonl` for your own. Use `--out report.json` to save the same JSON printed to the terminal.

| Command after `python3 -B -S -m workshop` | MCP tool | First field to inspect |
|---|---|---|
| `advise planted-faults` | `workshop_planted_faults` | `block_codes` shows all reasons the gate blocked. |
| `advise abstain-audit` | `workshop_abstain_audit` | `top_unlock_lever` names the single repair that would complete the most operations. |
| `posttrain menu-vs-free` | `workshop_menu_vs_free` | `paired_decisions` shows the loss or verified discovery for each decision. |

In MCP, send `{"demo":true}`, a `records` array or a `records_path`. JSON input also accepts an object with `records` and optional thresholds. Command-line or MCP thresholds override those in the file.

### Measure planted faults and clean controls

Use one Boolean observation per case or integer counts for a batch of independent trials. Declare `measurement_mode` for every fault family. An integer batch of 0/0 leaves the family unmeasured. Mark clean cases with `planted: false`. For these, `caught: true` means a false stop. Attach the responsible `stop_rule` when known. Each supplied `case_id` must be unique.

```jsonl
{"family":"wrong_zone","planted":9,"caught":9,"measurement_mode":"real_path"}
{"family":"missed_scan","planted":60,"caught":60,"measurement_mode":"stand_in"}
{"family":"late_transfer","measurement_mode":"unmeasured"}
{"planted":false,"caught":false}
{"planted":false,"caught":true,"stop_rule":"weight_rounding"}
```

The gate checks each family separately. A stand-in or unmeasured declaration quarantines that family. Only real-path trials contribute to its point recall and lower confidence bound. With `--target-recall 0.95 --alpha 0.05`, 9/9 needs 50 more perfect trials. With one miss, 92/93 is the first passing result. These are fixed-sample Clopper–Pearson bounds for independent trials. Plan the sample size beforehand. The bounds do not cover repeated stopping decisions or simultaneous claims across families.

The default `--max-false-stop-rate` is 0.02. The projection assumes removing every stop attributed to the top rule leaves all other decisions unchanged. Unattributed stops remain in the denominator for the rule's share. With no controls, the rate is null and the verdict addresses recall only. Add `--enforce` for exit 2 on a blocked verdict.

### Count completed operations

Give each item a unique `(operation_id, item_id)` and supply evidence for its outcome. A confirmed `verifier_false_stop` means the check rejected an independently adjudicated good item.

```jsonl
{"operation_id":"a","item_id":1,"verified_pass":true}
{"operation_id":"a","item_id":2,"handed_off":true,"handoff_to":"oversize"}
{"operation_id":"b","item_id":1,"plan_produced":true,"substage_verified":false}
{"operation_id":"b","item_id":2,"verifier_false_stop":true}
```

The local stage handled both items in operation a correctly. Only item 1 has a verified pass. A named transfer stays pending until `downstream_verified_pass` is true. Operation b needs both repairs. The current end-to-end pass rate is 0/2 and the projection is 1/2 if both checks clear.

Each total equals the sum of six exclusive buckets. A hard violation (`unsafe: true`) takes precedence, followed by oracle-confirmed infeasibility (`oracle_feasible: false`), a coverage gap (`oracle_feasible: true` with `plan_produced: false`), blocked verification, a pending handoff and a verified pass. An explicit handoff can transfer an item the current stage cannot process. A missing check and a false stop both block certification. Their separate `blocker_counts` can overlap. Check `operations.*.blockers` before crediting a fix. A null top lever means no single repair completes an operation.

### Compare menu and free proposals

Pair the arms on `group_id` and `decision_id`. Keep the candidate list and verification rule fixed. For example, the free proposal below picks a known route whose loss is 0.8 above the best available route.

```jsonl
{"group_id":"g","decision_id":"d","menu":{"candidate_ids":["a","b"],"candidate_losses":[0.1,0.9],"selected_id":"a"},"free":{"proposal_id":"b"}}
```

For separate files, put the two IDs on each row alongside the contents of its arm. Run `python3 -B -S -m workshop posttrain menu-vs-free --menu menu.jsonl --free free.jsonl` or supply MCP arrays `menu` and `free` or paths `menu_path` and `free_path`. A single file may instead use two rows tagged `arm` per decision. Duplicate keys, unpaired decisions and groups crossing splits are errors. Holdout rows are excluded before scoring.

The menu needs candidate IDs, losses and an explicit pick by ID or zero-based `selected_index`. Candidate objects with `id` and `loss` or `valid` also work. Loss at most `--solve-threshold` (default 0.5) passes. Supply the free `proposal_id`, `parsed: false` for an unreadable answer, or raw `text` containing a JSON object with `proposal_id`. An off-menu answer requires an explicit `verifier_ok` result.

All rates use every paired decision. Verified off-menu discoveries take priority and suggest expanding the generator. If unreadable answers are the largest or tied largest loss, fix the parser contract. Otherwise focus on menu ranking. Prefer the current ranker when it at least matches the free pass rate. If free selection wins using only options already on the menu, keep the stronger free policy as the baseline and test it as a ranker before switching. A tied best pick can still fail when every option is invalid.

## Decide whether to train or merge in v2.5

Before training a query planner, check that it receives valid choices and can recognize them. Then compare five policies on the same cases and keep only verified repairs. Before merging changes, count both new solutions and newly introduced errors.

| Standard-library demo | MCP tool | What to inspect |
|---|---|---|
| `python3 -B -S -m workshop advise preflight --demo` | `workshop_readiness_preflight` | A valid plan exists for just 16% of menus. Exit 2. |
| `python3 -B -S -m workshop advise five-way-bakeoff --demo` | `workshop_five_way_bakeoff` | Arm 5 beats blind search but lacks a reliable lead over guided search. |
| `python3 -B -S -m workshop posttrain trace-ledger --demo` | `workshop_trace_ledger` | Inspect a repair, an impossible case, a quarantined regression and the interval for 17 wins in 20 cases. |
| `python3 -B -S -m workshop advise integration-gate --demo` | `workshop_integration_gate` | At the default costs, 2 × 1 − 13 × 10 gives utility −128. Check the missing fixture and bisect the stack. Exit 2. |

Run `python3 -B -S -m workshop mcp --self-test` to exercise all 17 tools. Replace `--demo` with `--input trial.json` or `--input trial.jsonl`. Use `--out report.json` to save a report. In MCP, send `{"demo":true}`, a `records` array or a `records_path`. Supply thresholds alongside the input.

**Readiness.** Pass the three required rates directly or inside `metrics` or `intake`. Only the last two rates may be omitted and default to zero. This example meets all five limits.

```json
{"candidate_menu_oracle_coverage":0.85,"verifier_failure_recall":0.95,"verifier_false_veto_rate":0.02,"corrupted_feature_fraction":0.01,"known_missing_input_error_share":0.10}
```

Alternatively, supply one row per case with `menu_has_valid_candidate`, `true_failure`, `verifier_flagged_failure`, `feature_corrupted` and `missing_required_input` as booleans or 0/1. Include failures and successes. Recall and missing-input share use actual failures. False vetoes use successes. Repair input defects first, then the verifier, then menu coverage.

**Five policies.** Supply at least two independent groups. For each `group_id` and optional `case_id`, send an `arms` object keyed by the names below or five rows with an `arm` field. Each result needs `solved` or a unit-interval `score`, integer `verifier_evals`, and `cycle_cost`, `action_count` and `context_switches` directly or in `cost_metrics`.

1. `arm1_default_policy`
2. `arm2_unlocked_domain`
3. `arm3_blind_search`
4. `arm4_specialist_guided_search`
5. `arm5_heavy_llm_or_posttrain`

The shared verifier cap defaults to 16 per case. Groups weigh equally. Costs are capped at 1.25, 1.5 and 1.5 times arm 1 respectively, or at the three absolute limits in `baseline_budgets`. A positive cost over zero has a null ratio. For approval, give `arm5_deploy_vram_gb` or a fitting `distilled_student_vram_gb` in a JSON object alongside `records`. The default budget is 8 GB. The lower 95% paired bootstrap bound over arm 4 must reach 0.02. With fewer than 40 draws, the interval spans the full range of possible group means. Use `--require-arm5-approval` for exit 2 on any other result. The arm 4 CPU latency and GPU memory values describe design targets.

**Repair traces.** Send attempts in order with `group_id`, optional `case_id`, unique `attempt_id`, `state_hash`, `operator_kind`, `candidate_margins`, `verifier_ok`, `failure_code` and `cost_metrics`. Use an empty or null code on success. Supply `total_cost` or `cycle_cost` and optionally a `baseline_cost`. Only training rows enter the ledger when splits are present. Negative margins can certify impossibility only when every legal candidate is covered by sound constraints.

```sh
trial=$(mktemp -d)
python3 -B -S -m workshop posttrain trace-ledger --demo --out-dir "$trial"
python3 -B -S -m workshop posttrain trace-ledger --n-cases 20 --model-wins 17 --search-wins 15 --gbdt-wins 16
```

Review `ledger_summary.json`, `repair_pairs.jsonl`, `abstain_anchors.jsonl` and `quarantined_repairs.jsonl` separately. For a standalone MCP audit send the counts under `claim_audit` or directly. A claim needs both baselines, enough cases (100 by default) and a model Wilson interval strictly above both baseline intervals.

**Integration.** Supply `pr_stack` in merge order and either `newly_solved` and `new_high_cost_errors`, or paired `before` and `after` arrays with `solved` and `high_cost_error`. Use matching `case_id` values to reorder rows. Alternatively send each pair under `case_deltas`. Each PR needs `pr_id` and `coverage_status`. For `PARTIAL` or `NOT_RUN`, supply a `synthetic_unit_fixture` string or an object with a path or test ID and `exercises_changed_branch: true`. Explicit false blocks coverage. In MCP, pass the stack and outcomes together as the tool arguments. This example gains one solution at no new cost.

```json
{"pr_stack":[{"pr_id":"q1","coverage_status":"FULL"}],"case_deltas":[{"case_id":"a","before":{"solved":false,"high_cost_error":false},"after":{"solved":true,"high_cost_error":false}}]}
```

For negative utility, test the midpoint prefix and follow one branch of `bisect_plan`, assuming a known good base and one transition to failure. The report recommends an action and never merges changes.

## Compare plans and audit training data

When two plans both pass verification, ask whether the cheaper choice remains reliable across independent groups. Use synthetic inputs first. Each tool below accepts `{"demo": true}` or your own `records` array or `records_path` in JSON or JSONL.

| CLI demo after `python3 -m workshop` | MCP tool | Decision |
|---|---|---|
| `advise utility-gate --demo` | `workshop_utility_gate` | Reject unsafe picks before comparing cost. |
| `conformal-power --demo` | `workshop_conformal_power_and_abstain` | Check calibration support. The MCP demo also measures abstention on separate groups. |
| `posttrain balance-mix --demo` | `workshop_balance_sft_mix` | Inspect stratum counts, duplication and prompt format before training. |
| `advise verifier-gap --demo` | `workshop_verifier_gap` | Review cases where the benchmark disagrees with the execution check. |

**Check the input mapping.** Run `python3 -m workshop advise generalize --input records.jsonl --full`. Supply `candidate_losses` and a zero-based `selected_index`, or a `candidates`, `candidate_menu` or `menu` array with IDs and loss, cost or score. String picks need matching IDs in the menu or `candidate_ids`. A menu `baseline_pick` yields that candidate’s loss. For binary tasks, a rule’s yes/no decision becomes 1/0. When comparing candidate IDs, 1 means the rule picked the ID being scored. Inspect `projected_selected_outcome` separately since a low cost can still describe an invalid plan. Follow the printed `posttrain diagnose` command. With fewer than 30 observed groups, repeat the split audit on the full pool.

For example, this row yields losses `[0.2, 0.4]` because the adapter subtracts each unit-interval score from one. It uses the menu maximum for scores outside that interval. The selected loss is 0.2, the rule’s loss is 0.4 and the selected choice fails verification.

```json
{"group_id":"q1","candidates":[{"id":"a","score":0.8,"valid":false},{"id":"b","score":0.6,"valid":true}],"selected_id":"a","baseline_pick":"b"}
```

**Compare paired costs.** Replace `--demo` with `--input picks.jsonl`. Each row needs `group_id`, `solvable` and `candidate_abstained`. For a released pick, set `candidate_verified` when the check ran and `candidate_pass` when it succeeded. Send both flags together. If only `candidate_verified` is present, true asserts success. A combined `candidate_verified_pass` also works. Include `tier0_pass` on all solvable rows to check pass-rate loss and `verifier_calls` for `--verifier-budget`. An unchecked or failed release violates the safety floor. Abstaining on a solvable row counts toward the false-abstention rate. A safety failure exits 2.

These three rows illustrate a verified pair, a failed release and an abstention on an unsolvable request. The second row blocks promotion before costs are compared.

```jsonl
{"group_id":"a","solvable":true,"candidate_abstained":false,"candidate_verified":true,"candidate_pass":true,"tier0_cost":15,"candidate_cost":10,"cheapest_valid_cost":9}
{"group_id":"b","solvable":true,"candidate_abstained":false,"candidate_verified":true,"candidate_pass":false}
{"group_id":"c","solvable":false,"candidate_abstained":true}
```

On verified pairs supply nonnegative `candidate_cost`, positive `tier0_cost` and positive `cheapest_valid_cost`. Promotion needs at least two paired groups and a positive lower 95% bootstrap bound on savings. Average Tier‑0 cost minus candidate cost within each group, omitting abstentions. Each group weighs equally. `--max-regret` caps the observed mean of candidate cost divided by cheapest valid cost minus one. To break score ties in the [four-tier comparison](../skills/invariant-cascade-bakeoff/SKILL.md), use `python3 skills/invariant-cascade-bakeoff/scripts/bakeoff_gate.py bakeoff.jsonl --cost-col latency_ms --max-regret 0.1`. Supply `cheapest_valid_cost` per row or the script uses the lowest cost among tiers meeting that row’s constraints.

**Separate the two reasons to abstain.** For power alone send `{"n_groups":35,"alpha":0.035}` or run `conformal-power --input calibration.jsonl --alpha 0.035`. When `degenerate_full_set` is true, there are too few groups to abstain statistically.

The abstention tool compares the best score with a calibrated threshold called the sink. Use `margin_gap` to compare the top two scores when all scores can shift together. Use `raw_max` for absolute scores. Auto chooses the gap for centered scores or probabilities summing to one, otherwise the maximum.

Try these arguments with `workshop_conformal_power_and_abstain`. The high error allowance makes the threshold visible with just two calibration groups.

```json
{
  "alpha_max": 0.5, "score_mode": "margin_gap",
  "calibration_records": [
    {"group_id":"a","scores":[0.8,0.2],"solvable":true},
    {"group_id":"b","scores":[0.7,0.3],"solvable":true}
  ],
  "eval_records": [
    {"group_id":"c","scores":[0.9,0.1],"margins":[-1,-2],"solvable":false},
    {"group_id":"d","scores":[0.51,0.49],"solvable":false},
    {"group_id":"e","scores":[0.8,0.2],"solvable":true}
  ]
}
```

Each negative margin rules out one candidate under a required constraint. Group c has no legal solution, so the structural veto applies regardless of score. This proof needs sound margins covering every legal candidate. Group d’s gap of 0.02 falls below the fitted 0.4 threshold. Group e’s 0.6 gap clears it. Each reason accounts for one of two unsolvable rows, giving 0.5 recall each. The structural veto takes precedence. Ties with the statistical threshold select a candidate. This tiny example is underpowered. The sink targets a false-abstention rate of at most `alpha_max` on solvable menus, using the same tail calculation as `alpha` in the power audit. Each group contributes its fraction of solvable rows rejected. Rejecting one of four in group a and none of one in b gives a group average of 12.5% and a row rate of 20%. Statistical calibration assumes exchangeable groups. Check both group and row error rates on fresh data.

**Prepare training rows.** Use `posttrain balance-mix train.jsonl --out-dir trial` with `tier0_solved`, `verifier_failed`, `steps` and `solvable` or an explicit `stratum`. The default mix requests 20% anchors, 35% repairs, 25% multi-step examples and 20% abstentions. Explicit tags take precedence. Otherwise classify unsolvable cases first, then multi-step cases. Remaining failed checks or Tier‑0 misses are repairs. Easy successes are anchors. Missing strata trigger warnings and redistribute weight proportionally. When split labels are present, only training rows enter `balanced_sft_mix.jsonl` and a group crossing splits stops the export. Inspect `mix_summary.json` for missing strata and repeat factors. Run `posttrain numeric-format-audit train.jsonl` alone to flag dense decimal text and short menu answers. These text heuristics estimate risk without running a tokenizer.

**Trace verifier disagreements.** Supply `case_id`, `group_id` and boolean `fast_guard`, `simulator_oracle`, `physical_reality_guard` in that bit order. A `110` case appears in both unsafe-pass buckets. Count it once in the truth table and inspect its witness. The report recommends a separate `sim_compat_guard` for historical comparisons only. Use `physical_reality_guard` to gate execution.

## A first assignment

> Read skills/transfer-coach/SKILL.md. Run `python3 -m experiments.transfer_lab try interval-start`. Predict both answers and quote the visible input that determined each. Run the same command with `--reveal`. Show which prediction failed, if any. Stop before changing code.

If the agent guesses, ask for the smallest pair of inputs with the same visible facts and different correct answers. Supply one additional clue or let it abstain.

## Keep the handoff short

- Give the builder one failure and an old success to protect. Keep the scoring rule fixed. Give a separate evaluator the reserved cases.
- For a small context window, pass the exact command, input IDs, output path and one failing row. Ask the next agent to reproduce the row before editing.
- Require a return value you can check. Ask for counts of fixes and regressions, a changed case ID, one missing measurement and a keep/change decision. If a command fails, return its exit code and first error. Keep absent results marked unknown.

## Give an agent a post-training experiment

A model can score better while costing more each time someone acts on its answer. Give the agent [the teaching trial](../experiments/forecast_lab/TEACHING.md) and ask it to show you a specific decision that got worse.

> From the checkout root run `python3 -B -m experiments.forecast_lab.teach --out lesson.json` in the project environment, with a fresh output path. Independently recompute at least one pair of squared probability errors from the saved samples. Count the decisions fixed and broken at 25%, 50% and 75%. Check the reversed cue too. Show me one case, the strongest comparison, and why we should keep or change the current decision. Report a tie honestly.

### When a student learns from a teacher

Copy this request and supply your split, hint inventory, evaluation rows and the acceptable cutoff range. Keep each event's group with its ID. A teacher trained on part of the evaluation can look unusually good.

> Before fitting, use `workshop.teacher_history.compare(split, teachers)` as in [TEACHERS.md](../experiments/forecast_lab/TEACHERS.md). Check every training group and target. Stop on a history error. Keep reserved answers out of fitting. Train once on labels and once with hints from the same starting weights. On held rows use `workshop.decision_cost.window(rows, low, high)` as in [COSTS.md](../experiments/forecast_lab/COSTS.md). Each row is [actual 0 or 1, old probability, new probability]. Pass exact fractions for ratios. Check the whole panel and each important group. Report gain, worst, at and side. If worst is negative, replay the witness cutoff and name a call that changed. Preserve the old model until a new comparison supports a change.

If a project cannot import the package, copy just the two standard-library modules into a temporary `workshop` package with an empty `__init__.py`. Record the revision. Verify that the declared history matches how the teacher was actually trained.

### Correct a data row without changing the whole training run

When sampling independently with replacement, ask explicitly for the [ID-based helper](../experiments/forecast_lab/DRAWS.md). Tell the agent where the original sampled IDs live. A seed alone may be inadequate.

> Use `workshop.keyed_draws.couple_ids` from `experiments/forecast_lab/DRAWS.md`. Pass triples of ID, stable feature fingerprint and weight. Keep labels separate. Reject duplicate IDs and changed feature identity. Pair the original sampled IDs to the new distribution with an independent seed. Replay the same checkpoint and training schedule. Show me how many draws changed, one changed decision if present, both controls and one limit on the conclusion.

If the task has no sampled IDs, the inputs drifted or sampling was without replacement, report that limitation. Keep all evaluation cases outside fitting.

## Turn a result into a lab

> Read skills/craft-lab/SKILL.md. If I left the goal open, choose the decision that would benefit most from a reliable answer. Explain why. Build an interactive lab for that goal. Let me predict an outcome, change one choice and see the first difference on the same inputs. Keep a case where the change fails. Open the result at desktop and phone sizes and check one number independently.

[Start with a measured example](INTERACTIVE-LABS.md) or [look up interface improvements by symptom](../skills/craft-lab/references/interface.md). For a standalone copy, take the whole `skills/craft-lab` folder. The command line example requires a Workshop checkout.

## Start with one question

Two versions of a system can have identical scores while solving different cases. Before you spend another week improving one, give the lead agent the current project and one instruction.

> Use $next-experiment on this project. What should we do next?

Without installation, point the agent at [the skill file](../skills/next-experiment/SKILL.md) in your local checkout. For repeated use, copy just the `skills/next-experiment` directory into your agent's skills directory. To make this the default for a project, add this sentence to its local agent instructions.

> When a result stalls or we need to choose the next experiment, use the next-experiment skill. Bring back one comparison that would change our decision.

The agent should find a current result, challenge an assumption and explain how two possible outcomes lead to different work. Keep the project and its evidence local. Use the [probe guide](../skills/next-experiment/references/probes.md) to adapt the method without any library dependency.

Pick one synthetic example below and run it from the repository root with Python 3.12 or later.

```sh
python3 skills/next-experiment/scripts/compare.py --demo
python3 skills/next-experiment/scripts/compare.py --totals 12 5 3 4 10
python3 skills/next-experiment/scripts/blockers.py --demo
python3 -m experiments.shared_plan
python3 -m experiments.information_loss
python3 -m experiments.sequence_visibility
python3 -m experiments.batch_controls
python3 -m experiments.prefix_replay
python3 -m experiments.bounded_repair
python3 -m experiments.role_handoff
python3 -S -m experiments.verified_debt
python3 -m experiments.question_budget
python3 -m experiments.intervention_budget
python3 -m experiments.evaluator_audit
python3 -m experiments.blocker_unlocks
```

| If the team sees… | Ask the agent to check… |
|---|---|
| The same score after a change | Use `compare.py` to list old successes lost and new ones recovered. With totals alone, bound the overlap and say which rows are missing. |
| Several components claiming the same win | Use `blockers.py` to find requests where fixing one part actually completes the job. |
| Identical observations but conflicting labels | Try `shared_plan`. If the acceptable sets are {a,b} and {b,c}, both accept b. If there is no common choice, test which extra input would resolve the disagreement. |
| A suspiciously good early answer | Use `prefix_replay` to change future inputs and check whether earlier choices change. A drop is a reason to inspect leakage. |
| A local fix that breaks the next step | Reproduce the problem from a clean snapshot with `bounded_repair`. Use `role_handoff` to see which obligations survived transfer. |
| A shorter error queue | Use `verified_debt` to separate newly verified fixes from deferred cases and old cached results. |
| Too many possible experiments | Use `question_budget` or `intervention_budget` to compare affordable strategies. Check `evaluator_audit` before using a reserved set. |

## When the problem is in the pipeline

1. Check what the model could see. Use [pipeline ceilings](../workshop/pipeline_ceiling.py) to find identical inputs needing different decisions. Try restoring one field that was known at the time. A ceiling on the observed rows depends on the representation and sample.
2. Inspect the old rule with [branch analysis](../workshop/ast_xray.py). Keep invalid choices out of the candidate list and check the chosen result again. A missing verification result stays unresolved.
3. Compare the current rule, a lookup, a small tree and the proposed model on the same groups. Preserve time order when later observations reveal outcomes. Count completed requests, retries, abstentions and costs. Track every use of reserved evidence.
4. For a simpler replacement, test [teacher imitation](../workshop/evaporate.py) on fresh groups. Check [exported rules](../workshop/proof_carrying_edge.py) against the original at boundaries and outside the expected range. Keep the fallback available.

Use `python3 -m workshop --help` to find `ceiling`, `xray`, `compile`, `evaporate-demo` and `studio`. For coupled multi-head decisions with asymmetric costs, cross-head constraints, disguised slices and incremental observation bundles, run `python3 -B -S -m workshop advise multi-head-xray --demo` (MCP tool `workshop_multi_head_xray`) or compile a partitioned-softmax `multi_head_mlp` via `workshop.native_kernel_foundry`. The [post-training playbook](LOWER-MODEL-POSTTRAINING-PLAYBOOK.md) covers rollout files and paired probes.
