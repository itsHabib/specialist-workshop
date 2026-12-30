# Specialist Workshop

When your software makes a repeated decision with hard safety rules and real failure costs (routing requests, ranking plans, pricing risk, or fine-tuning a small model), **Specialist Workshop** checks whether a simple `< 0.05 ms` lookup table or decision tree already beats a neural net, wraps model predictions in plain-code safety checks before and after the model runs (*pre/post guards*), catches train/test group leaks, and pinpoints why fine-tuning stalled (missing examples vs. bad probability calibration) — using **zero external Python dependencies**. Rather than promising that models or agents avoid mistakes automatically, it gives you concrete CPU checks (from catching a single broken directory entry after six edits to compiling fast native C CPU code for compact models like `ibm-granite/granite-4.2-3b`) so you can prove what actually improved before shipping or training.

### Start with one command (Python 3.12+, standard library)

If you or a small agent need to decide what to try next, describe the decision from the checkout root.

```sh
python3 -B -S -m workshop guide --goal "Flag late parcels" --fp-cost 4 --fn-cost 1 --scope synthetic_lab
```

Here a false alarm costs four times as much as a miss. Use the five lines as a template for your own observations in `rows.jsonl`, then follow only `NEXT_COMMAND`. With data ready, start with `--input rows.jsonl` in place of `--goal`. The guide lists blocked actions and records each verified step in `.workshop_playbook.json`. Use a separate state file for each dataset. For PowerShell, use `python` and add `--shell powershell`.

MCP clients can start with [`workshop_guide_me`](docs/AGENT-ADOPTION.md#one-command-at-a-time) and the same goal or file. A rate measured on one dataset cannot block a different dataset. Run `python3 -B -S -m workshop advise preflight --scope synthetic_lab --dataset rows.jsonl` on labeled verifier observations to measure readiness directly.

### 60-Second Copy-Paste Quickstart (stdlib Python 3.12+)

```sh
python3 -B -S -m workshop advise generalize --demo
python3 -B -S -m workshop advise preflight --demo   # intentionally exits 2 when candidate coverage is too low to train
python3 -B -S -m workshop mcp --self-test
```

[Grove](docs/GROVE.md) · [Build an interactive lab](docs/INTERACTIVE-LABS.md) · [`$next-experiment`](skills/next-experiment/SKILL.md) · [Improve a decision](docs/IMPROVE.md) · [60-Second CPU Quick Start](#60-second-cpu-intuition--quick-start) · [Lower-Model MCP Autopilot](experiments/advisor_lab/README.md) · [Post-Training Playbook](docs/LOWER-MODEL-POSTTRAINING-PLAYBOOK.md) · [Forecast & Decision Trials](experiments/forecast_lab/README.md) · [14 Agent Skills](#give-an-agent-one-job) · [Agent Adoption Guide](docs/AGENT-ADOPTION.md)

| Pillar | Modules & Labs | What It Solves |
|---|---|---|
| **1. 5-Regime Post-Training & Curriculum Foundry** | [`workshop/posttrain_foundry.py`](workshop/posttrain_foundry.py) · [`workshop/posttrain_xray.py`](workshop/posttrain_xray.py) · [Playbook](docs/LOWER-MODEL-POSTTRAINING-PLAYBOOK.md) | `Pass@K` vs `Top-1` bottleneck diagnosis (`CAPABILITY_DEFICIT` .. `CALIBRATION_DRIFT`), deceptive Top-1/Top-2 hard-negative mining, variance-quarantined GRPO, and replay mix checks. |
| **2. Decision-Cost, Observation-Value & Keyed-Draw Trials** | [`decision_workshop/`](decision_workshop/) · [`experiments/forecast_lab/`](experiments/forecast_lab/README.md) · [`decision_cost.py`](workshop/decision_cost.py) · [`observation_value.py`](workshop/observation_value.py) · [`displacement.py`](workshop/displacement.py) · [`keyed_draws.py`](workshop/keyed_draws.py) | Asymmetric jump-boundary cost sweeps ([`COSTS.md`](experiments/forecast_lab/COSTS.md)), `+1s` observation delay vs coordinate-jitter pricing ([`TIMING.md`](experiments/forecast_lab/TIMING.md), [`DISPLACEMENT.md`](experiments/forecast_lab/DISPLACEMENT.md)), and seed-aligned ablation draws ([`DRAWS.md`](experiments/forecast_lab/DRAWS.md)). |
| **3. Native C11/SIMD Inference Kernel Foundry** | [`workshop/native_kernel_foundry.py`](workshop/native_kernel_foundry.py) · [`native-c-kernel-foundry`](skills/native-c-kernel-foundry/SKILL.md) | Compiles distilled MLPs & Set-Attention specialists into zero-dependency `clang -O3` C11/Accelerate & C99 `.dylib`/`.so` kernels (`~160 µs` inference, bit-exact numerical parity gates). |
| **4. Tactile Counterfactual Lab UIs, Stdio MCP Server & 14 Portable Agent Skills** | [`workshop/mcp_server.py`](workshop/mcp_server.py) · [`workshop/next_step_advisor.py`](workshop/next_step_advisor.py) · [`workshop/lab_ui.py`](workshop/lab_ui.py) · [`workshop/instrument_lab_ui.py`](workshop/instrument_lab_ui.py) · [`skills/`](skills/) | Zero-dep stdio MCP autopilot (`python3 -m workshop mcp`, `< 400`-token prescriptions & `.workshop_ratchet.json`), CSP-locked SHA-256 pre-commit canvas labs, `<= 4,096 B` thin-client shells, and drop-in fail-closed agent skills ([`ask-workshop`](skills/ask-workshop/SKILL.md), [`posttrain-specialist`](skills/posttrain-specialist/SKILL.md), [`next-experiment`](skills/next-experiment/SKILL.md), [`contract-lock-harness`](skills/contract-lock-harness/SKILL.md)). |

---

## 60-Second CPU Intuition & Quick Start

You updated six entries in a directory. The model still gets 15 of 18 unchanged entries right. Is it safe to switch? It now gets one old answer wrong and another one right.

Specialist Workshop helps you find those swaps, compare training methods and test a fix on fresh examples. Start with the directory experiment on your CPU.

From the checkout root, try this with Python 3.12 or newer. It uses only the standard library.

```sh
python3 -B -S -m experiments.scaling_lab.inspect_loss
```

Find `lost` and `recovered` in the output. Entry 13 got worse and entry 9 improved. The [scaling lab](experiments/scaling_lab/README.md) lets you replay the updates and test what happens if the model practices old answers alongside the corrections.

### Compare equally successful choices in v2.4

Two query planners pass the same checks. The current rule (Tier‑0) pays for a slower plan. Run the synthetic comparison to see whether switching saves enough across independent query groups.

```sh
python3 -B -S -m workshop advise utility-gate --demo
python3 -B -S -m workshop advise utility-gate --demo --max-regret 0.02
python3 -B -S -m workshop conformal-power --n-groups 35 --alpha 0.035
python3 -B -S -m workshop advise verifier-gap --demo
trial=$(mktemp -d)
python3 -B -S -m workshop posttrain balance-mix --demo --out-dir "$trial"
python3 -B -S -m workshop posttrain numeric-format-audit --demo
python3 -B -S -m workshop mcp --self-test
```

The first comparison promotes the cheaper planner. The second keeps Tier‑0 because the proposed plans still cost more than 2% above the cheapest valid choices on average. At 3.5% target error, 35 groups leave only one observation in the tail. Look for `order_statistic_k` and `recommended_min_groups` in the power audit.

For your own menus, run `python3 -m workshop advise generalize --input records.jsonl` and inspect the selected losses and group warning before running the next command printed in `companion_cli_command`. The [agent guide](docs/AGENT-ADOPTION.md#compare-plans-and-audit-training-data) describes the row formats, abstention rules and four additional MCP tools.

### Decide whether to train or merge in v2.5

A query planner can only rank the plans it receives. In the first demo, just 16% of menus contain a valid plan. Fix candidate generation before training. The next demos compare search policies, extract verified repairs and check the cost of merging a stack of changes.

```sh
python3 -B -S -m workshop advise preflight --demo
python3 -B -S -m workshop advise five-way-bakeoff --demo
python3 -B -S -m workshop posttrain trace-ledger --demo
python3 -B -S -m workshop advise integration-gate --demo
```

Run these separately. The first and last intentionally exit 2. In the routing trial, compare the lower confidence bounds for arm 5 against blind search and specialist-guided search. The advantage over the specialist is too uncertain to justify the larger model.

The [agent guide](docs/AGENT-ADOPTION.md#decide-whether-to-train-or-merge-in-v25) covers `workshop_readiness_preflight`, `workshop_five_way_bakeoff`, `workshop_trace_ledger` and `workshop_integration_gate`. Run `python3 -B -S -m workshop mcp --self-test` to check all 18 tools locally.

### Check verifier evidence in v2.7

A parcel sorter catches nine out of nine planted routing errors. Can the team claim at least 95% recall? The one-sided 95% lower confidence bound is only 71.7%. With no misses, it takes 59 independent trials to clear the target.

```sh
python3 -B -S -m workshop advise planted-faults --demo
python3 -B -S -m workshop advise abstain-audit --demo
python3 -B -S -m workshop posttrain menu-vs-free --demo
```

The first report also identifies the rule responsible for four of five false stops. The second counts a transfer to another sorting stage separately from verified delivery. The third finds a valid route missing from the candidate list. See the [input examples and interpretation guide](docs/AGENT-ADOPTION.md#check-verifier-evidence-and-paired-rollouts) to repeat these audits on your own data.

### Audit coupled multi-head calls and disguise traps in v2.8

When one state vector predicts multiple coupled heads under asymmetric failure costs and deceptive surface cues, audit per-head Brier, Bayes-cutoff cost, cross-head contradictions and incremental observation value across sealed groups, or compile a partitioned-softmax `multi_head_mlp` directly to C11.

```sh
python3 -B -S -m workshop advise multi-head-xray --demo
python3 -B -S -m experiments.nfl_presnap_lab.benchmark
```

See [the 5-head tactical benchmark results](experiments/nfl_presnap_lab/RESULTS.md) for lookup-vs-tree-vs-posttrained-cascade numbers, marginal observation pricing and sub-10 µs C11 parity checks.

### Run the full workshop

Use a fresh environment for the [project dependencies](requirements.txt).

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
```

**Check a proposed training run.** This CPU demo uses built-in synthetic scores and needs no account, weights or input files.

```sh
trial=$(mktemp -d)
python3 -m workshop posttrain demo --out-dir "$trial"
python3 -m workshop lab-ui verify --input "$trial/lab.html"
python3 skills/posttrain-specialist/scripts/foundry_gate.py --demo
```

Look for `CALIBRATION_DRIFT`. The selected answers can be good even when the reported uncertainty misses its target. Inspect `$trial/diagnosis.json` and open `$trial/lab.html` to try a different choice. The last command checks both an accepted plan and a deliberately blocked one.

**Train a student locally.** A point is moving. Predict whether it finishes above its start. A teacher gets a later reading during practice. Run three students from identical weights, then see which decisions change when the cue reverses.

```sh
python3 -B -m experiments.forecast_lab.teach --seed 261226 --passes 12 --share 100 --out "$trial/lesson.json"
```

[Read the trial](experiments/forecast_lab/TEACHING.md) · [Check teacher history](experiments/forecast_lab/TEACHERS.md) · [Pair training draws after a correction](experiments/forecast_lab/DRAWS.md) · [Measure the cost of changed calls](experiments/forecast_lab/COSTS.md)

### Share the teaching trial

Build a [portable exercise](experiments/forecast_lab/KIT.md) in a fresh location. The recipient needs Python 3.9+ and can run the second command without an agent or a checkout.

```sh
python3 -m experiments.forecast_lab.kit --out workshop-trial.zip
python3 -I -S workshop-trial.zip
```

## Pick a question

- **[Which forecast should I trust?](experiments/forecast_lab/README.md)** Commit to a prediction, reveal where the point landed, then [try the local API](experiments/forecast_lab/API.md).
- **[Will more updates help?](experiments/scaling_lab/README.md)** Correct six answers and count old successes that disappear.
- **[Does a shortcut survive a new case?](experiments/transfer_lab/README.md)** Find the regression hidden by an unchanged average.
- **[Can a flock still land when the wind changes?](docs/GROVE.md)** Draw a route and undo a borrowed move.
- **[What should I train on my own data?](docs/LOWER-MODEL-POSTTRAINING-PLAYBOOK.md)** Diagnose candidate losses, plan a short run and measure retention.
- **[Can I inspect a decision offline?](docs/INTERACTIVE-LABS.md)** Predict before revealing the outcome. Use `python3 -m workshop studio --help` to export the policy explorer.

## Where to look next

| Question | Modules and examples | Limit |
|---|---|---|
| Can I run a small model locally? | [Native kernels](workshop/native_kernel_foundry.py) and [instrument export](workshop/instrument_lab_ui.py) | Compare outputs and time your own shape on the target hardware. |
| Which examples should I retrain on? | [Candidate and replay analysis](workshop/posttrain_foundry.py) and the [post-training skill](skills/posttrain-specialist/SKILL.md) | A proposed replay mix can still lose previously solved cases. |
| Did the model improve or just rank answers better? | [Candidate support](workshop/posttrain_xray.py) and [interactive comparisons](workshop/lab_ui.py) | Keep the candidate budget, trial groups and scoring rule fixed. |
| How wide should a prediction interval be? | [Group calibration](workshop/conformal.py), [evaluation history](workshop/holdout_wear_budget.py) and [area checks](experiments/forecast_lab/REGIONS.md) | Coverage depends on how groups were sampled. Exchangeable calibration and test units are a key assumption. No automatic guarantee applies to every subgroup or to a distribution shift. |
| Can a rule replace a model? | [Input limits](workshop/pipeline_ceiling.py), [branch inspection](workshop/ast_xray.py) and [portable rules](workshop/proof_carrying_edge.py) | Validate the allowed input range and compare implementations. |
| Should a smaller model retry? | [Retry trial](docs/RETRY-EXPERIMENT.md) and [lab guide](docs/INTERACTIVE-LABS.md) | Check delays across the full batch. |

## Give an agent one job

Point the agent at one file below. Keep the checkout available for scripts and experiments. The [agent guide](docs/AGENT-ADOPTION.md) includes short prompts and handoffs for smaller models.

> Read skills/transfer-coach/SKILL.md. Run `python3 -m experiments.transfer_lab try interval-start`. Write down your prediction, then repeat with `--reveal`. Give me the first counterexample, the revised rule and a fresh test that could break it.

| Skill | Job |
|---|---|
| [ask-workshop](skills/ask-workshop/SKILL.md) | Get one checked next command from a goal, a decision table or a rollout file. |
| [first-slice](skills/first-slice/SKILL.md) | Plan the first working version and its acceptance test. |
| [next-experiment](skills/next-experiment/SKILL.md) | Find one comparison that would change the next decision. |
| [contract-lock-harness](skills/contract-lock-harness/SKILL.md) | Freeze scoring and check that planted defects fail. |
| [pairwise-coldstart-interview](skills/pairwise-coldstart-interview/SKILL.md) | Learn preferences and vetoes from pairs of examples. |
| [counterfactual-data-engine](skills/counterfactual-data-engine/SKILL.md) | Record alternatives, repairs and group splits. |
| [policy-xray](skills/policy-xray/SKILL.md) | Inspect rule boundaries and missing inputs. |
| [invariant-cascade-bakeoff](skills/invariant-cascade-bakeoff/SKILL.md) | Compare a learned policy with simple rules under the same constraints. |
| [transfer-coach](skills/transfer-coach/SKILL.md) | Turn one mistake into a check on a new case. |
| [training-readiness](skills/training-readiness/SKILL.md) | Compare update budgets against old and new skills. |
| [posttrain-specialist](skills/posttrain-specialist/SKILL.md) | Separate missing answers from poor choices and check replay. |
| [native-c-kernel-foundry](skills/native-c-kernel-foundry/SKILL.md) | Compile supported weights to C and check numerical agreement. |
| [craft-lab](skills/craft-lab/SKILL.md) | Build an interactive comparison around one decision. |
| [instrument-lab-ui](skills/instrument-lab-ui/SKILL.md) | Record a prediction before revealing the outcome and audit the export. |

## Local development

```sh
python3 -m uvicorn workshop.app:app --host 127.0.0.1 --port 8787 --workers 1
```

Open [Task packages](http://127.0.0.1:8787/packages), import the [support example](examples/support-intake.package.json) and select **Run majority baseline**. The same practice answer gets both development cases wrong. Inspect the results before investing in training. The baseline works without model weights.

[Try the steps on another task](docs/MONDAY.md) · [Train with a later clue](http://127.0.0.1:8787/teach) · [Run the forecast replay](experiments/forecast_lab/README.md)

![Support intake baseline with two development cases and the saved result](artifacts/public-packages-desktop.png)

The optional Apple Silicon backend downloads [pinned model files](workshop/local_model.py) on first use. Keep credentials, weights, private exports and `.state/` outside Git. Run `python3 -m pytest -q` for the test suite.

[Design](docs/DESIGN.md) · [Decision tools](docs/DECISION-MAKER.md) · [Publication notes](docs/PUBLICATION.md) · [License](LICENSE)
