# Specialist Workshop

You updated six entries in a directory. The model still gets 15 of 18 unchanged entries right. Is it safe to switch? It now gets one old answer wrong and another one right.

Specialist Workshop helps you find those swaps, compare training methods and test a fix on fresh examples. Start with the directory experiment on your CPU.

## Quick start

From the checkout root, try this with Python 3.12 or newer. It uses only the standard library.

```sh
python3 -B -S -m experiments.scaling_lab.inspect_loss
```

Find `lost` and `recovered` in the output. Entry 13 got worse and entry 9 improved. The [scaling lab](experiments/scaling_lab/README.md) lets you replay the updates and test what happens if the model practices old answers alongside the corrections.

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
