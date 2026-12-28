# Give a small agent a checkable job

Start with one decision, a fixed example and a way to tell whether the answer is right. Give the agent one [skill](../README.md#give-an-agent-one-job), the input path and a stopping condition. Run from the checkout root in the [project environment](../README.md#quick-start).

For smaller models (`3B–8B` open models or lightweight coding agents), mount the zero-dependency stdio MCP server via [`.mcp.json`](../.mcp.json) (`python3 -B -m workshop mcp`) and point the model at [`skills/ask-workshop/SKILL.md`](../skills/ask-workshop/SKILL.md). Instead of reading all skills at once, the model executes three compact calls (`workshop_generalize_problem -> workshop_diagnose_and_next_step -> workshop_ratchet_compare`), receiving `< 400`-token prescriptions and automatic `.workshop_ratchet.json` regression protection ([8-trap benchmark](../experiments/advisor_lab/README.md)).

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

Use `python3 -m workshop --help` to find `ceiling`, `xray`, `compile`, `evaporate-demo` and `studio`. The [post-training playbook](LOWER-MODEL-POSTTRAINING-PLAYBOOK.md) covers rollout files and paired probes.
