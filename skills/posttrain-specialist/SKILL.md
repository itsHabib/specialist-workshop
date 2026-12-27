---
name: posttrain-specialist
argument-hint: "[rollout JSONL, GPU post-training manifest JSON, or probe retention logs]"
user_invocable: true
description: Diagnose missing candidates and weak selection, check split membership, compare training targets, plan replay and inspect proposed training manifests.
---

# Decide whether more training is warranted

Start from a failed decision and a previously correct one. Record when the answer is needed, what inputs exist then, the cheapest comparison and the maximum tolerated regression. Freeze scoring and evaluation groups separately from the builder. Keep later labels and all probes outside fitting. Run the Foundry checks before launching or promoting a training stage.

When you have a Workshop checkout, use the smallest relevant check from `experiments/forecast_lab/`. A copied skill provides instructions. Running its checks requires the checkout because the script imports `workshop.posttrain_foundry`.

* For teacher hints, read `TEACHERS.md` and `TEACHING.md`. Hold initial weights and update count fixed. Compare real hints against both labels and displaced hints.
* For changed training data, give the implementing agent this request.

  > Use `workshop.keyed_draws.couple_ids` as shown in `experiments/forecast_lab/DRAWS.md` for independent draws with replacement. Pass (ID, stable feature fingerprint, weight). Keep labels separate. Hold on duplicate or changed identity. Use original sampled IDs and an independent coupling seed. Keep probes outside fitting. Report changed draws, reassigned labels and decisions helped and hurt.

* Before promoting, compare real decision costs at a preselected cutoff (`COSTS.md`). An inconclusive comparison is a reason to keep the baseline. A suggested replay mix still needs a measured retention check.

## Check a plan locally

Run from the checkout root in the project environment.

```sh
python3 skills/posttrain-specialist/scripts/foundry_gate.py --demo
```

Inspect both the accepted plan and the intentionally blocked plan. Use the [playbook](../../docs/LOWER-MODEL-POSTTRAINING-PLAYBOOK.md) for a synthetic file generator and commands for your own evidence. Use `python3 skills/posttrain-specialist/scripts/foundry_gate.py --help` for optional inputs. Record exactly which checks had data. On exit 2 inspect `violations` and stop the planned step.

## Give a smaller agent one comparison

> Read one failing training case. Report its ID, selected loss, best available loss and solve threshold. If no candidate passes, name one missing input or demonstration to test. If a good candidate was rejected, show the pair and check for a tie. Stop before fitting.

> Match baseline and probe by case ID. Stop on duplicate or unmatched IDs. Give me the old successes retained over all old successes, one lost case if present and the new solves. Keep the scoring threshold fixed. Report an empty denominator as unknown.

With only prose, ask for a candidate list, the selected index, the acceptance rule and the group assignment. Work one example by hand. Mark automated checks as unrun. Keep the baseline until a measured comparison supports a change.
