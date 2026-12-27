# Which training step should we take?

You corrected one batch of mistakes. Now the model fails questions it handled yesterday. Begin with one old success that broke. Check whether the right answer was present in its candidate list, whether it was scored correctly and which information was available at decision time.

## Before scheduling a longer run

| Question | Evidence |
|---|---|
| Did training cause the change? | [Keep unrelated draws paired](../experiments/forecast_lab/DRAWS.md) and train a control with no edit. |
| Did the teacher convey a useful signal? | [Fit the same student with labels, matched hints and rotated hints](../experiments/forecast_lab/TEACHING.md). Verify the [history](../experiments/forecast_lab/TEACHERS.md) first. |
| Does the new score change a real choice? | [Compare the cost of mistakes](../experiments/forecast_lab/COSTS.md) at the intended threshold. If settings vary, [find a loss between presets](../experiments/forecast_lab/COSTS.md#find-a-loss-between-the-presets). |
| Would waiting or a simple rule do as well? | [Match observation times](../experiments/forecast_lab/TIMING.md). |
| Should we try more updates? | [Check progress across budgets](../experiments/scaling_lab/README.md) and count lost skills on fixed probes. |

Write down what result would make you stop. Freeze the baseline, group split, metric, unacceptable regressions and update budget. Keep the answer key with a separate evaluator. A result on a panel you already inspected is useful for debugging. Reserve new groups for a claim about transfer.

## Inspect a candidate list

If the losses are `[1.4, 0.6, 1.2, 1.7]` and the model picks the first, it misses a threshold of 1.0 even though the second answer passes. A better selector could help. If every candidate exceeds 1.0, rescoring that list cannot solve the case.

| Diagnosis | First comparison |
|---|---|
| `CAPABILITY_DEFICIT` | Check for a missing input. Try a verified demonstration on fresh groups. |
| `SELECTION_GAP` | Freeze the candidates. Compare the first pick and the verifier's choice. |
| `SLICE_BLINDSPOT` | Pair ordinary and shifted examples. Add targeted practice and replay old skills. |
| `CALIBRATION_DRIFT` | Refit uncertainty on separate calibration groups. Check coverage and answer set size. |
| `FRONTIER_READY` | Confirm splits, retention and decision costs independently before increasing the budget. |

## Run on synthetic inputs

From the [project environment](../README.md#quick-start), generate small JSON Lines files. The fixture supplies four attempts per case and paired probe scores for testing the analysis path.

```sh
run=$(mktemp -d)
python3 - "$run" <<'PY'
import json
import sys
from pathlib import Path
from workshop.posttrain_foundry import build_demo_foundry_spec

root = Path(sys.argv[1])
spec = build_demo_foundry_spec()
for name in ("rollout_records", "before_records", "after_probe_records"):
    with (root / (name + ".jsonl")).open("x") as stream:
        for record in spec[name]:
            print(json.dumps(record), file=stream)
for split, groups in spec["split_groups"].items():
    (root / (split + ".json")).write_text(json.dumps(groups))
PY
```

### Diagnose, select examples and check the plan

Keep `run` set in the same shell. The commands analyze records and write a training plan without launching a trainer.

```sh
python3 -m workshop posttrain diagnose "$run/rollout_records.jsonl" --k-values 1,2,4 --solve-threshold 1.0 --hard-slice disguised_regime_shift --out "$run/diagnosis.json"
python3 -m workshop posttrain curriculum "$run/rollout_records.jsonl" --solve-threshold 1.0 --min-margin 0.05 --out-dir "$run/curriculum"
python3 -m workshop posttrain replay-mix "$run/before_records.jsonl" "$run/after_probe_records.jsonl" --solve-threshold 1.0 --retention-floor 0.98 --out "$run/replay.json"
python3 -m workshop posttrain manifest --group-key group_id --out "$run/manifest.json"
python3 -m workshop posttrain manifest --validate "$run/manifest.json"
python3 skills/posttrain-specialist/scripts/foundry_gate.py --rollouts "$run/rollout_records.jsonl" --manifest "$run/manifest.json" --before "$run/before_records.jsonl" --after "$run/after_probe_records.jsonl" --train-groups "$run/train.json" --val-groups "$run/val.json" --holdout-groups "$run/holdout.json" --solve-threshold 1.0 --k-values 1,2,4 --planned-stage sft
```

## Use your own data

Use a fresh output directory. Replace fixture inputs with measured files. Adjust task, group key, slice, candidate counts, thresholds and planned stage together.

- **Candidates.** Include `case_id`, `group_id`, `baseline_loss`, ordered `candidate_losses`, zero-based `selected_index`, `slices` and candidate payloads. Lower loss wins. Only mine training groups. Run diagnosis separately on development groups. Filter ambiguous pairs before fitting. Exclude groups with no reward variation from relative updates.
- **History.** Supply three nonempty JSON arrays of group IDs for training, validation and sealed evaluation. Match them to actual records, including any teacher's [training history](../experiments/forecast_lab/TEACHERS.md). A split check only sees declared identifiers.
- **Probes.** Match unique `case_id` values and `selected_loss` before and after a short update. Check that both sets cover the same IDs. Count how many prior successes still pass and how many old failures now pass. Measure again after fitting with the proposed replay weights. Keep probe answers out of the replay buffer.
- **Missing inputs.** Compare a single-reading baseline, a student trained with some history hidden and a student with full history on the same groups. If identical readings require opposite decisions, identify an extra observation that would distinguish them.
- **Stop conditions.** Inspect `violations` on gate exit 2. An omitted probe or coverage estimate leaves that question open. Keep the baseline when regressions exceed budget.

For a short assignment, give an agent the [post-training skill](../skills/posttrain-specialist/SKILL.md) and one failing case.
