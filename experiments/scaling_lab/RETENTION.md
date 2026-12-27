# When the score stays the same

A model practiced six revised directory entries. After 48 updates it answered 15 of the other 18 correctly. After 96 it still answered 15 correctly. If you promised to preserve every previously correct answer on those 18 entries, is the second checkpoint safe?

Open the interactive report and try **Same score. Same answers?** before reading further. To see the measurements as JSON, run this from the repository root.

    python3 -B -m experiments.scaling_lab.inspect_loss

## Compare identities

The default example uses replay, width 12 and seed 1. Of the 18 unchanged answers, 14 stayed right and two stayed wrong. Entry 9 recovered. Entry 13 regressed. That single loss breaks the promise even though both totals are identical.

Use the same check on your own predictions with three mappings keyed by opaque case ID. Only include cases whose correct label stayed fixed. A shuffled file is fine. A missing case raises an error. Check for duplicate IDs before making a mapping because a dictionary can silently discard duplicates.

```python
from workshop.retention import retention

target = {"9": 1, "13": 1}
earlier = {"9": 0, "13": 1}
later = {"13": 3, "9": 1}
audit = retention(target, earlier, later)
assert audit["correct_before"] == audit["correct_after"] == 1
assert audit["lost"] == ["13"]
assert audit["recovered"] == ["9"]
```

A changed wrong answer still counts as missed twice. A deliberately changed target belongs in the revision score. For probabilistic outputs fix the decision rule first. This comparison evaluates labels and cannot measure calibration.

## Why did a different training example change entry 13?

Each answer has a row of weights shared across entries. The score for answer 3 on entry 13 is the dot product of row 3 with the features of entry 13. Training entry 2 moves the weights in the direction of entry 2’s features. Entry 13 shares some of that direction. Its score changes even though its label never did.

For this linear softmax classifier, let x be the training features and z the watched features. For answer j, the exact change in its score on z is

    learning rate × (indicator that j is correct for x − predicted probability of j on x) × dot(x, z)

The learning rate is 0.8. At update 75 the overlap is 1/6. Entry 2 wants answer 3. Entry 13 wants answer 1. The two leading scores for entry 13 switch order.

| Answer | Before update 75 | After |
| --- | ---: | ---: |
| 1 | 0.770 | 0.757 |
| 3 | 0.749 | 0.803 |

Would removing this update fix the final prediction? Read `intervention.switches` and `alternative_answer`. The original prediction changes to 3, back to 1, then to 3 at steps 75, 76 and 81. Skipping step 75 still gives 3 at step 96. This intervention isolates a scheduled update. It uses one fewer gradient step, so do not treat it as a cost-matched training method.

## Try a case you haven't seen

    python3 -B -m experiments.scaling_lab.inspect_loss --seed 3 --method replay --width 12 --end 192 --entry 7

Predict the number of regressions from the two totals. Then explain why they leave more than one possibility. Compare the actual IDs. Pick a recovered entry and rerun with its ID. For an entry that was not lost, the command returns a null intervention. It never invents a failure.

Use this to decide which update to investigate. To claim improvement, test a predeclared repair across independent new groups and include the cost of the extra checks. One selected example is useful for understanding the mechanism only.
