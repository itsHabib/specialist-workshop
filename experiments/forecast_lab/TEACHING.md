# Can a late clue teach an early decision?

A point is moving. Call whether it will finish above its starting height.
Your student sees the first reading. A teacher gets a second, better reading,
but only during practice. Should you change the student's training target
from the finish to the teacher's estimate?

## Try it

From the checkout root, use a Python environment with the [Workshop
requirements](../../requirements.txt). Start a single local worker.

```sh
python3 -m uvicorn workshop.app:app --host 127.0.0.1 --port 8787 --workers 1
```

1. Open [the teaching lab](http://127.0.0.1:8787/teach). Try seed `261226`, 12 passes, 100% teacher hints. A pass presents each of the 256 practice points once. At 100%, a hint replaces the finish as the practice target.
2. Pick a side before revealing the result. See how often the students disagree at a 50% cutoff. Both can make identical calls and give very different probabilities.
3. Compare the 25% and 75% cutoffs. At 25%, missing a finish above costs three times a false alarm. At 75%, the costs swap. Count the mistakes fixed and added, then check their costs. Picking a cutoff after reading these scores is exploration.
4. Open **What happens between those settings?** Select **Show a loss**. The lab checks every cutoff from 25% through 75%. Near 65.49% in the default sample, hints fix 10 calls and break 31. The chart rescales both costs to sum to one. It uses the [exact range check](COSTS.md#find-a-loss-between-the-presets) for its example. The slider explores rounded settings. The downloaded report keeps the exact example in `decision.range.example.exact`.
5. Reverse the first cue only. Which student makes fewer mistakes now? A weak comparison against labels alone can make misleading hints look useful.
6. Set hints to zero. All three branches should have the same fitted weights. Try another seed or pass count, keeping the other settings fixed.

## What changes inside the model

The [fixed experiment](DISTILL.md) gives a precise account of the generator and scoring. The interactive version uses the same code. The 13-parameter logistic student uses a shared sign and 12 noise features. Its first 512 updates use real outcomes **within this simulation**. The three continuations start from the same weights and receive the same early inputs in the same order.

| Continuation | Training target |
|---|---|
| Labels | 0 or 1 from the actual finish |
| Hints | A blend of that label and the teacher's estimated probability |
| Rotated | Same blend, with teacher estimates borrowed from a different group |

For example, a finish of 1 and a hint of 0.6 at 25% share yield 0.9.
One pass takes 256 gradient updates per continuation. The teacher counts
finishes by late sign in the initial 32 groups, with one extra positive
and negative per sign. No student sees a late sign at prediction time.
The final 24 groups are excluded from training. The two tests reuse all
384 finishes. Only the first feature flips.

The screen asks for at least 0.005 less average squared probability error
and wins in at least 16 of 24 groups **against both controls**. A lower
probability error can still cost more when you act. Check the [decision
cost](COSTS.md) at a cutoff chosen for your application. A pass here
earns a new experiment with independent groups.

## Run or automate a check

Use new output paths. The CLI and the local POST return the same trial format.

```sh
python3 -B -m experiments.forecast_lab.teach --seed 261226 --passes 12 --share 100 --out lesson.json
python3 -B -m experiments.forecast_lab.repeats --out repeats.json
```

With the worker above running, the POST takes only these three integer fields.
Use a seed from 0 through 999999, 1, 4, 12 or 32 passes and 0, 25, 50, 75 or 100 percent hints.

```sh
curl --fail --silent --show-error http://127.0.0.1:8787/api/forecast/teach \
  -H 'Content-Type: application/json' \
  -d '{"seed":261226,"passes":12,"share":100}'
```

Inspect `fits` for weight fingerprints, `cost` for update counts and
`panels.stable.samples` for individual estimates. `panels.reversed`
reuses those fitted weights. The report contains all answers. Keep a
separate evaluator for any blind test.

## Does one run repeat?

The repeat command keeps all 128 seeds from 734100 through 734227 with
12 passes and 100% hints. Each seed gets a fresh synthetic problem.
The tests on each row of the table reuse the same set of fits.

| First cue | Passed both controls | Lower probability error vs labels, on average | Fewer mistakes at 50% | More mistakes | Identical calls |
|---|---:|---:|---:|---:|---:|
| As trained | 77/128 | 0.01550 | 117 | 4 | 7 |
| Reversed | 0/128 | 0.01648 | 3 | 116 | 7 |

Look at the second row. The hinted student improved its average probability
score over the label student, yet made more wrong calls in 116 runs. The
rotated control also beat it by 0.10676 in mean probability error. The
extra control changes the conclusion.

### What did three settings miss?

Using the same runs, count each seed once with the cue as trained and
once with it reversed. Across those 256 comparisons the three buttons
showed no extra cost in 76 cases where a different cutoff between 25%
and 75% did. The two comparisons per seed share weights. This is a
retrospective diagnostic of this exercise.

Try seed `734217` with the original cue. At 27.3069% the hint fixes
12 calls and breaks 29. Rounding to 27.31% fixes a thirteenth call and
reverses which student costs more. **Show a loss** uses enough decimals
to preserve all calls and the direction of the cost difference.

These runs probe one invented data generator. The seeds and answers are
public. Further runs on these cases can help debug a change but give no
fresh evidence of performance on a new problem.
