# When should a specialist take over?

A new model can correct a forecast. It can also spoil one that was already good. You have to pick before the answer arrives. Can you tell which requests deserve a correction?

Try the two requests below. On one kind of input, the primary model misses by three units and the specialist misses by one. On the other, those losses reverse. There are just two training groups here so you can check every number by hand.

```python
from workshop.selector import Comparison, fit_selector
from workshop.switch_audit import DecisionPair, audit_switches

# The two predictions were made out of fold. A was excluded when predicting A.
rows = [
    Comparison("A", (-1,), 1, 3, frozenset({"B"})),
    Comparison("B", ( 1,), 3, 1, frozenset({"A"})),
]
head = fit_selector(rows, penalty=1, margin=0.1)
assert head.gain([1]) == 1
assert head.use_specialist([1])
assert not head.use_specialist([-1])

# Pick first. Then reveal both outcomes on different groups.
exam = [
    DecisionPair("C", head.gain([1]), 1, 4),
    DecisionPair("D", head.gain([-1]), 3, 1),
]
report = audit_switches(exam, margin=head.margin)
assert report["switched"]["forecast"] == 1
assert report["switched"]["realized_if_switched"] == -3
assert report["delivered_gain"]["delta"] == -1.5
assert report["hindsight_gain"] == 1
```

The training examples encouraged switching on positive inputs. On C that costs three extra units. On D the selector stays put and misses a possible two-unit saving. The deployed policy loses 1.5 units on average relative to always using the primary. A chooser that could see the future would gain one. The gap of 2.5 measures what this selector leaves on the table. It says nothing about whether the necessary clue exists at decision time.

## How to run a fair experiment

1. Choose the unit that must stay together, such as a session. Decide the loss, minimum useful gain, secondary checks and final evaluation groups in advance. If later records depend on earlier ones, require chronological training as well as group separation.
2. Within development data, hide entire groups in turns. Fit both predictors and their feature transforms without those groups. Save one comparison for every held-out case. Supply the actual training membership of both predictors as a union. The check rejects self-overlap but cannot verify claims about provenance. Never fit this head on predictions from a model that already saw those answers.
3. Use a short fixed tuple of features available before the outcome. Disagreement magnitude is useful to test. Measured future error is leakage. If both models are needed to compute a feature, include both inference costs in the policy budget.
4. Train the selector once. The training label is primary loss minus specialist loss. A positive value means the correction helps. Each group has the same weight. Standardized features are clipped at three standard deviations. The fit minimizes weighted mean squared error plus a penalty on squared slopes. The intercept is free. A gain equal to the margin keeps the primary. Use a small number of features. This implementation solves a dense linear system.
5. Refit the predictors on development data only. Freeze their versions, the selector, margin, feature order and output decisions before scoring the exam. Cross-fitting uses smaller training sets than the final predictors. That can change how often the models disagree. Check that shift before trusting the score.
6. Compare against always keeping, always switching and, when valid, a constant mixture selected on development groups. If both predictions cannot be scored on the same case, this audit is inappropriate. Do not invent missing outcomes.

### A trap you can reproduce

Run `python3 -B -m unittest discover -s tests -p test_selector.py`. In the fixed-predictor fixture, each predictor misses 67 of 134 cases. The selector appears to miss only 56 when it grades its own training rows. Exclude one group block at a time from its fit and it misses 95. Even if each predictor was trained independently, the selector itself has learned from the outcomes. For learned predictors, regenerate the entire inner training procedure inside each outer split. Keep a separate untouched exam.

## Reading the report

- `switched` and `kept` give actual case counts and group-weighted shares. Within each subset the original weights are renormalized. A null subset contains zero decisions. Counts of better and worse outcomes exclude ties.
- `forecast` is predicted gain from switching. Compare with `realized_if_switched` for the same cases. For kept cases, the latter is what you declined. The actual gain for keeping is zero.
- `delivered_gain` measures the whole policy against the primary, including kept cases. Its interval resamples groups and is descriptive. A single group cannot support a generalization claim.
- `hindsight_gain` is the maximum observed gain if you could magically choose the lower loss of the two on every row. It bounds hard selection on these cases only. A blend can beat it. `regret` is hindsight gain minus delivered gain.

### Decide what to do next

If choosing perfectly still saves too little, test a different predictor. If the best fixed blend wins, keep it as the benchmark. If forecast and realized gain differ in sign, inspect feature availability and train-to-test drift before adding capacity. Check individual regressions with [the retention module](RETENTION.md). A useful regression test flips the sign of the forecast while leaving the observed losses fixed. The hindsight bound should stay unchanged.

## A third option for continuous outputs

Suppose the first prediction is (0, 0), the correction proposes (0, 16) and the answer is (3, 4). The first misses by 5. Taking the entire correction misses by more than 12. Yet moving a quarter of the way lands at (0, 4), only 3 units away. A chooser limited to the two endpoints could never do that.

```python
from workshop.vector_mix import VectorPair, calibrate

case = VectorPair("a", (0, 0), (0, 16), (3, 4))
fit = calibrate([case], margin=1)
assert fit.optimum == 0.25
assert fit.predict(case.primary, case.specialist) == (0, 4)
assert calibrate([case], margin=2).weight == 0
```

Try the second margin before reading on. The best reduction is exactly two units. The policy requires a strictly larger saving. It keeps the original answer even though a better point exists. One example illustrates the geometry only.

Use held-out development predictions for fitting. The module minimizes mean Euclidean distance by bisecting its right derivative, sharing weight equally among groups. It returns one coefficient across all cases. The field `optimum` describes the fit and `blended_loss` describes its development cost before abstention. Use `weight` or `predict` for actual decisions. Score them separately on fresh groups. Never interpolate categories or cross a feasibility boundary. If a mixture is invalid, keep the primary or apply an explicit independent feasibility check.
