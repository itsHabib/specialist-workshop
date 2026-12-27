# When do forecasts make different calls?

A lower average squared probability error does not guarantee better binary
calls at a particular cutoff. This diagnostic compares two forecasts against
already revealed binary outcomes, with one equal vote per row. It shows where
one model saves or adds decision cost across all cutoffs. Choose the decision cost independently. A replay
alone cannot establish future performance.

Run with standard Python from the repository root:

```sh
python3 - <<'PY'
import json
from workshop.decision_cost import compare
rows = [[1, 0.9, 0.49], [0, 0.9, 0.1]]
print(json.dumps(compare(rows, thresholds=[0.495, 0.8]), indent=2))
PY
```

Here the candidate improves Brier score, but at cutoff 0.495 it misses the
positive case while the baseline gets it right. It also fixes the negative
case. At 0.495 its average cost is 0.2525 versus 0.2475 for the baseline.
At 0.8 the candidate has lower cost. Their costs depend on the chosen cutoff. Try the output's ranges and
individual points to see the difference, including where gains reverse.

Each row is `[actual, baseline_probability, candidate_probability]`, with an
integer 0 or 1 actual and finite probabilities in [0, 1]. The list must be
nonempty. Thresholds are a list or tuple of finite numbers in [0, 1]. Booleans
are rejected. Invalid input raises `ValueError`. Predict 1 when probability is
at least the cutoff. False positives cost `t`, false negatives cost `1-t`.
Costs are averages per row. `fixed` and `broken` are counts of changed errors.

`pieces` describe open cutoff intervals and the limiting cost gain at each end.
A positive gain favors the candidate. A tied forecast predicts 1 at the cutoff,
so its cost there agrees with the left limit when that limit exists.
Use `points` for exact boundary values, including zero.
The zero crossing of each linear segment is included. `gross_help` and
`gross_harm` are twice the separate positive and negative areas of gain.
`integrated_gain` is their difference, equal up to floating-point rounding to
baseline Brier minus candidate Brier. The integration is analytic over sorted
forecast values, not grid sampling. It costs O(n log n). Requested point
calculations take O(n) each. All results describe this panel only. Ensure
outcomes and any evaluation split were obtained without leakage and account
for any protected evaluation reads separately.

## Find a loss between the presets

You tried cutoffs of 25%, 50% and 75%. At each cutoff,
the new model's total cost was at most the old model's total on these
three cases. A teammate uses 30%. Can you promise them the same result?

Read the first row as “the answer was 1, the old model gave 50%, the
new one gave 25%.” Call 1 when the predicted probability reaches the
cutoff. At 30%, a false positive costs 0.30 and a false negative costs 0.70.

```python
from fractions import Fraction as F
from workshop.decision_cost import compare, window

# Each row holds [answer, old probability, new probability].
rows = [[1, .5, .25], [0, .5, .125], [0, .5, .125]]
print([p["gain"] for p in compare(rows, [.25, .375, .5, .625, .75])["points"]])
report = window(rows, low=F(1, 4), high=F(3, 4))
print(report)
print("At 30%", window(rows, low=.30, high=.30)["worst"])
```

At 30% the old model calls 1 three times. Its two false positives cost
0.60 in total. The new model calls 0 three times. Its one false negative
costs 0.70. That is **fewer mistakes and higher cost**. Testing the
presets and the midpoints misses the loss.

Read `report` in this order.

1. `gain` is the old mean squared probability error minus the new one.
   It improves by 5/96.
2. `worst` is the least possible improvement per row, including limits.
   Here it is −1/12 just above `at = 1/4`. At 1/4 itself the new model
   still calls the first row correctly. The tie changes the answer.
3. `side` is `point` for an attained minimum and `right` for a limit
   immediately above a cutoff. When a point ties a limit, the point wins.
4. `witness` is one **actual** harmful setting, 7/24 here. At that
   setting the change is `witness_gain = -1/24` per row. Both are
   `None` if no cutoff in the requested range increases cost.

The range is closed. Equal ends check one setting. The default is
[0.25, 0.75]. Use the same rows as `compare`. For `window` all
probabilities and both limits can also be `Fraction` objects. A float
means its shortest round-trip decimal value. Use fractions for exact
ratios from counts. Numbers in the result are fractions. Keep them exact
through the decision, then use `str(value)` to store a ratio in JSON.

With calls fixed, cost changes linearly as the cutoff moves. Sort the
probabilities and visit each once, first at the tie, then immediately
after all tied calls change together. Stop at the upper bound before
crossing it. This checks the whole range in O(n log n) comparisons.
Run it separately for any group where a regression matters. A clean
range on old data still needs a new test.
