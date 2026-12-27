# Do equivalent views produce equivalent forecasts?

A small agent predicts a 2-D point for each item. The same items are presented
in a different order or reflected around a horizontal line. If the task and
predictions should be equivalent, how much does the answer change? This check
compares the two frozen prediction lists against a declared complete inventory.
It needs no outcome labels and does not measure accuracy.

```python
from workshop.forecast_symmetry import compare

inventory = [{"group": "g", "id": "a"}, {"group": "g", "id": "b"}]
first = [dict(inventory[0], point=[1, 2]), dict(inventory[1], point=[4, 3])]
# The agent saw y transformed to 10 - y, and returned the rows in reverse order.
mirror = [dict(inventory[1], point=[4, 7]), dict(inventory[0], point=[1, 8])]
report = compare(inventory, first, mirror, tolerance=0, y_total=10)
assert report["max_drift"] == 0

# A sorting bug associates the correct points with the wrong stable IDs.
bad = [dict(inventory[1], point=[1, 8]), dict(inventory[0], point=[4, 7])]
assert compare(inventory, first, bad, tolerance=0, y_total=10)["over_tolerance"] == 2
```

`compare(inventory, original, transformed, *, tolerance, y_total=None, worst=5)`
accepts nonempty lists. Inventory rows contain exactly `group` and `id` (trimmed
nonempty strings); together they identify an item. Each prediction row contains
those fields and `point: [x, y]`, optionally `label` (a trimmed nonempty string)
and/or `keep` (a boolean). Optional fields must be present on every row in
both lists. Every inventory item must appear exactly once in each list, with no
extra fields, IDs or outcome data. Numbers and tolerance must be finite, with
magnitude at most 1e100; tolerance is nonnegative. `worst` is a nonnegative
integer. Invalid inputs raise `ValueError`.

With `y_total=None` the second point is already in the original coordinates.
Otherwise the check undoes its reflection using `(x, y_total - y)`; for a line
at y = 5, use `y_total=10`. The report contains count, maximum and median
Euclidean point drift, count strictly above tolerance, worst cases by drift,
and per-group counts. If supplied, label and keep flips are counted overall and
per group. The worst cases use group and ID to break ties.

The caller must construct genuinely equivalent contexts, map model outputs to
stable IDs before passing them in, and choose a meaningful tolerance. This
check cannot establish that the mapping is truthful or the transformation is a
valid symmetry; it cannot detect an order bug if both runs make the same error.
Labels are assumed invariant under the transformation. This is a stress test,
not a measure of correctness or evidence of generalization.

Calculations use Python floating-point arithmetic for distance and reflected
coordinates. Reflection can introduce rounding drift even for equivalent
points (for example 0.2 and 99.8 with `y_total=100`). Select a tolerance
appropriate to the coordinate scale and input precision; zero tolerance can
flag such rounding. Subtraction at very large scales can lose small differences,
so rescale or use a different precision method when those differences matter.
