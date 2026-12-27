# What can two position readings prove?

Two readings put a marker at (0, 0) and, one second later, (3, 4).
They look five units apart. Flag the marker only if you can establish
that its **true** positions were at least four units apart. Each
coordinate of each reading can independently differ from its true value
by up to one unit in either direction. Should you flag it?

Run the comparison from the repository root with Python 3.12 or later.
It needs only the standard library.

```python
from workshop.displacement import bounds

for error in (0, 1):
    print(bounds([0, 0], [3, 4], earlier_error=error,
                 later_error=error, elapsed=1, threshold=4))
```

With exact readings, the displacement is five and the verdict is
`at_least`. With one unit of error per coordinate, (1, 1) and (2, 3)
are also possible. Those positions are only √5 apart. The verdict is
`unknown`. A measurement precise enough to settle this decision would
change what you can claim. Try `error=0.25` and check the lower bound.

The result measures endpoint displacement divided by elapsed time.
A marker could follow a long curved path and return to its starting
point. Two readings tell you neither the length of that path nor the
probability that the flag is deserved.

## Why the limits hold

Each true coordinate lies within a stated absolute error of the reading.
The two extremes for the difference are the observed difference plus
or minus the sum of the errors. On each axis the minimum possible
magnitude is `max(abs(difference) - error_sum, 0)` and the maximum is
`abs(difference) + error_sum`. With independent choices of the allowed
coordinates, both axes can reach their minima together, or their maxima
together. Take each vector’s Euclidean norm and divide by elapsed time.
For errors tied across axes or frames these bounds may be conservative.

Pass each 2-D point as a list. Use nonnegative absolute error limits in
the units of the coordinates. Use positive elapsed time and threshold,
with the threshold in units per time. Finite integers, floats and Decimal
values are accepted. The verdict uses squared rational quantities built
from their decimal text. Returned floats round outward. A lower bound
exactly at the threshold gives `at_least`. An upper bound exactly there
with a smaller lower bound gives `unknown`. An upper bound strictly
under it gives `below`. Invalid or unrepresentable measurements raise
an error. Never fill in a missing reading with a zero.
