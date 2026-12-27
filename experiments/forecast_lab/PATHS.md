# Which path forecast would you trust?

You are choosing a tracker. One tracker puts a moving point one unit from
its finish. Another gives two equally weighted guesses. One is exactly
right. The other is 100 units away. You have to accept a forecast before
you know the finish. Does finding the exact hit afterward justify switching?

Run this from the repository root. It only needs Python.

```python
from workshop.path_score import score

finish = [(0, 0)]
steady = score([[(1, 0)]], finish)
split = score([[(100, 0)], [(0, 0)]], finish)
print(steady)  # energy 1, nearest 1
print(split)   # energy 25, nearest 0
```

The split forecast puts half its weight on a huge miss. Its average distance
to the finish is 50. Two independent draws from it land 100 units apart half
the time and coincide half the time. Subtract half that average separation
(25) from 50 to get the **energy loss of 25**. Lower is better. The steady
forecast has no spread and scores 1. The nearest guess rewards luck.

Now change only the finish to `[(100, 0)]`. The steady forecast scores 99
and the split still scores 25. With both outcomes equally common, the split
wins on average. A single favorable replay cannot settle this choice.

## Does the middle of the path matter?

Both guesses here end at the right place. The first is four units off at
the first observation, which carries one quarter of the total weight.

```python
actual = [(0, 0), (2, 0)]
detour = [(0, 4), (2, 0)]
print(score([detour], actual, times=[1, 3])["energy"])  # 2.0
print(score([[detour[-1]]], [actual[-1]])["energy"])   # 0.0
```

Pick the observation times and weights before comparing. Use the same
actual path and times for both forecasts. Freeze their guesses first.
Compare paired scores within independent groups and show where the winner
breaks an existing success. Check any decision made from these scores
[under its own costs](COSTS.md).

## Calling the scorer

`score(paths, actual, times=None, mass=None)` accepts a nonempty list of
paths, even for one guess. Each path is the same length as `actual`, with
two coordinates per observation. Lists and tuples work. Optional `times`
are **positive weights** for ordered observations. Optional `mass` gives
each path a nonnegative weight with positive total. The function normalizes
both and defaults to equal weights. A zero-mass guess is ignored, including
for nearest. Invalid shapes, nonfinite inputs and weights that lose positive
support during normalization raise `ValueError`.

| Output | How to read it |
|---|---|
| `pull` | Average distance from a forecast draw to the truth |
| `spread` | Half the expected distance between two independent forecast draws, including identical draws |
| `energy` | Pull minus spread, in coordinate units |
| `nearest` | Distance of the single closest complete path, measured in hindsight |

Distance is the square root of the time-weighted mean squared Euclidean
error. Pairwise scoring takes quadratic time in the number of positive-mass
paths. A good score alone cannot certify the frequency of a specific event
or guarantee a physically possible path.

This uses the energy score in [Gneiting and Raftery, section 4.3](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf#page=9),
with the sign reversed to report a loss.
