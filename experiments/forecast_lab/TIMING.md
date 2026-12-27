# Did the forecast improve because we waited?

A moving point will stop at tick 10. You need its final position. You can
predict at tick 1 or wait for a reading at tick 8 and decide at tick 9.
A learned forecast cuts mean error from 8.5 to 3.7 units. Would you keep
the learned correction if a simpler rule could see the same reading?

## Run the counterexample

From the repository root, use Python 3.12 or later with its standard library.
The simple rule keeps the latest position. The learned rule adds the mean
remaining horizontal shift from two separate practice examples. This is
the least squares fit for a constant shift. In each evaluation group the
fifth point has no late reading.

```python
from statistics import mean
from workshop.observation_value import compare

practice = [(4, 6), (7, 11)]  # late horizontal position, final position
shift = mean(finish - late for late, finish in practice)

def estimate(x, y, tick):
    return dict(point=[x, y], observed=tick, decided=tick + 1)

inventory, forecasts = [], []
for g in range(10):
    for i in range(5):
        key = dict(group=str(g), play="p", case=str(i), target=10)
        available = i < 4
        inventory.append(dict(key, deadline=9, available=available))
        start = 10 * g + i
        simple = learned = None
        if available:
            reading = start + 8
            simple = estimate(reading, i, 8)
            learned = estimate(reading + shift, i, 8)
        forecasts.append(dict(key, early=estimate(start, i, 0),
                              simple=simple, learned=learned))

# Reveal finishes after freezing all three forecasts.
answers = []
for g in range(10):
    for i in range(5):
        finish = 10 * g + i + 8 + g % 2
        answers.append(dict(group=str(g), play="p", case=str(i), target=10,
                            outcome=[finish, i], protected=i < 2, excluded=None))

report = compare(inventory, forecasts, answers, radius=1)
print(report["guide"])
print(report["all"]["grouped"]["distance"])
print(report["all"]["pooled"]["learning"]["broke_count"])
```

| Scored points | Early error | Later simple error | Later learned error |
| --- | ---: | ---: | ---: |
| All 50 | 8.5 | 2.1 | 3.7 |
| 40 with a later reading | 8.5 | 0.5 | 2.5 |
| 10 using the early fallback | 8.5 | 8.5 | 8.5 |

The early forecast misses by 8 or 9. After the reading, the point moves
only 0 or 1. The correction adds 3. Across all 50 points, waiting with the
simple rule saves 6.4 units and applying the correction gives back 1.6.
The net saving of 4.8 hides **40 new severe misses against the later
simple rule**. If waiting is allowed here, keep the later simple rule.

## Compare a frozen panel

Use one JSON object per line in each of three files, with the exact fields
above. Or call `compare` with three lists. You can copy
[observation_value.py](../../workshop/observation_value.py) alone and run

```sh
python3 -S observation_value.py inventory.jsonl forecasts.jsonl answers.jsonl --radius 1
```

1. Freeze the inventory and severe radius before opening answers. A group
   contains plays, each a set of related prediction slots. One `case` names
   one slot, uniquely within its group. Supply trimmed nonempty strings
   for `group`, `play` and `case`. Every file must contain each
   `(group, case)` exactly once with matching `play` and `target`.
2. Supply an integer `deadline` strictly before the target and a boolean
   `available` for whether the later reading arrived in time. Keep the
   inventory separate from predictor inputs. Future availability can leak
   information into an early estimate.
3. Freeze every estimate before revealing finishes. Use integer ticks.
   `observed` is the latest observation used. It must be at or before
   `decided`, which must be at or before the deadline. Both late methods
   must share observation and decision times, with the later observation
   strictly after the early decision. If unavailable, supply two null
   late entries. Both then use the early point and remain in the score.
4. Answers carry boolean `protected`, a point `outcome` and null `excluded`.
   A missing finish requires a null outcome and a nonempty trimmed exclusion
   reason. The case still requires valid forecasts. Use finite numeric
   coordinates and nonnegative radius of magnitude at most 10¹⁰⁰. Invalid
   input raises `ValueError` or exits the CLI with an error.

## Read the result

Start with `all.grouped`. Average Euclidean error over slots in a play,
then plays in a group, then groups equally. `pooled` gives each slot one
vote. Repeat within `available`, `fallback`, `protected` and `other`.
Check `inventory`, `excluded`, scored `cases`, `plays`, `groups` and
`declared_groups` for each slice. The report lists exclusion counts by reason.

- Positive `gain` means less error. `waiting` compares early with later
  simple. It combines the new observation, later decision and any change
  of rule. It cannot isolate the value of information. `learning` compares
  later simple with later learned. Their declared clocks match. The gains
  add to `total`, early minus later learned, up to rounding.
- `severe` measures the fraction strictly beyond the radius. `fixed` and
  `broke` are fractions of the whole scored slice crossing that boundary
  in either direction for each pair. For the late comparison, raw counts
  appear in `pooled.learning.fixed_count` and `pooled.learning.broke_count`.
- Each gain has a descriptive 95% percentile interval. Within a slice,
  resample complete scored groups with replacement, using the same draw
  for every pair and weighting. Pooled draws include every repeated slot.
  Defaults are 2,000 draws, seed 0, eight groups and 20 cases. Set
  `--draws`, `--seed`, `--min-groups` and `--min-cases` in advance.
  `insufficient` keeps point estimates with null intervals. `empty`
  has no scores. `observed` only confirms the support thresholds.

These paired comparisons cannot establish causation. Audit that both
late methods actually used the same available inputs. Timestamps alone
cannot verify that. Keep whole groups disjoint for fitting, calibration
and evaluation, guard answer access and account for sealed reads yourself.
Intervals assume independent groups and omit selection uncertainty. Treat
small slices cautiously and use untouched groups after changing a rule.
