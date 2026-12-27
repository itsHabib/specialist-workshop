# Can a smaller zone cover the same finishes?

You forecast where a moving point will land. A smaller zone narrows the search,
but it can miss the very finishes you need to protect. Compare a fixed circle
with a narrow ellipse on the same points. Before choosing either, check
coverage overall and on the protected cases, then compare area.

## Try a change in direction

Run this from the repository root with Python 3.12 or later. Both rules predict
the origin. Case 0 is the protected case in each group. The target is 80%.

```python
from workshop.forecast_regions import calibrate, evaluate

def shapes(group, count, lower):
    return [dict(group=group, play="p", case=str(i), center=[0, 0], lower=lower)
            for i in range(count)]

def labels(group, points):
    return [dict(group=group, case=str(i), outcome=xy, protected=(i == 0))
            for i, xy in enumerate(points)]

rules = {"circle": [1, 0, 1], "ellipse": [3, 0, 0.5]}
cal = labels("cal", [[0, 0.5], [1, 0], [-1, 0], [2, 0]])
scales = {name: calibrate(shapes("cal", 4, lower), cal, coverage=0.8)
          for name, lower in rules.items()}
frozen = {g: {name: shapes(g, 5, lower) for name, lower in rules.items()}
          for g in ("steady", "shift")}
assert all(g != "cal" for g in frozen)

for group, points in [
    ("steady", [[0, 0.5], [1, 0], [-1, 0], [0, 0], [4, 0]]),
    ("shift",  [[0, 1],   [1, 0], [-1, 0], [0, 0], [2.5, 0]]),
]:
    held = labels(group, points)
    for name, rows in frozen[group].items():
        report = evaluate(rows, held, scale=scales[name])
        overall = report["all"]["grouped"]
        print(group, name, overall["coverage"], round(overall["area"], 2),
              report["protected"]["missed"])
```

| Group | Zone | Coverage | Mean area | Protected misses |
| --- | --- | ---: | ---: | ---: |
| steady | circle | 80% | 12.57 | 0 |
| steady | ellipse | 80% | 4.71 | 0 |
| shift | circle | 80% | 12.57 | 0 |
| shift | ellipse | 80% | 4.71 | 1 |

The circle has radius 2. The ellipse extends 3 units horizontally and only
0.5 vertically. On the shifted group it gains the finish at [2.5, 0] and
loses the protected finish at [0, 1]. If protected coverage must hold, keep
the circle. Each example has only one group and one protected case.

## Compare your own frozen forecasts

1. Choose the target, eligibility, protected slice and acceptable coverage
   loss in advance. Keep whole groups separate for development, calibration
   and evaluation. Fit any center or shape rule on development alone. Use the
   same centers to isolate the effect of shape.
2. Freeze both rules. Calibrate each once on the same calibration cases.
   Record both scales and held shapes before opening held labels. Check for
   group overlap and audit which inputs were available at the cutoff. A
   float scale carries no split history. Account for sealed reads externally.
3. Score both on identical eligible cases with the same play assignments
   and labels. Check each slice's misses and support under both weighting
   schemes. A smaller area with poorer coverage is a tradeoff. Use fresh
   groups after revising either rule.

Pass two lists of dictionaries using exactly the fields in the example.
IDs are trimmed, nonempty strings. Cases and plays are local to a group.
Every (group, case) needs exactly one shape and one label. Coordinates and
shape entries must be finite numbers. Keep the boolean `protected` and the
observed point in the label only. Invalid rows raise `ValueError`.

For `lower=[a,b,c]`, use `L=[[a,0],[b,c]]` with positive a and c. The zone
is the center plus `scale * L` applied to the closed unit disk. Solve
`L u = outcome - center` and count a hit when the length of u is at most
the scale. Area is `π × a × c × scale²` in squared coordinate units.

`calibrate` sorts those lengths across all n calibration cases and takes
rank `ceil((n+1) × coverage)`, counting from 1. The target must be strictly
between 0 and 1. An unattainable rank or zero selected radius raises
`ValueError`. For example, four cases support 80% but cannot support 90%.

`evaluate` reports `scale` and the `all`, `protected` and `other` slices.
Each gives raw cases, plays, groups, covered and missed cases, plus distinct
plays and groups with a miss. For coverage and area, `pooled` weights cases
equally. Within each slice, `grouped` averages cases within plays, plays
within groups, then groups equally. Empty slices return `no_data` with
zero counts and null metrics. `observed` only means a slice has data.
Related cases can dominate pooled calibration. These results describe the
observed panel and give no guarantee for clusters, slices or future groups.
