# Which finishes did a narrower forecast lose?

You use a circle to search for a moving point. A proposed ellipse covers
the same number of finishes overall, yet it loses two in the group that
starts with an upward cue. Can you change its size using only the cue
visible at the start? Check what each group gains and what the extra area
costs before choosing a rule.

## Reproduce the comparison

Run from the repository root with Python 3.12 or later. The two named
strata are the starting cues, **level** and **up**. Both rules predict the
origin. The reference radius is fixed at 2. The proposed ellipse initially
extends 3 units horizontally and 1 vertically. Set a 65% coverage floor
before opening calibration labels.

```python
from workshop.forecast_regions import evaluate
from workshop.region_policy import fit, fingerprint, apply

split = dict(development=[], calibration=["a", "b"], held=["c", "d"])

def panel(groups):
    keys = [(g, str(i), cue) for g, cue in zip(groups, ["level", "up"])
            for i in range(5)]
    rows = [dict(group=g, case=i, play="p", center=[0, 0], lower=[3, 0, 1])
            for g, i, _ in keys]
    tags = [dict(group=g, case=i, stratum=cue) for g, i, cue in keys]
    return rows, [dict(row, lower=[1, 0, 1]) for row in rows], tags

def labels(tags, points):
    return [dict(group=t["group"], case=t["case"], outcome=xy, protected=i >= 5)
            for i, (t, xy) in enumerate(zip(tags, points, strict=True))]

cal, ref, tags = panel(split["calibration"])
answers = labels(tags, [
    [0.25, 0], [0.5, 0], [1.5, 0], [2.25, 0], [2.7, 0],
    [0, 0.25], [0, 0.5], [0, 1.2], [0, 1.25], [2.5, 0],
])
policy = fit(cal, ref, answers, tags, split=split, floor=0.65, reference_scale=2)
pin = fingerprint(policy)
raw, circle, held_tags = panel(split["held"])
adjusted = apply(policy, raw, held_tags, expected_sha256=pin)

# Reveal the held finishes only after fixing all three forecasts.
held = labels(held_tags, [
    [0.5, 0], [1, 0], [1.75, 0], [2.125, 0], [2.5, 0],
    [0, 0.5], [0, 0.75], [0, 1.125], [0, 1.25], [0, 2.75],
])
for name, rows, scale in [("circle", circle, 2), ("raw", raw, 1), ("adjusted", adjusted, 1)]:
    report = evaluate(rows, held, scale=scale)
    print(name, *(report[s]["covered"] for s in ["other", "protected", "all"]),
          round(report["all"]["pooled"]["area"], 2))
```

| Forecast | Level hits | Up hits | Overall coverage | Mean area |
| --- | ---: | ---: | ---: | ---: |
| Circle | 3/5 | 4/5 | 7/10 | 12.57 |
| Raw ellipse | 5/5 | 2/5 | 7/10 | 9.42 |
| Adjusted ellipse | 4/5 | 4/5 | 8/10 | 10.01 |

Here the protected slice coincides with the upward cue. Only the cue
appears in the assignment. Protected status stays in the separate labels.
In other panels, score each cue separately too. A cue can span groups,
and a group can contain several cues.

Inspect `policy["profiles"]`. The circle covered 3/5 and 4/5 on calibration.
Taking the larger of the floor and each observed fraction gives targets
of 65% and 80%. The [pooled radius rule](REGIONS.md) takes ranks 4 and 5
out of five, giving scales 0.75 and 1.25. The upward ellipse now extends
1.25 vertically. **Counterexample** — a finish at [0, 1.5] still falls
outside it and inside the circle. Even these adjusted zones can transfer
misses. Check paired outcomes, especially small groups, before adoption.

## Use a frozen policy

- Supply exactly three lists of distinct, disjoint group IDs under
  `development`, `calibration` and `held`. Only development may be empty.
  Freeze centers, shape rules, reference scale, strata, floor and eligibility
  before calibration. Keep development data and held labels out of `fit`.
- Use [region shapes and labels](REGIONS.md) plus one assignment containing
  exactly `group`, `case` and a nonempty, trimmed `stratum` name per case.
  Use only information available at the forecast cutoff. The helper cannot
  tell whether a name or shape secretly encodes an outcome.
- `fit` requires all calibration groups and pairs reference and proposed
  rows by key, play and center. A perfect reference slice requires 100%
  coverage and has no attainable finite rank. Too few cases, zero selected
  radii and invalid geometry also raise `ValueError`. Coordinates, scales
  and triangle entries before and after scaling support magnitudes up to
  10¹⁰⁰. Use common units for both rules.
- Save the JSON policy and keep its fingerprint independently at fit time.
  It covers the calibration digest, configuration, groups and profiles.
  Recomputing a pin from an untrusted copy cannot establish its origin.
  `apply` requires all held groups, exact assignment keys and known strata.
  It copies the proposed rows in order and multiplies each lower triangle
  by its frozen scale. Use `evaluate(..., scale=1)` on those rows.
- Keep a separate inventory of held cases. Supply the same cases, centers,
  plays and labels to every comparison. Report missing slices as no data.
  Record sealed reads externally. These empirical targets use clustered
  cases and calibration labels twice. They give no guarantee on new
  groups. Revisions need fresh evaluation.
