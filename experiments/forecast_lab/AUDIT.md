# Where did the frozen choice hurt?

A forecaster has already picked one of several endpoints for a moving point.
Even when its average error falls, a switch can turn a close finish into a
large miss. Before fitting anything else, check whether that happened on
protected cases and whether any available endpoint was close enough.

Use an **already revealed** panel. This reads every label, including held
answers. Charge any sealed reads externally. For the [synthetic lab](README.md)
run from its exported evidence directory with a copy of
[forecast_audit.py](../../workshop/forecast_audit.py) and standard Python 3.12.

```sh
python3 -S forecast_audit.py cue/inputs.jsonl cue/labels.jsonl cue/split.json --radius 5 > audit.json
```

Choose the severe radius in your coordinates before reading outcomes.
The callable equivalent is `from forecast_audit import audit` then
`audit(inputs, labels, split, radius=5)` with two lists and a dictionary.
The CLI prints JSON. Invalid data stops scoring with a nonzero exit.
The callable raises `ValueError`.

## Bring your own panel

Each of the first two files has one JSON object per line. Here are two
cases in different groups with the same local case and play identifiers.

`inputs.jsonl`

```jsonl
{"group":"g","case":"1","play":"p","cutoff":0,"baseline":[3,4],"alternatives":{"up":[0,9],"down":[0,1]},"original":"up","context":{"cue":0.2},"version":"v1"}
{"group":"h","case":"1","play":"p","cutoff":0,"baseline":[3,4],"alternatives":{"up":[0,9],"down":[0,1]},"original":"down","context":{"cue":0},"version":"v1"}
```

`labels.jsonl`

```jsonl
{"group":"g","case":"1","outcome":[0,0],"protected":true,"excluded":null}
{"group":"h","case":"1","outcome":[0,0],"protected":false,"excluded":null}
```

`split.json`

```json
{"development":["g"],"calibration":[],"held":["h"]}
```

Keep exactly these fields. Use trimmed nonempty string IDs. Each group belongs
to one split. Every (group, case) needs exactly one forecast and one label.
For a known exclusion give a nonempty reason in `excluded` and a null outcome.
Use finite coordinates, integer cutoff zero, a cue in [-1,1] and the same
version and ordered alternative names throughout. The baseline is `direct`.
Set `original` to the frozen arm name, including `direct` when applicable.

Optionally supply `--claims claims.json` or `claims=...` with both fields.

```json
{"fit_groups":["g"],"latest_observed":{"g":-1,"h":0}}
```

List unique development groups used for fitting (empty for no fitting).
For each group give the latest observation time used for prediction across
its cases relative to cutoff. Positive times or incomplete coverage fail.
`claims` reports `absent` or `checked`. Verify frozen input provenance,
group independence and the truth of those declarations separately.

## Read the result

Start at `splits.development.examples.protected_break`. With radius 5 the
direct miss is exactly 5 and the chosen miss is 9. The gap is 4. Under
`missed_candidate`, choosing down would have saved 8. This uses the outcome
in hindsight. Check `all_miss` for cases where even the closest candidate
exceeds the radius. Each example shows the largest positive gap for its
reason, breaking ties in input order.

- Inspect `all`, `protected` and `other` separately. Each averages Euclidean
  distances within plays, then equally across plays within each group,
  then equally across scored groups. Gain is direct distance minus the
  candidate distance. Regret is distance above the closest available arm.
  `hindsight` takes that minimum per case with direct first in ties.
  Each entry in `alternatives` uses one fixed arm on every case.
- `pooled` counts every case equally. `grouped` uses the weights above.
  `severe` means distance strictly above the radius. `broke` and `fixed`
  measure new and rescued severe misses against direct as fractions of
  the whole slice. `severe_delta` averages the signed change per case.
  Under `pooled`, use the raw `severe_count`, `broke_count`, `fixed_count`
  and `net_severe_count` when checking a hard boundary. Four new misses
  and three rescues in 50 cases give exactly +2 percentage points.
  For a strict increase above 2 points compare
  `100 * pooled["net_severe_count"] > 2 * slice_report["cases"]`.
  Subtracting two rounded rates can give the wrong verdict. Counts of better,
  worse and matching original choices are raw cases.
- Empty slices have no scores. `insufficient` retains descriptive scores
  below either support minimum (`--min-groups` defaults to 2 and
  `--min-cases` to 1, also `min_groups` and `min_cases` in Python).
  `observed` only confirms those counts. Inspect exclusions and declared
  group counts before interpreting gains. Any revised choice needs fresh
  evaluation on untouched groups.
