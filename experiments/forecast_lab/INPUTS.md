# Is one more reading worth taking?

You estimate where a drifting marker will stop. One extra reading takes a
second. A full scan takes twenty. Both can be taken at the same instant
on a replay. If the quick reading keeps four fifths of the improvement,
will you skip the scan? A few markers move near a boundary where a large
miss is costly. Decide for them too.

## Try the decision

Run this at the repository root with Python 3.12 or later. All distances
below are invented. A miss **over** 5 counts as severe.

```python
from workshop.input_budget import compare

rows = []
# group, marker, boundary, original error, quick error, scan error
for g, marker, edge, basic, quick, scan in [
    ("a", "1", False, 7, 2, 2),
    ("a", "2", False, 7, 2, 2),
    ("b", "3", True,  5, 6, 4),
    ("b", "4", False, 7, 2, 2),
]:
    for rep in range(2):
        rows.append(dict(group=g, play="trial", case=marker, replicate=rep,
                         protected=edge, baseline=basic, small=quick, full=scan))
result = compare(rows, repeats=2)
for key in ("all", "protected"):
    view = result[key]
    print(key, view["cases"], view["retained_fraction"], view["severe"]["small"])
```

The quick reading saves 3.5 units and the scan saves 4 on average.
That keeps **87.5%** of the gain. For the one boundary marker the quick
reading turns a five-unit error into a six-unit error. The scan cuts it
to four. Change just the group on marker `3` from `"b"` to `"c"` and run
the example again. Each group still gets an equal vote. Group c now
has only the boundary marker. The quick reading keeps 9/11 of the gain
(81.8%) and the severe fraction rises from 1/4 to 1/3, even though none
of the distances changed. Before setting a rule for boundary markers,
collect more than this single case.

## Bring your own measurements

Freeze the three estimation rules before grading. Keep the same target,
cutoff, cases and disturbances in each arm. A `play` is a shared trial
and a `case` is one subject within it. Determine eligibility first. This
helper cannot check acquisition time, cost or independence.

Call `workshop.input_budget.compare(rows, repeats=2)` with a nonempty list of dictionaries. Each row has exactly `group`, `play`, `case`, `replicate`, `baseline`, `small`, `full`, and `protected`. Names are nonempty trimmed strings. A case belongs to one play within a group. Replicate numbers are integers from zero through `repeats - 1`, with exactly one row for every number per case. `protected` is a boolean fixed within each case. The three losses are finite nonnegative distances. Rows contain all three arms for the same replicate.

The result has `config` and slices `all`, `protected`, and `other`. Each nonempty slice has `status`, counts of `groups`, `plays`, and `cases`, arm-keyed `distance` (mean loss) and `severe` (fraction strictly above `radius`), `small_gain` and `full_gain` (baseline loss minus arm loss), `retained_fraction`, `contrast`, and `group_contrasts` keyed by group. Empty slices contain zero counts and `status: empty`. Repeats are equally weighted within case, cases within play, plays within group, and groups within slice. Counts never count replicates as cases.

`retained_fraction` is small gain divided by full gain only when full gain is positive and at least `min_gain`. Otherwise it is null. `contrast` is small gain minus `fraction` times full gain. A positive contrast describes the observed panel against that chosen fraction; it does not establish a general result. Inspect group contrasts, protected and other slices, severe errors, actual measurement costs, and fresh groups before deciding whether the cheaper input suffices. This helper does not compute uncertainty or establish causality. It complements [waiting for a later cue](TIMING.md), which compares observations at different times.
