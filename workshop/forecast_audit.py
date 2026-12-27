"""Offline replay of a frozen 2-D choice. See experiments/forecast_lab/AUDIT.md."""

import argparse
from collections import Counter, defaultdict
import json
from math import dist
from pathlib import Path
from statistics import mean


def _fields(row, names):
    if type(row) is not dict or row.keys() != set(names.split()):
        raise ValueError(f"expected exactly these fields: {names}")


def _name(value):
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError("expected a nonempty, trimmed identifier")
    return value


def _number(value):
    if type(value) not in (int, float) or not -1e100 <= value <= 1e100:
        raise ValueError("expected a finite, representable number")


def _point(value):
    if type(value) is not list or len(value) != 2:
        raise ValueError("expected [x,y]")
    for coordinate in value:
        _number(coordinate)


def _groups(groups):
    if type(groups) is not list or len({_name(g) for g in groups}) != len(groups):
        raise ValueError("expected a list of unique group identifiers")
    return set(groups)


def _cohorts(split, claims):
    _fields(split, "development calibration held")
    owners = {}
    for phase, groups in split.items():
        for group in _groups(groups):
            if group in owners:
                raise ValueError(f"split overlap for {group}")
            owners[group] = phase
    if not owners:
        raise ValueError("empty inventory")
    if claims is not None:
        _fields(claims, "fit_groups latest_observed")
        leaked = _groups(claims["fit_groups"]) - set(split["development"])
        if leaked:
            raise ValueError(f"fit groups outside development: {sorted(leaked)}")
        times = claims["latest_observed"]
        if type(times) is not dict or times.keys() != owners.keys():
            raise ValueError("latest_observed must cover exactly the split groups")
        for group, time in times.items():
            _number(time)
            if time > 0:
                raise ValueError(f"{group}: latest_observed exceeds cutoff zero")
    return owners


def _index(rows, kind):
    if type(rows) is not list:
        raise ValueError(f"expected a list of {kind} rows")
    result = {}
    for row in rows:
        if type(row) is not dict or not {"group", "case"} <= row.keys():
            raise ValueError(f"{kind} requires group and case")
        key = _name(row["group"]), _name(row["case"])
        if key in result:
            raise ValueError(f"duplicate {kind} {key}")
        result[key] = row
    return result


def _schema(row):
    _fields(row, "group case play cutoff baseline alternatives original context version")
    _name(row["play"])
    if type(row["cutoff"]) is not int or row["cutoff"] != 0:
        raise ValueError("cutoff must be integer zero")
    _fields(row["context"], "cue")
    _number(row["context"]["cue"])
    if abs(row["context"]["cue"]) > 1:
        raise ValueError("cue outside [-1,1]")
    _point(row["baseline"])
    arms = row["alternatives"]
    if type(arms) is not dict or not arms or "direct" in arms:
        raise ValueError("expected named alternatives distinct from direct")
    for name, point in arms.items():
        _name(name)
        _point(point)
    if _name(row["original"]) not in ("direct", *arms):
        raise ValueError("unknown original choice")
    return _name(row["version"]), tuple(arms)


def _validate_label(label):
    _fields(label, "group case outcome protected excluded")
    if type(label["protected"]) is not bool:
        raise ValueError("protected must be boolean")
    if label["excluded"] is None:
        _point(label["outcome"])
    else:
        _name(label["excluded"])
        if label["outcome"] is not None:
            raise ValueError("excluded outcome must be null")


def _score(row, label):
    points = {"direct": row["baseline"], **row["alternatives"]}
    losses = {arm: dist(point, label["outcome"]) for arm, point in points.items()}
    return dict(group=row["group"], play=row["play"], case=row["case"],
                protected=label["protected"], original=row["original"],
                best=min(losses, key=losses.get), losses=losses)


def _average(rows, metric):
    plays = defaultdict(lambda: defaultdict(list))
    for row in rows:
        plays[row["group"]][row["play"]].append(metric(row))
    return mean(mean(mean(values) for values in group.values()) for group in plays.values())


def _slice(rows, names, radius, min_groups, min_cases):
    groups = len({r["group"] for r in rows})
    plays = len({(r["group"], r["play"]) for r in rows})
    report = dict(groups=groups, plays=plays, cases=len(rows))
    if not rows:
        return dict(report, status="empty")
    thin = groups < min_groups or len(rows) < min_cases
    report["status"] = "insufficient" if thin else "observed"

    def metrics(choice):
        def loss(r):
            return r["losses"][choice(r)]

        def gain(r):
            return r["losses"]["direct"] - loss(r)

        def severe(r):
            return loss(r) > radius

        def broke(r):
            return r["losses"]["direct"] <= radius < loss(r)

        def fixed(r):
            return loss(r) <= radius < r["losses"]["direct"]

        def rates(average):
            # Average signed changes. Subtracting two rounded rates can turn
            # an allowed +1 in 50 into a violation of a strict 2% limit.
            return dict(severe=average(rows, severe), broke=average(rows, broke),
                        fixed=average(rows, fixed),
                        severe_delta=average(rows, lambda r: broke(r) - fixed(r)))

        broken, rescued = sum(map(broke, rows)), sum(map(fixed, rows))
        pooled = rates(lambda cases, metric: mean(map(metric, cases)))
        pooled.update(severe_count=sum(map(severe, rows)), broke_count=broken,
                      fixed_count=rescued, net_severe_count=broken - rescued)

        return dict(
            distance=_average(rows, loss), gain=_average(rows, gain),
            regret=_average(rows, lambda r: loss(r) - r["losses"][r["best"]]),
            matches_original=sum(choice(r) == r["original"] for r in rows),
            better=sum(gain(r) > 0 for r in rows), worse=sum(gain(r) < 0 for r in rows),
            worst=max(map(loss, rows)),
            pooled=pooled,
            grouped=rates(_average),
        )

    report["direct"] = metrics(lambda r: "direct")
    report["original"] = metrics(lambda r: r["original"])
    report["alternatives"] = {name: metrics(lambda r: name) for name in names}
    report["hindsight"] = metrics(lambda r: r["best"])
    return report


def _examples(rows, radius):
    def harm(r):
        return r["losses"][r["original"]] - r["losses"]["direct"]

    def missed(r):
        return r["losses"][r["original"]] - r["losses"][r["best"]]

    examples = {}
    for reason, candidates, measure in (
        ("protected_break", [r for r in rows if r["protected"] and
                             r["losses"]["direct"] <= radius < r["losses"][r["original"]]], harm),
        ("worse_than_direct", rows, harm),
        ("missed_candidate", rows, missed),
        ("all_miss", rows, lambda r: r["losses"][r["best"]] - radius),
    ):
        worst = max(candidates, key=measure, default=None)
        if worst and measure(worst) > 0:
            examples[reason] = dict(worst, gap=measure(worst))
    return examples


def audit(forecasts, labels, split, *, radius, claims=None, min_groups=2, min_cases=1):
    """Validate the complete panel before scoring. No fitting or policy selection."""
    _number(radius)
    if radius < 0:
        raise ValueError("negative radius")
    if any(type(n) is not int or n < 1 for n in (min_groups, min_cases)):
        raise ValueError("support minima must be positive integers")
    owners = _cohorts(split, claims)
    inputs = _index(forecasts, "forecast")
    targets = _index(labels, "label")
    if {g for g, _ in inputs} != set(owners):
        raise ValueError("split and forecast groups differ")
    if inputs.keys() != targets.keys():
        raise ValueError("labels must match forecasts exactly")
    version, names = _schema(forecasts[0])
    for key, row in inputs.items():
        if _schema(row) != (version, names):
            raise ValueError(f"{key}: changed version or candidate names/order")
        _validate_label(targets[key])

    phases = {phase: [] for phase in split}
    exclusions = {phase: Counter() for phase in split}
    for key, row in inputs.items():
        phase = owners[row["group"]]
        label = targets[key]
        if label["excluded"] is None:
            phases[phase].append(_score(row, label))
        else:
            exclusions[phase][label["excluded"]] += 1

    result = {}
    for phase, rows in phases.items():
        summary = dict(declared_groups=len(split[phase]), exclusions=exclusions[phase],
                       examples=_examples(rows, radius))
        for name, subset in (("all", rows), ("protected", [r for r in rows if r["protected"]]),
                             ("other", [r for r in rows if not r["protected"]])):
            summary[name] = _slice(subset, names, radius, min_groups, min_cases)
        result[phase] = summary
    return dict(version=version, radius=radius, min_groups=min_groups, min_cases=min_cases,
                claims="checked" if claims is not None else "absent", splits=result)


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--claims", type=Path)
    parser.add_argument("--radius", type=float, required=True)
    parser.add_argument("--min-groups", type=int, default=2)
    parser.add_argument("--min-cases", type=int, default=1)
    args = parser.parse_args(argv)

    def read(path, lines=False):
        data = path.read_text(encoding="utf-8")
        if lines:
            return [json.loads(line, object_pairs_hook=_unique) for line in data.splitlines()]
        return json.loads(data, object_pairs_hook=_unique)

    try:
        claims = read(args.claims) if args.claims else None
        if args.claims and claims is None:
            raise ValueError("null claims file")
        report = audit(read(args.inputs, True), read(args.labels, True), read(args.split),
                       claims=claims, radius=args.radius,
                       min_groups=args.min_groups, min_cases=args.min_cases)
        print(json.dumps(report, allow_nan=False, indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
