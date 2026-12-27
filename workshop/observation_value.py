"""Compare frozen 2-D estimates at two observation times. See experiments/forecast_lab/TIMING.md."""

import argparse
from collections import Counter, defaultdict
import json
from math import fsum, hypot
from pathlib import Path
from random import Random
from statistics import fmean, quantiles


ARMS = ("early", "simple", "learned")
PAIRS = (("waiting", "early", "simple"), ("learning", "simple", "learned"),
         ("total", "early", "learned"))


def _fields(row, names):
    if type(row) is not dict or row.keys() != set(names.split()):
        raise ValueError(f"expected exactly these fields: {names}")


def _name(value):
    if type(value) is not str or not value or value != value.strip():
        raise ValueError("expected a nonempty trimmed string")
    return value


def _number(value):
    if type(value) not in (int, float) or not -1e100 <= value <= 1e100:
        raise ValueError("expected a finite number of magnitude at most 1e100")


def _point(value):
    if type(value) is not list or len(value) != 2:
        raise ValueError("expected a point [x,y]")
    for coordinate in value:
        _number(coordinate)
    return value


def _time(value):
    if type(value) is not int:
        raise ValueError("times must be integers")
    return value


def _index(rows, kind, extra):
    if type(rows) is not list or not rows:
        raise ValueError(f"expected a nonempty list of {kind} rows")
    result = {}
    for row in rows:
        _fields(row, "group play case target " + extra)
        key = _name(row["group"]), _name(row["case"])
        _name(row["play"])
        _time(row["target"])
        if key in result:
            raise ValueError(f"duplicate {kind} {key}")
        result[key] = row
    return result


def _estimates(item, row):
    deadline = _time(item["deadline"])
    if deadline >= item["target"]:
        raise ValueError("deadline must precede target")
    if type(item["available"]) is not bool:
        raise ValueError("available must be boolean")

    def read(arm):
        estimate = row[arm]
        _fields(estimate, "point observed decided")
        observed, decided = _time(estimate["observed"]), _time(estimate["decided"])
        if not observed <= decided <= deadline:
            raise ValueError(f"{arm}: require observed <= decided <= deadline")
        return _point(estimate["point"]), (observed, decided)

    early, (_, first) = read("early")
    if not item["available"]:
        if row["simple"] is not None or row["learned"] is not None:
            raise ValueError("unavailable observation requires two null late estimates")
        return dict.fromkeys(ARMS, early)
    simple, clock = read("simple")
    learned, other = read("learned")
    if clock != other or first >= clock[0]:
        raise ValueError("late clocks must match and observe after the early decision")
    return dict(early=early, simple=simple, learned=learned)


def _panel(inventory, forecasts, answers):
    items = _index(inventory, "inventory", "deadline available")
    inputs = _index(forecasts, "forecast", "early simple learned")
    labels = _index(answers, "answer", "outcome protected excluded")
    if items.keys() != inputs.keys() or items.keys() != labels.keys():
        raise ValueError("forecast and answer keys must match the inventory exactly")

    rows = []
    for key in sorted(items):
        item, row, label = items[key], inputs[key], labels[key]
        for field in ("play", "target"):
            if item[field] != row[field] or item[field] != label[field]:
                raise ValueError(f"{key}: {field} mismatch")
        try:
            points = _estimates(item, row)
            if type(label["protected"]) is not bool:
                raise ValueError("protected must be boolean")
            reason = label["excluded"]
            if reason is None:
                x, y = _point(label["outcome"])
                # Subtract integer coordinates before converting to floating point.
                losses = {arm: hypot(a - x, b - y) for arm, (a, b) in points.items()}
            else:
                _name(reason)
                if label["outcome"] is not None:
                    raise ValueError("excluded outcome must be null")
                losses = None
        except ValueError as error:
            raise ValueError(f"{key}: {error}") from error
        rows.append(dict(group=item["group"], play=item["play"], available=item["available"],
                         protected=label["protected"], excluded=reason, losses=losses))
    return rows


def _intervals(counts, pairs, draws, seed):
    # One draw for every contrast and both weightings. A repeated group
    # contributes its full case count again to the pooled denominator.
    rng = Random(seed)
    samples = {name: ([], []) for name in pairs}
    n = len(counts)
    for _ in range(draws):
        indices = rng.choices(range(n), k=n)
        size = sum(counts[i] for i in indices)
        for name, (totals, means) in pairs.items():
            pooled, grouped = samples[name]
            pooled.append(fsum(totals[i] for i in indices) / size)
            grouped.append(fmean(means[i] for i in indices))

    def bounds(values):
        cuts = quantiles(values, n=40, method="inclusive")
        return [cuts[0], cuts[-1]]

    return {name: (bounds(p), bounds(g)) for name, (p, g) in samples.items()}


def _slice(rows, *, radius, min_groups, min_cases, draws, seed):
    cases = [r["losses"] for r in rows if r["losses"] is not None]
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["losses"] is not None:
            groups[row["group"]][row["play"]].append(row["losses"])
    report = dict(inventory=len(rows), excluded=len(rows) - len(cases),
                  declared_groups=len({r["group"] for r in rows}),
                  groups=len(groups), plays=sum(map(len, groups.values())), cases=len(cases))
    if not cases:
        return dict(report, status="empty")
    enough = len(groups) >= min_groups and len(cases) >= min_cases
    report["status"] = "observed" if enough else "insufficient"
    blocks = [group.values() for group in groups.values()]
    counts = [sum(map(len, block)) for block in blocks]

    def means(metric):
        return [fmean(fmean(map(metric, play)) for play in block) for block in blocks]

    def grouped(metric):
        return fmean(means(metric))

    def pooled(metric):
        return fmean(map(metric, cases))

    def scores(average):
        return dict(distance={a: average(lambda r: r[a]) for a in ARMS},
                    severe={a: average(lambda r: r[a] > radius) for a in ARMS})

    report["pooled"] = scores(pooled)
    report["grouped"] = scores(grouped)
    pairs = {}
    for name, before, after in PAIRS:
        def gain(r):
            return r[before] - r[after]

        def fixed(r):
            return r[after] <= radius < r[before]

        def broke(r):
            return r[before] <= radius < r[after]

        totals = [fsum(gain(r) for play in block for r in play) for block in blocks]
        pairs[name] = totals, means(gain)
        for mode, average in (("pooled", pooled), ("grouped", grouped)):
            report[mode][name] = dict(gain=average(gain), interval=None,
                                      fixed=average(fixed), broke=average(broke))
        report["pooled"][name].update(fixed_count=sum(map(fixed, cases)),
                                       broke_count=sum(map(broke, cases)))

    if enough:
        for name, (p, g) in _intervals(counts, pairs, draws, seed).items():
            report["pooled"][name]["interval"] = p
            report["grouped"][name]["interval"] = g
    return report


def _guide(report):
    if not report["available"]["cases"]:
        return "No scored case has a later observation. There is no comparison at the later time."
    scores = report["all"]["grouped"]
    interval = scores["learning"]["interval"]
    gain = scores["learning"]["gain"]
    if not interval or report["available"]["status"] != "observed":
        result = "Too little support to judge the later methods."
    elif gain < 0 and interval[1] < 0:
        result = "The later simple rule had smaller mean error than the learned method."
    elif gain > 0 and interval[0] > 0:
        result = "The learned method had smaller mean error at the later time. Check fresh groups."
    else:
        result = "The later comparison is unresolved."
    return ("Grouped distance saved including any fallback. Early to simple "
            f"{scores['waiting']['gain']:+.4g}, simple to learned {scores['learning']['gain']:+.4g}, "
            f"early to learned {scores['total']['gain']:+.4g}. "
            "The first step includes waiting and any rule change. Only the second matches "
            "declared observation and decision times. " + result +
            " Check exclusions and severe breaks by slice. These differences do not establish cause.")


def compare(inventory, forecasts, answers, *, radius, min_groups=8, min_cases=20,
            draws=2000, seed=0):
    """Replay one complete held panel. Positive gain means less Euclidean error."""
    _number(radius)
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    if any(type(x) is not int for x in (min_groups, min_cases, draws, seed)):
        raise ValueError("support minima, draws and seed must be integers")
    if min_groups < 2 or min_cases < 1 or draws < 2:
        raise ValueError("require min_groups >= 2, min_cases >= 1 and draws >= 2")
    rows = _panel(inventory, forecasts, answers)
    config = dict(radius=radius, min_groups=min_groups, min_cases=min_cases, draws=draws, seed=seed)
    report = dict(config=config, exclusions=Counter(r["excluded"] for r in rows if r["excluded"]))
    report["all"] = _slice(rows, **config)
    for field, yes, no in (("available", "available", "fallback"), ("protected", "protected", "other")):
        report[yes] = _slice([r for r in rows if r[field]], **config)
        report[no] = _slice([r for r in rows if not r[field]], **config)
    report["guide"] = _guide(report)
    return report


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "forecasts", "answers"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--radius", type=float, required=True)
    parser.add_argument("--min-groups", type=int, default=8)
    parser.add_argument("--min-cases", type=int, default=20)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = vars(parser.parse_args(argv))

    def read(path):
        with path.open(encoding="utf-8") as source:
            return [json.loads(line, object_pairs_hook=_unique) for line in source]

    try:
        files = [read(args.pop(k)) for k in ("inventory", "forecasts", "answers")]
        print(json.dumps(compare(*files, **args), allow_nan=False, indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
