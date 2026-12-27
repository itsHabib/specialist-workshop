"""Summarize matched same-instant measurement comparisons."""

from collections import defaultdict
from fractions import Fraction
from math import isfinite, ulp
from statistics import fmean


def _mean(values):
    items = list(values)
    try:
        value = fmean(items)
    except OverflowError:
        # A sum can overflow even when its average is finite.
        value = float(sum(map(Fraction, items)) / len(items))
    if not isfinite(value):
        raise ValueError("loss summary outside finite range")
    return value


_ARMS = ("baseline", "small", "full")
_FIELDS = {
    "group",
    "play",
    "case",
    "replicate",
    "baseline",
    "small",
    "full",
    "protected",
}


def _number(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite nonnegative number")
    try:
        valid = isfinite(value) and value >= 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return value


def compare(rows, *, repeats, fraction=0.8, min_gain=0.1, radius=5.0):
    """Compare losses on a complete matched panel; positive gain means less loss."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    for name, value in (
        ("fraction", fraction),
        ("min_gain", min_gain),
        ("radius", radius),
    ):
        _number(value, name)
    if fraction > 1:
        raise ValueError("fraction must be at most one")
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a nonempty list")
    cases = {}
    for row in rows:
        if type(row) is not dict or row.keys() != _FIELDS:
            raise ValueError("each row must have exactly the required fields")
        for field in ("group", "play", "case"):
            value = row[field]
            if type(value) is not str or not value or value != value.strip():
                raise ValueError(f"{field} must be a nonempty trimmed string")
        rep = row["replicate"]
        if type(rep) is not int or not 0 <= rep < repeats:
            raise ValueError("replicate outside expected integer range")
        if type(row["protected"]) is not bool:
            raise ValueError("protected must be boolean")
        for arm in _ARMS:
            _number(row[arm], arm)
        key = row["group"], row["case"]
        case = cases.setdefault(
            key, {"play": row["play"], "protected": row["protected"], "reps": {}}
        )
        if case["play"] != row["play"] or case["protected"] != row["protected"]:
            raise ValueError("case play and protected must be fixed")
        if rep in case["reps"]:
            raise ValueError("duplicate replicate")
        case["reps"][rep] = row
    if any(len(c["reps"]) != repeats for c in cases.values()):
        raise ValueError("every case must have every replicate")

    def summarize(selected):
        blocks = defaultdict(lambda: defaultdict(list))
        for (group, _), case in selected:
            blocks[group][case["play"]].append(list(case["reps"].values()))
        report = dict(
            groups=len(blocks),
            plays=sum(map(len, blocks.values())),
            cases=len(selected),
        )
        if not selected:
            return dict(report, status="empty")

        def group_mean(plays, metric):
            return _mean(
                _mean(_mean(metric(row) for row in case) for case in play)
                for play in plays.values()
            )

        def average(metric):
            return _mean(group_mean(plays, metric) for plays in blocks.values())

        distance = {arm: average(lambda r: r[arm]) for arm in _ARMS}
        severe = {arm: average(lambda r: r[arm] > radius) for arm in _ARMS}
        small_gain = average(lambda r: r["baseline"] - r["small"])
        full_gain = average(lambda r: r["baseline"] - r["full"])
        # Only ambiguous comparisons near the threshold need exact decimal
        # arithmetic. Avoid rounding genuinely small positive gains up to a win.
        enough = full_gain > 0 and full_gain >= min_gain
        if abs(full_gain - min_gain) <= 8 * ulp(max(distance.values())):

            def mean(items):
                seq = list(items)
                return sum(seq) / len(seq)

            def gain(row):
                return Fraction(str(row["baseline"])) - Fraction(str(row["full"]))

            exact = mean(
                mean(
                    mean(mean(gain(row) for row in case) for case in play)
                    for play in plays.values()
                )
                for plays in blocks.values()
            )
            full_gain = float(exact)
            enough = full_gain > 0 and exact >= Fraction(str(min_gain))
        retained = small_gain / full_gain if enough else None
        if retained is not None and not isfinite(retained):
            raise ValueError("retained fraction outside finite range")

        def contrast(r):
            return (r["baseline"] - r["small"]) - fraction * (r["baseline"] - r["full"])

        return dict(
            report,
            status="observed",
            distance=distance,
            severe=severe,
            small_gain=small_gain,
            full_gain=full_gain,
            retained_fraction=retained,
            contrast=average(contrast),
            group_contrasts={
                g: group_mean(p, contrast) for g, p in sorted(blocks.items())
            },
        )

    items = list(cases.items())
    return {
        "config": dict(
            repeats=repeats, fraction=fraction, min_gain=min_gain, radius=radius
        ),
        "all": summarize(items),
        "protected": summarize([item for item in items if item[1]["protected"]]),
        "other": summarize([item for item in items if not item[1]["protected"]]),
    }
