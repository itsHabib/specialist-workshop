"""Calibrate and score frozen 2-D ellipses. See experiments/forecast_lab/REGIONS.md.

The caller owns disjoint splits and the forecast cutoff. Pooled calibration
does not imply coverage guarantees for clustered cases or protected slices.
"""

from collections import defaultdict
from math import hypot, isfinite, pi
from statistics import mean
from sys import float_info


def _number(value, name):
    if type(value) not in (int, float) or not -float_info.max <= value <= float_info.max:
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _vector(value, name, size):
    if type(value) is not list or len(value) != size:
        raise ValueError(f"{name} requires a list of {size} numbers")
    return tuple(_number(x, name) for x in value)


def _index(rows, kind, fields):
    if type(rows) is not list:
        raise ValueError(f"expected a list of {kind} rows")
    identifiers = ("group", "case", "play") if kind == "shape" else ("group", "case")
    result = {}
    for row in rows:
        if type(row) is not dict or row.keys() != fields:
            raise ValueError(f"{kind} requires exactly {sorted(fields)}")
        for name in identifiers:
            value = row[name]
            if type(value) is not str or not value or value != value.strip():
                raise ValueError(f"{name} must be a nonempty, trimmed identifier")
        key = row["group"], row["case"]
        if key in result:
            raise ValueError(f"duplicate {kind} {key}")
        result[key] = row
    return result


def _radii(shapes, labels):
    forecasts = _index(shapes, "shape", {"group", "play", "case", "center", "lower"})
    outcomes = _index(labels, "label", {"group", "case", "outcome", "protected"})
    if forecasts.keys() != outcomes.keys():
        raise ValueError("labels must match shapes exactly by (group, case)")
    for key, shape in forecasts.items():
        label = outcomes[key]
        if type(label["protected"]) is not bool:
            raise ValueError("protected must be boolean")
        cx, cy = _vector(shape["center"], "center", 2)
        a, b, c = _vector(shape["lower"], "lower", 3)
        if a <= 0 or c <= 0:
            raise ValueError("lower requires positive diagonal entries")
        x, y = _vector(label["outcome"], "outcome", 2)
        # Solve L @ [u, v] = outcome - center without forming an inverse.
        u = (x - cx) / a
        v = (y - cy - b * u) / c
        radius = hypot(u, v)
        if not isfinite(radius):
            raise ValueError(f"nonfinite radius for {key}")
        yield shape, label, radius


def calibrate(shapes, labels, *, coverage) -> float:
    """Return the one-based ceil((n + 1) * coverage) pooled calibration radius."""
    target = _number(coverage, "coverage")
    if not 0 < target < 1:
        raise ValueError("coverage must lie strictly between 0 and 1")
    radii = sorted(radius for _, _, radius in _radii(shapes, labels))
    # Smallest k with k / (n+1) >= target. Direct ceil(0.14 * 100) gives 15.
    denominator = len(radii) + 1
    rank = int(denominator * target)
    if rank / denominator < target:
        rank += 1
    if rank > len(radii):
        raise ValueError(f"unattainable rank {rank} for {len(radii)} calibration cases")
    scale = radii[rank - 1]
    if scale <= 0:
        raise ValueError("calibration produced a zero scale")
    return scale


def _means(rows):
    if not rows:
        return dict(coverage=None, area=None)
    return dict(coverage=float(mean(r["coverage"] for r in rows)),
                area=mean(r["area"] for r in rows))


def _summary(rows):
    groups = defaultdict(lambda: defaultdict(list))
    missed_plays = set()
    for row in rows:
        group, play = row["group"], row["play"]
        groups[group][play].append(row)
        if not row["coverage"]:
            missed_plays.add((group, play))
    covered = sum(row["coverage"] for row in rows)
    group_means = [_means([_means(cases) for cases in plays.values()])
                   for plays in groups.values()]
    return dict(
        status="observed" if rows else "no_data",
        cases=len(rows), plays=sum(map(len, groups.values())), groups=len(groups),
        covered=covered, missed=len(rows) - covered, missed_plays=len(missed_plays),
        missed_groups=len({group for group, _ in missed_plays}),
        pooled=_means(rows), grouped=_means(group_means),
    )


def evaluate(shapes, labels, *, scale) -> dict:
    """Report held coverage and mean area, pooled and averaged by play then group."""
    scale = _number(scale, "scale")
    if scale <= 0:
        raise ValueError("scale must be positive")
    rows = []
    for shape, label, radius in _radii(shapes, labels):
        a, _, c = shape["lower"]
        area = (a * scale) * (c * scale) * pi
        if not isfinite(area) or area <= 0:
            raise ValueError("ellipse area must be finite and positive")
        rows.append(dict(group=shape["group"], play=shape["play"], protected=label["protected"],
                         coverage=radius <= scale, area=area))
    return dict(scale=scale, all=_summary(rows),
                protected=_summary([r for r in rows if r["protected"]]),
                other=_summary([r for r in rows if not r["protected"]]))
