"""Scale frozen 2-D forecasts by an observable stratum. See experiments/forecast_lab/PROFILES.md."""

from collections import defaultdict
from hashlib import sha256
import json
from math import pi
import re
from sys import maxsize

from workshop import forecast_regions as regions


_VERSION = "region-policy-v1"
_SHAPE = {"group", "case", "play", "center", "lower"}


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def _fields(value, names):
    if type(value) is not dict or value.keys() != set(names.split()):
        raise ValueError(f"expected exactly {names}")


def _name(value):
    if type(value) is not str or not value or value != value.strip():
        raise ValueError("expected a nonempty, trimmed name")


def _split(split):
    _fields(split, "development calibration held")
    seen = set()
    for phase, groups in split.items():
        if type(groups) is not list or (phase != "development" and not groups):
            raise ValueError("declare calibration and held groups in separate lists")
        for group in groups:
            _name(group)
            if group in seen:
                raise ValueError("repeated group or split overlap")
            seen.add(group)
    return {phase: sorted(groups) for phase, groups in split.items()}


def _bounded(value, name):
    number = regions._number(value, name)
    if abs(number) > 1e100:
        raise ValueError(f"{name} exceeds the supported magnitude")
    return number


def _scale(value):
    number = _bounded(value, "scale")
    if number <= 0:
        raise ValueError("scale must be positive")
    return number


def _floor(value):
    number = _bounded(value, "floor")
    if not 0 < number < 1:
        raise ValueError("floor must lie strictly between zero and one")
    return number


def _vector(vector, name, length):
    if type(vector) is not list or len(vector) != length:
        raise ValueError(f"{name} requires {length} numbers")
    return [_bounded(x, name) for x in vector]


def _scaled(shape, scale):
    _vector(shape["center"], "center", 2)
    lower = _vector(shape["lower"], "lower", 3)
    a, b, c = [_bounded(x * scale, "scaled lower") for x in lower]
    if a <= 0 or c <= 0 or a * c * pi == 0 or (lower[1] and not b):
        raise ValueError("degenerate scaled ellipse")
    return dict(shape, center=shape["center"].copy(), lower=[a, b, c])


def _assigned(proposed, assignments, groups):
    shapes = regions._index(proposed, "shape", _SHAPE)
    tags = regions._index(assignments, "assignment", {"group", "case", "stratum"})
    if shapes.keys() != tags.keys() or {g for g, _ in shapes} != set(groups):
        raise ValueError("assignments must match proposed keys and declared split groups")
    for tag in tags.values():
        _name(tag["stratum"])
    return shapes, tags


def _target(floor, coverage, cases):
    target = max(floor, coverage)
    if target > cases / (cases + 1):
        raise ValueError(f"unattainable rank for target {target} with {cases} cases")
    return target


def fit(proposed, reference, labels, assignments, *, split, floor, reference_scale) -> dict:
    """Fit one pooled scale per stratum using the declared calibration groups only."""
    split = _split(split)
    floor, reference_scale = _floor(floor), _scale(reference_scale)
    shapes, tags = _assigned(proposed, assignments, split["calibration"])
    fixed = regions._index(reference, "shape", _SHAPE)
    truth = regions._index(labels, "label", {"group", "case", "outcome", "protected"})
    if shapes.keys() != fixed.keys() or shapes.keys() != truth.keys():
        raise ValueError("reference, proposed and label keys must match")
    buckets = defaultdict(list)
    for key, row in shapes.items():
        if row["play"] != fixed[key]["play"] or row["center"] != fixed[key]["center"]:
            raise ValueError("reference and proposed centers and plays must match")
        _scaled(fixed[key], reference_scale)
        _vector(truth[key]["outcome"], "outcome", 2)
        buckets[tags[key]["stratum"]].append(key)

    profiles = {}
    for name, keys in buckets.items():
        answers = [truth[k] for k in keys]
        candidates = [shapes[k] for k in keys]
        score = regions.evaluate([fixed[k] for k in keys], answers, scale=reference_scale)
        coverage = score["all"]["pooled"]["coverage"]
        target = _target(floor, coverage, len(keys))
        scale = _scale(regions.calibrate(candidates, answers, coverage=target))
        for shape in candidates:
            _scaled(shape, scale)
        profiles[name] = dict(cases=len(keys), groups=score["all"]["groups"],
                              reference_coverage=coverage, target=target, scale=scale)
    # Bind each joined calibration row, independent of file order.
    calibration = [[shapes[k], fixed[k], truth[k], tags[k]] for k in sorted(shapes)]
    return dict(version=_VERSION, split=split, floor=floor, reference_scale=reference_scale,
                profiles=profiles, calibration_sha256=_digest(calibration))


def fingerprint(policy) -> str:
    """Validate and hash a fit. Pin the result independently before opening held labels."""
    _fields(policy, "version split floor reference_scale profiles calibration_sha256")
    pin = policy["calibration_sha256"]
    if policy["version"] != _VERSION or type(pin) is not str or not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("invalid policy version or calibration digest")
    groups = _split(policy["split"])["calibration"]
    floor = _floor(policy["floor"])
    _scale(policy["reference_scale"])
    profiles = policy["profiles"]
    if type(profiles) is not dict or not profiles:
        raise ValueError("missing profiles")
    for name, profile in profiles.items():
        _name(name)
        _fields(profile, "cases groups reference_coverage target scale")
        n, g = profile["cases"], profile["groups"]
        if (type(n) is not int or type(g) is not int or
                not 1 <= g <= min(n, len(groups)) or n > maxsize):
            raise ValueError("invalid profile support")
        coverage = _bounded(profile["reference_coverage"], "reference coverage")
        if not 0 <= coverage < 1 or round(coverage * n) / n != coverage:
            raise ValueError("reference coverage must represent a whole number of hits")
        if _bounded(profile["target"], "target") != _target(floor, coverage, n):
            raise ValueError("invalid profile target")
        _scale(profile["scale"])
    if sum(p["groups"] for p in profiles.values()) < len(groups):
        raise ValueError("profiles cannot account for every calibration group")
    return _digest(policy)


def apply(policy, proposed, assignments, *, expected_sha256) -> list:
    """Scale the complete held panel in input order without reading any labels."""
    if type(expected_sha256) is not str or fingerprint(policy) != expected_sha256:
        raise ValueError("policy does not match the pinned fingerprint")
    shapes, tags = _assigned(proposed, assignments, policy["split"]["held"])
    result = []
    for key, row in shapes.items():
        name = tags[key]["stratum"]
        if name not in policy["profiles"]:
            raise ValueError(f"unknown stratum {name!r}")
        result.append(_scaled(row, policy["profiles"][name]["scale"]))
    return result
