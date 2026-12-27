"""Energy loss for a finite distribution of two-dimensional trajectories."""

import math
from numbers import Real


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{label} must be a finite number") from None
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return value


def _sequence(value, label):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{label} must be a nonempty list or tuple")
    return value


def _path(value, label):
    result = []
    for point in _sequence(value, label):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"{label} must contain 2D points")
        result.append(tuple(_number(v, label) for v in point))
    return result


def _weights(values, count, label, *, positive):
    if values is None:
        return [1.0 / count] * count
    values = _sequence(values, label)
    if len(values) != count:
        raise ValueError(f"{label} length must match")
    values = [_number(v, label) for v in values]
    if any(v <= 0 if positive else v < 0 for v in values) or not any(values):
        raise ValueError(f"invalid {label}")
    scale = max(values)
    scaled = [v / scale for v in values]
    total = math.fsum(scaled)
    normalized = [v / total for v in scaled]
    if any(v > 0.0 and w == 0.0 for v, w in zip(values, normalized)):
        raise ValueError(f"{label} loses positive support when normalized")
    return normalized


def score(paths, actual, *, times=None, mass=None):
    """Score paths shaped [path][time][x, y] against actual [time][x, y].

    Returns energy, nearest, pull and spread; lower energy is better.
    Zero-mass paths are outside the distribution, including for nearest.
    """
    actual = _path(actual, "actual")
    paths = [_path(p, "path") for p in _sequence(paths, "paths")]
    if any(len(p) != len(actual) for p in paths):
        raise ValueError("each path must match actual length")
    weights = _weights(times, len(actual), "times", positive=True)
    masses = _weights(mass, len(paths), "mass", positive=False)

    def distance(a, b):
        terms = []
        for p, q, w in zip(a, b, weights):
            for x, y in zip(p, q):
                terms.append(math.sqrt(w) * (x - y))
        d = math.hypot(*terms)
        if not math.isfinite(d):
            raise ValueError("distance exceeds finite floating-point range")
        return d

    support = [(p, m) for p, m in zip(paths, masses) if m > 0]
    distances = [distance(p, actual) for p, _ in support]
    pull = math.fsum(m * d for (_, m), d in zip(support, distances))
    # Off-diagonal pairs occur twice; the factor one half cancels that two.
    spread = math.fsum(m * n * distance(p, q)
                       for i, (p, m) in enumerate(support)
                       for q, n in support[i + 1:])
    return {"energy": pull - spread, "nearest": min(distances),
            "pull": pull, "spread": spread}
