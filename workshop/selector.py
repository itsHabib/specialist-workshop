"""Fit a small, grouped selector above two frozen prediction methods.

Positive gain means switching reduces loss. All observations must be
out-of-fold. The caller is responsible for truthful training membership.
"""

from collections import Counter
from dataclasses import dataclass
from math import isfinite, sqrt


def _finite(value):
    return type(value) in (float, int) and isfinite(value)


@dataclass(frozen=True)
class Comparison:
    group: str
    features: tuple[float, ...]
    primary_loss: float
    specialist_loss: float
    trained_on: frozenset[str]


def _standardize(features, center, scale):
    if len(features) != len(center) or not all(map(_finite, features)):
        raise ValueError("Expected matching finite features")
    return [
        max(-3.0, min(3.0, (x - a) / b)) for x, a, b in zip(features, center, scale)
    ]


@dataclass(frozen=True)
class Selector:
    center: tuple[float, ...]
    scale: tuple[float, ...]
    intercept: float
    weights: tuple[float, ...]
    margin: float

    def gain(self, features):
        """Expected primary loss minus specialist loss, in the original units."""
        z = _standardize(features, self.center, self.scale)
        return self.intercept + sum(a * b for a, b in zip(self.weights, z))

    def use_specialist(self, features):
        """A tie keeps the primary prediction."""
        return self.gain(features) > self.margin


def fit_selector(rows, *, penalty, margin):
    """Group-balanced ridge regression with a free intercept and clipped features.

    The penalty applies to mean squared error. Each group gets one vote,
    divided equally among its observations. No evaluation data are required.
    """
    if not _finite(penalty) or penalty <= 0 or not _finite(margin) or margin < 0:
        raise ValueError("Use positive penalty and nonnegative margin")
    rows = list(rows)
    if not rows or not rows[0].features:
        raise ValueError("Supply out-of-fold observations with features")
    width = len(rows[0].features)
    for r in rows:
        if (
            not isinstance(r.group, str)
            or not r.group.strip()
            or not r.trained_on
            or r.group in r.trained_on
        ):
            raise ValueError("Missing or overlapping fit and prediction groups")
        if len(r.features) != width or not all(map(_finite, r.features)):
            raise ValueError("Mismatched or nonfinite inputs")
        if not all(_finite(v) and v >= 0 for v in (r.primary_loss, r.specialist_loss)):
            raise ValueError("Expected finite nonnegative losses")
    sizes = Counter(r.group for r in rows)
    if len(sizes) < 2:
        raise ValueError("Need multiple held-out groups")
    mass = [1 / (len(sizes) * sizes[r.group]) for r in rows]

    def average(values):
        return sum(v * w for v, w in zip(values, mass, strict=True))

    columns = list(zip(*(r.features for r in rows)))
    centers = tuple(average(c) for c in columns)
    scales = tuple(
        sqrt(average((v - m) ** 2 for v in c)) or 1.0 for c, m in zip(columns, centers)
    )
    design = [[1.0] + _standardize(r.features, centers, scales) for r in rows]
    target = [r.primary_loss - r.specialist_loss for r in rows]
    terms = list(zip(*design))
    # Solve the small positive definite normal system by elimination.
    matrix = []
    for i, col in enumerate(terms):
        row = [average(a * b for a, b in zip(col, other)) for other in [*terms, target]]
        if i:
            row[i] += penalty
        matrix.append(row)
    for i, row in enumerate(matrix):
        pivot = row[i]
        if pivot <= 0 or not isfinite(pivot):
            raise ValueError("Unstable system")
        matrix[i] = [x / pivot for x in row]
        for k, other in enumerate(matrix):
            if k != i:
                matrix[k] = [v - other[i] * b for v, b in zip(other, matrix[i])]
    coefs = [row[-1] for row in matrix]
    if not all(map(isfinite, coefs)):
        raise ValueError("Unstable coefficients")
    return Selector(centers, scales, coefs[0], tuple(coefs[1:]), margin)
