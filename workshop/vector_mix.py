"""Calibrate one mixture on held-out vector predictions, with equal group weight."""

from collections import Counter
from dataclasses import dataclass
from math import dist, fsum, hypot, isfinite


@dataclass(frozen=True)
class VectorPair:
    group: str
    primary: tuple[float, ...]
    specialist: tuple[float, ...]
    observed: tuple[float, ...]


@dataclass(frozen=True)
class Mixture:
    optimum: float
    weight: float
    primary_loss: float
    blended_loss: float

    def predict(self, primary, specialist):
        return tuple(
            (1 - self.weight) * p + self.weight * s
            for p, s in zip(primary, specialist, strict=True)
        )


def calibrate(pairs, *, margin):
    """Minimize mean Euclidean miss on development groups only.

    The right derivative of each distance is monotone. At an exact hit,
    moving further incurs distance at the speed of the correction vector.
    Choose the left edge of a tie. Use the primary if improvement fails
    the strict threshold. Verify feasibility before mixing structured outputs.
    """
    if type(margin) not in (int, float) or not isfinite(margin) or margin < 0:
        raise ValueError("Require a nonnegative finite margin")
    rows = list(pairs)
    if not rows or not rows[0].primary:
        raise ValueError("Need nonempty development predictions")
    dimension = len(rows[0].primary)
    for row in rows:
        if not isinstance(row.group, str) or not row.group.strip():
            raise ValueError("Group ID required")
        for v in (row.primary, row.specialist, row.observed):
            if len(v) != dimension or not all(
                type(x) in (int, float) and isfinite(x) for x in v
            ):
                raise ValueError("Mismatched or invalid vector")
    counts = Counter(row.group for row in rows)

    def cost(a):
        return fsum(
            dist(
                [(1 - a) * p + a * s for p, s in zip(r.primary, r.specialist)],
                r.observed,
            )
            / counts[r.group]
            for r in rows
        ) / len(counts)

    def slope(a):
        terms = []
        for r in rows:
            d = [s - p for s, p in zip(r.specialist, r.primary)]
            error = [(p - y) + a * x for p, y, x in zip(r.primary, r.observed, d)]
            norm = hypot(*error)
            derivative = (
                fsum((v / norm) * x for v, x in zip(error, d)) if norm else hypot(*d)
            )
            terms.append(derivative / counts[r.group])
        return fsum(terms)

    lo, hi = 0.0, 1.0
    if slope(0.0) >= 0:
        hi = 0.0
    else:
        for _ in range(52):
            mid = (lo + hi) / 2
            if slope(mid) < 0:
                lo = mid
            else:
                hi = mid
    initial, best = cost(0.0), cost(hi)
    weight = hi if initial - best > margin else 0.0
    return Mixture(hi, weight, initial, best)
