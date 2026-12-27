"""Evaluate finite distributions of plausible vectors with nonuniform mass.

Atoms represent the entire forecast, not a Monte Carlo estimate of another
distribution. The discrete energy score includes the diagonal with zero cost.
"""

from dataclasses import dataclass
from math import dist, fsum, isfinite


def _vector(point, n):
    if len(point) != n or not all(
        type(x) in (int, float) and isfinite(x) for x in point
    ):
        raise ValueError("Expected matching finite numeric coordinates")


def probabilities(weights, size):
    """Normalize nonnegative masses without overflowing their sum."""
    w = tuple(weights)
    if (
        len(w) != size
        or not w
        or not all(type(x) in (int, float) and isfinite(x) and x >= 0 for x in w)
        or max(w) == 0
    ):
        raise ValueError(
            "Require one finite nonnegative mass per atom and positive total"
        )
    scale = max(w)
    scaled = [x / scale for x in w]
    total = fsum(scaled)
    return tuple(x / total for x in scaled)


@dataclass(frozen=True)
class Score:
    energy: float
    mean_miss: float
    expected_distance: float
    spread_credit: float


class Support:
    """Cache pair distances once for many forecasts on a shared set of atoms.

    Memory and initial distance computations grow quadratically. Use small
    libraries. Translate observations and forecasts by the same anchor.
    """

    def __init__(self, points):
        self.points = tuple(tuple(p) for p in points)
        if not self.points or not self.points[0]:
            raise ValueError("Empty support")
        self.n = len(self.points[0])
        for p in self.points:
            _vector(p, self.n)
        self.lower = tuple(
            tuple(dist(p, q) for q in self.points[:i])
            for i, p in enumerate(self.points)
        )

    def score(self, weights, observed):
        """Energy = mean miss of a draw minus half the mean distance of two draws."""
        _vector(observed, self.n)
        w = probabilities(weights, len(self.points))
        location = tuple(
            fsum(a * b for a, b in zip(w, axis)) for axis in zip(*self.points)
        )
        expected = fsum(a * dist(p, observed) for a, p in zip(w, self.points))
        # Each unordered pair appears once, accounting for the factor of 1/2.
        credit = fsum(
            a * fsum(b * d for b, d in zip(w, row)) for a, row in zip(w, self.lower)
        )
        return Score(expected - credit, dist(location, observed), expected, credit)

    def radius(self, weights, center, mass):
        """First radius covering at least mass of this forecast, ties included."""
        _vector(center, self.n)
        w = probabilities(weights, len(self.points))
        if type(mass) not in (float, int) or not 0 < mass <= 1:
            raise ValueError("Mass must be in (0,1]")
        ranked = sorted((dist(center, p), a) for a, p in zip(w, self.points) if a)
        running = []
        for radius, a in ranked:
            running.append(a)
            if fsum(running) >= mass:
                return radius
        return ranked[-1][0]
