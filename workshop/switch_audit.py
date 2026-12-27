"""Score a frozen switching policy with both predictions available per case."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import mean

from .scaling import interval


@dataclass(frozen=True)
class DecisionPair:
    group: str
    predicted_gain: float
    primary_loss: float
    specialist_loss: float


def audit_switches(cases, *, margin):
    """Audit predicted vs actual gain on a separate paired evaluation.

    Equal group weight overall. Within each subset, keep the original row
    weights and renormalize. Positive delta means a reduction in loss.
    """

    def valid(v):
        return type(v) in (int, float) and isfinite(v)

    if not valid(margin) or margin < 0:
        raise ValueError("Expected a finite nonnegative margin")
    groups = defaultdict(list)
    for c in cases:
        if not isinstance(c.group, str) or not c.group.strip():
            raise ValueError("Missing evaluation group")
        if (
            not all(
                valid(v) for v in [c.primary_loss, c.specialist_loss, c.predicted_gain]
            )
            or min(c.primary_loss, c.specialist_loss) < 0
        ):
            raise ValueError("Expected paired finite losses and estimates")
        groups[c.group].append(c)
    if not groups:
        raise ValueError("No evaluation groups")
    parts = {True: [], False: []}
    delivered = []
    potential = []
    for key in sorted(groups):
        rows = groups[key]
        gains = []
        for c in rows:
            gain = c.primary_loss - c.specialist_loss
            switch = c.predicted_gain > margin
            gains.append(gain)
            parts[switch].append((1 / len(rows), c.predicted_gain, gain))
        delivered.append(
            mean(g if r.predicted_gain > margin else 0 for g, r in zip(gains, rows))
        )
        potential.append(mean(max(g, 0) for g in gains))

    def subset(rows):
        if not rows:
            return None
        mass = sum(w for w, _, _ in rows)
        return {
            "rows": len(rows),
            "share": mass / len(groups),
            "forecast": sum(w * f for w, f, _ in rows) / mass,
            "realized_if_switched": sum(w * g for w, _, g in rows) / mass,
            "better": sum(g > 0 for _, _, g in rows),
            "worse": sum(g < 0 for _, _, g in rows),
        }

    return {
        "groups": len(groups),
        "switched": subset(parts[True]),
        "kept": subset(parts[False]),
        "delivered_gain": interval(delivered),
        "hindsight_gain": mean(potential),
        "regret": mean(potential) - mean(delivered),
    }
