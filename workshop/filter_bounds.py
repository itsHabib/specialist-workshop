"""Bound how many negatives a deterministic filter can remove from a labeled sample."""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from fractions import Fraction


def _count(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("use nonnegative integer counts or weights in fixed units")
    return value


@dataclass(frozen=True)
class FilterBounds:
    """Bounds on the best whole-group rejection count at a fixed loss budget."""

    lower: int
    upper: int

    def verdict(self, required_removals: int) -> str:
        """Classify an in-sample target. A feasible subset gives no guarantee on new data."""
        if _count(required_removals) > self.upper:
            return "impossible"
        if required_removals <= self.lower:
            return "attainable_in_sample"
        return "unresolved"


def bound_filter_rejections(
    groups: Mapping[Hashable, tuple[int, int]], *, max_positive_loss: int
) -> FilterBounds:
    """Map each distinct observable input to (positive weight, negative weight).

    A filter gives the same answer to every record with that input. Rejecting a
    group loses its positives and removes its negatives. Include every field the
    filter can use in the key. Coarsening the keys restricts the claim accordingly.

    The lower bound takes whole groups greedily. The upper bound permits a
    fractional last group, optimally ordered by gain per unit lost. Exact integer
    weights make rounding the relaxed optimum down conservative.
    """
    budget = _count(max_positive_loss)
    if not groups:
        raise ValueError("provide at least one observed group")
    free = 0
    ranked = []
    for pair in groups.values():
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("each group needs a positive and a negative count")
        cost, gain = map(_count, pair)
        if cost + gain == 0:
            raise ValueError("empty group")
        if cost == 0:
            free += gain
        elif gain and cost <= budget:
            # A group exceeding the entire budget can never be chosen whole.
            ranked.append((Fraction(gain, cost), cost, gain))

    lower = upper = free
    whole_left = relaxed_left = budget
    for _, cost, gain in sorted(ranked, reverse=True):
        if cost <= whole_left:
            lower += gain
            whole_left -= cost
        take = min(cost, relaxed_left)
        upper += (gain * take) // cost
        relaxed_left -= take
    return FilterBounds(lower, upper)
