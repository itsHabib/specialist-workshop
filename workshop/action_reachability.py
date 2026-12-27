"""Offline, labelled preflight for finite action menus. No model or network.

The only authority is replay: exhaustive failure means impossible *for this
interface*, not impossible for another program. Never put this in a policy.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations, product
from math import prod
from typing import Literal

Actions = tuple[str, ...]
Fields = Sequence[int | None]


@dataclass(frozen=True)
class Finding:
    status: Literal["correct", "repairable", "impossible", "unknown"]
    checked: int
    paths: int
    witness: Actions | None = None
    edits: tuple[int, ...] = ()
    missing: tuple[int, ...] = ()
    conflict: tuple[int, ...] = ()

    @property
    def distance(self) -> int | None:
        return len(self.edits) if self.witness is not None else None


def _cells(values):
    result = tuple(values)
    if not result or any(x is not None and type(x) is not int for x in result):
        raise ValueError("nonempty vector of integers or None required")
    return result


def _paths(options, picked):
    # Each possible path appears once, ordered by distance from the actual policy.
    other = [
        tuple(x for x in m if x != k) for m, k in zip(options, picked, strict=True)
    ]
    flexible = [i for i, m in enumerate(other) if m]
    yield picked, ()
    for d in range(1, len(flexible) + 1):
        for edits in combinations(flexible, d):
            for changes in product(*(other[i] for i in edits)):
                path = list(picked)
                for i, x in zip(edits, changes, strict=True):
                    path[i] = x
                yield tuple(path), edits


def _positions(bits):
    return tuple(i for i in range(bits.bit_length()) if bits & (1 << i))


def _obstruction(errors, width):
    # A field set is inconsistent iff it intersects every path's error mask.
    core = (1 << width) - 1
    missing = core
    for mask in errors:
        missing &= mask
    if missing:
        return _positions(missing), _positions(missing)[:1]
    for i in range(width):
        rest = core ^ (1 << i)
        if all(mask & rest for mask in errors):
            core = rest
    return (), _positions(core)


def assess(
    menus: Sequence[Sequence[str]],
    selected: Sequence[str],
    truth: Fields,
    replay: Callable[[Actions], Fields],
    *,
    limit: int = 20_000,
) -> Finding:
    """Use deterministic, total replay on independent menus in a fixed order.

    Slots are indexed from zero. An empty sequence of menus has one path.
    A witness has minimum Hamming distance; ties follow menu and slot order.
    Impossible means exhaustive; unknown means the search budget ran out.
    Errors from replay propagate, never count as rejected alternatives.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("positive replay limit required")
    if isinstance(selected, str) or isinstance(menus, str):
        raise TypeError("expected sequences, not strings")
    options = []
    for menu in menus:
        if isinstance(menu, str):
            raise TypeError("menu must be a sequence of labels")
        m = tuple(menu)
        if not m or not all(type(k) is str and k for k in m) or len(set(m)) != len(m):
            raise ValueError("distinct, nonempty labels required")
        options.append(m)
    first = tuple(selected)
    if len(first) != len(options) or any(
        type(k) is not str or k not in menu
        for menu, k in zip(options, first, strict=True)
    ):
        raise ValueError("select one available label per menu")
    target = _cells(truth)
    paths = prod(map(len, options))
    errors = set()
    for checked, (path, edits) in enumerate(_paths(options, first), 1):
        actual = _cells(replay(path))
        if len(actual) != len(target):
            raise ValueError("output layout changed")
        if actual == target:
            return Finding(
                "repairable" if edits else "correct", checked, paths, path, edits
            )
        errors.add(
            sum(
                1 << i
                for i, (a, b) in enumerate(zip(actual, target, strict=True))
                if a != b
            )
        )
        if checked == limit and checked < paths:
            return Finding("unknown", checked, paths)
    missing, conflict = _obstruction(errors, len(target))
    return Finding("impossible", paths, paths, missing=missing, conflict=conflict)


def require_reachable(findings: Iterable[Finding]) -> int:
    """Fail closed before fitting. Inspect failures, don't drop them from the task."""
    count = 0
    for count, item in enumerate(findings, 1):
        if item.witness is None:
            raise ValueError(
                f"row {count}: {item.status}; checked {item.checked}/{item.paths}, conflict={item.conflict}"
            )
    if not count:
        raise ValueError("empty preflight")
    return count


if __name__ == "__main__":
    import json

    # Either slot can be written but the interface can only write one of them.
    def put(path):
        return (1, None) if path[0] == "left" else (None, 1)

    for goal in [(None, 1), (1, 1)]:
        print(json.dumps(asdict(assess([("left", "right")], ("left",), goal, put))))
