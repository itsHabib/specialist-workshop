"""Choose one unlabeled example to distinguish deterministic strategies."""

from __future__ import annotations


def _text(value):
    return type(value) is str and bool(value.strip()) and value == value.strip()


def _validate(rows):
    if type(rows) is not list or not rows:
        raise ValueError("expected a nonempty list of cases")
    seen = set()
    names = None
    for row in rows:
        if type(row) is not dict or row.keys() - {"id", "predictions", "expected"}:
            raise ValueError("expected only id, predictions and optional expected")
        if not _text(row.get("id")) or row["id"] in seen:
            raise ValueError("expected unique nonempty case ids")
        seen.add(row["id"])
        predictions = row.get("predictions")
        if type(predictions) is not dict or not predictions:
            raise ValueError("expected a nonempty predictions object")
        if any(not _text(k) or not _text(v) for k, v in predictions.items()):
            raise ValueError("strategy names and predicted labels must be nonempty strings")
        if names is None:
            names = sorted(predictions)
        elif predictions.keys() != set(names):
            raise ValueError("every case must have the same strategies")
        if "expected" in row and not _text(row["expected"]):
            raise ValueError("expected must be a nonempty string or omitted")
    return names


def suggest(rows):
    """Minimize the largest surviving group, breaking ties by ascending case id.

    Only already labeled rows can eliminate strategies. A new label outside
    every predicted group would eliminate all survivors. Reject duplicate
    JSON object keys when loading rows, before they become Python dictionaries.
    """
    names = _validate(rows)
    eliminated = {}
    pool = []
    for row in sorted(rows, key=lambda r: r["id"]):
        if "expected" not in row:
            pool.append(row)
            continue
        for name in names:
            if row["predictions"][name] != row["expected"]:
                eliminated.setdefault(name, row["id"])

    remaining = [name for name in names if name not in eliminated]
    result = {
        "remaining": remaining,
        "eliminated": eliminated,
        "next_id": None,
        "partitions": {},
        "worst_case_remaining": None,
        "limitations": [
            "Only the supplied strategies and their recorded predictions are compared.",
            "Examples used to choose a strategy cannot establish generalization. "
            "Test the frozen choice on fresh examples.",
        ],
    }
    if not remaining:
        return dict(result, status="contradicted")
    if len(remaining) == 1:
        return dict(result, status="identified")
    if not pool:
        return dict(result, status="exhausted")

    best = len(remaining)
    for row in pool:
        groups = {}
        for name in remaining:
            groups.setdefault(row["predictions"][name], []).append(name)
        worst = max(map(len, groups.values()))
        if worst < best:
            best = worst
            result.update(next_id=row["id"], partitions=groups, worst_case_remaining=best)
    status = "suggested" if best < len(remaining) else "indistinguishable"
    return dict(result, status=status)


# Can all characters be consumed using tokens a, ab and bc, with repeats?
_TOKENS = ("a", "ab", "bc")


def _greedy(text, choose):
    while text:
        matches = [token for token in _TOKENS if text.startswith(token)]
        if not matches:
            return "no"
        text = text[len(choose(matches, key=len)):]
    return "yes"


def _complete(text):
    reachable = {0}
    for i in range(len(text)):
        if i in reachable:
            reachable.update(i + len(t) for t in _TOKENS if text.startswith(t, i))
    return "yes" if len(text) in reachable else "no"


DEMO = [
    {"id": text, "predictions": {
        "longest": _greedy(text, max),
        "shortest": _greedy(text, min),
        "complete": _complete(text),
    }, **({"expected": "yes"} if text == "a" else {})}
    for text in ("a", "aa", "aabc", "ab")
]


def exact_small(rows):
    """Minimize total worst-case labels, assuming one true strategy and unit costs."""
    from functools import lru_cache
    from math import inf

    initial = suggest(rows)
    names = tuple(initial["remaining"])
    pool = sorted((r for r in rows if "expected" not in r), key=lambda r: r["id"])
    if len(names) > 12 or len(pool) > 32:
        raise ValueError("exact search supports up to 12 surviving strategies and 32 open cases")
    if len(names) < 2:
        return dict(status=initial["status"], next_id=None, costs={},
                    labels_needed=0 if names else None)

    def costs(group):
        for row in pool:
            parts = {}
            for name in group:
                parts.setdefault(row["predictions"][name], []).append(name)
            if len(parts) > 1:
                # Every child is strictly smaller. Asked cases are constant below this node.
                yield row["id"], 1 + max(depth(tuple(p)) for p in parts.values())

    @lru_cache(None)
    def depth(group):
        if len(group) == 1:
            return 0
        return min((n for _, n in costs(group)), default=inf)

    scores = dict(costs(names))
    best = min(scores.values(), default=inf)
    if best == inf:
        return dict(status="inseparable", next_id=None, labels_needed=None, costs={})
    return dict(status="suggested", next_id=min(k for k, n in scores.items() if n == best),
                labels_needed=best, costs=scores)
