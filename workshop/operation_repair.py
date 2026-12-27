"""Find inclusion-minimal additions to a finite action vocabulary, offline."""
from collections import deque
from itertools import product


class SearchLimit(Exception):
    """Inconclusive search. Never treat this as a proof of impossibility."""


def repairs(start, goal, edges, allowed, *, depth, states=200_000, transitions=1_000_000):
    """Return {required additions: one shortest witness} for minimal sets.

    Supply hashable states containing all relevant history. Each edge yields a
    stable action identifier, next state and iterable of required additions.
    Enabling new actions must leave existing actions legal. Both functions must
    be deterministic, total and independent of the search. An empty dict rules
    out solutions only within the given vocabulary and depth.
    """
    for value, minimum in ((depth, 0), (states, 1), (transitions, 0)):
        if type(value) is not int or value < minimum:
            raise ValueError("invalid search bound")
    allowed = frozenset(allowed)
    root = (start, frozenset())
    parents = {root: None}
    queue = deque([(root, 0)])
    found = {}
    while queue:
        node, steps = queue.popleft()
        state, needed = node
        if any(old <= needed for old in found):
            continue
        if goal(state):
            path = []
            while parents[node] is not None:
                node, action = parents[node]
                path.append(action)
            found = {k: v for k, v in found.items() if not needed < k}
            found[needed] = tuple(reversed(path))
            if not needed:
                break
        elif steps < depth:
            for token, nxt, extra in edges(state):
                if not transitions:
                    raise SearchLimit("transition limit")
                transitions -= 1
                if isinstance(extra, (str, bytes)):
                    raise TypeError("wrap operation names in a collection")
                required = needed.union(extra)
                child = (nxt, required)
                if not required <= allowed or child in parents:
                    continue
                if len(parents) >= states:
                    raise SearchLimit("state limit")
                parents[child] = (node, token)
                queue.append((child, steps + 1))
    return found


def demo():
    # Construct possible local rewrites without consulting either target.
    operations = [(width, indices) for width in (1, 2) for size in (1, 2)
                  for indices in product(range(width), repeat=size)
                  if indices != tuple(range(width))]

    def edges(s):
        yield "rotate", s[1:] + s[:1], ()
        for op in operations:
            width, indices = op
            for i in range(len(s) - width + 1):
                fragment = "".join(s[i+j] for j in indices)
                yield (op, i), s[:i] + fragment + s[i+width:], (op,)

    for target in ("zxy", "yxzz"):
        result = repairs("xyz", lambda s: s == target, edges, operations, depth=2)
        for additions, witness in result.items():
            print(f"xyz -> {target}: additions {sorted(additions)}, actions {witness}")


if __name__ == "__main__":
    demo()
