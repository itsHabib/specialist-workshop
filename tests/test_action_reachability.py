import random
from itertools import product

import pytest

from workshop.action_reachability import assess, require_reachable


def test_budget_and_joint_conflict():
    def put(path):
        return (1, None, 0) if path[0] == "left" else (None, 1, 0)

    args = ([("left", "right")], ("left",), (1, 1, 0), put)
    stop = assess(*args, limit=1)
    assert stop.status == "unknown" and not stop.missing and not stop.conflict
    bad = assess(*args, limit=2)
    assert bad.status == "impossible" and bad.conflict == (0, 1) and not bad.missing
    good = assess(*args[:2], (None, 1, 0), put)
    assert (good.edits, good.distance, good.witness) == ((0,), 1, ("right",))
    assert require_reachable([good]) == 1
    for rows in ([], [good, bad], [stop]):
        with pytest.raises((ValueError, TypeError)):
            require_reachable(rows)


def test_unknown_is_not_zero_and_overwrites_count_once():
    a = assess([], [], [None], lambda p: [0])
    assert a.paths == a.checked == 1 and a.missing == (0,) and a.distance is None
    b = assess([], [], [None], lambda p: [None])
    assert b.distance == 0 and require_reachable([b]) == 1
    c = assess(
        [("a", "b")] * 3, ("b", "a", "b"), [1, 1], lambda p: [int(p[-1] == "a")] * 2
    )
    assert c.edits == (2,) and c.witness == ("b", "a", "a")


def test_compare_to_independent_cartesian_table():
    rng = random.Random(231)
    for _ in range(250):
        opts = [tuple("abc"[: rng.randint(1, 3)]) for _ in range(rng.randrange(6))]
        first = tuple(rng.choice(m) for m in opts)

        def cells():
            return tuple(rng.choice((None, 0, 1)) for _ in range(4))

        table = {p: cells() for p in product(*opts)}
        target = rng.choice([cells(), table[rng.choice(list(table))]])
        seen = []

        def replay(p, seen=seen, table=table):
            seen.append(p)
            return table[p]

        a = assess(opts, first, target, replay)
        assert len(set(seen)) == len(seen) == a.checked and a.paths == len(table)

        def changes(p, first=first):
            return tuple(i for i, x in enumerate(p) if x != first[i])

        wins = [p for p, x in table.items() if x == target]
        if wins:
            assert a.witness in wins and changes(a.witness) == a.edits
            assert a.distance == min(len(changes(p)) for p in wins)
        else:
            assert a.status == "impossible" and set(seen) == set(table)

            def possible(s, target=target, table=table):
                return any(
                    all(row[i] == target[i] for i in s) for row in table.values()
                )

            assert a.missing == tuple(i for i in range(4) if not possible([i]))
            assert not possible(a.conflict)
            for i in a.conflict:
                assert possible(set(a.conflict) - {i})


def test_refuse_invalid_inputs():
    def f(p):
        return [0]

    for menus, choice, truth, replay in [
        ([[]], (), [0], f),
        ([("a", "a")], ("a",), [0], f),
        ([("a",)], ("b",), [0], f),
        ([], [], [None, 0], f),
        ([], [], [], f),
        ([], [], [False], f),
        ([], [], [0], lambda p: [False]),
        (["ab"], ("a",), [0], f),
    ]:
        with pytest.raises((ValueError, TypeError)):
            assess(menus, choice, truth, replay)
    with pytest.raises((ValueError, TypeError)):
        assess([], [], [0], f, limit=0)
    with pytest.raises(ZeroDivisionError):
        assess([], [], [0], lambda p: 1 / 0)
