import random
from itertools import combinations

import pytest

from workshop.operation_repair import SearchLimit, demo, repairs


def test_example(capsys):
    demo()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert "additions [], actions ('rotate', 'rotate')" in lines[0]
    assert "additions [(1, (0, 0)), (2, (1, 0))]" in lines[1]


def test_count_repeated_addition_once_and_keep_alternatives():
    def edges(s):
        yield "fast", 2, ("a", "b", "c")
        yield "step", s+1, ("a",)
        yield "side", 2, ("b", "c")
    assert repairs(0, lambda x: x == 2, edges, "abc", depth=2) == {
        frozenset("a"): ("step", "step"), frozenset("bc"): ("side",)}
    assert repairs(0, lambda x: x == 2, edges, [], depth=2) == {}


def test_limits_and_initial_goal():
    assert repairs(0, lambda x: True, None, [], depth=0) == {frozenset(): ()}
    with pytest.raises(SearchLimit):
        repairs(0, bool, lambda x: [(1, 1, ())], [], depth=1, states=1)
    with pytest.raises(SearchLimit):
        repairs(0, bool, lambda x: [(1, 0, ())]*5, [], depth=1, transitions=4)
    with pytest.raises(ValueError):
        repairs(0, bool, None, [], depth=-1)


def test_against_each_enabled_subset():
    rng = random.Random(72)
    for _ in range(150):
        graph = [[(i, rng.randrange(6), frozenset(rng.sample("abc", rng.randrange(3))))
                  for i in range(3)] for _ in range(6)]
        depth = rng.randrange(6)
        expected = {}
        for n in range(4):
            for ops in combinations("abc", n):
                enabled = frozenset(ops)
                frontier = {0}
                for k in range(depth+1):
                    if 5 in frontier:
                        if not any(old <= enabled for old in expected):
                            expected[enabled] = k
                        break
                    frontier = {dest for x in frontier for _, dest, req in graph[x] if req <= enabled}
        got = repairs(0, lambda x: x == 5, graph.__getitem__, "abc", depth=depth)
        assert {key: len(path) for key, path in got.items()} == expected
        for key, path in got.items():
            state = 0
            for action in path:
                _, state, req = graph[state][action]
                assert req <= key
            assert state == 5
