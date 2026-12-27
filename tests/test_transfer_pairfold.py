import json
import subprocess
import sys
from itertools import product

import pytest

from experiments.transfer_lab.pairfold import (
    MAX_BYTES, rectangle_instance, reward, student_prompt, verify,
)

ZERO = {"identity": 0, "merge": [[0]], "letters": [0] * 6, "out": [0]}
RAW = json.dumps(ZERO)


def test_overlapping_rectangle_against_direct_count():
    pairs, machine = rectangle_instance("ace", "bcf")
    assert verify(pairs, json.dumps(machine))["ok"]
    for word in product("abcdef", repeat=4):
        state = machine["identity"]
        for c in word:
            state = machine["merge"][state][machine["letters"][ord(c) - ord("a")]]
        count = sum(a + b in pairs for i, a in enumerate(word) for b in word[i+1:])
        assert machine["out"][state] == count % 2


def test_shortest_witness_including_empty_prefix_and_asymmetry():
    assert reward([], RAW) == 1
    assert verify(["ba"], RAW)["counterexample"] == "ba"
    assert verify([], json.dumps(ZERO | {"out": [1]}))["counterexample"] == ""
    pairs, good = rectangle_instance("a", "b")
    assert verify(pairs, json.dumps(good | {"merge": list(map(list, zip(*good["merge"])))}))[
        "counterexample"] == "ab"


def test_delayed_failure_and_unreachable_states():
    states = range(16)
    machine = {"identity": 0, "merge": [[(x+y) % 16 for y in states] for x in states],
               "letters": [1, 0, 0, 0, 0, 0], "out": [(x >> 1) & 1 for x in states]}
    assert reward({"aa"}, json.dumps(machine)) == 1
    machine["out"][15] ^= 1
    assert verify({"aa"}, json.dumps(machine)) == {
        "ok": False, "counterexample": "a" * 15, "expected": 1, "actual": 0}
    machine["letters"] = [0] * 6
    machine["merge"][1][1] = 0
    assert "Associativity" in verify([], json.dumps(machine))["invalid"]
    machine["merge"][1][0] = 0
    assert "Identity" in verify([], json.dumps(machine))["invalid"]


@pytest.mark.parametrize("raw", [
    RAW.replace('{"identity"', '{"identity":0,"identity"'), RAW + RAW, RAW + " " * MAX_BYTES,
    b"\xff", "[" * 3000 + "]" * 3000, "NaN", "1e999", ZERO, None, "{}", "[]",
    *[json.dumps(ZERO | update) for update in (
        {"identity": False}, {"identity": 0.0}, {"extra": 0}, {"letters": [0]*5},
        {"letters": [False]*6}, {"out": [2]}, {"out": [True]}, {"merge": [[1]]},
        {"merge": [[]]}, {"merge": [[0]]*17}, {"merge": []})],
])
def test_invalid_submission_never_scores(raw):
    assert "invalid" in verify([], raw)
    assert reward([], raw) == 0


@pytest.mark.parametrize("pairs", ["aa", ["a"], ["ag"], [1], ["aa"] * 37])
def test_configuration_errors_are_distinct(pairs):
    with pytest.raises(ValueError):
        student_prompt(pairs)
    with pytest.raises(ValueError):
        reward(pairs, RAW)


def test_cli_separates_student_and_evaluator():
    def run(mode, raw=b""):
        cmd = [sys.executable, "-B", "-m", "experiments.transfer_lab", "pairfold", mode, "aa"]
        return subprocess.check_output(cmd, input=raw).decode().strip()

    assert run("prompt") == student_prompt(["aa"])
    assert "counterexample" not in run("prompt")
    assert run("reward", RAW.encode()) == "0"
    assert run("reward", b"\xff") == "0"
    assert json.loads(run("verify", RAW.encode()))["counterexample"] == "aa"
