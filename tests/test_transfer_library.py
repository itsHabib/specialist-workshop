"""Executable examples, separate checks and publishing contract."""

from collections import Counter
import json

from experiments.transfer_lab.library import lessons


def test_practice_library_round_trip_and_independence():
    rows = lessons()
    assert len(rows) == len({r["id"] for r in rows}) == 50
    assert sorted(Counter(r["family"] for r in rows).values()) == [5] * 10
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows
    original = lessons()
    rows[0]["input"]["xs"].clear()
    assert rows != original
    assert lessons() == original


def test_every_example_exposes_a_failure_and_checks_the_repair():
    for row in lessons():
        for key in ("id", "family", "problem", "temptation", "insight", "transfer", "check"):
            assert isinstance(row[key], str) and row[key].strip(), (row["id"], key)
        assert row["input"]
        assert type(row["improved"]) is type(row["expected"]), row["id"]
        assert row["baseline"] != row["expected"], row["id"]
        assert row["improved"] == row["expected"], row["id"]


def test_known_counterexamples():
    outcomes = {r["id"]: (r["baseline"], r["expected"]) for r in lessons()}
    assert outcomes["prefix-empty"] == (3, 1)
    assert outcomes["budget-reuse"] == (8, 5)
    assert outcomes["reach-direction"] == (["a", "b", "c"], ["a", "b"])
    assert outcomes["interval-touch"] == (2, 3)
    assert outcomes["path-zero"] == (3, 1)
    assert outcomes["subsequence-order"] == (3, 1)
    assert outcomes["matching-chain"] == (3, 4)
    assert outcomes["segment-coverage"] == (True, False)
    assert outcomes["maximum-negative"] == (0, -1)
    assert outcomes["question-inverse"] == (4, 5)
