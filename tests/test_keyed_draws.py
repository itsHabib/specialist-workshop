from copy import deepcopy
import math
import pytest
from workshop.keyed_draws import couple_ids


def test_realign_and_reorder_without_mutation():
    before = [["a", "x1", 1], ["b", "x2", 1]]
    after = [["b", "x2", 2], ["c", "x3", 2]]
    draws = ["a", "b"] * 20
    original = deepcopy((before, after, draws))
    result, stats = couple_ids(before, after, draws, seed=1)
    assert (before, after, draws) == original
    assert (result, stats) == couple_ids(before[::-1], after[::-1], draws, seed=1)
    assert set(result) <= {"b", "c"}
    assert stats == {"draws": 40, "changed": 20, "total_variation": 0.5}


def test_identical_and_new_zero_weight():
    rows = [["a", "x", 7], ["b", "y", 3]]
    draws = ["a", "b", "a"]
    assert couple_ids(rows, rows + [["c", "z", 0]], draws, seed=0) == (
        draws,
        {"draws": 3, "changed": 0, "total_variation": 0.0},
    )


def test_fingerprint_change_is_rejected():
    with pytest.raises(ValueError, match="fingerprint changed"):
        couple_ids([["a", "old", 1]], [["a", "new", 1]], ["a"], seed=0)


@pytest.mark.parametrize(
    "before,after,draws,seed",
    [
        ([], [["a", "x", 1]], ["a"], 0),
        ([["a", "x", 1]], [], ["a"], 0),
        ([["a", "x", 0]], [["a", "x", 1]], ["a"], 0),
        ([["a", "x", 1]], [["a", "x", 0]], ["a"], 0),
        ([["a", "x", 1], ["a", "x", 1]], [["a", "x", 1]], ["a"], 0),
        ([["a", "x", 1]], [["a", "x", 1], ["a", "x", 1]], ["a"], 0),
        ([["a", "x", 1]], [["a", "x", 1]], [], 0),
        ([["a", "x", 1]], [["a", "x", 1]], ["z"], 0),
        ([["a", "x", 1]], [["a", "x", 1]], [True], 0),
        ([["a", "x", 1]], [["a", "x", 1]], ["a"], True),
        ([["a", "x", 1]], [["a", "x", 1]], ["a"], -1),
        ([["a", "x", 1]], [["a", "x", 1]], ["a"], 1.0),
        ([["a", "x", True]], [["a", "x", 1]], ["a"], 0),
        ([["a", "x", math.nan]], [["a", "x", 1]], ["a"], 0),
        ([["a", "x", math.inf]], [["a", "x", 1]], ["a"], 0),
        ([["a", "x", -1]], [["a", "x", 1]], ["a"], 0),
        ([["", "x", 1]], [["a", "x", 1]], ["a"], 0),
        ([["a", "", 1]], [["a", "x", 1]], ["a"], 0),
        ([["a", "x", 1], ["b", "y", 0]], [["a", "x", 1]], ["b"], 0),
        ([["a", "x", 1], ["b", "y", 10**400]], [["a", "x", 1]], ["a"], 0),
    ],
)
def test_invalid(before, after, draws, seed):
    with pytest.raises(ValueError):
        couple_ids(before, after, draws, seed=seed)


def test_large_integer_weights_normalize_without_overflow():
    huge = 10**400
    rows = [["a", "x", huge], ["b", "y", huge]]
    assert couple_ids(rows, rows, ["a", "b"], seed=3) == (
        ["a", "b"],
        {"draws": 2, "changed": 0, "total_variation": 0.0},
    )


def test_after_positive_mass_underflow_is_rejected():
    with pytest.raises(ValueError, match="underflows"):
        couple_ids([["a", "x", 1]], [["a", "x", 1], ["b", "y", 10**400]], ["a"], seed=0)
