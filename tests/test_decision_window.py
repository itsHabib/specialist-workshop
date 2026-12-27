"""A good average can conceal an arbitrarily short interval of cost increases."""

from fractions import Fraction as F

import pytest
from workshop.decision_cost import window, compare

ROWS = [[1, 0.5, 0.25], [0, 0.5, 0.125], [0, 0.5, 0.125]]


def test_ordinary_examples_and_midpoints_miss_a_reversal():
    screen = compare(ROWS, [0.25, 0.375, 0.5, 0.625, 0.75])
    assert screen["candidate_brier"] < screen["baseline_brier"]
    assert all(p["gain"] >= 0 for p in screen["points"])
    x = window(ROWS)
    assert x["gain"] == F(5, 96)
    assert x["worst"] == -F(1, 12)
    assert x["at"] == F(1, 4) and x["side"] == "right"
    assert x["witness"] == F(7, 24) and x["witness_gain"] == -F(1, 24)
    assert window(ROWS, 0.25, 0.25)["worst"] == F(1, 6)
    assert window(ROWS, F(1, 3), 0.75)["witness"] is None
    assert window(ROWS, 0.3, 0.3)["witness_gain"] == -F(1, 30)


def test_merged_ties_and_exact_fractions():
    f = F(1, 3)
    q = f + F(1, 10**40)
    assert float(f) == float(q)
    r = window([[1, q, f]], f, q)
    assert r["side"] == "right" and r["at"] == f
    assert f < r["witness"] < q and r["witness_gain"] == r["witness"] - 1
    assert window([[0, 0, 1], [0, 1, 0]], 0, 1) == dict(
        at=F(0), side="point", gain=F(0), worst=F(0), witness=None, witness_gain=None
    )
    assert window([[0, 0, 1]], 0, 1)["at"] == F(1)
    assert window([[1, 0, 1]], 0, 1)["worst"] == 0


def test_exact_point_can_be_worse_than_both_endpoints():
    x = window([[0, F(1, 4), F(2, 3)]], 0.1, 1)
    assert x["at"] == x["witness"] == F(2, 3)
    assert x["worst"] == x["witness_gain"] == -F(2, 3)
    assert x["side"] == "point"


@pytest.mark.parametrize(
    "row",
    [
        [],
        [0, 0.1],
        [0, 0.1, 0.2, 3],
        (1, 0.3, 0.4),
        [True, 0, 1],
        [1.0, 0, 0],
        [0, False, 0],
        [0, -0.1, 0],
        [0, 2, 1],
        [1, 0, float("nan")],
        [1, float("inf"), 0],
        [0, F(6, 5), 0.1],
        [0, ".5", 0.1],
        [1, None, 0.2],
        None,
    ],
)
def test_bad_row(row):
    with pytest.raises(ValueError):
        window([row])


@pytest.mark.parametrize(
    "limits", [(1, 0.9), (0.1, True), (0.5, None), (-1, 0), (0, 2)]
)
def test_bad_range(limits):
    with pytest.raises(ValueError):
        window(ROWS, *limits)


def test_empty():
    with pytest.raises(ValueError):
        window([])


def test_continuous_cost_readout():
    from workshop.teaching_trial import run
    import json

    paid = run()
    for p in paid["panels"].values():
        curve = p["decision"]["range"]
        example = curve["example"]
        witness = F(example["exact"])
        assert 0.25 <= witness <= 0.75
        assert -1 <= curve["worst"] <= example["gain"] < 0
        fixed = broken = 0
        cost = F()
        for g in p["samples"]:
            for s in g:
                hard, soft = [
                    F(str(s["estimates"][m])) >= witness for m in ("hard", "soft")
                ]
                if hard != soft:
                    fixed += soft == s["actual"]
                    broken += hard == s["actual"]
                cost += (hard - soft) * (witness - s["actual"])
        assert (fixed, broken) == (example["fixed"], example["broken"])
        assert float(cost / 384) == example["gain"]
        assert curve["segments"][0][0] == 0.25 and curve["segments"][-1][2] == 0.75
        end = 0.25
        for a, x, b, y in curve["segments"]:
            assert end == a < b <= 0.75
            assert min(x, y) >= curve["worst"] - 1e-12
            end = b
        assert json.loads(json.dumps(curve, allow_nan=False)) == curve
    assert paid["panels"]["stable"]["decision"]["range"]["example"]["broken"] == 31
    equal = run(share=0)
    for p in equal["panels"].values():
        r = p["decision"]["range"]
        assert r["example"] is None and r["worst"] == 0


@pytest.mark.parametrize("seed", [734100, 734217])
def test_displayed_threshold_can_reproduce_every_call(seed):
    from workshop.teaching_trial import run

    panel = run(seed=seed)["panels"]["stable"]
    shown = panel["decision"]["range"]["example"]
    rows = [
        [s["actual"], s["estimates"]["hard"], s["estimates"]["soft"]]
        for g in panel["samples"]
        for s in g
    ]
    exact = window(rows)["witness"]
    cutoff = F(shown["percent"]) / 100
    assert cutoff == F(shown["exact"])
    assert window(rows, cutoff, cutoff)["worst"] < 0
    assert all(
        (F(str(score)) >= exact) == (F(str(score)) >= cutoff)
        for row in rows
        for score in row[1:]
    )
    if seed == 734217:
        assert shown["fixed"] == 12 and shown["broken"] == 29
        assert window(rows, 0.2731, 0.2731)["worst"] > 0


def test_nearly_equal_scores_need_more_digits():
    from workshop.teaching_trial import _replay_cutoff

    rows = [[1, 0.500001, 0.5]]
    c = _replay_cutoff(rows, window(rows)["witness"])
    assert c["percent"] == "50.00005"
    assert (c["fixed"], c["broken"]) == (0, 1)
