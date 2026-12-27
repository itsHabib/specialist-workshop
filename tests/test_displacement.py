import json
from decimal import Decimal

import pytest

from workshop.displacement import bounds


def test_resolution_changes_decision():
    args = ([0, 0], [3, 4])
    precise = bounds(*args, earlier_error=0, later_error=0, elapsed=1, threshold=4)
    coarse = bounds(*args, earlier_error=1, later_error=1, elapsed=1, threshold=4)
    assert precise == {"lower": 5.0, "upper": 5.0, "verdict": "at_least"}
    assert coarse["lower"] <= 5**0.5 and coarse["upper"] >= 61**0.5
    assert coarse["verdict"] == "unknown"
    json.dumps(coarse, allow_nan=False)


def test_ties_are_decimal_and_upper_tie_is_unknown():
    assert (
        bounds(
            [0, 0],
            [0.3, 0],
            earlier_error=0.1,
            later_error=0.1,
            elapsed=1,
            threshold=0.1,
        )["verdict"]
        == "at_least"
    )
    assert (
        bounds(
            [0, 0],
            [0.1, 0],
            earlier_error=0.1,
            later_error=0.1,
            elapsed=1,
            threshold=0.3,
        )["verdict"]
        == "unknown"
    )
    assert (
        bounds(
            [0, 0], [0.1, 0], earlier_error=0, later_error=0, elapsed=1, threshold=0.2
        )["verdict"]
        == "below"
    )


def test_zero_overlap_and_outward_rounding():
    result = bounds(
        [0, 0], [1, 1], earlier_error=1, later_error=0, elapsed=1, threshold=1
    )
    assert result["lower"] == 0 and result["upper"] >= 8**0.5
    result = bounds(
        [0, 0],
        [Decimal("0.1"), 0],
        earlier_error=0,
        later_error=0,
        elapsed=1,
        threshold=0.1,
    )
    assert result["lower"] <= 0.1 <= result["upper"]


@pytest.mark.parametrize(
    "changes",
    [
        {"earlier": (0, 0)},
        {"later": [0]},
        {"later": [0, True]},
        {"earlier_error": -1},
        {"later_error": float("nan")},
        {"elapsed": 0},
        {"threshold": float("inf")},
        {"threshold": 0},
        {"threshold": "1"},
        {"elapsed": Decimal("1e-9999")},
        {"later": [10**400, 0]},
    ],
)
def test_invalid(changes):
    args = dict(
        earlier=[0, 0],
        later=[1, 0],
        earlier_error=0,
        later_error=0,
        elapsed=1,
        threshold=1,
    )
    args.update(changes)
    with pytest.raises(ValueError):
        bounds(**args)


def test_unrepresentable_output_and_missing():
    with pytest.raises(ValueError):
        bounds(
            [0, 0],
            [1e308, 1e308],
            earlier_error=0,
            later_error=0,
            elapsed=0.1,
            threshold=1,
        )
    with pytest.raises(TypeError):
        bounds([0, 0], [1, 0], earlier_error=0, elapsed=1, threshold=1)


def test_independent_of_callers_decimal_context():
    import decimal

    opts = dict(earlier_error=0.2, later_error=0.2, elapsed=1, threshold=1)
    want = bounds([0, 0], [1, 1], **opts)
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.traps[decimal.Inexact] = True
        assert bounds([0, 0], [1, 1], **opts) == want
        assert ctx.prec == 3 and ctx.traps[decimal.Inexact]


def test_smaller_error_suffices():
    x = bounds(
        [0, 0], [3, 4], earlier_error=0.25, later_error=0.25, elapsed=1, threshold=4
    )
    assert 4.3 < x["lower"] < 4.31 and x["verdict"] == "at_least"
