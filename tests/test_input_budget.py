import math

import pytest

from workshop.input_budget import compare


def row(
    group="g",
    play="p",
    case="c",
    replicate=0,
    baseline=10,
    small=6,
    full=5,
    protected=False,
):
    return dict(
        group=group,
        play=play,
        case=case,
        replicate=replicate,
        baseline=baseline,
        small=small,
        full=full,
        protected=protected,
    )


def test_grouping_and_replicates():
    rows = [row(replicate=i, baseline=10, small=6, full=5) for i in range(2)]
    rows += [row(case="d", replicate=i, baseline=0, small=0, full=0) for i in range(2)]
    rows += [
        row(
            group="h",
            case="e",
            replicate=i,
            baseline=2,
            small=1,
            full=0,
            protected=True,
        )
        for i in range(2)
    ]
    result = compare(rows, repeats=2, radius=5)
    assert (
        result["all"]["groups"],
        result["all"]["plays"],
        result["all"]["cases"],
    ) == (2, 2, 3)
    assert result["all"]["distance"]["baseline"] == 3.5
    assert result["all"]["severe"]["full"] == 0
    assert result["all"]["small_gain"] == 1.5
    assert result["all"]["full_gain"] == 2.25
    assert result["all"]["contrast"] == pytest.approx(-0.3)
    assert result["all"]["group_contrasts"]["h"] == pytest.approx(-0.6)
    assert result["protected"]["cases"] == 1


def test_empty_slice_and_denominator_boundary():
    out = compare([row(baseline=1, small=0.96, full=0.95)], repeats=1)
    assert out["protected"] == dict(groups=0, plays=0, cases=0, status="empty")
    assert out["all"]["retained_fraction"] is None
    out = compare([row(baseline=1, small=0.5, full=0.0)], repeats=1, min_gain=1)
    assert out["all"]["retained_fraction"] == 0.5
    assert (
        compare([row(baseline=0, small=0, full=0)], repeats=1, min_gain=0)["all"][
            "retained_fraction"
        ]
        is None
    )
    assert compare([row(baseline=5, small=5.01, full=5)], repeats=1)["all"][
        "severe"
    ] == dict(baseline=0, small=1, full=0)


@pytest.mark.parametrize(
    "rows,repeats",
    [
        ([], 1),
        ([row()], 0),
        ([row(), row()], 1),
        ([row()], 2),
        ([row(replicate=True)], 1),
        ([row(replicate=1)], 1),
        ([row(), row(replicate=1, play="q")], 2),
        ([row(), row(replicate=1, protected=True)], 2),
        ([row(group=" g")], 1),
        ([row(baseline=-1)], 1),
        ([row(full=math.inf)], 1),
        ([row(small=math.nan)], 1),
        ([row(baseline=True)], 1),
        ([dict(row(), extra=1)], 1),
    ],
)
def test_invalid_panels(rows, repeats):
    with pytest.raises(ValueError):
        compare(rows, repeats=repeats)


@pytest.mark.parametrize(
    "kwargs",
    [dict(fraction=-1), dict(fraction=1.1), dict(radius=-1), dict(min_gain=math.inf)],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        compare([row()], repeats=1, **kwargs)


def test_threshold_equality_and_real_shortfall():
    # 0.3 - 0.2 falls short in binary. Preserve the caller's decimal boundary.
    def fraction(x):
        return compare([row(baseline=x, small=0.2, full=0.2)], repeats=1)["all"][
            "retained_fraction"
        ]

    assert fraction(0.3) == pytest.approx(1)
    assert fraction(math.nextafter(0.3, 0.0)) is None
    assert fraction(math.nextafter(0.3, 1.0)) == pytest.approx(1)


def test_overflow_and_unreported_ratio():
    rows = [row(replicate=i, baseline=1e308, small=1e308, full=1e308) for i in (0, 1)]
    assert compare(rows, repeats=2)["all"]["distance"]["full"] == 1e308
    with pytest.raises(ValueError, match="fraction"):
        compare([row(baseline=1e-307, small=1e308, full=0)], repeats=1, min_gain=0)
