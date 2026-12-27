"""Small, hand-computable panels of frozen 2-D ellipses."""

import json
from math import inf, nan, nextafter, pi

import pytest

from workshop.forecast_regions import calibrate, evaluate


def panel(distances, group="g"):
    shapes, labels = [], []
    for i, x in enumerate(distances):
        shapes.append(dict(group=group, play="p", case=str(i), center=[0, 0], lower=[1, 0, 1]))
        labels.append(dict(group=group, case=str(i), outcome=[x, 0], protected=True))
    return shapes, labels


def test_one_based_pooled_rank_without_interpolation_or_clipping():
    shapes, labels = panel([4, 1, 2, 1])
    shapes[-1]["group"] = labels[-1]["group"] = "h"
    assert calibrate(shapes, labels[::-1], coverage=0.5) == 2
    assert calibrate(shapes, labels, coverage=0.8) == 4
    with pytest.raises(ValueError, match="unattainable"):
        calibrate(shapes, labels, coverage=0.81)
    with pytest.raises(ValueError, match="unattainable"):
        calibrate([], [], coverage=0.8)
    with pytest.raises(ValueError, match="zero scale"):
        calibrate(*panel([0, 0, 1]), coverage=0.5)
    assert calibrate(*panel(range(1, 100)), coverage=0.14) == 14
    assert calibrate(*panel(range(1, 6)), coverage=5 / 6) == 5
    with pytest.raises(ValueError, match="unattainable"):
        calibrate(*panel(range(1, 6)), coverage=nextafter(5 / 6, inf))


def test_tilted_ellipse_includes_its_boundary():
    shapes, labels = panel([0])
    shapes[0].update(center=[10, -2], lower=[2, -1, 3])
    labels[0]["outcome"] = [16, 7]  # center + L @ [3,4]
    scale = calibrate(shapes, labels, coverage=0.5)
    assert scale == 5
    shapes[0]["group"] = labels[0]["group"] = "held"
    score = evaluate(shapes, labels, scale=scale)["all"]
    assert score["covered"] == 1
    assert score["pooled"] == pytest.approx(dict(coverage=1, area=150 * pi))
    assert evaluate(shapes, labels, scale=nextafter(scale, 0))["all"]["missed"] == 1


def test_case_play_and_group_weights_are_recomputed_within_slices():
    shapes, labels = panel([1, 2, 2, 6])
    labels[1]["protected"] = labels[2]["protected"] = False
    shapes[-1].update(play="q", lower=[5, 0, 1])
    extra, targets = panel([2], group="h")  # reuse local case 0 and play p
    extra[0]["lower"] = [3, 0, 1]
    result = evaluate(shapes + extra, targets + labels[::-1], scale=1)
    total = result["all"]
    assert total["status"] == "observed"
    assert (total["cases"], total["plays"], total["groups"]) == (5, 3, 2)
    assert (total["missed"], total["missed_plays"], total["missed_groups"]) == (3, 2, 1)
    assert total["pooled"] == pytest.approx(dict(coverage=2 / 5, area=11 * pi / 5))
    assert total["grouped"] == pytest.approx(dict(coverage=7 / 12, area=3 * pi))
    protected = result["protected"]
    assert protected["pooled"] == pytest.approx(dict(coverage=2 / 3, area=3 * pi))
    assert protected["grouped"] == pytest.approx(dict(coverage=3 / 4, area=3 * pi))
    assert result["other"]["missed"] == 2
    assert result["other"]["grouped"]["coverage"] == 0
    json.dumps(result, allow_nan=False)


def test_empty_data_is_distinct_from_no_hits():
    report = evaluate(*panel([2]), scale=1)
    assert report["protected"]["pooled"]["coverage"] == 0
    empty = report["other"]
    assert empty["status"] == "no_data"
    assert empty["cases"] == empty["groups"] == empty["missed"] == 0
    assert empty["pooled"] == empty["grouped"] == dict(coverage=None, area=None)
    assert evaluate([], [], scale=1)["all"] == empty


def test_equal_overall_coverage_can_hide_a_protected_miss():
    shapes, labels = panel([0, 1, -1, 0, 2.5])
    labels[0]["outcome"] = [0, 1]
    for label in labels[1:]:
        label["protected"] = False
    circle = evaluate(shapes, labels, scale=2)
    narrow = evaluate([dict(s, lower=[3, 0, 0.5]) for s in shapes], labels, scale=1)
    assert circle["all"]["grouped"]["coverage"] == narrow["all"]["grouped"]["coverage"] == 0.8
    assert narrow["all"]["grouped"]["area"] < circle["all"]["grouped"]["area"]
    assert circle["protected"]["missed"] == 0
    assert narrow["protected"]["missed"] == 1


def test_strict_one_to_one_join():
    shapes, labels = panel([1])
    for x, y in [
        (shapes + [dict(shapes[0], play="q")], labels),
        (shapes, labels * 2), (shapes, []), ([], labels),
        (shapes, [dict(labels[0], group="h")]), (None, labels),
    ]:
        with pytest.raises(ValueError):
            evaluate(x, y, scale=1)


@pytest.mark.parametrize("side,change", [
    (0, dict(outcome=[0, 1])), (0, dict(protected=False)), (1, dict(excluded=None)),
    (0, dict(play=" ")), (0, dict(case=" 0")), (1, dict(group=0)),
    (0, dict(lower=[0, 1, 1])), (0, dict(lower=[1, 0, -1])),
    (0, dict(lower=[1, nan, 1])), (0, dict(lower=[1, 1])),
    (0, dict(center=[True, 0])), (0, dict(center=[10 ** 400, 0])),
    (1, dict(protected=1)), (1, dict(outcome=None)), (1, dict(outcome=[0, inf])),
    (0, dict(lower=[1e-320, 0, 1])),
])
def test_both_phases_reject_bad_rows(side, change):
    data = panel([1])
    data[side][0].update(change)
    with pytest.raises(ValueError):
        calibrate(*data, coverage=0.5)
    with pytest.raises(ValueError):
        evaluate(*data, scale=1)


@pytest.mark.parametrize("value", [True, "1", 0, -1, nan, inf, 1e300, 1e-300])
def test_invalid_or_unrepresentable_scales(value):
    with pytest.raises(ValueError):
        evaluate(*panel([1]), scale=value)


@pytest.mark.parametrize("value", [False, "0.5", 0, 1, -0.5, 1.1, nan, inf])
def test_invalid_targets(value):
    with pytest.raises(ValueError):
        calibrate(*panel([1]), coverage=value)
