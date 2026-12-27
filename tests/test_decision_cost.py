import math
import pytest
from workshop.decision_cost import compare


def test_tradeoff_and_ties():
    rows = [[1, .9, .49], [0, .9, .1]]
    result = compare(rows, (0, .1, .49, .5, .9, 1, .495))
    assert result["candidate_brier"] < result["baseline_brier"]
    point = result["points"][3]
    assert (point["fixed"], point["broken"]) == (1, 1)
    assert result["points"][-1]["candidate_cost"] > result["points"][-1]["baseline_cost"]
    assert result["gross_help"] > 0 and result["gross_harm"] > 0
    assert result["integrated_gain"] == pytest.approx(result["baseline_brier"] - result["candidate_brier"])
    assert result["gross_help"] - result["gross_harm"] == result["integrated_gain"]
    assert result["points"][4]["baseline_cost"] == pytest.approx(.45)


def test_random_panels_integration_matches_brier():
    import random
    rng = random.Random(29)
    for _ in range(100):
        rows = [[rng.randrange(2), rng.choice([0, 1, rng.random()]), rng.choice([0, 1, rng.random()])] for _ in range(20)]
        result = compare(rows)
        assert result["integrated_gain"] == pytest.approx(result["baseline_brier"] - result["candidate_brier"], abs=1e-15)
        for p in result["pieces"]:
            t = (p["start"] + p["end"]) / 2
            gain = compare(rows, [t])["points"][0]["gain"]
            assert gain == pytest.approx((p["gain_start"] + p["gain_end"]) / 2, abs=1e-15)


def test_crossing_inside_piece():
    result = compare([[0, .2, .8], [1, .2, .8]], [])
    assert any(p["end"] == .5 and p["favors"] == "candidate" for p in result["pieces"])
    assert any(p["start"] == .5 and p["favors"] == "baseline" for p in result["pieces"])


@pytest.mark.parametrize("rows,thresholds", [([], [.5]), ([[True,.5,.5]], [.5]), ([[1,True,.5]], [.5]), ([[1,math.nan,.5]], [.5]), ([[1,.5,math.inf]], [.5]), ([[1,-.1,.5]], [.5]), ([[1,.5,.5]], [True]), ([[1,.5,.5]], [1.1]), ([(1,.5,.5)], [.5]), ([[1,.5,.5]], None)])
def test_invalid(rows, thresholds):
    with pytest.raises(ValueError):
        compare(rows, thresholds)


def test_boundaries_and_identical_models():
    result = compare([[0,0,0], [1,1,1]], [0,1])
    assert result["points"][0]["baseline_cost"] == 0
    assert result["points"][1]["baseline_cost"] == 0
    assert result["gross_help"] == result["gross_harm"] == 0
