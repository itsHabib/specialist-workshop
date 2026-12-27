import math

import pytest

from workshop.path_score import score


def test_single_and_weighted_time():
    result = score([[(3, 4), (0, 0)]], [(0, 0), (0, 0)], times=[1, 3])
    assert result == {"energy": 2.5, "nearest": 2.5, "pull": 2.5, "spread": 0.0}


def test_independent_draws_and_mass():
    result = score([[(0, 0)], [(4, 0)]], [(1, 0)], mass=[3, 1])
    assert result == {"energy": 0.75, "nearest": 1.0, "pull": 1.5, "spread": 0.75}


def test_permutation_scaling_zero_and_duplicates():
    actual = [(1, 2), (3, 4)]
    a, b = [(0, 1), (2, 3)], [(4, 5), (6, 7)]
    one = score([a, b], actual, times=[1, 2], mass=[2, 3])
    two = score([b, a, a, actual], actual, times=[10, 20], mass=[30, 10, 10, 0])
    assert two == pytest.approx(one)


def test_billionth_arithmetic():
    result = score([[(0, 0)], [(2e-9, 0)]], [(1e-9, 0)])
    assert result["energy"] == pytest.approx(0.5e-9, rel=1e-12)
    assert result["spread"] == pytest.approx(0.5e-9, rel=1e-12)


def test_lucky_path_reverses_nearest_but_not_energy():
    actual = [(0, 0)]
    steady = score([[(1, 0)]], actual)
    risky = score([[(100, 0)], [(0, 0)]], actual)
    assert risky["nearest"] < steady["nearest"]
    assert risky["energy"] > steady["energy"]
    assert risky["energy"] == 25


@pytest.mark.parametrize("paths,actual,kwargs", [
    ([], [(0, 0)], {}), ([[(0, 0)]], [], {}),
    ([[(0, 0), (1, 1)]], [(0, 0)], {}),
    ([[(0, 0, 0)]], [(0, 0)], {}),
    ([(0, 0)], [(0, 0)], {}),
    ([[(0, 0)]], [(0, 0)], {"times": [1, 2]}),
    ([[(0, 0)]], [(0, 0)], {"mass": [1, 2]}),
    ([[(0, 0)]], [(0, 0)], {"mass": [0]}),
    ([[(0, 0)]], [(0, 0)], {"mass": [-1]}),
    ([[(0, 0)]], [(0, 0)], {"times": [0]}),
    ([[(0, 0)]], [(0, 0)], {"times": [math.inf]}),
    ([[(math.nan, 0)]], [(0, 0)], {}),
    ([[(True, 0)]], [(0, 0)], {}),
    ([[(0, 0)]], [(0, 0)], {"mass": "1"}),
])
def test_rejects_invalid_inputs(paths, actual, kwargs):
    with pytest.raises(ValueError):
        score(paths, actual, **kwargs)

@pytest.mark.parametrize("field", ["mass", "times"])
def test_positive_weights_survive_normalization(field):
    track = [(0, 0), (1, 1)]
    with pytest.raises(ValueError, match="positive support"):
        score([track, track], track, **{field: [5e-324, 1e308]})


def test_same_finish_different_trip():
    detour = [(0, 4), (2, 0)]
    actual = [(0, 0), (2, 0)]
    assert score([detour], actual, times=[1, 3])["energy"] == 2
    assert score([[detour[-1]]], [actual[-1]])["energy"] == 0
