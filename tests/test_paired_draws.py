import json

import numpy as np
import pytest

from workshop.paired_draws import couple


def test_only_draws_of_the_removed_row_change():
    before = np.full(8, 0.125)
    after = before.copy()
    after[0], after[-1] = 0, 0.25
    uniforms = np.random.default_rng(31).random(4096)
    original = np.searchsorted(before.cumsum(), uniforms, side="right")
    replay = np.searchsorted(after.cumsum(), uniforms, side="right")
    result, stats = couple(before, after, original, seed=12)
    assert np.count_nonzero(replay != original) == np.count_nonzero(original != 7)
    np.testing.assert_array_equal(result, np.where(original == 0, 7, original))
    assert json.loads(json.dumps(stats)) == {
        "draws": 4096,
        "changed": int(np.count_nonzero(original == 0)),
        "total_variation": 0.125,
    }


def test_both_marginal_and_maximal_agreement():
    before = np.array([0.4, 0.3, 0.2, 0.1, 0.0])
    after = np.array([0.1, 0.4, 0.2, 0.0, 0.3])
    draws = np.random.default_rng(17).choice(5, size=460800, p=before)
    original = draws.copy()
    result, stats = couple(before, after, draws, seed=23)
    np.testing.assert_array_equal(draws, original)
    np.testing.assert_array_equal(result, couple(before, after, draws, seed=23)[0])
    same = result == draws
    assert np.all(before[draws[~same]] > after[draws[~same]])
    assert np.all(after[result[~same]] > before[result[~same]])
    assert stats["changed"] == np.count_nonzero(~same)
    assert stats["total_variation"] == pytest.approx(0.4)
    np.testing.assert_allclose(np.bincount(result) / draws.size, after, atol=0.004)
    matches = np.bincount(draws[same], minlength=5)
    np.testing.assert_allclose(matches / draws.size, np.minimum(before, after), atol=0.004)


def test_roundoff_empty_and_disjoint():
    p = np.array([0.0, 1.0 - 2e-8])
    q = np.array([1.0, 0.0])
    draws = np.ones(7, dtype=np.uint8)
    same, stats = couple(p, p, draws, seed=0)
    np.testing.assert_array_equal(same, draws)
    assert not np.shares_memory(same, draws)
    assert stats["changed"] == stats["total_variation"] == 0
    result, stats = couple(p, q, draws, seed=0)
    assert not result.any()
    assert stats == {"draws": 7, "changed": 7, "total_variation": 1.0}
    empty, stats = couple(p, q, draws[:0], seed=0)
    assert empty.size == stats["changed"] == 0


P = np.array([1.0, 0.0])


@pytest.mark.parametrize("bad", [
    [0.0, 0.0], [0.8, 0.1], [-0.1, 1.1], [np.inf, 0.0], [np.nan, 0.0],
    [1, 0], [1.0], [[1.0, 0.0]], [],
])
def test_invalid_weights(bad):
    with pytest.raises(ValueError):
        couple(P, np.array(bad), np.array([0]), seed=1)


@pytest.mark.parametrize("bad", [[-1], [2], [1], [[0]], [0.0], [True]])
def test_invalid_draws(bad):
    with pytest.raises(ValueError):
        couple(P, P, np.array(bad), seed=1)


@pytest.mark.parametrize("bad", [-1, True, 1.0, np.int64(4)])
def test_invalid_seed(bad):
    with pytest.raises(ValueError):
        couple(P, P, np.array([0]), seed=bad)
