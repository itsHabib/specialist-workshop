"""Verify the filter bounds against all deterministic choices on small inputs."""

from itertools import combinations_with_replacement, product

import pytest

from workshop import bound_filter_rejections


def test_an_extra_observation_can_change_what_is_possible():
    coarse = {"a": (3, 9), "b": (3, 9)}
    refined = {"a0": (0, 8), "a1": (3, 1), "b": (3, 9)}
    before = bound_filter_rejections(coarse, max_positive_loss=3)
    after = bound_filter_rejections(refined, max_positive_loss=3)
    assert before.upper == 9
    assert before.verdict(12) == "impossible"
    assert after.lower == 17
    assert after.verdict(12) == "attainable_in_sample"


def test_fractional_success_is_inconclusive():
    result = bound_filter_rejections({"a": (3, 5), "b": (4, 6)}, max_positive_loss=5)
    assert (result.lower, result.upper) == (5, 8)
    assert result.verdict(7) == "unresolved"


def test_bounds_contain_the_exhaustive_optimum():
    pairs = [(p, n) for p, n in product(range(3), repeat=2) if p + n]
    for counts in combinations_with_replacement(pairs, 4):
        subsets = [
            (sum(p for (p, _), take in zip(counts, mask) if take),
             sum(n for (_, n), take in zip(counts, mask) if take))
            for mask in product((False, True), repeat=len(counts))
        ]
        for budget in range(sum(p for p, _ in counts) + 1):
            report = bound_filter_rejections(dict(enumerate(counts)), max_positive_loss=budget)
            attainable = {gain for cost, gain in subsets if cost <= budget}
            assert report.lower in attainable
            assert report.lower <= max(attainable) <= report.upper <= sum(n for _, n in counts)


def test_large_counts_keep_exact_ratio_order():
    n = 10**22
    report = bound_filter_rejections({"a": (n, n), "b": (n, n + 1)}, max_positive_loss=n)
    assert report.lower == report.upper == n + 1


@pytest.mark.parametrize("bad", [-1, 1.0, True, None])
def test_bad_counts_fail_closed(bad):
    with pytest.raises(ValueError):
        bound_filter_rejections({"a": (bad, 1)}, max_positive_loss=0)
    with pytest.raises(ValueError):
        bound_filter_rejections({"a": (1, 1)}, max_positive_loss=bad)


@pytest.mark.parametrize("groups", [{}, {"a": (0, 0)}, {"a": (1,)}])
def test_empty_or_incomplete_inputs_are_rejected(groups):
    with pytest.raises(ValueError):
        bound_filter_rejections(groups, max_positive_loss=0)
