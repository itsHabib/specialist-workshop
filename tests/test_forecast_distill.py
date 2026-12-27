"""Regression checks for the early-only transfer example."""

from dataclasses import replace

import pytest

from workshop import forecast_distill as demo


def test_reserved_future_cannot_change_students_or_early_scores():
    groups = demo.generate()
    original = demo.train(groups)
    group = groups[str(demo.START_TEST)]
    before = {name: [demo.predict(weights, p.early) for p in group.values()]
              for name, weights in original[1].items()}
    for t in range(demo.START_TEST, demo.GROUPS):
        batch = groups[str(t)]
        for i, point in batch.items():
            batch[i] = replace(point, later=-point.later, finish=1 - point.finish)
    after = demo.train(groups)
    assert original == after
    for name, weights in after[1].items():
        assert before[name] == [demo.predict(weights, p.early) for p in group.values()]


def test_table_uses_only_warmup_and_rotation_moves_every_group():
    history = {"0": {"0": demo.Point((1,), 1, 0)}}
    practice = {"1": {"0": demo.Point((-1,), 1, 1)},
                "2": {"0": demo.Point((1,), -1, 1)}}
    table, scores, declaration = demo.teach(history, practice)
    assert table == {1: 1 / 3, -1: 0.5}
    assert declaration["fitted"] == ["0"]
    assert scores == {"1": {"0": 1 / 3}, "2": {"0": 0.5}}
    assert demo.rotate(scores) == {"1": scores["2"], "2": scores["1"]}


def test_missing_item_fails_closed():
    groups = demo.generate()
    del groups[str(demo.WARMUP)]["0"]
    with pytest.raises(ValueError, match="inventory"):
        demo.train(groups)


def test_matched_replay_keeps_paired_losses_and_applies_both_cutoffs():
    report = demo.run()
    assert report["history"]["student_items"] == 256
    assert report["updates_per_continuation"] == 3072
    assert report["changed_weights"] == {"hard": 13, "soft": 13, "rotated": 13}
    assert report["stable"]["by_group"]["late"] == report["reversed"]["by_group"]["late"]
    for world in ("stable", "reversed"):
        result = report[world]
        soft = result["by_group"]["soft"]
        assert len(soft) == 24
        passed = True
        for control in ("hard", "rotated"):
            other = result["by_group"][control]
            differences = [b - a for a, b in zip(soft, other, strict=True)]
            wins = sum(delta > 0 for delta in differences)
            assert wins == result["soft_group_wins"][control]
            passed &= wins >= 16 and sum(differences) / len(soft) >= 0.005
        assert passed == result["transfer"]
