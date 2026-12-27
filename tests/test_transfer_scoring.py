"""Synthetic inputs exercise the scorer without running any model."""

import json

import pytest

from experiments.transfer_lab.scoring import score


@pytest.fixture
def exam():
    tasks = [
        {"id": str(i), "problem": f"Check {i}", "examples": [],
         "cases": [{"input": 1, "expected": {"x": [True]}, "baseline": {"x": [1]}},
                   {"input": 2, "expected": "target", "baseline": "target"}]}
        for i in range(20)
    ]
    submissions = {
        arm: {"model": "large" if arm == "strong" else "mini", "budget": 2,
              "answers": {str(i): [{"x": [True]}, "target" if i in solved else None]
                          for i in range(20)}}
        for arm, solved in {"small": range(4), "current": range(2, 6),
                            "coached": range(1, 12), "strong": range(14)}.items()
    }
    return tasks, submissions


def test_exact_paired_report(exam):
    result = score(*exam)
    assert "target" not in json.dumps(result, allow_nan=False)
    assert result["arms"]["baseline"]["solved"] == 0
    assert result["arms"]["baseline"]["failures"]["1"] == [0]
    assert result["arms"]["coached"]["solved"] == 11
    assert result["arms"]["coached"]["accuracy"] == 0.55
    assert result["arms"]["coached"]["missed_cases"]["1"] == 0
    assert result["arms"]["coached"]["missed_cases"]["0"] == 1
    assert result["paired"]["current_vs_small"] == {
        "wins": 2, "losses": 2, "ties": 16, "won": ["4", "5"], "lost": ["0", "1"]}
    assert result["paired"]["coached_vs_small"]["wins"] == 8
    assert result["paired"]["coached_vs_small"]["losses"] == 1
    assert result["paired"]["coached_vs_current"]["wins"] == 7
    assert result["frontier_gap"] == 10
    assert result["gap_closure"] == result["goal"] == 0.7
    assert result["goal_met"] is True


@pytest.mark.parametrize("strong,coached,ratio,met", [
    (4, 11, None, None), (3, 11, None, None), (14, 10, 0.6, False),
    (14, 3, -0.1, False), (5, 6, 2.0, True),
])
def test_gap_is_unclipped_and_requires_positive_denominator(exam, strong, coached, ratio, met):
    tasks, submissions = exam
    for arm, count in (("strong", strong), ("coached", coached)):
        for i, values in enumerate(submissions[arm]["answers"].values()):
            values[1] = "target" if i < count else None
    result = score(tasks, submissions)
    assert result["gap_closure"] == ratio
    assert result["goal_met"] is met


@pytest.mark.parametrize("field,value", [
    ("model", ""), ("model", "other"), ("budget", True), ("budget", 1),
    ("budget", 2.0), ("budget", "2"), ("budget", -1), ("budget", 0),
])
def test_unpaired_metadata(exam, field, value):
    tasks, submissions = exam
    submissions["current"][field] = value
    with pytest.raises(ValueError):
        score(tasks, submissions)


@pytest.mark.parametrize("change", [
    lambda t, s: t.pop(),
    lambda t, s: t.append(t[0]),
    lambda t, s: t[1].update(id="0"),
    lambda t, s: t[1].update(cases=[]),
    lambda t, s: t[1]["cases"][0].pop("baseline"),
    lambda t, s: t[1]["cases"][0].update(input=2),
    lambda t, s: t[1]["cases"][0].update(expected=float("inf")),
    lambda t, s: s.pop("current"),
    lambda t, s: s.update(other=s["small"]),
    lambda t, s: s["strong"].update(model="mini"),
    lambda t, s: s["strong"].update(budget=3),
    lambda t, s: s["coached"]["answers"].pop("1"),
    lambda t, s: s["coached"]["answers"].update(extra=[]),
    lambda t, s: s["coached"]["answers"]["1"].append(None),
    lambda t, s: s["coached"]["answers"]["1"].pop(),
    lambda t, s: s["small"].update(answers=None),
])
def test_invalid_panel_never_scores(exam, change):
    change(*exam)
    with pytest.raises(ValueError):
        score(*exam)


@pytest.mark.parametrize("value", [{"x": [float("nan")]}, {1: True}, (True,), object()])
def test_reject_non_json_predictions(exam, value):
    exam[1]["current"]["answers"]["2"][0] = value
    with pytest.raises(ValueError):
        score(*exam)


def test_types_must_match_even_in_nested_predictions(exam):
    exam[1]["current"]["answers"]["2"] = [{"x": [1]}, 0]
    assert score(*exam)["arms"]["current"]["failures"]["2"] == [0, 1]
