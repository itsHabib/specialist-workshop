"""Synthetic whole-case outcomes for budgeted questions."""

import json

import pytest

from workshop.question_budget import QuestionCase, evaluate_question_budget


def first(visible, available, revealed):
    return available[0]


def test_joint_evidence_needs_two_questions_but_selector_wastes_one():
    case = QuestionCase("x", {}, {"c": True, "a": False, "b": False})
    seen = []

    def replay(visible, answers):
        seen.append(tuple(answers))
        return answers.get("b") is False and answers.get("c") is True

    result = evaluate_question_budget(iter([case]), replay, first, max_questions=2, max_replays=7)
    assert seen == [(), ("a",), ("b",), ("c",), ("a", "b"), ("a", "c"), ("b", "c")]
    assert result["replays"] == 7
    assert result["minimum_histogram"] == {"0": 0, "1": 0, "2": 1}
    assert result["unresolved"] == result["censored"] == 0
    assert result["by_budget"][2] == {
        "budget": 2,
        "hindsight": dict(wins=1, losses=0, unknown=0, gains=1),
        "selector": dict(wins=0, losses=1, unknown=0, gains=0, regressions=0, asks=2, unanswered=0),
    }
    assert json.loads(json.dumps(result)) == result


def test_prefix_scores_keep_losses_and_gains_even_when_total_wins_tie():
    cases = [QuestionCase(str(i), {"initial": i}, {"b": False, "a": True}) for i in (True, False)]

    def replay(visible, answers):
        return visible["initial"] != (len(answers) == 1)

    result = evaluate_question_budget(cases, replay, first)
    assert result["minimum_histogram"] == {"0": 1, "1": 1, "2": 0, "3": 0}
    rows = result["by_budget"]
    assert [row["hindsight"]["wins"] for row in rows] == [1, 2, 2, 2]
    assert [row["selector"]["asks"] for row in rows] == [0, 2, 4, 4]
    assert rows[1]["selector"] == dict(wins=1, losses=1, unknown=0, gains=1,
                                      regressions=1, asks=2, unanswered=0)
    assert rows[2]["selector"]["wins"] == 1
    assert rows[2]["selector"]["gains"] == rows[2]["selector"]["regressions"] == 0
    assert rows[3]["selector"] == rows[2]["selector"]


def test_only_prior_answers_reach_selector_and_callbacks_cannot_mutate_later_inputs():
    visible = {"data": [{"signal": 0}]}
    cases = [QuestionCase("hidden1", visible, {"c": True, "b": None, "a": False}),
             QuestionCase("hidden2", visible, {"b": None, "a": False, "c": False})]
    choices = []
    grades = []

    def select(public, available, history):
        assert not grades
        assert public == {"data": [{"signal": 0}]}
        choices.append((available, history.copy()))
        public["data"][0].clear()
        history.clear()
        return "b" if "b" in available else available[-1]

    def replay(public, evidence):
        assert public == {"data": [{"signal": 0}]}
        public.clear()
        grades.append(evidence.copy())
        evidence.clear()
        return grades[-1].get("c") is True

    result = evaluate_question_budget(cases, replay, select, max_replays=8)
    assert visible == {"data": [{"signal": 0}]}
    assert choices == [
        (("a", "b", "c"), {}), (("a", "c"), {"b": None}), (("a",), {"b": None, "c": True}),
        (("a", "b", "c"), {}), (("a", "c"), {"b": None}), (("a",), {"b": None, "c": False}),
    ]
    assert grades == [{}, {"a": False}, {"c": True}, {"a": False, "c": True},
                      {}, {"a": False}, {"c": False}, {"a": False, "c": False}]
    assert result["replays"] == 8
    assert result["censored"] == 1
    scores = [row["selector"] for row in result["by_budget"]]
    assert [(s["wins"], s["asks"], s["unanswered"]) for s in scores] == [
        (0, 0, 0), (0, 2, 2), (1, 4, 2), (1, 6, 2),
    ]


def test_selector_can_branch_on_an_answer_and_stop_without_a_grade():
    cases = [QuestionCase(str(bit), {}, {"a": True, "b": False, "c": bit})
             for bit in (True, False)]

    def select(visible, available, history):
        if not history:
            return "c"
        return "a" if history["c"] and "a" in available else None

    def replay(visible, answers):
        return answers.get("c") is False or answers == {"a": True, "c": True}

    result = evaluate_question_budget(cases, replay, select)
    assert [(row["selector"]["wins"], row["selector"]["asks"])
            for row in result["by_budget"]] == [(0, 0), (1, 2), (2, 3), (2, 3)]


def test_unknown_at_smaller_size_blocks_minimum_but_equal_size_does_not():
    tables = [
        [None, True, True, True],
        [False, None, False, True],
        [False, None, True, False],
        [False, False, False, None],
        [False, False, False, False],
    ]
    cases = [QuestionCase(str(i), {"index": i}, {"a": True, "b": False}) for i in range(len(tables))]

    def replay(visible, answers):
        return tables[visible["index"]][("a" in answers) + 2 * ("b" in answers)]

    result = evaluate_question_budget(cases, replay, first, max_questions=2)
    assert result["minimum_histogram"] == {"0": 0, "1": 1, "2": 0}
    assert result["unresolved"] == 3
    assert result["censored"] == 1
    baseline, one, two = result["by_budget"]
    assert baseline["hindsight"] == dict(wins=0, losses=4, unknown=1, gains=0)
    assert one["hindsight"] == dict(wins=2, losses=2, unknown=1, gains=1)
    assert one["selector"]["unknown"] == 2
    assert two["hindsight"] == dict(wins=3, losses=1, unknown=1, gains=2)
    assert two["selector"] == dict(wins=2, losses=2, unknown=1, gains=1,
                                   regressions=0, asks=10, unanswered=0)


def test_limit_and_early_stop_preserve_observed_prefix():
    cases = [QuestionCase("x", {}, {"a": True, "b": True}), QuestionCase("y", {}, {})]

    def select(visible, available, history):
        return None if history else "a"

    def replay(visible, answers):
        return len(answers) == 2

    zero = evaluate_question_budget(cases, replay, select, max_questions=0)
    assert zero["replays"] == zero["censored"] == 2
    assert zero["by_budget"][0]["selector"]["asks"] == 0
    later = evaluate_question_budget(cases, replay, select)
    assert later["censored"] == 1
    assert later["by_budget"][3]["selector"]["asks"] == 1
    assert later["by_budget"][3]["selector"]["wins"] == 0


def test_replay_cap_covers_all_cases_before_any_callback():
    cases = [QuestionCase(str(i), {}, {"a": True, "b": False}) for i in range(2)]

    def unexpected(*args):
        pytest.fail("callback ran before validating the entire evaluation")

    with pytest.raises(ValueError, match="max_replays"):
        evaluate_question_budget(cases, unexpected, unexpected, max_replays=7)


@pytest.mark.parametrize("cases", [
    [], [QuestionCase("", {}, {})], [QuestionCase("x", {}, {})] * 2,
    [QuestionCase("x", [], {})], [QuestionCase("x", {"v": float("nan")}, {})],
    [QuestionCase("x", {}, [])], [QuestionCase("x", {}, {" ": False})],
    [QuestionCase("x", {}, {"a": 0})], [QuestionCase("x", {}, {1: True})],
])
def test_invalid_case(cases):
    with pytest.raises(ValueError):
        evaluate_question_budget(cases, lambda *_: True, first)


def test_invalid_options_and_callback_results():
    cases = [QuestionCase("x", {}, {"a": True, "b": True})]
    for options in ({"max_questions": -1}, {"max_questions": True}, {"max_replays": 1.0}):
        with pytest.raises(ValueError):
            evaluate_question_budget(cases, lambda *_: True, first, **options)
    with pytest.raises(ValueError, match="select"):
        evaluate_question_budget(cases, lambda *_: True, lambda *_: "a")
    with pytest.raises(ValueError, match="replay"):
        evaluate_question_budget(cases, lambda *_: 1, first)
