"""Information retained during a sequence of visible transformations."""

import json
from itertools import product

import pytest

from workshop import SharedPlanCase, audit_information_loss


def entry(name, state, **options):
    return SharedPlanCase(name, state, options)


def erase(_):
    return {}


def test_trace_distinguishes_a_harmless_merge_from_a_later_loss():
    rows = [
        SharedPlanCase(f"row{i}", {"history": list(seq)}, {"a": seq[-1] == "a", "b": seq[-1] == "b"},
                       {"who": seq[-1]})
        for i, seq in enumerate(["aba", "baa", "aab"])
    ]
    report = audit_information_loss(
        rows,
        stages={"remember_last": lambda s: {"who": s["history"][-1]}, "forget": erase},
        facts={"first": lambda s: s["history"][0], "last": lambda s: s["history"][-1]},
    )
    assert report["first_merge"] == "remember_last"
    assert report["first_verified_loss"] == "forget"
    assert report["trace"][1]["merges"][0]["status"] == "shared"
    assert report["trace"][2]["merges"][0]["rows"] == [0, 1, 2]
    assert report["trace"][2]["merges"][0]["lost_at_least"] == 1
    assert report["before"]["verified_zero_ask"] == 2
    assert report["minimum_facts"] == ["last"]
    assert report["after"]["verified_zero_ask"] == 3
    assert report["worst_case_questions_saved"] == 1
    assert "row0" not in json.dumps(report, allow_nan=False)


def test_common_alternative_and_unknown_evidence_are_different():
    for verdict, status in [(True, "shared"), (None, "unknown"), (False, "loss")]:
        rows = [entry("one", {"x": 0}, a=True, b=False, common=True),
                entry("two", {"x": 1}, a=False, b=True, common=verdict)]
        report = audit_information_loss(rows, stages={"hide": erase}, facts={"x": lambda s: s["x"]})
        assert report["trace"][-1]["merges"][0]["status"] == status
        assert report["first_verified_loss"] == ("hide" if verdict is False else None)
        assert report["minimum_facts"] == ([] if verdict is True else ["x"])
        assert report["worst_case_questions_saved"] == (0 if verdict is True else None)


def test_all_pairs_overlap_but_the_entire_group_needs_a_distinction():
    cases = [entry(k, {"k": k}, **{p: k != p for p in "abc"}) for k in "abc"]
    r = audit_information_loss(cases, stages={"drop": erase}, facts={"is_a": lambda s: s["k"] == "a"})
    assert r["first_verified_loss"] == "drop"
    assert r["minimum_facts"] == ["is_a"]
    assert r["before"]["verified_zero_ask"] == 2
    assert r["after"]["verified_zero_ask"] == 3
    assert r["worst_case_questions_saved"] is None  # there was no question menu


def test_exact_joint_search_and_worst_case_question_budget():
    cases = [
        SharedPlanCase(str(i), {"left": a, "right": b},
                       {"even": a == b, "odd": a != b}, {"a": a, "b": b})
        for i, (a, b) in enumerate(product((0, 1), repeat=2))
    ]
    facts = {"right": lambda s: s["right"], "left": lambda s: s["left"]}
    r = audit_information_loss(cases, stages={"drop": erase}, facts=facts)
    assert r["minimum_facts"] == ["left", "right"]
    assert r["worst_case_questions_saved"] == 2
    assert r["subsets_tested"] == 3
    limited = audit_information_loss(cases, stages={"drop": erase}, facts=facts, max_questions=1)
    assert limited["worst_case_questions_saved"] is None
    with pytest.raises(ValueError, match="max_subsets"):
        audit_information_loss(cases, stages={"drop": erase}, facts=facts, max_subsets=2)


def test_unrelated_unknowns_do_not_hide_a_local_loss():
    cases = [
        entry("1", {"x": 1}, a=True, b=False),
        entry("2", {"x": 2}, a=False, b=True),
        entry("3", {"x": 3}, a=None, b=None),
    ]
    report = audit_information_loss(cases, stages={"project": lambda s: {"other": s["x"] == 3}})
    assert report["trace"][-1]["possible_zero_ask"] == report["trace"][0]["verified_zero_ask"]
    assert report["first_verified_loss"] == "project"
    assert report["minimum_facts"] is None
    assert report["after"] is None


def test_unverified_alternative_cannot_prove_a_question_was_saved():
    rows = [
        SharedPlanCase("first", {"x": 0}, {"a": True, "b": False}, {"q": 0}),
        SharedPlanCase("second", {"x": 1}, {"a": None, "b": True}, {"q": 1}),
    ]
    report = audit_information_loss(rows, stages={"hide": erase}, facts={"x": lambda s: s["x"]})
    assert report["before"]["questions_verified"] == 1
    assert report["before"]["questions_optimistic"] == 0
    assert report["after"]["questions_verified"] == 0
    assert report["worst_case_questions_saved"] is None


def test_unavailable_options_and_identical_inputs_remain_distinct_from_a_new_merge():
    cases = [
        entry("a", {"x": 1}, one=True, two=False),
        entry("b", {"x": 1}, one=False, two=True),
        entry("c", {"x": 2}, other=True),
        SharedPlanCase("d", {"x": 3}, {"one": True, "two": False}, {"q": True}),
    ]
    report = audit_information_loss(cases, stages={"hide": erase})
    assert report["first_merge"] is None
    assert report["trace"][-1]["groups"] == 3
    assert report["before"]["verified_zero_ask"] == 3
    assert report["minimum_facts"] == []
    assert report["worst_case_questions_saved"] is None


def test_initial_inputs_are_isolated_and_boolean_is_distinct_from_number():
    rows = [entry("a", {"state": [True]}, a=True, b=False), entry("b", {"state": [1]}, a=False, b=True)]

    def consume(state):
        assert set(state) == {"state"}
        state["state"].pop()
        return state

    report = audit_information_loss(
        iter(rows), stages={"consume": consume}, facts={"z": lambda s: s["state"][0], "a": lambda s: s["state"][0]}
    )
    assert report["minimum_facts"] == ["a"]
    assert rows[0].visible["state"][0] is True
    assert type(rows[1].visible["state"][0]) is int


def test_enumerated_binary_choices_find_the_true_minimum():
    # Exhaust all 16 policies over two bits. Oracle: which bits can flip the answer?
    for decisions in product((False, True), repeat=4):
        cases = [
            entry(str(i), {"first": i // 2, "second": i % 2}, a=allowed, b=not allowed)
            for i, allowed in enumerate(decisions)
        ]
        required = [k for k, mask in (("first", 2), ("second", 1))
                    if any(decisions[i] != decisions[i ^ mask] for i in range(4))]
        report = audit_information_loss(
            cases, stages={"hide": erase}, facts={"first": lambda s: s["first"], "second": lambda s: s["second"]}
        )
        assert report["minimum_facts"] == required
        assert report["after"]["verified_zero_ask"] == 4


def test_duplicate_input_cannot_be_split_by_hidden_state():
    rows = [entry("a", {}, a=True), entry("b", {}, a=False)]
    counter = iter([0, 1])
    with pytest.raises(ValueError, match="inconsistent"):
        audit_information_loss(rows, stages={"leak": lambda _: {"key": next(counter)}})


@pytest.mark.parametrize("kwargs", [
    {"stages": {}}, {"stages": {"input": erase}}, {"stages": {"bad": lambda _: []}},
    {"facts": {"wrong": None}}, {"facts": {"wrong": lambda _: []}},
    {"facts": {"wrong": lambda _: float("nan")}}, {"max_questions": True}, {"max_subsets": 0},
])
def test_invalid_arguments(kwargs):
    cases = [entry("a", {"x": 1}, a=True, b=False), entry("b", {"x": 2}, a=False, b=True)]
    with pytest.raises(ValueError):
        audit_information_loss(cases, **({"stages": {"hide": erase}} | kwargs))


def test_example_and_control():
    from experiments.information_loss import run

    direct = run()
    assert direct["first_merge"] == "summarize"
    assert direct["first_verified_loss"] == "send_counts"
    assert direct["minimum_facts"] == ["last_editor"]
    assert direct["worst_case_questions_saved"] == 1
    shared = run(shared_action=True)
    assert shared["first_verified_loss"] is None
    assert shared["before"]["verified_zero_ask"] == 3
    assert shared["minimum_facts"] == []


def test_question_cost_can_increase_even_if_zero_ask_success_is_identical():
    # The same response has different meanings under two team conventions.
    rows = [
        SharedPlanCase(str(i), {"team": team}, {"a": a, "b": not a},
                       {"team": team, "signal": a if team == "x" else not a})
        for i, (team, a) in enumerate(product("xy", (True, False)))
    ]
    report = audit_information_loss(rows, stages={"omit_team": erase}, facts={"team": lambda s: s["team"]})
    assert report["first_verified_loss"] == "omit_team"
    assert report["trace"][-1]["merges"][0]["first_affected_budget"] == 1
    assert report["minimum_facts"] == ["team"]
    assert report["before"]["verified_by_budget"] == [2, 2, 4, 4]
    assert report["after"]["verified_by_budget"] == [2, 4, 4, 4]
    assert report["worst_case_questions_saved"] == 1
