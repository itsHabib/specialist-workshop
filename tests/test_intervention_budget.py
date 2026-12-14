"""Unit tests for categorical intervention budgets and pre-holdout disagreement observability."""

import json

import pytest

from experiments.intervention_budget import DEPLOYMENT_REQUESTS, DRAFT, TARGETS, run
from workshop.intervention_budget import (
    InterventionCase,
    ItemDecisionComparison,
    audit_disagreement_observability,
    evaluate_intervention_budget,
)
from workshop.question_budget import QuestionCase, evaluate_question_budget


def _pick_first(visible, available, history):
    return available[0]


def test_synthetic_experiment_findings_and_branching_selector_closes_gap():
    report = run()
    assert json.loads(json.dumps(report)) == report

    part_a = report["intervention_budget"]
    assert part_a["cases"] == 8
    assert part_a["groups"] == 1
    assert part_a["singleton_groups"] == 0
    assert part_a["replays"] == 120
    assert part_a["minimum_histogram"] == {"0": 1, "1": 1, "2": 6, "3": 0}
    assert part_a["by_budget"][2]["adaptive_tree_bound"] == {"lower_wins": 8, "upper_wins": 8}
    assert part_a["by_budget"][2]["selector"]["wins"] == 5
    assert part_a["recurring_motifs"] == [
        {"questions": ["audit_log", "tier"], "size": 2, "cases_rescued": 4, "groups_rescued": 4}
    ]

    # Verify an explicit adaptive branching selector actually achieves the 8/8 bound at k=2.
    cases = [
        InterventionCase(cid, {"draft": DRAFT}, dict(target), group_id=gid)
        for cid, gid, target in DEPLOYMENT_REQUESTS
    ]

    def branching_select(visible, available, history):
        if "tier" not in history:
            return "tier"
        followup = {"basic": "region", "standard": "backup", "high": "audit_log"}[history["tier"]]
        return followup if followup in available else None

    def revise(visible, revealed):
        plan = dict(visible["draft"])
        plan.update(revealed)
        return plan

    branched = evaluate_intervention_budget(
        cases,
        revise,
        branching_select,
        grade=lambda cid, plan: plan == TARGETS[cid],
        max_interventions=3,
    )
    assert branched["by_budget"][2]["selector"]["wins"] == 8
    assert branched["by_budget"][2]["selector"]["asks"] == 16

    part_b = report["disagreement_audit"]
    assert part_b["total_units"] == 40
    assert part_b["total_items"] == 1000
    assert part_b["labelled_items"] == 50
    assert part_b["label_coverage_rate"] == pytest.approx(0.05)
    assert part_b["disagreement_items"] == 120
    assert part_b["labelled_disagreements"] == 9
    assert part_b["unlabelled_disagreements"] == 111
    assert part_b["disagreement_observability_rate"] == pytest.approx(0.075)
    assert part_b["projected_holdout_labelled_disagreements"] == pytest.approx(3.6)
    assert part_b["holdout_can_arbitrate"] is False
    assert part_b["recommendation"] == "audit_open_disagreements_before_holdout"
    assert part_b["reasons"] == [
        "SPARSE_DISAGREEMENT_LABELS",
        "UNPENALIZED_UNLABELLED_EXPANSION",
        "UNDERPOWERED_HOLDOUT_ARBITRATION",
    ]


def test_parity_with_first_choice_bound_at_budget_one_and_budget_invariants():
    raw_cases = [
        ("x", {"p": 1, "q": 2}, {"a": False, "b": True}),
        ("y", {"q": 2, "p": 1}, {"b": None, "a": True}),
        ("z", {"p": 1, "q": 2}, {"a": True}),
        ("stop", {}, {}),
    ]
    q_cases = [QuestionCase(cid, vis, ans) for cid, vis, ans in raw_cases]
    i_cases = [InterventionCase(cid, vis, ans) for cid, vis, ans in raw_cases]

    def grade(key, answers):
        if key == "x":
            return True if "b" in answers else None if "a" in answers else False
        if key == "y":
            return "a" in answers
        return not answers

    q_res = evaluate_question_budget(q_cases, lambda v, a: a, _pick_first, grade=grade)
    i_res = evaluate_intervention_budget(i_cases, lambda v, a: a, _pick_first, grade=grade)

    assert i_res["cases"] == q_res["cases"]
    assert i_res["replays"] == q_res["replays"]
    assert i_res["minimum_histogram"] == q_res["minimum_histogram"]
    assert i_res["censored"] == q_res["censored"]
    assert i_res["unresolved"] == q_res["unresolved"]
    assert i_res["groups"] == q_res["first_choice_bound"]["groups"] == 3
    assert i_res["singleton_groups"] == q_res["first_choice_bound"]["singleton_groups"] == 2
    assert i_res["by_budget"][1]["adaptive_tree_bound"] == {
        "lower_wins": q_res["first_choice_bound"]["lower_wins"],
        "upper_wins": q_res["first_choice_bound"]["upper_wins"],
    }

    for q_row, i_row in zip(q_res["by_budget"], i_res["by_budget"]):
        assert i_row["hindsight"] == q_row["hindsight"]
        assert i_row["selector"] == q_row["selector"]
        low = i_row["adaptive_tree_bound"]["lower_wins"]
        high = i_row["adaptive_tree_bound"]["upper_wins"]
        assert i_row["selector"]["wins"] <= low <= high <= (
            i_row["hindsight"]["wins"] + i_row["hindsight"]["unknown"]
        )


def test_bool_int_and_none_answers_branch_distinctly_without_collision():
    # True (bool), 1 (int), False (bool), 0 (int), and None must all form distinct branches.
    specs = [
        ("c_true", True, "q_true"),
        ("c_one", 1, "q_one"),
        ("c_false", False, "q_false"),
        ("c_zero", 0, "q_zero"),
        ("c_none", None, "q_none"),
    ]
    menu_extra = ("q_true", "q_one", "q_false", "q_zero", "q_none")
    cases = [
        InterventionCase(
            case_id=cid,
            visible={"mode": "shared"},
            answers={"signal": sig, **{q: (q == needed) for q in menu_extra}},
        )
        for cid, sig, needed in specs
    ]
    needed_by_id = {cid: needed for cid, _, needed in specs}

    def type_aware_select(visible, available, history):
        if "signal" not in history:
            return "signal"
        val = history["signal"]
        if val is None:
            return "q_none"
        if type(val) is bool:
            return "q_true" if val else "q_false"
        return "q_one" if val == 1 else "q_zero"

    def grade(cid, revealed):
        needed = needed_by_id[cid]
        return revealed.get(needed) is True

    result = evaluate_intervention_budget(
        cases,
        lambda v, r: r,
        type_aware_select,
        grade=grade,
        max_interventions=2,
    )
    for row in result["by_budget"]:
        low = row["adaptive_tree_bound"]["lower_wins"]
        high = row["adaptive_tree_bound"]["upper_wins"]
        assert row["selector"]["wins"] <= low == high <= row["hindsight"]["wins"]
    assert [row["hindsight"]["wins"] for row in result["by_budget"]] == [0, 5, 5]
    assert [row["adaptive_tree_bound"]["lower_wins"] for row in result["by_budget"]] == [0, 1, 5]
    assert [row["selector"]["wins"] for row in result["by_budget"]] == [0, 0, 5]
    assert result["by_budget"][2]["selector"]["unanswered"] == 1


def test_lower_and_upper_bounds_optimize_independently_under_unknown_grades():
    # Asking "safe" gives 1 guaranteed True win; asking "ambiguous" gives 2 None grades.
    cases = [
        InterventionCase("c1", {}, {"safe": "yes", "ambiguous": "m1"}),
        InterventionCase("c2", {}, {"safe": "no", "ambiguous": "m2"}),
    ]

    def grade(cid, revealed):
        if "ambiguous" in revealed:
            return None
        if "safe" in revealed:
            return cid == "c1"
        return False

    result = evaluate_intervention_budget(
        cases, lambda v, r: r, _pick_first, grade=grade, max_interventions=1
    )
    assert result["by_budget"][1]["adaptive_tree_bound"] == {"lower_wins": 1, "upper_wins": 2}
    for row in result["by_budget"]:
        low = row["adaptive_tree_bound"]["lower_wins"]
        high = row["adaptive_tree_bound"]["upper_wins"]
        assert row["selector"]["wins"] <= low <= high <= (
            row["hindsight"]["wins"] + row["hindsight"]["unknown"]
        )


def test_callback_isolation_frozen_selector_order_and_zero_budget():
    visible = {"nested": [{"count": 3}]}
    cases = [
        InterventionCase("a", visible, {"q1": None, "q2": "ok"}),
        InterventionCase("b", visible, {"q1": None, "q2": "no"}),
    ]
    replayed = []
    seen_history = []

    def select(pub, available, history):
        assert not replayed, "select must finish across all cases before replay begins"
        assert pub == {"nested": [{"count": 3}]}
        seen_history.append((available, history.copy()))
        pub["nested"][0]["count"] = 999
        history["injected"] = "bad"
        if not seen_history or "q1" in available:
            return "q1"
        return "q2"

    def replay(pub, revealed):
        assert pub == {"nested": [{"count": 3}]}
        pub.clear()
        replayed.append(revealed.copy())
        revealed.clear()
        return replayed[-1].get("q2") == "ok"

    res = evaluate_intervention_budget(iter(cases), replay, select, max_interventions=2, max_replays=4)
    assert visible == {"nested": [{"count": 3}]}
    assert res["replays"] == 4
    assert res["censored"] == 1
    assert res["by_budget"][1]["selector"]["unanswered"] == 2
    assert res["by_budget"][2]["selector"]["wins"] == 1

    zero = evaluate_intervention_budget(cases, lambda *_: False, select, max_interventions=0)
    assert zero["groups"] == 1
    assert zero["singleton_groups"] == 0
    large_none_menu = {f"u{i}": None for i in range(200)} | {"live": "yes"}
    fast = evaluate_intervention_budget(
        [InterventionCase("fast", {}, large_none_menu)],
        lambda _v, r: r.get("live") == "yes",
        lambda _v, avail, _h: "live" if "live" in avail else None,
        max_interventions=3,
    )
    assert fast["by_budget"][1]["adaptive_tree_bound"] == {"lower_wins": 1, "upper_wins": 1}
    assert zero["by_budget"] == [
        {
            "budget": 0,
            "hindsight": {"wins": 0, "losses": 2, "unknown": 0, "gains": 0},
            "adaptive_tree_bound": {"lower_wins": 0, "upper_wins": 0},
            "selector": {
                "wins": 0,
                "losses": 2,
                "unknown": 0,
                "gains": 0,
                "regressions": 0,
                "asks": 0,
                "unanswered": 0,
            },
        }
    ]
    assert zero["recurring_motifs"] == []


def test_recurring_motifs_group_deduplication_ties_and_sorting():
    cases = [
        # Baseline win: must NOT count as a rescue motif.
        InterventionCase("base_win", {}, {"a": 1, "b": 1}, group_id="g0"),
        # Baseline unknown: must NOT count as a rescue motif.
        InterventionCase("base_unk", {}, {"a": 1, "b": 1}, group_id="g_unk"),
        # Two cases in the SAME group rescued by ("c",) -> groups_rescued == 1 (excluded).
        InterventionCase("same_1", {}, {"c": "x"}, group_id="g_same"),
        InterventionCase("same_2", {}, {"c": "y"}, group_id="g_same"),
        # Tying minimum-size 2-question motifs ("a", "b") and ("a", "d") on g1, plus ("a", "b") on g1 again and g2.
        InterventionCase("tie_g1_a", {}, {"a": 1, "b": 2, "d": 3}, group_id="g1"),
        InterventionCase("tie_g1_b", {}, {"a": 1, "b": 2, "d": 0}, group_id="g1"),
        InterventionCase("only_ab_g2", {}, {"a": 1, "b": 2, "d": 0}, group_id="g2"),
        # Also ("a", "d") rescued on default group_id (None -> case_id) so ("a", "d") has 2 groups, 2 cases.
        InterventionCase("ad_default_group", {}, {"a": 1, "b": 0, "d": 3}, group_id=None),
        # Single-question motif ("e",) across 2 groups and 2 cases (sorts ahead of size-2 tie on cases/groups).
        InterventionCase("e_g3", {}, {"e": True}, group_id="g3"),
        InterventionCase("e_g4", {}, {"e": True}, group_id="g4"),
        # Smaller subset unknown before size-2 win: minimum size is unresolved, so exclude from motifs.
        InterventionCase("unres_1", {}, {"u": 1, "v": 2}, group_id="gu1"),
        InterventionCase("unres_2", {}, {"u": 1, "v": 2}, group_id="gu2"),
    ]

    def grade(cid, rev):
        if cid in ("unres_1", "unres_2"):
            if len(rev) == 2:
                return True
            if "u" in rev:
                return None
            return False
        if cid == "base_win":
            return True
        if cid == "base_unk" and not rev:
            return None
        if cid == "base_unk":
            return True
        if cid in ("same_1", "same_2"):
            return "c" in rev
        if cid == "tie_g1_a":
            return ("a" in rev and "b" in rev) or ("a" in rev and "d" in rev)
        if cid in ("tie_g1_b", "only_ab_g2"):
            return "a" in rev and "b" in rev
        if cid == "ad_default_group":
            return "a" in rev and "d" in rev
        if cid in ("e_g3", "e_g4"):
            return "e" in rev
        return False

    res = evaluate_intervention_budget(cases, lambda v, r: r, _pick_first, grade=grade, max_interventions=3)
    assert res["recurring_motifs"] == [
        # ("a", "b"): groups {"g1", "g2"} -> 2 groups, 3 cases
        {"questions": ["a", "b"], "size": 2, "cases_rescued": 3, "groups_rescued": 2},
        # ("e",): groups {"g3", "g4"} -> 2 groups, 2 cases, size 1 (beats size 2)
        {"questions": ["e"], "size": 1, "cases_rescued": 2, "groups_rescued": 2},
        # ("a", "d"): groups {"g1", "ad_default_group"} -> 2 groups, 2 cases, size 2
        {"questions": ["a", "d"], "size": 2, "cases_rescued": 2, "groups_rescued": 2},
    ]


def test_intervention_budget_validation_before_any_callback():
    cases = [InterventionCase(str(i), {}, {"a": "x", "b": "y"}) for i in range(2)]

    def boom(*_args):
        pytest.fail("callback executed before validation finished")

    with pytest.raises(ValueError, match="max_replays"):
        evaluate_intervention_budget(cases, boom, boom, max_replays=7)

    invalid_case_batches = [
        [],
        "not_cases",
        ["not_a_case"],
        [InterventionCase("", {}, {})],
        [InterventionCase("   ", {}, {})],
        [InterventionCase("dup", {}, {}), InterventionCase("dup", {}, {})],
        [InterventionCase("x", {}, {}, group_id="")],
        [InterventionCase("x", {}, {}, group_id="  ")],
        [InterventionCase("x", {}, {}, group_id=123)],  # type: ignore[arg-type]
        [InterventionCase("x", [], {})],  # type: ignore[arg-type]
        [InterventionCase("x", {"bad": float("inf")}, {})],
        [InterventionCase("x", {}, [])],  # type: ignore[arg-type]
        [InterventionCase("x", {}, {" ": "ok"})],
        [InterventionCase("x", {}, {1: "ok"})],  # type: ignore[dict-item]
        [InterventionCase("x", {}, {"a": 1.5})],  # type: ignore[dict-item]
        [InterventionCase("x", {}, {"a": ["nested"]})],  # type: ignore[dict-item]
    ]
    for bad in invalid_case_batches:
        with pytest.raises(ValueError):
            evaluate_intervention_budget(bad, boom, boom)  # type: ignore[arg-type]

    valid = [InterventionCase("ok", {}, {"a": 1})]
    for bad_opts in (
        {"max_interventions": -1},
        {"max_interventions": True},
        {"max_replays": 0},
        {"max_replays": False},
    ):
        with pytest.raises(ValueError):
            evaluate_intervention_budget(valid, boom, boom, **bad_opts)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="callable"):
        evaluate_intervention_budget(valid, None, _pick_first)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="grade"):
        evaluate_intervention_budget(valid, lambda *_: True, _pick_first, grade="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="select"):
        evaluate_intervention_budget(valid, lambda *_: True, lambda *_: "missing")
    with pytest.raises(ValueError, match="replay"):
        evaluate_intervention_budget(valid, lambda *_: "not_bool", _pick_first)
    with pytest.raises(ValueError, match="grade"):
        evaluate_intervention_budget(valid, lambda *_: {}, _pick_first, grade=lambda *_: 1)  # type: ignore[return-value]


def test_disagreement_observability_identical_informative_and_type_safe_cases():
    # 1. Identical variants -> NO_DISAGREEMENTS -> variants_identical_on_sample.
    identical = [
        ItemDecisionComparison("u1", "i1", "skip", "skip", reference="skip"),
        ItemDecisionComparison("u2", "i1", True, True, reference=None),
    ]
    same_rep = audit_disagreement_observability(identical, active_choices=("claim",), holdout_units=10)
    assert same_rep["disagreement_items"] == 0
    assert same_rep["disagreement_observability_rate"] == 1.0
    assert same_rep["unlabelled_expansion_share"] == 0.0
    assert same_rep["reasons"] == ["NO_DISAGREEMENTS"]
    assert same_rep["holdout_can_arbitrate"] is False
    assert same_rep["recommendation"] == "variants_identical_on_sample"

    # 2. Well-labelled disagreements -> holdout_arbitration_informative.
    informative = [
        ItemDecisionComparison(f"u{u}", "i1", "route_a", "route_b", reference="route_a" if u % 2 else "other")
        for u in range(10)
    ] + [
        ItemDecisionComparison("u0", "i2", "skip", "route_b", reference=None),
        ItemDecisionComparison("u1", "i2", "route_a", "route_b", reference=None),
    ]
    info_rep = audit_disagreement_observability(
        informative,
        active_choices=("route_a", "route_b"),
        holdout_units=20,
    )
    assert info_rep["disagreement_items"] == 12
    assert info_rep["labelled_disagreements"] == 10
    assert info_rep["unlabelled_disagreements"] == 2
    assert info_rep["variant_a_matches_reference"] == 5
    assert info_rep["variant_b_matches_reference"] == 0
    assert info_rep["neither_matches_reference"] == 5
    # ("route_a", "route_b") are both active, so u1/i2 is not a unilateral active claim!
    assert info_rep["variant_a_unlabelled_claims"] == 0
    assert info_rep["variant_b_unlabelled_claims"] == 1
    assert info_rep["unlabelled_claim_asymmetry"] == 1
    assert info_rep["unlabelled_expansion_share"] == pytest.approx(1 / 12)
    assert info_rep["projected_holdout_labelled_disagreements"] == pytest.approx(20.0)
    assert info_rep["reasons"] == []
    assert info_rep["holdout_can_arbitrate"] is True
    assert info_rep["recommendation"] == "holdout_arbitration_informative"
    assert json.loads(json.dumps(info_rep)) == info_rep

    # 3. Type-safe bool vs int comparison: True != 1 and False != 0.
    typed = [
        ItemDecisionComparison("u1", "i1", True, 1, reference=1),
        ItemDecisionComparison("u1", "i2", False, 0, reference=None),
    ]
    typed_rep = audit_disagreement_observability(typed, active_choices=[True, False])
    assert typed_rep["disagreement_items"] == 2
    assert typed_rep["variant_a_matches_reference"] == 0
    assert typed_rep["variant_b_matches_reference"] == 1
    assert typed_rep["variant_a_unlabelled_claims"] == 1
    assert typed_rep["variant_b_unlabelled_claims"] == 0
    assert typed_rep["projected_holdout_disagreement_units"] is None
    assert typed_rep["projected_holdout_labelled_disagreements"] is None

    # 4. Optional active_choices=None leaves claim fields None.
    no_active = audit_disagreement_observability(typed)
    assert no_active["variant_a_unlabelled_claims"] is None
    assert no_active["unlabelled_expansion_share"] is None


def test_adaptive_tree_bound_uses_early_stop_on_branch_where_extra_ask_regresses():
    # On branch mode="fast", asking "extra" breaks an already-passing 1-ask state.
    # On branch mode="deep", asking "extra" is required to win.
    cases = [
        InterventionCase("fast_case", {}, {"mode": "fast", "extra": "on"}),
        InterventionCase("deep_case", {}, {"mode": "deep", "extra": "on"}),
    ]

    def grade(cid, rev):
        if cid == "fast_case":
            return rev == {"mode": "fast"}
        return rev == {"mode": "deep", "extra": "on"}

    def selective_stop(visible, available, history):
        if "mode" not in history:
            return "mode"
        return "extra" if history["mode"] == "deep" else None

    always_ask = evaluate_intervention_budget(
        cases, lambda v, r: r, _pick_first, grade=grade, max_interventions=2
    )
    smart_stop = evaluate_intervention_budget(
        cases, lambda v, r: r, selective_stop, grade=grade, max_interventions=2
    )
    assert always_ask["by_budget"][2]["selector"]["wins"] == 1
    assert always_ask["by_budget"][2]["adaptive_tree_bound"] == {"lower_wins": 2, "upper_wins": 2}
    assert smart_stop["by_budget"][2]["selector"]["wins"] == 2
    assert smart_stop["by_budget"][2]["selector"]["asks"] == 3


def test_disagreement_observability_isolated_warning_reasons():
    # Isolated SPARSE_DISAGREEMENT_LABELS (observability=0.20 < 0.25, no active_choices, no holdout_units)
    sparse = [
        ItemDecisionComparison(f"u{i}", "i0", "a", "b", reference="a" if i == 0 else None)
        for i in range(5)
    ]
    r_sparse = audit_disagreement_observability(sparse)
    assert r_sparse["reasons"] == ["SPARSE_DISAGREEMENT_LABELS"]
    assert r_sparse["holdout_can_arbitrate"] is False
    assert r_sparse["recommendation"] == "audit_open_disagreements_before_holdout"

    # Isolated UNPENALIZED_UNLABELLED_EXPANSION (observability=0.30 >= 0.25, expansion=0.70 > 0.50)
    expand = [
        ItemDecisionComparison(
            f"u{i}",
            "i0",
            "skip",
            "claim",
            reference="claim" if i < 3 else None,
        )
        for i in range(10)
    ]
    r_expand = audit_disagreement_observability(expand, active_choices=("claim",))
    assert r_expand["reasons"] == ["UNPENALIZED_UNLABELLED_EXPANSION"]

    # Isolated UNDERPOWERED_HOLDOUT_ARBITRATION (observability=1.0, expansion=0.0, projected=2.0 < 10.0)
    underpowered = [
        ItemDecisionComparison(f"u{i}", "i0", "a", "b", reference="a")
        for i in range(4)
    ]
    r_under = audit_disagreement_observability(
        underpowered, active_choices=("a", "b"), holdout_units=2
    )
    assert r_under["reasons"] == ["UNDERPOWERED_HOLDOUT_ARBITRATION"]


def test_disagreement_observability_validation():
    good = [ItemDecisionComparison("u1", "i1", "a", "b", "a")]

    for bad_decisions in (
        [],
        "not_a_list",
        ["not_comparison"],
        [ItemDecisionComparison("", "i1", "a", "b")],
        [ItemDecisionComparison("u1", "  ", "a", "b")],
        [ItemDecisionComparison("u1", "i1", "a", "b"), ItemDecisionComparison("u1", "i1", "a", "b")],
        [ItemDecisionComparison("u1", "i1", None, "b")],  # type: ignore[arg-type]
        [ItemDecisionComparison("u1", "i1", "a", 1.5)],  # type: ignore[arg-type]
        [ItemDecisionComparison("u1", "i1", "a", "b", reference=2.5)],  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            audit_disagreement_observability(bad_decisions)  # type: ignore[arg-type]

    for bad_kwargs in (
        {"active_choices": "dispatch"},
        {"active_choices": [None]},
        {"active_choices": [1.0]},
        {"holdout_units": 0},
        {"holdout_units": True},
        {"min_observability_rate": -0.1},
        {"min_observability_rate": 1.1},
        {"min_observability_rate": True},
        {"min_observability_rate": float("nan")},
        {"min_projected_labelled_disagreements": -1.0},
        {"min_projected_labelled_disagreements": False},
        {"max_unlabelled_expansion_share": 1.5},
        {"max_unlabelled_expansion_share": float("inf")},
    ):
        with pytest.raises(ValueError):
            audit_disagreement_observability(good, **bad_kwargs)  # type: ignore[arg-type]
