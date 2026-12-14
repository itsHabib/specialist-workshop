"""Unit tests for shared acceptable plan synthesis and adaptive question bounds."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
from pathlib import Path

import pytest

from experiments.shared_plan import build_cases, run
from tests.test_domain_neutrality import (
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _compile_word_regex,
)
from workshop.shared_plan import AnswerScalar, SharedPlanCase, synthesize_shared_plan


def _brute_force_group_max(
    plan_menu: tuple[str, ...],
    question_menu: tuple[str, ...],
    group_answers: list[dict[str, AnswerScalar]],
    case_plan_ok: list[dict[str, bool]],
    idxs: tuple[int, ...],
    asked: frozenset[str],
    budget: int,
) -> int:
    """Exhaustive unpruned reference solver over all deterministic adaptive trees."""
    best = max(sum(case_plan_ok[i][p] for i in idxs) for p in plan_menu)
    if budget == 0:
        return best
    for q in question_menu:
        if q in asked:
            continue
        branches: dict[tuple[str, AnswerScalar], list[int]] = {}
        for i in idxs:
            v = group_answers[i][q]
            branches.setdefault((type(v).__name__, v), []).append(i)
        total = sum(
            _brute_force_group_max(
                plan_menu,
                question_menu,
                group_answers,
                case_plan_ok,
                tuple(b_idxs),
                asked | {q},
                budget - 1,
            )
            for b_idxs in branches.values()
        )
        if total > best:
            best = total
    return best


def test_synthetic_service_routing_experiment_end_to_end():
    cases = build_cases()
    assert len(cases) == 12

    report = run()
    assert json.loads(json.dumps(report)) == report

    assert report["cases"] == 12
    assert report["groups"] == 2
    assert report["zero_ask_solved_groups"] == 1
    assert report["habit_false_conflicts_eliminated"] == 6
    assert report["solvable_within_budget_groups"] == 2
    assert report["unsolvable_or_unknown_groups"] == 0
    assert report["zero_ask_shared_plans"] == [
        {
            "group_index": 0,
            "size": 8,
            "shared_plans": ["route_balanced"],
            "distinct_historical_choices": [
                "route_balanced",
                "route_east",
                "route_north",
                "route_west",
            ],
        }
    ]

    assert [r["shared_plan_bound"]["lower_wins"] for r in report["by_budget"]] == [
        10,
        12,
        12,
        12,
    ]
    assert [r["shared_plan_bound"]["upper_wins"] for r in report["by_budget"]] == [
        10,
        12,
        12,
        12,
    ]
    assert [r["habit_mimicry_bound"]["lower_wins"] for r in report["by_budget"]] == [
        4,
        7,
        12,
        12,
    ]
    assert [r["habit_mimicry_bound"]["upper_wins"] for r in report["by_budget"]] == [
        4,
        7,
        12,
        12,
    ]
    assert [r["solved_groups"] for r in report["by_budget"]] == [1, 2, 2, 2]

    g0, g1 = report["by_group"]
    assert g0["worst_case_questions_needed"] == 0
    assert g0["habit_mimicry_questions_needed"] == 2
    assert [r["shared_plan_bound"]["lower_wins"] for r in g0["by_budget"]] == [8, 8, 8, 8]
    assert [r["habit_mimicry_bound"]["lower_wins"] for r in g0["by_budget"]] == [2, 4, 8, 8]

    assert g1["worst_case_questions_needed"] == 1
    assert g1["habit_mimicry_questions_needed"] == 2
    assert g1["shared_plans"] == []
    assert [r["shared_plan_bound"]["lower_wins"] for r in g1["by_budget"]] == [2, 4, 4, 4]
    assert [r["habit_mimicry_bound"]["lower_wins"] for r in g1["by_budget"]] == [2, 3, 4, 4]


def test_zero_question_feasibility_intersection_eliminates_false_conflict():
    cases = [
        SharedPlanCase(
            case_id="private_alpha",
            visible={"service": "scheduler", "replicas": 3},
            acceptable={"plan_a": True, "plan_b": True, "plan_c": False},
            historical_choice="plan_a",
        ),
        SharedPlanCase(
            case_id="private_beta",
            visible={"replicas": 3, "service": "scheduler"},
            acceptable={"plan_c": True, "plan_b": True, "plan_a": False},
            historical_choice="plan_c",
        ),
    ]
    report = synthesize_shared_plan(iter(cases), max_questions=0)
    serialized = json.dumps(report)
    assert "private_" not in serialized
    assert json.loads(serialized) == report

    assert report["cases"] == 2
    assert report["groups"] == 1
    assert report["zero_ask_solved_groups"] == 1
    assert report["habit_false_conflicts_eliminated"] == 1
    assert report["solvable_within_budget_groups"] == 1
    assert report["unsolvable_or_unknown_groups"] == 0
    assert report["zero_ask_shared_plans"] == [
        {
            "group_index": 0,
            "size": 2,
            "shared_plans": ["plan_b"],
            "distinct_historical_choices": ["plan_a", "plan_c"],
        }
    ]
    assert report["by_budget"] == [
        {
            "budget": 0,
            "shared_plan_bound": {"lower_wins": 2, "upper_wins": 2},
            "habit_mimicry_bound": {"lower_wins": 1, "upper_wins": 1},
            "solved_groups": 1,
        }
    ]


def test_equivalence_group_partitioning_preserves_json_types_and_menus():
    shared_vis = {"flag": True, "nested": [{"limit": 5}]}
    c0 = SharedPlanCase(
        "c0",
        shared_vis,
        {"p1": True, "p2": False},
        answers={"q1": "x", "q2": "y"},
        historical_choice="p1",
    )
    with pytest.raises(FrozenInstanceError):
        c0.case_id = "mutated"  # type: ignore[misc]

    cases = [
        c0,
        # Reordered keys in visible, acceptable, and answers -> same equivalence group as c0.
        SharedPlanCase(
            "c1",
            {"nested": [{"limit": 5}], "flag": True},
            {"p2": True, "p1": True},
            answers={"q2": "y", "q1": "x"},
            historical_choice="p2",
        ),
        # JSON int 1 != bool True in visible -> distinct group.
        SharedPlanCase(
            "c2",
            {"flag": 1, "nested": [{"limit": 5}]},
            {"p1": True, "p2": False},
            answers={"q1": "x", "q2": "y"},
        ),
        # Distinct plan_menu -> distinct group.
        SharedPlanCase(
            "c3",
            {"flag": True, "nested": [{"limit": 5}]},
            {"p1": True},
            answers={"q1": "x", "q2": "y"},
        ),
        # Distinct question_menu -> distinct group.
        SharedPlanCase(
            "c4",
            {"flag": True, "nested": [{"limit": 5}]},
            {"p1": True, "p2": False},
            answers={"q1": "x"},
        ),
    ]
    report = synthesize_shared_plan(cases, max_questions=1)
    assert report["cases"] == 5
    assert report["groups"] == 4
    assert [g["size"] for g in report["by_group"]] == [2, 1, 1, 1]
    assert report["zero_ask_solved_groups"] == 4


def test_bool_int_str_and_none_question_answers_branch_without_collision():
    specs: tuple[tuple[str, AnswerScalar, str], ...] = (
        ("c_true", True, "p_true"),
        ("c_one", 1, "p_one"),
        ("c_false", False, "p_false"),
        ("c_zero", 0, "p_zero"),
        ("c_str", "1", "p_str"),
        ("c_none", None, "p_none"),
    )
    all_plans = tuple(plan for _, _, plan in specs)
    cases = [
        SharedPlanCase(
            case_id=cid,
            visible={"channel": "shared"},
            acceptable={p: (p == winner) for p in all_plans},
            answers={"signal": sig},
            historical_choice=winner,
        )
        for cid, sig, winner in specs
    ]

    report = synthesize_shared_plan(cases, max_questions=2)
    assert report["groups"] == 1
    assert report["zero_ask_solved_groups"] == 0
    assert report["by_group"][0]["worst_case_questions_needed"] == 1
    assert [r["shared_plan_bound"]["lower_wins"] for r in report["by_budget"]] == [1, 6, 6]
    assert [r["habit_mimicry_bound"]["lower_wins"] for r in report["by_budget"]] == [1, 6, 6]


def test_adaptive_branching_and_uninformative_question_skipping():
    # Branch tier="alpha" requires follow-up "region"; branch tier="beta" requires "backup".
    # No pair of fixed non-adaptive questions can separate all 4 cases, but adaptive depth 2 does.
    uninformative = {f"const_none_{i}": None for i in range(60)} | {
        f"const_same_{i}": "same" for i in range(60)
    }
    raw = (
        ("r1", "p_ae", {"tier": "alpha", "region": "east", "backup": "daily"}),
        ("r2", "p_aw", {"tier": "alpha", "region": "west", "backup": "daily"}),
        ("r3", "p_bd", {"tier": "beta", "region": "east", "backup": "daily"}),
        ("r4", "p_bh", {"tier": "beta", "region": "east", "backup": "hourly"}),
    )
    plans = ("p_ae", "p_aw", "p_bd", "p_bh")
    cases = [
        SharedPlanCase(
            case_id=cid,
            visible={"mode": "cold_start"},
            acceptable={p: (p == target) for p in plans},
            answers=uninformative | ans,
            historical_choice=target,
        )
        for cid, target, ans in raw
    ]

    capped = synthesize_shared_plan(cases, max_questions=1)
    assert capped["solvable_within_budget_groups"] == 0
    assert capped["unsolvable_or_unknown_groups"] == 1
    assert capped["by_group"][0]["worst_case_questions_needed"] is None
    assert [r["shared_plan_bound"]["lower_wins"] for r in capped["by_budget"]] == [1, 2]

    solved = synthesize_shared_plan(cases, max_questions=2)
    assert solved["solvable_within_budget_groups"] == 1
    assert solved["unsolvable_or_unknown_groups"] == 0
    assert solved["by_group"][0]["worst_case_questions_needed"] == 2
    assert [r["shared_plan_bound"]["lower_wins"] for r in solved["by_budget"]] == [1, 2, 4]


def test_three_valued_unknown_acceptability_and_missing_historical_choices():
    # Asking "safe_split" guarantees 1 True win (and 1 False); asking "unknown_split" yields 2 None grades.
    cases = [
        SharedPlanCase(
            case_id="u1",
            visible={"cohort": "enterprise"},
            acceptable={"p_safe": True, "p_unverified_a": None, "p_unverified_b": False},
            answers={"safe_split": "yes", "unknown_split": "a"},
            historical_choice="p_safe",
        ),
        SharedPlanCase(
            case_id="u2",
            visible={"cohort": "enterprise"},
            acceptable={"p_safe": False, "p_unverified_a": False, "p_unverified_b": None},
            answers={"safe_split": "no", "unknown_split": "b"},
            historical_choice=None,
        ),
    ]
    report = synthesize_shared_plan(cases, max_questions=1)
    assert report["zero_ask_solved_groups"] == 0
    assert report["solvable_within_budget_groups"] == 0
    assert report["unsolvable_or_unknown_groups"] == 1
    assert report["by_group"][0]["distinct_historical_choices"] == ["p_safe"]
    assert report["by_group"][0]["worst_case_questions_needed"] is None

    # At k=0: p_safe gives lower=1, upper=1; mimicry gives lower=1 (u1), upper=2 (u1 + None on u2).
    assert report["by_budget"][0]["shared_plan_bound"] == {"lower_wins": 1, "upper_wins": 1}
    assert report["by_budget"][0]["habit_mimicry_bound"] == {"lower_wins": 1, "upper_wins": 2}

    # At k=1: shared upper reaches 2 via unknown_split -> (p_unverified_a, p_unverified_b), while lower stays 1.
    assert report["by_budget"][1]["shared_plan_bound"] == {"lower_wins": 1, "upper_wins": 2}
    assert report["by_budget"][1]["habit_mimicry_bound"] == {"lower_wins": 1, "upper_wins": 2}


def test_bellman_dp_matches_exhaustive_decision_tree_enumeration():
    plan_menu = ("p0", "p1", "p2")
    question_menu = ("q0", "q1", "q2")
    cases = [
        SharedPlanCase(
            "e0",
            {"g": 1},
            {"p0": True, "p1": True, "p2": False},
            {"q0": True, "q1": "a", "q2": 0},
            historical_choice="p0",
        ),
        SharedPlanCase(
            "e1",
            {"g": 1},
            {"p0": False, "p1": True, "p2": None},
            {"q0": True, "q1": "b", "q2": 0},
            historical_choice="p1",
        ),
        SharedPlanCase(
            "e2",
            {"g": 1},
            {"p0": False, "p1": False, "p2": True},
            {"q0": False, "q1": "a", "q2": 1},
            historical_choice=None,
        ),
        SharedPlanCase(
            "e3",
            {"g": 1},
            {"p0": True, "p1": None, "p2": False},
            {"q0": False, "q1": "a", "q2": 1},
            historical_choice="p0",
        ),
        SharedPlanCase(
            "e4",
            {"g": 1},
            {"p0": None, "p1": False, "p2": True},
            {"q0": None, "q1": "b", "q2": 1},
            historical_choice="p2",
        ),
    ]

    report = synthesize_shared_plan(cases, max_questions=3)
    answers = [dict(c.answers) for c in cases]
    root = tuple(range(len(cases)))

    shared_low_ok = [{p: (c.acceptable[p] is True) for p in plan_menu} for c in cases]
    shared_high_ok = [{p: (c.acceptable[p] is not False) for p in plan_menu} for c in cases]
    mimic_low_ok = [{p: (c.historical_choice == p) for p in plan_menu} for c in cases]
    mimic_high_ok = [
        {p: (c.historical_choice is None or c.historical_choice == p) for p in plan_menu}
        for c in cases
    ]

    for k, row in enumerate(report["by_budget"]):
        assert row["shared_plan_bound"] == {
            "lower_wins": _brute_force_group_max(
                plan_menu, question_menu, answers, shared_low_ok, root, frozenset(), k
            ),
            "upper_wins": _brute_force_group_max(
                plan_menu, question_menu, answers, shared_high_ok, root, frozenset(), k
            ),
        }
        assert row["habit_mimicry_bound"] == {
            "lower_wins": _brute_force_group_max(
                plan_menu, question_menu, answers, mimic_low_ok, root, frozenset(), k
            ),
            "upper_wins": _brute_force_group_max(
                plan_menu, question_menu, answers, mimic_high_ok, root, frozenset(), k
            ),
        }


@pytest.mark.parametrize(
    "bad_cases",
    [
        [],
        "not_cases",
        b"not_cases",
        {"c1": {}},
        ["not_a_case"],
        [SharedPlanCase("", {}, {"p": True})],
        [SharedPlanCase("   ", {}, {"p": True})],
        [SharedPlanCase(123, {}, {"p": True})],  # type: ignore[arg-type]
        [SharedPlanCase("dup", {}, {"p": True}), SharedPlanCase("dup", {}, {"p": True})],
        [SharedPlanCase("c", [], {"p": True})],  # type: ignore[arg-type]
        [SharedPlanCase("c", {1: "bad"}, {"p": True})],  # type: ignore[dict-item]
        [SharedPlanCase("c", {"bad": float("nan")}, {"p": True})],
        [SharedPlanCase("c", {"bad": float("inf")}, {"p": True})],
        [SharedPlanCase("c", {"bad": (1, 2)}, {"p": True})],
        [SharedPlanCase("c", {}, {})],
        [SharedPlanCase("c", {}, [])],  # type: ignore[arg-type]
        [SharedPlanCase("c", {}, {"": True})],
        [SharedPlanCase("c", {}, {"   ": True})],
        [SharedPlanCase("c", {}, {1: True})],  # type: ignore[dict-item]
        [SharedPlanCase("c", {}, {"p": 1})],  # type: ignore[dict-item]
        [SharedPlanCase("c", {}, {"p": 0})],  # type: ignore[dict-item]
        [SharedPlanCase("c", {}, {"p": "yes"})],  # type: ignore[dict-item]
        [SharedPlanCase("c", {}, {"p": True}, answers=[])],  # type: ignore[arg-type]
        [SharedPlanCase("c", {}, {"p": True}, answers={"": True})],
        [SharedPlanCase("c", {}, {"p": True}, answers={"  ": 1})],
        [SharedPlanCase("c", {}, {"p": True}, answers={1: "x"})],  # type: ignore[dict-item]
        [SharedPlanCase("c", {}, {"p": True}, answers={"q": 1.5})],  # type: ignore[dict-item]
        [SharedPlanCase("c", {}, {"p": True}, answers={"q": ["nested"]})],  # type: ignore[dict-item]
        [SharedPlanCase("c", {}, {"p": True}, historical_choice="missing")],
        [SharedPlanCase("c", {}, {"p": True}, historical_choice="")],
        [SharedPlanCase("c", {}, {"p": True}, historical_choice=1)],  # type: ignore[arg-type]
    ],
)
def test_input_validation_rejects_malformed_cases(bad_cases):
    with pytest.raises(ValueError):
        synthesize_shared_plan(bad_cases)


@pytest.mark.parametrize("bad_max", [-1, True, False, 1.5, "2", None])
def test_input_validation_rejects_bad_max_questions(bad_max):
    valid = [SharedPlanCase("ok", {}, {"p": True})]
    with pytest.raises(ValueError, match="max_questions"):
        synthesize_shared_plan(valid, max_questions=bad_max)  # type: ignore[arg-type]


def test_habit_false_conflicts_handles_missing_and_unverified_historical_choices():
    no_hist = synthesize_shared_plan([SharedPlanCase("c1", {}, {"p": True})])
    assert no_hist["habit_false_conflicts_eliminated"] == 0
    unverified_hist = synthesize_shared_plan(
        [SharedPlanCase("c1", {}, {"p": None}, historical_choice="p")]
    )
    assert unverified_hist["habit_false_conflicts_eliminated"] == 0


def test_shared_plan_slice_obeys_strict_domain_neutrality():
    repo_root = Path(__file__).resolve().parent.parent
    pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    targets = (
        "workshop/shared_plan.py",
        "experiments/shared_plan.py",
        "tests/test_shared_plan.py",
    )
    offenses: list[str] = []
    for rel in targets:
        text = (repo_root / rel).read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = pattern.search(line)
            if match:
                offenses.append(f"{rel}:{lineno}: matched {match.group(0)!r}")
    assert not offenses, "Forbidden vocabulary detected:\n" + "\n".join(offenses)
