"""Synthesize zero-question shared plans and adaptive question bounds across acceptable plan sets."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
import json
from math import isfinite

AnswerScalar = bool | int | str | None


@dataclass(frozen=True)
class SharedPlanCase:
    """Cold-start request with visible inputs, verified acceptability per plan, and optional question answers."""

    case_id: str
    visible: Mapping[str, object]
    acceptable: Mapping[str, bool | None]
    answers: Mapping[str, AnswerScalar] = field(default_factory=dict)
    historical_choice: str | None = None


def _is_answer_scalar(value: object) -> bool:
    return value is None or type(value) in (bool, int, str)


def _scalar_key(value: AnswerScalar) -> tuple[str, AnswerScalar]:
    return (type(value).__name__, value)


def _snapshot(value: object) -> object:
    """Copy JSON data without preserving aliases or input key order."""
    if isinstance(value, Mapping) and all(type(k) is str for k in value):
        return {k: _snapshot(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_snapshot(v) for v in value]
    if (
        value is None
        or type(value) in (str, bool, int)
        or (type(value) is float and isfinite(value))
    ):
        return value
    raise ValueError("visible must contain only finite JSON data with string keys")


def _prepare(
    cases: Iterable[SharedPlanCase],
) -> list[tuple[str, object, dict[str, bool | None], dict[str, AnswerScalar], str | None]]:
    if isinstance(cases, (str, bytes, Mapping)) or not isinstance(cases, Iterable):
        raise ValueError("cases must be an iterable of SharedPlanCase")

    seen: set[str] = set()
    prepared: list[
        tuple[str, object, dict[str, bool | None], dict[str, AnswerScalar], str | None]
    ] = []
    for case in cases:
        if (
            not isinstance(case, SharedPlanCase)
            or type(case.case_id) is not str
            or not case.case_id.strip()
        ):
            raise ValueError("each SharedPlanCase needs a nonempty string case_id")
        if case.case_id in seen:
            raise ValueError("duplicate case_id")
        seen.add(case.case_id)

        if not isinstance(case.visible, Mapping):
            raise ValueError("visible must be a mapping")
        visible_snap = _snapshot(case.visible)

        if not isinstance(case.acceptable, Mapping):
            raise ValueError("acceptable must be a mapping")
        acceptable = dict(case.acceptable)
        if not acceptable:
            raise ValueError("acceptable must contain at least one plan")
        if any(type(p) is not str or not p.strip() for p in acceptable):
            raise ValueError("plan names must be nonempty strings")
        if any(v is not None and type(v) is not bool for v in acceptable.values()):
            raise ValueError("acceptable values must be bool or None")

        if not isinstance(case.answers, Mapping):
            raise ValueError("answers must be a mapping")
        answers = dict(case.answers)
        if any(type(q) is not str or not q.strip() for q in answers):
            raise ValueError("question names must be nonempty strings")
        if any(not _is_answer_scalar(a) for a in answers.values()):
            raise ValueError("answers must be bool, int, str, or None")

        hist = case.historical_choice
        if hist is not None:
            if type(hist) is not str or hist not in acceptable:
                raise ValueError("historical_choice must be None or a key in acceptable")

        prepared.append((case.case_id, visible_snap, acceptable, answers, hist))

    if not prepared:
        raise ValueError("provide at least one case")
    return prepared


def _solve_group_dp(
    question_menu: tuple[str, ...],
    group_answers: list[dict[str, AnswerScalar]],
    leaf_fn: Callable[[tuple[int, ...]], int],
    max_questions: int,
) -> list[int]:
    """Solve exact Bellman DP for best adaptive questioning tree across budgets 0..max_questions."""
    root_idxs = tuple(range(len(group_answers)))
    leaf_cache: dict[tuple[int, ...], int] = {}
    dp_cache: dict[tuple[tuple[int, ...], int], int] = {}

    def leaf_score(idxs: tuple[int, ...]) -> int:
        cached = leaf_cache.get(idxs)
        if cached is None:
            cached = leaf_fn(idxs)
            leaf_cache[idxs] = cached
        return cached

    def dp(idxs: tuple[int, ...], budget: int) -> int:
        if budget == 0:
            return leaf_score(idxs)
        state = (idxs, budget)
        cached = dp_cache.get(state)
        if cached is not None:
            return cached

        best = dp(idxs, budget - 1)
        target = len(idxs)
        if best < target and question_menu:
            for q in question_menu:
                branches: dict[tuple[str, AnswerScalar], list[int]] = {}
                for i in idxs:
                    v = group_answers[i][q]
                    branches.setdefault(_scalar_key(v), []).append(i)
                if len(branches) <= 1:
                    continue
                total = sum(
                    dp(tuple(branch_idxs), budget - 1)
                    for branch_idxs in branches.values()
                )
                if total > best:
                    best = total
                    if best == target:
                        break

        dp_cache[state] = best
        return best

    return [dp(root_idxs, k) for k in range(max_questions + 1)]


def _shared_bounds(plan_menu, question_menu, group_acc, group_ans, max_questions):
    """Verified and optimistic wins at each budget for one indistinguishable group."""
    shared_lower = _solve_group_dp(
        question_menu,
        group_ans,
        lambda idxs, pm=plan_menu, ga=group_acc: max(
            sum(ga[i][p] is True for i in idxs) for p in pm
        ),
        max_questions,
    )
    shared_upper = _solve_group_dp(
        question_menu,
        group_ans,
        lambda idxs, pm=plan_menu, ga=group_acc: max(
            sum(ga[i][p] is not False for i in idxs) for p in pm
        ),
        max_questions,
    )
    return shared_lower, shared_upper


def _observation_key(visible, acceptable, answers):
    """Two requests can be distinguished by the available menus, never their grades."""
    return json.dumps(visible, sort_keys=True), tuple(sorted(acceptable)), tuple(sorted(answers))


def synthesize_shared_plan(
    cases: Iterable[SharedPlanCase],
    *,
    max_questions: int = 3,
) -> dict:
    """Compare shared acceptable plan intersection against single-choice habit mimicry across budgets 0..K.

    Partitions indistinguishable cold-start cases by observable visible JSON, sorted plan menu,
    and sorted question menu. Within each equivalence group and adaptive question tree leaf,
    shared plan selection picks one common plan maximizing verified acceptable coverage, whereas
    habit mimicry picks one common plan matching archived single human choices.
    """
    if type(max_questions) is not int or max_questions < 0:
        raise ValueError("max_questions must be a nonnegative integer")

    prepared = _prepare(cases)

    equiv_groups: dict[
        tuple[str, tuple[str, ...], tuple[str, ...]],
        tuple[list[dict[str, bool | None]], list[dict[str, AnswerScalar]], list[str | None]],
    ] = {}
    for _, visible_snap, acceptable, answers, hist in prepared:
        equiv_key = _observation_key(visible_snap, acceptable, answers)
        group_acc, group_ans, group_hist = equiv_groups.setdefault(equiv_key, ([], [], []))
        group_acc.append(acceptable)
        group_ans.append(answers)
        group_hist.append(hist)

    rows = [
        dict(
            budget=k,
            shared_plan_bound=dict(lower_wins=0, upper_wins=0),
            habit_mimicry_bound=dict(lower_wins=0, upper_wins=0),
            solved_groups=0,
        )
        for k in range(max_questions + 1)
    ]

    zero_ask_solved_groups = 0
    habit_false_conflicts_eliminated = 0
    solvable_within_budget_groups = 0
    unsolvable_or_unknown_groups = 0
    zero_ask_shared_plans: list[dict[str, object]] = []
    by_group: list[dict[str, object]] = []

    for group_index, ((_, plan_menu, question_menu), (group_acc, group_ans, group_hist)) in enumerate(
        equiv_groups.items()
    ):
        group_size = len(group_acc)
        root_idxs = tuple(range(group_size))

        common_verified = [
            p for p in plan_menu if all(group_acc[i][p] is True for i in root_idxs)
        ]
        distinct_hist = sorted({h for h in group_hist if h is not None})

        if common_verified:
            zero_ask_solved_groups += 1
            zero_ask_shared_plans.append(
                {
                    "group_index": group_index,
                    "size": group_size,
                    "shared_plans": common_verified,
                    "distinct_historical_choices": distinct_hist,
                }
            )

        shared_lower, shared_upper = _shared_bounds(
            plan_menu, question_menu, group_acc, group_ans, max_questions
        )
        mimicry_lower = _solve_group_dp(
            question_menu,
            group_ans,
            lambda idxs, pm=plan_menu, gh=group_hist: max(
                sum(gh[i] == p for i in idxs) for p in pm
            ),
            max_questions,
        )
        mimicry_upper = _solve_group_dp(
            question_menu,
            group_ans,
            lambda idxs, pm=plan_menu, gh=group_hist: max(
                sum(gh[i] is None or gh[i] == p for i in idxs) for p in pm
            ),
            max_questions,
        )

        worst_case_questions_needed = next(
            (k for k, wins in enumerate(shared_lower) if wins == group_size),
            None,
        )
        habit_mimicry_questions_needed = next(
            (k for k, wins in enumerate(mimicry_lower) if wins == group_size),
            None,
        )

        if worst_case_questions_needed is not None:
            solvable_within_budget_groups += 1
        else:
            unsolvable_or_unknown_groups += 1

        group_budget_rows: list[dict[str, object]] = []
        for k in range(max_questions + 1):
            rows[k]["shared_plan_bound"]["lower_wins"] += shared_lower[k]
            rows[k]["shared_plan_bound"]["upper_wins"] += shared_upper[k]
            rows[k]["habit_mimicry_bound"]["lower_wins"] += mimicry_lower[k]
            rows[k]["habit_mimicry_bound"]["upper_wins"] += mimicry_upper[k]
            if shared_lower[k] == group_size:
                rows[k]["solved_groups"] += 1
            group_budget_rows.append(
                {
                    "budget": k,
                    "shared_plan_bound": {
                        "lower_wins": shared_lower[k],
                        "upper_wins": shared_upper[k],
                    },
                    "habit_mimicry_bound": {
                        "lower_wins": mimicry_lower[k],
                        "upper_wins": mimicry_upper[k],
                    },
                }
            )

        obs_idxs = [i for i in root_idxs if group_hist[i] is not None]
        if obs_idxs:
            obs_shared = max(sum(group_acc[i][p] is True for i in obs_idxs) for p in plan_menu)
            obs_mimic = max(sum(group_hist[i] == p for i in obs_idxs) for p in plan_menu)
            habit_false_conflicts_eliminated += max(0, obs_shared - obs_mimic)

        by_group.append(
            {
                "group_index": group_index,
                "size": group_size,
                "shared_plans": common_verified,
                "distinct_historical_choices": distinct_hist,
                "worst_case_questions_needed": worst_case_questions_needed,
                "habit_mimicry_questions_needed": habit_mimicry_questions_needed,
                "by_budget": group_budget_rows,
            }
        )

    return {
        "cases": len(prepared),
        "groups": len(equiv_groups),
        "zero_ask_solved_groups": zero_ask_solved_groups,
        "habit_false_conflicts_eliminated": habit_false_conflicts_eliminated,
        "solvable_within_budget_groups": solvable_within_budget_groups,
        "unsolvable_or_unknown_groups": unsolvable_or_unknown_groups,
        "zero_ask_shared_plans": zero_ask_shared_plans,
        "by_group": by_group,
        "by_budget": rows,
    }
