"""Categorical intervention budgets, adaptive tree policy bounds, and disagreement observability."""

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from itertools import combinations
import json
from math import comb, isfinite

AnswerScalar = bool | int | str | None


@dataclass(frozen=True)
class InterventionCase:
    """Only visible and the question names may be known before asking."""

    case_id: str
    visible: Mapping[str, object]
    answers: Mapping[str, AnswerScalar]
    group_id: str | None = None


@dataclass(frozen=True)
class ItemDecisionComparison:
    """Paired variant choices on one item with an optional reference label."""

    unit_id: str
    item_id: str
    variant_a: bool | int | str
    variant_b: bool | int | str
    reference: bool | int | str | None = None


def _is_choice_scalar(value: object) -> bool:
    return type(value) in (bool, int, str)


def _is_answer_scalar(value: object) -> bool:
    return value is None or type(value) in (bool, int, str)


def _scalar_key(value: AnswerScalar) -> tuple[str, AnswerScalar]:
    return (type(value).__name__, value)


def _snapshot(value):
    """Copy JSON data without preserving aliases or input key order."""
    if isinstance(value, Mapping) and all(type(k) is str for k in value):
        return {k: _snapshot(value[k]) for k in sorted(value)}
    if isinstance(value, list):
        return [_snapshot(v) for v in value]
    if value is None or type(value) in (str, bool, int) or (type(value) is float and isfinite(value)):
        return value
    raise ValueError("visible must contain only finite JSON data with string keys")


def _prepare(cases, max_interventions, max_replays):
    if isinstance(cases, (str, bytes)) or not isinstance(cases, Iterable):
        raise ValueError("cases must be an iterable of InterventionCase")
    seen = set()
    prepared = []
    count = 0
    for case in cases:
        if not isinstance(case, InterventionCase) or type(case.case_id) is not str or not case.case_id.strip():
            raise ValueError("each InterventionCase needs a nonempty string case_id")
        if case.case_id in seen:
            raise ValueError("duplicate case_id")
        seen.add(case.case_id)
        group_id = case.case_id if case.group_id is None else case.group_id
        if type(group_id) is not str or not group_id.strip():
            raise ValueError("group_id must be a nonempty string or None")
        if not isinstance(case.visible, Mapping) or not isinstance(case.answers, Mapping):
            raise ValueError("visible and answers must be mappings")
        answers = dict(case.answers)
        if any(type(q) is not str or not q.strip() for q in answers):
            raise ValueError("question names must be nonempty strings")
        if any(not _is_answer_scalar(a) for a in answers.values()):
            raise ValueError("answers must be bool, int, str, or None")

        known = tuple(sorted(q for q, a in answers.items() if a is not None))
        for size in range(min(max_interventions, len(known)) + 1):
            count += comb(len(known), size)
            if count > max_replays:
                raise ValueError("truthful subsets exceed max_replays across cases")
        prepared.append((case.case_id, group_id, _snapshot(case.visible), answers, known))
    if not prepared:
        raise ValueError("provide at least one case")
    return prepared


def _ask(visible, answers, select, limit):
    remaining = tuple(sorted(answers))
    history = {}
    while remaining and len(history) < limit:
        name = select(deepcopy(visible), remaining, history.copy())
        if name is None:
            break
        if type(name) is not str or name not in remaining:
            raise ValueError("select must return a remaining question or None")
        history[name] = answers[name]
        remaining = tuple(q for q in remaining if q != name)
    return tuple(history)


def _group_tree_bounds(menu, group_answers, group_grades, max_interventions):
    """Solve exact Bellman DP for best deterministic adaptive policy at budgets 0..K."""
    root_idxs = tuple(range(len(group_answers)))

    def solve_mode(optimistic: bool) -> list[int]:
        cache: dict[tuple[tuple[int, ...], frozenset[str], int], int] = {}

        def dp(idxs: tuple[int, ...], asked: frozenset[str], budget: int) -> int:
            state = (idxs, asked, budget)
            cached = cache.get(state)
            if cached is not None:
                return cached
            ordered_asked = tuple(sorted(asked))
            best = 0
            for i in idxs:
                ans_i = group_answers[i]
                rev = tuple(q for q in ordered_asked if ans_i[q] is not None)
                res = group_grades[i][rev]
                best += (res is not False) if optimistic else (res is True)
            if budget > 0 and len(asked) < len(menu):
                for q in menu:
                    if q in asked:
                        continue
                    branches: dict[tuple[str, AnswerScalar], list[int]] = {}
                    for i in idxs:
                        v = group_answers[i][q]
                        branches.setdefault(_scalar_key(v), []).append(i)
                    if len(branches) == 1 and ("NoneType", None) in branches:
                        continue
                    next_asked = asked | {q}
                    total = sum(
                        dp(tuple(branch_idxs), next_asked, budget - 1)
                        for branch_idxs in branches.values()
                    )
                    if total > best:
                        best = total
            cache[state] = best
            return best

        return [dp(root_idxs, frozenset(), k) for k in range(max_interventions + 1)]

    return list(zip(solve_mode(False), solve_mode(True)))


def evaluate_intervention_budget(
    cases: Iterable[InterventionCase],
    replay: Callable[[dict, dict[str, bool | int | str]], object],
    select: Callable[[dict, tuple[str, ...], dict[str, AnswerScalar]], str | None],
    *,
    grade: Callable[[str, object], bool | None] | None = None,
    max_interventions: int = 3,
    max_replays: int = 10_000,
) -> dict:
    """Count whole-case wins and exact adaptive tree policy bounds across budgets 0..K.

    Supports boolean, integer, and string intervention answers alongside None for
    unavailable answers. Freezes selector paths before grading any case, computes
    exact Bellman bounds per observable equivalence group, and extracts recurring
    minimum-size rescue motifs across distinct group identifiers.
    """
    if type(max_interventions) is not int or max_interventions < 0:
        raise ValueError("max_interventions must be a nonnegative integer")
    if type(max_replays) is not int or max_replays < 1:
        raise ValueError("max_replays must be a positive integer")
    if not callable(replay) or not callable(select):
        raise ValueError("replay and select must be callable")
    if grade is not None and not callable(grade):
        raise ValueError("grade must be callable or None")
    prepared = _prepare(cases, max_interventions, max_replays)
    # Freeze all choices before grading even the first case.
    paths = [_ask(v, a, select, max_interventions) for _, _, v, a, _ in prepared]

    counts = dict(wins=0, losses=0, unknown=0, gains=0)
    rows = [
        dict(
            budget=k,
            hindsight=counts.copy(),
            adaptive_tree_bound=dict(lower_wins=0, upper_wins=0),
            selector=dict(counts, regressions=0, asks=0, unanswered=0),
        )
        for k in range(max_interventions + 1)
    ]
    histogram = {str(k): 0 for k in range(max_interventions + 1)}
    censored = unresolved = replays = 0
    equiv_groups: dict[tuple[str, tuple[str, ...]], tuple[list[dict], list[dict]]] = {}
    motif_cases: dict[tuple[str, ...], int] = {}
    motif_groups: dict[tuple[str, ...], set[str]] = {}
    outcome = {True: "wins", False: "losses", None: "unknown"}

    for (case_id, group_id, visible, answers, known), path in zip(prepared, paths):
        grades = {}
        first_win = first_unknown = max_interventions + 1
        for size in range(min(len(known), max_interventions) + 1):
            for subset in combinations(known, size):
                prediction = replay(deepcopy(visible), {q: answers[q] for q in subset})
                result = prediction if grade is None else grade(case_id, prediction)
                if result is not None and type(result) is not bool:
                    raise ValueError("grade or direct replay must return bool or None")
                grades[subset] = result
                if result is True:
                    first_win = min(first_win, size)
                elif result is None:
                    first_unknown = min(first_unknown, size)
        replays += len(grades)

        menu = tuple(sorted(answers))
        equiv_key = (json.dumps(visible, sort_keys=True), menu)
        group_answers, group_grades = equiv_groups.setdefault(equiv_key, ([], []))
        group_answers.append(answers)
        group_grades.append(grades)

        if first_unknown < first_win:
            unresolved += 1
        elif first_win <= max_interventions:
            histogram[str(first_win)] += 1
        else:
            censored += 1

        baseline = grades[()]
        if baseline is False and first_win <= max_interventions and first_win <= first_unknown:
            for subset in combinations(known, first_win):
                if grades[subset] is True:
                    motif_cases[subset] = motif_cases.get(subset, 0) + 1
                    motif_groups.setdefault(subset, set()).add(group_id)

        for k, row in enumerate(rows):
            best = True if first_win <= k else None if first_unknown <= k else False
            hindsight = row["hindsight"]
            hindsight[outcome[best]] += 1
            hindsight["gains"] += baseline is False and best is True

            asked = path[:k]
            revealed = tuple(sorted(q for q in asked if answers[q] is not None))
            actual = grades[revealed]
            selector = row["selector"]
            selector[outcome[actual]] += 1
            selector["gains"] += baseline is False and actual is True
            selector["regressions"] += baseline is True and actual is False
            selector["asks"] += len(asked)
            selector["unanswered"] += len(asked) - len(revealed)

    for (_, menu), (group_answers, group_grades) in equiv_groups.items():
        bounds = _group_tree_bounds(menu, group_answers, group_grades, max_interventions)
        for k, (low, high) in enumerate(bounds):
            rows[k]["adaptive_tree_bound"]["lower_wins"] += low
            rows[k]["adaptive_tree_bound"]["upper_wins"] += high

    recurring_motifs = [
        dict(
            questions=list(q_tuple),
            size=len(q_tuple),
            cases_rescued=motif_cases[q_tuple],
            groups_rescued=len(groups_set),
        )
        for q_tuple, groups_set in motif_groups.items()
        if len(groups_set) >= 2
    ]
    recurring_motifs.sort(
        key=lambda m: (-m["groups_rescued"], -m["cases_rescued"], m["size"], tuple(m["questions"]))
    )

    return dict(
        cases=len(prepared),
        groups=len(equiv_groups),
        singleton_groups=sum(len(ans_list) == 1 for ans_list, _ in equiv_groups.values()),
        replays=replays,
        minimum_histogram=histogram,
        censored=censored,
        unresolved=unresolved,
        by_budget=rows,
        recurring_motifs=recurring_motifs,
    )


def audit_disagreement_observability(
    decisions: Iterable[ItemDecisionComparison],
    *,
    active_choices: Iterable[bool | int | str] | None = None,
    holdout_units: int | None = None,
    min_observability_rate: float = 0.25,
    min_projected_labelled_disagreements: float = 10.0,
    max_unlabelled_expansion_share: float = 0.50,
) -> dict:
    """Check whether sparse item labels can arbitrate disagreements before reading holdout."""
    if holdout_units is not None and (type(holdout_units) is not int or holdout_units < 1):
        raise ValueError("holdout_units must be a positive integer or None")
    if (
        type(min_observability_rate) not in (int, float)
        or not isfinite(min_observability_rate)
        or not (0.0 <= min_observability_rate <= 1.0)
    ):
        raise ValueError("min_observability_rate must be a finite number in [0, 1]")
    if (
        type(min_projected_labelled_disagreements) not in (int, float)
        or not isfinite(min_projected_labelled_disagreements)
        or min_projected_labelled_disagreements < 0.0
    ):
        raise ValueError("min_projected_labelled_disagreements must be a finite nonnegative number")
    if (
        type(max_unlabelled_expansion_share) not in (int, float)
        or not isfinite(max_unlabelled_expansion_share)
        or not (0.0 <= max_unlabelled_expansion_share <= 1.0)
    ):
        raise ValueError("max_unlabelled_expansion_share must be a finite number in [0, 1]")

    active_keys: set[tuple[str, AnswerScalar]] | None = None
    if active_choices is not None:
        if isinstance(active_choices, (str, bytes)) or not isinstance(active_choices, Iterable):
            raise ValueError("active_choices must be an iterable of bool, int, or str")
        active_keys = set()
        for choice in active_choices:
            if not _is_choice_scalar(choice):
                raise ValueError("active_choices items must be bool, int, or str")
            active_keys.add(_scalar_key(choice))

    if isinstance(decisions, (str, bytes)) or not isinstance(decisions, Iterable):
        raise ValueError("decisions must be an iterable of ItemDecisionComparison")

    seen_pairs: set[tuple[str, str]] = set()
    units: set[str] = set()
    disagree_units: set[str] = set()
    total_items = labelled_items = 0
    disagreement_items = labelled_disagreements = unlabelled_disagreements = 0
    variant_a_matches = variant_b_matches = neither_matches = 0
    a_unlabelled_claims = b_unlabelled_claims = 0

    for item in decisions:
        if not isinstance(item, ItemDecisionComparison):
            raise ValueError("each decision must be an ItemDecisionComparison")
        if type(item.unit_id) is not str or not item.unit_id.strip():
            raise ValueError("unit_id must be a nonempty string")
        if type(item.item_id) is not str or not item.item_id.strip():
            raise ValueError("item_id must be a nonempty string")
        pair = (item.unit_id, item.item_id)
        if pair in seen_pairs:
            raise ValueError("duplicate (unit_id, item_id)")
        seen_pairs.add(pair)
        if not _is_choice_scalar(item.variant_a) or not _is_choice_scalar(item.variant_b):
            raise ValueError("variant_a and variant_b must be bool, int, or str")
        if not _is_answer_scalar(item.reference):
            raise ValueError("reference must be bool, int, str, or None")

        units.add(item.unit_id)
        total_items += 1
        if item.reference is not None:
            labelled_items += 1

        key_a = _scalar_key(item.variant_a)
        key_b = _scalar_key(item.variant_b)
        if key_a != key_b:
            disagreement_items += 1
            disagree_units.add(item.unit_id)
            if item.reference is not None:
                labelled_disagreements += 1
                key_ref = _scalar_key(item.reference)
                if key_a == key_ref:
                    variant_a_matches += 1
                elif key_b == key_ref:
                    variant_b_matches += 1
                else:
                    neither_matches += 1
            else:
                unlabelled_disagreements += 1
                if active_keys is not None:
                    a_active = key_a in active_keys
                    b_active = key_b in active_keys
                    if a_active and not b_active:
                        a_unlabelled_claims += 1
                    elif b_active and not a_active:
                        b_unlabelled_claims += 1

    if total_items == 0:
        raise ValueError("provide at least one decision")

    total_units = len(units)
    disagreement_units = len(disagree_units)
    label_coverage_rate = labelled_items / total_items
    disagreement_observability_rate = (
        labelled_disagreements / disagreement_items if disagreement_items > 0 else 1.0
    )

    if active_keys is not None:
        variant_a_unlabelled_claims: int | None = a_unlabelled_claims
        variant_b_unlabelled_claims: int | None = b_unlabelled_claims
        unlabelled_claim_asymmetry: int | None = abs(b_unlabelled_claims - a_unlabelled_claims)
        unlabelled_expansion_share: float | None = (
            unlabelled_claim_asymmetry / disagreement_items if disagreement_items > 0 else 0.0
        )
    else:
        variant_a_unlabelled_claims = None
        variant_b_unlabelled_claims = None
        unlabelled_claim_asymmetry = None
        unlabelled_expansion_share = None

    if holdout_units is not None:
        projected_holdout_disagreement_units: float | None = holdout_units * (
            disagreement_units / total_units
        )
        projected_holdout_labelled_disagreements: float | None = holdout_units * (
            labelled_disagreements / total_units
        )
    else:
        projected_holdout_disagreement_units = None
        projected_holdout_labelled_disagreements = None

    reasons: list[str] = []
    if disagreement_items == 0:
        reasons.append("NO_DISAGREEMENTS")
    else:
        if disagreement_observability_rate < min_observability_rate:
            reasons.append("SPARSE_DISAGREEMENT_LABELS")
        if (
            active_keys is not None
            and unlabelled_expansion_share is not None
            and unlabelled_expansion_share > max_unlabelled_expansion_share
        ):
            reasons.append("UNPENALIZED_UNLABELLED_EXPANSION")
        if (
            holdout_units is not None
            and projected_holdout_labelled_disagreements is not None
            and projected_holdout_labelled_disagreements < min_projected_labelled_disagreements
        ):
            reasons.append("UNDERPOWERED_HOLDOUT_ARBITRATION")

    holdout_can_arbitrate = len(reasons) == 0
    if disagreement_items == 0:
        recommendation = "variants_identical_on_sample"
    elif not holdout_can_arbitrate:
        recommendation = "audit_open_disagreements_before_holdout"
    else:
        recommendation = "holdout_arbitration_informative"

    return dict(
        total_units=total_units,
        total_items=total_items,
        labelled_items=labelled_items,
        label_coverage_rate=label_coverage_rate,
        disagreement_items=disagreement_items,
        disagreement_units=disagreement_units,
        labelled_disagreements=labelled_disagreements,
        unlabelled_disagreements=unlabelled_disagreements,
        disagreement_observability_rate=disagreement_observability_rate,
        variant_a_matches_reference=variant_a_matches,
        variant_b_matches_reference=variant_b_matches,
        neither_matches_reference=neither_matches,
        variant_a_unlabelled_claims=variant_a_unlabelled_claims,
        variant_b_unlabelled_claims=variant_b_unlabelled_claims,
        unlabelled_claim_asymmetry=unlabelled_claim_asymmetry,
        unlabelled_expansion_share=unlabelled_expansion_share,
        projected_holdout_disagreement_units=projected_holdout_disagreement_units,
        projected_holdout_labelled_disagreements=projected_holdout_labelled_disagreements,
        reasons=reasons,
        holdout_can_arbitrate=holdout_can_arbitrate,
        recommendation=recommendation,
    )
