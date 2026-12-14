"""Matched equal-size batch controls, coupled multi-category edit-debt bounds, and possible-versus-confirmed option separation."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations


def _validate_nonempty_str(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _validate_nonneg_int(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be an integer >= 0")
    return value


def _validate_pos_int(value: object, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be an integer >= 1")
    return value


def _dedup_nonempty_strings(values: object, label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{label} must be an iterable of nonempty strings")
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in values:
        item = _validate_nonempty_str(raw, label)
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


@dataclass(frozen=True)
class ArmOutcome:
    """Whole-request outcome on one batching arm under a fixed obligation denominator.

    ``verified_win`` is ``True`` when the entire request is independently verified
    complete, ``False`` on known failure, and ``None`` when observation is incomplete.
    When ``decisions_used`` is ``None``, budget compliance is unmeasured so even a
    ``verified_win=True`` outcome lands in the unresolved bucket ``U`` rather than
    verified budget-compliant wins ``W``.
    """

    verified_win: bool | None
    decisions_used: int | None = None
    matched: bool = True
    obligations_accounted: int | None = None

    def __post_init__(self) -> None:
        if self.verified_win is not None and type(self.verified_win) is not bool:
            raise ValueError("verified_win must be True, False, or None")
        if self.decisions_used is not None:
            _validate_nonneg_int(self.decisions_used, "decisions_used")
        if type(self.matched) is not bool:
            raise ValueError("matched must be a bool")
        if self.obligations_accounted is not None:
            _validate_nonneg_int(self.obligations_accounted, "obligations_accounted")


@dataclass(frozen=True)
class BatchControlCase:
    """Paired evaluation of one request across single-item, linked-group, and equal-size ordinary batch arms."""

    case_id: str
    total_obligations: int
    single_item: ArmOutcome
    linked_group: ArmOutcome
    ordinary_batch: ArmOutcome

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.case_id, "case_id")
        _validate_pos_int(self.total_obligations, "total_obligations")
        if not isinstance(self.single_item, ArmOutcome):
            raise ValueError("single_item must be an ArmOutcome")
        if not isinstance(self.linked_group, ArmOutcome):
            raise ValueError("linked_group must be an ArmOutcome")
        if not isinstance(self.ordinary_batch, ArmOutcome):
            raise ValueError("ordinary_batch must be an ArmOutcome")


def _classify_arm(arm: ArmOutcome, max_decisions: int) -> str:
    """Partition an arm outcome into disjoint states F, W, or U."""
    if (
        not arm.matched
        or arm.verified_win is False
        or (arm.decisions_used is not None and arm.decisions_used > max_decisions)
    ):
        return "F"
    if (
        arm.verified_win is True
        and arm.decisions_used is not None
        and arm.decisions_used <= max_decisions
    ):
        return "W"
    return "U"


def evaluate_linked_vs_ordinary_batch(
    cases: Iterable[BatchControlCase],
    *,
    max_decisions: int = 3,
) -> dict:
    """Compare a linked group against both single-item and matched equal-size ordinary batch controls.

    Each arm on each case is classified into three disjoint states (``W + F + U == cases``):
    - ``F`` (known failure): ``not arm.matched``, ``arm.verified_win is False``, or
      ``arm.decisions_used > max_decisions``. Known failures and budget overruns never
      enter ``U``.
    - ``W`` (verified win within budget): ``arm.matched``, ``arm.verified_win is True``,
      and ``arm.decisions_used is not None and arm.decisions_used <= max_decisions``.
      A ``verified_win=True`` record with ``decisions_used=None`` enters ``U`` because
      adherence to ``max_decisions`` was not observed.
    - ``U`` (unresolved potential win): remaining matched outcomes.

    Every arm that reports ``obligations_accounted`` must match ``case.total_obligations``
    so rejected or split items never shrink the request denominator. Returned summaries
    omit all ``case_id`` strings.
    """
    _validate_nonneg_int(max_decisions, "max_decisions")
    if isinstance(cases, (str, bytes, bytearray, Mapping)) or not isinstance(cases, Iterable):
        raise ValueError("cases must be an iterable of BatchControlCase")

    seen_ids: set[str] = set()
    prepared: list[BatchControlCase] = []
    for case in cases:
        if not isinstance(case, BatchControlCase):
            raise ValueError("each entry in cases must be a BatchControlCase")
        _validate_nonempty_str(case.case_id, "case_id")
        if case.case_id in seen_ids:
            raise ValueError("duplicate case_id in cases")
        seen_ids.add(case.case_id)
        _validate_pos_int(case.total_obligations, "total_obligations")
        for arm_name, arm in (
            ("single_item", case.single_item),
            ("linked_group", case.linked_group),
            ("ordinary_batch", case.ordinary_batch),
        ):
            if not isinstance(arm, ArmOutcome):
                raise ValueError(f"{arm_name} must be an ArmOutcome")
            if (
                arm.obligations_accounted is not None
                and arm.obligations_accounted != case.total_obligations
            ):
                raise ValueError(
                    f"{arm_name} obligations_accounted ({arm.obligations_accounted}) "
                    f"must equal total_obligations ({case.total_obligations})"
                )
        prepared.append(case)

    if not prepared:
        raise ValueError("provide at least one BatchControlCase")

    arm_names = ("single_item", "linked_group", "ordinary_batch")
    states_by_arm: dict[str, list[str]] = {name: [] for name in arm_names}
    unmatched_by_arm: dict[str, int] = {name: 0 for name in arm_names}
    total_obligations = 0

    for case in prepared:
        total_obligations += case.total_obligations
        for name in arm_names:
            arm = getattr(case, name)
            states_by_arm[name].append(_classify_arm(arm, max_decisions))
            if not arm.matched:
                unmatched_by_arm[name] += 1

    by_arm: dict[str, dict[str, int]] = {}
    for name in arm_names:
        arm_states = states_by_arm[name]
        by_arm[name] = {
            "verified_wins": sum(s == "W" for s in arm_states),
            "known_failures": sum(s == "F" for s in arm_states),
            "unresolved": sum(s == "U" for s in arm_states),
            "unmatched": unmatched_by_arm[name],
        }

    linked_states = states_by_arm["linked_group"]
    w_linked = by_arm["linked_group"]["verified_wins"]
    u_linked = by_arm["linked_group"]["unresolved"]

    comparisons: dict[str, dict[str, int]] = {}
    for ctrl_name in ("single_item", "ordinary_batch"):
        ctrl_states = states_by_arm[ctrl_name]
        w_ctrl = by_arm[ctrl_name]["verified_wins"]
        u_ctrl = by_arm[ctrl_name]["unresolved"]

        lower_net_wins = w_linked - w_ctrl - u_ctrl
        upper_net_wins = w_linked + u_linked - w_ctrl

        paired_resolved = gained = regressed = tied = unresolved_pairs = 0
        for s_link, s_ctrl in zip(linked_states, ctrl_states):
            if s_link == "U" or s_ctrl == "U":
                unresolved_pairs += 1
            else:
                paired_resolved += 1
                if s_link == "W" and s_ctrl == "F":
                    gained += 1
                elif s_link == "F" and s_ctrl == "W":
                    regressed += 1
                else:
                    tied += 1

        comparisons[ctrl_name] = {
            "lower_net_wins": lower_net_wins,
            "upper_net_wins": upper_net_wins,
            "paired_resolved": paired_resolved,
            "gained": gained,
            "regressed": regressed,
            "tied": tied,
            "unresolved_pairs": unresolved_pairs,
            "unmatched_controls": unmatched_by_arm[ctrl_name],
        }

    vs_single = comparisons["single_item"]
    vs_ordinary = comparisons["ordinary_batch"]
    w_single = by_arm["single_item"]["verified_wins"]
    u_single = by_arm["single_item"]["unresolved"]
    w_ord = by_arm["ordinary_batch"]["verified_wins"]
    u_ord = by_arm["ordinary_batch"]["unresolved"]
    if vs_single["lower_net_wins"] > 0 and vs_ordinary["lower_net_wins"] > 0:
        recommendation = "advance_linked_group"
    elif vs_ordinary["upper_net_wins"] <= 0 and w_ord >= w_single + u_single:
        recommendation = "prefer_ordinary_batch"
    elif vs_single["upper_net_wins"] <= 0 and w_single > w_ord + u_ord:
        recommendation = "prefer_single_item"
    else:
        recommendation = "resolve_unknowns_before_choosing"

    return {
        "cases": len(prepared),
        "total_obligations": total_obligations,
        "max_decisions": max_decisions,
        "by_arm": by_arm,
        "comparisons": comparisons,
        "recommendation": recommendation,
    }


def bound_coupled_edit_rescue(
    cases: Iterable[Mapping[str, int]],
    *,
    target_categories: Iterable[str],
    max_decisions: int = 3,
    question_cost: int = 1,
    declaration_cost: int = 0,
    max_edits_removed: int | None = None,
) -> dict:
    """Bound how many multi-category cases a prompt targeting a category subset can rescue."""
    _validate_nonneg_int(max_decisions, "max_decisions")
    _validate_nonneg_int(question_cost, "question_cost")
    _validate_nonneg_int(declaration_cost, "declaration_cost")
    if max_edits_removed is not None:
        _validate_nonneg_int(max_edits_removed, "max_edits_removed")

    target_tuple = _dedup_nonempty_strings(target_categories, "target_categories entry")
    if not target_tuple:
        raise ValueError("target_categories must contain at least one category")
    target_set = frozenset(target_tuple)

    if isinstance(cases, (str, bytes, bytearray, Mapping)) or not isinstance(cases, Iterable):
        raise ValueError("cases must be an iterable of category-to-count mappings")

    prepared_cases: list[dict[str, int]] = []
    category_totals: dict[str, int] = {}
    for raw_case in cases:
        if not isinstance(raw_case, Mapping):
            raise ValueError("each case must be a mapping from category name to edit count")
        clean_case: dict[str, int] = {}
        for raw_cat, raw_count in raw_case.items():
            cat = _validate_nonempty_str(raw_cat, "category name")
            count = _validate_nonneg_int(raw_count, f"edit count for {cat!r}")
            clean_case[cat] = count
            category_totals[cat] = category_totals.get(cat, 0) + count
        prepared_cases.append(clean_case)

    if not prepared_cases:
        raise ValueError("provide at least one case")

    pre_budget = max_decisions - declaration_cost
    post_ask_budget = max_decisions - declaration_cost - question_cost

    already_within_budget = 0
    max_rescuable_cases = 0
    blocked_by_question_cost_count = 0
    blocked_by_untouched_count = 0
    blocked_by_removal_cap = 0

    for case in prepared_cases:
        total_edits = sum(case.values())
        targeted_edits = sum(v for k, v in case.items() if k in target_set)
        untouched_edits = total_edits - targeted_edits

        if total_edits <= pre_budget:
            already_within_budget += 1
            continue

        removed = (
            targeted_edits
            if max_edits_removed is None
            else min(targeted_edits, max_edits_removed)
        )
        leftover = untouched_edits + (targeted_edits - removed)

        if post_ask_budget < 0:
            blocked_by_question_cost_count += 1
        elif leftover <= post_ask_budget:
            max_rescuable_cases += 1
        elif untouched_edits > post_ask_budget:
            blocked_by_untouched_count += 1
        else:
            blocked_by_removal_cap += 1

    return {
        "cases": len(prepared_cases),
        "max_decisions": max_decisions,
        "post_ask_budget": post_ask_budget,
        "already_within_budget": already_within_budget,
        "max_rescuable_cases": max_rescuable_cases,
        "blocked_by_question_cost": blocked_by_question_cost_count,
        "blocked_by_untouched_categories": blocked_by_untouched_count,
        "blocked_by_removal_cap": blocked_by_removal_cap,
        "total_edits_by_category": dict(sorted(category_totals.items())),
        "requires_coupled_question": blocked_by_untouched_count > 0,
    }


def _validate_action_or_none(value: object) -> str | None:
    if value is None:
        return None
    return _validate_nonempty_str(value, "decide_item return value")


def partition_possible_vs_confirmed(
    items: Iterable[str],
    confirmed_options: Iterable[str],
    possible_options: Iterable[str],
    decide_item: Callable[[str, frozenset[str]], str | None],
    *,
    max_supersets: int = 4096,
) -> dict:
    """Separate actions authorized by confirmed options from items held pending by unconfirmed possibilities."""
    if not callable(decide_item):
        raise ValueError("decide_item must be callable")
    _validate_pos_int(max_supersets, "max_supersets")

    if isinstance(items, (str, bytes, bytearray, Mapping)) or not isinstance(items, Iterable):
        raise ValueError("items must be an iterable of unique nonempty strings")
    item_list: list[str] = []
    seen_items: set[str] = set()
    for raw_item in items:
        clean_item = _validate_nonempty_str(raw_item, "item")
        if clean_item in seen_items:
            raise ValueError(f"duplicate item {clean_item!r} in items")
        seen_items.add(clean_item)
        item_list.append(clean_item)
    if not item_list:
        raise ValueError("items must not be empty")

    confirmed_set = frozenset(
        _dedup_nonempty_strings(confirmed_options, "confirmed_options entry")
    )
    possible_set = frozenset(
        _dedup_nonempty_strings(possible_options, "possible_options entry")
    )
    if not (confirmed_set <= possible_set):
        raise ValueError("confirmed_options must be a subset of possible_options")

    unconfirmed = sorted(possible_set - confirmed_set)
    if len(unconfirmed) >= max_supersets.bit_length():
        raise ValueError(
            f"2 ** len(possible_options - confirmed_options) exceeds max_supersets ({max_supersets})"
        )

    supersets = [
        confirmed_set | frozenset(subset)
        for size in range(len(unconfirmed) + 1)
        for subset in combinations(unconfirmed, size)
    ]

    authorized_actions: dict[str, str] = {}
    pending_held_by_possibilities: list[str] = []
    unclaimed: list[str] = []

    for item in item_list:
        decisions = [
            _validate_action_or_none(decide_item(item, superset))
            for superset in supersets
        ]
        decisions_at_confirmed = decisions[0]
        if all(d is None for d in decisions):
            unclaimed.append(item)
        elif decisions_at_confirmed is not None and all(
            d == decisions_at_confirmed for d in decisions
        ):
            authorized_actions[item] = decisions_at_confirmed
        else:
            pending_held_by_possibilities.append(item)

    return {
        "total_items": len(item_list),
        "authorized_count": len(authorized_actions),
        "pending_count": len(pending_held_by_possibilities),
        "unclaimed_count": len(unclaimed),
        "authorized_actions": authorized_actions,
        "pending_held_by_possibilities": pending_held_by_possibilities,
        "unclaimed": unclaimed,
        "supersets_checked": len(supersets),
    }
