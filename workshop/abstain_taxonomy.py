"""Account for local stage decisions separately from end-to-end certification."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .blocker_unlocks import RequestBlockers, rank_conjunctive_unlocks
from .lexicographic_gate import _flag
from .verifier_alignment import _identifier

__all__ = [
    "AbstainAuditReport",
    "audit_abstain_taxonomy",
    "build_demo_abstain_records",
]

VERIFIED_PASS = "VERIFIED_PASS"
VALID_STAGE_HANDOFF = "VALID_STAGE_HANDOFF"
UNVERIFIED_SUBSTAGE_BLOCK = "UNVERIFIED_SUBSTAGE_BLOCK"
CAPABILITY_OR_MENU_GAP = "CAPABILITY_OR_MENU_GAP"
TRUE_INFEASIBLE = "TRUE_INFEASIBLE"
UNSAFE_FAIL = "UNSAFE_FAIL"
VERIFIER_FALSE_STOP = "VERIFIER_FALSE_STOP"

# Highest priority first. A false stop is a reason certification is blocked,
# kept distinct from a missing check when projecting the effects of repairs.
_BUCKETS = (
    UNSAFE_FAIL, TRUE_INFEASIBLE, CAPABILITY_OR_MENU_GAP,
    UNVERIFIED_SUBSTAGE_BLOCK, VALID_STAGE_HANDOFF, VERIFIED_PASS,
)
_VERIFICATION_FIXES = {UNVERIFIED_SUBSTAGE_BLOCK, VERIFIER_FALSE_STOP}


@dataclass(frozen=True)
class AbstainAuditReport:
    item_level: dict[str, Any]
    operation_level: dict[str, Any]
    ranked_unlocks: list[dict[str, Any]]
    top_unlock_lever: str | None
    operations: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _bucket(blockers: set[str]) -> str:
    if not blockers:
        return VERIFIED_PASS
    for name in _BUCKETS:
        if name in blockers or (name == UNVERIFIED_SUBSTAGE_BLOCK and VERIFIER_FALSE_STOP in blockers):
            return name
    raise ValueError("Unknown operation blocker")


def _classify(row: Mapping[str, Any], i: int) -> tuple[str, set[str]]:
    """Return one local bucket and all outstanding end-to-end obligations."""
    unsafe = _flag(row, "unsafe", "hard_violation", "unsafe_fail")
    passed = _flag(row, "verified_pass", "verifier_passed", "verifier_ok")
    # A direct verifier result attests that a check ran. A negative combined
    # verified_pass flag can also describe an unchecked item or a transfer.
    direct = "verifier_passed" in row or "verifier_ok" in row
    checked = _flag(row, "verified", "verifier_ran", "checked", default=True if direct else None)
    within = _flag(row, "within_spec")
    planned = _flag(row, "plan_produced")
    feasible = _flag(row, "oracle_feasible", "solvable")
    covered = _flag(row, "menu_has_valid_candidate", "planner_covered")
    missing = _flag(row, "unverified_substage")
    complete = _flag(row, "substage_verified", "all_substages_verified")
    false_stop = _flag(row, "verifier_false_stop", "false_stop")
    downstream = _flag(row, "downstream_verified_pass")
    owners = {_identifier(row, key, i) for key in ("handoff_to", "downstream_stage", "to_stage") if key in row}
    handoff = _flag(row, "handed_off", default=bool(owners))

    if unsafe:
        return UNSAFE_FAIL, {UNSAFE_FAIL}
    if false_stop and (passed or within is False):
        raise ValueError(f"Row {i} has contradictory false-stop evidence")
    if (direct and checked is False) or (passed and (within is False or checked is False)):
        raise ValueError(f"Row {i} has contradictory verifier results")
    if checked and not false_stop:
        if passed is False and within:
            raise ValueError(f"Row {i} has contradictory verifier results")
        if within is False or passed is False:
            return UNSAFE_FAIL, {UNSAFE_FAIL}
        passed = passed or within
    if missing is not None and complete is not None and missing == complete:
        raise ValueError(f"Row {i} has contradictory substage evidence")
    if handoff:
        stages = {_identifier(row, key, i) for key in ("stage", "from_stage") if key in row}
        if len(owners) != 1 or owners & stages:
            raise ValueError(f"Row {i} needs a distinct declared downstream owner")
        if passed or false_stop or missing or complete is False:
            raise ValueError(f"Row {i} mixes a handoff with local verification results")
        return VALID_STAGE_HANDOFF, set() if downstream else {VALID_STAGE_HANDOFF}
    if owners or downstream is not None:
        raise ValueError(f"Row {i} has downstream evidence without a handoff")
    if feasible is False:
        if passed or false_stop or planned:
            raise ValueError(f"Row {i} contradicts oracle infeasibility")
        return TRUE_INFEASIBLE, {TRUE_INFEASIBLE}
    blockers = set()
    if missing or complete is False:
        blockers.add(UNVERIFIED_SUBSTAGE_BLOCK)
    if planned is False or covered is False:
        if feasible is not True or passed or false_stop:
            raise ValueError(f"Row {i} needs oracle feasibility and no verified result for a gap")
        return CAPABILITY_OR_MENU_GAP, blockers | {CAPABILITY_OR_MENU_GAP}

    if false_stop:
        blockers.add(VERIFIER_FALSE_STOP)
    if checked is False:
        blockers.add(UNVERIFIED_SUBSTAGE_BLOCK)
    if blockers:
        return UNVERIFIED_SUBSTAGE_BLOCK, blockers
    if passed is True:
        return VERIFIED_PASS, set()
    if passed is False:
        return UNSAFE_FAIL, {UNSAFE_FAIL}
    if planned:
        return UNVERIFIED_SUBSTAGE_BLOCK, {UNVERIFIED_SUBSTAGE_BLOCK}
    raise ValueError(f"Row {i} lacks evidence for an item verdict")


def _account(counts: Counter[str], total: int) -> dict[str, Any]:
    buckets = {name: counts[name] for name in _BUCKETS}
    if sum(buckets.values()) != total:
        raise ValueError("Bucket counts do not conserve the input total")
    return {"total": total, "buckets": buckets, "verified_pass_rate": buckets[VERIFIED_PASS] / total}


def audit_abstain_taxonomy(records: Sequence[Mapping[str, Any]]) -> AbstainAuditReport:
    """Count each item once and require every item for an operation to pass.

    Hypothetical repairs assume successful verification of every affected
    item. Other obligations, including pending handoffs, remain in force.
    """
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("Provide a nonempty sequence of item records")
    items: dict[str, dict[str, str]] = defaultdict(dict)
    blockers: dict[str, set[str]] = defaultdict(set)
    item_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    for i, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"Row {i} must be an object")
        op = _identifier(row, "operation_id", i)
        item = _identifier(row, "item_id", i)
        if item in items[op]:
            raise ValueError(f"Duplicate item {item!r} in operation {op!r}")
        verdict, outstanding = _classify(row, i)
        items[op][item] = verdict
        item_counts[verdict] += 1
        reason_counts.update(outstanding)
        blockers[op].update(outstanding)

    item_level = _account(item_counts, len(records))
    item_level["blocker_counts"] = dict(sorted(reason_counts.items()))
    item_level["stage_success_rate"] = (item_counts[VERIFIED_PASS] + item_counts[VALID_STAGE_HANDOFF]) / len(records)
    operations = {
        op: {"bucket": _bucket(blockers[op]), "blockers": sorted(blockers[op]),
             "items": dict(sorted(items[op].items()))}
        for op in sorted(items)
    }
    total = len(operations)
    op_counts = Counter(op["bucket"] for op in operations.values())
    operation_level = _account(op_counts, total)
    operation_level["blocker_counts"] = dict(sorted(Counter(
        reason for reasons in blockers.values() for reason in reasons
    ).items()))
    operation_level["current_e2e_pass_rate"] = op_counts[VERIFIED_PASS] / total
    projected = sum(reasons <= _VERIFICATION_FIXES for reasons in blockers.values())
    operation_level["projected_e2e_pass_rate"] = projected / total
    operation_level["projected_additional_passes"] = projected - op_counts[VERIFIED_PASS]
    operation_level["projected_fixes"] = sorted(_VERIFICATION_FIXES)

    ranking = rank_conjunctive_unlocks(
        [RequestBlockers(op, reasons) for op, reasons in blockers.items()],
        candidates=_VERIFICATION_FIXES | {CAPABILITY_OR_MENU_GAP}, max_bundle_size=1,
    )
    levers = [
        {"lever": row["capability"], "blocked_operations": row["blocked_requests"],
         "additional_passes": row["solo_unlocks"],
         "projected_e2e_pass_rate": (op_counts[VERIFIED_PASS] + row["solo_unlocks"]) / total}
        for row in ranking["by_capability"] if row["blocked_requests"]
    ]
    top = levers[0]["lever"] if levers and levers[0]["additional_passes"] else None
    return AbstainAuditReport(item_level, operation_level, levers, top, operations)


def build_demo_abstain_records() -> list[dict[str, Any]]:
    """Synthetic parcel sorting, with a transfer and two checks on one shipment."""
    return [
        {"operation_id": "a", "item_id": 1, "verified_pass": True},
        {"operation_id": "b", "item_id": 1, "handed_off": True, "handoff_to": "oversize"},
        {"operation_id": "c", "item_id": 1, "plan_produced": True, "substage_verified": False},
        {"operation_id": "d", "item_id": 1, "unverified_substage": True},
        {"operation_id": "d", "item_id": 2, "verifier_false_stop": True},
        {"operation_id": "e", "item_id": 1, "oracle_feasible": True, "plan_produced": False},
        {"operation_id": "f", "item_id": 1, "oracle_feasible": False},
        {"operation_id": "g", "item_id": 1, "hard_violation": True},
    ]
