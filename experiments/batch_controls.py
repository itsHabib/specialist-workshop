"""Run with python3 -m experiments.batch_controls. All cases are synthetic."""

from __future__ import annotations

from workshop.batch_controls import (
    ArmOutcome,
    BatchControlCase,
    bound_coupled_edit_rescue,
    evaluate_linked_vs_ordinary_batch,
    partition_possible_vs_confirmed,
)


HARD_COUPLED_EDIT_CASES: tuple[dict[str, int], ...] = (
    {"route_edits": 3, "schedule_edits": 1},
    {"route_edits": 3, "schedule_edits": 2},
    {"route_edits": 4, "schedule_edits": 1},
    {"route_edits": 2, "schedule_edits": 2},
    {"route_edits": 5, "schedule_edits": 2},
    {"route_edits": 3, "schedule_edits": 4},
    {"route_edits": 3, "schedule_edits": 5},
)

CONFIRMED_CHANNELS: tuple[str, ...] = ("email_digest",)
POSSIBLE_CHANNELS: tuple[str, ...] = ("email_digest", "pager_alert", "webhook_sync")
DEPENDENT_DISPATCH_TASKS: tuple[str, ...] = (
    "compile_daily_summary",
    "stamp_audit_receipt",
    "verify_recipient_roster",
    "escalation_policy",
    "delivery_ack_mode",
    "pager_oncall_handshake",
    "webhook_secret_rotation",
    "legacy_sms_archive",
)


def _build_throughput_only_digest_cases() -> list[BatchControlCase]:
    """12 four-item digest requests where batching helps only via throughput, not relational links."""
    cases: list[BatchControlCase] = []
    for idx in range(1, 13):
        case_id = f"digest-tie-{idx:02d}"
        if idx <= 3:
            # 3 easy requests where 1 default + 3 single-item decisions still finish within budget.
            cases.append(
                BatchControlCase(
                    case_id=case_id,
                    total_obligations=4,
                    single_item=ArmOutcome(verified_win=True, decisions_used=3, obligations_accounted=4),
                    linked_group=ArmOutcome(verified_win=True, decisions_used=1, obligations_accounted=4),
                    ordinary_batch=ArmOutcome(verified_win=True, decisions_used=1, obligations_accounted=4),
                )
            )
        elif idx <= 10:
            # 7 independent multi-sender requests: 1-item arm needs 4 decisions (>3), both 4-item arms win in 2.
            cases.append(
                BatchControlCase(
                    case_id=case_id,
                    total_obligations=4,
                    single_item=ArmOutcome(verified_win=True, decisions_used=4, obligations_accounted=4),
                    linked_group=ArmOutcome(verified_win=True, decisions_used=2, obligations_accounted=4),
                    ordinary_batch=ArmOutcome(verified_win=True, decisions_used=2, obligations_accounted=4),
                )
            )
        else:
            # 2 noisy requests failing across all three arms.
            cases.append(
                BatchControlCase(
                    case_id=case_id,
                    total_obligations=4,
                    single_item=ArmOutcome(verified_win=False, decisions_used=4, obligations_accounted=4),
                    linked_group=ArmOutcome(verified_win=False, decisions_used=3, obligations_accounted=4),
                    ordinary_batch=ArmOutcome(verified_win=False, decisions_used=3, obligations_accounted=4),
                )
            )
    return cases


def _build_relational_link_digest_cases() -> list[BatchControlCase]:
    """12 four-item sender-group digest requests with cross-item links and 1 incomplete observation."""
    cases: list[BatchControlCase] = []
    for idx in range(1, 13):
        case_id = f"digest-rel-{idx:02d}"
        if idx <= 3:
            # 3 easy requests solved within 3 decisions by every arm.
            cases.append(
                BatchControlCase(
                    case_id=case_id,
                    total_obligations=4,
                    single_item=ArmOutcome(verified_win=True, decisions_used=3, obligations_accounted=4),
                    linked_group=ArmOutcome(verified_win=True, decisions_used=1, obligations_accounted=4),
                    ordinary_batch=ArmOutcome(verified_win=True, decisions_used=2, obligations_accounted=4),
                )
            )
        elif idx <= 5:
            # 2 uniform requests where any 4-item batch beats 1-item budget overrun.
            cases.append(
                BatchControlCase(
                    case_id=case_id,
                    total_obligations=4,
                    single_item=ArmOutcome(verified_win=True, decisions_used=4, obligations_accounted=4),
                    linked_group=ArmOutcome(verified_win=True, decisions_used=2, obligations_accounted=4),
                    ordinary_batch=ArmOutcome(verified_win=True, decisions_used=2, obligations_accounted=4),
                )
            )
        elif idx <= 10:
            # 5 relationally coupled sender-thread requests: unlinked 4-item batch breaks shared thread rules.
            cases.append(
                BatchControlCase(
                    case_id=case_id,
                    total_obligations=4,
                    single_item=ArmOutcome(verified_win=True, decisions_used=4, obligations_accounted=4),
                    linked_group=ArmOutcome(verified_win=True, decisions_used=2, obligations_accounted=4),
                    ordinary_batch=ArmOutcome(verified_win=False, decisions_used=3, obligations_accounted=4),
                )
            )
        elif idx == 11:
            # 1 request with incomplete audit verification on the two 4-item arms.
            cases.append(
                BatchControlCase(
                    case_id=case_id,
                    total_obligations=4,
                    single_item=ArmOutcome(verified_win=True, decisions_used=4, obligations_accounted=4),
                    linked_group=ArmOutcome(verified_win=None, decisions_used=2, obligations_accounted=4),
                    ordinary_batch=ArmOutcome(verified_win=None, decisions_used=2, obligations_accounted=4),
                )
            )
        else:
            # 1 contradictory request failing across all arms.
            cases.append(
                BatchControlCase(
                    case_id=case_id,
                    total_obligations=4,
                    single_item=ArmOutcome(verified_win=False, decisions_used=4, obligations_accounted=4),
                    linked_group=ArmOutcome(verified_win=False, decisions_used=3, obligations_accounted=4),
                    ordinary_batch=ArmOutcome(verified_win=False, decisions_used=3, obligations_accounted=4),
                )
            )
    return cases


def run_batch_control_experiment() -> dict[str, object]:
    return {
        "ordinary_batch_tie": evaluate_linked_vs_ordinary_batch(
            _build_throughput_only_digest_cases(),
            max_decisions=3,
        ),
        "relational_link_advantage": evaluate_linked_vs_ordinary_batch(
            _build_relational_link_digest_cases(),
            max_decisions=3,
        ),
    }


def run_coupled_edit_experiment() -> dict[str, object]:
    route_only_unbounded = bound_coupled_edit_rescue(
        HARD_COUPLED_EDIT_CASES,
        target_categories=("route_edits",),
        max_decisions=3,
        question_cost=1,
        declaration_cost=0,
        max_edits_removed=None,
    )
    route_only_capped_at_3 = bound_coupled_edit_rescue(
        HARD_COUPLED_EDIT_CASES,
        target_categories=("route_edits",),
        max_decisions=3,
        question_cost=1,
        declaration_cost=0,
        max_edits_removed=3,
    )
    coupled_two_category = bound_coupled_edit_rescue(
        HARD_COUPLED_EDIT_CASES,
        target_categories=("route_edits", "schedule_edits"),
        max_decisions=3,
        question_cost=1,
        declaration_cost=0,
        max_edits_removed=6,
    )
    return {
        "route_only_unbounded": route_only_unbounded,
        "route_only_capped_at_3": route_only_capped_at_3,
        "coupled_two_category": coupled_two_category,
    }


def _decide_dispatch_task(task_name: str, active_channels: frozenset[str]) -> str | None:
    if "email_digest" not in active_channels:
        return None
    if task_name == "compile_daily_summary":
        return "send_email_summary"
    if task_name == "stamp_audit_receipt":
        return "record_email_receipt"
    if task_name == "verify_recipient_roster":
        return "check_email_roster"
    if task_name == "escalation_policy":
        return (
            "dual_pager_escalation"
            if "pager_alert" in active_channels
            else "email_only_escalation"
        )
    if task_name == "delivery_ack_mode":
        return (
            "signed_webhook_ack"
            if "webhook_sync" in active_channels
            else "passive_receipt"
        )
    if task_name == "pager_oncall_handshake":
        return "provision_pager_bridge" if "pager_alert" in active_channels else None
    if task_name == "webhook_secret_rotation":
        return "rotate_webhook_token" if "webhook_sync" in active_channels else None
    if task_name == "legacy_sms_archive":
        return "archive_sms_log" if "sms_gateway" in active_channels else None
    raise ValueError(f"unknown task {task_name!r}")


def run_possible_vs_confirmed_experiment() -> dict[str, object]:
    partition = partition_possible_vs_confirmed(
        DEPENDENT_DISPATCH_TASKS,
        CONFIRMED_CHANNELS,
        POSSIBLE_CHANNELS,
        _decide_dispatch_task,
    )
    possible_set = frozenset(POSSIBLE_CHANNELS)
    conflated_possible_as_confirmed = {
        task: action
        for task in DEPENDENT_DISPATCH_TASKS
        if (action := _decide_dispatch_task(task, possible_set)) is not None
    }
    unauthorized_if_conflated = sorted(
        task
        for task, action in conflated_possible_as_confirmed.items()
        if partition["authorized_actions"].get(task) != action
    )
    return {
        "partition": partition,
        "conflated_action_count": len(conflated_possible_as_confirmed),
        "unauthorized_if_conflated": unauthorized_if_conflated,
    }


def run() -> dict[str, object]:
    return {
        "batch_controls": run_batch_control_experiment(),
        "coupled_edits": run_coupled_edit_experiment(),
        "possible_vs_confirmed": run_possible_vs_confirmed_experiment(),
    }


if __name__ == "__main__":
    results = run()

    bc = results["batch_controls"]
    tie_rep = bc["ordinary_batch_tie"]  # type: ignore[index]
    rel_rep = bc["relational_link_advantage"]  # type: ignore[index]
    print("1. Equal-size batch control across 12 four-item digest requests (max_decisions=3)")
    print(
        f"  throughput-only cohort -> vs_single net=[{tie_rep['comparisons']['single_item']['lower_net_wins']}, "
        f"{tie_rep['comparisons']['single_item']['upper_net_wins']}], "
        f"vs_ordinary net=[{tie_rep['comparisons']['ordinary_batch']['lower_net_wins']}, "
        f"{tie_rep['comparisons']['ordinary_batch']['upper_net_wins']}], "
        f"recommendation={tie_rep['recommendation']}"
    )
    print(
        f"  relational-link cohort (1 unknown) -> vs_single net=["
        f"{rel_rep['comparisons']['single_item']['lower_net_wins']}, "
        f"{rel_rep['comparisons']['single_item']['upper_net_wins']}], "
        f"vs_ordinary net=[{rel_rep['comparisons']['ordinary_batch']['lower_net_wins']}, "
        f"{rel_rep['comparisons']['ordinary_batch']['upper_net_wins']}], "
        f"recommendation={rel_rep['recommendation']}"
    )
    print()

    ce = results["coupled_edits"]
    r_unb = ce["route_only_unbounded"]  # type: ignore[index]
    r_cap = ce["route_only_capped_at_3"]  # type: ignore[index]
    c_two = ce["coupled_two_category"]  # type: ignore[index]
    print("2. Coupled multi-category edit-debt ceiling on 7 hard requests (23 route_edits + 17 schedule_edits = 40)")
    print(
        f"  route_edits only (unbounded removal) -> rescuable={r_unb['max_rescuable_cases']}/{r_unb['cases']}, "
        f"blocked_by_untouched={r_unb['blocked_by_untouched_categories']}, "
        f"requires_coupled_question={r_unb['requires_coupled_question']}"
    )
    print(
        f"  route_edits only (max_edits_removed=3) -> rescuable={r_cap['max_rescuable_cases']}/{r_cap['cases']}, "
        f"blocked_by_untouched={r_cap['blocked_by_untouched_categories']}, "
        f"blocked_by_removal_cap={r_cap['blocked_by_removal_cap']}"
    )
    print(
        f"  coupled route+schedule (max_edits_removed=6) -> rescuable={c_two['max_rescuable_cases']}/{c_two['cases']}, "
        f"blocked_by_untouched={c_two['blocked_by_untouched_categories']}, "
        f"requires_coupled_question={c_two['requires_coupled_question']}"
    )
    print()

    pvc = results["possible_vs_confirmed"]
    part = pvc["partition"]  # type: ignore[index]
    print("3. Possible vs. confirmed option separation across 8 dependent dispatch tasks (1 confirmed, 2 possible)")
    print(
        f"  supersets_checked={part['supersets_checked']}, "
        f"authorized={part['authorized_count']}, "
        f"pending_held_by_possibilities={part['pending_count']}, "
        f"unclaimed={part['unclaimed_count']}"
    )
    print(
        f"  unauthorized actions prevented vs conflating possible with confirmed: "
        f"{len(pvc['unauthorized_if_conflated'])} ({pvc['unauthorized_if_conflated']})"  # type: ignore[index]
    )
