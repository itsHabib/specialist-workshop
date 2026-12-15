"""Run with python3 -m experiments.role_handoff. All cases are synthetic."""

from __future__ import annotations

from collections.abc import Mapping
import json
import sys
from typing import Any

from workshop.role_handoff import (
    DeferralRecord,
    RolePermissionState,
    audit_obligation_ownership,
    partition_role_conditioned_items,
    resolve_effective_role_options,
)

CANDIDATE_CHANNELS = (
    "channel_email",
    "channel_webhook",
    "channel_pager",
    "channel_ticket",
)
CREATED_CHANNELS = (
    "channel_email",
    "channel_pager",
)
RELEASE_ITEMS = (
    "item_01_intake_receipt",
    "item_02_digest_email_pinned",
    "item_03_archive_email_ledger",
    "item_04_urgent_compliance_page",
    "item_05_archive_webhook_stream",
    "item_06_archive_webhook_index",
    "item_07_digest_prefers_webhook",
    "item_08_digest_prefers_ticket",
    "item_09_intermediate_reversal",
    "item_10_compliance_ticket_filing",
    "item_11_vetoed_digest_pager",
    "item_12_vetoed_archive_pager",
)
EXPECTED_OBLIGATIONS = tuple(f"ob_{idx:02d}" for idx in range(1, 11))


def _build_permission_state() -> RolePermissionState:
    return RolePermissionState(
        candidate_options=CANDIDATE_CHANNELS,
        created_options=CREATED_CHANNELS,
        role_grants={
            "intake_prep": {
                "channel_email": True,
                "channel_webhook": False,
                "channel_pager": True,
                "channel_ticket": False,
            },
            # Inherits channel_email=True from intake_prep, explicitly vetoes channel_pager,
            # and leaves channel_webhook / channel_ticket open (None) despite intake_prep=False.
            "summary_dispatch": {
                "channel_pager": False,
                "channel_webhook": None,
                "channel_ticket": None,
            },
            # Requires created endpoint: channel_webhook is granted True yet not in CREATED_CHANNELS.
            "audit_archival": {
                "channel_email": True,
                "channel_webhook": True,
                "channel_pager": False,
                "channel_ticket": False,
            },
            "compliance_notice": {
                "channel_email": False,
                "channel_webhook": False,
                "channel_pager": True,
                "channel_ticket": None,
            },
        },
        inherit_from={"summary_dispatch": ("intake_prep",)},
        roles_requiring_created=frozenset({"audit_archival", "compliance_notice"}),
    )


def _decide_release_item(
    item: str,
    active_by_role: Mapping[str, frozenset[str]],
) -> tuple[str, str] | None:
    intake = active_by_role["intake_prep"]
    summary = active_by_role["summary_dispatch"]
    archival = active_by_role["audit_archival"]
    compliance = active_by_role["compliance_notice"]

    if item == "item_01_intake_receipt":
        return ("intake_prep", "emit_channel_email") if "channel_email" in intake else None
    if item == "item_02_digest_email_pinned":
        return ("summary_dispatch", "send_channel_email") if "channel_email" in summary else None
    if item == "item_03_archive_email_ledger":
        return ("audit_archival", "store_channel_email") if "channel_email" in archival else None
    if item == "item_04_urgent_compliance_page":
        return ("compliance_notice", "alert_channel_pager") if "channel_pager" in compliance else None
    if item in ("item_05_archive_webhook_stream", "item_06_archive_webhook_index"):
        return ("audit_archival", "stream_channel_webhook") if "channel_webhook" in archival else None
    if item == "item_07_digest_prefers_webhook":
        if "channel_webhook" in summary:
            return ("summary_dispatch", "send_channel_webhook")
        return ("summary_dispatch", "send_channel_email") if "channel_email" in summary else None
    if item == "item_08_digest_prefers_ticket":
        if "channel_ticket" in summary:
            return ("summary_dispatch", "open_channel_ticket")
        return ("summary_dispatch", "send_channel_email") if "channel_email" in summary else None
    if item == "item_09_intermediate_reversal":
        # Agrees at authorized ({email}) and at full possible ({email, webhook, ticket}),
        # yet switches route on the intermediate subset ({email, webhook} without ticket).
        if "channel_webhook" in summary and "channel_ticket" not in summary:
            return ("summary_dispatch", "send_channel_webhook")
        return ("summary_dispatch", "send_channel_email") if "channel_email" in summary else None
    if item == "item_10_compliance_ticket_filing":
        return ("compliance_notice", "file_channel_ticket") if "channel_ticket" in compliance else None
    if item == "item_11_vetoed_digest_pager":
        return ("summary_dispatch", "page_channel_pager") if "channel_pager" in summary else None
    if item == "item_12_vetoed_archive_pager":
        return ("audit_archival", "page_channel_pager") if "channel_pager" in archival else None
    raise ValueError(f"unexpected item {item!r}")


def run_role_permission_experiment() -> dict[str, Any]:
    state = _build_permission_state()
    resolved = resolve_effective_role_options(state)
    partition = partition_role_conditioned_items(
        RELEASE_ITEMS,
        state,
        _decide_release_item,
    )

    authorized_map = {r: frozenset(resolved[r]["authorized"]) for r in resolved}
    possible_map = {r: frozenset(resolved[r]["possible"]) for r in resolved}
    endpoint_only_stable = [
        item
        for item in RELEASE_ITEMS
        if _decide_release_item(item, authorized_map) is not None
        and _decide_release_item(item, authorized_map) == _decide_release_item(item, possible_map)
    ]

    return {
        "resolved_roles": {
            role: {bucket: list(opts) for bucket, opts in buckets.items()}
            for role, buckets in resolved.items()
        },
        "partition": partition,
        "endpoint_only_released_count": len(endpoint_only_stable),
        "intermediate_reversals_caught": sorted(
            set(endpoint_only_stable) - set(partition["authorized_actions"])
        ),
    }


def run_obligation_conservation_experiment() -> dict[str, Any]:
    deferrals = (
        DeferralRecord(
            obligation_id="ob_07",
            from_stage="summary_dispatch",
            to_stage="audit_archival",
            reason="requires_immutable_archive_sink",
        ),
        DeferralRecord(
            obligation_id="ob_08",
            from_stage="summary_dispatch",
            to_stage="compliance_notice",
            reason="requires_regulated_disclosure_channel",
        ),
    )

    broken_audit = audit_obligation_ownership(
        EXPECTED_OBLIGATIONS,
        stage_claims={
            "intake_prep": ("ob_01", "ob_02", "ob_06"),
            "summary_dispatch": ("ob_03", "ob_04"),
            "audit_archival": ("ob_05", "ob_06", "ob_07", "ob_99_rogue"),
            # compliance_notice silently drops deferred ob_08, and ob_09 has zero claims.
            "compliance_notice": (),
        },
        deferrals=deferrals,
        allowed_unclaimed=("ob_10",),
    )

    repaired_audit = audit_obligation_ownership(
        EXPECTED_OBLIGATIONS,
        stage_claims={
            "intake_prep": ("ob_01", "ob_02"),
            "summary_dispatch": ("ob_03", "ob_04"),
            "audit_archival": ("ob_05", "ob_06", "ob_07"),
            "compliance_notice": ("ob_08", "ob_09"),
        },
        deferrals=deferrals,
        allowed_unclaimed=("ob_10",),
    )

    return {
        "broken_handoff": broken_audit,
        "repaired_handoff": repaired_audit,
    }


def run() -> dict[str, Any]:
    return {
        "role_permissions": run_role_permission_experiment(),
        "obligation_conservation": run_obligation_conservation_experiment(),
    }


if __name__ == "__main__":
    results = run()
    if "--json" in sys.argv[1:]:
        print(json.dumps(results, indent=2, sort_keys=True))
        raise SystemExit(0)

    rp = results["role_permissions"]
    part = rp["partition"]
    print("1. Role-separated channel permissions with explicit veto and creation gates")
    print(
        f"  combinations_checked={part['combinations_checked']} "
        f"authorized={part['authorized_count']}/{part['total_items']} "
        f"pending={part['pending_count']} "
        f"(missing_creation={part['pending_missing_creation_count']}) "
        f"unclaimed={part['unclaimed_count']}"
    )
    print(f"  intermediate_reversals_caught={rp['intermediate_reversals_caught']}")
    print()

    oc = results["obligation_conservation"]
    brk = oc["broken_handoff"]
    rep = oc["repaired_handoff"]
    print("2. Cross-stage obligation conservation and conditional-deferral audit")
    print(
        f"  broken_handoff  -> conserved={brk['conserved']} "
        f"covered={len(brk['single_owner_covered'])}/{brk['total_expected']} "
        f"dropped_deferrals={len(brk['dropped_deferrals'])} "
        f"duplicate_owners={list(brk['duplicate_owners'])} "
        f"manual_review_required={brk['manual_review_required']}"
    )
    print(
        f"  repaired_handoff -> conserved={rep['conserved']} "
        f"covered={len(rep['single_owner_covered'])}/{rep['total_expected']} "
        f"intentionally_unclaimed={rep['intentionally_unclaimed']} "
        f"manual_review_required={rep['manual_review_required']}"
    )
