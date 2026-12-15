"""Tests for role-separated option permissions, explicit vetoes, and cross-stage obligation conservation."""

from __future__ import annotations

import json

import pytest

import workshop
from experiments.role_handoff import run as run_role_handoff_experiment
from tests.test_domain_neutrality import (
    REPO_ROOT,
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _V6_STRICT_FILES,
    _compile_word_regex,
)
from workshop.role_handoff import (
    DeferralRecord,
    RolePermissionState,
    audit_obligation_ownership,
    evaluate_role_permissions,
    partition_role_conditioned_items,
    resolve_effective_role_options,
)


def test_public_exports_sorted_and_accessible() -> None:
    expected = {
        "DeferralRecord",
        "RolePermissionState",
        "audit_obligation_ownership",
        "partition_role_conditioned_items",
        "resolve_effective_role_options",
    }
    assert expected.issubset(set(workshop.__all__))
    assert workshop.__all__ == sorted(workshop.__all__)
    for sym in expected:
        assert getattr(workshop, sym) is not None


def test_role_handoff_experiment_end_to_end() -> None:
    report = run_role_handoff_experiment()
    assert json.loads(json.dumps(report)) == report

    rp = report["role_permissions"]
    resolved = rp["resolved_roles"]
    assert resolved["intake_prep"] == {
        "authorized": ["channel_email", "channel_pager"],
        "vetoed": ["channel_webhook", "channel_ticket"],
        "possible": ["channel_email", "channel_pager"],
        "blocked_uncreated": [],
    }
    assert resolved["summary_dispatch"] == {
        "authorized": ["channel_email"],
        "vetoed": ["channel_pager"],
        "possible": ["channel_email", "channel_webhook", "channel_ticket"],
        "blocked_uncreated": [],
    }
    assert resolved["audit_archival"] == {
        "authorized": ["channel_email"],
        "vetoed": ["channel_pager", "channel_ticket"],
        "possible": ["channel_email", "channel_webhook"],
        "blocked_uncreated": ["channel_webhook"],
    }
    assert resolved["compliance_notice"] == {
        "authorized": ["channel_pager"],
        "vetoed": ["channel_email", "channel_webhook"],
        "possible": ["channel_pager", "channel_ticket"],
        "blocked_uncreated": [],
    }

    part = rp["partition"]
    assert part["total_items"] == 12
    assert part["combinations_checked"] == 16  # 1 * 4 * 2 * 2
    assert part["authorized_count"] == 4
    assert part["pending_count"] == 6
    assert part["pending_missing_creation_count"] == 2
    assert part["unclaimed_count"] == 2
    assert part["pending_missing_creation"] == [
        "item_05_archive_webhook_stream",
        "item_06_archive_webhook_index",
    ]
    assert part["unclaimed_items"] == [
        "item_11_vetoed_digest_pager",
        "item_12_vetoed_archive_pager",
    ]
    assert rp["intermediate_reversals_caught"] == ["item_09_intermediate_reversal"]

    oc = report["obligation_conservation"]
    brk = oc["broken_handoff"]
    assert brk["conserved"] is False
    assert brk["single_owner_covered"] == ["ob_01", "ob_02", "ob_03", "ob_04", "ob_05", "ob_07"]
    assert brk["orphaned_unclaimed"] == ["ob_08", "ob_09"]
    assert brk["dropped_deferrals"] == [
        {
            "obligation_id": "ob_08",
            "from_stage": "summary_dispatch",
            "to_stage": "compliance_notice",
            "reason": "requires_regulated_disclosure_channel",
        }
    ]
    assert brk["duplicate_owners"] == {"ob_06": ["audit_archival", "intake_prep"]}
    assert brk["unexpected_claims"] == {"ob_99_rogue": ["audit_archival"]}
    assert brk["intentionally_unclaimed"] == ["ob_10"]
    assert brk["manual_review_required"] == ["ob_06", "ob_08", "ob_09"]

    rep = oc["repaired_handoff"]
    assert rep["conserved"] is True
    assert len(rep["single_owner_covered"]) == 9
    assert rep["orphaned_unclaimed"] == []
    assert rep["dropped_deferrals"] == []
    assert rep["duplicate_owners"] == {}
    assert rep["unexpected_claims"] == {}
    assert rep["intentionally_unclaimed"] == ["ob_10"]
    assert rep["manual_review_required"] == []


def test_inheritance_dag_veto_confirmation_and_silence_grants_nothing() -> None:
    # Child listed BEFORE parent in role_grants mapping still resolves topologically;
    # intermediate veto blocks transitive inheritance; inherit_requires_confirmation holds inherited True.
    state = RolePermissionState(
        candidate_options=("channel_email", "channel_webhook", "channel_pager"),
        created_options=("channel_email",),
        role_grants={
            "leaf_stage": {},
            "mid_stage": {"channel_pager": False},
            "root_stage": {"channel_email": True, "channel_pager": True},
        },
        inherit_from={
            "leaf_stage": ("mid_stage",),
            "mid_stage": ("root_stage",),
        },
    )
    resolved = resolve_effective_role_options(state)
    assert evaluate_role_permissions(state) == resolved
    # channel_email propagates root_stage -> mid_stage -> leaf_stage
    assert resolved["mid_stage"]["authorized"] == ("channel_email",)
    assert resolved["leaf_stage"]["authorized"] == ("channel_email",)
    # channel_pager vetoed at mid_stage does NOT propagate to leaf_stage, yet leaf_stage did not veto it
    assert resolved["mid_stage"]["vetoed"] == ("channel_pager",)
    assert resolved["mid_stage"]["possible"] == ("channel_email", "channel_webhook")
    assert resolved["leaf_stage"]["vetoed"] == ()
    assert resolved["leaf_stage"]["authorized"] == ("channel_email",)
    assert resolved["leaf_stage"]["possible"] == (
        "channel_email",
        "channel_webhook",
        "channel_pager",
    )

    # With inherit_requires_confirmation=True, inherited grants stay unconfirmed (pending) rather than authorized
    confirm_required = RolePermissionState(
        candidate_options=("channel_email", "channel_webhook"),
        created_options=("channel_email", "channel_webhook"),
        role_grants={
            "root_stage": {"channel_email": True},
            "child_stage": {},
        },
        inherit_from={"child_stage": ("root_stage",)},
        inherit_requires_confirmation=True,
    )
    res_confirm = resolve_effective_role_options(confirm_required)
    assert res_confirm["root_stage"]["authorized"] == ("channel_email",)
    assert res_confirm["child_stage"]["authorized"] == ()
    assert res_confirm["child_stage"]["possible"] == ("channel_email", "channel_webhook")

    # Empty candidate_options=() at cold start: silence grants nothing
    empty_state = RolePermissionState(
        candidate_options=(),
        created_options=(),
        role_grants={"intake_prep": {}, "summary_dispatch": {}},
    )
    assert resolve_effective_role_options(empty_state) == {
        "intake_prep": {
            "authorized": (),
            "vetoed": (),
            "possible": (),
            "blocked_uncreated": (),
        },
        "summary_dispatch": {
            "authorized": (),
            "vetoed": (),
            "possible": (),
            "blocked_uncreated": (),
        },
    }
    empty_part = partition_role_conditioned_items(
        ("item_a", "item_b"),
        empty_state,
        lambda _item, active: (
            ("intake_prep", "send") if active["intake_prep"] else None
        ),
    )
    assert empty_part["combinations_checked"] == 1
    assert empty_part["authorized_actions"] == {}
    assert empty_part["pending_items"] == []
    assert empty_part["unclaimed_items"] == ["item_a", "item_b"]


def test_partition_role_conditioned_items_role_flip_immutability_and_bounds() -> None:
    raw_grants: dict[str, dict[str, bool | None]] = {
        "intake_prep": {"channel_email": True},
        "summary_dispatch": {"channel_email": None},
    }
    state = RolePermissionState(
        candidate_options=("channel_email",),
        created_options=("channel_email",),
        role_grants=raw_grants,
    )
    # Mutating caller input dict after construction must not affect frozen state
    raw_grants["summary_dispatch"]["channel_email"] = True
    with pytest.raises(TypeError):
        state.role_grants["summary_dispatch"]["channel_email"] = True  # type: ignore[index]

    # Same action_label under a DIFFERENT role across possibilities must be held pending!
    def role_flipping_decide(item: str, active: object) -> tuple[str, str] | None:
        assert isinstance(active, dict) is False  # read-only MappingProxyType passed
        role_map = active  # type: ignore[assignment]
        if item == "same_action_diff_role":
            if "channel_email" in role_map["summary_dispatch"]:  # type: ignore[index]
                return ("summary_dispatch", "emit_email")
            return ("intake_prep", "emit_email")
        return ("intake_prep", "emit_email")

    part = partition_role_conditioned_items(
        ("same_action_diff_role", "stable_role"),
        state,
        role_flipping_decide,
    )
    assert part["combinations_checked"] == 2
    assert part["authorized_actions"] == {
        "stable_role": {"role": "intake_prep", "action": "emit_email"}
    }
    assert part["pending_items"] == ["same_action_diff_role"]

    # Exact power-of-two boundary for max_combinations (2 ** 3 == 8 succeeds; max_combinations=7 raises)
    three_bit_state = RolePermissionState(
        candidate_options=("opt_1", "opt_2", "opt_3"),
        created_options=(),
        role_grants={"intake_prep": {"opt_1": None, "opt_2": None, "opt_3": None}},
    )
    ok_eight = partition_role_conditioned_items(
        ["item_1"],
        three_bit_state,
        lambda _i, _m: ("intake_prep", "hold_default"),
        max_combinations=8,
    )
    assert ok_eight["combinations_checked"] == 8
    with pytest.raises(ValueError, match="max_combinations"):
        partition_role_conditioned_items(
            ["item_1"],
            three_bit_state,
            lambda _i, _m: ("intake_prep", "hold_default"),
            max_combinations=7,
        )


def test_role_permission_validation_errors() -> None:
    # Self-loop and 2-node cycle in inherit_from
    with pytest.raises(ValueError, match="cycle"):
        RolePermissionState(
            candidate_options=("opt_1",),
            created_options=(),
            role_grants={"r1": {}},
            inherit_from={"r1": ("r1",)},
        )
    with pytest.raises(ValueError, match="cycle"):
        RolePermissionState(
            candidate_options=("opt_1",),
            created_options=(),
            role_grants={"r1": {}, "r2": {}},
            inherit_from={"r1": ("r2",), "r2": ("r1",)},
        )

    # created_options not subset of candidate_options
    with pytest.raises(ValueError, match="subset"):
        RolePermissionState(
            candidate_options=("opt_1",),
            created_options=("opt_1", "opt_unknown"),
            role_grants={"r1": {}},
        )

    # Unknown option in role_grants, non-bool grant (int 1), unknown role in inherit_from / roles_requiring_created
    with pytest.raises(ValueError, match="unknown option"):
        RolePermissionState(
            candidate_options=("opt_1",),
            created_options=(),
            role_grants={"r1": {"opt_2": True}},
        )
    with pytest.raises(ValueError, match="True, False, or None"):
        RolePermissionState(
            candidate_options=("opt_1",),
            created_options=(),
            role_grants={"r1": {"opt_1": 1}},  # type: ignore[dict-item]
        )
    with pytest.raises(ValueError, match="unknown role"):
        RolePermissionState(
            candidate_options=("opt_1",),
            created_options=(),
            role_grants={"r1": {}},
            inherit_from={"r_missing": ("r1",)},
        )
    with pytest.raises(ValueError, match="unknown parent role"):
        RolePermissionState(
            candidate_options=("opt_1",),
            created_options=(),
            role_grants={"r1": {}},
            inherit_from={"r1": ("r_missing",)},
        )
    with pytest.raises(ValueError, match="unknown role"):
        RolePermissionState(
            candidate_options=("opt_1",),
            created_options=(),
            role_grants={"r1": {}},
            roles_requiring_created=frozenset({"r_missing"}),
        )
    with pytest.raises(ValueError, match="duplicate"):
        RolePermissionState(
            candidate_options=("opt_1", "opt_1"),
            created_options=(),
            role_grants={"r1": {}},
        )

    valid_state = RolePermissionState(
        candidate_options=("opt_1",),
        created_options=("opt_1",),
        role_grants={"r1": {"opt_1": True}},
    )
    for bad_items in ([], "item_1", bytearray(b"item_1"), ["dup", "dup"], [""]):
        with pytest.raises(ValueError):
            partition_role_conditioned_items(bad_items, valid_state, lambda _i, _m: None)  # type: ignore[arg-type]

    for bad_ret in (
        "raw_string",
        ("r1",),
        ("r1", "act", "extra"),
        ("unknown_role", "act"),
        ("r1", ""),
        ["r1", "act"],
    ):
        with pytest.raises(ValueError):
            partition_role_conditioned_items(
                ["item_1"],
                valid_state,
                lambda _i, _m, r=bad_ret: r,  # type: ignore[return-value]
            )


def test_audit_obligation_ownership_edge_cases_and_validation() -> None:
    # 1. Deferred to a stage completely omitted from stage_claims + per-stage duplicate claim deduplication
    rep_omitted_stage = audit_obligation_ownership(
        expected_obligations=("ob_1", "ob_2", "ob_3"),
        stage_claims={
            # Duplicate "ob_1" inside the SAME stage is deduplicated to 1 stage claim
            "intake_prep": ("ob_1", "ob_1"),
        },
        deferrals=(
            DeferralRecord(
                obligation_id="ob_2",
                from_stage="intake_prep",
                to_stage="compliance_notice",
                reason="handoff_to_unscheduled_stage",
            ),
        ),
        allowed_unclaimed=("ob_3",),
    )
    assert rep_omitted_stage["conserved"] is False
    assert rep_omitted_stage["single_owner_covered"] == ["ob_1"]
    assert rep_omitted_stage["duplicate_owners"] == {}
    assert rep_omitted_stage["orphaned_unclaimed"] == ["ob_2"]
    assert len(rep_omitted_stage["dropped_deferrals"]) == 1
    assert rep_omitted_stage["intentionally_unclaimed"] == ["ob_3"]
    assert rep_omitted_stage["manual_review_required"] == ["ob_2"]

    # 2. Self-contradicted deferral: stage A defers ob_1 to stage B, yet stage A still claims ob_1 (B does not)
    rep_self_claim = audit_obligation_ownership(
        expected_obligations=("ob_1",),
        stage_claims={"intake_prep": ("ob_1",), "summary_dispatch": ()},
        deferrals=(DeferralRecord("ob_1", "intake_prep", "summary_dispatch", "stale_self_claim"),),
    )
    assert rep_self_claim["conserved"] is False
    assert rep_self_claim["single_owner_covered"] == []
    assert len(rep_self_claim["dropped_deferrals"]) == 1
    assert rep_self_claim["manual_review_required"] == ["ob_1"]

    # 2b. Third-stage claim while target stage dropped deferral -> must require manual review
    rep_third_stage = audit_obligation_ownership(
        expected_obligations=("ob_1",),
        stage_claims={"intake_prep": (), "summary_dispatch": (), "audit_archival": ("ob_1",)},
        deferrals=(DeferralRecord("ob_1", "intake_prep", "summary_dispatch", "dropped_by_target"),),
    )
    assert rep_third_stage["conserved"] is False
    assert rep_third_stage["single_owner_covered"] == []
    assert rep_third_stage["manual_review_required"] == ["ob_1"]

    # 2c. allowed_unclaimed obligation actively deferred and dropped -> orphaned + manual_review_required
    rep_allowed_dropped = audit_obligation_ownership(
        expected_obligations=("ob_1",),
        stage_claims={"intake_prep": (), "summary_dispatch": ()},
        deferrals=(DeferralRecord("ob_1", "intake_prep", "summary_dispatch", "deferred_then_dropped"),),
        allowed_unclaimed=("ob_1",),
    )
    assert rep_allowed_dropped["conserved"] is False
    assert rep_allowed_dropped["intentionally_unclaimed"] == []
    assert rep_allowed_dropped["orphaned_unclaimed"] == ["ob_1"]
    assert rep_allowed_dropped["manual_review_required"] == ["ob_1"]

    # 2d. Valid multi-hop acyclic deferral chain (stage_1 -> stage_2 -> stage_3) where stage_3 claims ob_1
    rep_multihop = audit_obligation_ownership(
        expected_obligations=("ob_1",),
        stage_claims={"stage_1": (), "stage_2": (), "stage_3": ("ob_1",)},
        deferrals=(
            DeferralRecord("ob_1", "stage_1", "stage_2", "hop_1"),
            DeferralRecord("ob_1", "stage_2", "stage_3", "hop_2"),
        ),
    )
    assert rep_multihop["conserved"] is True
    assert rep_multihop["single_owner_covered"] == ["ob_1"]
    assert rep_multihop["dropped_deferrals"] == []
    assert rep_multihop["manual_review_required"] == []

    # 2e. Cyclic deferral chain (stage_1 <-> stage_2) with no terminal owner -> conserved=False, manual_review_required
    rep_cycle = audit_obligation_ownership(
        expected_obligations=("ob_1",),
        stage_claims={"stage_1": (), "stage_2": ()},
        deferrals=(
            DeferralRecord("ob_1", "stage_1", "stage_2", "ping"),
            DeferralRecord("ob_1", "stage_2", "stage_1", "pong"),
        ),
    )
    assert rep_cycle["conserved"] is False
    assert len(rep_cycle["dropped_deferrals"]) == 2
    assert rep_cycle["manual_review_required"] == ["ob_1"]

    # 3. Both from_stage and to_stage claim deferred obligation -> duplicate_owners + manual_review_required
    rep_both_claim = audit_obligation_ownership(
        expected_obligations=("ob_1",),
        stage_claims={"intake_prep": ("ob_1",), "summary_dispatch": ("ob_1",)},
        deferrals=(DeferralRecord("ob_1", "intake_prep", "summary_dispatch", "double_pickup"),),
    )
    assert rep_both_claim["conserved"] is False
    assert rep_both_claim["single_owner_covered"] == []
    assert rep_both_claim["duplicate_owners"] == {"ob_1": ["intake_prep", "summary_dispatch"]}
    assert rep_both_claim["manual_review_required"] == ["ob_1"]

    # 4. Validation checks
    with pytest.raises(ValueError, match="differ"):
        DeferralRecord("ob_1", "same_stage", "same_stage")
    with pytest.raises(ValueError):
        audit_obligation_ownership([], {"s1": ()})
    with pytest.raises(ValueError, match="duplicate"):
        audit_obligation_ownership(["ob_1", "ob_1"], {"s1": ("ob_1",)})
    with pytest.raises(ValueError, match="expected_obligations"):
        audit_obligation_ownership(
            ["ob_1"],
            {"s1": ("ob_1",)},
            deferrals=[DeferralRecord("ob_unknown", "s1", "s2")],
        )
    with pytest.raises(ValueError, match="duplicate deferral"):
        audit_obligation_ownership(
            ["ob_1"],
            {"s2": ("ob_1",)},
            deferrals=[
                DeferralRecord("ob_1", "s1", "s2"),
                DeferralRecord("ob_1", "s1", "s2"),
            ],
        )
    with pytest.raises(ValueError, match="subset"):
        audit_obligation_ownership(
            ["ob_1"],
            {"s1": ("ob_1",)},
            allowed_unclaimed=["ob_outside"],
        )


def test_role_handoff_files_registered_and_pass_strict_v6_domain_neutrality() -> None:
    owned_paths = (
        "workshop/role_handoff.py",
        "experiments/role_handoff.py",
        "tests/test_role_handoff.py",
    )
    for rel in owned_paths:
        assert rel in _V6_STRICT_FILES, f"{rel} must be registered in _V6_STRICT_FILES"

    strict_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    offenses: list[str] = []
    for rel in owned_paths:
        path = REPO_ROOT / rel
        assert path.is_file(), f"missing expected file {rel}"
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = strict_pattern.search(line)
            if match:
                offenses.append(f"{rel}:{lineno}: matched {match.group(0)!r}")
    assert not offenses, "Forbidden vocabulary detected:\n" + "\n".join(offenses)
