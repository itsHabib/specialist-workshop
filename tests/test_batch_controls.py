"""Unit tests for equal-size batch controls, coupled edit-debt bounds, and possible-versus-confirmed separation."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json

import pytest

from experiments.batch_controls import run
from tests.test_domain_neutrality import (
    REPO_ROOT,
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _compile_word_regex,
)
from workshop.batch_controls import (
    ArmOutcome,
    BatchControlCase,
    bound_coupled_edit_rescue,
    evaluate_linked_vs_ordinary_batch,
    partition_possible_vs_confirmed,
)


def test_synthetic_experiment_end_to_end_findings() -> None:
    report = run()
    assert json.loads(json.dumps(report)) == report

    bc = report["batch_controls"]
    tie_rep = bc["ordinary_batch_tie"]
    assert tie_rep["cases"] == 12
    assert tie_rep["total_obligations"] == 48
    assert tie_rep["comparisons"]["single_item"]["lower_net_wins"] == 7
    assert tie_rep["comparisons"]["single_item"]["upper_net_wins"] == 7
    assert tie_rep["comparisons"]["ordinary_batch"]["lower_net_wins"] == 0
    assert tie_rep["comparisons"]["ordinary_batch"]["upper_net_wins"] == 0
    assert tie_rep["comparisons"]["ordinary_batch"]["tied"] == 12
    assert tie_rep["recommendation"] == "prefer_ordinary_batch"

    rel_rep = bc["relational_link_advantage"]
    assert rel_rep["cases"] == 12
    assert rel_rep["total_obligations"] == 48
    assert rel_rep["by_arm"]["linked_group"] == {
        "verified_wins": 10,
        "known_failures": 1,
        "unresolved": 1,
        "unmatched": 0,
    }
    assert rel_rep["by_arm"]["ordinary_batch"] == {
        "verified_wins": 5,
        "known_failures": 6,
        "unresolved": 1,
        "unmatched": 0,
    }
    assert rel_rep["comparisons"]["single_item"]["lower_net_wins"] == 7
    assert rel_rep["comparisons"]["single_item"]["upper_net_wins"] == 8
    assert rel_rep["comparisons"]["ordinary_batch"] == {
        "lower_net_wins": 4,
        "upper_net_wins": 6,
        "paired_resolved": 11,
        "gained": 5,
        "regressed": 0,
        "tied": 6,
        "unresolved_pairs": 1,
        "unmatched_controls": 0,
    }
    assert rel_rep["recommendation"] == "advance_linked_group"

    ce = report["coupled_edits"]
    r_unb = ce["route_only_unbounded"]
    assert r_unb["cases"] == 7
    assert r_unb["total_edits_by_category"] == {"route_edits": 23, "schedule_edits": 17}
    assert sum(r_unb["total_edits_by_category"].values()) == 40
    assert r_unb["already_within_budget"] == 0
    assert r_unb["max_rescuable_cases"] == 5
    assert r_unb["blocked_by_untouched_categories"] == 2
    assert r_unb["blocked_by_removal_cap"] == 0
    assert r_unb["requires_coupled_question"] is True

    r_cap = ce["route_only_capped_at_3"]
    assert r_cap["max_rescuable_cases"] == 4
    assert r_cap["blocked_by_untouched_categories"] == 2
    assert r_cap["blocked_by_removal_cap"] == 1
    assert r_cap["requires_coupled_question"] is True

    c_two = ce["coupled_two_category"]
    assert c_two["max_rescuable_cases"] == 7
    assert c_two["blocked_by_untouched_categories"] == 0
    assert c_two["requires_coupled_question"] is False

    pvc = report["possible_vs_confirmed"]
    part = pvc["partition"]
    assert part["total_items"] == 8
    assert part["supersets_checked"] == 4
    assert part["authorized_count"] == 3
    assert part["pending_count"] == 4
    assert part["unclaimed_count"] == 1
    assert set(part["authorized_actions"]) == {
        "compile_daily_summary",
        "stamp_audit_receipt",
        "verify_recipient_roster",
    }
    assert part["pending_held_by_possibilities"] == [
        "escalation_policy",
        "delivery_ack_mode",
        "pager_oncall_handshake",
        "webhook_secret_rotation",
    ]
    assert part["unclaimed"] == ["legacy_sms_archive"]
    assert pvc["conflated_action_count"] == 7
    assert len(pvc["unauthorized_if_conflated"]) == 4


def test_three_state_classification_unknown_bounds_and_no_id_leakage() -> None:
    secret_ids = ("secret-alpha-01", "secret-alpha-02", "secret-alpha-03", "secret-alpha-04", "secret-alpha-05")
    cases = [
        # Case 1: linked W, single F (budget overrun with verified_win=None -> F, not U!), ordinary unmatched -> F.
        BatchControlCase(
            case_id=secret_ids[0],
            total_obligations=4,
            single_item=ArmOutcome(verified_win=None, decisions_used=4),
            linked_group=ArmOutcome(verified_win=True, decisions_used=3, obligations_accounted=4),
            ordinary_batch=ArmOutcome(verified_win=True, decisions_used=1, matched=False, obligations_accounted=4),
        ),
        # Case 2: linked U (verified_win=True with decisions_used=None -> U, conservative!), single W, ordinary F.
        BatchControlCase(
            case_id=secret_ids[1],
            total_obligations=3,
            single_item=ArmOutcome(verified_win=True, decisions_used=2, obligations_accounted=3),
            linked_group=ArmOutcome(verified_win=True, decisions_used=None, obligations_accounted=3),
            ordinary_batch=ArmOutcome(verified_win=False, decisions_used=None, obligations_accounted=3),
        ),
        # Case 3: linked F (budget overrun despite verified_win=True), single F, ordinary W.
        BatchControlCase(
            case_id=secret_ids[2],
            total_obligations=5,
            single_item=ArmOutcome(verified_win=False, decisions_used=1),
            linked_group=ArmOutcome(verified_win=True, decisions_used=5),
            ordinary_batch=ArmOutcome(verified_win=True, decisions_used=2),
        ),
        # Case 4: linked W, single U (verified_win=None, decisions_used=2), ordinary U (both None).
        BatchControlCase(
            case_id=secret_ids[3],
            total_obligations=2,
            single_item=ArmOutcome(verified_win=None, decisions_used=2),
            linked_group=ArmOutcome(verified_win=True, decisions_used=0),
            ordinary_batch=ArmOutcome(verified_win=None, decisions_used=None),
        ),
        # Case 5: all W -> tied resolved pair.
        BatchControlCase(
            case_id=secret_ids[4],
            total_obligations=1,
            single_item=ArmOutcome(verified_win=True, decisions_used=1),
            linked_group=ArmOutcome(verified_win=True, decisions_used=1),
            ordinary_batch=ArmOutcome(verified_win=True, decisions_used=1),
        ),
    ]

    report = evaluate_linked_vs_ordinary_batch((c for c in cases), max_decisions=3)
    serialized = json.dumps(report)
    assert json.loads(serialized) == report
    for cid in secret_ids:
        assert cid not in serialized

    assert report["cases"] == 5
    assert report["total_obligations"] == 15
    assert report["max_decisions"] == 3

    for arm_row in report["by_arm"].values():
        assert arm_row["verified_wins"] + arm_row["known_failures"] + arm_row["unresolved"] == 5

    # single_item states: [F, W, F, U, W] -> W=2, F=2, U=1
    # linked_group states: [W, U, F, W, W] -> W=3, F=1, U=1
    # ordinary_batch states: [F(unmatched), F, W, U, W] -> W=2, F=2, U=1, unmatched=1
    assert report["by_arm"]["single_item"] == {
        "verified_wins": 2,
        "known_failures": 2,
        "unresolved": 1,
        "unmatched": 0,
    }
    assert report["by_arm"]["linked_group"] == {
        "verified_wins": 3,
        "known_failures": 1,
        "unresolved": 1,
        "unmatched": 0,
    }
    assert report["by_arm"]["ordinary_batch"] == {
        "verified_wins": 2,
        "known_failures": 2,
        "unresolved": 1,
        "unmatched": 1,
    }

    # vs_single: lower = 3 - 2 - 1 = 0, upper = 3 + 1 - 2 = 2
    # pairs (link, single): (W,F)->gain, (U,W)->unres, (F,F)->tie, (W,U)->unres, (W,W)->tie
    assert report["comparisons"]["single_item"] == {
        "lower_net_wins": 0,
        "upper_net_wins": 2,
        "paired_resolved": 3,
        "gained": 1,
        "regressed": 0,
        "tied": 2,
        "unresolved_pairs": 2,
        "unmatched_controls": 0,
    }
    # vs_ordinary: lower = 3 - 2 - 1 = 0, upper = 3 + 1 - 2 = 2
    # pairs (link, ord): (W,F)->gain, (U,F)->unres, (F,W)->regress, (W,U)->unres, (W,W)->tie
    assert report["comparisons"]["ordinary_batch"] == {
        "lower_net_wins": 0,
        "upper_net_wins": 2,
        "paired_resolved": 3,
        "gained": 1,
        "regressed": 1,
        "tied": 1,
        "unresolved_pairs": 2,
        "unmatched_controls": 1,
    }
    assert report["recommendation"] == "resolve_unknowns_before_choosing"


def test_evaluate_linked_vs_ordinary_batch_recommendation_branches() -> None:
    win = ArmOutcome(verified_win=True, decisions_used=1)
    fail = ArmOutcome(verified_win=False, decisions_used=1)
    unk = ArmOutcome(verified_win=None, decisions_used=1)

    # linked beats ordinary (1 vs 0) yet loses/ties single (1 vs 1) -> prefer_single_item.
    prefer_single = evaluate_linked_vs_ordinary_batch(
        [BatchControlCase("c1", 2, single_item=win, linked_group=win, ordinary_batch=fail)],
        max_decisions=2,
    )
    assert prefer_single["comparisons"]["ordinary_batch"]["lower_net_wins"] == 1
    assert prefer_single["comparisons"]["single_item"]["upper_net_wins"] == 0
    assert prefer_single["recommendation"] == "prefer_single_item"

    # When both ordinary and single have upper_net_wins <= 0 and equal wins, prefer_ordinary_batch takes precedence.
    both_nonpositive = evaluate_linked_vs_ordinary_batch(
        [BatchControlCase("c1", 2, single_item=win, linked_group=fail, ordinary_batch=win)],
        max_decisions=2,
    )
    assert both_nonpositive["recommendation"] == "prefer_ordinary_batch"

    # When single_item strictly beats both linked_group and ordinary_batch (1 vs 0 vs 0), must prefer_single_item!
    single_dominates_both = evaluate_linked_vs_ordinary_batch(
        [BatchControlCase("c1", 2, single_item=win, linked_group=fail, ordinary_batch=fail)],
        max_decisions=2,
    )
    assert single_dominates_both["recommendation"] == "prefer_single_item"

    # When single_item is unresolved while linked and ordinary fail, must resolve unknowns before choosing ordinary!
    single_unknown_blocks_ordinary = evaluate_linked_vs_ordinary_batch(
        [BatchControlCase("c1", 2, single_item=unk, linked_group=fail, ordinary_batch=fail)],
        max_decisions=2,
    )
    assert single_unknown_blocks_ordinary["recommendation"] == "resolve_unknowns_before_choosing"

    # Unknown keeps upper > 0 while lower <= 0 -> resolve_unknowns_before_choosing.
    needs_resolution = evaluate_linked_vs_ordinary_batch(
        [BatchControlCase("c1", 2, single_item=fail, linked_group=unk, ordinary_batch=fail)],
        max_decisions=0,
    )
    # At max_decisions=0, decisions_used=1 on unk is a budget overrun -> F!
    assert needs_resolution["by_arm"]["linked_group"]["known_failures"] == 1
    assert needs_resolution["recommendation"] == "prefer_ordinary_batch"

    still_open = evaluate_linked_vs_ordinary_batch(
        [
            BatchControlCase(
                "c1",
                2,
                single_item=ArmOutcome(False, 0),
                linked_group=ArmOutcome(None, 0),
                ordinary_batch=ArmOutcome(False, 0),
            )
        ],
        max_decisions=0,
    )
    assert still_open["recommendation"] == "resolve_unknowns_before_choosing"


def test_batch_control_dataclasses_and_denominator_validation() -> None:
    arm = ArmOutcome(verified_win=True, decisions_used=1, obligations_accounted=4)
    case = BatchControlCase("c1", 4, arm, arm, arm)
    with pytest.raises(FrozenInstanceError):
        arm.matched = False  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        case.total_obligations = 3  # type: ignore[misc]

    for bad_win in (1, 0, "yes", []):
        with pytest.raises(ValueError, match="verified_win"):
            ArmOutcome(verified_win=bad_win)  # type: ignore[arg-type]

    for bad_dec in (True, False, -1, 1.5, "2"):
        with pytest.raises(ValueError, match="decisions_used"):
            ArmOutcome(verified_win=True, decisions_used=bad_dec)  # type: ignore[arg-type]

    for bad_matched in (1, 0, None, "true"):
        with pytest.raises(ValueError, match="matched"):
            ArmOutcome(verified_win=True, matched=bad_matched)  # type: ignore[arg-type]

    for bad_ob in (True, False, -1, 2.5, "4"):
        with pytest.raises(ValueError, match="obligations_accounted"):
            ArmOutcome(verified_win=True, obligations_accounted=bad_ob)  # type: ignore[arg-type]

    for bad_id in ("", "   ", 123, None):
        with pytest.raises(ValueError, match="case_id"):
            BatchControlCase(bad_id, 4, arm, arm, arm)  # type: ignore[arg-type]

    for bad_tot in (0, -3, True, False, 2.0, "4"):
        with pytest.raises(ValueError, match="total_obligations"):
            BatchControlCase("c1", bad_tot, arm, arm, arm)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="ArmOutcome"):
        BatchControlCase("c1", 4, "bad", arm, arm)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ArmOutcome"):
        BatchControlCase("c1", 4, arm, "bad", arm)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ArmOutcome"):
        BatchControlCase("c1", 4, arm, arm, "bad")  # type: ignore[arg-type]

    # Shrinking or inflating obligations_accounted on any arm must raise ValueError.
    shrunk = ArmOutcome(verified_win=True, decisions_used=1, obligations_accounted=3)
    inflated = ArmOutcome(verified_win=True, decisions_used=1, obligations_accounted=5)
    for bad_case in (
        BatchControlCase("c1", 4, shrunk, arm, arm),
        BatchControlCase("c1", 4, arm, shrunk, arm),
        BatchControlCase("c1", 4, arm, arm, shrunk),
        BatchControlCase("c1", 4, arm, inflated, arm),
    ):
        with pytest.raises(ValueError, match="obligations_accounted"):
            evaluate_linked_vs_ordinary_batch([bad_case])

    with pytest.raises(ValueError, match="duplicate"):
        evaluate_linked_vs_ordinary_batch([case, BatchControlCase("c1", 4, arm, arm, arm)])

    for bad_cases in ([], "c1", b"c1", bytearray(b"c1"), {"c1": case}, [123]):
        with pytest.raises(ValueError):
            evaluate_linked_vs_ordinary_batch(bad_cases)  # type: ignore[arg-type]

    for bad_max in (-1, True, False, 1.5, "3", None):
        with pytest.raises(ValueError, match="max_decisions"):
            evaluate_linked_vs_ordinary_batch([case], max_decisions=bad_max)  # type: ignore[arg-type]


def test_bound_coupled_edit_rescue_declaration_cost_and_negative_post_budget() -> None:
    cases = (
        c
        for c in (
            {},
            {"alpha": 2, "beta": 0},
            {"alpha": 3, "beta": 1},
            {"alpha": 6, "beta": 1},
            {"alpha": 2, "beta": 2},
        )
    )
    # max_decisions=3, declaration_cost=1 -> pre_budget=2; question_cost=1 -> post_ask_budget=1.
    report = bound_coupled_edit_rescue(
        cases,
        target_categories=(cat for cat in ("alpha", "alpha")),
        max_decisions=3,
        question_cost=1,
        declaration_cost=1,
        max_edits_removed=3,
    )
    assert json.loads(json.dumps(report)) == report
    assert report == {
        "cases": 5,
        "max_decisions": 3,
        "post_ask_budget": 1,
        "already_within_budget": 2,
        "max_rescuable_cases": 1,
        "blocked_by_question_cost": 0,
        "blocked_by_untouched_categories": 1,
        "blocked_by_removal_cap": 1,
        "total_edits_by_category": {"alpha": 13, "beta": 4},
        "requires_coupled_question": True,
    }

    # When declaration_cost + question_cost > max_decisions, post_ask_budget < 0 blocks via question cost,
    # NOT untouched categories (requires_coupled_question stays False when untouched_edits == 0).
    over_budget = bound_coupled_edit_rescue(
        [{"alpha": 2}],
        target_categories=["alpha"],
        max_decisions=1,
        question_cost=1,
        declaration_cost=1,
    )
    assert over_budget["post_ask_budget"] == -1
    assert over_budget["already_within_budget"] == 0
    assert over_budget["max_rescuable_cases"] == 0
    assert over_budget["blocked_by_question_cost"] == 1
    assert over_budget["blocked_by_untouched_categories"] == 0
    assert over_budget["blocked_by_removal_cap"] == 0
    assert over_budget["requires_coupled_question"] is False


def test_bound_coupled_edit_rescue_validation() -> None:
    valid_cases = [{"route_edits": 2}]

    for bad_cases in (
        [],
        "route_edits",
        b"route_edits",
        bytearray(b"route_edits"),
        {"route_edits": 2},
        [["not_mapping"]],
        [{"": 1}],
        [{"   ": 1}],
        [{123: 1}],
        [{"route_edits": -1}],
        [{"route_edits": True}],
        [{"route_edits": 1.5}],
    ):
        with pytest.raises(ValueError):
            bound_coupled_edit_rescue(bad_cases, target_categories=["route_edits"])  # type: ignore[arg-type]

    for bad_targets in (
        [],
        "route_edits",
        b"route_edits",
        bytearray(b"route_edits"),
        {"route_edits": 1},
        [""],
        ["  "],
        [123],
    ):
        with pytest.raises(ValueError):
            bound_coupled_edit_rescue(valid_cases, target_categories=bad_targets)  # type: ignore[arg-type]

    for bad_int in (-1, True, False, 1.5, "1"):
        with pytest.raises(ValueError):
            bound_coupled_edit_rescue(valid_cases, target_categories=["route_edits"], max_decisions=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            bound_coupled_edit_rescue(valid_cases, target_categories=["route_edits"], question_cost=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            bound_coupled_edit_rescue(valid_cases, target_categories=["route_edits"], declaration_cost=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            bound_coupled_edit_rescue(valid_cases, target_categories=["route_edits"], max_edits_removed=bad_int)  # type: ignore[arg-type]


def test_partition_possible_vs_confirmed_intermediate_flips_and_empty_confirmed() -> None:
    items = (
        "always_stable",
        "intermediate_flip",
        "revoked_by_possibility",
        "only_under_possible",
        "never_claimed",
    )

    def decide(item: str, active: frozenset[str]) -> str | None:
        if item == "always_stable":
            return "act_confirmed" if "opt_base" in active else None
        if item == "intermediate_flip":
            # Matches at confirmed (size 1) and full possible set (size 3), flips at size 2!
            return "act_alt" if len(active) == 2 else "act_confirmed"
        if item == "revoked_by_possibility":
            return None if "opt_p2" in active else "act_confirmed"
        if item == "only_under_possible":
            return "act_unconfirmed" if "opt_p1" in active else None
        return None

    report = partition_possible_vs_confirmed(
        (i for i in items),
        (c for c in ("opt_base", "opt_base")),
        (p for p in ("opt_base", "opt_p1", "opt_p2")),
        decide,
    )
    assert json.loads(json.dumps(report)) == report
    assert report == {
        "total_items": 5,
        "authorized_count": 1,
        "pending_count": 3,
        "unclaimed_count": 1,
        "authorized_actions": {"always_stable": "act_confirmed"},
        "pending_held_by_possibilities": [
            "intermediate_flip",
            "revoked_by_possibility",
            "only_under_possible",
        ],
        "unclaimed": ["never_claimed"],
        "supersets_checked": 4,
    }

    # Zero confirmed options: items activated only by unconfirmed possibilities must stay pending.
    zero_confirmed = partition_possible_vs_confirmed(
        ("only_under_possible", "never_claimed"),
        (),
        ("opt_p1",),
        decide,
    )
    assert zero_confirmed["authorized_actions"] == {}
    assert zero_confirmed["pending_held_by_possibilities"] == ["only_under_possible"]
    assert zero_confirmed["unclaimed"] == ["never_claimed"]
    assert zero_confirmed["supersets_checked"] == 2

    # Exact max_supersets bit_length boundaries (non-power-of-two and power-of-two).
    ok_at_3 = partition_possible_vs_confirmed(
        ["always_stable"], ["opt_base"], ["opt_base", "opt_p1"], decide, max_supersets=3
    )
    assert ok_at_3["supersets_checked"] == 2
    with pytest.raises(ValueError, match="max_supersets"):
        partition_possible_vs_confirmed(
            ["always_stable"],
            ["opt_base"],
            ["opt_base", "opt_p1", "opt_p2"],
            decide,
            max_supersets=3,
        )


def test_partition_possible_vs_confirmed_validation() -> None:
    with pytest.raises(ValueError, match="subset"):
        partition_possible_vs_confirmed(
            ["task_1"], ["opt_confirmed"], ["opt_other"], lambda _i, _s: "act"
        )

    for bad_items in (
        [],
        "task_1",
        b"task_1",
        bytearray(b"task_1"),
        {"task_1": 1},
        ["dup", "dup"],
        [""],
        ["   "],
        [123],
    ):
        with pytest.raises(ValueError):
            partition_possible_vs_confirmed(bad_items, [], ["opt_a"], lambda _i, _s: "act")  # type: ignore[arg-type]

    for bad_opts in ("opt_a", b"opt_a", bytearray(b"opt_a"), {"opt_a": 1}, [""], ["  "], [None]):
        with pytest.raises(ValueError):
            partition_possible_vs_confirmed(["task_1"], bad_opts, ["opt_a"], lambda _i, _s: "act")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            partition_possible_vs_confirmed(["task_1"], [], bad_opts, lambda _i, _s: "act")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="callable"):
        partition_possible_vs_confirmed(["task_1"], [], ["opt_a"], None)  # type: ignore[arg-type]

    for bad_max in (0, -2, True, False, 2.5, "4"):
        with pytest.raises(ValueError, match="max_supersets"):
            partition_possible_vs_confirmed(
                ["task_1"], [], ["opt_a"], lambda _i, _s: "act", max_supersets=bad_max  # type: ignore[arg-type]
            )

    for bad_ret in ("", "   ", 1, True, ["act"]):
        with pytest.raises(ValueError, match="decide_item"):
            partition_possible_vs_confirmed(
                ["task_1"], [], ["opt_a"], lambda _i, s, r=bad_ret: r if s else None  # type: ignore[return-value]
            )


def test_batch_controls_files_pass_strict_v6_domain_neutrality() -> None:
    strict_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    owned_paths = (
        "workshop/batch_controls.py",
        "experiments/batch_controls.py",
        "tests/test_batch_controls.py",
    )
    offenses: list[str] = []
    for rel in owned_paths:
        path = REPO_ROOT / rel
        assert path.is_file(), f"missing expected file {rel}"
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = strict_pattern.search(line)
            if match:
                offenses.append(f"{rel}:{lineno}: matched {match.group(0)!r}")
    assert not offenses, "Forbidden vocabulary detected:\n" + "\n".join(offenses)
