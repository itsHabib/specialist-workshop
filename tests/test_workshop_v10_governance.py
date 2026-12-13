"""Comprehensive unit tests for Specialist Workshop 10.0 governance modules.

Covers:
1. ``workshop.holdout_wear_budget`` (sequential alpha-spending schedules, Thresholdout
   noise masking, deterministic group-bootstrap intervals, cohort retirement, and
   unsealed composite-bundle interaction auditing).
2. ``workshop.blind_consensus_arbiter`` (SHA-256 anonymization, zero-leakage identity
   scrubbing, early-stop gating, anti-steamroll evidence-gated blocker adjudication,
   and exact hypergeometric / Fisher temporal step-change detection).
3. Strict repository + v6+ domain-neutrality vocabulary verification across all three
   owned files.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from tests.test_domain_neutrality import (
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _compile_word_regex,
)
from workshop.blind_consensus_arbiter import (
    AnonymizedCrossExamArbiter,
    BlockerClaim,
    BlockerRebuttal,
    ConsensusOutcome,
    ConsensusVerdictReport,
    RebuttalDecision,
    Round1ReviewerVote,
    Round2ReviewerVote,
    StepChangeAuditReport,
    TemporalStepChangeDetector,
    TimeWindowObservation,
    _fisher_exact_p_value,
    adjudicate_blind_consensus,
    detect_temporal_step_change,
)
from workshop.holdout_wear_budget import (
    AdaptiveHoldoutWearTracker,
    AlphaSpendingSchedule,
    CohortHealthStatus,
    CohortWearReport,
    HoldoutReadReceipt,
    HoldoutReadRequest,
    audit_cohort_wear,
)


REPO_ROOT = Path(__file__).resolve().parent.parent

OWNED_V10_GOVERNANCE_FILES: tuple[str, ...] = (
    "workshop/holdout_wear_budget.py",
    "workshop/blind_consensus_arbiter.py",
    "tests/test_workshop_v10_governance.py",
)


def _prereg_hash(tag: str) -> str:
    return hashlib.sha256(f"prereg:{tag}".encode("utf-8")).hexdigest()


def _make_positive_deltas(prefix: str, count: int, base: float, spread: float = 0.01) -> dict[str, float]:
    return {
        f"{prefix}_{i:02d}": base + spread * ((i % 5) - 2) / 2.0
        for i in range(count)
    }


# ---------------------------------------------------------------------------
# 1. AdaptiveHoldoutWearTracker & Sequential Alpha-Spending Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("schedule", list(AlphaSpendingSchedule))
@pytest.mark.parametrize("total_alpha,max_reads", [(0.05, 1), (0.05, 5), (0.01, 4), (0.10, 8)])
def test_alpha_spending_schedules_respect_total_budget(
    schedule: AlphaSpendingSchedule,
    total_alpha: float,
    max_reads: int,
) -> None:
    tracker = AdaptiveHoldoutWearTracker(
        "cohort_alpha_check",
        total_alpha=total_alpha,
        max_reads=max_reads,
        schedule=schedule,
    )
    allocations = [tracker.allocated_alpha_for_read(r) for r in range(1, max_reads + 1)]
    assert all(a > 0.0 for a in allocations)
    assert sum(allocations) <= total_alpha + 1e-12

    if schedule == AlphaSpendingSchedule.POCOCK:
        for a in allocations:
            assert a == pytest.approx(total_alpha / max_reads, rel=1e-12)
        sidak_union = 1.0 - math.prod(1.0 - a for a in allocations)
        assert sidak_union <= total_alpha + 1e-12

    elif schedule == AlphaSpendingSchedule.HOLM_SIDAK:
        expected_first = 1.0 - (1.0 - total_alpha) ** (1.0 / max_reads)
        assert allocations[0] == pytest.approx(expected_first, rel=1e-12)
        assert sum(allocations) == pytest.approx(total_alpha, rel=1e-12)

    elif schedule == AlphaSpendingSchedule.EXPONENTIAL_DECAY:
        for idx, a in enumerate(allocations, start=1):
            assert a == pytest.approx(total_alpha * (0.5 ** idx), rel=1e-12)
        # Valid even for unbounded horizons beyond max_reads.
        unbounded_sum = sum(tracker.allocated_alpha_for_read(r) for r in range(1, 51))
        assert unbounded_sum <= total_alpha + 1e-12

    elif schedule == AlphaSpendingSchedule.OBRIEN_FLEMING and max_reads >= 3:
        # Conservative early reads, larger late budget.
        assert allocations[0] < allocations[-1]
        assert sum(allocations) == pytest.approx(total_alpha, rel=1e-10)


def test_thresholdout_masks_small_gap_and_reveals_overfit_breach() -> None:
    tracker = AdaptiveHoldoutWearTracker(
        "cohort_thresholdout",
        total_alpha=0.05,
        max_reads=5,
        schedule=AlphaSpendingSchedule.HOLM_SIDAK,
        thresholdout_tolerance=0.015,
        bootstrap_resamples=400,
    )

    # Read 1: holdout mean (0.046) is within 0.015 of dev mean (0.050) -> masked to dev mean.
    r1 = tracker.record_read(
        HoldoutReadRequest(
            read_id="read_masked",
            rule_ids=("R_filter",),
            prereg_sha256=_prereg_hash("masked_1"),
            dev_group_deltas=_make_positive_deltas("dev", 10, base=0.050, spread=0.004),
            holdout_group_deltas=_make_positive_deltas("hold", 10, base=0.046, spread=0.004),
            min_expected_lift=0.01,
        )
    )
    assert isinstance(r1, HoldoutReadReceipt)
    assert r1.read_index == 1
    assert r1.thresholdout_masked is True
    assert r1.overfit_gap_detected is False
    assert r1.reported_mean_delta == pytest.approx(r1.dev_mean_delta, rel=1e-12)
    assert r1.passed_bar is True
    assert r1.unadjusted_fwer_if_naive_005 == pytest.approx(0.05, rel=1e-12)

    # Read 2: dev mean (0.080) strongly overstates holdout mean (0.010) -> gap 0.070 > 0.015.
    r2 = tracker.record_read(
        HoldoutReadRequest(
            read_id="read_overfit",
            rule_ids=("R_ranker",),
            prereg_sha256=_prereg_hash("overfit_2"),
            dev_group_deltas=_make_positive_deltas("dev", 10, base=0.080, spread=0.004),
            holdout_group_deltas=_make_positive_deltas("hold", 10, base=0.010, spread=0.040),
            min_expected_lift=0.02,
        )
    )
    assert r2.read_index == 2
    assert r2.thresholdout_masked is False
    assert r2.overfit_gap_detected is True
    assert r2.reported_mean_delta == pytest.approx(0.010, abs=1e-12)
    assert r2.passed_bar is False
    assert r2.unadjusted_fwer_if_naive_005 == pytest.approx(1.0 - (0.95 ** 2), rel=1e-12)

    report = audit_cohort_wear(tracker)
    assert report.overfit_breach_count == 1
    assert report.reads_used == 2
    assert report.status == CohortHealthStatus.HEALTHY


def test_deterministic_bootstrap_ci_and_outlier_group_bar_protection() -> None:
    dev = _make_positive_deltas("dev", 8, base=0.05, spread=0.01)
    hold_forward = {f"h_{i:02d}": 0.04 + 0.015 * ((i % 4) - 1) for i in range(12)}
    hold_reversed = dict(reversed(list(hold_forward.items())))

    t1 = AdaptiveHoldoutWearTracker(
        "cohort_det",
        total_alpha=0.05,
        max_reads=5,
        schedule=AlphaSpendingSchedule.OBRIEN_FLEMING,
        bootstrap_resamples=500,
    )
    t2 = AdaptiveHoldoutWearTracker(
        "cohort_det",
        total_alpha=0.05,
        max_reads=5,
        schedule=AlphaSpendingSchedule.OBRIEN_FLEMING,
        bootstrap_resamples=500,
    )

    prereg = _prereg_hash("determinism_seed")
    rec1 = t1.record_read(
        HoldoutReadRequest(
            read_id="r1",
            rule_ids=("R_a",),
            prereg_sha256=prereg,
            dev_group_deltas=dev,
            holdout_group_deltas=hold_forward,
        )
    )
    rec2 = t2.record_read(
        HoldoutReadRequest(
            read_id="r1",
            rule_ids=("R_a",),
            prereg_sha256=prereg,
            dev_group_deltas=dev,
            holdout_group_deltas=hold_reversed,
        )
    )
    assert rec1.adjusted_ci_lower == rec2.adjusted_ci_lower
    assert rec1.adjusted_ci_upper == rec2.adjusted_ci_upper
    assert rec1.adjusted_ci_lower < rec1.adjusted_ci_upper

    # Outlier-skewed groups: 2 huge winners, 8 losers -> fewer groups better than worse -> fails bar.
    skewed_holdout = {
        **{f"win_{i}": 5.0 for i in range(2)},
        **{f"lose_{i}": -0.01 for i in range(8)},
    }
    rec_skew = t1.record_read(
        HoldoutReadRequest(
            read_id="r2_skew",
            rule_ids=("R_skew",),
            prereg_sha256=_prereg_hash("skew_check"),
            dev_group_deltas=dev,
            holdout_group_deltas=skewed_holdout,
            min_expected_lift=-0.5,
        )
    )
    assert rec_skew.adjusted_ci_lower > -0.5
    assert rec_skew.passed_bar is False

    # Under O'Brien-Fleming, read 1 has much tighter alpha than read 5 -> strictly wider CI.
    t_obf = AdaptiveHoldoutWearTracker(
        "cohort_obf_width",
        total_alpha=0.05,
        max_reads=5,
        schedule=AlphaSpendingSchedule.OBRIEN_FLEMING,
        bootstrap_resamples=1000,
    )
    widths: list[float] = []
    for idx in range(1, 6):
        rec = t_obf.record_read(
            HoldoutReadRequest(
                read_id=f"obf_{idx}",
                rule_ids=(f"R_{idx}",),
                prereg_sha256=_prereg_hash(f"obf_{idx}"),
                dev_group_deltas=dev,
                holdout_group_deltas=hold_forward,
            )
        )
        widths.append(rec.adjusted_ci_upper - rec.adjusted_ci_lower)
    assert widths[0] > widths[-1]


def test_cohort_retirement_lifecycle_and_strict_refusal_guards() -> None:
    tracker = AdaptiveHoldoutWearTracker(
        "cohort_retire",
        total_alpha=0.05,
        max_reads=4,
        schedule=AlphaSpendingSchedule.POCOCK,
        bootstrap_resamples=200,
    )
    dev = {"d1": 0.04, "d2": 0.05, "d3": 0.06}
    hold = {"h1": 0.04, "h2": 0.05, "h3": 0.06}

    # Malformed SHA-256 rejected.
    with pytest.raises(ValueError, match="64-character"):
        HoldoutReadRequest(
            read_id="bad_hash",
            rule_ids=("R1",),
            prereg_sha256="not-a-sha256",
            dev_group_deltas=dev,
            holdout_group_deltas=hold,
        )

    # Overlapping dev/holdout group_id rejected.
    with pytest.raises(ValueError, match="disjoint"):
        HoldoutReadRequest(
            read_id="overlap",
            rule_ids=("R1",),
            prereg_sha256=_prereg_hash("overlap"),
            dev_group_deltas={"shared_g": 0.05, "d2": 0.05},
            holdout_group_deltas={"shared_g": 0.05, "h2": 0.05},
        )

    r1 = tracker.record_read(
        HoldoutReadRequest("r1", ("R1",), _prereg_hash("1"), dev, hold)
    )
    assert r1.cohort_status_after == CohortHealthStatus.HEALTHY

    # Duplicate read_id rejected.
    with pytest.raises(ValueError, match="Duplicate read_id"):
        tracker.record_read(
            HoldoutReadRequest("r1", ("R2",), _prereg_hash("dup_id"), dev, hold)
        )

    # Duplicate prereg_sha256 rejected.
    with pytest.raises(ValueError, match="Duplicate prereg_sha256"):
        tracker.record_read(
            HoldoutReadRequest("r_dup_hash", ("R2",), _prereg_hash("1"), dev, hold)
        )

    r2 = tracker.record_read(
        HoldoutReadRequest("r2", ("R2",), _prereg_hash("2"), dev, hold)
    )
    assert r2.cohort_status_after == CohortHealthStatus.HEALTHY

    # Read 3 of 4 = 75% consumed -> NEAR_BUDGET_WARNING.
    r3 = tracker.record_read(
        HoldoutReadRequest("r3", ("R3",), _prereg_hash("3"), dev, hold)
    )
    assert r3.cohort_status_after == CohortHealthStatus.NEAR_BUDGET_WARNING

    # Read 4 of 4 = 100% consumed -> WORN_OUT_ROTATE_COHORT.
    r4 = tracker.record_read(
        HoldoutReadRequest("r4", ("R4",), _prereg_hash("4"), dev, hold)
    )
    assert r4.cohort_status_after == CohortHealthStatus.WORN_OUT_ROTATE_COHORT

    # Read 5 refused with RuntimeError!
    with pytest.raises(RuntimeError, match="WORN_OUT_ROTATE_COHORT"):
        tracker.record_read(
            HoldoutReadRequest("r5", ("R5",), _prereg_hash("5"), dev, hold)
        )

    # Exponential decay hits >= 75% alpha warning on read 2 even when max_reads == 5.
    exp_tracker = AdaptiveHoldoutWearTracker(
        "cohort_exp",
        total_alpha=0.05,
        max_reads=5,
        schedule=AlphaSpendingSchedule.EXPONENTIAL_DECAY,
        bootstrap_resamples=100,
    )
    e1 = exp_tracker.record_read(HoldoutReadRequest("e1", ("R1",), _prereg_hash("e1"), dev, hold))
    assert e1.cohort_status_after == CohortHealthStatus.HEALTHY
    e2 = exp_tracker.record_read(HoldoutReadRequest("e2", ("R2",), _prereg_hash("e2"), dev, hold))
    assert e2.cohort_status_after == CohortHealthStatus.NEAR_BUDGET_WARNING


def test_unsealed_composite_bundle_warning_and_json_serialization() -> None:
    tracker = AdaptiveHoldoutWearTracker(
        "cohort_bundles",
        total_alpha=0.05,
        max_reads=6,
        schedule=AlphaSpendingSchedule.HOLM_SIDAK,
        bootstrap_resamples=200,
    )
    dev = {"d1": 0.03, "d2": 0.04, "d3": 0.05}
    hold = {"h1": 0.03, "h2": 0.04, "h3": 0.05}

    # Three solo reads for R_a, R_b, R_c, plus a partial pair (R_a, R_b).
    tracker.record_read(HoldoutReadRequest("solo_a", ("R_a",), _prereg_hash("sa"), dev, hold))
    tracker.record_read(HoldoutReadRequest("solo_b", ("R_b",), _prereg_hash("sb"), dev, hold))
    tracker.record_read(HoldoutReadRequest("solo_c", ("R_c",), _prereg_hash("sc"), dev, hold))
    tracker.record_read(
        HoldoutReadRequest("pair_ab", ("R_b", "R_a"), _prereg_hash("pab"), dev, hold)
    )

    # Releasing R_a + R_b + R_c without a joint sealed read triggers warning!
    untested_report = tracker.audit(candidate_release_bundle=("R_c", "R_a", "R_b"))
    assert isinstance(untested_report, CohortWearReport)
    assert untested_report.tested_solo_rules == ("R_a", "R_b", "R_c")
    assert untested_report.tested_bundles == (("R_a", "R_b"),)
    assert untested_report.candidate_release_bundle_tested_jointly is False
    assert untested_report.untested_interaction_warning is not None
    assert "R_a" in untested_report.untested_interaction_warning

    # Jointly reading (R_c, R_a, R_b) clears the warning regardless of argument ordering.
    joint_receipt = tracker.record_read(
        HoldoutReadRequest(
            "joint_abc",
            ("R_c", "R_b", "R_a"),
            _prereg_hash("jabc"),
            dev,
            hold,
        )
    )
    assert joint_receipt.rule_ids == ("R_a", "R_b", "R_c")

    verified_report = audit_cohort_wear(
        tracker,
        candidate_release_bundle=("R_a", "R_b", "R_c"),
    )
    assert verified_report.candidate_release_bundle_tested_jointly is True
    assert verified_report.untested_interaction_warning is None
    assert ("R_a", "R_b", "R_c") in verified_report.tested_bundles

    # Verify JSON round-trip of receipt and wear report.
    receipt_json = json.loads(json.dumps(joint_receipt.to_dict()))
    report_json = json.loads(json.dumps(verified_report.to_dict()))
    assert receipt_json["rule_ids"] == ["R_a", "R_b", "R_c"]
    assert report_json["status"] == verified_report.status.value
    assert report_json["candidate_release_bundle_tested_jointly"] is True


# ---------------------------------------------------------------------------
# 2. AnonymizedCrossExamArbiter (Blind 2-Round Consensus) Tests
# ---------------------------------------------------------------------------


def test_sha256_anonymization_determinism_and_zero_identity_leakage() -> None:
    arbiter = AnonymizedCrossExamArbiter()

    seats = ["seat_alpha", "seat_beta", "seat_gamma"]
    map_a = arbiter.assign_anonymous_labels("sess_001", seats)
    map_b = arbiter.assign_anonymous_labels("sess_001", list(reversed(seats)))
    assert map_a == map_b
    assert sorted(map_a.values()) == ["Reviewer A", "Reviewer B", "Reviewer C"]

    # Confirm > 26 seats extend cleanly to AA, AB.
    many_seats = [f"seat_{i:02d}" for i in range(28)]
    many_map = arbiter.assign_anonymous_labels("sess_many", many_seats)
    assert "Reviewer AA" in many_map.values()
    assert "Reviewer AB" in many_map.values()

    # Deliberately plant seat_id, model_family, and role_lens tokens inside every text field.
    r1_votes = [
        Round1ReviewerVote(
            seat_id="seat_omega_1",
            model_family="Atlas-Pro-9",
            stance="APPROVE",
            confidence=0.88,
            summary="As seat_omega_1 (Atlas-Pro-9) acting as latency_auditor, latency looks safe.",
            role_lens="latency_auditor",
        ),
        Round1ReviewerVote(
            seat_id="seat_sigma_2",
            model_family="Helios-Ultra-4",
            stance="REJECT",
            confidence=0.92,
            summary="seat_sigma_2 via helios-ultra-4 under security_skeptic flags auth bypass.",
            blocking_issues=(
                BlockerClaim(
                    blocker_id="seat_sigma_2_blk",
                    claim="Auth middleware skips token expiry check reported by security skeptic",
                    evidence="Trace from seat_sigma_2 on Helios-Ultra-4 failed expired-token test",
                    proposed_fix="Enforce expiry check before routing (per latency auditor review)",
                ),
            ),
            role_lens="security_skeptic",
        ),
        Round1ReviewerVote(
            seat_id="seat_tau_3",
            model_family="Atlas-Pro-9",
            stance="APPROVE",
            confidence=0.80,
            summary="seat_tau_3 agrees with seat_omega_1 from Atlas-Pro-9 perspective.",
            role_lens="cost_reviewer",
        ),
    ]

    brief, canonical_blockers = arbiter.build_rebuttal_brief(
        "sess_scrub",
        "Should we ship auth middleware v3?",
        r1_votes,
    )
    assert len(canonical_blockers) == 1
    assert canonical_blockers[0]["canonical_blocker_id"] == "R1-B1"

    # Reviewers appear strictly in Reviewer A -> Reviewer B -> Reviewer C order.
    pos_a = brief.index("## Reviewer A")
    pos_b = brief.index("## Reviewer B")
    pos_c = brief.index("## Reviewer C")
    assert pos_a < pos_b < pos_c

    # Zero leakage of any seat_id, model_family, or role_lens (case-insensitive) in brief or blockers.
    serialized_blockers = json.dumps(canonical_blockers).lower()
    lower_brief = brief.lower()
    for vote in r1_votes:
        for secret in (vote.seat_id, vote.model_family, vote.role_lens):
            if not secret:
                continue
            assert secret.lower() not in lower_brief
            assert secret.lower() not in serialized_blockers
            assert secret.replace("_", " ").lower() not in lower_brief

    # Verify recommended_roles_upgrade flags duplicate model_family ("Atlas-Pro-9" x 2).
    verdict = arbiter.adjudicate("sess_scrub", "Should we ship auth middleware v3?", r1_votes)
    assert verdict.recommended_roles_upgrade is True
    assert verdict.distinct_family_count == 2


def test_round1_quorum_abort_and_early_stop_gate() -> None:
    arbiter = AnonymizedCrossExamArbiter(min_quorum=2)

    # Quorum aborted when fewer than min_quorum valid non-abstain votes exist.
    abstain_votes = [
        Round1ReviewerVote("s1", "fam_a", "APPROVE", 0.9, "Looks solid."),
        Round1ReviewerVote("s2", "fam_b", "ABSTAIN", 0.1, "Insufficient context."),
        Round1ReviewerVote("s3", "fam_c", "", 0.0, "Empty stance counts as abstention."),
    ]
    q_report = arbiter.adjudicate("sess_quorum", "Deploy policy?", abstain_votes)
    assert q_report.outcome == ConsensusOutcome.QUORUM_ABORTED
    assert q_report.valid_voter_count == 1
    assert q_report.winning_stance is None
    assert q_report.recommended_roles_upgrade is False

    # Unanimous Round 1 with zero blockers triggers early stop even if r2_votes is omitted.
    unanimous_votes = [
        Round1ReviewerVote("s1", "fam_a", "APPROVE", 0.91, "All checks clear."),
        Round1ReviewerVote("s2", "fam_b", "APPROVE", 0.87, "Zero regressions."),
        Round1ReviewerVote("s3", "fam_c", "APPROVE", 0.95, "Verified invariant."),
    ]
    early = adjudicate_blind_consensus("sess_early", "Deploy policy?", unanimous_votes)
    assert early.outcome == ConsensusOutcome.AGREED
    assert early.rounds_executed == 1
    assert early.early_stopped is True
    assert early.winning_stance == "APPROVE"
    assert early.winning_share == pytest.approx(1.0)
    assert early.unresolved_blockers == ()
    assert early.preserved_dissent == ()


def test_anti_steamroll_blocks_ignored_or_weakly_refuted_minority_blocker() -> None:
    arbiter = AnonymizedCrossExamArbiter(
        convergence_threshold=0.66,
        min_quorum=2,
        min_refutation_evidence_chars=16,
    )
    r1 = [
        Round1ReviewerVote("s1", "fam_a", "SHIP", 0.90, "Throughput improved by 14%."),
        Round1ReviewerVote("s2", "fam_b", "SHIP", 0.85, "Memory usage stays bounded."),
        Round1ReviewerVote(
            "s3",
            "fam_c",
            "HOLD",
            0.93,
            "Found replay determinism regression on retry path.",
            blocking_issues=(
                BlockerClaim(
                    blocker_id="b_det",
                    claim="Retry path drops idempotency key under timeout",
                    evidence="Observed duplicate ledger rows in replay trace #418",
                    proposed_fix="Persist idempotency token before retry dispatch",
                ),
            ),
        ),
    ]

    # Case 1: Majority (2/3 = 66.7% >= 66%) completely ignores R1-B1 -> DEADLOCKED_NEEDS_HUMAN.
    r2_ignored = [
        Round2ReviewerVote("s1", "SHIP", 0.92, "Still looks good to ship."),
        Round2ReviewerVote("s2", "SHIP", 0.88, "Concur with shipping."),
        Round2ReviewerVote(
            "s3",
            "HOLD",
            0.95,
            "My blocker was never addressed.",
            rebuttals=(BlockerRebuttal("R1-B1", RebuttalDecision.MAINTAIN_DISSENT, "Unresolved."),),
        ),
    ]
    ignored_verdict = arbiter.adjudicate("sess_steamroll_1", "Ship v4?", r1, r2_ignored)
    assert ignored_verdict.outcome == ConsensusOutcome.DEADLOCKED_NEEDS_HUMAN
    assert ignored_verdict.rounds_executed == 2
    assert ignored_verdict.early_stopped is False
    assert ignored_verdict.winning_share == pytest.approx(2 / 3)
    assert len(ignored_verdict.unresolved_blockers) == 1
    assert ignored_verdict.unresolved_blockers[0]["canonical_blocker_id"] == "R1-B1"

    # Case 2: Majority gives short hand-waving (< 16 chars) -> STILL DEADLOCKED_NEEDS_HUMAN.
    r2_handwave = [
        Round2ReviewerVote(
            "s1",
            "SHIP",
            0.92,
            "Disagree.",
            rebuttals=(BlockerRebuttal("R1-B1", RebuttalDecision.REFUTE_WITH_EVIDENCE, "looks fine"),),
        ),
        Round2ReviewerVote(
            "s2",
            "SHIP",
            0.88,
            "Not a blocker.",
            rebuttals=(BlockerRebuttal("R1-B1", RebuttalDecision.REFUTE_WITH_EVIDENCE, "non-issue"),),
        ),
        Round2ReviewerVote(
            "s3",
            "HOLD",
            0.95,
            "No concrete refutation provided.",
            rebuttals=(BlockerRebuttal("R1-B1", RebuttalDecision.MAINTAIN_DISSENT, "Still broken."),),
        ),
    ]
    handwave_verdict = arbiter.adjudicate("sess_steamroll_2", "Ship v4?", r1, r2_handwave)
    assert handwave_verdict.outcome == ConsensusOutcome.DEADLOCKED_NEEDS_HUMAN
    assert len(handwave_verdict.unresolved_blockers) == 1
    assert handwave_verdict.unresolved_blockers[0]["reason"] == "insufficient_refutation_evidence"

    # Case 3: Only 1 of 2 non-author peers refutes with concrete evidence -> lacks majority peer refutation.
    r2_one_peer = [
        Round2ReviewerVote(
            "s1",
            "SHIP",
            0.92,
            "Refuted via trace.",
            rebuttals=(
                BlockerRebuttal(
                    "R1-B1",
                    RebuttalDecision.REFUTE_WITH_EVIDENCE,
                    "Trace #418 used pre-patch schema; post-patch retry persists key atomically.",
                ),
            ),
        ),
        Round2ReviewerVote("s2", "SHIP", 0.85, "No comment on blocker."),
        Round2ReviewerVote(
            "s3",
            "HOLD",
            0.91,
            "Standing by blocker.",
            rebuttals=(BlockerRebuttal("R1-B1", RebuttalDecision.MAINTAIN_DISSENT, "Unverified."),),
        ),
    ]
    one_peer_verdict = arbiter.adjudicate("sess_steamroll_3", "Ship v4?", r1, r2_one_peer)
    assert one_peer_verdict.outcome == ConsensusOutcome.DEADLOCKED_NEEDS_HUMAN
    assert len(one_peer_verdict.unresolved_blockers) == 1


def test_evidence_backed_refutation_author_concession_and_new_r2_blocker() -> None:
    arbiter = AnonymizedCrossExamArbiter(
        convergence_threshold=0.66,
        min_quorum=2,
        min_refutation_evidence_chars=16,
    )
    r1 = [
        Round1ReviewerVote("s1", "fam_a", "SHIP", 0.90, "Benchmarks pass."),
        Round1ReviewerVote("s2", "fam_b", "SHIP", 0.86, "Rollout plan verified."),
        Round1ReviewerVote(
            "s3",
            "fam_c",
            "HOLD",
            0.89,
            "Cache invalidation race suspected.",
            blocking_issues=(
                BlockerClaim(
                    blocker_id="blk_cache",
                    claim="Concurrent write invalidates stale version tag",
                    evidence="Hypothesized race during overlapping writes",
                ),
            ),
        ),
    ]

    # Case A: Both peers refute R1-B1 with concrete >= 16-char evidence -> CONVERGED_WITH_DISSENT.
    r2_refuted = [
        Round2ReviewerVote(
            "s1",
            "SHIP",
            0.93,
            "Refuted with CAS proof.",
            rebuttals=(
                BlockerRebuttal(
                    "R1-B1",
                    RebuttalDecision.REFUTE_WITH_EVIDENCE,
                    "Line 142 uses monotonic compare-and-swap epoch; stale tags are rejected.",
                ),
            ),
        ),
        Round2ReviewerVote(
            "s2",
            "SHIP",
            0.91,
            "Verified under stress test.",
            rebuttals=(
                BlockerRebuttal(
                    "R1-B1",
                    RebuttalDecision.SYNTHESIZE,
                    "Added 10k concurrent write stress test confirming zero stale cache reads.",
                ),
            ),
        ),
        Round2ReviewerVote(
            "s3",
            "HOLD",
            0.70,
            "Prefer waiting one more soak cycle.",
            rebuttals=(BlockerRebuttal("R1-B1", RebuttalDecision.MAINTAIN_DISSENT, "Conservative hold."),),
        ),
    ]
    refuted_report = arbiter.adjudicate("sess_refute", "Ship cache v2?", r1, r2_refuted)
    assert isinstance(refuted_report, ConsensusVerdictReport)
    assert refuted_report.outcome == ConsensusOutcome.CONVERGED_WITH_DISSENT
    assert refuted_report.winning_stance == "SHIP"
    assert refuted_report.winning_share == pytest.approx(2 / 3)
    assert refuted_report.unresolved_blockers == ()
    dissent_kinds = {item["kind"] for item in refuted_report.preserved_dissent}
    assert dissent_kinds == {"refuted_blocker", "minority_stance"}

    # JSON serialization round-trip check.
    encoded = json.loads(json.dumps(refuted_report.to_dict()))
    assert encoded["outcome"] == "CONVERGED_WITH_DISSENT"
    assert len(encoded["preserved_dissent"]) == 2

    # Case B: Author concedes and joins SHIP -> AGREED with zero dissent.
    r2_conceded = [
        Round2ReviewerVote("s1", "SHIP", 0.94, "Ready."),
        Round2ReviewerVote("s2", "SHIP", 0.92, "Ready."),
        Round2ReviewerVote(
            "s3",
            "SHIP",
            0.88,
            "Epoch check resolves my concern.",
            rebuttals=(BlockerRebuttal("R1-B1", RebuttalDecision.CONCEDE, "Verified CAS guard."),),
        ),
    ]
    agreed_report = arbiter.adjudicate("sess_concede", "Ship cache v2?", r1, r2_conceded)
    assert agreed_report.outcome == ConsensusOutcome.AGREED
    assert agreed_report.rounds_executed == 2
    assert agreed_report.early_stopped is False
    assert agreed_report.unresolved_blockers == ()
    assert agreed_report.preserved_dissent == ()

    # Case C: New blocker introduced in Round 2 forces DEADLOCKED_NEEDS_HUMAN.
    r2_new_blocker = [
        Round2ReviewerVote("s1", "SHIP", 0.94, "Ready."),
        Round2ReviewerVote(
            "s2",
            "SHIP",
            0.75,
            "Found schema migration lock issue in round 2.",
            new_blocking_issues=(
                BlockerClaim(
                    blocker_id="r2_lock",
                    claim="Index rebuild acquires exclusive table lock for 4 minutes",
                    evidence="EXPLAIN log shows ACCESS EXCLUSIVE lock on primary ledger table",
                ),
            ),
        ),
        Round2ReviewerVote(
            "s3",
            "SHIP",
            0.88,
            "Conceding R1-B1.",
            rebuttals=(BlockerRebuttal("R1-B1", RebuttalDecision.CONCEDE, "Resolved."),),
        ),
    ]
    new_blk_report = arbiter.adjudicate("sess_new_r2", "Ship cache v2?", r1, r2_new_blocker)
    assert new_blk_report.outcome == ConsensusOutcome.DEADLOCKED_NEEDS_HUMAN
    assert len(new_blk_report.unresolved_blockers) == 1
    assert new_blk_report.unresolved_blockers[0]["canonical_blocker_id"] == "R2-B1"

    # Case D: Author moves into winning stance without MAINTAIN_DISSENT -> resolves blocker -> AGREED.
    r2_author_moved = [
        Round2ReviewerVote("s1", "SHIP", 0.94, "Ready."),
        Round2ReviewerVote("s2", "SHIP", 0.91, "Ready."),
        Round2ReviewerVote("s3", "SHIP", 0.85, "Persuaded by peers, joining SHIP."),
    ]
    moved_report = arbiter.adjudicate("sess_moved", "Ship cache v2?", r1, r2_author_moved)
    assert moved_report.outcome == ConsensusOutcome.AGREED
    assert moved_report.unresolved_blockers == ()
    assert moved_report.preserved_dissent == ()

    # Case E: Round-2 tie (2 vs 2) -> DEADLOCKED_NEEDS_HUMAN with winning_stance=None.
    r1_four = [
        Round1ReviewerVote("s1", "fam_a", "OPT_A", 0.8, "Prefer A."),
        Round1ReviewerVote("s2", "fam_b", "OPT_A", 0.8, "Prefer A."),
        Round1ReviewerVote("s3", "fam_c", "OPT_B", 0.8, "Prefer B."),
        Round1ReviewerVote("s4", "fam_d", "OPT_B", 0.8, "Prefer B."),
    ]
    r2_tie = [
        Round2ReviewerVote("s1", "OPT_A", 0.8, "Still A."),
        Round2ReviewerVote("s2", "OPT_A", 0.8, "Still A."),
        Round2ReviewerVote("s3", "OPT_B", 0.8, "Still B."),
        Round2ReviewerVote("s4", "OPT_B", 0.8, "Still B."),
    ]
    tie_report = arbiter.adjudicate("sess_tie", "Pick option?", r1_four, r2_tie)
    assert tie_report.outcome == ConsensusOutcome.DEADLOCKED_NEEDS_HUMAN
    assert tie_report.winning_stance is None
    assert tie_report.winning_share == pytest.approx(0.5)

    # Case F: Round-2 quorum drop -> QUORUM_ABORTED at round 2.
    r2_drop = [
        Round2ReviewerVote("s1", "SHIP", 0.9, "Still ship."),
        Round2ReviewerVote("s2", "ABSTAIN", 0.1, "Abstaining."),
        Round2ReviewerVote("s3", "", 0.0, "Abstaining."),
    ]
    drop_report = arbiter.adjudicate("sess_drop", "Ship cache v2?", r1, r2_drop)
    assert drop_report.outcome == ConsensusOutcome.QUORUM_ABORTED
    assert drop_report.rounds_executed == 2
    assert drop_report.valid_voter_count == 1


# ---------------------------------------------------------------------------
# 3. Exact Hypergeometric / Fisher Temporal Step-Change Detector Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "b_tot,b_anom,a_tot,a_anom",
    [
        (12, 1, 10, 6),   # right tail
        (10, 6, 12, 1),   # left tail
        (10, 5, 10, 5),   # exact mode (symmetric)
        (20, 0, 8, 5),    # extreme upper corner
        (20, 5, 8, 0),    # extreme lower corner
        (15, 3, 15, 7),   # equal margins
        (7, 2, 19, 9),    # asymmetric margins
    ],
)
def test_exact_fisher_matches_combinatorial_reference(
    b_tot: int,
    b_anom: int,
    a_tot: int,
    a_anom: int,
) -> None:
    # Exact small-table check against math.comb for both upper-tail and two-sided Fisher test.
    n_total = b_tot + a_tot
    m_anom = b_anom + a_anom
    denom = math.comb(n_total, a_tot)

    pmf = {
        k: (math.comb(m_anom, k) * math.comb(n_total - m_anom, a_tot - k)) / denom
        for k in range(max(0, a_tot - (n_total - m_anom)), min(m_anom, a_tot) + 1)
    }
    expected_upper = sum(p for k, p in pmf.items() if k >= a_anom)
    p_obs = pmf[a_anom]
    expected_two_sided = sum(p for p in pmf.values() if p <= p_obs * (1.0 + 1e-12))

    assert _fisher_exact_p_value(b_tot, b_anom, a_tot, a_anom, two_sided=False) == pytest.approx(
        expected_upper, rel=1e-12, abs=1e-15
    )
    assert _fisher_exact_p_value(b_tot, b_anom, a_tot, a_anom, two_sided=True) == pytest.approx(
        expected_two_sided, rel=1e-12, abs=1e-15
    )


def test_temporal_step_change_flags_post_release_regression_and_handles_large_n() -> None:
    # Deliberately supply buckets out of timestamp order to verify sorting by timestamp_order.
    observations = [
        TimeWindowObservation("day_05", timestamp_order=5, total_count=20, anomaly_count=12),
        TimeWindowObservation("day_02", timestamp_order=2, total_count=70, anomaly_count=0),
        TimeWindowObservation("day_04_release", timestamp_order=4, total_count=21, anomaly_count=12),
        TimeWindowObservation("day_01", timestamp_order=1, total_count=70, anomaly_count=0),
        TimeWindowObservation("day_03", timestamp_order=3, total_count=70, anomaly_count=0),
    ]

    report = detect_temporal_step_change(observations, alpha=0.01)
    assert isinstance(report, StepChangeAuditReport)
    assert report.step_change_detected is True
    assert report.best_split_bucket_id == "day_04_release"
    assert report.before_total == 210
    assert report.before_anomalies == 0
    assert report.before_rate == pytest.approx(0.0)
    assert report.after_total == 41
    assert report.after_anomalies == 24
    assert report.after_rate == pytest.approx(24 / 41)
    assert report.rate_jump == pytest.approx(24 / 41)
    assert report.fisher_exact_p_value < 1e-10
    assert report.bonferroni_adjusted_p_value == pytest.approx(
        min(1.0, report.fisher_exact_p_value * 4), rel=1e-12
    )
    assert report.bonferroni_adjusted_p_value < 1e-9

    # JSON round-trip check.
    encoded = json.loads(json.dumps(report.to_dict()))
    assert encoded["best_split_bucket_id"] == "day_04_release"
    assert encoded["step_change_detected"] is True

    # Overflow safety check for N = 20,000+ observations.
    large_obs = [
        TimeWindowObservation("w1", 1, 5000, 25),
        TimeWindowObservation("w2", 2, 5000, 25),
        TimeWindowObservation("w3_shift", 3, 5000, 200),
        TimeWindowObservation("w4", 4, 5000, 200),
    ]
    large_report = detect_temporal_step_change(large_obs, alpha=0.01)
    assert large_report.step_change_detected is True
    assert large_report.best_split_bucket_id == "w3_shift"
    assert large_report.fisher_exact_p_value < 1e-50
    assert math.isfinite(large_report.bonferroni_adjusted_p_value)


def test_temporal_step_change_steady_stream_improvement_and_edge_cases() -> None:
    # Steady baseline stream should not trigger false step-change alarm.
    steady = [
        TimeWindowObservation(f"b_{i}", i, 100, 5 + (i % 2))
        for i in range(6)
    ]
    steady_report = detect_temporal_step_change(steady, alpha=0.01)
    assert steady_report.step_change_detected is False
    assert steady_report.bonferroni_adjusted_p_value >= 0.01

    # Post-release improvement (anomaly drop from 24/41 to 0/210):
    # upper-tail detector ignores drops; two-sided detector flags bidirectional shift.
    improved = [
        TimeWindowObservation("pre_1", 1, 21, 12),
        TimeWindowObservation("pre_2", 2, 20, 12),
        TimeWindowObservation("post_fix", 3, 105, 0),
        TimeWindowObservation("post_2", 4, 105, 0),
    ]
    upper_detector = TemporalStepChangeDetector(alpha=0.01, two_sided=False)
    assert upper_detector.detect(improved).step_change_detected is False

    two_sided_detector = TemporalStepChangeDetector(alpha=0.01, two_sided=True)
    two_sided_report = two_sided_detector.detect(improved)
    assert two_sided_report.step_change_detected is True
    assert two_sided_report.best_split_bucket_id == "post_fix"
    assert two_sided_report.rate_jump < -0.5
    assert two_sided_report.fisher_exact_p_value < 1e-10

    # Single-bucket degenerate input.
    single = detect_temporal_step_change([TimeWindowObservation("only", 1, 50, 2)])
    assert single.best_split_bucket_id is None
    assert single.step_change_detected is False
    assert single.fisher_exact_p_value == 1.0


# ---------------------------------------------------------------------------
# 4. Strict Domain-Neutrality Self-Check Across Owned v10 Governance Files
# ---------------------------------------------------------------------------


def test_owned_v10_governance_files_contain_zero_strict_forbidden_vocabulary() -> None:
    strict_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    offenses: list[str] = []
    for rel in OWNED_V10_GOVERNANCE_FILES:
        path = REPO_ROOT / rel
        assert path.is_file(), f"Expected owned file missing: {rel}"
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = strict_pattern.search(line)
            if match:
                offenses.append(f"{rel}:{lineno}: matched {match.group(0)!r}")
    assert not offenses, "Strict v6+ domain-neutrality violated:\n" + "\n".join(offenses)
