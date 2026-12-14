"""Unit tests for Specialist Workshop 9.0 evaluation, rule-interaction, and causal-lifecycle modules."""

from __future__ import annotations

import pytest

from workshop import (
    CausalPlanTimeStateSimulator,
    FeasibilityObservation,
    FeasibilityVsHabitScorecard,
    LifecycleStageSpec,
    PolicyStageOutcome,
    RuleCompositionOrderVerifier,
    RuleStep,
    audit_rule_interactions,
    drop_keys_projector,
    evaluate_causal_lifecycle,
    evaluate_feasibility_and_agreement,
    prefix_phase_projector,
)


def test_feasibility_scorecard_separates_hard_vetoes_from_habit_agreement() -> None:
    observations = [
        FeasibilityObservation(
            record_id=f"r{i}",
            group_id=f"g{i % 5}",
            ground_truth_action="route_a",
            proposed_action="route_b" if i % 2 == 0 else "route_a",
            ground_truth_blocked=False,
            proposed_feasible=True,
            weight=1.0,
            baseline_cost=10.0,
            proposed_cost=10.5,
            equivalent_actions=("route_b",),
        )
        for i in range(20)
    ]

    report = evaluate_feasibility_and_agreement(
        observations,
        max_false_veto_rate=0.02,
        max_cost_ratio=1.10,
    )
    assert report.passed_all_gates is True
    assert report.false_veto_rate_weighted == 0.0
    assert report.exact_habit_agreement_weighted == pytest.approx(0.5)
    assert report.equivalent_habit_agreement_weighted == pytest.approx(1.0)
    assert report.total_cost_ratio == pytest.approx(1.05)

    # Even 100% exact habit agreement on remaining items fails if false vetoes breach bar.
    high_veto = list(observations)
    high_veto[0] = FeasibilityObservation(
        record_id="r0",
        group_id="g0",
        ground_truth_action="route_a",
        proposed_action="route_a",
        ground_truth_blocked=True,
        proposed_feasible=True,
    )
    bad = evaluate_feasibility_and_agreement(high_veto, max_false_veto_rate=0.02)
    assert bad.passes_feasibility_gate is False
    assert bad.passed_all_gates is False
    assert "false_veto_rate_exceeded" in bad.failed_gates


def test_paired_feasibility_comparison_rejects_habit_gain_that_hurts_feasibility() -> None:
    baseline = [
        FeasibilityObservation(
            record_id=f"r{i}",
            group_id=f"g{i // 2}",
            ground_truth_action="opt_1",
            proposed_action="opt_2",
            ground_truth_blocked=False,
            proposed_feasible=True,
            equivalent_actions=(),
        )
        for i in range(20)
    ]
    # Candidate mimics human habit on 80% of rows, but blocks valid ground truth on 15%.
    candidate = [
        FeasibilityObservation(
            record_id=f"r{i}",
            group_id=f"g{i // 2}",
            ground_truth_action="opt_1",
            proposed_action="opt_1" if i < 16 else "opt_2",
            ground_truth_blocked=(i >= 17),
            proposed_feasible=True,
        )
        for i in range(20)
    ]

    card = FeasibilityVsHabitScorecard(max_false_veto_rate=0.02)
    cmp = card.compare(baseline, candidate, n_resamples=200, seed=42)
    assert cmp.candidate_promoted is False
    assert "candidate_failed_feasibility_gate" in cmp.rejection_reasons
    assert cmp.habit_agreement_delta > 0.5

    # Clean candidate with zero false vetoes and better equivalent agreement is promoted.
    clean_candidate = [
        FeasibilityObservation(
            record_id=f"r{i}",
            group_id=f"g{i // 2}",
            ground_truth_action="opt_1",
            proposed_action="opt_1",
            ground_truth_blocked=False,
            proposed_feasible=True,
        )
        for i in range(20)
    ]
    ok_cmp = card.compare(
        baseline,
        clean_candidate,
        n_resamples=200,
        seed=42,
        require_positive_agreement_ci=True,
    )
    assert ok_cmp.candidate_promoted is True
    assert ok_cmp.better_groups == 10
    assert ok_cmp.worse_groups == 0
    assert ok_cmp.habit_agreement_ci[0] > 0.0


def test_rule_interaction_matrix_catches_upstream_starvation_and_recommends_swap() -> None:
    initial_state = {
        "candidate_channels": {"primary", "side_a", "side_b"},
        "active_upstream_channels": {"primary"},
        "boundary_items": {"b1", "b2", "b3", "b4"},
        "boundary_classified": set(),
        "narrowed_channels": None,
    }

    def rule_narrow_channels(state: dict) -> dict:
        out = dict(state)
        out["candidate_channels"] = set(state["candidate_channels"]) & set(
            state["active_upstream_channels"]
        )
        out["narrowed_channels"] = set(out["candidate_channels"])
        return out

    def rule_classify_boundary(state: dict) -> dict:
        out = dict(state)
        # Needs full candidate channel set (side_a + side_b) to detect boundary items.
        if {"side_a", "side_b"}.issubset(state["candidate_channels"]):
            out["boundary_classified"] = set(state["boundary_items"])
        else:
            out["boundary_classified"] = {"b1"}
        return out

    r_narrow = RuleStep(
        name="narrow_channels",
        apply=rule_narrow_channels,
        own_metric=lambda s: 1.0 if s["narrowed_channels"] == {"primary"} else 0.0,
        min_own_metric=0.9,
    )
    r_boundary = RuleStep(
        name="classify_boundary",
        apply=rule_classify_boundary,
        own_metric=lambda s: len(s["boundary_classified"]) / len(s["boundary_items"]),
        min_own_metric=0.8,
    )

    # Wrong order: narrow_channels starves classify_boundary (1.0 -> 0.25).
    bad_report = audit_rule_interactions(initial_state, [r_narrow, r_boundary])
    assert bad_report.passed is False
    kinds = {f.kind for f in bad_report.findings}
    assert "starvation" in kinds
    assert bad_report.recommended_order == ("classify_boundary", "narrow_channels")

    # Recommended order preserves both rules at 1.0.
    good_report = audit_rule_interactions(initial_state, [r_boundary, r_narrow])
    assert good_report.passed is True
    assert good_report.full_stack_scores["classify_boundary"] == pytest.approx(1.0)
    assert good_report.full_stack_scores["narrow_channels"] == pytest.approx(1.0)


def test_rule_interaction_matrix_catches_reject_cascade_noise_inflation() -> None:
    initial_state = {
        "micro_items": {"m1", "m2", "m3", "m4"},
        "rejected_pool": set(),
        "promoted_noise": set(),
    }

    def rule_drop_micro(state: dict) -> dict:
        out = dict(state)
        out["rejected_pool"] = set(state["rejected_pool"]) | set(state["micro_items"])
        return out

    def rule_release_rejected(state: dict) -> dict:
        out = dict(state)
        # Re-captures anything placed in rejected_pool into promoted_noise!
        out["promoted_noise"] = set(state["promoted_noise"]) | set(state["rejected_pool"])
        return out

    r_drop = RuleStep("drop_micro", rule_drop_micro, own_metric=lambda s: 1.0)
    r_release = RuleStep("release_rejected", rule_release_rejected, own_metric=lambda s: 1.0)

    verifier = RuleCompositionOrderVerifier(
        noise_metric=lambda s: len(s["promoted_noise"]) / len(s["micro_items"]),
        max_noise_synergy=0.05,
    )
    report = verifier.audit(initial_state, [r_drop, r_release])
    assert report.passed is False
    assert any(f.kind == "cascade_noise_inflation" for f in report.findings)


def test_causal_plan_time_simulator_catches_cold_start_silent_suppression() -> None:
    records = [
        {
            "id": f"rec_{i}",
            "upstream_jobs": [
                {"phase": "prep", "channel": "side_1"},
                {"phase": "final", "channel": "side_1"},
            ],
            "expected_side_items": 3,
        }
        for i in range(10)
    ]

    stages = [
        LifecycleStageSpec(
            stage_id="t0_cold_start",
            description="Bare live session before upstream prep runs",
            projector=drop_keys_projector(["upstream_jobs"]),
        ),
        LifecycleStageSpec(
            stage_id="t1_prep_only",
            description="Only upstream prep completed",
            projector=prefix_phase_projector("upstream_jobs", "phase", ["prep"]),
        ),
        LifecycleStageSpec(
            stage_id="t2_archive",
            description="Completed archive snapshot",
            projector=lambda rec: dict(rec),
            is_archive_reference=True,
        ),
    ]

    # Naive policy silently drops all side items when upstream_jobs is empty.
    def naive_policy(state: dict) -> dict:
        has_prep = any(j.get("phase") == "prep" for j in state.get("upstream_jobs", []))
        return {"emitted": 3 if has_prep else 0, "caveat": False}

    # Guarded policy emits a fallback with explicit caveat on cold start.
    def guarded_policy(state: dict) -> dict:
        has_prep = any(j.get("phase") == "prep" for j in state.get("upstream_jobs", []))
        return {"emitted": 3, "caveat": not has_prep}

    def scorer(ground_truth: dict, pred: dict) -> PolicyStageOutcome:
        expected = int(ground_truth["expected_side_items"])
        emitted = int(pred["emitted"])
        return PolicyStageOutcome(
            record_id=str(ground_truth["id"]),
            correct=(emitted == expected),
            emitted_count=emitted,
            expected_count=expected,
            false_veto=(emitted == 0 and expected > 0),
            explicit_caveat=bool(pred["caveat"]),
        )

    naive_report = evaluate_causal_lifecycle(records, naive_policy, stages, scorer)
    assert naive_report.cold_start_safe is False
    assert naive_report.worst_cold_start_drop == pytest.approx(1.0)
    assert naive_report.max_silent_suppression_rate == pytest.approx(1.0)

    sim = CausalPlanTimeStateSimulator(max_cold_start_drop=0.05)
    guarded_report = sim.evaluate(records, guarded_policy, stages, scorer)
    assert guarded_report.cold_start_safe is True
    assert guarded_report.worst_cold_start_drop == pytest.approx(0.0)
    assert guarded_report.max_silent_suppression_rate == pytest.approx(0.0)
    assert "transitions" not in guarded_report.to_dict()


def test_reordering_reveals_switches_hidden_by_identical_stage_scores() -> None:
    from experiments.decision_stability import compare

    stable, sensitive = compare()
    assert stable.stages == sensitive.stages
    assert [s.accuracy_rate for s in stable.stages] == [0.9, 0.9, 1.0]
    assert stable.cold_start_safe
    assert [t.changed for t in stable.transitions] == [0, 10]
    assert not sensitive.cold_start_safe
    reorder, more_evidence = sensitive.transitions
    assert (reorder.changed, reorder.regressions, reorder.recoveries) == (20, 10, 10)
    assert (more_evidence.changed, more_evidence.reversals) == (10, 10)
    assert len(sensitive.warnings) == 1
    assert "reordered" in sensitive.warnings[0]
    assert sensitive.to_dict()["transitions"][0]["expect_unchanged"] is True


def _replay(rows, *, controlled=True):
    stages = [
        LifecycleStageSpec(str(i), "", lambda row, i=i: row[i],
                           expect_unchanged=controlled and i == 1)
        for i in range(len(rows[0]))
    ]
    return evaluate_causal_lifecycle(
        rows, lambda observation: observation, stages,
        lambda _, obs: PolicyStageOutcome(obs[0], obs[1] == "yes", 1, 1, decision_key=obs[1]),
    )


def test_revisions_are_descriptive_unless_the_update_is_declared_irrelevant() -> None:
    rows = [[("a", "wait"), ("a", "no"), ("a", "other")]]
    observed = _replay(rows, controlled=False)
    assert observed.cold_start_safe
    assert observed.transitions[0].changed == 1
    assert observed.transitions[0].regressions == observed.transitions[0].recoveries == 0
    assert observed.transitions[-1].reversals == 0
    # A decision change can preserve correctness and still violate a declared control.
    controlled = _replay(rows)
    assert not controlled.cold_start_safe
    assert any("unchanged" in w for w in controlled.warnings)


def test_reversal_supports_repeated_observations() -> None:
    report = _replay([[("a", k) for k in ("yes", "no", "no", "yes")]], controlled=False)
    assert [t.reversals for t in report.transitions] == [0, 0, 1]


@pytest.mark.parametrize(("rows", "reason"), [
    ([[("a", "yes"), ("a", None)]], "decision_key"),
    ([[("a", "yes"), ("a", " ")]], "decision_key"),
    ([[("a", None), ("a", None)]], "decision_key"),
    ([[("a", "yes"), ("b", "yes")]], "record_id"),
    ([[("a", "yes"), ("a", "yes")]] * 2, "duplicate"),
])
def test_stability_requires_complete_paired_observations(rows, reason) -> None:
    with pytest.raises(ValueError, match=reason):
        _replay(rows)


def test_a_control_needs_a_preceding_observation() -> None:
    with pytest.raises(ValueError, match="first"):
        evaluate_causal_lifecycle(
            [{}], dict, [LifecycleStageSpec("first", "", dict, expect_unchanged=True)],
            lambda *_: PolicyStageOutcome("a", True, 1, 1, decision_key="yes"),
        )
