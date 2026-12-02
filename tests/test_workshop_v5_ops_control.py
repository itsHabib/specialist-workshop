"""Tests for Workshop 5.0 scoped objectives, transient observation guard, and apply/repair fidelity ledger."""

import copy
import math

import pytest

from workshop.apply_repair_ledger import (
    CoupledRepairValidator,
    ExecutionFidelityClassifier,
    audit_vacuous_pass,
)
from workshop.preflight import CascadePreflightAuditor, PreflightRefusalError
from workshop.scoped_objective import (
    CandidateProfile,
    FrictionDominanceGuard,
    RiskAndFrictionUnitSizer,
    ScopedChainRanker,
    audit_objective_scope_leakage,
)
from workshop.transient_guard import (
    CorroboratedAbortPolicy,
    MAX_TRANSIENT_EDGE_BYTES,
    TransientObservationGuard,
    compile_transient_guard_edge,
    verify_transient_guard_parity,
)


def _clean_preflight_records(n: int = 4) -> list[dict]:
    rows = []
    for i in range(n):
        target = "HASH_LOCAL" if i % 2 == 0 else "BROADCAST_READ"
        rows.append(
            {
                "case_id": f"case-{i}",
                "group_id": f"fam-{i // 2}",
                "job_id": f"job-{i}",
                "candidates": ["HASH_LOCAL", "BROADCAST_READ"],
                "target": target,
                "state": {"latency_budget_ms": 12.0 + i, "is_sharded": i % 2 == 1},
                "input_provenance": {
                    "grouping_source": "subgoal_grouper",
                    "stripped_human_stages": True,
                    "stripped_human_hints": True,
                    "upstream_source": "strategy_proposer",
                    "eval_join_key": "node_fingerprint",
                },
                "candidate_features": {
                    "HASH_LOCAL": {
                        "uncontended_share": 1.0 if i % 2 == 0 else 0.1,
                        "skew_score": 0.0,
                        "contention_count": 0 if i % 2 == 0 else 1,
                        "headroom_margin": 8.0 if i % 2 == 0 else 1.0,
                        "candidate_source": "strategy_proposer",
                    },
                    "BROADCAST_READ": {
                        "uncontended_share": 0.1 if i % 2 == 0 else 1.0,
                        "skew_score": 90.0,
                        "contention_count": 1 if i % 2 == 0 else 0,
                        "headroom_margin": 1.0 if i % 2 == 0 else 8.0,
                        "candidate_source": "strategy_proposer",
                    },
                },
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 1. Scoped Objective Audit, ScopedChainRanker, and RiskAndFrictionUnitSizer
# ---------------------------------------------------------------------------


def test_audit_objective_scope_leakage_and_preflight_wiring():
    leaked_records = _clean_preflight_records(4)
    leaked_records[0]["current_stage"] = "compaction_l1"
    leaked_records[0]["objective_nodes"] = [
        {"node_id": "n1", "node_owner_stage": "compaction_l1", "residual_penalty_applied": True},
        {"node_id": "n2", "node_owner_stage": "compaction_l2", "residual_penalty_applied": True},
    ]

    leak_report = audit_objective_scope_leakage(leaked_records)
    assert leak_report["passed"] is False
    assert leak_report["leaked_node_count"] == 1
    assert leak_report["offending_records"][0]["leaked_nodes"][0]["node_id"] == "n2"

    auditor = CascadePreflightAuditor()
    with pytest.raises(PreflightRefusalError) as exc:
        auditor.audit(leaked_records, config={"decision_unit": "job"}, bare_pipeline=True)
    assert any(v.code == "UNSCOPED_STAGE_OBJECTIVE" for v in exc.value.violations)

    # Disabling foreign residual penalty or setting in_scope_filtered=True passes cleanly
    scoped_records = copy.deepcopy(leaked_records)
    scoped_records[0]["objective_nodes"][1]["residual_penalty_applied"] = False
    assert audit_objective_scope_leakage(scoped_records)["passed"] is True
    assert auditor.audit(scoped_records, config={"decision_unit": "job"}, bare_pipeline=True)["passed"] is True

    filtered_records = copy.deepcopy(leaked_records)
    filtered_records[0]["in_scope_filtered"] = True
    assert audit_objective_scope_leakage(filtered_records)["passed"] is True


def test_scoped_chain_ranker_isolation_changeover_pareto_and_infeasible():
    profiles = [
        CandidateProfile("coarse_fast", granularity_floor=8.0, throughput_rate=100.0),
        CandidateProfile("mid_pass", granularity_floor=4.0, throughput_rate=50.0),
        CandidateProfile("fine_slow", granularity_floor=1.0, throughput_rate=10.0),
    ]
    nodes = [
        {"node_id": "in_coarse", "node_owner_stage": "stage_a", "work_units": 500.0, "required_granularity": 10.0},
        {"node_id": "in_fine", "node_owner_stage": "stage_a", "work_units": 20.0, "required_granularity": 1.5},
        # Huge foreign-stage node that must be completely ignored
        {"node_id": "foreign_huge", "node_owner_stage": "stage_b", "work_units": 99999.0, "required_granularity": 0.1},
    ]

    # Case A: low changeover cost favors 2-step coarse_fast -> fine_slow over 1-step fine_slow
    # coarse_fast -> fine_slow: 500/100 + 20/10 + 2*1.0 = 5 + 2 + 2 = 9.0
    # fine_slow alone: 520/10 + 1*1.0 = 53.0
    ranker = ScopedChainRanker(max_steps=3)
    res_low_switch = ranker.rank(
        workload_nodes=nodes,
        current_stage="stage_a",
        candidate_profiles=profiles,
        downstream_capacity=0.0,
        switch_cost=1.0,
    )
    assert res_low_switch["status"] == "ok"
    assert res_low_switch["in_scope_node_count"] == 2
    assert res_low_switch["out_of_scope_ignored_count"] == 1
    assert res_low_switch["best_chain"]["profile_chain"] == ["coarse_fast", "fine_slow"]
    assert res_low_switch["best_chain"]["changeover_latency"] == pytest.approx(2.0)
    assert res_low_switch["best_chain"]["processing_latency"] == pytest.approx(7.0)
    assert res_low_switch["best_chain"]["total_latency"] == pytest.approx(9.0)
    assert res_low_switch["best_chain"]["max_in_scope_residual"] == pytest.approx(0.0)

    # Case B: huge discrete switch_cost flips winner to single-step fine_slow
    # coarse_fast -> fine_slow: 7.0 + 2*100 = 207.0
    # fine_slow alone: 52.0 + 1*100 = 152.0
    res_high_switch = ranker.rank(
        workload_nodes=nodes,
        current_stage="stage_a",
        candidate_profiles=profiles,
        downstream_capacity=0.0,
        switch_cost=100.0,
    )
    assert res_high_switch["best_chain"]["profile_chain"] == ["fine_slow"]
    assert res_high_switch["best_chain"]["total_latency"] == pytest.approx(152.0)

    # Pareto frontier contains non-dominated chains (e.g. 1-step fine_slow vs 2-step coarse->fine in Case A)
    frontier_chains = [c["profile_chain"] for c in res_low_switch["pareto_frontier"]]
    assert ["coarse_fast", "fine_slow"] in frontier_chains
    assert ["fine_slow"] in frontier_chains
    # 3-step chain [coarse_fast, mid_pass, fine_slow] is strictly dominated by [coarse_fast, fine_slow]
    assert ["coarse_fast", "mid_pass", "fine_slow"] not in frontier_chains

    # Case C: unhandled_fraction_by_profile + infeasible downstream_capacity
    partial_nodes = [
        {
            "node_id": "hard_node",
            "node_owner_stage": "stage_a",
            "work_units": 100.0,
            "required_granularity": 1.0,
            "unhandled_fraction_by_profile": {
                "coarse_fast": 0.6,
                "mid_pass": 0.3,
                "fine_slow": 0.15,
            },
        }
    ]
    infeasible = ranker.rank(
        workload_nodes=partial_nodes,
        current_stage="stage_a",
        candidate_profiles=profiles,
        downstream_capacity=5.0,
        switch_cost=1.0,
    )
    assert infeasible["status"] == "infeasible_residual_cap"
    assert infeasible["best_chain"] is None
    assert infeasible["bottleneck_node_id"] == "hard_node"
    assert infeasible["min_achievable_residual"] == pytest.approx(15.0)


def test_friction_dominance_guard_and_unit_sizer_vs_naive_division():
    guard = FrictionDominanceGuard(max_overhead_ratio=0.25)
    assert guard.evaluate(expected_unit_gain=1.0, round_trip_overhead=0.20)["passed"] is True
    bad_overhead = guard.evaluate(expected_unit_gain=0.10, round_trip_overhead=0.05)
    assert bad_overhead["passed"] is False
    assert bad_overhead["code"] == "FRICTION_DOMINATES_GAIN"

    with pytest.raises(ValueError):
        guard.evaluate(expected_unit_gain=1.0, round_trip_overhead=-0.01)

    # Naive budget / cost explodes on tiny 0.02 unit_cost (1000 / 0.02 = 50,000 units),
    # whereas RiskAndFrictionUnitSizer enforces friction guard, unit_cost_floor, tail_risk_cap, and max_units.
    sizer = RiskAndFrictionUnitSizer(max_units=200, unit_cost_floor=1.0, max_overhead_ratio=0.25)
    naive_units = math.floor(1000.0 / 0.02)
    assert naive_units == 50_000

    # 1) High-overhead cheap task is rejected completely
    rejected = sizer.size(
        budget=1000.0,
        risk_cap=500.0,
        unit_cost=0.02,
        worst_case_unit_loss=1.0,
        expected_unit_gain=0.03,
        round_trip_overhead=0.02,
    )
    assert rejected["rejected"] is True
    assert rejected["units"] == 0
    assert rejected["binding_constraint"] == "friction_dominance_guard"
    assert rejected["code"] == "FRICTION_DOMINATES_GAIN"

    # 2) Low-overhead cheap task is bounded by unit_cost_floor (1.0) rather than 0.02
    floored = sizer.size(
        budget=50.0,
        risk_cap=1000.0,
        unit_cost=0.02,
        worst_case_unit_loss=1.0,
        expected_unit_gain=2.0,
        round_trip_overhead=0.1,
    )
    assert floored["rejected"] is False
    assert floored["units"] == 50
    assert floored["binding_constraint"] == "budget_with_floor"
    assert floored["effective_unit_cost"] == pytest.approx(1.0)
    assert floored["net_expected_gain"] == pytest.approx(50 * 1.9)

    # 3) Tail-risk cap binds strictly below budget_with_floor and max_units
    risk_capped = sizer.size(
        budget=1000.0,
        risk_cap=30.0,
        unit_cost=0.02,
        worst_case_unit_loss=2.5,
        expected_unit_gain=2.0,
        round_trip_overhead=0.2,
    )
    assert risk_capped["units"] == 12
    assert risk_capped["binding_constraint"] == "tail_risk_cap"

    # 4) max_units cap binds when budget and risk headroom are large
    max_capped = sizer.size(
        budget=5000.0,
        risk_cap=5000.0,
        unit_cost=1.0,
        worst_case_unit_loss=1.0,
        expected_unit_gain=2.0,
        round_trip_overhead=0.2,
    )
    assert max_capped["units"] == 200
    assert max_capped["binding_constraint"] == "max_units_cap"

    # 5) Zero capacity
    zero_cap = sizer.size(
        budget=0.5,
        risk_cap=100.0,
        unit_cost=0.02,
        worst_case_unit_loss=1.0,
        expected_unit_gain=2.0,
        round_trip_overhead=0.1,
    )
    assert zero_cap["units"] == 0
    assert zero_cap["binding_constraint"] == "zero_capacity"


# ---------------------------------------------------------------------------
# 2. TransientObservationGuard, CorroboratedAbortPolicy, and Edge Parity
# ---------------------------------------------------------------------------


def test_transient_guard_warmup_unreliable_catastrophic_and_k_of_m():
    guard = TransientObservationGuard(
        warmup_steps=3,
        warmup_seconds=10.0,
        max_relative_interval_width=0.15,
        min_midpoint_eps=1e-6,
    )
    policy = CorroboratedAbortPolicy(
        guard=guard,
        required_k=3,
        window_m=5,
        require_primary_corroboration=True,
    )

    # Validation checks
    with pytest.raises(ValueError):
        guard.inspect(0, 1.0, 10.0, 5.0, True)  # upper < lower
    with pytest.raises(ValueError):
        guard.inspect(0, math.nan, 5.0, 5.1, False)

    # Warmup spike (step < 3 or elapsed < 10.0) -> HOLD, does not pollute window
    r0 = policy.step(0, 2.0, 100.0, 101.0, True, primary_driver_corroborated=True)
    assert r0["classification"] == "WARMUP_BLACKOUT"
    assert r0["action"] == "HOLD"
    assert r0["window_filled"] == 0

    r1 = policy.step(3, 8.0, 100.0, 101.0, True, primary_driver_corroborated=True)
    assert r1["classification"] == "WARMUP_BLACKOUT"
    assert r1["action"] == "HOLD"
    assert r1["window_filled"] == 0

    # Wide noisy interval after warmup -> UNRELIABLE_OBSERVATION, never trips k_of_m
    for step in range(4, 10):
        rw = policy.step(step, 12.0 + step, 80.0, 120.0, True, primary_driver_corroborated=True)
        assert rw["classification"] == "UNRELIABLE_OBSERVATION"
        assert rw["action"] == "HOLD"
        assert rw["window_hits"] == 0
        assert rw["window_filled"] == 0

    # Uncorroborated reliable degradation -> hit=0 when require_primary_corroboration=True
    ru = policy.step(10, 25.0, 99.0, 101.0, True, primary_driver_corroborated=False)
    assert ru["classification"] == "RELIABLE_OBSERVATION"
    assert ru["action"] == "CONTINUE"
    assert ru["hit"] == 0
    assert ru["window_hits"] == 0
    assert ru["window_filled"] == 1

    # Corroborated persistent degradation: 3 hits inside window of 5 -> ABORT
    c1 = policy.step(11, 26.0, 99.0, 101.0, True, primary_driver_corroborated=True)
    assert c1["action"] == "CONTINUE"
    assert c1["window_hits"] == 1
    c_ok = policy.step(12, 27.0, 99.0, 101.0, False, primary_driver_corroborated=False)
    assert c_ok["action"] == "CONTINUE"
    assert c_ok["window_hits"] == 1
    c2 = policy.step(13, 28.0, 99.0, 101.0, True, primary_driver_corroborated=True)
    assert c2["action"] == "CONTINUE"
    assert c2["window_hits"] == 2
    c3 = policy.step(14, 29.0, 99.0, 101.0, True, primary_driver_corroborated=True)
    assert c3["action"] == "ABORT"
    assert c3["reason"] == "CORROBORATED_PERSISTENT_DEGRADATION"
    assert c3["window_hits"] == 3

    # Catastrophic invariant failure aborts immediately even during warmup
    policy.reset()
    rc = policy.step(0, 0.5, 99.0, 101.0, False, primary_driver_corroborated=False, catastrophic_invariant_failed=True)
    assert rc["action"] == "ABORT"
    assert rc["reason"] == "CATASTROPHIC_INVARIANT_FAILURE"


def test_transient_guard_edge_export_and_c99_js_py_parity():
    guard = TransientObservationGuard(
        warmup_steps=3,
        warmup_seconds=10.0,
        max_relative_interval_width=0.15,
        min_midpoint_eps=1e-6,
    )
    policy = CorroboratedAbortPolicy(
        guard=guard,
        required_k=3,
        window_m=5,
        require_primary_corroboration=True,
    )

    stream = [
        # Warmup spike (step < 3)
        {"step_index": 0, "elapsed_seconds": 1.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": True, "primary_driver_corroborated": True, "catastrophic_invariant_failed": False},
        # Warmup spike (elapsed < 10.0)
        {"step_index": 3, "elapsed_seconds": 9.5, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": True, "primary_driver_corroborated": True, "catastrophic_invariant_failed": False},
        # Wide noisy interval (rel_width = 0.40 > 0.15)
        {"step_index": 4, "elapsed_seconds": 12.0, "lower_bound": 80.0, "upper_bound": 120.0, "degradation_signal": True, "primary_driver_corroborated": True, "catastrophic_invariant_failed": False},
        # Near-zero midpoint unreliable check
        {"step_index": 5, "elapsed_seconds": 14.0, "lower_bound": -0.001, "upper_bound": 0.001, "degradation_signal": True, "primary_driver_corroborated": True, "catastrophic_invariant_failed": False},
        # Uncorroborated reliable degradation
        {"step_index": 6, "elapsed_seconds": 16.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": True, "primary_driver_corroborated": False, "catastrophic_invariant_failed": False},
        # Hit 1
        {"step_index": 7, "elapsed_seconds": 18.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": True, "primary_driver_corroborated": True, "catastrophic_invariant_failed": False},
        # Healthy step
        {"step_index": 8, "elapsed_seconds": 20.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": False, "primary_driver_corroborated": False, "catastrophic_invariant_failed": False},
        # Hit 2
        {"step_index": 9, "elapsed_seconds": 22.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": True, "primary_driver_corroborated": True, "catastrophic_invariant_failed": False},
        # Healthy steps evicting Hit 1 from window_m=5
        {"step_index": 10, "elapsed_seconds": 24.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": False, "primary_driver_corroborated": False, "catastrophic_invariant_failed": False},
        {"step_index": 11, "elapsed_seconds": 26.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": False, "primary_driver_corroborated": False, "catastrophic_invariant_failed": False},
        {"step_index": 12, "elapsed_seconds": 28.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": False, "primary_driver_corroborated": False, "catastrophic_invariant_failed": False},
        # Two consecutive corroborated hits -> total 2 in window (below k=3)
        {"step_index": 13, "elapsed_seconds": 30.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": True, "primary_driver_corroborated": True, "catastrophic_invariant_failed": False},
        {"step_index": 14, "elapsed_seconds": 32.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": True, "primary_driver_corroborated": True, "catastrophic_invariant_failed": False},
        # Third hit in window -> ABORT
        {"step_index": 15, "elapsed_seconds": 34.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": True, "primary_driver_corroborated": True, "catastrophic_invariant_failed": False},
        # Catastrophic invariant failure
        {"step_index": 16, "elapsed_seconds": 36.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": False, "primary_driver_corroborated": False, "catastrophic_invariant_failed": True},
    ]

    for target in ("py", "js", "c"):
        src = compile_transient_guard_edge(policy, target=target)
        assert len(src.encode("utf-8")) < MAX_TRANSIENT_EDGE_BYTES

    parity = verify_transient_guard_parity(policy, stream)
    assert parity["parity_ok"] is True
    assert parity["steps_tested"] == len(stream)
    assert parity["py_bytes"] < 15_000
    assert parity["js_bytes"] < 15_000
    assert parity["c_bytes"] < 15_000


# ---------------------------------------------------------------------------
# 3. Apply/Repair Fidelity Ledger, Vacuous Pass Audit, and Coupled Validator
# ---------------------------------------------------------------------------


def test_audit_vacuous_pass():
    # Zero effect coverage overrides passed=True -> passed=False
    v_cov = audit_vacuous_pass(
        {
            "passed": True,
            "target_nodes_total": 4,
            "target_nodes_affected": 2,
            "operations_emitted": 3,
            "effect_coverage": 0.0,
        }
    )
    assert v_cov["passed"] is False
    assert v_cov["code"] == "VACUOUS_PASS_ZERO_EFFECT"

    # Zero affected nodes when total > 0
    v_nodes = audit_vacuous_pass(
        {
            "passed": True,
            "target_nodes_total": 4,
            "target_nodes_affected": 0,
            "operations_emitted": 1,
            "effect_coverage": 0.5,
        }
    )
    assert v_nodes["passed"] is False
    assert v_nodes["code"] == "VACUOUS_PASS_ZERO_EFFECT"

    # Zero operations emitted
    v_ops = audit_vacuous_pass(
        {
            "passed": True,
            "target_nodes_total": 2,
            "target_nodes_affected": 2,
            "operations_emitted": 0,
            "effect_coverage": 1.0,
        }
    )
    assert v_ops["passed"] is False
    assert v_ops["code"] == "VACUOUS_PASS_ZERO_EFFECT"

    # Real non-vacuous pass remains True
    v_ok = audit_vacuous_pass(
        {
            "passed": True,
            "target_nodes_total": 4,
            "target_nodes_affected": 4,
            "operations_emitted": 2,
            "effect_coverage": 1.0,
        }
    )
    assert v_ok["passed"] is True
    assert v_ok["vacuous_pass"] is False


def test_execution_fidelity_classifier_and_defect_burndown():
    clf = ExecutionFidelityClassifier()
    episodes = [
        # 1. Upstream already satisfied
        {
            "case_id": "ep-1",
            "group_id": "g-1",
            "stage": "compaction",
            "pre_stage_remaining_work": 0.0,
            "planned_choice": "PASS_A",
            "applied_choice": "PASS_A",
            "verified_target_choice": "PASS_A",
        },
        # 2a. Host apply defect (error)
        {
            "case_id": "ep-2",
            "group_id": "g-1",
            "stage": "compaction",
            "pre_stage_remaining_work": 10.0,
            "planned_choice": "PASS_A",
            "applied_choice": "PASS_A",
            "host_apply_error": "ERR_BUFFER_LOCKED",
        },
        # 2b. Host apply defect (same error across another group)
        {
            "case_id": "ep-3",
            "group_id": "g-2",
            "stage": "compaction",
            "pre_stage_remaining_work": 10.0,
            "planned_choice": "PASS_A",
            "applied_choice": "PASS_A",
            "host_apply_error": "ERR_BUFFER_LOCKED",
        },
        # 2c. Host apply defect (choice mismatch)
        {
            "case_id": "ep-4",
            "group_id": "g-3",
            "stage": "compaction",
            "pre_stage_remaining_work": 10.0,
            "planned_choice": "PASS_A",
            "applied_choice": "PASS_FALLBACK",
        },
        # 3. Vacuous verifier defect
        {
            "case_id": "ep-5",
            "group_id": "g-2",
            "stage": "compaction",
            "pre_stage_remaining_work": 10.0,
            "planned_choice": "PASS_A",
            "applied_choice": "PASS_A",
            "verification_result": {
                "passed": True,
                "target_nodes_total": 3,
                "target_nodes_affected": 0,
                "operations_emitted": 0,
                "effect_coverage": 0.0,
            },
        },
        # 4. Model ranking miss (train_eligible=True)
        {
            "case_id": "ep-6",
            "group_id": "g-4",
            "stage": "compaction",
            "pre_stage_remaining_work": 10.0,
            "planned_choice": "PASS_B",
            "applied_choice": "PASS_B",
            "verified_target_choice": "PASS_A",
            "verification_result": {
                "passed": False,
                "target_nodes_total": 3,
                "target_nodes_affected": 3,
                "operations_emitted": 2,
                "effect_coverage": 0.8,
            },
            "alternative_succeeded": True,
        },
        # 5. Clean verified match (train_eligible=True)
        {
            "case_id": "ep-7",
            "group_id": "g-4",
            "stage": "compaction",
            "pre_stage_remaining_work": 10.0,
            "planned_choice": "PASS_A",
            "applied_choice": "PASS_A",
            "verified_target_choice": "PASS_A",
            "verification_result": {
                "passed": True,
                "target_nodes_total": 3,
                "target_nodes_affected": 3,
                "operations_emitted": 2,
                "effect_coverage": 1.0,
            },
        },
    ]

    classified = clf.classify_batch(episodes)
    by_id = {row["case_id"]: row for row in classified}

    assert by_id["ep-1"]["category"] == "UPSTREAM_ALREADY_SATISFIED"
    assert by_id["ep-1"]["train_eligible"] is False
    assert by_id["ep-1"]["label_excluded"] is True

    assert by_id["ep-2"]["category"] == "HOST_APPLY_DEFECT"
    assert by_id["ep-2"]["defect_signature"] == "compaction:ERR_BUFFER_LOCKED"
    assert by_id["ep-2"]["train_eligible"] is False

    assert by_id["ep-4"]["category"] == "HOST_APPLY_DEFECT"
    assert by_id["ep-4"]["defect_signature"] == "compaction:APPLY_MISMATCH:PASS_A->PASS_FALLBACK"

    assert by_id["ep-5"]["category"] == "VACUOUS_VERIFIER_DEFECT"
    assert by_id["ep-5"]["train_eligible"] is False
    assert by_id["ep-5"]["label_excluded"] is True

    assert by_id["ep-6"]["category"] == "MODEL_RANKING_MISS"
    assert by_id["ep-6"]["train_eligible"] is True
    assert by_id["ep-6"]["label_excluded"] is False

    assert by_id["ep-7"]["category"] == "CLEAN_VERIFIED_MATCH"
    assert by_id["ep-7"]["train_eligible"] is True
    assert by_id["ep-7"]["label_excluded"] is False

    burndown = clf.summarize_defect_burndown(classified)
    assert len(burndown) == 2
    assert burndown[0]["defect_signature"] == "compaction:ERR_BUFFER_LOCKED"
    assert burndown[0]["count"] == 2
    assert burndown[0]["groups_affected"] == 2
    assert burndown[0]["sample_case_ids"] == ["ep-2", "ep-3"]
    assert burndown[1]["defect_signature"] == "compaction:APPLY_MISMATCH:PASS_A->PASS_FALLBACK"
    assert burndown[1]["count"] == 1


def test_coupled_repair_validator():
    validator = CoupledRepairValidator(
        couplings={"batch_size": ["buffer_bytes", "flush_interval_ms"]},
        custom_validators={
            ("batch_size", "flush_interval_ms"): lambda a2: a2["flush_interval_ms"] >= a2["batch_size"] * 2,
        },
    )

    attempt_1 = {"batch_size": 16, "buffer_bytes": 1024, "flush_interval_ms": 100}

    # Changing batch_size without updating buffer_bytes fails with STALE_COUPLED_PARAMETER
    stale_attempt = {"batch_size": 32, "buffer_bytes": 1024, "flush_interval_ms": 100}
    res_stale = validator.validate(attempt_1, stale_attempt)
    assert res_stale["valid"] is False
    assert res_stale["code"] == "STALE_COUPLED_PARAMETER"
    assert res_stale["primary_changed"] == "batch_size"
    assert "buffer_bytes" in res_stale["stale_dependents"]

    # Updating buffer_bytes while flush_interval_ms still satisfies custom validator passes
    valid_custom = {"batch_size": 32, "buffer_bytes": 2048, "flush_interval_ms": 100}
    res_custom = validator.validate(attempt_1, valid_custom)
    assert res_custom["valid"] is True

    # Explicitly marking unchanged dependent in recomputed_fields also passes
    valid_recomputed = validator.validate(
        attempt_1,
        {"batch_size": 32, "buffer_bytes": 1024, "flush_interval_ms": 100},
        recomputed_fields={"buffer_bytes"},
    )
    assert valid_recomputed["valid"] is True


def test_auditor_pass2_edge_case_regressions():
    # 1. ExecutionFidelityClassifier: failed verification with alternative_succeeded=False
    clf = ExecutionFidelityClassifier()
    unresolved = clf.classify_episode(
        {
            "case_id": "ep-unresolved",
            "group_id": "g-9",
            "stage": "compaction",
            "pre_stage_remaining_work": 10.0,
            "planned_choice": "PASS_A",
            "applied_choice": "PASS_A",
            "verified_target_choice": "PASS_A",
            "verification_result": {
                "passed": False,
                "target_nodes_total": 3,
                "target_nodes_affected": 3,
                "operations_emitted": 2,
                "effect_coverage": 0.9,
            },
            "alternative_succeeded": False,
        }
    )
    assert unresolved["category"] == "UNRESOLVED_VERIFICATION_FAILURE"
    assert unresolved["train_eligible"] is False
    assert unresolved["label_excluded"] is True

    # 2. audit_vacuous_pass: NaN effect_coverage must be flagged as vacuous/invalid
    v_nan = audit_vacuous_pass(
        {
            "passed": True,
            "target_nodes_total": 2,
            "target_nodes_affected": 2,
            "operations_emitted": 1,
            "effect_coverage": float("nan"),
        }
    )
    assert v_nan["passed"] is False
    assert v_nan["code"] == "VACUOUS_PASS_ZERO_EFFECT"
    assert v_nan["vacuous_pass"] is True

    # 3. CoupledRepairValidator: dropped or nulled dependent key must flag STALE_COUPLED_PARAMETER
    validator = CoupledRepairValidator(couplings={"batch_size": ["buffer_bytes"]})
    attempt_1 = {"batch_size": 16, "buffer_bytes": 1024}
    dropped = validator.validate(attempt_1, {"batch_size": 32})
    assert dropped["valid"] is False
    assert dropped["code"] == "STALE_COUPLED_PARAMETER"
    assert dropped["stale_dependents"] == ["buffer_bytes"]

    nulled = validator.validate(attempt_1, {"batch_size": 32, "buffer_bytes": None})
    assert nulled["valid"] is False
    assert nulled["code"] == "STALE_COUPLED_PARAMETER"
    assert nulled["stale_dependents"] == ["buffer_bytes"]

    # 4. audit_objective_scope_leakage with active_stage=None catches >= 2 distinct owner stages
    mixed_no_stage = [
        {
            "case_id": "no-stage-1",
            "objective_nodes": [
                {"node_id": "n1", "node_owner_stage": "stage_a", "residual_penalty_applied": True},
                {"node_id": "n2", "node_owner_stage": "stage_b", "residual_penalty_applied": True},
            ],
        }
    ]
    mixed_res = audit_objective_scope_leakage(mixed_no_stage)
    assert mixed_res["passed"] is False
    assert mixed_res["leaked_node_count"] == 2

    single_no_stage = [
        {
            "case_id": "no-stage-single",
            "objective_nodes": [
                {"node_id": "n1", "node_owner_stage": "stage_a", "residual_penalty_applied": True},
                {"node_id": "n2", "node_owner_stage": "stage_b", "residual_penalty_applied": False},
            ],
        }
    ]
    assert audit_objective_scope_leakage(single_no_stage)["passed"] is True

    # 5. ScopedChainRanker: duplicate in_scope node_id raises ValueError; 0 in_scope nodes returns 0-step no-op
    ranker = ScopedChainRanker(max_steps=3)
    profiles = [CandidateProfile("p1", granularity_floor=1.0, throughput_rate=10.0)]
    with pytest.raises(ValueError, match="duplicate node_id"):
        ranker.rank(
            workload_nodes=[
                {"node_id": "dup", "node_owner_stage": "stage_a", "work_units": 5.0, "required_granularity": 2.0},
                {"node_id": "dup", "node_owner_stage": "stage_a", "work_units": 3.0, "required_granularity": 2.0},
            ],
            current_stage="stage_a",
            candidate_profiles=profiles,
            downstream_capacity=0.0,
            switch_cost=5.0,
        )

    empty_scope = ranker.rank(
        workload_nodes=[
            {"node_id": "foreign", "node_owner_stage": "stage_b", "work_units": 100.0, "required_granularity": 2.0},
        ],
        current_stage="stage_a",
        candidate_profiles=profiles,
        downstream_capacity=0.0,
        switch_cost=50.0,
    )
    assert empty_scope["status"] == "ok"
    assert empty_scope["in_scope_node_count"] == 0
    assert empty_scope["out_of_scope_ignored_count"] == 1
    assert empty_scope["best_chain"]["profile_chain"] == []
    assert empty_scope["best_chain"]["step_count"] == 0
    assert empty_scope["best_chain"]["changeover_latency"] == 0.0
    assert empty_scope["best_chain"]["total_latency"] == 0.0
    assert empty_scope["best_chain"]["max_in_scope_residual"] == 0.0
    assert len(empty_scope["pareto_frontier"]) == 1
    assert empty_scope["pareto_frontier"][0]["step_count"] == 0
