"""Tests for coupled bottleneck propagation, prior-seeded set cover, and veto decomposition."""

from __future__ import annotations

import pytest

from workshop import (
    CandidatePoolConfig,
    CohesiveSetCoverPlanner,
    CoupledBottleneckPropagator,
    CoupledSingleVsSplitSelector,
    WorkerEnvelopeSpec,
    decompose_verifier_veto_rate,
)


def test_adjacent_connector_bottleneck_propagation_and_cohesion():
    propagator = CoupledBottleneckPropagator()
    primary_nodes = [
        {"node_id": "op_a", "own_max_capacity": float("inf"), "required_span": 28.0},
        {"node_id": "op_b", "own_max_capacity": float("inf"), "required_span": 32.0},
        {"node_id": "op_isolated", "own_max_capacity": 16.0, "required_span": 20.0},
    ]
    # c_inward has outward_dot < 0 (constraining); c_outward has outward_dot > 0 (ignored)
    connector_nodes = [
        {"connector_id": "c_inward", "max_capacity": 8.0, "outward_dot": -0.85},
        {"connector_id": "c_outward", "max_capacity": 2.0, "outward_dot": 0.90},
    ]
    out = propagator.propagate(
        primary_nodes,
        connector_nodes=connector_nodes,
        adjacency_edges=[("op_a", "c_inward"), ("op_b", "c_outward")],
        cohesion_edges=[("op_a", "op_b")],
        bottleneck_slack=0.3,
    )
    # op_a receives 8.0 + 0.3 = 8.3 and propagates across cohesion edge to op_b; c_outward ignored
    assert out["op_a"]["effective_max_capacity"] == pytest.approx(8.3)
    assert out["op_b"]["effective_max_capacity"] == pytest.approx(8.3)
    assert out["op_b"]["component_required_span"] == pytest.approx(32.0)
    assert out["op_isolated"]["effective_max_capacity"] == pytest.approx(16.0)


def test_coupled_single_dominates_under_seam_penalty_until_intersection_empty():
    units = [
        WorkerEnvelopeSpec("u16", capacity_size=16.0, throughput_rate=40.0, max_span_supported=85.0),
        WorkerEnvelopeSpec("u12", capacity_size=12.0, throughput_rate=30.0, max_span_supported=60.0),
        WorkerEnvelopeSpec("u8", capacity_size=8.0, throughput_rate=20.0, max_span_supported=40.0),
        WorkerEnvelopeSpec("u4", capacity_size=4.0, throughput_rate=8.0, max_span_supported=18.0),
    ]
    selector = CoupledSingleVsSplitSelector(switch_and_seam_penalty_ms=60_000.0)

    # Case 1: max_capacity=8.3, required_span=32.0 -> u8 satisfies BOTH bounds; coupled single wins
    res_coupled = selector.select(
        work_units=400.0,
        bottleneck_work_units=40.0,
        effective_max_capacity=8.3,
        required_span=32.0,
        candidate_units=units,
    )
    assert res_coupled["mode"] == "coupled_single"
    assert res_coupled["coupled_intersection_nonempty"] is True
    assert res_coupled["primary_unit_id"] == "u8"
    assert res_coupled["cleanup_unit_id"] is None

    # Case 2: tight max_capacity=4.2, tall required_span=55.0 (local bottleneck span=15.0)
    # Coupled intersection {cap <= 4.2} n {span >= 55.0} is EMPTY -> forced 2-pass split (u16 + u4)
    res_split = selector.select(
        work_units=400.0,
        bottleneck_work_units=40.0,
        effective_max_capacity=4.2,
        required_span=55.0,
        bottleneck_required_span=15.0,
        candidate_units=units,
    )
    assert res_split["mode"] == "two_pass_split"
    assert res_split["coupled_intersection_nonempty"] is False
    assert res_split["primary_unit_id"] == "u16"
    assert res_split["cleanup_unit_id"] == "u4"


def test_prior_opened_configs_preserve_anchor_alignment_after_disjoint_claiming():
    planner = CohesiveSetCoverPlanner(default_boundary_cut_penalty=1.0)
    # Residual elements n1, n2 can be covered by either pool_alpha or pool_beta at equal base cost.
    # Without prior_opened_configs, lexicographic tie-break picks pool_alpha.
    # When an upstream specificity stage already opened pool_beta, prior_opened_configs anchors onto pool_beta!
    configs = [
        CandidatePoolConfig("pool_alpha", frozenset({"n1", "n2"}), setup_cost=5.0),
        CandidatePoolConfig("pool_beta", frozenset({"n1", "n2"}), setup_cost=5.0),
    ]
    unseeded = planner.plan(["n1", "n2"], [("n1", "n2")], configs)
    assert unseeded["assignments"] == {"n1": "pool_alpha", "n2": "pool_alpha"}

    seeded = planner.plan(
        ["n1", "n2"],
        [("n1", "n2")],
        configs,
        prior_opened_configs={"pool_beta"},
    )
    assert seeded["assignments"] == {"n1": "pool_beta", "n2": "pool_beta"}


def test_decompose_verifier_veto_rate_separates_generator_misses():
    # 1000 weighted items: 9.4 unproposed by generator, 19.4 proposed-and-blocked, 971.2 proposed-and-passed
    # Conflated wrong-block = 28.8 / 1000 = 2.88% (> 2% bar)
    # Conditional verifier false-veto = 19.4 / 990.6 = 1.958% (<= 2% bar!)
    records = [
        {"weight": 9.4, "oracle_proposed": False, "verifier_passed_oracle": False},
        {"weight": 19.4, "oracle_proposed": True, "verifier_passed_oracle": False},
        {"weight": 971.2, "oracle_proposed": True, "verifier_passed_oracle": True},
    ]
    report = decompose_verifier_veto_rate(records, hard_guard_max_false_veto=0.02)
    assert report["conflated_wrong_block_rate"] == pytest.approx(0.0288)
    assert report["generator_miss_rate"] == pytest.approx(0.0094)
    assert report["conditional_false_veto_rate"] == pytest.approx(19.4 / 990.6)
    assert report["clears_hard_guard_bar"] is True
