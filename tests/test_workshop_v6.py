"""Tests for Specialist Workshop 6.0: monotonic metrics, claim DAG, and coarse-fine pair sizer."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

import workshop
from workshop import (
    CascadePreflightAuditor,
    ClaimedSubgraph,
    CoarseFinePairSizer,
    DependencyCycleError,
    ExceedanceBudgetScorer,
    ExecutionUnitSpec,
    FixedScopeQuantileScorer,
    PatternClaimer,
    PreflightRefusalError,
    ReferenceOutcomeDiffScorer,
    ReferenceSanityError,
    SpecificityClaimPlanner,
    Step0ReferenceSanityGate,
    TopologicalExecutionSorter,
    verify_metric_monotonicity,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_workshop_v6_public_exports_complete():
    v6_symbols = {
        "ClaimedSubgraph",
        "CoarseFinePairSizer",
        "DependencyCycleError",
        "ExceedanceBudgetScorer",
        "ExecutionUnitSpec",
        "FixedScopeQuantileScorer",
        "PatternClaimer",
        "ReferenceOutcomeDiffScorer",
        "ReferenceSanityError",
        "SpecificityClaimPlanner",
        "Step0ReferenceSanityGate",
        "TopologicalExecutionSorter",
        "verify_metric_monotonicity",
    }
    assert v6_symbols.issubset(set(workshop.__all__))
    for name in v6_symbols:
        assert getattr(workshop, name) is not None


def test_conditioned_subset_paradox_vs_fixed_scope_quantile_monotonicity():
    # Before optimization: 95 small items (~1.0..10.5 ms) + 5 heavy tail items (~10.5..30.0 ms)
    before = [1.0 + (i % 10) for i in range(95)] + [10.5, 18.0, 22.0, 26.0, 30.0]
    # After optimization clears 95% of small items cleanly to 0.0 ms, leaving 5 small + 5 heavy items
    after = [0.0] * 90 + [1.0, 2.0, 3.0, 4.0, 5.0] + [10.4, 17.9, 21.9, 25.9, 29.9]

    scorer = FixedScopeQuantileScorer(total_scope_size=100, quantiles=(0.50, 0.95, 0.99))
    res_before = scorer.score(before)
    res_after = scorer.score(after)

    # Naive nonzero-only conditioned P99 spikes upward when small backlog items are cleared!
    assert res_before["conditioned_nonzero_quantiles"]["p99"] < 15.0 or (
        res_after["conditioned_nonzero_quantiles"]["p99"] > res_before["conditioned_nonzero_quantiles"]["p99"]
    )
    # Specifically demonstrate the 10.5 -> 29.9 spike on a bimodal backlog
    bimodal_before = [2.0] * 95 + [10.5, 10.5, 10.5, 10.5, 30.0]
    bimodal_after = [0.0] * 95 + [10.4, 10.4, 10.4, 10.4, 29.9]
    b_score = scorer.score(bimodal_before)
    a_score = scorer.score(bimodal_after)
    assert b_score["conditioned_nonzero_quantiles"]["p99"] < 11.0
    assert a_score["conditioned_nonzero_quantiles"]["p99"] > 29.0

    # Fixed-scope P99 strictly respects dominance monotonicity
    assert a_score["quantiles"]["p99"] <= b_score["quantiles"]["p99"]
    assert res_after["quantiles"]["p99"] <= res_before["quantiles"]["p99"]
    assert res_after["quantiles"]["p95"] <= res_before["quantiles"]["p95"]
    assert res_after["quantiles"]["p50"] <= res_before["quantiles"]["p50"]


def test_verify_metric_monotonicity_catches_conditioned_p99_and_passes_fixed_scope():
    def naive_nonzero_p99(vec: list[float]) -> float:
        nz = sorted(v for v in vec if v > 0.0)
        if not nz:
            return 0.0
        pos = 0.99 * (len(nz) - 1)
        lo = int(pos)
        hi = lo if pos == float(lo) else min(len(nz) - 1, lo + 1)
        frac = pos - lo
        return (1.0 - frac) * nz[lo] + frac * nz[hi]

    bad_check = verify_metric_monotonicity(naive_nonzero_p99, rng_seed=42, n_trials=60, vector_len=64)
    assert bad_check["passed"] is False
    assert bad_check["violation_count"] >= 1

    fixed_scorer = FixedScopeQuantileScorer(total_scope_size=64, quantiles=(0.50, 0.95, 0.99))
    good_check = verify_metric_monotonicity(
        lambda v: fixed_scorer.score(v)["quantiles"],
        rng_seed=42,
        n_trials=200,
        vector_len=64,
    )
    assert good_check["passed"] is True
    assert good_check["violation_count"] == 0

    budget_scorer = ExceedanceBudgetScorer(thresholds=(5.0, 20.0), total_scope_size=64)
    budget_check = verify_metric_monotonicity(
        lambda v: {
            "total_residual": budget_scorer.score(v)["total_residual"],
            "exc_5": budget_scorer.score(v)["by_threshold"]["5"]["exceedance_rate"],
            "area_20": budget_scorer.score(v)["by_threshold"]["20"]["excess_area"],
        },
        rng_seed=42,
        n_trials=200,
        vector_len=64,
    )
    assert budget_check["passed"] is True


def test_reference_outcome_diff_scorer_cancellation_noise_filter_and_sha256_determinism():
    scorer = ReferenceOutcomeDiffScorer(min_cluster_weight=1.0, epsilon=1e-6, bootstrap_samples=80)
    cand = [
        {"item_id": "n0", "cluster_id": "in_scope_a", "owner_stage": "s1", "residual": 2.0, "weight": 2.0},
        {"item_id": "n1", "cluster_id": "in_scope_b", "owner_stage": "s1", "residual": 4.0, "weight": 3.0},
        # Unowned cross-stage item identical in candidate and reference -> cancels out
        {"item_id": "n2", "cluster_id": "downstream_x", "owner_stage": "s2", "in_scope": False, "residual": 40.0, "weight": 5.0},
        # Sub-weight tiny noise cluster ignored
        {"item_id": "n3", "cluster_id": "micro_noise", "owner_stage": "s1", "residual": 10.0, "weight": 0.1},
    ]
    ref = [
        {"item_id": "n0", "cluster_id": "in_scope_a", "owner_stage": "s1", "residual": 5.0, "weight": 2.0},
        {"item_id": "n1", "cluster_id": "in_scope_b", "owner_stage": "s1", "residual": 4.0 + 1e-8, "weight": 3.0},
        {"item_id": "n2", "cluster_id": "downstream_x", "owner_stage": "s2", "in_scope": False, "residual": 40.0, "weight": 5.0},
        {"item_id": "n3", "cluster_id": "micro_noise", "owner_stage": "s1", "residual": 1.0, "weight": 0.1},
    ]
    res = scorer.score(cand, ref, case_id="case-alpha-01")
    assert res["canceled_unowned_count"] == 1
    assert res["canceled_count"] == 2  # n1 sub-epsilon + n2 unowned
    assert res["filtered_noise_clusters"] == ["micro_noise"]
    assert res["improvement_count"] == 1
    assert res["regression_count"] == 1  # n3 item-level recorded, cluster filtered
    assert res["net_weighted_delta"] == pytest.approx(-6.0)
    assert res["mean_delta"] == pytest.approx(-6.0 / 10.0)

    # Verify SHA-256 determinism across PYTHONHASHSEED subprocesses
    script = (
        "import json; from workshop.monotonic_metrics import ReferenceOutcomeDiffScorer; "
        f"s = ReferenceOutcomeDiffScorer(min_cluster_weight=1.0, epsilon=1e-6, bootstrap_samples=80); "
        f"r = s.score({cand!r}, {ref!r}, case_id='case-alpha-01'); "
        "print(json.dumps({'seed': r['seed_digest'], 'ci': list(r['bootstrap_ci_95'])}))"
    )
    digests = []
    for hseed in ("1", "99991"):
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            env=dict(os.environ, PYTHONHASHSEED=hseed, PYTHONDONTWRITEBYTECODE="1"),
            capture_output=True,
            text=True,
            check=True,
        )
        digests.append(json.loads(proc.stdout))
    assert digests[0] == digests[1]


def test_reference_outcome_diff_scorer_rejects_omitted_items_and_missing_residuals():
    scorer = ReferenceOutcomeDiffScorer(min_cluster_weight=0.0, epsilon=1e-9, bootstrap_samples=40)
    ref = [
        {"item_id": "job-01", "cluster_id": "batch_a", "residual": 2.0, "weight": 1.0},
        {"item_id": "job-02", "cluster_id": "batch_b", "residual": 5.0, "weight": 1.0},
    ]

    # Omitting a failing reference item from candidate_outcomes must never earn a 0.0 residual improvement.
    cand_missing_failing_item = [
        {"item_id": "job-01", "cluster_id": "batch_a", "residual": 2.0, "weight": 1.0},
    ]
    with pytest.raises(ValueError, match="missing from candidate_outcomes"):
        scorer.score(cand_missing_failing_item, ref, case_id="case-omit-cand")

    with pytest.raises(ValueError, match="missing from candidate_outcomes"):
        scorer.score([], ref, case_id="case-empty-cand")

    # Omitting an item from reference_outcomes must also fail closed.
    with pytest.raises(ValueError, match="missing from reference_outcomes"):
        scorer.score(ref, cand_missing_failing_item, case_id="case-omit-ref")

    # Omitting the 'residual' field (or setting it to None) must fail closed rather than default to 0.0.
    cand_missing_residual_key = [
        {"item_id": "job-01", "cluster_id": "batch_a", "residual": 2.0, "weight": 1.0},
        {"item_id": "job-02", "cluster_id": "batch_b", "weight": 1.0},
    ]
    with pytest.raises(ValueError, match="missing required 'residual'"):
        scorer.score(cand_missing_residual_key, ref, case_id="case-no-cand-res")

    ref_missing_residual_key = [
        {"item_id": "job-01", "cluster_id": "batch_a", "residual": 2.0, "weight": 1.0},
        {"item_id": "job-02", "cluster_id": "batch_b", "weight": 1.0},
    ]
    with pytest.raises(ValueError, match="missing required 'residual'"):
        scorer.score(ref, ref_missing_residual_key, case_id="case-no-ref-res")

    cand_null_residual = [
        {"item_id": "job-01", "cluster_id": "batch_a", "residual": 2.0, "weight": 1.0},
        {"item_id": "job-02", "cluster_id": "batch_b", "residual": None, "weight": 1.0},
    ]
    with pytest.raises(ValueError, match="residual"):
        scorer.score(cand_null_residual, ref, case_id="case-null-cand-res")

    for bad_res in (False, True, float("nan"), float("inf"), -0.25):
        cand_bad_residual = [
            {"item_id": "job-01", "cluster_id": "batch_a", "residual": 2.0, "weight": 1.0},
            {"item_id": "job-02", "cluster_id": "batch_b", "residual": bad_res, "weight": 1.0},
        ]
        with pytest.raises((TypeError, ValueError), match="residual"):
            scorer.score(cand_bad_residual, ref, case_id="case-bad-cand-res")


def test_step0_reference_sanity_gate_and_conformal_envelope():
    good_runs = [{"case_id": f"r-{i}", "passed": i < 9} for i in range(10)]
    ok = Step0ReferenceSanityGate.assert_reference_pass_rate(
        good_runs,
        lambda r: r["passed"],
        min_pass_rate=0.90,
    )
    assert ok["passed"] is True
    assert ok["pass_rate"] == pytest.approx(0.90)

    bad_runs = [{"case_id": f"r-{i}", "passed": i < 7} for i in range(10)]
    with pytest.raises(ReferenceSanityError):
        Step0ReferenceSanityGate.assert_reference_pass_rate(
            bad_runs,
            lambda r: r["passed"],
            min_pass_rate=0.90,
        )

    # Group-weighted conformal envelope resists imbalanced large clusters
    values = [1.0] * 18 + [8.0, 9.0]  # 18 small values in 1 big group + 2 larger values in 2 small groups
    groups = ["g_big"] * 18 + ["g_s1", "g_s2"]
    # With 25 groups so tau <= 1.0 at alpha=0.05:
    many_vals = [1.0 + 0.05 * i for i in range(20)] + [12.0, 14.0, 16.0, 18.0, 20.0]
    many_groups = ["g_big"] * 20 + ["g_a", "g_b", "g_c", "g_d", "g_e"]
    # Wait: 6 groups at alpha=0.05 gives tau = 7 * 0.95 / 6 > 1.0 -> conservative_inf=True
    small_g = Step0ReferenceSanityGate.fit_one_sided_conformal_envelope(many_vals, many_groups, alpha=0.05)
    assert small_g["conservative_inf"] is True
    assert math.isinf(small_g["upper_envelope"])

    # With 25 distinct groups at alpha=0.05, tau = 26 * 0.95 / 25 = 0.988 <= 1.0
    g25_vals = [1.0] * 50 + [10.0 + i for i in range(24)]
    g25_keys = ["g0"] * 50 + [f"g{i}" for i in range(1, 25)]
    env = Step0ReferenceSanityGate.fit_one_sided_conformal_envelope(g25_vals, g25_keys, alpha=0.05)
    assert env["conservative_inf"] is False
    assert env["n_groups"] == 25
    assert env["upper_envelope"] >= 33.0


def test_specificity_claim_planner_decouples_claiming_from_execution_order():
    # Nodes in an operator DAG
    nodes = [
        {"node_id": "n_scan", "kind": "scan", "tags": ["table_scan"]},
        {"node_id": "n_idx", "kind": "lookup", "tags": ["indexed", "hash_join"]},
        {"node_id": "n_dead", "kind": "noop", "tags": ["dead_code"]},
        {"node_id": "n_misc", "kind": "map", "tags": ["generic"]},
    ]
    edges = [("n_scan", "n_idx"), ("n_idx", "n_misc")]

    # Crucial trap: generic fallback runs EARLY in execution (stage_rank=0) but has LOWEST specificity (100).
    # Specialized index fusion runs LATER in execution (stage_rank=5) but has HIGHEST specificity (1).
    claimers = [
        PatternClaimer(
            claimer_id="generic_fallback_early",
            specificity_rank=100,
            stage_rank=0,
            priority_group=1,
            cost_weight=5.0,
            is_residual_handler=True,
        ),
        PatternClaimer(
            claimer_id="index_join_specialist",
            specificity_rank=1,
            stage_rank=5,
            priority_group=0,
            cost_weight=50.0,
            required_tags=("indexed",),
        ),
        PatternClaimer(
            claimer_id="dead_code_eliminator",
            specificity_rank=0,
            stage_rank=10,
            priority_group=0,
            cost_weight=2.0,
            required_tags=("dead_code",),
        ),
    ]

    result = SpecificityClaimPlanner().claim(nodes, claimers, edges=edges)
    assert result["decoupled_order_differs"] is True
    assert result["disjoint_verified"] is True
    assert result["node_owner_ledger"] == {
        "n_dead": "dead_code_eliminator",
        "n_idx": "index_join_specialist",
        "n_scan": "generic_fallback_early",
        "n_misc": "generic_fallback_early",
    }

    # Check backward attribution on index_join_specialist
    idx_sg = next(sg for sg in result["claimed_subgraphs"] if sg.claimer_id == "index_join_specialist")
    assert idx_sg.backward_attribution["upstream_claimers"] == ["generic_fallback_early"]
    assert idx_sg.backward_attribution["upstream_stage_ranks"] == [0]

    # Wait: generic_fallback_early owns both n_scan (upstream of n_idx) and n_misc (downstream of n_idx)!
    # That induces a DAG cycle between generic_fallback_early and index_join_specialist unless n_misc is owned by a downstream residual stage!
    with pytest.raises(DependencyCycleError):
        TopologicalExecutionSorter.sort(result["claimed_subgraphs"])

    # Now separate pre_residual (n_scan) and post_residual (n_misc) cleanly and verify topological execution order
    acyclic_nodes = [
        {"node_id": "n_scan", "kind": "scan", "tags": ["table_scan", "pre"]},
        {"node_id": "n_idx", "kind": "lookup", "tags": ["indexed", "hash_join"]},
        {"node_id": "n_dead", "kind": "noop", "tags": ["dead_code"]},
        {"node_id": "n_misc", "kind": "map", "tags": ["post"]},
    ]
    acyclic_claimers = [
        PatternClaimer(
            claimer_id="pre_fallback",
            specificity_rank=100,
            stage_rank=0,
            required_tags=("pre",),
            is_residual_handler=True,
        ),
        PatternClaimer(
            claimer_id="index_join_specialist",
            specificity_rank=1,
            stage_rank=5,
            cost_weight=50.0,
            required_tags=("indexed",),
        ),
        PatternClaimer(
            claimer_id="post_fallback",
            specificity_rank=101,
            stage_rank=8,
            required_tags=("post",),
            is_residual_handler=True,
        ),
        PatternClaimer(
            claimer_id="dead_code_eliminator",
            specificity_rank=0,
            stage_rank=2,
            cost_weight=2.0,
            required_tags=("dead_code",),
        ),
    ]
    clean_res = TopologicalExecutionSorter.plan_and_schedule(acyclic_nodes, acyclic_claimers, edges=edges)
    # Claim order: dead_code (0) -> index_join (1) -> pre_fallback (100) -> post_fallback (101)
    assert clean_res["claim_sequence"] == [
        "dead_code_eliminator",
        "index_join_specialist",
        "pre_fallback",
        "post_fallback",
    ]
    # Execution order: pre_fallback (stage 0) -> dead_code (stage 2) -> index_join (stage 5) -> post_fallback (stage 8)
    assert [op["op_id"] for op in clean_res["scheduled_operations"]] == [
        "pre_fallback",
        "dead_code_eliminator",
        "index_join_specialist",
        "post_fallback",
    ]


def test_coarse_fine_pair_sizer_beats_slow_single_unit_and_skips_clean_tail():
    bulk = ExecutionUnitSpec(unit_id="simd_bulk_x16", throughput_rate=100.0, max_skew_handled=1.0, role="bulk")
    cleanup = ExecutionUnitSpec(unit_id="scalar_tail_x1", throughput_rate=5.0, max_skew_handled=10.0, role="cleanup")

    # 97% normal bulk work (9700 units) + 3% skewed tail (300 units)
    mixed_items = [
        {"item_id": f"bulk-{i}", "work_units": 97.0, "skew_score": 0.5}
        for i in range(100)
    ] + [
        {"item_id": f"tail-{i}", "work_units": 100.0, "skew_score": 4.0}
        for i in range(3)
    ]

    sizer = CoarseFinePairSizer(sla_cap=0.0, switch_cost_ms=5.0, handoff_per_item_ms=0.2)
    res = sizer.size(mixed_items, [bulk, cleanup])

    assert res["status"] == "ok"
    assert res["best_single_unit"]["units"] == ["scalar_tail_x1"]  # bulk alone fails SLA
    assert res["best_single_unit"]["total_latency_ms"] == pytest.approx(10000.0 / 5.0)  # 2000 ms
    assert res["pair_beats_single"] is True
    assert res["recommended"]["plan_type"] == "pair"
    assert res["recommended"]["cleanup_triggered"] is True
    assert res["recommended"]["switching_cost_ms"] == pytest.approx(5.6)
    # 9700/100 + 5.6 + 300/5 = 97 + 5.6 + 60 = 162.6 ms vs 2000 ms!
    assert res["recommended"]["total_latency_ms"] == pytest.approx(162.6)
    assert res["speedup_vs_best_single"] > 10.0

    # When 0% skewed tail exists, cleanup pass is conditionally skipped with 0 switching cost
    clean_items = [{"item_id": f"bulk-{i}", "work_units": 100.0, "skew_score": 0.5} for i in range(10)]
    clean_res = sizer.evaluate_pair(bulk, cleanup, clean_items)
    assert clean_res["cleanup_triggered"] is False
    assert clean_res["switching_cost_ms"] == 0.0
    assert clean_res["units"] == ["simd_bulk_x16"]

    # When switching cost is huge, single cleanup unit beats pair
    expensive_switch = sizer.size(mixed_items, [bulk, cleanup], switch_cost_ms=5000.0)
    assert expensive_switch["pair_beats_single"] is False
    assert expensive_switch["recommended"]["plan_type"] == "single"
    assert expensive_switch["recommended"]["units"] == ["scalar_tail_x1"]


def test_preflight_auditor_wires_v6_refusal_gates():
    records = [
        {
            "case_id": f"c-{i}",
            "group_id": f"g-{i}",
            "job_id": f"j-{i}",
            "candidates": ["A", "B"],
            "target": "A" if i % 2 == 0 else "B",
            "state": {"x": i},
            "candidate_features": {
                "A": {"uncontended_share": 1.0 if i % 2 == 0 else 0.1, "skew_score": 0.0},
                "B": {"uncontended_share": 0.1 if i % 2 == 0 else 1.0, "skew_score": 2.0},
            },
        }
        for i in range(4)
    ]
    auditor = CascadePreflightAuditor()

    # Broken reference pass rate refused
    with pytest.raises(PreflightRefusalError) as exc_ref:
        auditor.audit(
            records,
            config={
                "decision_unit": "job",
                "reference_runs": [{"passed": True}, {"passed": False}, {"passed": False}],
                "min_reference_pass_rate": 0.90,
            },
        )
    assert any(v.code == "BROKEN_REFERENCE_THRESHOLD" for v in exc_ref.value.violations)

    # Non-monotone metric refused
    with pytest.raises(PreflightRefusalError) as exc_metric:
        auditor.audit(
            records,
            config={
                "decision_unit": "job",
                "metric_conditioning": "nonzero_only",
            },
        )
    assert any(v.code == "NON_MONOTONE_EVALUATION_METRIC" for v in exc_metric.value.violations)

    # Execution-order pattern claiming refused
    with pytest.raises(PreflightRefusalError) as exc_claim:
        auditor.audit(
            records,
            config={
                "decision_unit": "job",
                "claim_mode": "execution_order",
            },
        )
    assert any(v.code == "EXECUTION_ORDER_PATTERN_CLAIMING" for v in exc_claim.value.violations)

    # Clean v6 config passes
    clean_summary = auditor.audit(
        records,
        config={
            "decision_unit": "job",
            "reference_runs": [{"passed": True}] * 10,
            "min_reference_pass_rate": 0.90,
            "metric_fn": lambda v: FixedScopeQuantileScorer(total_scope_size=len(v)).score(v)["quantiles"]["p99"],
            "claim_mode": "specificity_rank",
        },
    )
    assert clean_summary["passed"] is True
