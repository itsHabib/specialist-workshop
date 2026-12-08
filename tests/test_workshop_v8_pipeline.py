"""Comprehensive unit, mutant-killing, integration, and benchmark suite for Workshop 8.0 pipeline modules."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import pytest

from tests.test_domain_neutrality import (
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _compile_word_regex,
)
from workshop.claim_dag import SpecificityClaimPlanner
from workshop.claim_fallback_dag import (
    DependencyCycleError,
    FeasibilityAwareClaimer,
    FeasibilityReleasingClaimDAG,
    FeasibilityReleasingClaimPlanner,
    FeasibilityVerdict,
    PatternClaimer,
)
from workshop.handoff_contracts import (
    CODE_DOMAIN_ENVELOPE_EXCEEDED,
    CODE_SAFETY_MINIMUM_INTRUSION,
    CODE_TRIGGER_STARVATION_NOOP,
    HandoffContractError,
    StageContractSpec,
    StageHandoffContractVerifier,
    derive_safe_consumer_thresholds,
    verify_stage_handoff_contracts,
)
from workshop.intake_sanitizer import (
    ExtentSignAndCatalogSanitizer,
    IntervalSanityError,
    MissingAssetBindingError,
    audit_zero_clamped_intervals,
    orient_vectors_by_enclosure,
    quarantine_unbindable_catalog_assets,
    verify_selected_asset_bindings,
)
from workshop.namespace_join_auditor import (
    DIAGNOSIS_CLEAN_ALIGNMENT,
    DIAGNOSIS_CLONED_GENERATION_SHIFT,
    DIAGNOSIS_SPARSE_PARTIAL_DROP,
    NamespaceGenerationMismatchError,
    ShiftedNamespaceJoinAuditor,
    audit_entity_namespace_join,
    verify_read_write_namespace_parity,
)


REPO_ROOT = Path(__file__).resolve().parent.parent

BUILDER_A_OWNED_FILES = (
    "workshop/claim_fallback_dag.py",
    "workshop/intake_sanitizer.py",
    "workshop/namespace_join_auditor.py",
    "workshop/handoff_contracts.py",
    "tests/test_workshop_v8_pipeline.py",
)


# ---------------------------------------------------------------------------
# 0. Strict Domain-Neutrality Self-Gate
# ---------------------------------------------------------------------------


def test_builder_a_files_pass_strict_v6_domain_neutrality_regex() -> None:
    strict_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    offenses: list[str] = []
    for rel_path in BUILDER_A_OWNED_FILES:
        abs_path = REPO_ROOT / rel_path
        assert abs_path.is_file(), f"Missing expected file {rel_path}"
        text = abs_path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            match = strict_pattern.search(line)
            if match is not None:
                offenses.append(f"{rel_path}:{lineno}: matched {match.group(0)!r}")
    assert not offenses, "Forbidden vocabulary detected:\n" + "\n".join(offenses)


# ---------------------------------------------------------------------------
# 1. Module 1: workshop/claim_fallback_dag.py
# ---------------------------------------------------------------------------


def _build_join_claimers() -> tuple[FeasibilityAwareClaimer, FeasibilityAwareClaimer, FeasibilityAwareClaimer]:
    hash_join_lane = FeasibilityAwareClaimer(
        claimer_id="in_memory_hash_join",
        specificity_rank=10,
        stage_rank=20,
        priority_group=0,
        cost_weight=5.0,
        node_kind="equi_join",
        feasibility_fn=lambda node: (
            FeasibilityVerdict(is_feasible=True, feasible_asset_ids=("hash_op_32g",))
            if float(node.get("working_set_gb", 0.0)) <= 32.0
            else FeasibilityVerdict(is_feasible=False, failure_code="no_legal_asset")
        ),
    )
    sort_merge_lane = FeasibilityAwareClaimer(
        claimer_id="streaming_sort_merge",
        specificity_rank=20,
        stage_rank=10,
        priority_group=0,
        cost_weight=2.0,
        node_kind="equi_join",
        feasibility_fn=lambda node: (
            FeasibilityVerdict(is_feasible=True, feasible_asset_ids=("spill_merge_256g",))
            if float(node.get("working_set_gb", 0.0)) <= 256.0
            else FeasibilityVerdict(is_feasible=False, failure_code="spill_quota_exceeded")
        ),
    )
    scan_lane = FeasibilityAwareClaimer(
        claimer_id="partition_scan",
        specificity_rank=5,
        stage_rank=0,
        priority_group=0,
        cost_weight=1.0,
        node_kind="table_scan",
        feasibility_fn=lambda _node: FeasibilityVerdict(
            is_feasible=True,
            feasible_asset_ids=("parquet_reader_v1",),
        ),
    )
    return scan_lane, hash_join_lane, sort_merge_lane


def test_claim_with_release_rescues_oversized_join_stranded_by_one_way_claiming() -> None:
    scan_lane, hash_join_lane, sort_merge_lane = _build_join_claimers()
    nodes = [
        {"node_id": "scan_orders", "kind": "table_scan", "query_id": "q1"},
        {"node_id": "join_small", "kind": "equi_join", "working_set_gb": 8.0, "query_id": "q1"},
        {"node_id": "scan_events", "kind": "table_scan", "query_id": "q2"},
        {"node_id": "join_large", "kind": "equi_join", "working_set_gb": 96.0, "query_id": "q2"},
    ]
    edges = [
        ("scan_orders", "join_small"),
        ("scan_events", "join_large"),
    ]

    # Baseline one-way claiming blindly assigns both equi_join nodes to in_memory_hash_join.
    one_way_res = SpecificityClaimPlanner().claim(
        nodes,
        [scan_lane.to_pattern_claimer(), hash_join_lane.to_pattern_claimer(), sort_merge_lane.to_pattern_claimer()],
        edges=edges,
    )
    assert one_way_res["node_owner_ledger"]["join_large"] == "in_memory_hash_join"

    # Feasibility-releasing claiming releases join_large to streaming_sort_merge.
    dag = FeasibilityReleasingClaimDAG()
    res = dag.claim_with_release(
        nodes,
        [scan_lane, hash_join_lane, sort_merge_lane],
        edges=edges,
        batch_key="query_id",
    )

    assert res["disjoint_verified"] is True
    assert res["decoupled_order_differs"] is True
    assert res["node_owner_ledger"]["join_small"] == "in_memory_hash_join"
    assert res["node_owner_ledger"]["join_large"] == "streaming_sort_merge"
    assert res["rescued_node_ids"] == ("join_large",)
    assert res["stranded_infeasible_nodes"] == ()
    assert res["unclaimed_nodes"] == ()

    assert len(res["released_attempts"]) == 1
    rel = res["released_attempts"][0]
    assert rel["node_id"] == "join_large"
    assert rel["claimer_id"] == "in_memory_hash_join"
    assert rel["failure_code"] == "no_legal_asset"
    assert rel["released"] is True
    assert rel["rescued_by_claimer_id"] == "streaming_sort_merge"

    cov = res["conjunctive_batch_coverage"]
    assert cov["total_batches"] == 2
    assert cov["one_way_whole_batches_ok"] == 1
    assert cov["releasing_whole_batches_ok"] == 2
    assert cov["rescued_whole_batches"] == 1
    assert cov["rescued_batch_ids"] == ("q2",)
    assert cov["one_way_batch_coverage_rate"] == pytest.approx(0.5)
    assert cov["releasing_batch_coverage_rate"] == pytest.approx(1.0)

    # Topological execution schedule must run partition_scan before both join operators,
    # and streaming_sort_merge (stage_rank=10) before in_memory_hash_join (stage_rank=20).
    sched_ids = [op["op_id"] for op in res["scheduled_operations"]]
    assert sched_ids == ["partition_scan", "streaming_sort_merge", "in_memory_hash_join"]


def test_claim_with_release_separates_stranded_infeasible_from_unclaimed_nodes() -> None:
    scan_lane, hash_join_lane, sort_merge_lane = _build_join_claimers()
    nodes = [
        {"node_id": "scan_a", "kind": "table_scan"},
        {"node_id": "join_huge", "kind": "equi_join", "working_set_gb": 512.0},
        {"node_id": "window_agg", "kind": "custom_udaf"},
    ]

    res = FeasibilityReleasingClaimPlanner.plan_and_schedule(
        nodes,
        [scan_lane, hash_join_lane, sort_merge_lane],
    )

    assert res["node_owner_ledger"] == {"scan_a": "partition_scan"}
    assert res["unclaimed_nodes"] == ("window_agg",)
    assert len(res["stranded_infeasible_nodes"]) == 1

    stranded = res["stranded_infeasible_nodes"][0]
    assert stranded["node_id"] == "join_huge"
    assert stranded["matched_claimer_ids"] == ("in_memory_hash_join", "streaming_sort_merge")
    assert stranded["failure_codes"] == ("no_legal_asset", "spill_quota_exceeded")
    assert len(stranded["rejection_trace"]) == 2
    assert res["conjunctive_batch_coverage"]["one_way_whole_batches_ok"] == 0
    assert res["conjunctive_batch_coverage"]["releasing_whole_batches_ok"] == 0


def test_non_releasing_claimer_blocks_downstream_fallback() -> None:
    exclusive_lane = FeasibilityAwareClaimer(
        claimer_id="enclave_encrypted_join",
        specificity_rank=5,
        stage_rank=1,
        required_tags=("pii_enclave",),
        release_on_infeasible=False,
        feasibility_fn=lambda _node: FeasibilityVerdict(
            is_feasible=False,
            failure_code="enclave_attestation_unavailable",
        ),
    )
    general_fallback = FeasibilityAwareClaimer(
        claimer_id="plaintext_fallback_join",
        specificity_rank=50,
        stage_rank=2,
        is_residual_handler=True,
        feasibility_fn=lambda _node: True,
    )
    nodes = [
        {"node_id": "secure_op", "kind": "equi_join", "tags": ("pii_enclave",)},
        {"node_id": "regular_op", "kind": "equi_join", "tags": ("public",)},
    ]

    res = FeasibilityReleasingClaimPlanner().claim_with_release(
        nodes,
        [exclusive_lane, general_fallback],
    )
    assert res["node_owner_ledger"] == {"regular_op": "plaintext_fallback_join"}
    assert res["stranded_infeasible_node_ids"] == ("secure_op",)
    stranded = res["stranded_infeasible_nodes"][0]
    assert stranded["blocked_by_non_releasing_claimer"] is True
    assert stranded["matched_claimer_ids"] == ("enclave_encrypted_join",)
    # Non-released rejections must not appear in released_attempts.
    assert res["released_attempts"] == ()


def test_claim_with_release_graph_context_callable_and_cycle_detection() -> None:
    # Two-argument match_fn and feasibility_fn using graph context + cycle detection across subgraphs.
    c_alpha = FeasibilityAwareClaimer(
        claimer_id="stage_alpha",
        specificity_rank=10,
        stage_rank=1,
        match_fn=lambda node, graph: node["kind"] == "alpha" and "nodes" in graph,
        feasibility_fn=lambda node, graph: {
            "is_feasible": len(graph["nodes"]) >= 2,
            "feasible_asset_ids": ["alpha_worker"],
        },
    )
    c_beta = PatternClaimer(
        claimer_id="stage_beta",
        specificity_rank=20,
        stage_rank=2,
        node_kind="beta",
    )
    nodes = [
        {"node_id": "a1", "kind": "alpha"},
        {"node_id": "b1", "kind": "beta"},
        {"node_id": "a2", "kind": "alpha"},
    ]
    # a1 -> b1 -> a2 creates an inter-subgraph cycle between stage_alpha and stage_beta!
    cyclic_edges = [("a1", "b1"), ("b1", "a2")]
    with pytest.raises(DependencyCycleError):
        FeasibilityReleasingClaimPlanner().claim_with_release(nodes, [c_alpha, c_beta], edges=cyclic_edges)

    # Acyclic edge order schedules stage_alpha -> stage_beta cleanly.
    clean_res = FeasibilityReleasingClaimPlanner().claim_with_release(
        nodes,
        [c_alpha, c_beta],
        edges=[("a1", "b1"), ("a2", "b1")],
    )
    assert [op["op_id"] for op in clean_res["scheduled_operations"]] == ["stage_alpha", "stage_beta"]


def test_claim_fallback_validation_errors() -> None:
    with pytest.raises(ValueError, match="is_feasible must be a bool"):
        FeasibilityVerdict(is_feasible="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not a bare string"):
        FeasibilityVerdict(is_feasible=True, feasible_asset_ids="bad_bare_str")  # type: ignore[arg-type]

    valid_claimer = FeasibilityAwareClaimer(claimer_id="c1", specificity_rank=1, stage_rank=1)
    with pytest.raises(ValueError, match="claimers must be non-empty"):
        FeasibilityReleasingClaimPlanner().claim_with_release([], [])
    with pytest.raises(ValueError, match="duplicate claimer_id"):
        FeasibilityReleasingClaimPlanner().claim_with_release([], [valid_claimer, valid_claimer])
    with pytest.raises(ValueError, match="missing non-empty batch_key"):
        FeasibilityReleasingClaimPlanner().claim_with_release(
            [{"node_id": "n1"}],
            [valid_claimer],
            batch_key="query_id",
        )
    with pytest.raises(ValueError, match="self-loop"):
        FeasibilityReleasingClaimPlanner().claim_with_release(
            [{"node_id": "n1"}],
            [valid_claimer],
            edges=[("n1", "n1")],
        )


def test_claim_multi_hop_cascade_release_and_cost_weight_tie_break() -> None:
    base_pattern = PatternClaimer(
        claimer_id="tier1_simd_agg",
        specificity_rank=5,
        stage_rank=1,
        priority_group=0,
        cost_weight=1.0,
        node_kind="agg",
    )
    tier1 = FeasibilityAwareClaimer.from_pattern_claimer(
        base_pattern,
        feasibility_fn=lambda _n: FeasibilityVerdict(False, failure_code="simd_width_unsupported"),
    )
    tier2 = FeasibilityAwareClaimer(
        claimer_id="tier2_gpu_agg",
        specificity_rank=10,
        stage_rank=1,
        priority_group=0,
        cost_weight=9.0,
        node_kind="agg",
        feasibility_fn=lambda n: (
            FeasibilityVerdict(True, ("gpu_stream_0",))
            if n.get("allow_gpu")
            else FeasibilityVerdict(False, failure_code="vram_exhausted")
        ),
    )
    tier3 = FeasibilityAwareClaimer(
        claimer_id="tier3_external_agg",
        specificity_rank=20,
        stage_rank=1,
        priority_group=0,
        cost_weight=3.0,
        node_kind="agg",
        is_residual_handler=True,
        feasibility_fn=lambda _n: FeasibilityVerdict(True, ("disk_agg_v1",)),
    )

    nodes = [
        {"node_id": "agg_spill", "kind": "agg", "allow_gpu": False},
        {"node_id": "agg_gpu", "kind": "agg", "allow_gpu": True},
    ]
    res = FeasibilityReleasingClaimDAG.plan_and_schedule(nodes, [tier3, tier1, tier2])

    assert res["claim_sequence"] == ["tier1_simd_agg", "tier2_gpu_agg", "tier3_external_agg"]
    assert res["node_owner_ledger"] == {
        "agg_spill": "tier3_external_agg",
        "agg_gpu": "tier2_gpu_agg",
    }
    spill_releases = res["node_attribution"]["agg_spill"]["released_attempts"]
    assert len(spill_releases) == 2
    assert [r["claimer_id"] for r in spill_releases] == ["tier1_simd_agg", "tier2_gpu_agg"]
    assert all(r["rescued_by_claimer_id"] == "tier3_external_agg" for r in spill_releases)

    # Same stage_rank=1 and priority_group=0 -> higher cost_weight (9.0 > 3.0) schedules first.
    assert [op["op_id"] for op in res["scheduled_operations"]] == [
        "tier2_gpu_agg",
        "tier3_external_agg",
    ]


def test_claim_empty_node_graph_returns_zero_batches_cleanly() -> None:
    claimer = FeasibilityAwareClaimer(claimer_id="idle_lane", specificity_rank=1, stage_rank=0)
    res = FeasibilityReleasingClaimPlanner().claim_with_release([], [claimer], batch_key="query_id")
    assert res["scheduled_operations"] == []
    assert res["conjunctive_batch_coverage"]["total_batches"] == 0
    assert res["conjunctive_batch_coverage"]["releasing_batch_coverage_rate"] == 0.0


# ---------------------------------------------------------------------------
# 2. Module 2: workshop/intake_sanitizer.py
# ---------------------------------------------------------------------------


def test_audit_zero_clamped_intervals_catches_zero_initialized_upper_accumulator() -> None:
    # Simulate mixed shard statistics where negative-domain log-delta intervals had upper_bound
    # erroneously initialized to 0.0 instead of -inf, alongside healthy positive and straddling shards.
    records: list[dict[str, Any]] = []
    for i in range(8):
        records.append({"record_id": f"neg_bug_{i}", "lower_bound": -12.0 - i, "upper_bound": 0.0})
    for i in range(2):
        records.append({"record_id": f"neg_ok_{i}", "lower_bound": -9.0, "upper_bound": -2.5})
    for i in range(40):
        records.append({"record_id": f"straddle_{i}", "lower_bound": -4.0, "upper_bound": 6.0})
    for i in range(50):
        records.append({"record_id": f"pos_{i}", "lower_bound": 3.0, "upper_bound": 18.0})

    report = audit_zero_clamped_intervals(records, min_negative_support=5, max_zero_clamp_share=0.10)
    assert report["passed"] is False
    assert report["negative_support"] == 10
    assert report["zero_clamp_share"] == pytest.approx(0.80)
    assert len(report["flagged_record_ids"]) == 8
    assert report["inverted_record_ids"] == ()
    assert "ZERO_CLAMPED_UPPER_BOUND" in report["diagnostic_codes"]

    with pytest.raises(IntervalSanityError):
        audit_zero_clamped_intervals(records, fail_closed=True)


def test_audit_zero_clamped_intervals_threshold_boundaries_and_inversions() -> None:
    # Exact 10% zero-pinned share (1 out of 10) must PASS when max_zero_clamp_share=0.10.
    at_limit = [{"record_id": "z0", "lower_bound": -5.0, "upper_bound": 0.0}] + [
        {"record_id": f"ok_{i}", "lower_bound": -8.0, "upper_bound": -1.5} for i in range(9)
    ]
    res_at_limit = audit_zero_clamped_intervals(at_limit, min_negative_support=5, max_zero_clamp_share=0.10)
    assert res_at_limit["passed"] is True
    assert res_at_limit["zero_clamp_share"] == pytest.approx(0.10)

    # Below min_negative_support (3 < 5): reports empirical share without false-positive failure.
    low_support = [
        {"record_id": f"tiny_{i}", "lower_bound": -3.0, "upper_bound": 0.0} for i in range(3)
    ]
    res_low_support = audit_zero_clamped_intervals(low_support, min_negative_support=5, max_zero_clamp_share=0.10)
    assert res_low_support["passed"] is True
    assert res_low_support["negative_support"] == 3
    assert res_low_support["zero_clamp_share"] == pytest.approx(1.0)

    # Inverted interval (upper < lower) fails unconditionally even with 0 negative records,
    # whereas degenerate point interval [4.0, 4.0] passes.
    with_inversion = [
        {"record_id": "point_ok", "lower_bound": 4.0, "upper_bound": 4.0},
        {"record_id": "inv_bad", "lower_bound": 7.0, "upper_bound": 2.0},
    ]
    res_inv = ExtentSignAndCatalogSanitizer.audit_zero_clamped_intervals(with_inversion)
    assert res_inv["passed"] is False
    assert res_inv["inverted_record_ids"] == ("inv_bad",)
    assert "INVERTED_INTERVAL" in res_inv["diagnostic_codes"]


def _build_annular_keyspace_elements(
    *,
    invert_directions: bool,
    inner_subdivisions_per_side: int = 8,
    inner_weight: float = 10.0,
    cavity_offset: tuple[float, float] = (0.0, 0.0),
) -> list[dict[str, Any]]:
    """Construct a 2D annular shard domain [-20, 20]^2 minus an inner cavity [cx-3, cx+3] x [cy-3, cy+3].

    True outward directions point AWAY from the active annular region:
    - Outer boundary at +/-20 points outward (+/-1) away from [-20, 20]^2.
    - Inner cavity boundary points INTO the cavity (+/-1 toward cavity center), because the cavity
      is outside the active annular domain!
    When inner cavity weight >> outer boundary weight, naive dot(direction, center - centroid)
    gets dominated by the inner cavity vectors and makes the exact WRONG flip decision 100% of the time.
    """
    sign = -1.0 if invert_directions else 1.0
    elements: list[dict[str, Any]] = [
        {
            "element_id": "outer_right",
            "lower_bounds": (20.0, -20.0),
            "upper_bounds": (20.0, 20.0),
            "center": (20.0, 0.0),
            "direction": (1.0 * sign, 0.0),
            "weight": 1.0,
        },
        {
            "element_id": "outer_left",
            "lower_bounds": (-20.0, -20.0),
            "upper_bounds": (-20.0, 20.0),
            "center": (-20.0, 0.0),
            "direction": (-1.0 * sign, 0.0),
            "weight": 1.0,
        },
        {
            "element_id": "outer_top",
            "lower_bounds": (-20.0, 20.0),
            "upper_bounds": (20.0, 20.0),
            "center": (0.0, 20.0),
            "direction": (0.0, 1.0 * sign),
            "weight": 1.0,
        },
        {
            "element_id": "outer_bottom",
            "lower_bounds": (-20.0, -20.0),
            "upper_bounds": (20.0, -20.0),
            "center": (0.0, -20.0),
            "direction": (0.0, -1.0 * sign),
            "weight": 1.0,
        },
    ]

    cx, cy = cavity_offset
    half = 3.0
    step = (2.0 * half) / inner_subdivisions_per_side
    for k in range(inner_subdivisions_per_side):
        lo_t = -half + k * step
        hi_t = lo_t + step
        mid_t = 0.5 * (lo_t + hi_t)
        # Right boundary of cavity (x = cx + half): outward from active annulus points into cavity (-1, 0).
        elements.append(
            {
                "element_id": f"cavity_right_{k}",
                "lower_bounds": (cx + half, cy + lo_t),
                "upper_bounds": (cx + half, cy + hi_t),
                "center": (cx + half, cy + mid_t),
                "direction": (-1.0 * sign, 0.0),
                "weight": inner_weight,
            }
        )
        # Left boundary of cavity (x = cx - half): outward from active annulus points into cavity (+1, 0).
        elements.append(
            {
                "element_id": f"cavity_left_{k}",
                "lower_bounds": (cx - half, cy + lo_t),
                "upper_bounds": (cx - half, cy + hi_t),
                "center": (cx - half, cy + mid_t),
                "direction": (1.0 * sign, 0.0),
                "weight": inner_weight,
            }
        )
        # Top boundary of cavity (y = cy + half): outward from active annulus points into cavity (0, -1).
        elements.append(
            {
                "element_id": f"cavity_top_{k}",
                "lower_bounds": (cx + lo_t, cy + half),
                "upper_bounds": (cx + hi_t, cy + half),
                "center": (cx + mid_t, cy + half),
                "direction": (0.0, -1.0 * sign),
                "weight": inner_weight,
            }
        )
        # Bottom boundary of cavity (y = cy - half): outward from active annulus points into cavity (0, +1).
        elements.append(
            {
                "element_id": f"cavity_bottom_{k}",
                "lower_bounds": (cx + lo_t, cy - half),
                "upper_bounds": (cx + hi_t, cy - half),
                "center": (cx + mid_t, cy - half),
                "direction": (0.0, 1.0 * sign),
                "weight": inner_weight,
            }
        )
    return elements


def test_orient_vectors_by_enclosure_achieves_100_percent_on_heavy_annular_cavities() -> None:
    offsets = [(0.0, 0.0), (5.0, -4.0), (-7.0, 6.0)]
    for offset in offsets:
        for inverted in (False, True):
            elems = _build_annular_keyspace_elements(
                invert_directions=inverted,
                inner_subdivisions_per_side=8,
                inner_weight=15.0,
                cavity_offset=offset,
            )
            res = orient_vectors_by_enclosure(elems)

            # Naive centroid dot-product is 100% fooled on every heavy-cavity configuration!
            assert res["naive_centroid_flip_would_trigger"] is (not inverted)

            # Ray-escape parity succeeds 100% on every configuration and skips all 32 inner elements!
            assert res["flip_required"] is inverted
            assert res["interior_enclosed_skipped"] == 32
            if not inverted:
                assert res["exterior_outward_count"] == 4
                assert res["exterior_inward_count"] == 0
            else:
                assert res["exterior_outward_count"] == 0
                assert res["exterior_inward_count"] == 4

            # Re-running on oriented_elements must be strictly idempotent (flip_required=False).
            second_pass = orient_vectors_by_enclosure(res["oriented_elements"])
            assert second_pass["flip_required"] is False
            assert second_pass["exterior_outward_count"] == 4
            assert second_pass["exterior_inward_count"] == 0
            assert second_pass["interior_enclosed_skipped"] == 32


def test_orient_vectors_by_enclosure_handles_unoriented_curved_container_peers_and_three_axes() -> None:
    # Three-axis partition box [-10, 10]^3 where the +Z cap is a non-planar curved container dome
    # lacking a direction vector (direction=None), plus an internal Z=2 divider plane.
    elements = [
        # Curved top container cap with no planar normal vector: MUST still block +Z rays!
        {
            "element_id": "curved_top_cap",
            "lower_bounds": (-10.0, -10.0, 10.0),
            "upper_bounds": (10.0, 10.0, 14.0),
            "direction": None,
        },
        # Inverted bottom boundary at Z=-10 pointing +Z (inward toward curved top cap).
        {
            "element_id": "bottom_boundary",
            "lower_bounds": (-10.0, -10.0, -10.0),
            "upper_bounds": (10.0, 10.0, -10.0),
            "direction": (0.0, 0.0, 1.0),
        },
        # Inverted side boundaries at X=+/-10 and Y=+/-10 pointing inward.
        {
            "element_id": "pos_x_boundary",
            "lower_bounds": (10.0, -10.0, -10.0),
            "upper_bounds": (10.0, 10.0, 10.0),
            "direction": (-1.0, 0.0, 0.0),
        },
        {
            "element_id": "neg_x_boundary",
            "lower_bounds": (-10.0, -10.0, -10.0),
            "upper_bounds": (-10.0, 10.0, 10.0),
            "direction": (1.0, 0.0, 0.0),
        },
        {
            "element_id": "pos_y_boundary",
            "lower_bounds": (-10.0, 10.0, -10.0),
            "upper_bounds": (10.0, 10.0, 10.0),
            "direction": (0.0, -1.0, 0.0),
        },
        {
            "element_id": "neg_y_boundary",
            "lower_bounds": (-10.0, -10.0, -10.0),
            "upper_bounds": (10.0, -10.0, 10.0),
            "direction": (0.0, 1.0, 0.0),
        },
        # Interior shelf at Z=2 blocked above by curved_top_cap and below by bottom_boundary.
        {
            "element_id": "interior_partition_shelf",
            "lower_bounds": (-4.0, -4.0, 2.0),
            "upper_bounds": (4.0, 4.0, 2.0),
            "direction": (0.0, 0.0, 1.0),
        },
    ]

    res = orient_vectors_by_enclosure(elements)
    assert res["flip_required"] is True
    assert res["exterior_inward_votes"] == 5
    assert res["exterior_outward_votes"] == 0
    assert res["interior_enclosed_skipped"] == 1
    assert len(res["oriented_elements"]) == 7
    assert res["oriented_elements"][0]["direction"] is None
    assert res["oriented_elements"][1]["direction"] == (0.0, 0.0, -1.0)
    assert res["oriented_elements"][2]["direction"] == (1.0, 0.0, 0.0)


def test_quarantine_unbindable_catalog_assets_and_verify_selected_bindings() -> None:
    catalog = [
        {"asset_id": "hash_op_v1", "binding_handle": "  kern_hash_01  ", "capacity_gb": 16},
        {"asset_id": "sort_op_v2", "binding_handle": 402, "capacity_gb": 128},
        {"asset_id": "draft_op_unwired", "binding_handle": "   ", "capacity_gb": 64},
        {"asset_id": "legacy_op_null", "binding_handle": None, "capacity_gb": 32},
        {"asset_id": "bad_bool_handle", "binding_handle": True, "capacity_gb": 8},
    ]

    intake = quarantine_unbindable_catalog_assets(catalog)
    assert intake["total_catalog_assets"] == 5
    assert intake["valid_asset_count"] == 2
    assert intake["quarantined_count"] == 3
    assert intake["quarantined_asset_ids"] == (
        "draft_op_unwired",
        "legacy_op_null",
        "bad_bool_handle",
    )
    assert intake["valid_assets_by_id"]["hash_op_v1"]["binding_handle"] == "kern_hash_01"

    # Plan using only valid assets succeeds cleanly.
    chosen_ok = [
        {"step_id": "stage_scan_join", "asset_id": "hash_op_v1"},
        {"step_id": "stage_final_merge", "asset_id": "sort_op_v2"},
    ]
    verified = verify_selected_asset_bindings(chosen_ok, intake["valid_assets_by_id"])
    assert verified["passed"] is True
    assert verified["verified_step_count"] == 2
    assert verified["bound_handles_by_step"] == {
        "stage_scan_join": "kern_hash_01",
        "stage_final_merge": 402,
    }

    # Referencing a quarantined or unknown handle fails closed with MissingAssetBindingError.
    with pytest.raises(MissingAssetBindingError, match="draft_op_unwired"):
        verify_selected_asset_bindings(
            [{"step_id": "bad_step", "asset_id": "draft_op_unwired"}],
            intake["valid_assets_by_id"],
        )

    with pytest.raises(MissingAssetBindingError, match="missing a non-empty 'asset_id'"):
        verify_selected_asset_bindings([{"step_id": "empty_asset"}], intake["valid_assets_by_id"])

    with pytest.raises(MissingAssetBindingError, match="mismatches"):
        verify_selected_asset_bindings(
            [{"step_id": "tampered", "asset_id": "hash_op_v1", "binding_handle": "wrong_kern"}],
            intake["valid_assets_by_id"],
        )

    # Passing the full quarantine report dict directly into verify_selected_asset_bindings also works.
    direct_verified = ExtentSignAndCatalogSanitizer.verify_selected_asset_bindings(chosen_ok, intake)
    assert direct_verified["passed"] is True


def test_intake_sanitizer_diagonal_diamond_enclosure_and_validation_guards() -> None:
    # Tilted diamond outer boundary with diagonal normal vectors enclosing a heavy inner cavity.
    diamond = [
        {"lower_bounds": (0.0, 0.0), "upper_bounds": (10.0, 10.0), "center": (5.0, 5.0), "direction": (-1.0, -1.0)},
        {"lower_bounds": (-10.0, 0.0), "upper_bounds": (0.0, 10.0), "center": (-5.0, 5.0), "direction": (1.0, -1.0)},
        {"lower_bounds": (-10.0, -10.0), "upper_bounds": (0.0, 0.0), "center": (-5.0, -5.0), "direction": (1.0, 1.0)},
        {"lower_bounds": (0.0, -10.0), "upper_bounds": (10.0, 0.0), "center": (5.0, -5.0), "direction": (-1.0, 1.0)},
        # Heavy inner cavity inside [-2, 2]^2
        {"lower_bounds": (2.0, -2.0), "upper_bounds": (2.0, 2.0), "direction": (1.0, 0.0), "weight": 40.0},
        {"lower_bounds": (-2.0, -2.0), "upper_bounds": (-2.0, 2.0), "direction": (-1.0, 0.0), "weight": 40.0},
        {"lower_bounds": (-2.0, 2.0), "upper_bounds": (2.0, 2.0), "direction": (0.0, 1.0), "weight": 40.0},
        {"lower_bounds": (-2.0, -2.0), "upper_bounds": (2.0, -2.0), "direction": (0.0, -1.0), "weight": 40.0},
    ]
    res = orient_vectors_by_enclosure(diamond)
    assert res["flip_required"] is True
    assert res["exterior_inward_count"] == 4
    assert res["interior_enclosed_skipped"] == 4

    # Empty partition returns clean zero-vote result.
    assert orient_vectors_by_enclosure([])["flip_required"] is False

    # Validation errors on non-finite numbers, zero-magnitude direction, inverted bounds, duplicate catalog IDs.
    with pytest.raises(ValueError, match="finite"):
        audit_zero_clamped_intervals([{"lower_bound": float("nan"), "upper_bound": 0.0}])
    with pytest.raises(ValueError, match="finite"):
        audit_zero_clamped_intervals([{"lower_bound": True, "upper_bound": 1.0}])  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="non-zero magnitude"):
        orient_vectors_by_enclosure(
            [{"lower_bounds": (0.0, 0.0), "upper_bounds": (1.0, 1.0), "direction": (0.0, 0.0)}]
        )
    with pytest.raises(ValueError, match="inverted bounds"):
        orient_vectors_by_enclosure(
            [{"lower_bounds": (5.0, 0.0), "upper_bounds": (1.0, 1.0), "direction": (1.0, 0.0)}]
        )
    with pytest.raises(ValueError, match="duplicate asset_id"):
        quarantine_unbindable_catalog_assets(
            [{"asset_id": "dup_1", "binding_handle": "h1"}, {"asset_id": "dup_1", "binding_handle": "h2"}]
        )


# ---------------------------------------------------------------------------
# 3. Module 3: workshop/namespace_join_auditor.py
# ---------------------------------------------------------------------------


def test_namespace_join_detects_cloned_generation_monotonic_id_shift() -> None:
    # Feature table captured generation 1 entity IDs [100..149]; evaluation outcome logs recorded
    # after an immutable DAG clone shifted entity IDs by +400 into [500..549].
    source_ids = list(range(100, 150))
    targets_by_unit = {
        f"query_unit_{u}": [500 + u * 5 + k for k in range(5)]
        for u in range(10)
    }

    report = audit_entity_namespace_join(source_ids, targets_by_unit, min_unit_recall=0.90)
    assert report["passed"] is False
    assert report["diagnosis"] == DIAGNOSIS_CLONED_GENERATION_SHIFT
    assert report["unit_full_join_rate"] == pytest.approx(0.0)
    assert report["item_join_rate"] == pytest.approx(0.0)
    assert report["units_with_zero_matches"] == 10
    assert report["min_missing_above_max_source"] is True
    assert report["above_max_share"] == pytest.approx(1.0)
    assert report["median_gap_above_max"] == pytest.approx(375.5)
    assert report["estimated_generation_offset"] == 400


def test_namespace_join_prefixed_ids_and_sparse_drop_vs_clean_alignment() -> None:
    # Prefixed string entity IDs ("shard_0010" .. "shard_0029") with cloned shift to "shard_0110"..
    src_pref = [f"shard_{i:04d}" for i in range(10, 30)]
    tgt_pref = {
        "u1": ["shard_0110", "shard_0115"],
        "u2": ["shard_0120", "shard_0125"],
    }
    res_pref = ShiftedNamespaceJoinAuditor.audit_entity_namespace_join(src_pref, tgt_pref)
    assert res_pref["passed"] is False
    assert res_pref["diagnosis"] == DIAGNOSIS_CLONED_GENERATION_SHIFT
    assert res_pref["above_max_share"] == pytest.approx(1.0)

    # Sparse partial drop inside [100..200]: missing IDs lie below max_source=200 -> SPARSE_PARTIAL_DROP.
    sparse_source = [i for i in range(100, 201) if i % 4 != 0]
    sparse_targets = {
        f"batch_{b}": [100 + b * 8 + offset for offset in range(4)]
        for b in range(10)
    }
    res_sparse = audit_entity_namespace_join(sparse_source, sparse_targets, min_unit_recall=0.90)
    assert res_sparse["passed"] is False
    assert res_sparse["diagnosis"] == DIAGNOSIS_SPARSE_PARTIAL_DROP
    assert res_sparse["above_max_share"] == pytest.approx(0.0)

    # Boundary check on above_max_share=0.80: 4 above max_source + 1 below = 0.80 -> monotonic shift;
    # 3 above max_source + 2 below = 0.60 -> sparse partial drop.
    res_80 = audit_entity_namespace_join([10, 20, 30], {"u1": [15, 41, 42, 43, 44]})
    assert res_80["above_max_share"] == pytest.approx(0.80)
    assert res_80["diagnosis"] == DIAGNOSIS_CLONED_GENERATION_SHIFT

    res_60 = audit_entity_namespace_join([10, 20, 30], {"u1": [15, 25, 41, 42, 43]})
    assert res_60["above_max_share"] == pytest.approx(0.60)
    assert res_60["diagnosis"] == DIAGNOSIS_SPARSE_PARTIAL_DROP

    # Clean alignment at exact min_unit_recall=0.90 (9 of 10 units completely matched).
    clean_targets = {f"u_{i}": [10, 20] for i in range(9)}
    clean_targets["u_9"] = [10, 999]
    res_clean = audit_entity_namespace_join([10, 20, 30], clean_targets, min_unit_recall=0.90)
    assert res_clean["passed"] is True
    assert res_clean["unit_full_join_rate"] == pytest.approx(0.90)
    assert res_clean["diagnosis"] == DIAGNOSIS_CLEAN_ALIGNMENT


def test_verify_read_write_namespace_parity_enforces_generation_and_id_membership() -> None:
    ok = verify_read_write_namespace_parity(
        "gen_2026_12_v1",
        ["node_1", "node_2", "node_3"],
        "gen_2026_12_v1",
        ["node_2", "node_3"],
    )
    assert ok["passed"] is True
    assert ok["verified_target_count"] == 2

    with pytest.raises(NamespaceGenerationMismatchError, match="generation mismatch"):
        verify_read_write_namespace_parity(
            "gen_v1",
            ["node_1", "node_2"],
            "gen_v2_cloned",
            ["node_1"],
        )

    with pytest.raises(NamespaceGenerationMismatchError, match="unmapped entity ID"):
        verify_read_write_namespace_parity(
            "gen_v1",
            ["node_1", "node_2"],
            "gen_v1",
            ["node_2", "node_99_cloned"],
        )


def test_namespace_join_opaque_tokens_and_input_type_guards() -> None:
    # Opaque non-numeric tokens fall back cleanly to SPARSE_PARTIAL_DROP when recall < min_unit_recall.
    res_uuid = audit_entity_namespace_join(
        ["tok_alpha", "tok_beta", "tok_gamma"],
        {"u1": ["tok_alpha", "tok_missing_x"], "u2": ["tok_missing_y"]},
    )
    assert res_uuid["passed"] is False
    assert res_uuid["diagnosis"] == DIAGNOSIS_SPARSE_PARTIAL_DROP
    assert res_uuid["above_max_share"] == 0.0
    assert res_uuid["estimated_generation_offset"] == 0
    assert res_uuid["units_with_zero_matches"] == 1

    # Bare strings must be rejected rather than iterated character-by-character.
    with pytest.raises(TypeError, match="iterable collection"):
        audit_entity_namespace_join("bare_string_not_allowed", {"u1": ["a"]})  # type: ignore[arg-type]
    with pytest.raises(NamespaceGenerationMismatchError, match="unmapped"):
        verify_read_write_namespace_parity("gen_1", [], "gen_1", ["node_1"])


# ---------------------------------------------------------------------------
# 4. Module 4: workshop/handoff_contracts.py
# ---------------------------------------------------------------------------


def test_verify_stage_handoff_contracts_catches_all_three_hoare_violations() -> None:
    stages = [
        StageContractSpec(
            stage_id="coarse_compactor",
            residual_output=0.05,
            max_emitted_skew=0.45,
            target_lower_bound=12.0,
        ),
        StageContractSpec(
            stage_id="delta_rebalancer",
            # Starves because activation_minimum (0.05) >= upstream residual_output (0.05)!
            activation_minimum=0.05,
            # Domain envelope exceeded because max_accepted_skew (0.30) < upstream 0.45!
            max_accepted_skew=0.30,
            residual_output=0.01,
            # Safety minimum intrusion because target_lower_bound (9.8) < 10.0 + 0.5 = 10.5!
            target_lower_bound=9.8,
        ),
    ]
    edges = [("coarse_compactor", "delta_rebalancer")]

    report = verify_stage_handoff_contracts(
        stages,
        edges,
        safety_minimum=10.0,
        safety_margin=0.5,
    )
    assert report["passed"] is False
    assert report["violation_count"] == 3
    assert report["violation_codes"] == sorted(
        [
            CODE_TRIGGER_STARVATION_NOOP,
            CODE_DOMAIN_ENVELOPE_EXCEEDED,
            CODE_SAFETY_MINIMUM_INTRUSION,
        ]
    )
    assert report["counts_by_code"][CODE_TRIGGER_STARVATION_NOOP] == 1
    assert report["counts_by_code"][CODE_DOMAIN_ENVELOPE_EXCEEDED] == 1
    assert report["counts_by_code"][CODE_SAFETY_MINIMUM_INTRUSION] == 1

    with pytest.raises(HandoffContractError):
        verify_stage_handoff_contracts(
            stages,
            edges,
            safety_minimum=10.0,
            safety_margin=0.5,
            fail_closed=True,
        )


def test_handoff_contract_exact_boundaries_and_safe_threshold_synthesis() -> None:
    # Synthesize safe consumer trigger from upstream residual 0.05 -> 0.0125 (< 0.05).
    synthesized = derive_safe_consumer_thresholds(0.05, ratio=0.25, min_positive=1e-6)
    assert synthesized["activation_minimum"] == pytest.approx(0.0125)
    assert synthesized["starvation_headroom"] == pytest.approx(0.0375)
    assert synthesized["min_positive_applied"] is False

    # When eps * ratio < min_positive < eps, min_positive kicks in without starving.
    tiny = derive_safe_consumer_thresholds(2e-6, ratio=0.25, min_positive=1e-6)
    assert tiny["activation_minimum"] == pytest.approx(1e-6)
    assert tiny["min_positive_applied"] is True
    assert tiny["activation_minimum"] < 2e-6

    # When 0 < eps <= min_positive, still produces strictly non-starving threshold < eps.
    sub_min = derive_safe_consumer_thresholds(5e-7, ratio=0.25, min_positive=1e-6)
    assert 0.0 < sub_min["activation_minimum"] < 5e-7
    assert sub_min["sub_minimum_residual"] is True

    # Multi-producer mapping governs by minimum upstream residual so neither edge starves.
    multi = StageHandoffContractVerifier.derive_safe_consumer_thresholds(
        {"upstream_fast": 0.08, "upstream_tight": 0.02},
        ratio=0.25,
    )
    assert multi["activation_minimum"] == pytest.approx(0.005)

    # Verify exact boundary non-violations:
    # - activation_minimum < residual_output (0.005 < 0.02)
    # - max_emitted_skew == max_accepted_skew (0.30 == 0.30 passes)
    # - target_lower_bound == safety_minimum + safety_margin (10.5 == 10.0 + 0.5 passes)
    stages_map = {
        "upstream_fast": {
            "residual_output": 0.08,
            "max_emitted_skew": 0.30,
            "target_lower_bound": 10.5,
        },
        "upstream_tight": {
            "residual_output": 0.02,
            "max_emitted_skew": 0.20,
            "target_lower_bound": 11.0,
        },
        "consumer_final": {
            "activation_minimum": multi["activation_minimum"],
            "max_accepted_skew": 0.30,
            "target_lower_bound": 10.5,
        },
    }
    clean = verify_stage_handoff_contracts(
        stages_map,
        [
            {"from": "upstream_fast", "to": "consumer_final"},
            {"from": "upstream_tight", "to": "consumer_final"},
        ],
        safety_minimum=10.0,
        safety_margin=0.5,
        fail_closed=True,
    )
    assert clean["passed"] is True
    assert clean["violation_count"] == 0

    with pytest.raises(ValueError, match="upstream_residual must be > 0"):
        derive_safe_consumer_thresholds(0.0)
    with pytest.raises(ValueError, match="ratio must lie strictly"):
        derive_safe_consumer_thresholds(0.1, ratio=1.0)


def test_handoff_contracts_per_stage_safety_override_sequence_synthesis_and_guards() -> None:
    # Sequence input to derive_safe_consumer_thresholds governs by minimum residual in sequence.
    seq_thresh = derive_safe_consumer_thresholds([0.12, 0.04, 0.08], ratio=0.25)
    assert seq_thresh["activation_minimum"] == pytest.approx(0.01)
    assert len(seq_thresh["per_upstream_thresholds"]) == 3

    # Per-stage safety_minimum (15.0) overrides looser global safety_minimum (10.0).
    res = verify_stage_handoff_contracts(
        [
            {"stage_id": "strict_stage", "target_lower_bound": 14.9, "safety_minimum": 15.0},
            {"stage_id": "normal_stage", "target_lower_bound": 11.0},
        ],
        [],
        safety_minimum=10.0,
        safety_margin=0.0,
    )
    assert res["passed"] is False
    assert res["counts_by_code"][CODE_SAFETY_MINIMUM_INTRUSION] == 1
    assert res["violations"][0]["stage_id"] == "strict_stage"

    with pytest.raises(ValueError, match="duplicate stage_id"):
        verify_stage_handoff_contracts([{"stage_id": "s1"}, {"stage_id": "s1"}], [])
    with pytest.raises(ValueError, match="self-loop"):
        verify_stage_handoff_contracts([{"stage_id": "s1"}], [("s1", "s1")])


# ---------------------------------------------------------------------------
# 5. End-to-End 4-Module Pipeline Integration & Throughput Benchmarks
# ---------------------------------------------------------------------------


def test_end_to_end_v8_pipeline_intake_join_handoff_and_releasing_claim_dag() -> None:
    # Step 1: Sanitize shard interval bounds, annular partition orientation, and operator catalog.
    intervals = [
        {"record_id": f"shard_{i}", "lower_bound": -15.0, "upper_bound": -3.0 - (i % 5)}
        for i in range(12)
    ]
    assert audit_zero_clamped_intervals(intervals, fail_closed=True)["passed"] is True

    partition_elems = _build_annular_keyspace_elements(invert_directions=True, inner_subdivisions_per_side=4)
    orient_res = orient_vectors_by_enclosure(partition_elems)
    assert orient_res["flip_required"] is True

    raw_catalog = [
        {"asset_id": "fast_hash_32g", "binding_handle": "op_hash_32", "max_gb": 32.0},
        {"asset_id": "spill_merge_512g", "binding_handle": "op_merge_512", "max_gb": 512.0},
        {"asset_id": "broken_experimental_join", "binding_handle": ""},
    ]
    cat_res = quarantine_unbindable_catalog_assets(raw_catalog)
    valid_assets = cat_res["valid_assets_by_id"]
    assert cat_res["quarantined_asset_ids"] == ("broken_experimental_join",)

    # Step 2: Audit entity namespace join & live read/write generation parity.
    entity_ids = [f"op_node_{i:03d}" for i in range(1, 9)]
    join_res = audit_entity_namespace_join(
        entity_ids,
        {"q_alpha": ["op_node_001", "op_node_002"], "q_beta": ["op_node_003", "op_node_004"]},
    )
    assert join_res["passed"] is True
    assert verify_read_write_namespace_parity("gen_42", entity_ids, "gen_42", ["op_node_001", "op_node_004"])["passed"]

    # Step 3: Claim & schedule DAG with feasibility release using only non-quarantined catalog assets.
    hash_claimer = FeasibilityAwareClaimer(
        claimer_id="hash_stage",
        specificity_rank=10,
        stage_rank=1,
        node_kind="join",
        feasibility_fn=lambda node: (
            FeasibilityVerdict(True, ("fast_hash_32g",))
            if "fast_hash_32g" in valid_assets and float(node["gb"]) <= valid_assets["fast_hash_32g"]["max_gb"]
            else FeasibilityVerdict(False, failure_code="capacity_exceeded")
        ),
    )
    merge_claimer = FeasibilityAwareClaimer(
        claimer_id="merge_stage",
        specificity_rank=20,
        stage_rank=2,
        node_kind="join",
        feasibility_fn=lambda node: (
            FeasibilityVerdict(True, ("spill_merge_512g",))
            if "spill_merge_512g" in valid_assets and float(node["gb"]) <= valid_assets["spill_merge_512g"]["max_gb"]
            else FeasibilityVerdict(False, failure_code="capacity_exceeded")
        ),
    )
    dag_nodes = [
        {"node_id": "op_node_001", "kind": "join", "gb": 12.0, "query_id": "q_alpha"},
        {"node_id": "op_node_002", "kind": "join", "gb": 128.0, "query_id": "q_alpha"},
    ]
    claim_res = FeasibilityReleasingClaimDAG().claim_with_release(
        dag_nodes,
        [hash_claimer, merge_claimer],
        edges=[("op_node_001", "op_node_002")],
        batch_key="query_id",
    )
    assert claim_res["conjunctive_batch_coverage"]["one_way_whole_batches_ok"] == 0
    assert claim_res["conjunctive_batch_coverage"]["releasing_whole_batches_ok"] == 1

    # Step 4: Verify selected asset bindings and static stage handoff contracts prior to execution.
    selected_steps = [
        {
            "step_id": nid,
            "asset_id": meta["feasible_asset_ids"][0],
        }
        for nid, meta in claim_res["node_attribution"].items()
    ]
    bind_res = verify_selected_asset_bindings(selected_steps, valid_assets)
    assert bind_res["passed"] is True

    safe_trig = derive_safe_consumer_thresholds(0.04, ratio=0.25)
    contract_res = verify_stage_handoff_contracts(
        [
            {"stage_id": "hash_stage", "residual_output": 0.04, "max_emitted_skew": 0.15, "target_lower_bound": 2.0},
            {
                "stage_id": "merge_stage",
                "activation_minimum": safe_trig["activation_minimum"],
                "max_accepted_skew": 0.25,
                "target_lower_bound": 2.5,
            },
        ],
        [("hash_stage", "merge_stage")],
        safety_minimum=1.0,
        safety_margin=0.5,
        fail_closed=True,
    )
    assert contract_res["passed"] is True


def test_v8_pipeline_throughput_benchmarks() -> None:
    # 1. 1,000-node multi-query DAG claiming with feasibility release
    scan_lane, hash_lane, merge_lane = _build_join_claimers()
    bench_nodes = [
        {
            "node_id": f"n_{i}",
            "kind": "table_scan" if i % 3 == 0 else "equi_join",
            "working_set_gb": 16.0 if i % 2 == 0 else 96.0,
            "query_id": f"q_{i // 10}",
        }
        for i in range(1000)
    ]
    bench_edges = [(f"n_{i}", f"n_{i + 1}") for i in range(0, 999, 3)]
    t0 = time.perf_counter()
    dag_res = FeasibilityReleasingClaimDAG().claim_with_release(
        bench_nodes,
        [scan_lane, hash_lane, merge_lane],
        edges=bench_edges,
        batch_key="query_id",
    )
    claim_ms = (time.perf_counter() - t0) * 1000.0
    assert dag_res["conjunctive_batch_coverage"]["releasing_whole_batches_ok"] == 100
    assert claim_ms < 250.0

    # 2. 5,000-record zero-pinned interval audit + 140-element annular ray-escape orientation
    bench_intervals = [
        {"record_id": f"r_{i}", "lower_bound": -20.0, "upper_bound": -2.0}
        for i in range(5000)
    ]
    t1 = time.perf_counter()
    int_res = audit_zero_clamped_intervals(bench_intervals)
    interval_ms = (time.perf_counter() - t1) * 1000.0
    assert int_res["passed"] is True
    assert interval_ms < 150.0

    annular_132 = _build_annular_keyspace_elements(invert_directions=True, inner_subdivisions_per_side=32)
    t2 = time.perf_counter()
    orient_res = orient_vectors_by_enclosure(annular_132)
    orient_ms = (time.perf_counter() - t2) * 1000.0
    assert orient_res["flip_required"] is True
    assert orient_res["interior_enclosed_skipped"] == 128
    assert orient_ms < 250.0

    # 3. 10,000-entity namespace join audit + 500-stage handoff contract verification
    src_10k = list(range(1, 10001))
    tgt_500u = {f"u_{u}": [20000 + u * 4 + k for k in range(4)] for u in range(500)}
    t3 = time.perf_counter()
    ns_res = audit_entity_namespace_join(src_10k, tgt_500u)
    ns_ms = (time.perf_counter() - t3) * 1000.0
    assert ns_res["diagnosis"] == DIAGNOSIS_CLONED_GENERATION_SHIFT
    assert ns_ms < 200.0

    stages_500 = [
        {
            "stage_id": f"st_{i}",
            "residual_output": 0.5 / (1.0 + i * 0.01),
            "activation_minimum": 0.05 / (1.0 + i * 0.01),
            "max_emitted_skew": 0.20,
            "max_accepted_skew": 0.25,
            "target_lower_bound": 5.0,
        }
        for i in range(500)
    ]
    edges_499 = [(f"st_{i}", f"st_{i + 1}") for i in range(499)]
    t4 = time.perf_counter()
    hc_res = verify_stage_handoff_contracts(stages_500, edges_499, safety_minimum=2.0, safety_margin=0.5)
    hc_ms = (time.perf_counter() - t4) * 1000.0
    assert hc_res["passed"] is True
    assert hc_ms < 150.0
