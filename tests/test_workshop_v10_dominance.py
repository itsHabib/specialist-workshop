"""Tests for Specialist Workshop 10.0 Slice 1: Poset Dominance Quotient & < 15 KB Edge Compiler."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import shutil
import pytest

from tests.test_domain_neutrality import (
    REPO_ROOT,
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _compile_word_regex,
)
from workshop.dominance_quotient import (
    MAX_DOMINANCE_EDGE_BYTES,
    AxisDirection,
    CatalogCandidate,
    DominanceEnvelopeQuotient,
    MonotoneAxisSpec,
    MonotonicityAuditReport,
    MonotonicityViolation,
    QuotientEvaluationReport,
    compile_dominance_quotient_edge,
    evaluate_catalog_via_quotient,
    verify_dominance_quotient_parity,
    verify_poset_monotonicity,
)


def _make_vm_catalog_128() -> tuple[list[MonotoneAxisSpec], list[CatalogCandidate]]:
    """Build a 128-candidate cloud VM SKU catalog across 4 architecture/region partitions."""
    specs = [
        MonotoneAxisSpec("vcpu", AxisDirection.HIGHER_MORE_PERMISSIVE),
        MonotoneAxisSpec("memory_gb", AxisDirection.HIGHER_MORE_PERMISSIVE),
        MonotoneAxisSpec("p99_latency_ms", AxisDirection.LOWER_MORE_PERMISSIVE),
    ]
    partitions = ("us-east:x86", "us-east:arm64", "eu-west:x86", "eu-west:arm64")
    vcpus = (2.0, 4.0, 8.0, 16.0)
    mems = (8.0, 16.0, 32.0, 64.0)
    latencies = (12.0, 4.0)

    candidates: list[CatalogCandidate] = []
    idx = 0
    for p_idx, pkey in enumerate(partitions):
        for v in vcpus:
            for m in mems:
                for lat in latencies:
                    cost = round(0.05 * v + 0.01 * m + (1.2 if lat < 8.0 else 0.0) + 0.02 * p_idx, 4)
                    candidates.append(
                        CatalogCandidate(
                            candidate_id=f"sku_{idx:03d}",
                            equivalence_key=pkey,
                            axes={"vcpu": v, "memory_gb": m, "p99_latency_ms": lat},
                            cost=cost,
                        )
                    )
                    idx += 1
    assert len(candidates) == 128
    return specs, candidates


def _make_query_plan_catalog() -> tuple[list[MonotoneAxisSpec], list[CatalogCandidate]]:
    """Build a multi-axis database query plan catalog with mixed monotonicity directions."""
    specs = [
        MonotoneAxisSpec("memory_quota_mb", AxisDirection.HIGHER_MORE_PERMISSIVE),
        MonotoneAxisSpec("timeout_ms", AxisDirection.HIGHER_MORE_PERMISSIVE),
        MonotoneAxisSpec("scan_amplification", AxisDirection.LOWER_MORE_PERMISSIVE),
        MonotoneAxisSpec("lock_contention", AxisDirection.LOWER_MORE_PERMISSIVE),
    ]
    candidates: list[CatalogCandidate] = []
    idx = 0
    for engine in ("hash_join", "merge_join"):
        for mem in (256.0, 512.0, 1024.0):
            for tmo in (1000.0, 5000.0):
                for amp in (4.0, 2.0, 1.0):
                    for lock in (0.8, 0.2):
                        cost = round(0.002 * mem + 0.0005 * tmo + 1.5 / amp + (1.0 - lock), 4)
                        candidates.append(
                            CatalogCandidate(
                                candidate_id=f"plan_{engine}_{idx:03d}",
                                equivalence_key=engine,
                                axes={
                                    "memory_quota_mb": mem,
                                    "timeout_ms": tmo,
                                    "scan_amplification": amp,
                                    "lock_contention": lock,
                                },
                                cost=cost,
                            )
                        )
                        idx += 1
    return specs, candidates


def test_validation_and_dataclass_serialization() -> None:
    spec_hi = MonotoneAxisSpec("memory_gb", AxisDirection.HIGHER_MORE_PERMISSIVE, tolerance=1e-6)
    spec_lo = MonotoneAxisSpec("jitter_ms", "lower_more_permissive", tolerance=0.0)  # type: ignore[arg-type]
    assert spec_lo.direction is AxisDirection.LOWER_MORE_PERMISSIVE
    assert spec_hi.to_dict() == {
        "name": "memory_gb",
        "direction": "higher_more_permissive",
        "tolerance": 1e-6,
    }

    with pytest.raises(ValueError, match="non-empty string"):
        MonotoneAxisSpec("   ", AxisDirection.HIGHER_MORE_PERMISSIVE)
    with pytest.raises(ValueError, match="AxisDirection"):
        MonotoneAxisSpec("cpu", "sideways")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=">= 0"):
        MonotoneAxisSpec("cpu", AxisDirection.HIGHER_MORE_PERMISSIVE, tolerance=-0.1)
    with pytest.raises(ValueError, match="finite"):
        MonotoneAxisSpec("cpu", AxisDirection.HIGHER_MORE_PERMISSIVE, tolerance=math.inf)
    with pytest.raises(ValueError, match="finite number"):
        MonotoneAxisSpec("cpu", AxisDirection.HIGHER_MORE_PERMISSIVE, tolerance=True)  # type: ignore[arg-type]

    raw_axes = {"memory_gb": 16, "jitter_ms": 2.5}
    cand = CatalogCandidate("node_a", "region-1", raw_axes, cost=3.5)
    raw_axes["memory_gb"] = 999  # Mutating original dict must not mutate frozen candidate
    assert cand.axes["memory_gb"] == 16.0
    assert cand.to_dict()["cost"] == 3.5

    with pytest.raises(ValueError, match="candidate_id"):
        CatalogCandidate("", "r1", {"memory_gb": 8.0})
    with pytest.raises(ValueError, match="cost"):
        CatalogCandidate("n1", "r1", {"memory_gb": 8.0}, cost=-1.0)
    with pytest.raises(ValueError, match="finite"):
        CatalogCandidate("n1", "r1", {"memory_gb": math.nan})

    with pytest.raises(ValueError, match="axis_specs must be non-empty"):
        DominanceEnvelopeQuotient([], [cand])
    with pytest.raises(ValueError, match="duplicate axis_specs"):
        DominanceEnvelopeQuotient([spec_hi, spec_hi], [cand])
    with pytest.raises(ValueError, match="candidates must be non-empty"):
        DominanceEnvelopeQuotient([spec_hi], [])
    with pytest.raises(ValueError, match="duplicate candidate_id"):
        DominanceEnvelopeQuotient([spec_hi], [cand, cand])
    with pytest.raises(ValueError, match="missing declared axis"):
        DominanceEnvelopeQuotient(
            [spec_hi, MonotoneAxisSpec("bandwidth_gbps", AxisDirection.HIGHER_MORE_PERMISSIVE)],
            [cand],
        )

    q = DominanceEnvelopeQuotient([spec_hi, spec_lo], [cand])
    with pytest.raises(ValueError, match="unsupported edge target"):
        compile_dominance_quotient_edge(q, target="wasm")
    with pytest.raises(ValueError, match="function_name"):
        compile_dominance_quotient_edge(q, target="python", function_name="123-bad")
    with pytest.raises(ValueError, match="test_oracles must be non-empty"):
        verify_dominance_quotient_parity(q, [])


def test_equivalence_class_collapsing_and_cost_tiebreaking() -> None:
    specs = [
        MonotoneAxisSpec("bandwidth_gbps", AxisDirection.HIGHER_MORE_PERMISSIVE),
        MonotoneAxisSpec("hop_count", AxisDirection.LOWER_MORE_PERMISSIVE),
    ]
    # 50 candidates with identical (equivalence_key, axes) — including -0.0 vs +0.0 — collapse to 1 class.
    candidates = [
        CatalogCandidate(
            candidate_id=f"route_{i:02d}",
            equivalence_key="backbone-us",
            axes={"bandwidth_gbps": 40.0, "hop_count": -0.0 if i % 2 == 0 else 0.0},
            cost=10.0 if i not in (17, 33) else 2.5,
        )
        for i in range(50)
    ]

    quotient = DominanceEnvelopeQuotient(specs, candidates)
    assert quotient.equivalence_class_count == 1
    assert len(quotient.equivalence_class_of("route_00")) == 50
    assert quotient.upper_antichain_ids == ("route_00",)
    assert quotient.lower_antichain_ids == ("route_00",)

    calls: list[str] = []

    def always_ok(c: CatalogCandidate) -> bool:
        calls.append(c.candidate_id)
        return True

    report = quotient.evaluate(always_ok)
    assert isinstance(report, QuotientEvaluationReport)
    assert report.total_candidates == 50
    assert report.equivalence_classes == 1
    assert report.oracle_calls == 1
    assert report.brute_force_calls == 50
    assert report.speedup_ratio == 50.0
    assert calls == ["route_00"]
    assert len(report.feasible_ids) == 50
    assert report.infeasible_ids == ()
    # Minimum (cost, candidate_id): route_17 and route_33 tie at cost=2.5 -> route_17 wins!
    assert report.cheapest_feasible_id == "route_17"

    # All-infeasible case: still 1 oracle call, cheapest_feasible_id is None.
    infeas = evaluate_catalog_via_quotient(specs, candidates, lambda _c: False)
    assert infeas.oracle_calls == 1
    assert infeas.feasible_ids == ()
    assert len(infeas.infeasible_ids) == 50
    assert infeas.cheapest_feasible_id is None

    # JSON round-trip of report.to_dict()
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["cheapest_feasible_id"] == "route_17"
    assert payload["speedup_ratio"] == 50.0


def test_partition_isolation_dead_partition_pruning_and_live_certification() -> None:
    specs, candidates = _make_vm_catalog_128()
    quotient = DominanceEnvelopeQuotient(specs, candidates)

    # 4 partitions, each has unique top (16 vCPU, 64 GB, 4 ms) and unique bottom (2 vCPU, 8 GB, 12 ms).
    assert quotient.equivalence_class_count == 128
    assert len(quotient.upper_antichain_ids) == 4
    assert len(quotient.lower_antichain_ids) == 4

    # Cross-partition dominance is strictly forbidden even when all axes are higher.
    us_x86_top = next(
        c for c in candidates
        if c.equivalence_key == "us-east:x86"
        and c.axes == {"vcpu": 16.0, "memory_gb": 64.0, "p99_latency_ms": 4.0}
    )
    eu_arm_bot = next(
        c for c in candidates
        if c.equivalence_key == "eu-west:arm64"
        and c.axes == {"vcpu": 2.0, "memory_gb": 8.0, "p99_latency_ms": 12.0}
    )
    assert quotient.dominates(us_x86_top.candidate_id, eu_arm_bot.candidate_id) is False

    # Scenario 1: All 4 partitions infeasible -> pruned in 4 calls (32x speedup)!
    all_dead = quotient.evaluate(lambda _c: False)
    assert all_dead.oracle_calls == 4
    assert all_dead.speedup_ratio == 32.0
    assert all_dead.feasible_ids == ()

    # Scenario 2: All 4 partitions completely feasible -> 4 upper + 4 lower = 8 calls (16x speedup)!
    all_live = quotient.evaluate(lambda _c: True)
    assert all_live.oracle_calls == 8
    assert all_live.speedup_ratio == 16.0
    assert len(all_live.feasible_ids) == 128

    # Scenario 3: 3 partitions completely dead, 1 partition completely live -> 4 upper + 1 lower = 5 calls (25.6x)!
    one_partition_live = quotient.evaluate(lambda c: c.equivalence_key == "eu-west:arm64")
    assert one_partition_live.oracle_calls == 5
    assert one_partition_live.speedup_ratio == pytest.approx(128 / 5)
    assert len(one_partition_live.feasible_ids) == 32
    assert all(
        next(c for c in candidates if c.candidate_id == cid).equivalence_key == "eu-west:arm64"
        for cid in one_partition_live.feasible_ids
    )

    # Scenario 4: 3 partitions dead, 1 partition has a sharp multi-axis threshold.
    def selective_oracle(c: CatalogCandidate) -> bool:
        return (
            c.equivalence_key == "us-east:arm64"
            and c.axes["vcpu"] >= 8.0
            and c.axes["memory_gb"] >= 32.0
            and c.axes["p99_latency_ms"] <= 4.0
        )

    rep = quotient.evaluate(selective_oracle)
    expected = tuple(c.candidate_id for c in candidates if selective_oracle(c))
    assert rep.feasible_ids == expected
    assert rep.oracle_calls < 20
    assert rep.speedup_ratio > 6.0


def test_total_order_chain_optimal_log2_bisection() -> None:
    specs = [MonotoneAxisSpec("memory_gb", AxisDirection.HIGHER_MORE_PERMISSIVE)]
    candidates = [
        CatalogCandidate(f"tier_{i:03d}", "default", {"memory_gb": float(i + 1)}, cost=float(i + 1))
        for i in range(100)
    ]
    quotient = DominanceEnvelopeQuotient(specs, candidates)
    assert quotient.upper_antichain_ids == ("tier_099",)
    assert quotient.lower_antichain_ids == ("tier_000",)

    # Test EVERY possible threshold from 0 to 101 -> exact parity and <= 9 calls (2 + ceil(log2(98)) = 9)!
    for threshold in range(0, 102):
        seen: list[str] = []

        def oracle(c: CatalogCandidate, _t: int = threshold) -> bool:
            seen.append(c.candidate_id)
            return c.axes["memory_gb"] >= _t

        rep = quotient.evaluate(oracle)
        expected = tuple(c.candidate_id for c in candidates if c.axes["memory_gb"] >= threshold)
        assert rep.feasible_ids == expected
        assert len(seen) == len(set(seen)) == rep.oracle_calls
        assert rep.oracle_calls <= 9
        if expected:
            assert rep.cheapest_feasible_id == expected[0]
        else:
            assert rep.cheapest_feasible_id is None


def test_mixed_direction_query_plans_randomized_exact_parity() -> None:
    specs, candidates = _make_query_plan_catalog()
    quotient = DominanceEnvelopeQuotient(specs, candidates)
    rng = random.Random(20261213)

    oracles = []
    # Edge cases: always false, always true, engine-only
    oracles.append(lambda _c: False)
    oracles.append(lambda _c: True)
    oracles.append(lambda c: c.equivalence_key == "hash_join")
    oracles.append(lambda c: c.equivalence_key == "merge_join")

    # 60 diverse monotone threshold / linear / nonlinear resource-budget oracles
    for _ in range(60):
        allow_hash = rng.random() < 0.75
        allow_merge = rng.random() < 0.75
        req_mem = rng.choice([128.0, 256.0, 512.0, 768.0, 1024.0, 2048.0])
        req_tmo = rng.choice([500.0, 1000.0, 3000.0, 5000.0, 8000.0])
        max_amp = rng.choice([0.5, 1.0, 2.0, 3.0, 4.0, 6.0])
        max_lock = rng.choice([0.1, 0.2, 0.5, 0.8, 1.0])
        w_mem = rng.uniform(0.0, 0.01)
        w_tmo = rng.uniform(0.0, 0.001)
        w_amp = rng.uniform(0.0, 2.0)
        w_lock = rng.uniform(0.0, 5.0)
        budget = rng.uniform(-2.0, 12.0)

        def _make_oracle(
            ah=allow_hash,
            am=allow_merge,
            rm=req_mem,
            rt=req_tmo,
            ma=max_amp,
            ml=max_lock,
            wm=w_mem,
            wt=w_tmo,
            wa=w_amp,
            wl=w_lock,
            b=budget,
        ):
            def _fn(c: CatalogCandidate) -> bool:
                if c.equivalence_key == "hash_join" and not ah:
                    return False
                if c.equivalence_key == "merge_join" and not am:
                    return False
                ax = c.axes
                if ax["memory_quota_mb"] < rm or ax["timeout_ms"] < rt:
                    return False
                if ax["scan_amplification"] > ma or ax["lock_contention"] > ml:
                    return False
                score = (
                    wm * ax["memory_quota_mb"]
                    + wt * ax["timeout_ms"]
                    - wa * ax["scan_amplification"]
                    - wl * ax["lock_contention"]
                )
                return score >= b

            return _fn

        oracles.append(_make_oracle())

    total_bf = 0
    total_q = 0
    for idx, oracle in enumerate(oracles):
        bf_feasible = tuple(c.candidate_id for c in candidates if oracle(c))
        bf_infeasible = tuple(c.candidate_id for c in candidates if not oracle(c))
        rep = quotient.evaluate(oracle)
        assert rep.feasible_ids == bf_feasible, f"oracle[{idx}] feasible mismatch"
        assert rep.infeasible_ids == bf_infeasible, f"oracle[{idx}] infeasible mismatch"
        assert len(set(rep.queried_representative_ids)) == rep.oracle_calls
        total_bf += rep.brute_force_calls
        total_q += rep.oracle_calls

    assert total_bf / total_q >= 4.0


def test_axis_tolerance_handles_float_jitter_without_transitive_drift() -> None:
    specs = [
        MonotoneAxisSpec("memory_gb", AxisDirection.HIGHER_MORE_PERMISSIVE, tolerance=1e-6),
        MonotoneAxisSpec("vcpu", AxisDirection.HIGHER_MORE_PERMISSIVE, tolerance=0.0),
    ]
    cands = [
        CatalogCandidate("a_jitter", "p", {"memory_gb": 16.0 - 4e-7, "vcpu": 8.0}, cost=4.0),
        CatalogCandidate("b_exact", "p", {"memory_gb": 16.0, "vcpu": 4.0}, cost=2.0),
        CatalogCandidate("c_top_tie", "p", {"memory_gb": 16.0 + 4e-7, "vcpu": 8.0}, cost=3.0),
    ]
    q = DominanceEnvelopeQuotient(specs, cands)
    assert q.dominates("a_jitter", "b_exact") is True
    assert q.dominates("b_exact", "a_jitter") is False
    # Mutual tolerance tie between a_jitter and c_top_tie still yields non-empty valid antichains.
    assert len(q.upper_antichain_ids) == 1
    assert len(q.lower_antichain_ids) == 1

    # Verify positive tolerance does NOT chain across large gaps (10.0 -> 10.4 -> 10.8 with tol=0.5).
    chain_specs = [MonotoneAxisSpec("quota", AxisDirection.HIGHER_MORE_PERMISSIVE, tolerance=0.5)]
    chain_cands = [
        CatalogCandidate("q0", "p", {"quota": 10.0}),
        CatalogCandidate("q1", "p", {"quota": 10.4}),
        CatalogCandidate("q2", "p", {"quota": 10.8}),
    ]
    cq = DominanceEnvelopeQuotient(chain_specs, chain_cands)
    assert cq.dominates("q2", "q0") is True
    assert cq.dominates("q0", "q2") is False
    assert cq.upper_antichain_ids == ("q2",)
    assert cq.lower_antichain_ids == ("q0",)


def test_audit_monotonicity_clean_violations_same_class_and_partial_contexts() -> None:
    specs = [
        MonotoneAxisSpec("vcpu", AxisDirection.HIGHER_MORE_PERMISSIVE),
        MonotoneAxisSpec("p99_latency_ms", AxisDirection.LOWER_MORE_PERMISSIVE),
    ]
    candidates = [
        CatalogCandidate("small", "x86", {"vcpu": 2.0, "p99_latency_ms": 20.0}, cost=1.0),
        CatalogCandidate("mid_a", "x86", {"vcpu": 4.0, "p99_latency_ms": 10.0}, cost=2.0),
        CatalogCandidate("mid_b", "x86", {"vcpu": 4.0, "p99_latency_ms": 10.0}, cost=2.5),  # Same class as mid_a
        CatalogCandidate("fast_thin", "x86", {"vcpu": 2.0, "p99_latency_ms": 5.0}, cost=2.0),  # Incomparable to mid_*
        CatalogCandidate("large", "x86", {"vcpu": 8.0, "p99_latency_ms": 5.0}, cost=4.0),
        CatalogCandidate("arm_tiny", "arm64", {"vcpu": 1.0, "p99_latency_ms": 50.0}, cost=0.5),
    ]

    # 1. Clean monotone contexts (including incomparable pairs & different equivalence_key).
    clean_obs = {
        "ctx_clean_1": {
            "small": False,
            "mid_a": True,
            "mid_b": True,
            "fast_thin": False,
            "large": True,
            "arm_tiny": True,  # Separate equivalence_key -> never contradicts x86!
        },
        "ctx_partial": {
            "small": False,
            "large": True,
        },
    }
    clean_report = verify_poset_monotonicity(specs, candidates, clean_obs)
    assert isinstance(clean_report, MonotonicityAuditReport)
    assert clean_report.is_monotone is True
    assert clean_report.violation_count == 0
    assert clean_report.contexts_checked == 2
    # In ctx_clean_1 (x86):
    #   mid_a > small, mid_a == mid_b
    #   mid_b > small, mid_b == mid_a
    #   fast_thin > small
    #   large > small, mid_a, mid_b, fast_thin
    # Total ordered comparable pairs in ctx_clean_1 = 2 + 2 + 1 + 4 = 9; in ctx_partial = 1 -> total 10.
    assert clean_report.comparable_pairs_checked == 10

    # 2. Injected violations: large fails while mid_a succeeds, PLUS same-class aliasing (mid_b False, mid_a True).
    broken_obs = {
        "ctx_broken": {
            "small": False,
            "mid_a": True,
            "mid_b": False,
            "large": False,
        }
    }
    bad_report = verify_poset_monotonicity(specs, candidates, broken_obs)
    assert bad_report.is_monotone is False
    assert bad_report.violation_count == 2
    pairs = {(v.dominating_id, v.dominated_id) for v in bad_report.violations}
    assert pairs == {("large", "mid_a"), ("mid_b", "mid_a")}

    by_pair = {(v.dominating_id, v.dominated_id): v for v in bad_report.violations}
    v_large = by_pair[("large", "mid_a")]
    assert isinstance(v_large, MonotonicityViolation)
    assert v_large.context_id == "ctx_broken"
    assert v_large.equivalence_key == "x86"
    assert v_large.axis_deltas == {"vcpu": 4.0, "p99_latency_ms": -5.0}
    assert by_pair[("mid_b", "mid_a")].axis_deltas == {"vcpu": 0.0, "p99_latency_ms": 0.0}

    # Verify JSON serialization
    serialized = json.loads(json.dumps(bad_report.to_dict()))
    assert serialized["is_monotone"] is False
    assert serialized["violation_count"] == 2

    # 3. Empty observations -> monotone with 0 contexts.
    q = DominanceEnvelopeQuotient(specs, candidates)
    empty_rep = q.audit_monotonicity({})
    assert empty_rep.is_monotone is True
    assert empty_rep.contexts_checked == 0

    # 4. Unknown candidate_id or non-bool observation rejected fail-closed.
    with pytest.raises(ValueError, match="unknown candidate_id"):
        q.audit_monotonicity({"ctx": {"ghost_sku": True}})
    with pytest.raises(ValueError, match="must be bool"):
        q.audit_monotonicity({"ctx": {"small": 1}})  # type: ignore[dict-item]


def test_edge_compiler_128_candidate_budget_and_cross_language_parity() -> None:
    specs, candidates = _make_vm_catalog_128()
    quotient = DominanceEnvelopeQuotient(specs, candidates)

    test_oracles = [
        lambda _c: False,
        lambda _c: True,
        lambda c: c.equivalence_key == "us-east:x86",
        lambda c: c.equivalence_key == "us-east:x86" and c.axes["vcpu"] >= 8.0 and c.axes["memory_gb"] >= 32.0,
        lambda c: c.equivalence_key == "eu-west:arm64" and c.axes["vcpu"] >= 4.0 and c.axes["p99_latency_ms"] <= 4.0,
        lambda c: (
            c.equivalence_key in ("us-east:arm64", "eu-west:arm64")
            and c.axes["vcpu"] * c.axes["memory_gb"] >= 128.0
            and c.axes["p99_latency_ms"] <= 4.0
        ),
        lambda c: (
            c.equivalence_key == "eu-west:x86"
            and c.axes["vcpu"] >= 16.0
            and c.axes["memory_gb"] >= 64.0
            and c.axes["p99_latency_ms"] <= 4.0
        ),
        lambda c: c.axes["vcpu"] + 0.25 * c.axes["memory_gb"] - 0.5 * c.axes["p99_latency_ms"] >= 10.0,
    ]

    parity = verify_dominance_quotient_parity(
        quotient,
        test_oracles,
        max_bytes=MAX_DOMINANCE_EDGE_BYTES,
        function_name="screen_vm_catalog",
    )
    assert parity["parity_ok"] is True, f"Parity mismatches: {parity['mismatches']}"
    assert parity["mismatch_count"] == 0
    assert parity["oracles_tested"] == len(test_oracles)
    assert parity["byte_budget_ok"] is True
    assert parity["python_bytes"] < MAX_DOMINANCE_EDGE_BYTES
    assert parity["mjs_bytes"] < MAX_DOMINANCE_EDGE_BYTES
    assert parity["c99_bytes"] < MAX_DOMINANCE_EDGE_BYTES
    assert parity["speedup_ratio"] >= 5.0

    if shutil.which("node") is not None:
        assert parity["mjs_verified"] is True
    if shutil.which("clang") is not None or shutil.which("cc") is not None:
        assert parity["c99_verified"] is True

    # Also verify heavy equivalence-class collapsing across .py, .mjs, and C99 .h:
    # 120 network route candidates collapsing into 15 equivalence classes with cheaper non-representatives.
    route_specs = [
        MonotoneAxisSpec("bandwidth_gbps", AxisDirection.HIGHER_MORE_PERMISSIVE),
        MonotoneAxisSpec("jitter_ms", AxisDirection.LOWER_MORE_PERMISSIVE),
    ]
    route_cands: list[CatalogCandidate] = []
    rid = 0
    for bw in (10.0, 25.0, 50.0, 100.0, 200.0):
        for jit in (20.0, 8.0, 2.0):
            for replica in range(8):
                # Make later replicas strictly cheaper than representative replica 0 to verify cost lookup!
                cost = round(100.0 / (replica + 1) + 0.1 * bw + (5.0 if jit < 5.0 else 0.0), 4)
                route_cands.append(
                    CatalogCandidate(
                        candidate_id=f"rt_{rid:03d}",
                        equivalence_key="mesh-core",
                        axes={"bandwidth_gbps": bw, "jitter_ms": jit},
                        cost=cost,
                    )
                )
                rid += 1
    assert len(route_cands) == 120
    q_routes = DominanceEnvelopeQuotient(route_specs, route_cands)
    assert q_routes.equivalence_class_count == 15
    assert q_routes.evaluate(lambda _c: False).speedup_ratio == 120.0
    assert q_routes.evaluate(lambda _c: True).speedup_ratio == 60.0
    # Top-only oracle: feasible class is (200.0, 2.0), indices 112..119; replica 7 (rt_119) is cheapest!
    top_rep = q_routes.evaluate(
        lambda c: c.axes["bandwidth_gbps"] >= 200.0 and c.axes["jitter_ms"] <= 2.0
    )
    assert top_rep.cheapest_feasible_id == "rt_119"
    route_parity = verify_dominance_quotient_parity(
        q_routes,
        [
            lambda _c: False,
            lambda _c: True,
            lambda c: c.axes["bandwidth_gbps"] >= 50.0 and c.axes["jitter_ms"] <= 8.0,
            lambda c: c.axes["bandwidth_gbps"] >= 200.0 and c.axes["jitter_ms"] <= 2.0,
        ],
        max_bytes=MAX_DOMINANCE_EDGE_BYTES,
        function_name="screen_route_catalog",
    )
    assert route_parity["parity_ok"] is True, f"Route parity mismatches: {route_parity['mismatches']}"
    assert route_parity["speedup_ratio"] >= 20.0
    assert route_parity["python_bytes"] < MAX_DOMINANCE_EDGE_BYTES
    assert route_parity["mjs_bytes"] < MAX_DOMINANCE_EDGE_BYTES
    assert route_parity["c99_bytes"] < MAX_DOMINANCE_EDGE_BYTES


def test_edge_compiler_boundary_sizes_special_ids_and_non_monotone_detection() -> None:
    specs = [MonotoneAxisSpec("capacity", AxisDirection.HIGHER_MORE_PERMISSIVE)]

    # 1. Single-candidate catalog (M = 1) with special characters in candidate_id.
    single = DominanceEnvelopeQuotient(
        specs,
        [CatalogCandidate('edge:"node\\01"', "p0", {"capacity": 4.0}, cost=1.25)],
    )
    res_1 = verify_dominance_quotient_parity(single, [lambda _c: True, lambda _c: False])
    assert res_1["parity_ok"] is True

    # 2. Exact 64-class (1 word in C99) and 65-class (2 words in C99) bitset word boundaries,
    #    plus worst-case 128-element single-partition dense chain under < 15 KB budget!
    for size in (64, 65, 128):
        chain_cands = [
            CatalogCandidate(f"c{i:03d}", "chain", {"capacity": float(i)}, cost=float(i) * 0.5)
            for i in range(size)
        ]
        q_chain = DominanceEnvelopeQuotient(specs, chain_cands)
        oracles = [
            lambda _c: False,
            lambda _c: True,
            lambda c, _t=size // 3: c.axes["capacity"] >= _t,
            lambda c, _t=size - 1: c.axes["capacity"] >= _t,
        ]
        res = verify_dominance_quotient_parity(q_chain, oracles)
        assert res["parity_ok"] is True, f"size={size}: {res['mismatches']}"
        assert res["python_bytes"] < MAX_DOMINANCE_EDGE_BYTES
        assert res["mjs_bytes"] < MAX_DOMINANCE_EDGE_BYTES
        assert res["c99_bytes"] < MAX_DOMINANCE_EDGE_BYTES

    # 3. Deliberately non-monotone oracle is caught by verify_dominance_quotient_parity.
    small_chain = DominanceEnvelopeQuotient(
        specs,
        [CatalogCandidate(f"s{i}", "p", {"capacity": float(i)}) for i in range(8)],
    )
    # s7 (top) returns False -> quotient prunes s0..s7 as False, while non-monotone oracle returns True on s3!
    bad_parity = verify_dominance_quotient_parity(
        small_chain, [lambda c: c.candidate_id == "s3"]
    )
    assert bad_parity["parity_ok"] is False
    assert bad_parity["mismatch_count"] > 0


def test_v10_dominance_owned_files_and_compiled_outputs_strict_domain_neutrality() -> None:
    strict_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    offenses: list[str] = []

    owned_files = (
        "workshop/dominance_quotient.py",
        "tests/test_workshop_v10_dominance.py",
    )
    for rel_path in owned_files:
        full_path = Path(REPO_ROOT) / rel_path
        assert full_path.is_file(), f"missing owned file {rel_path}"
        text = full_path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = strict_pattern.search(line)
            if m:
                offenses.append(f"{rel_path}:{lineno}: matched {m.group(0)!r}")

    specs, candidates = _make_vm_catalog_128()
    quotient = DominanceEnvelopeQuotient(specs, candidates)
    for target in ("python", "mjs", "c99"):
        src = compile_dominance_quotient_edge(quotient, target=target)
        assert len(src.encode("utf-8")) < MAX_DOMINANCE_EDGE_BYTES
        for lineno, line in enumerate(src.splitlines(), start=1):
            m = strict_pattern.search(line)
            if m:
                offenses.append(f"compiled[{target}]:{lineno}: matched {m.group(0)!r}")

    assert not offenses, "Strict domain-neutrality boundary violated:\n" + "\n".join(offenses)
