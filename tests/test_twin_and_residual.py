"""Tests for T0.5 TwinRevisionMemory, dual LOFO/stream evaluator, and ResidualDeltaRanker."""

import math

import pytest

from workshop.residual_ranker import (
    ResidualDeltaRanker,
    compute_inter_reviewer_agreement_ceiling,
    effective_structural_floor,
    score_resource_equivalence,
)
from workshop.twin_memory import (
    TwinRevisionMemory,
    bootstrap_family_ci,
    evaluate_dual_benchmarks,
)


def test_twin_memory_causal_timestamp_normalization_and_matches():
    mem = TwinRevisionMemory(min_family_similarity=0.92, min_purity=0.90, k_neighbors=3, max_twin_distance=0.50)
    mem.add(
        {
            "episode_id": "ep-past",
            "family_id": "FAM-1",
            "part_signature": "JOIN_STRATEGY",
            "captured_at": 100.0,
            "verified_choice": "STRAT_A",
            "state": {"max_memory_mb": 30.0, "embed_x": 0.5, "embed_y": 0.0, "embed_z": 0.866},
        }
    )
    mem.add(
        {
            "episode_id": "ep-future",
            "family_id": "FAM-2",
            "part_signature": "JOIN_STRATEGY",
            "captured_at": 200.0,
            "verified_choice": "STRAT_FUTURE",
            "state": {"max_memory_mb": 15.0, "embed_x": 1.0, "embed_y": 0.0, "embed_z": 0.0},
        }
    )

    # Exact family prior revision match (150.0 > 100.0)
    hit = mem.lookup(
        {"max_memory_mb": 30.5, "embed_x": 0.5, "embed_y": 0.0, "embed_z": 0.866},
        ["STRAT_A", "STRAT_B"],
        family_id="FAM-1",
        query_ts=150.0,
        part_signature="JOIN_STRATEGY",
    )
    assert hit["abstained"] is False
    assert hit["action"] == "STRAT_A"
    assert hit["match_kind"] == "exact_family_revision"

    # Orthogonal embedding [0, 0, 1] vs [1, 0, 0] must NOT match even at large max_memory_mb = 30.0
    ortho_miss = mem.lookup(
        {"max_memory_mb": 15.0, "embed_x": 0.0, "embed_y": 0.0, "embed_z": 1.0},
        ["STRAT_FUTURE", "STRAT_B"],
        family_id="FAM-NEW",
        query_ts=250.0,
        part_signature="JOIN_STRATEGY",
    )
    assert ortho_miss["abstained"] is True

    # Mismatched part_signature must abstain
    sig_miss = mem.lookup(
        {"max_memory_mb": 30.2, "embed_x": 0.5, "embed_y": 0.0, "embed_z": 0.866},
        ["STRAT_A", "STRAT_B"],
        family_id="FAM-1",
        query_ts=150.0,
        part_signature="CACHE_POLICY",
    )
    assert sig_miss["abstained"] is True

    # Querying at ts=100.0 cannot see ep-past (captured_at=100.0, strictly < required)
    blocked_same_ts = mem.lookup(
        {"max_memory_mb": 30.5, "embed_x": 0.5, "embed_y": 0.0, "embed_z": 0.866},
        ["STRAT_A", "STRAT_B"],
        family_id="FAM-1",
        query_ts=100.0,
        part_signature="JOIN_STRATEGY",
    )
    assert blocked_same_ts["abstained"] is True

    # Querying FAM-2 at ts=150.0 must NOT see ep-future at ts=200.0
    blocked_future = mem.lookup(
        {"max_memory_mb": 15.0, "embed_x": 1.0, "embed_y": 0.0, "embed_z": 0.0},
        ["STRAT_FUTURE", "STRAT_B"],
        family_id="FAM-2",
        query_ts=150.0,
        part_signature="JOIN_STRATEGY",
    )
    assert blocked_future["abstained"] is True

    # Cross-family nearest-twin k-NN match for a new family
    knn_hit = mem.lookup(
        {"max_memory_mb": 30.2, "embed_x": 0.5, "embed_y": 0.0, "embed_z": 0.866},
        ["STRAT_A", "STRAT_B"],
        family_id="FAM-NEW",
        query_ts=150.0,
        part_signature="JOIN_STRATEGY",
    )
    assert knn_hit["abstained"] is False
    assert knn_hit["action"] == "STRAT_A"
    assert knn_hit["match_kind"] == "nearest_twin_knn"

    restored = TwinRevisionMemory.from_dict(mem.to_dict())
    assert len(restored.episodes) == 2


def test_dual_benchmarks_and_bootstrap_ci():
    records = []
    choices = ["ST_0", "ST_1", "ST_2", "ST_0", "ST_1", "ST_2"]
    for rev in (1, 2, 3):
        for fam_idx in range(6):
            records.append(
                {
                    "case_id": f"F{fam_idx}-R{rev}",
                    "family_id": f"F{fam_idx}",
                    "captured_at": float(rev * 10 + fam_idx),
                    "state": {
                        "embed_x": round(math.cos(fam_idx * 1.05), 4),
                        "embed_y": round(math.sin(fam_idx * 1.05), 4),
                        "required_memory_mb": 12.0 + rev,
                    },
                    "candidates": ["ST_0", "ST_1", "ST_2"],
                    "target": choices[fam_idx],
                }
            )

    def build_policy(train_rows, twin_mem):
        def decide(rec):
            hit = twin_mem.lookup(
                rec["state"],
                rec["candidates"],
                family_id=rec["family_id"],
                query_ts=rec["captured_at"],
            )
            if not hit["abstained"]:
                return {"action": hit["action"], "used_twin_memory": True}
            return {"action": "ST_0", "used_twin_memory": False}

        return decide

    report = evaluate_dual_benchmarks(records, build_policy, seed=29, n_resamples=2000)
    assert report["unseen_family_lofo"]["accuracy"] == pytest.approx(2.0 / 6.0)
    assert report["chronological_stream_with_twin_memory"]["accuracy"] > report["unseen_family_lofo"]["accuracy"]
    assert report["twin_memory_lift"] > 0.3
    assert report["chronological_stream_with_twin_memory"]["bootstrap_ci"]["n_resamples"] == 2000

    ci = bootstrap_family_ci([0.5, 0.75, 1.0, 0.75], n_resamples=2000, seed=29)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]


def test_residual_delta_ranker_jitter_filter_and_equivalence_band():
    # Transient 0.3 jitter spike must be filtered out leaving 4.0 structural floor
    assert effective_structural_floor([0.3, 4.0]) == pytest.approx(4.0)
    assert effective_structural_floor([0.2, 0.45]) is None

    primary = {"id": "POOL_T16_M30", "worker_threads": 16.0, "memory_quota_mb": 30.0, "skew_overhead": 0.5}
    catalog = [
        primary,
        {"id": "POOL_T16_M50", "worker_threads": 16.0, "memory_quota_mb": 50.0, "skew_overhead": 0.5},
        {"id": "POOL_T6_M28", "worker_threads": 6.0, "memory_quota_mb": 28.0, "skew_overhead": 0.2},
        {"id": "POOL_T5_M36", "worker_threads": 5.0, "memory_quota_mb": 36.0, "skew_overhead": 0.1},
        {"id": "POOL_T3_M40", "worker_threads": 3.0, "memory_quota_mb": 40.0, "skew_overhead": 0.1},
        {"id": "POOL_T24_M40", "worker_threads": 24.0, "memory_quota_mb": 40.0, "skew_overhead": 0.5},
    ]

    train_samples = [
        {"primary_resource": primary, "workload_profile": {"required_memory_mb": 14.0, "skew_jitter_samples": [0.3, 9.0]}, "delta_class": "KEEP_DEFAULT"},
        {"primary_resource": primary, "workload_profile": {"required_memory_mb": 16.0, "skew_jitter_samples": [0.3, 10.0]}, "delta_class": "KEEP_DEFAULT"},
        {"primary_resource": primary, "workload_profile": {"required_memory_mb": 15.0, "skew_jitter_samples": [0.3, 3.5]}, "delta_class": "STEP_DOWN_CONCURRENCY"},
        {"primary_resource": primary, "workload_profile": {"required_memory_mb": 18.0, "skew_jitter_samples": [0.3, 2.5]}, "delta_class": "STEP_DOWN_CONCURRENCY"},
        {"primary_resource": primary, "workload_profile": {"required_memory_mb": 38.0, "skew_jitter_samples": [9.0]}, "delta_class": "EXPAND_MEMORY_QUOTA"},
        {"primary_resource": primary, "workload_profile": {"required_memory_mb": 42.0, "skew_jitter_samples": [10.0]}, "delta_class": "EXPAND_MEMORY_QUOTA"},
    ]
    ranker = ResidualDeltaRanker().fit(train_samples)

    # Transient 0.3 jitter alongside 9.5 structural floor must KEEP_DEFAULT
    jitter_case = {"primary_resource": primary, "workload_profile": {"required_memory_mb": 15.0, "skew_jitter_samples": [0.3, 9.5]}}
    pred_keep = ranker.predict_delta(jitter_case)
    assert pred_keep["delta_class"] == "KEEP_DEFAULT"

    # Tight 3.0 structural skew floor must STEP_DOWN_CONCURRENCY -> POOL_T6_M28
    tight_profile = {"required_memory_mb": 15.0, "skew_jitter_samples": [0.3, 3.0]}
    pred_step = ranker.predict_delta({"primary_resource": primary, "workload_profile": tight_profile})
    assert pred_step["delta_class"] == "STEP_DOWN_CONCURRENCY"
    resolved_step = ranker.resolve_catalog_candidate(pred_step["delta_class"], primary, catalog, tight_profile)
    assert resolved_step["candidate_id"] == "POOL_T6_M28"
    assert resolved_step["verified"] is True

    # High 39.0 MB memory workload must EXPAND_MEMORY_QUOTA -> POOL_T16_M50
    heavy_profile = {"required_memory_mb": 39.0, "skew_jitter_samples": [9.0]}
    pred_exp = ranker.predict_delta({"primary_resource": primary, "workload_profile": heavy_profile})
    assert pred_exp["delta_class"] == "EXPAND_MEMORY_QUOTA"
    resolved_ext = ranker.resolve_catalog_candidate(pred_exp["delta_class"], primary, catalog, heavy_profile)
    assert resolved_ext["candidate_id"] == "POOL_T16_M50"

    # Compatible band (6 threads vs 5 threads, ratio = 1.20) passes resource equivalence
    eq = score_resource_equivalence(
        catalog[2],
        catalog[3],
        {"required_memory_mb": 15.0, "skew_jitter_samples": [0.3, 3.5]},
    )
    assert eq["exact_id_match"] is False
    assert eq["resource_equivalence_match"] is True
    assert eq["allocation_band_ok"] is True

    # Tiny 3-thread finisher vs 24-thread primary allocation must NEVER score equivalent
    band_mismatch = score_resource_equivalence(
        catalog[4],  # 3 threads
        catalog[5],  # 24 threads
        {"required_memory_mb": 15.0, "skew_jitter_samples": [14.0]},
    )
    assert band_mismatch["predicted_valid"] is True
    assert band_mismatch["shipped_valid"] is True
    assert band_mismatch["allocation_band_ok"] is False
    assert band_mismatch["resource_equivalence_match"] is False

    twin_recs = [
        {"role": "CACHE_POLICY", "workload_profile": {"required_memory_mb": 15.0, "skew_jitter_samples": [0.3, 3.5]}, "shipped_resource": catalog[2]},
        {"role": "CACHE_POLICY", "workload_profile": {"required_memory_mb": 15.0, "skew_jitter_samples": [0.3, 3.5]}, "shipped_resource": catalog[3]},
    ]
    ceil = compute_inter_reviewer_agreement_ceiling(twin_recs)
    assert ceil["exact_id_agreement_ceiling"] == 0.0
    assert ceil["resource_equivalence_ceiling"] == 1.0
