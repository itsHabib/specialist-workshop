"""Unified integration, C99/JS parity, and SHA-256 determinism tests for Specialist Workshop 5.0."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import workshop
from workshop import (
    AsymmetricBinaryGateCascade,
    CandidateProfile,
    CascadePreflightAuditor,
    ColumnMajorHistGBDT,
    CorroboratedAbortPolicy,
    CoupledRepairValidator,
    ExecutionFidelityClassifier,
    FrictionDominanceGuard,
    PreflightRefusalError,
    RegimePolicy,
    RiskAndFrictionUnitSizer,
    ScopedChainRanker,
    TransientObservationGuard,
    audit_objective_scope_leakage,
    audit_vacuous_pass,
    deterministic_group_folds,
    verify_binary_gate_parity,
    verify_hist_gbdt_parity,
    verify_transient_guard_parity,
)
from workshop.cascade import DeclarativeRule


REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_VECTORS_PATH = REPO_ROOT / "examples" / "fast-hist-gbdt-golden-vectors.json"


def test_workshop_v5_public_exports_complete():
    v5_symbols = {
        "AsymmetricBinaryGateCascade",
        "CandidateProfile",
        "ColumnMajorHistGBDT",
        "CorroboratedAbortPolicy",
        "CoupledRepairValidator",
        "ExecutionFidelityClassifier",
        "FrictionDominanceGuard",
        "RegimePolicy",
        "RiskAndFrictionUnitSizer",
        "ScopedChainRanker",
        "TransientObservationGuard",
        "audit_objective_scope_leakage",
        "audit_vacuous_pass",
        "compile_binary_gate_edge",
        "compile_hist_gbdt_edge",
        "compile_transient_guard_edge",
        "deterministic_group_folds",
        "verify_binary_gate_parity",
        "verify_hist_gbdt_parity",
        "verify_transient_guard_parity",
    }
    assert v5_symbols.issubset(set(workshop.__all__))
    for name in v5_symbols:
        assert getattr(workshop, name) is not None


def test_end_to_end_v5_cloud_scheduler_pipeline_and_cross_language_parity():
    # 1. SHA-256 deterministic group folds immune to PYTHONHASHSEED
    groups = [f"cluster_{i:02d}" for i in range(24)]
    folds_local = deterministic_group_folds(groups, n_folds=5, salt="workshop-v5")

    code = (
        "import json; "
        "from workshop.fast_hist_gbdt import deterministic_group_folds; "
        f"print(json.dumps(deterministic_group_folds({groups!r}, n_folds=5, salt='workshop-v5')))"
    )
    for seed_val in ("11", "987654321"):
        env = dict(os.environ, PYTHONHASHSEED=seed_val, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(proc.stdout) == folds_local

    assert GOLDEN_VECTORS_PATH.is_file()
    golden = json.loads(GOLDEN_VECTORS_PATH.read_text(encoding="utf-8"))
    for vec in golden["sha256_group_folds"]:
        got = deterministic_group_folds([vec["group_id"]], n_folds=vec["n_folds"], salt=vec["salt"])[0]
        assert got == vec["expected_fold"]

    # 2. Stage-scoped objective check + Pareto chain ranker + friction/tail unit sizer
    auditor = CascadePreflightAuditor()
    bad_scope_records = [
        {
            "case_id": "c-0",
            "group_id": "g-0",
            "job_id": "j-0",
            "current_stage": "l1_compaction",
            "candidates": ["FAST_SCAN", "DEEP_SCAN"],
            "target": "FAST_SCAN",
            "state": {"queue_depth": 14},
            "candidate_features": {
                "FAST_SCAN": {"cost_ms": 2.0, "coverage": 0.9},
                "DEEP_SCAN": {"cost_ms": 9.0, "coverage": 1.0},
            },
            "objective_nodes": [
                {"node_id": "shard_0", "node_owner_stage": "l1_compaction"},
                {"node_id": "shard_9", "node_owner_stage": "l2_index_rebuild"},
            ],
        }
    ]
    with pytest.raises(PreflightRefusalError) as exc:
        auditor.audit(bad_scope_records, config={"decision_unit": "job"})
    assert any(v.code == "UNSCOPED_STAGE_OBJECTIVE" for v in exc.value.violations)

    chain_ranker = ScopedChainRanker(max_steps=2)
    chain_out = chain_ranker.rank(
        workload_nodes=[
            {"node_id": "s1", "node_owner_stage": "l1_compaction", "work_units": 400.0, "required_granularity": 8.0},
            {"node_id": "s2", "node_owner_stage": "l1_compaction", "work_units": 30.0, "required_granularity": 2.0},
            {"node_id": "foreign_s3", "node_owner_stage": "l2_index_rebuild", "work_units": 50000.0, "required_granularity": 0.5},
        ],
        current_stage="l1_compaction",
        candidate_profiles=[
            CandidateProfile("bulk_tier", granularity_floor=6.0, throughput_rate=100.0),
            CandidateProfile("fine_tier", granularity_floor=1.0, throughput_rate=15.0),
        ],
        downstream_capacity=0.0,
        switch_cost=1.5,
    )
    assert chain_out["status"] == "ok"
    assert chain_out["out_of_scope_ignored_count"] == 1
    assert chain_out["best_chain"]["profile_chain"] == ["bulk_tier", "fine_tier"]

    sizer = RiskAndFrictionUnitSizer(max_units=20, unit_cost_floor=2.5, max_overhead_ratio=0.25)
    # High-friction micro-task gets rejected cleanly instead of exploding to 500 units
    rejected = sizer.size(
        budget=100.0,
        unit_cost=0.20,
        risk_cap=50.0,
        worst_case_unit_loss=4.0,
        expected_unit_gain=1.0,
        round_trip_overhead=0.45,
    )
    assert rejected["rejected"] is True
    assert rejected["units"] == 0
    assert rejected["binding_constraint"] == "friction_dominance_guard"

    bounded = sizer.size(
        budget=100.0,
        unit_cost=0.20,
        risk_cap=18.0,
        worst_case_unit_loss=4.0,
        expected_unit_gain=5.0,
        round_trip_overhead=0.50,
    )
    # Naive 100 / 0.20 = 500 units; risk_cap 18 / 4 = 4 units!
    assert bounded["rejected"] is False
    assert bounded["units"] == 4
    assert bounded["binding_constraint"] == "tail_risk_cap"

    # 3. Transient observation guard + C99/JS/Py parity
    abort_policy = CorroboratedAbortPolicy(
        guard=TransientObservationGuard(warmup_steps=2, warmup_seconds=5.0, max_relative_interval_width=0.20),
        required_k=2,
        window_m=4,
        require_primary_corroboration=True,
    )
    telemetry_stream = [
        # Step 0: warmup spike -> HOLD
        {"step_index": 0, "elapsed_seconds": 1.0, "lower_bound": 95.0, "upper_bound": 100.0, "degradation_signal": True, "primary_driver_corroborated": True},
        # Step 2: wide-interval sensor noise ((140-80)/110 = 0.545 > 0.20) -> UNRELIABLE_OBSERVATION
        {"step_index": 2, "elapsed_seconds": 6.0, "lower_bound": 80.0, "upper_bound": 140.0, "degradation_signal": True, "primary_driver_corroborated": True},
        # Step 3: uncorroborated degradation -> CONTINUE
        {"step_index": 3, "elapsed_seconds": 8.0, "lower_bound": 98.0, "upper_bound": 102.0, "degradation_signal": True, "primary_driver_corroborated": False},
        # Steps 4 & 5: two corroborated reliable degradations -> ABORT on step 5
        {"step_index": 4, "elapsed_seconds": 10.0, "lower_bound": 98.0, "upper_bound": 102.0, "degradation_signal": True, "primary_driver_corroborated": True},
        {"step_index": 5, "elapsed_seconds": 12.0, "lower_bound": 99.0, "upper_bound": 101.0, "degradation_signal": True, "primary_driver_corroborated": True},
    ]
    tg_parity = verify_transient_guard_parity(abort_policy, telemetry_stream)
    assert tg_parity["parity_ok"] is True

    # 4. Execution fidelity classifier, vacuous-pass check & coupled repair validator
    vac = audit_vacuous_pass({"passed": True, "target_nodes_total": 10, "target_nodes_affected": 0, "effect_coverage": 0.0})
    assert vac["passed"] is False
    assert vac["code"] == "VACUOUS_PASS_ZERO_EFFECT"

    fidelity = ExecutionFidelityClassifier()
    classified = fidelity.classify_batch(
        [
            {"case_id": "e1", "stage": "index_sync", "pre_stage_remaining_work": 0.0, "planned_choice": "A", "applied_choice": "A"},
            {"case_id": "e2", "stage": "index_sync", "pre_stage_remaining_work": 10.0, "planned_choice": "A", "applied_choice": "B", "host_apply_error": "ERR_SERIALIZE_TRUNC"},
            {"case_id": "e3", "stage": "index_sync", "pre_stage_remaining_work": 10.0, "planned_choice": "A", "applied_choice": "A", "verified_target_choice": "B", "effect_coverage": 1.0},
        ]
    )
    assert [c["category"] for c in classified] == [
        "UPSTREAM_ALREADY_SATISFIED",
        "HOST_APPLY_DEFECT",
        "MODEL_RANKING_MISS",
    ]
    assert [c["train_eligible"] for c in classified] == [False, False, True]

    repair_val = CoupledRepairValidator({"worker_tier": ["chunk_kb", "timeout_ms"]})
    stale = repair_val.validate(
        {"worker_tier": "large", "chunk_kb": 512, "timeout_ms": 1000},
        {"worker_tier": "micro", "chunk_kb": 512, "timeout_ms": 2500},
    )
    assert stale["valid"] is False
    assert stale["code"] == "STALE_COUPLED_PARAMETER"
    assert stale["stale_dependents"] == ["chunk_kb"]

    # 5. AsymmetricBinaryGateCascade & ColumnMajorHistGBDT + C99/JS/Py parity
    rng = np.random.default_rng(505)
    rows = []
    X_list = []
    y_list = []
    for i in range(160):
        loc = float(rng.uniform(0.0, 120.0))
        churn = float(rng.uniform(0.0, 1.0))
        critical = bool(i % 19 == 0)
        y = 1 if (critical or (loc > 55.0 and churn > 0.45)) else 0
        rows.append(
            {
                "group_id": f"grp_{i % 16}",
                "state": {"loc": loc, "churn": churn, "critical": critical},
                "target": bool(y),
            }
        )
        X_list.append([loc, churn, 1.0 if critical else 0.0])
        y_list.append(y)

    gate = AsymmetricBinaryGateCascade(
        must_include_rules=[
            DeclarativeRule(
                name="critical_flag",
                forbid_actions=["skip"],
                all_of=[{"field": "critical", "op": "==", "value": True}],
            )
        ]
    ).fit(rows[:120])

    low_risk_state = {"loc": 4.0, "churn": 0.05, "critical": False}
    fast_dec = gate.decide(low_risk_state, regime="fast_internal")
    ha_dec = gate.decide(low_risk_state, regime="high_assurance")
    assert fast_dec["action"] == "auto_skip"
    assert ha_dec["action"] == "flagged_review"
    assert ha_dec["omission_blocked"] is True

    bg_parity = verify_binary_gate_parity(
        gate,
        [(r["state"], "fast_internal") for r in rows[120:140]]
        + [(r["state"], "high_assurance") for r in rows[120:140]],
    )
    assert bg_parity["parity_ok"] is True

    X_arr = np.asarray(X_list, dtype=np.float64)
    y_arr = np.asarray(y_list, dtype=np.float64)
    hist_gbdt = ColumnMajorHistGBDT(
        loss="binary_logloss",
        n_estimators=12,
        max_depth=3,
        max_bins=32,
        learning_rate=0.25,
        feature_names=["loc", "churn", "critical"],
    ).fit(X_arr[:120], y_arr[:120])
    assert hist_gbdt.stats_["rows_saved_by_subtraction"] > 0

    hg_parity = verify_hist_gbdt_parity(
        hist_gbdt,
        [{"loc": float(x[0]), "churn": float(x[1]), "critical": float(x[2])} for x in X_arr[120:150]],
    )
    assert hg_parity["parity_ok"] is True
