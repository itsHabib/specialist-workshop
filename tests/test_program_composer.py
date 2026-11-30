"""End-to-end out-of-sample tests for FullProgramComposer, PrecedenceDAGGuard, Top2BatchVerifier, and ProgramEditScorer."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from workshop.preflight import CascadePreflightAuditor
from workshop.program_composer import (
    FullProgramComposer,
    PrecedenceDAGGuard,
    ProgramEditScorer,
    StageGroup,
    Top2BatchVerifier,
    evaluate_oracle_vs_free_running_lofo,
    run_demo,
    workloads_to_preflight_records,
)

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "examples" / "multi-stage-query-pipeline.json"


def _load_workloads() -> list[dict]:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return payload["workloads"]


def test_query_pipeline_fixture_preflight_zero_source_leakage():
    workloads = _load_workloads()
    assert len(workloads) == 24
    records = workloads_to_preflight_records(workloads)
    summary = CascadePreflightAuditor().audit(
        records,
        config={"decision_unit": "job", "collapse_equivalences": True},
        bare_pipeline=True,
    )
    assert summary["passed"] is True
    assert summary["max_guard_false_veto_rate"] == 0.0


def test_hash_local_scope_lock_upstream_guard_and_dag_zero_violations():
    workloads = _load_workloads()
    families = sorted({w["family_id"] for w in workloads})
    scorer = ProgramEditScorer()
    dag = PrecedenceDAGGuard()

    hash_local_correct = 0
    hash_local_total = 0

    for fam in families:
        train = [w for w in workloads if w["family_id"] != fam]
        test = [w for w in workloads if w["family_id"] == fam]
        composer = FullProgramComposer().fit(train)

        for wl in test:
            synth = composer.compose_pipeline(wl, chain_mode="free_running")
            assert synth["dag_verification"]["must_precede_violations"] == 0

            sc = scorer.score_pipeline(synth, wl)
            assert sc["must_precede_violations"] == 0
            assert sc["verifier_pass_rate"] == pytest.approx(1.0)

            ship_by_role = {s["role"]: s for s in wl["shipped_stages"]}
            for st in synth["stages"]:
                if st["strategy_tier"] == "T0_HASH_LOCAL_LOCK":
                    hash_local_total += 1
                    if st["strategy_id"] == ship_by_role[st["role"]]["strategy_id"]:
                        hash_local_correct += 1

                # Upstream-Confidence Guard: contended JOIN_STRATEGY must NOT blindly inherit HASH_LOCAL
                if st["role"] == "JOIN_STRATEGY" and wl["family_id"] in (
                    "SVC-A", "SVC-B", "SVC-C", "SVC-D", "SVC-E", "SVC-F", "SVC-H"
                ):
                    assert st["strategy_id"] != "HASH_LOCAL"
                    assert st["strategy_tier"] != "T0_UPSTREAM_INHERIT"

    assert hash_local_total > 0
    assert hash_local_correct == hash_local_total

    inverted = [
        {"stage_id": "result_materialize_1", "role": "RESULT_MATERIALIZE", "node_ids": ["n2"]},
        {"stage_id": "partition_prune_1", "role": "PARTITION_PRUNE", "node_ids": ["n1"]},
    ]
    bad_ver = dag.verify_sequence(inverted)
    assert bad_ver["passed"] is False
    assert bad_ver["must_precede_violations"] >= 1


def test_top2_batch_verifier_contention_rescue_and_equivalent_tie():
    verifier = Top2BatchVerifier(uncertainty_margin=0.25)

    # Case 1: Top-1 strategy is contended while Top-2 passes -> AUTO_RESCUED_VIOLATION + RepairPair
    cand_feats = {
        "HASH_LOCAL": {"uncontended_share": 1.0, "contention_count": 1, "skew_score": 0.0},
        "BROADCAST_READ": {"uncontended_share": 1.0, "contention_count": 0, "skew_score": 90.0},
    }
    rescue = verifier.resolve_strategy(
        ["HASH_LOCAL", "BROADCAST_READ"],
        cand_feats,
        margin=0.10,
        case_id="case-con",
        group_id="fam-con",
        state={"required_memory_mb": 12.0},
    )
    assert rescue["status"] == "AUTO_RESCUED_VIOLATION"
    assert rescue["chosen"] == "BROADCAST_READ"
    assert rescue["verified"] is True
    assert rescue["repair_pair"] is not None
    assert rescue["repair_pair"].failed_action == "HASH_LOCAL"
    assert rescue["repair_pair"].repair_action == "BROADCAST_READ"
    assert rescue["repair_pair"].violation_code == "ERR_STRATEGY_CONTENTION"

    # Case 2: Both Top-1 and Top-2 pass verification with tight margin -> TRUE_EQUIVALENT_TIE + Top2OperatorCard
    tie_feats = {
        "BROADCAST_READ": {"uncontended_share": 1.0, "contention_count": 0, "skew_score": 90.0},
        "PLAN_HYBRID": {"uncontended_share": 1.0, "contention_count": 0, "skew_score": 75.0},
    }
    tie = verifier.resolve_strategy(
        ["PLAN_HYBRID", "BROADCAST_READ"],
        tie_feats,
        margin=0.08,
        case_id="case-tie",
        group_id="fam-tie",
        state={"required_memory_mb": 12.0},
    )
    assert tie["status"] == "TRUE_EQUIVALENT_TIE"
    assert tie["top2_card"] is not None
    assert tie["top2_card"]["candidates"] == ["PLAN_HYBRID", "BROADCAST_READ"]

    # Case 3: Resource rescue when Top-1 has insufficient memory quota
    grp = StageGroup(
        stage_id="cache_policy_1",
        role="CACHE_POLICY",
        node_ids=["n1"],
        nodes=[],
        representative_embedding=[0.0, 0.0, 1.0],
        max_memory_mb=28.0,
        fanout_factor=28.0,
        min_structural_floor=3.5,
        all_jitter_samples=[0.3, 3.5],
        contended_strategies=[],
        shared_cache_refs=[],
    )
    res_rescue = verifier.resolve_resource(
        [
            {"id": "POOL_T6_M20", "worker_threads": 6.0, "memory_quota_mb": 20.0, "skew_overhead": 0.2},
            {"id": "POOL_T6_M35", "worker_threads": 6.0, "memory_quota_mb": 35.0, "skew_overhead": 0.2},
        ],
        grp,
        margin=0.10,
        case_id="case-res",
        group_id="fam-res",
        state={"required_memory_mb": 28.0},
    )
    assert res_rescue["status"] == "AUTO_RESCUED_VIOLATION"
    assert res_rescue["chosen"]["id"] == "POOL_T6_M35"
    assert res_rescue["repair_pair"].violation_code == "ERR_INSUFFICIENT_MEMORY"


def test_lofo_oracle_vs_free_running_and_demo_cli():
    workloads = _load_workloads()
    chain = evaluate_oracle_vs_free_running_lofo(workloads)

    assert chain["evaluation_split"] == "unseen_family_lofo"
    assert chain["oracle_upstream"]["must_precede_violations"] == 0
    assert chain["free_running"]["must_precede_violations"] == 0
    assert chain["free_running"]["verifier_pass_rate"] == pytest.approx(1.0)
    assert chain["free_running"]["node_strategy_equivalence_rate"] >= 0.92
    assert chain["free_running"]["node_resource_equivalence_rate"] >= 0.95
    assert chain["free_running"]["auto_rescued_violations"] >= 2
    assert chain["free_running"]["repair_pairs_logged"] >= 2
    assert 0.03 <= chain["free_running"]["top2_assist_stage_rate"] <= 0.12
    assert chain["free_running"]["top2_recall"] >= 0.80
    assert abs(chain["chain_drop"]) <= 0.03
    assert chain["naive_chain_drop"] > chain["chain_drop"] + 0.03

    demo_res = run_demo(FIXTURE_PATH)
    assert demo_res["preflight"]["passed"] is True
    assert demo_res["dual_evaluation"]["evaluation_unit"] == "stage_top1_equivalence"
    assert demo_res["dual_evaluation"]["twin_memory_lift"] > 0.05

    cli = subprocess.run(
        [sys.executable, "-m", "workshop.program_composer", "--demo"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli.returncode == 0
    assert "PREFLIGHT PASS" in cli.stdout
    assert "ORACLE-UPSTREAM vs FREE-RUNNING CHAIN REPORT" in cli.stdout
    assert "auto_rescued=" in cli.stdout
    assert "chain_drop (naive T0)" in cli.stdout


def test_public_workshop_exports():
    from workshop import (
        CascadePreflightAuditor as ExportedAuditor,
        FullProgramComposer as ExportedComposer,
        PreflightRefusalError as ExportedError,
        ResidualDeltaRanker as ExportedRanker,
        TwinRevisionMemory as ExportedMemory,
        auto_remediate_records as exported_remediate,
    )

    assert ExportedAuditor is CascadePreflightAuditor
    assert ExportedComposer is FullProgramComposer
    assert ExportedError is not None
    assert ExportedRanker is not None
    assert ExportedMemory is not None
    assert callable(exported_remediate)
