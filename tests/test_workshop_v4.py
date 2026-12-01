"""End-to-end integration, property, and CLI edge-export parity tests for Specialist Workshop 4.0."""

from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

import workshop
from workshop import (
    CoWExecutionState,
    CohesiveSetCoverPlanner,
    CopyOnWriteBeamSearch,
    DoublyRobustCascadeEvaluator,
    GroupSplitConformalSet,
    MultiValidListwiseBoostedRanker,
    ResidualFailureSliceMiner,
    compile_gbdt_edge,
    verify_gbdt_edge_parity,
)
from workshop.cascade import (
    ConstraintGuard,
    DeclarativeRule,
    ThreeTierCascade,
    Tier0LookupTree,
    Tier1LocalSpecialist,
    Tier2TeacherOracle,
)
from workshop.edge_export import MAX_EDGE_BYTES


def test_workshop_v4_lazy_exports_complete():
    expected = {
        "CandidatePoolConfig",
        "CascadePreflightAuditor",
        "CoWExecutionState",
        "CohesiveSetCoverPlanner",
        "CommitteeDisagreementGate",
        "ConformalPredictionResult",
        "CopyOnWriteBeamSearch",
        "DoublyRobustCascadeEvaluator",
        "FailureSlice",
        "FullProgramComposer",
        "GroupSplitConformalSet",
        "MultiValidListwiseBoostedRanker",
        "OffPolicyEvaluationReport",
        "PreflightRefusalError",
        "ResidualDeltaRanker",
        "ResidualFailureSliceMiner",
        "TwinRevisionMemory",
        "auto_remediate_records",
        "collapse_equivalent_candidates",
        "compile_gbdt_edge",
        "verify_gbdt_edge_parity",
    }
    assert expected.issubset(set(workshop.__all__))
    for sym in expected:
        assert getattr(workshop, sym) is not None


def test_end_to_end_v4_pipeline_gbdt_cascade_cli_conformal_dr_slices_setcover(tmp_path: Path):
    rng = random.Random(404)
    actions = ["HASH_SHARD", "BROADCAST_JOIN", "MERGE_SORT", "ASYNC_BATCH"]

    guard = ConstraintGuard(
        rules=[
            DeclarativeRule(
                name="forbid_broadcast_large_table",
                forbid_actions=["BROADCAST_JOIN"],
                all_of=[{"field": "table_mb", "op": ">", "value": 128.0}],
                code="ERR_BROADCAST_OOM",
            )
        ]
    )

    def build_group_episodes(group_ids: list[str], *, imbalanced: bool = True) -> list[dict]:
        rows: list[dict] = []
        for g_idx, gid in enumerate(group_ids):
            # Imbalanced group sizes (80 rows vs 3 rows) to test hierarchical cluster conformal
            n_rows = 80 if (imbalanced and g_idx % 6 == 0) else 3
            region = "eu-central" if g_idx % 5 == 0 else "us-east"
            for r_idx in range(n_rows):
                table_mb = rng.uniform(16.0, 256.0)
                skew = rng.uniform(1.0, 4.0)
                sorted_keys = (r_idx + g_idx) % 2 == 0
                state = {
                    "table_mb": round(table_mb, 3),
                    "skew": round(skew, 3),
                    "sorted_keys": sorted_keys,
                    "region": region,
                }
                legal = guard.legal_actions(state, actions)
                illegal = [a for a in actions if a not in legal]

                if table_mb <= 64.0 and skew < 2.2:
                    chosen = ["BROADCAST_JOIN"]
                    ties = ["BROADCAST_JOIN"]
                elif sorted_keys and skew >= 2.2:
                    # Multi-valid tie between MERGE_SORT and ASYNC_BATCH
                    chosen = ["MERGE_SORT" if r_idx % 2 == 0 else "ASYNC_BATCH"]
                    ties = ["MERGE_SORT", "ASYNC_BATCH"]
                else:
                    chosen = ["HASH_SHARD"]
                    ties = ["HASH_SHARD"]

                rows.append(
                    {
                        "group_id": gid,
                        "state": state,
                        "candidates": actions,
                        "legal_actions": legal,
                        "chosen_actions": chosen,
                        "target": chosen[0],
                        "valid_targets": ties,
                        "objective_tie_actions": ties,
                        "verified_clean_actions": legal,
                        "verified_illegal_actions": illegal,
                    }
                )
        return rows

    train_eps = build_group_episodes([f"svc_train_{i}" for i in range(20)])
    cal_eps = build_group_episodes([f"svc_cal_{i}" for i in range(30)])
    test_eps = build_group_episodes([f"svc_test_{i}" for i in range(24)])

    # 1. Fit 2-margin MultiValidListwiseBoostedRanker and serialize inside ThreeTierCascade
    gbdt = MultiValidListwiseBoostedRanker(
        labels=actions,
        n_estimators=20,
        max_depth=3,
        learning_rate=0.22,
        zero_tie_penalty=True,
    ).fit(train_eps)

    parity = verify_gbdt_edge_parity(gbdt, [r["state"] for r in test_eps[:40]], guard=guard)
    assert parity["parity_ok"] is True
    assert parity["c_bytes"] < MAX_EDGE_BYTES
    assert parity["js_bytes"] < MAX_EDGE_BYTES
    assert parity["py_bytes"] < MAX_EDGE_BYTES

    tier0 = Tier0LookupTree(features={}, labels=actions, min_support=8, min_margin=0.45)
    tier0.fit([{"state": r["state"], "target": r["target"]} for r in train_eps])
    cascade = ThreeTierCascade(
        labels=actions,
        guard=guard,
        tier0=tier0,
        tier1=Tier1LocalSpecialist(specialist=gbdt, min_confidence=0.52),
        tier2=Tier2TeacherOracle(),
    )

    # Round-trip ThreeTierCascade.to_dict / from_dict with listwise_gbdt in Tier 1 + CLI edge_export
    cascade_json = tmp_path / "cascade_v4.json"
    cases_json = tmp_path / "cases_v4.json"
    cascade_json.write_text(json.dumps(cascade.to_dict()), encoding="utf-8")
    cases_json.write_text(json.dumps([r["state"] for r in test_eps[:30]]), encoding="utf-8")

    restored = ThreeTierCascade.from_dict(json.loads(cascade_json.read_text(encoding="utf-8")))
    assert isinstance(restored.tier1.specialist, MultiValidListwiseBoostedRanker)

    for target, ext in (("c", "h"), ("js", "mjs"), ("py", "py")):
        out_path = tmp_path / f"edge_v4.{ext}"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "workshop.edge_export",
                "--cascade",
                str(cascade_json),
                "--target",
                target,
                "--out",
                str(out_path),
                "--verify-cases",
                str(cases_json),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        assert res["bytes"] < MAX_EDGE_BYTES
        assert res["parity"]["parity_ok"] is True

    # 2. Calibrate GroupSplitConformalSet at N_eff = 30 imbalanced groups
    cal_conformal_rows = [
        {
            "group_id": r["group_id"],
            "probs": gbdt.predict(r["state"], r["legal_actions"])["probs"],
            "legal_candidates": r["legal_actions"],
            "valid_targets": r["valid_targets"],
        }
        for r in cal_eps
    ]
    eval_conformal_rows = [
        {
            "group_id": r["group_id"],
            "probs": gbdt.predict(r["state"], r["legal_actions"])["probs"],
            "legal_candidates": r["legal_actions"],
            "valid_targets": r["valid_targets"],
        }
        for r in test_eps
    ]
    conformal = GroupSplitConformalSet(alpha=0.10, min_top_confidence=0.30).fit(cal_conformal_rows)
    conf_eval = conformal.evaluate(eval_conformal_rows)
    assert conf_eval["n_calibration_groups"] == 30
    assert conf_eval["group_equal_coverage"] >= 0.88

    # Flat low-confidence OOD input triggers ood_abstain
    ood_pred = conformal.predict_set(
        {"HASH_SHARD": 0.25, "BROADCAST_JOIN": 0.25, "MERGE_SORT": 0.25, "ASYNC_BATCH": 0.25},
        legal_candidates=actions,
    )
    assert ood_pred["decision_mode"] == "ood_abstain"
    assert ood_pred["ood_flagged"] is True

    # 3. CohesiveSetCoverPlanner & CopyOnWriteBeamSearch on distributed query pipeline
    planner = CohesiveSetCoverPlanner(default_boundary_cut_penalty=6.0)
    plan_res = planner.plan(
        elements=["op_a1", "op_a2", "op_b1", "op_b2"],
        dependency_edges=[("op_a1", "op_a2"), ("op_b1", "op_b2")],
        candidate_configs=[
            {"config_id": "pool_fast_mixed", "covered_elements": ["op_a1", "op_b1"], "setup_cost": 2.0},
            {"config_id": "pool_tail", "covered_elements": ["op_a2", "op_b2"], "setup_cost": 2.0},
            {"config_id": "pool_cohesive_a", "covered_elements": ["op_a1", "op_a2"], "setup_cost": 3.0},
            {"config_id": "pool_cohesive_b", "covered_elements": ["op_b1", "op_b2"], "setup_cost": 3.0},
        ],
    )
    assert plan_res["split_components_after"] == 0
    assert len(plan_res["boundary_cut_edges"]) == 0

    def step_verifier(parent: CoWExecutionState, step_action: str) -> dict:
        step_idx = len(parent.prefix)
        lat = 4.0 if step_action == "INDEX_FAST" else 1.5
        rew = 5.0 if step_action == "INDEX_FAST" else 3.2
        return {
            "passed": True,
            "reward": rew,
            "metrics": {"latency_ms": lat},
            "delta": {f"stage_{step_idx}": step_action},
        }

    beam = CopyOnWriteBeamSearch(
        beam_width=3,
        max_steps=3,
        budgets={"latency_ms": 8.0},
    )
    beam_res = beam.search_with_adaptive_dual(
        initial_state=CoWExecutionState(),
        action_generator=lambda st: ["INDEX_FAST", "STREAM_LIGHT"],
        step_verifier=step_verifier,
    )
    assert beam_res["prefix_recomputations"] == 0
    assert beam_res["best_usage"]["latency_ms"] <= 8.0

    # 4. DoublyRobustCascadeEvaluator + ResidualFailureSliceMiner
    shadow_logs = []
    for idx, r in enumerate(test_eps):
        is_ctrl = idx % 5 == 0
        inc = "HASH_SHARD"
        best_choice = gbdt.predict(r["state"], r["legal_actions"])["action"]
        if is_ctrl:
            logged = r["valid_targets"][0]
            prop = 0.25 if logged in r["legal_actions"] else 0.5
        else:
            # 80% status-quo rubber-stamp of incumbent in suggested arm
            logged = inc if (idx % 5 != 1) else r["valid_targets"][0]
            prop = 0.80 if logged == inc else 0.20
        reward = 1.0 if logged in r["valid_targets"] else 0.15
        # Inject systematic error slice when region == 'eu-central'
        pred_for_slice = inc if r["state"]["region"] == "eu-central" else best_choice
        shadow_logs.append(
            {
                "group_id": r["group_id"],
                "state": r["state"],
                "candidates": r["legal_actions"],
                "logged_action": logged,
                "logged_propensity": prop,
                "reward": reward,
                "arm": "no_suggestion_control" if is_ctrl else "suggested_default",
                "incumbent_action": inc,
                "operator_kept_action": logged,
                "target": r["target"],
                "predicted": pred_for_slice,
            }
        )

    dr_eval = DoublyRobustCascadeEvaluator(seed=17)
    dr_report = dr_eval.evaluate_policy(
        shadow_logs,
        target_policy=lambda st, cands: gbdt.predict(st, cands)["action"],
    )
    assert dr_report["dr_estimate"] > dr_report["incumbent_dr_estimate"]

    miner = ResidualFailureSliceMiner(min_support=5, min_groups_affected=2, min_error_lift=1.2)
    slices = miner.mine(shadow_logs)
    assert len(slices) >= 1
    assert any("eu-central" in s.predicate for s in slices)
    assert compile_gbdt_edge(gbdt, target="c", guard=guard)
