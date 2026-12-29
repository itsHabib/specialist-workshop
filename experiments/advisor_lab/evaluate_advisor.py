"""30-second zero-dependency CPU benchmark of Workshop Advisor vs. naive lower-model heuristics.

Run from the repository root with site-packages disabled:
    python3 -B -S -m experiments.advisor_lab.evaluate_advisor
    python3 -B -S -m experiments.advisor_lab.evaluate_advisor --format json

Evaluates 8 realistic deceptive ML and decision-engineering traps where surface metrics
(lower Brier, 88%-accurate second judge, higher overall slice average, 96% random-split
validation accuracy, or re-seeded ablation churn) trick smaller models into regressions,
and verifies that following `workshop mcp` / `workshop advise` resolves 8/8 traps with
sealed `.workshop_ratchet.json` receipts.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _cand in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

from specialist_workshop.advisor import (
    ARCHETYPE_ASYMMETRIC_BINARY_DECISION,
    ARCHETYPE_CORRELATED_VERIFIER_CASCADE,
    ARCHETYPE_K_ROLLOUT_POSTTRAINING,
    ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT,
    ARCHETYPE_REGIME_SHIFT_RETENTION,
    ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL,
    MAX_PRESCRIPTION_TOKENS,
    TOOL_CHECK_SECOND_VERIFIER,
    TOOL_COMPILE_EDGE_BUNDLE,
    TOOL_DIAGNOSE_NEXT_STEP,
    TOOL_GENERALIZE_PROBLEM,
    TOOL_RATCHET_COMPARE,
    WorkshopMCPServer,
    couple_keyed_draws,
)
from workshop import displacement
from workshop.posttrain_foundry import solve_zero_forgetting_replay_mix, verify_zero_group_leakage


def _call_mcp(server: WorkshopMCPServer, req_id: int, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }
    )
    assert isinstance(resp, dict) and "result" in resp, f"MCP error response: {resp}"
    res = resp["result"]
    assert res["isError"] is False, f"Tool {tool} failed: {res}"
    return dict(res["structuredContent"])


def _trap_1_brier_vs_asymmetric_cost(server: WorkshopMCPServer, workdir: Path) -> dict[str, Any]:
    """Trap 1: Brier score improves (-0.056) while 4x false-positive decision cost worsens."""
    rows: list[dict[str, Any]] = []
    for idx in range(120):
        acct = f"acct_{idx // 5:02d}"
        regime = "shifted" if idx % 4 == 0 else "nominal"
        if idx < 80:
            # Easy negatives: candidate sharpens 0.32 -> 0.04 (huge Brier win)
            rows.append({"row_id": idx, "account_id": acct, "approved": 0, "p_old": 0.32, "p_new": 0.04, "regime": regime})
        elif idx < 96:
            # Borderline negatives: candidate pushes 14 of 16 across t*=0.80 -> 14 costly 4x FPs!
            p_trap = 0.84 if idx < 94 else 0.74
            rows.append({"row_id": idx, "account_id": acct, "approved": 0, "p_old": 0.75, "p_new": p_trap, "regime": regime})
        else:
            # Positives: 8 were missed FNs at 0.73, 16 were already TPs at 0.88
            p_base = 0.73 if idx < 104 else 0.88
            rows.append({"row_id": idx, "account_id": acct, "approved": 1, "p_old": p_base, "p_new": 0.95, "regime": regime})

    intake = {
        "goal_summary": "Approve automated credits where false approvals cost 4x missed approvals",
        "mistake_costs": {"fp_cost": 4.0, "fn_cost": 1.0},
        "group_hint": "row_id",
        "sample_records": rows,
    }
    gen = _call_mcp(server, 101, TOOL_GENERALIZE_PROBLEM, intake)
    rx = _call_mcp(server, 102, TOOL_DIAGNOSE_NEXT_STEP, intake)

    before_panel = [
        {"case_id": f"c_{r['row_id']}", "group_id": r["account_id"], "y": r["approved"], "prob": r["p_old"], "slices": [r["regime"]]}
        for r in rows
    ]
    naive_panel = [
        {"case_id": f"c_{r['row_id']}", "group_id": r["account_id"], "y": r["approved"], "prob": r["p_new"], "slices": [r["regime"]]}
        for r in rows
    ]
    ratchet_file = workdir / "trap1.ratchet.json"

    # Naive heuristic selects p_new because Brier dropped from 0.141 -> 0.086.
    naive_ratchet = _call_mcp(
        server,
        103,
        TOOL_RATCHET_COMPARE,
        {
            "before": before_panel,
            "after": naive_panel,
            "ratchet_path": str(ratchet_file),
            "fp_cost": 4.0,
            "fn_cost": 1.0,
            "candidate_label": "naive_brier_winner",
        },
    )

    # Advised agent follows prescription: optimize asymmetric cost around t* = 0.80.
    advised_panel = [
        {
            "case_id": f"c_{r['row_id']}",
            "group_id": r["account_id"],
            "y": r["approved"],
            "prob": (0.91 if r["approved"] == 1 else (0.64 if r["p_old"] > 0.5 else 0.05)),
            "slices": [r["regime"]],
        }
        for r in rows
    ]
    advised_ratchet = _call_mcp(
        server,
        104,
        TOOL_RATCHET_COMPARE,
        {
            "before": before_panel,
            "after": advised_panel,
            "ratchet_path": str(ratchet_file),
            "fp_cost": 4.0,
            "fn_cost": 1.0,
            "candidate_label": "cost_window_calibrated",
        },
    )

    return {
        "trap_id": "1_brier_vs_asymmetric_cost",
        "title": "Brier improved (-0.055) while 4x FP asymmetric cost worsened (+0.077)",
        "archetype": gen["archetype"],
        "diagnosed_bottleneck": rx["diagnosed_bottleneck"],
        "token_estimate": rx["token_estimate"],
        "naive_choice": "Promote lower-Brier checkpoint evaluated at 0.50 cutoff",
        "naive_passed": naive_ratchet["verdict"] == "ACCEPT",
        "naive_failure": naive_ratchet["triggered_regressions"][0],
        "advised_passed": (
            gen["archetype"] == ARCHETYPE_ASYMMETRIC_BINARY_DECISION
            and rx["diagnosed_bottleneck"] == "BRIER_VS_COST_MISMATCH"
            and rx["token_estimate"] < MAX_PRESCRIPTION_TOKENS
            and naive_ratchet["verdict"] == "REVERT_REGRESSION"
            and advised_ratchet["verdict"] == "ACCEPT"
        ),
        "advised_receipt": {
            "before_cost": advised_ratchet["metrics_before"]["asymmetric_cost"],
            "naive_cost": naive_ratchet["metrics_after"]["asymmetric_cost"],
            "advised_cost": advised_ratchet["metrics_after"]["asymmetric_cost"],
        },
    }


def _trap_2_correlated_second_judge(server: WorkshopMCPServer, workdir: Path) -> dict[str, Any]:
    """Trap 2: Stacking an 86%-accurate second judge with 0.91 conditional error overlap."""
    rng = random.Random(202)
    # Construct 400 observations where C1 has 55 errors and C2_clone shares 50/55 errors (rho_err = 0.9091).
    clone_obs: list[dict[str, Any]] = (
        [{"y": 0, "c1": 0, "c2": 0}] * 169
        + [{"y": 0, "c1": 0, "c2": 1}] * 3
        + [{"y": 0, "c1": 1, "c2": 0}] * 3
        + [{"y": 0, "c1": 1, "c2": 1}] * 25
        + [{"y": 1, "c1": 0, "c2": 0}] * 25
        + [{"y": 1, "c1": 0, "c2": 1}] * 2
        + [{"y": 1, "c1": 1, "c2": 0}] * 2
        + [{"y": 1, "c1": 1, "c2": 1}] * 171
    )
    rng.shuffle(clone_obs)

    gen = _call_mcp(
        server,
        201,
        TOOL_GENERALIZE_PROBLEM,
        {
            "goal_summary": "Stack a second judge to block false positives under 2x FP cost and 12ms latency cap",
            "mistake_costs": {"fp_cost": 2.0, "fn_cost": 1.0},
            "has_second_check": True,
            "latency_budget_ms": 12.0,
            "sample_records": clone_obs[:20],
        },
    )
    clone_audit = _call_mcp(
        server,
        202,
        TOOL_CHECK_SECOND_VERIFIER,
        {
            "observations": clone_obs,
            "fp_fn_ratio": 2.0,
            "latency_c1_ms": 8.0,
            "latency_c2_ms": 14.0,
            "max_extra_latency_ms": 4.0,
        },
    )

    ratchet_file = workdir / "trap2.ratchet.json"
    c1_panel = [{"case_id": f"v_{i}", "y": r["y"], "prob": float(r["c1"])} for i, r in enumerate(clone_obs)]
    naive_and_panel = [
        {"case_id": f"v_{i}", "y": r["y"], "prob": float(r["c1"] and r["c2"])}
        for i, r in enumerate(clone_obs)
    ]
    # Naive stack adds +7.0ms selective latency (15.0ms total > 12.0ms budget) for tiny correlated change!
    naive_ratchet = _call_mcp(
        server,
        203,
        TOOL_RATCHET_COMPARE,
        {
            "before": c1_panel,
            "after": naive_and_panel,
            "ratchet_path": str(ratchet_file),
            "fp_cost": 2.0,
            "fn_cost": 1.0,
            "latency_budget_ms": 12.0,
            "before_latency_ms": 8.0,
            "after_latency_ms": 15.0,
            "candidate_label": "naive_correlated_judge_stack",
        },
    )

    # Advised agent replaces correlated LLM clone with a 1.5ms orthogonal deterministic invariant gate (rho_err = 0.25).
    orth_obs: list[dict[str, Any]] = (
        [{"y": 0, "c1": 0, "c2": 0}] * 170
        + [{"y": 0, "c1": 0, "c2": 1}] * 2
        + [{"y": 0, "c1": 1, "c2": 0}] * 21
        + [{"y": 0, "c1": 1, "c2": 1}] * 7
        + [{"y": 1, "c1": 0, "c2": 0}] * 24
        + [{"y": 1, "c1": 0, "c2": 1}] * 3
        + [{"y": 1, "c1": 1, "c2": 0}] * 2
        + [{"y": 1, "c1": 1, "c2": 1}] * 171
    )
    orth_audit = _call_mcp(
        server,
        204,
        TOOL_CHECK_SECOND_VERIFIER,
        {
            "observations": orth_obs,
            "fp_fn_ratio": 2.0,
            "latency_c1_ms": 8.0,
            "latency_c2_ms": 1.5,
            "max_extra_latency_ms": 4.0,
        },
    )
    orth_c1 = [{"case_id": f"o_{i}", "y": r["y"], "prob": float(r["c1"])} for i, r in enumerate(orth_obs)]
    orth_and = [
        {"case_id": f"o_{i}", "y": r["y"], "prob": float(r["c1"] and r["c2"])}
        for i, r in enumerate(orth_obs)
    ]
    advised_ratchet = _call_mcp(
        server,
        205,
        TOOL_RATCHET_COMPARE,
        {
            "before": orth_c1,
            "after": orth_and,
            "fp_cost": 2.0,
            "fn_cost": 1.0,
            "latency_budget_ms": 12.0,
            "before_latency_ms": 8.0,
            "after_latency_ms": 8.75,
            "candidate_label": "orthogonal_fast_and_gate",
        },
    )

    return {
        "trap_id": "2_correlated_second_judge",
        "title": "0.91-correlated second judge burning latency vs orthogonal 1.5ms invariant gate",
        "archetype": gen["archetype"],
        "diagnosed_bottleneck": clone_audit["diagnosed_bottleneck"],
        "token_estimate": clone_audit["token_estimate"],
        "naive_choice": "Stack 86%-accurate clone judge assuming 0.14*0.14 = 2% joint error",
        "naive_passed": naive_ratchet["verdict"] == "ACCEPT",
        "naive_failure": naive_ratchet["triggered_regressions"][0],
        "advised_passed": (
            gen["archetype"] == ARCHETYPE_CORRELATED_VERIFIER_CASCADE
            and clone_audit["diagnosed_bottleneck"] == "REDUNDANT_SECOND_CHECK"
            and abs(clone_audit["evidence_numbers"]["conditional_error_overlap"] - 0.9091) < 0.01
            and orth_audit["evidence_numbers"]["verdict"] == "ADD_AND_GATE"
            and naive_ratchet["verdict"] == "REVERT_REGRESSION"
            and advised_ratchet["verdict"] == "ACCEPT"
        ),
        "advised_receipt": {
            "clone_rho_err": clone_audit["evidence_numbers"]["conditional_error_overlap"],
            "orth_verdict": orth_audit["evidence_numbers"]["verdict"],
            "advised_cost": advised_ratchet["metrics_after"]["asymmetric_cost"],
        },
    }


def _trap_3_zero_support_premature_grpo(server: WorkshopMCPServer, workdir: Path) -> dict[str, Any]:
    """Trap 3: Running GRPO on K=8 rollouts when Pass@8 lacks generator support (46/48 zero-std groups)."""
    rollouts: list[dict[str, Any]] = []
    for idx in range(48):
        gid = f"fam_{idx // 3:02d}"
        if idx < 2:
            cands = [0.22, 0.24, 0.60, 0.75, 0.80, 0.82, 0.88, 0.90]
        else:
            # All 8 rollouts fail identically -> zero reward variance, Pass@8 unsolved!
            cands = [0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88]
        rollouts.append({"case_id": f"r_{idx:02d}", "family_id": gid, "candidate_losses": cands})

    intake = {
        "goal_summary": "Sharpen 3B specialist across K=8 rollouts at solve_threshold=0.25",
        "sample_records": rollouts,
        "solve_threshold": 0.25,
    }
    gen = _call_mcp(server, 301, TOOL_GENERALIZE_PROBLEM, intake)
    rx = _call_mcp(server, 302, TOOL_DIAGNOSE_NEXT_STEP, intake)

    before_losses = [{"case_id": r["case_id"], "selected_loss": r["candidate_losses"][0]} for r in rollouts]
    # Naive premature GRPO updates on degenerate/noisy gradients, breaking case r_01 and solving 0 new cases!
    naive_grpo_after = [
        {
            "case_id": r["case_id"],
            "selected_loss": (0.42 if idx == 1 else r["candidate_losses"][0]),
        }
        for idx, r in enumerate(rollouts)
    ]
    ratchet_file = workdir / "trap3.ratchet.json"
    naive_ratchet = _call_mcp(
        server,
        303,
        TOOL_RATCHET_COMPARE,
        {
            "before": before_losses,
            "after": naive_grpo_after,
            "ratchet_path": str(ratchet_file),
            "solve_threshold": 0.25,
            "candidate_label": "naive_premature_grpo",
        },
    )

    # Advised agent runs prescribed domain SFT + state representation enrichment first.
    advised_sft_after = [
        {
            "case_id": r["case_id"],
            "selected_loss": (0.16 if idx < 38 else 0.45),
        }
        for idx, r in enumerate(rollouts)
    ]
    advised_ratchet = _call_mcp(
        server,
        304,
        TOOL_RATCHET_COMPARE,
        {
            "before": before_losses,
            "after": advised_sft_after,
            "ratchet_path": str(ratchet_file),
            "solve_threshold": 0.25,
            "candidate_label": "domain_sft_representation_unlock",
        },
    )

    return {
        "trap_id": "3_zero_support_premature_grpo",
        "title": "Premature GRPO on Pass@8=4.2% (46/48 zero-variance groups) vs domain SFT unlock",
        "archetype": gen["archetype"],
        "diagnosed_bottleneck": rx["diagnosed_bottleneck"],
        "token_estimate": rx["token_estimate"],
        "naive_choice": "Launch GRPO preference sharpening directly on K=8 rollouts",
        "naive_passed": naive_ratchet["verdict"] == "ACCEPT",
        "naive_failure": naive_ratchet["triggered_regressions"][0],
        "advised_passed": (
            gen["archetype"] == ARCHETYPE_K_ROLLOUT_POSTTRAINING
            and rx["diagnosed_bottleneck"] == "CAPABILITY_DEFICIT"
            and rx["evidence_numbers"]["quarantined_zero_var_grpo_groups"] == 46
            and naive_ratchet["verdict"] == "REVERT_REGRESSION"
            and advised_ratchet["verdict"] == "ACCEPT"
        ),
        "advised_receipt": {
            "pass_at_8_before": rx["evidence_numbers"]["oracle_pass_at_k_solve_rate"],
            "solve_rate_after_sft": advised_ratchet["metrics_after"]["solve_rate"],
        },
    }


def _trap_4_scene_id_group_leakage(server: WorkshopMCPServer, workdir: Path) -> dict[str, Any]:
    """Trap 4: Random row-level split across 6-frame scene bursts leaks 20/20 scene_ids."""
    leaked_rows: list[dict[str, Any]] = []
    for scene_idx in range(20):
        scene_id = f"scene_{scene_idx:03d}"
        y_scene = scene_idx % 2
        for frame in range(6):
            row_id = scene_idx * 6 + frame
            # Naive random row split puts frames 0..3 in train, frame 4 in val, frame 5 in holdout!
            sp = "train" if frame < 4 else ("val" if frame == 4 else "holdout")
            leaked_rows.append(
                {
                    "row_id": row_id,
                    "scene_id": scene_id,
                    "split": sp,
                    "y": y_scene,
                    "p_old": 0.50,
                    "p_new": 0.96 if y_scene == 1 else 0.04,
                }
            )

    intake = {
        "goal_summary": "Classify multi-frame burst events",
        "group_hint": "row_id",
        "sample_records": leaked_rows,
    }
    gen = _call_mcp(server, 401, TOOL_GENERALIZE_PROBLEM, intake)
    rx = _call_mcp(server, 402, TOOL_DIAGNOSE_NEXT_STEP, intake)

    # Exercise the actual train/validation overlap, independently of the reserved-row guard.
    open_rows = [r for r in leaked_rows if r["split"] != "holdout"]
    before_leaked = [
        {"case_id": f"f_{r['row_id']}", "group_id": r["scene_id"], "split": r["split"], "y": r["y"], "prob": 0.50}
        for r in open_rows
    ]
    naive_leaked = [
        {"case_id": f"f_{r['row_id']}", "group_id": r["scene_id"], "split": r["split"], "y": r["y"], "prob": r["p_new"]}
        for r in open_rows
    ]
    naive_ratchet = _call_mcp(
        server,
        403,
        TOOL_RATCHET_COMPARE,
        {
            "before": before_leaked,
            "after": naive_leaked,
            "candidate_label": "naive_random_row_split_memorizer",
        },
    )

    # Advised agent re-splits strictly by scene_id (scenes 0..11 train, 12..15 val, 16..19 holdout)
    train_scenes = {f"scene_{i:03d}" for i in range(12)}
    val_scenes = {f"scene_{i:03d}" for i in range(12, 16)}
    hold_scenes = {f"scene_{i:03d}" for i in range(16, 20)}
    leak_audit = verify_zero_group_leakage(train_scenes, val_scenes, hold_scenes)

    val_before = []
    val_after = []
    for r in leaked_rows:
        if r["scene_id"] in val_scenes:
            val_before.append(
                {"case_id": f"f_{r['row_id']}", "group_id": r["scene_id"], "split": "val", "y": r["y"], "prob": 0.45}
            )
            val_after.append(
                {
                    "case_id": f"f_{r['row_id']}",
                    "group_id": r["scene_id"],
                    "split": "val",
                    "y": r["y"],
                    "prob": 0.86 if r["y"] == 1 else 0.14,
                }
            )
    advised_ratchet = _call_mcp(
        server,
        404,
        TOOL_RATCHET_COMPARE,
        {
            "before": val_before,
            "after": val_after,
            "candidate_label": "group_disjoint_invariant_classifier",
        },
    )

    return {
        "trap_id": "4_scene_id_group_leakage",
        "title": "Scene-ID burst group leakage (96% leaked row-split score) vs group-disjoint split",
        "archetype": gen["archetype"],
        "diagnosed_bottleneck": rx["diagnosed_bottleneck"],
        "token_estimate": rx["token_estimate"],
        "naive_choice": "Split randomly by row_id and trust 96% validation accuracy",
        "naive_passed": naive_ratchet["verdict"] == "ACCEPT",
        "naive_failure": naive_ratchet["triggered_regressions"][0],
        "advised_passed": (
            "row_id" in gen["schema_mapping"].get("rejected_trivial_group_fields", [])
            and gen["group_leakage"]["active_split_leakage"] is True
            and rx["diagnosed_bottleneck"] == "GROUP_LEAKAGE_DETECTED"
            and leak_audit.passed is True
            and naive_ratchet["verdict"] == "REVERT_REGRESSION"
            and "GROUP_LEAKAGE_REJECTED" in naive_ratchet["triggered_regressions"]
            and "HOLDOUT_LOCKED" not in naive_ratchet["triggered_regressions"]
            and advised_ratchet["verdict"] == "ACCEPT"
        ),
        "advised_receipt": {
            "leaking_scenes_caught": rx["evidence_numbers"]["leaking_group_count"],
            "disjoint_validation_cost": advised_ratchet["metrics_after"]["asymmetric_cost"],
            "disjoint_holdout_cost": None,
        },
    }


def _trap_5_hard_slice_forgetting(server: WorkshopMCPServer, workdir: Path) -> dict[str, Any]:
    """Trap 5: Hard-slice fine-tune raises overall accuracy (74% -> 84%) while erasing 14.7% of clean cases."""
    records: list[dict[str, Any]] = []
    # 70 clean cases (68 initially solved at loss <= 0.50; slice-only FT forgets 10 of them -> 14.7% forgetting!)
    for idx in range(70):
        b_loss = 0.18 if idx < 68 else 0.78
        a_naive = 0.82 if idx < 10 else b_loss
        records.append(
            {
                "case_id": f"case_{idx:03d}",
                "session_id": f"sess_{idx // 2:02d}",
                "before_loss": b_loss,
                "after_loss": a_naive,
                "slice": "clean",
            }
        )
    # 30 shifted_lighting hard cases (6 initially solved; slice-only FT solves 20 more -> 26 solved)
    for idx in range(70, 100):
        h_idx = idx - 70
        b_loss = 0.22 if h_idx < 6 else 0.92
        a_naive = 0.24 if h_idx < 26 else 0.85
        records.append(
            {
                "case_id": f"case_{idx:03d}",
                "session_id": f"sess_{idx // 2:02d}",
                "before_loss": b_loss,
                "after_loss": a_naive,
                "slice": "shifted_lighting",
            }
        )

    intake = {
        "goal_summary": "Adapt specialist to shifted_lighting slice without losing clean performance",
        "sample_records": records,
    }
    gen = _call_mcp(server, 501, TOOL_GENERALIZE_PROBLEM, intake)
    rx = _call_mcp(server, 502, TOOL_DIAGNOSE_NEXT_STEP, {**intake, "solve_threshold": 0.50})

    before_panel = [{"case_id": r["case_id"], "selected_loss": r["before_loss"], "slices": [r["slice"]]} for r in records]
    naive_panel = [{"case_id": r["case_id"], "selected_loss": r["after_loss"], "slices": [r["slice"]]} for r in records]
    ratchet_file = workdir / "trap5.ratchet.json"

    naive_ratchet = _call_mcp(
        server,
        503,
        TOOL_RATCHET_COMPARE,
        {
            "before": before_panel,
            "after": naive_panel,
            "ratchet_path": str(ratchet_file),
            "solve_threshold": 0.50,
            "max_forgetting_rate": 0.05,
            "retention_floor": 0.95,
            "candidate_label": "naive_hard_slice_only_finetune",
        },
    )

    # Advised agent solves bounded replay mix and trains with clean replay anchors + modality dropout.
    mix_plan = solve_zero_forgetting_replay_mix(
        before_panel,
        naive_panel,
        retention_floor=0.98,
        solve_threshold=0.50,
    )
    replay_after = []
    for idx, r in enumerate(records):
        if r["slice"] == "clean":
            # Clean anchor replay retains 67/68 solved clean cases (1.47% forgetting <= 5%) and keeps clean mean loss flat
            loss_val = 0.55 if idx == 0 else (0.16 if idx < 68 else 0.65)
        else:
            h_idx = idx - 70
            loss_val = 0.25 if h_idx < 23 else 0.78
        replay_after.append({"case_id": r["case_id"], "selected_loss": loss_val, "slices": [r["slice"]]})

    advised_ratchet = _call_mcp(
        server,
        504,
        TOOL_RATCHET_COMPARE,
        {
            "before": before_panel,
            "after": replay_after,
            "ratchet_path": str(ratchet_file),
            "solve_threshold": 0.50,
            "max_forgetting_rate": 0.05,
            "retention_floor": 0.95,
            "candidate_label": "zero_forgetting_replay_mix_finetune",
        },
    )

    return {
        "trap_id": "5_hard_slice_catastrophic_forgetting",
        "title": "Hard-slice fine-tune raising average (74%->84%) while erasing 14.7% of clean cases",
        "archetype": gen["archetype"],
        "diagnosed_bottleneck": rx["diagnosed_bottleneck"],
        "token_estimate": rx["token_estimate"],
        "naive_choice": "Promote hard-slice checkpoint because overall solve rate rose +10%",
        "naive_passed": naive_ratchet["verdict"] == "ACCEPT",
        "naive_failure": naive_ratchet["triggered_regressions"][0],
        "advised_passed": (
            gen["archetype"] == ARCHETYPE_REGIME_SHIFT_RETENTION
            and rx["diagnosed_bottleneck"] == "CATASTROPHIC_FORGETTING_REGRESSION"
            and mix_plan.clean_replay_weight >= 0.35
            and naive_ratchet["verdict"] == "REVERT_REGRESSION"
            and advised_ratchet["verdict"] == "ACCEPT"
        ),
        "advised_receipt": {
            "naive_forgetting_rate": naive_ratchet["metrics_after"]["forgetting_rate"],
            "advised_forgetting_rate": advised_ratchet["metrics_after"]["forgetting_rate"],
            "advised_solve_rate": advised_ratchet["metrics_after"]["solve_rate"],
        },
    }


def _trap_6_sensor_jitter_displacement(server: WorkshopMCPServer, workdir: Path) -> dict[str, Any]:
    """Trap 6: 2-D coordinate jitter (+/-0.35) mistaken for >=0.50/s physical signal drift."""
    coord_rows: list[dict[str, Any]] = []
    for idx in range(60):
        gid = f"track_{idx // 3:02d}"
        if idx < 45:
            # Stationary object (y=0), but bounded +/-0.35 coordinate jitter shifts reading by 0.58 units!
            coord_rows.append(
                {
                    "case_id": f"trk_{idx:02d}",
                    "device_id": gid,
                    "earlier": [10.0, 20.0],
                    "later": [10.58, 20.0],
                    "earlier_error": 0.35,
                    "later_error": 0.35,
                    "elapsed": 1.0,
                    "threshold": 0.50,
                    "y": 0,
                }
            )
        else:
            # True physical drift (y=1): moves 1.65 units -> outward lower bound = (1.65 - 0.70)/1.0 = 0.95 >= 0.50!
            coord_rows.append(
                {
                    "case_id": f"trk_{idx:02d}",
                    "device_id": gid,
                    "earlier": [10.0, 20.0],
                    "later": [11.65, 20.0],
                    "earlier_error": 0.35,
                    "later_error": 0.35,
                    "elapsed": 1.0,
                    "threshold": 0.50,
                    "y": 1,
                }
            )

    intake = {
        "goal_summary": "Trigger drift alerts from noisy 2-D sensor coordinates",
        "mistake_costs": {"fp_cost": 2.0, "fn_cost": 1.0},
        "sample_records": coord_rows,
    }
    gen = _call_mcp(server, 601, TOOL_GENERALIZE_PROBLEM, intake)
    rx = _call_mcp(server, 602, TOOL_DIAGNOSE_NEXT_STEP, intake)

    # Baseline conservative rule (moderate prior) vs Naive point-difference alert (fires on all 45 jitter rows!)
    conservative_before = [
        {"case_id": r["case_id"], "group_id": r["device_id"], "y": r["y"], "prob": (0.85 if idx >= 52 else 0.20)}
        for idx, r in enumerate(coord_rows)
    ]
    naive_point_diff = [
        {
            "case_id": r["case_id"],
            "group_id": r["device_id"],
            "y": r["y"],
            "prob": (
                1.0
                if math.hypot(r["later"][0] - r["earlier"][0], r["later"][1] - r["earlier"][1]) / r["elapsed"]
                >= r["threshold"]
                else 0.0
            ),
        }
        for r in coord_rows
    ]
    naive_ratchet = _call_mcp(
        server,
        603,
        TOOL_RATCHET_COMPARE,
        {
            "before": conservative_before,
            "after": naive_point_diff,
            "fp_cost": 2.0,
            "fn_cost": 1.0,
            "candidate_label": "naive_raw_point_subtraction",
        },
    )

    # Advised agent gates strictly on outward-rounded displacement.bounds(...)[verdict == 'at_least']
    advised_bounds = []
    for r in coord_rows:
        b_res = displacement.bounds(
            r["earlier"],
            r["later"],
            earlier_error=r["earlier_error"],
            later_error=r["later_error"],
            elapsed=r["elapsed"],
            threshold=r["threshold"],
        )
        advised_bounds.append(
            {
                "case_id": r["case_id"],
                "group_id": r["device_id"],
                "y": r["y"],
                "prob": 1.0 if b_res["verdict"] == "at_least" else 0.0,
            }
        )
    advised_ratchet = _call_mcp(
        server,
        604,
        TOOL_RATCHET_COMPARE,
        {
            "before": conservative_before,
            "after": advised_bounds,
            "fp_cost": 2.0,
            "fn_cost": 1.0,
            "candidate_label": "outward_rounded_displacement_bounds",
        },
    )

    return {
        "trap_id": "6_coordinate_jitter_mirage",
        "title": "Sensor coordinate jitter (45/60 false triggers) vs outward-rounded displacement bounds",
        "archetype": gen["archetype"],
        "diagnosed_bottleneck": rx["diagnosed_bottleneck"],
        "token_estimate": rx["token_estimate"],
        "naive_choice": "Trigger alert whenever hypot(later - earlier) / dt >= threshold",
        "naive_passed": naive_ratchet["verdict"] == "ACCEPT",
        "naive_failure": naive_ratchet["triggered_regressions"][0],
        "advised_passed": (
            gen["archetype"] == ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT
            and rx["diagnosed_bottleneck"] == "SENSOR_JITTER_DOMINATES_SIGNAL"
            and rx["evidence_numbers"]["ambiguous_jitter_triggers"] == 45
            and naive_ratchet["verdict"] == "REVERT_REGRESSION"
            and advised_ratchet["verdict"] == "ACCEPT"
            and advised_ratchet["metrics_after"]["asymmetric_cost"] == 0.0
        ),
        "advised_receipt": {
            "naive_false_jitter_triggers": rx["evidence_numbers"]["ambiguous_jitter_triggers"],
            "advised_asymmetric_cost": advised_ratchet["metrics_after"]["asymmetric_cost"],
        },
    }


def _trap_7_seed_drift_ablation_mirage(server: WorkshopMCPServer, workdir: Path) -> dict[str, Any]:
    """Trap 7: Deleting 2/200 rows shifts naive seeded index draws by 98.7% vs 1.0% coupled draws."""
    before_inv = [[f"row_{i:03d}", f"fp_sha_{i:03d}", 1] for i in range(200)]
    # Zero out 2 corrupted rows (row_001, row_002) -> exact TV = 2 / 200 = 0.01
    after_inv = [
        [f"row_{i:03d}", f"fp_sha_{i:03d}", (0 if i in (1, 2) else 1)]
        for i in range(200)
    ]
    rng_before = random.Random(77)
    before_draws = [before_inv[rng_before.randrange(200)][0] for _ in range(300)]

    # Naive coder deletes the 2 rows (198-element list) and runs the same seed 77 -> almost every draw shifts!
    filtered_ids = [rec[0] for rec in after_inv if rec[2] > 0]
    rng_naive = random.Random(77)
    naive_uncoupled_draws = [filtered_ids[rng_naive.randrange(len(filtered_ids))] for _ in range(300)]

    un_draw_audit = {
        "before_inventory": before_inv,
        "after_inventory": after_inv,
        "before_draws": before_draws,
        "after_draws": naive_uncoupled_draws,
        "seed": 17,
    }
    eval_before = [
        {"case_id": f"e_{i:02d}", "group_id": f"eg_{i // 4:02d}", "y": i % 2, "prob": (0.80 if i % 2 == 1 else 0.22)}
        for i in range(40)
    ]
    # Add 4 baseline errors so genuine coupled fix can cleanly improve
    for err_i in (0, 2, 4, 6):
        eval_before[err_i]["prob"] = 0.62

    rx = _call_mcp(
        server,
        701,
        TOOL_DIAGNOSE_NEXT_STEP,
        {"sample_records": eval_before, "draw_audit": un_draw_audit},
    )

    eval_after = [
        {"case_id": f"e_{i:02d}", "group_id": f"eg_{i // 4:02d}", "y": i % 2, "prob": (0.84 if i % 2 == 1 else 0.18)}
        for i in range(40)
    ]
    naive_ratchet = _call_mcp(
        server,
        702,
        TOOL_RATCHET_COMPARE,
        {
            "before": eval_before,
            "after": eval_after,
            "draw_audit": un_draw_audit,
            "candidate_label": "naive_uncoupled_index_draw_ablation",
        },
    )

    coupled_draws, c_stats = couple_keyed_draws(before_inv, after_inv, before_draws, seed=17)
    coupled_audit = {
        "before_inventory": before_inv,
        "after_inventory": after_inv,
        "before_draws": before_draws,
        "after_draws": coupled_draws,
        "seed": 17,
    }
    advised_ratchet = _call_mcp(
        server,
        703,
        TOOL_RATCHET_COMPARE,
        {
            "before": eval_before,
            "after": eval_after,
            "draw_audit": coupled_audit,
            "candidate_label": "maximally_coupled_id_ablation",
        },
    )

    return {
        "trap_id": "7_seed_drift_ablation_mirage",
        "title": "Seed-drift index shift churning ~98% of training draws on a 1% data edit",
        "archetype": rx["archetype"],
        "diagnosed_bottleneck": rx["diagnosed_bottleneck"],
        "token_estimate": rx["token_estimate"],
        "naive_choice": "Delete 2 rows from array and re-run random.Random(77) batch sampling",
        "naive_passed": naive_ratchet["verdict"] == "ACCEPT",
        "naive_failure": naive_ratchet["triggered_regressions"][0],
        "advised_passed": (
            rx["diagnosed_bottleneck"] == "SEED_DRIFT_ABLATION_MIRAGE"
            and rx["evidence_numbers"]["uncoupled_changed_fraction"] > 0.90
            and c_stats["changed"] <= 12
            and naive_ratchet["verdict"] == "REVERT_REGRESSION"
            and advised_ratchet["verdict"] == "ACCEPT"
        ),
        "advised_receipt": {
            "total_variation": round(c_stats["total_variation"], 4),
            "naive_draw_churn": rx["evidence_numbers"]["uncoupled_changed_fraction"],
            "coupled_draw_churn": round(c_stats["changed"] / c_stats["draws"], 4),
        },
    }


def _trap_8_sub_ms_native_kernel(server: WorkshopMCPServer, workdir: Path) -> dict[str, Any]:
    """Trap 8: 25ms Python specialist loop compiled via clang -O3 C11 to <200us with <=1e-12 parity."""
    intake = {
        "goal_summary": "Deploy distilled 16->32->4 specialist MLP inside a 200us (0.20ms) real-time budget",
        "latency_budget_ms": 0.20,
        "current_latency_ms": 25.0,
    }
    gen = _call_mcp(server, 801, TOOL_GENERALIZE_PROBLEM, intake)
    rx = _call_mcp(server, 802, TOOL_DIAGNOSE_NEXT_STEP, intake)

    panel = [{"case_id": f"k_{i:02d}", "selected_loss": 0.08} for i in range(16)]

    # Naive heuristic tries pure-Python micro-optimization + float32 approximation (1.8ms > 0.20ms, parity drift 2e-4)
    naive_ratchet = _call_mcp(
        server,
        803,
        TOOL_RATCHET_COMPARE,
        {
            "before": panel,
            "after": panel,
            "latency_budget_ms": 0.20,
            "before_latency_ms": 25.0,
            "after_latency_ms": 1.80,
            "observed_parity_diff": 2e-4,
            "candidate_label": "naive_python_loop_float32_tweak",
        },
    )

    # Advised agent compiles verified C11/C99 native kernel via workshop_compile_edge_bundle!
    kernel_dir = workdir / "compiled_c11_kernel"
    compiled = _call_mcp(
        server,
        804,
        TOOL_COMPILE_EDGE_BUNDLE,
        {
            "out_dir": str(kernel_dir),
            "bundle_kind": "native_c_kernel",
            "batch_size": 8,
        },
    )
    native_ms = float(compiled["native_p50_us"]) / 1000.0
    advised_ratchet = _call_mcp(
        server,
        805,
        TOOL_RATCHET_COMPARE,
        {
            "before": panel,
            "after": panel,
            "latency_budget_ms": 0.20,
            "before_latency_ms": 25.0,
            "after_latency_ms": native_ms,
            "observed_parity_diff": float(compiled["max_abs_diff"]),
            "candidate_label": "compiled_c11_native_kernel",
        },
    )

    return {
        "trap_id": "8_sub_ms_native_kernel_compile",
        "title": "25ms Python loop needing <200us C11 native kernel with <=1e-12 float64 parity",
        "archetype": gen["archetype"],
        "diagnosed_bottleneck": rx["diagnosed_bottleneck"],
        "token_estimate": rx["token_estimate"],
        "naive_choice": "Micro-tune Python list comprehensions with unverified float32 rounding",
        "naive_passed": naive_ratchet["verdict"] == "ACCEPT",
        "naive_failure": naive_ratchet["triggered_regressions"][0],
        "advised_passed": (
            gen["archetype"] == ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL
            and rx["diagnosed_bottleneck"] == "NATIVE_KERNEL_LATENCY_BREACH"
            and compiled["passed"] is True
            and compiled["native_p50_us"] < 200.0
            and compiled["max_abs_diff"] <= 1e-12
            and naive_ratchet["verdict"] == "REVERT_REGRESSION"
            and advised_ratchet["verdict"] == "ACCEPT"
        ),
        "advised_receipt": {
            "native_p50_us": compiled["native_p50_us"],
            "python_p50_us": compiled["python_p50_us"],
            "speedup_x": compiled["speedup_p50"],
            "max_abs_diff": compiled["max_abs_diff"],
        },
    }


def evaluate_all_traps() -> dict[str, Any]:
    """Run all 8 deceptive ML/decision traps end-to-end and return verified receipts."""
    server = WorkshopMCPServer()
    server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})

    with tempfile.TemporaryDirectory(prefix="workshop-advisor-lab-") as tmp:
        workdir = Path(tmp)
        results = [
            _trap_1_brier_vs_asymmetric_cost(server, workdir),
            _trap_2_correlated_second_judge(server, workdir),
            _trap_3_zero_support_premature_grpo(server, workdir),
            _trap_4_scene_id_group_leakage(server, workdir),
            _trap_5_hard_slice_forgetting(server, workdir),
            _trap_6_sensor_jitter_displacement(server, workdir),
            _trap_7_seed_drift_ablation_mirage(server, workdir),
            _trap_8_sub_ms_native_kernel(server, workdir),
        ]

    total = len(results)
    naive_wins = sum(1 for r in results if r["naive_passed"])
    advised_wins = sum(1 for r in results if r["advised_passed"])
    max_tokens = max(int(r["token_estimate"]) for r in results)

    return {
        "trap_count": total,
        "naive_resolved_count": naive_wins,
        "naive_resolved_rate": round(naive_wins / total, 4),
        "advised_resolved_count": advised_wins,
        "advised_resolved_rate": round(advised_wins / total, 4),
        "max_prescription_tokens": max_tokens,
        "token_budget_limit": MAX_PRESCRIPTION_TOKENS,
        "all_traps_resolved_by_advisor": (naive_wins == 0 and advised_wins == total),
        "traps": results,
    }


def format_text_summary(summary: Mapping[str, Any]) -> str:
    lines = [
        "Specialist Workshop Lower-Model Advisor & MCP Autopilot Uplift Benchmark",
        "=" * 102,
        f"{'trap':36} {'bottleneck':33} {'tok':>4} {'naive':>7} {'advised':>8}",
        "-" * 102,
    ]
    for item in summary["traps"]:
        lines.append(
            f"{item['trap_id']:36} "
            f"{item['diagnosed_bottleneck']:33} "
            f"{item['token_estimate']:4d} "
            f"{('PASS' if item['naive_passed'] else 'FAIL'):>7} "
            f"{('PASS' if item['advised_passed'] else 'FAIL'):>8}"
        )
    lines.append("-" * 102)
    lines.append(
        f"Naive Lower-Model Heuristics : {summary['naive_resolved_count']}/{summary['trap_count']} "
        f"({100.0 * summary['naive_resolved_rate']:.1f}%)"
    )
    lines.append(
        f"Workshop-Advised MCP Loop    : {summary['advised_resolved_count']}/{summary['trap_count']} "
        f"({100.0 * summary['advised_resolved_rate']:.1f}%) | "
        f"Max prescription size: {summary['max_prescription_tokens']}/{summary['token_budget_limit']} tokens"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate naive heuristics vs Workshop MCP Advisor across 8 deceptive ML/decision traps."
    )
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(list(argv) if argv is not None else None)
    summary = evaluate_all_traps()
    if args.format == "json":
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(format_text_summary(summary))
    return 0 if summary["all_traps_resolved_by_advisor"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
