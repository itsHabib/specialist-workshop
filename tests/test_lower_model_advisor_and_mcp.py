"""Comprehensive unit, property, CLI, and real subprocess stdio MCP tests for the Lower-Model Advisor."""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
import unittest.mock as mock

import pytest

import workshop
from workshop.ast_xray import xray_policy_function
from workshop.mcp_server import (
    ALL_MCP_TOOL_NAMES,
    JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND,
    JSONRPC_PARSE_ERROR,
    TOOL_CHECK_SECOND_VERIFIER,
    TOOL_COMPILE_EDGE_BUNDLE,
    TOOL_DIAGNOSE_NEXT_STEP,
    TOOL_GENERALIZE_PROBLEM,
    TOOL_RATCHET_COMPARE,
    WorkshopMCPServer,
    run_mcp_self_test,
)
from workshop.next_step_advisor import (
    MAX_PRESCRIPTION_TOKENS,
    check_second_verifier,
    compile_advisor_edge_bundle,
    couple_keyed_draws,
    estimate_prescription_tokens,
    prescribe_next_step,
    ratchet_compare,
    ratchet_evaluate,
)
from workshop.problem_generalizer import (
    ALL_DECISION_ARCHETYPES,
    ARCHETYPE_ASYMMETRIC_BINARY_DECISION,
    ARCHETYPE_CORRELATED_VERIFIER_CASCADE,
    ARCHETYPE_DELAYED_OBSERVATION_FORECAST,
    ARCHETYPE_K_ROLLOUT_POSTTRAINING,
    ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT,
    ARCHETYPE_REGIME_SHIFT_RETENTION,
    ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL,
    build_demo_problem_intake,
    generalize_problem,
)
from workshop.rule_prover import MonotoneSpec

REPO_ROOT = Path(__file__).resolve().parent.parent


def _exec_adapter(snippet: str) -> Any:
    namespace: dict[str, Any] = {}
    exec(snippet, namespace)
    assert "adapt_records" in namespace and callable(namespace["adapt_records"])
    return namespace["adapt_records"]


def test_public_exports_in_workshop_and_specialist_workshop() -> None:
    sys_src = str(REPO_ROOT / "src")
    if sys_src not in sys.path:
        sys.path.insert(0, sys_src)
    import specialist_workshop

    expected = (
        "ALL_DECISION_ARCHETYPES",
        "ALL_MCP_TOOL_NAMES",
        "AdvisorPrescription",
        "GeneralizedProblemReport",
        "RatchetComparisonReport",
        "WorkshopMCPServer",
        "check_second_verifier",
        "compile_advisor_edge_bundle",
        "couple_keyed_draws",
        "generalize_problem",
        "prescribe_next_step",
        "ratchet_compare",
        "ratchet_evaluate",
        "run_mcp_self_test",
    )
    for sym in expected:
        assert sym in workshop.__all__
        assert getattr(workshop, sym) is not None
        assert sym in specialist_workshop.__all__
        assert getattr(specialist_workshop, sym) is not None


def test_generalize_all_seven_canonical_archetypes_and_execute_adapters() -> None:
    seen_archetypes: set[str] = set()

    # 1. ASYMMETRIC_BINARY_DECISION (messy stringified CSV values + trivial row_id hint)
    rep1 = generalize_problem(
        goal_summary="Route credit approvals with 3x FP cost",
        mistake_costs={"fp_cost": 3.0, "fn_cost": 1.0},
        group_hint="row_id",
        sample_records=[
            {"row_id": 1, "customer_id": "cust_a", "approved": "0", "p_old": "0.60", "p_new": "0.80"},
            {"row_id": 2, "customer_id": "cust_a", "approved": "1", "p_old": "0.70", "p_new": "0.90"},
            {"row_id": 3, "customer_id": "cust_b", "approved": "0", "p_old": "0.20", "p_new": "0.10"},
        ],
    )
    assert rep1.archetype == ARCHETYPE_ASYMMETRIC_BINARY_DECISION
    assert rep1.bayes_operating_threshold == pytest.approx(0.75)
    assert rep1.schema_mapping.group_field == "customer_id"
    assert "row_id" in rep1.schema_mapping.rejected_trivial_group_fields
    assert rep1.group_leakage.status == "HIGH_REPEAT_GROUP_RISK"
    fn1 = _exec_adapter(rep1.adapter_python_snippet)
    adapted1 = fn1([{"approved": "1", "p_old": "0.4", "p_new": "0.9"}])
    assert adapted1 == [[1, 0.4, 0.9]]
    seen_archetypes.add(rep1.archetype)

    # 2. K_ROLLOUT_POSTTRAINING (JSON-encoded higher-is-better rollout_scores converted to losses)
    rep2 = generalize_problem(
        goal_summary="Select best candidate among K=4 rollouts",
        sample_records=[
            {"case_id": "q1", "session_id": "s1", "rollout_scores": "[0.2, 0.9, 0.4, 0.5]", "slice": "hard"},
            {"case_id": "q2", "session_id": "s1", "rollout_scores": "[0.3, 0.8, 0.1, 0.6]", "slice": "clean"},
        ],
    )
    assert rep2.archetype == ARCHETYPE_K_ROLLOUT_POSTTRAINING
    assert rep2.normalized_records[0]["candidate_losses"] == pytest.approx([0.8, 0.1, 0.6, 0.5])
    fn2 = _exec_adapter(rep2.adapter_python_snippet)
    out2 = fn2([{"case_id": "q1", "session_id": "s1", "rollout_scores": [0.25, 0.75], "slice": "hard"}])
    assert out2[0]["candidate_losses"] == pytest.approx([0.75, 0.25])
    seen_archetypes.add(rep2.archetype)

    # 3. CORRELATED_VERIFIER_CASCADE
    rep3 = generalize_problem(
        goal_summary="Evaluate stacking judge_2 atop judge_1",
        sample_records=[
            {"id": "v1", "y_true": 1, "judge_1": 0.9, "judge_2": 0.8},
            {"id": "v2", "y_true": 0, "judge_1": 0.2, "judge_2": 0.3},
        ],
    )
    assert rep3.archetype == ARCHETYPE_CORRELATED_VERIFIER_CASCADE
    fn3 = _exec_adapter(rep3.adapter_python_snippet)
    assert fn3([{"y_true": 1, "judge_1": 1, "judge_2": 0}]) == [{"y": 1, "c1": 1.0, "c2": 0.0}]
    seen_archetypes.add(rep3.archetype)

    # 4. DELAYED_OBSERVATION_FORECAST
    rep4 = generalize_problem(
        goal_summary="Compare early vs +1s delayed reading",
        has_delayed_signal=True,
        sample_records=[
            {"case_id": "d1", "group_id": "g1", "early_loss": 1.4, "simple_loss": 0.7, "learned_loss": 0.8},
            {"case_id": "d2", "group_id": "g2", "early_loss": 1.2, "simple_loss": 0.6, "learned_loss": 0.65},
        ],
    )
    assert rep4.archetype == ARCHETYPE_DELAYED_OBSERVATION_FORECAST
    fn4 = _exec_adapter(rep4.adapter_python_snippet)
    assert fn4({"inventory": [1], "forecasts": [2], "answers": [3]}) == ([1], [2], [3])
    seen_archetypes.add(rep4.archetype)

    # 5. NOISY_COORDINATE_DISPLACEMENT (scalar x0,y0,x1,y1 quad)
    rep5 = generalize_problem(
        goal_summary="Filter noisy sensor coordinate drift",
        coordinate_error_bound=0.30,
        sample_records=[
            {"id": "p1", "device_id": "dev1", "x0": 0.0, "y0": 0.0, "x1": 0.4, "y1": 0.0, "dt": 1.0, "cutoff": 0.35},
            {"id": "p2", "device_id": "dev1", "x0": 0.0, "y0": 0.0, "x1": 2.0, "y1": 0.0, "dt": 1.0, "cutoff": 0.35},
        ],
    )
    assert rep5.archetype == ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT
    fn5 = _exec_adapter(rep5.adapter_python_snippet)
    res5 = fn5([{"x0": 0.0, "y0": 0.0, "x1": 2.0, "y1": 0.0, "dt": 1.0, "cutoff": 0.35}])
    assert res5[0]["verdict"] == "at_least"
    seen_archetypes.add(rep5.archetype)

    # 6. REGIME_SHIFT_RETENTION
    rep6 = generalize_problem(
        goal_summary="Check retention after shifted slice fine-tuning",
        sample_records=[
            {"case_id": "m1", "before_loss": 0.2, "after_loss": 0.9, "slice": "clean"},
            {"case_id": "m2", "before_loss": 0.9, "after_loss": 0.2, "slice": "shifted"},
        ],
    )
    assert rep6.archetype == ARCHETYPE_REGIME_SHIFT_RETENTION
    fn6 = _exec_adapter(rep6.adapter_python_snippet)
    b6, a6 = fn6([{"case_id": "m1", "before_loss": 0.2, "after_loss": 0.9}])
    assert b6[0]["selected_loss"] == 0.2 and a6[0]["selected_loss"] == 0.9
    seen_archetypes.add(rep6.archetype)

    # 7. SUB_MILLISECOND_EDGE_KERNEL
    rep7 = generalize_problem(
        goal_summary="Compile 20ms Python scorer into <180us C11 kernel",
        latency_budget_ms=0.18,
        current_latency_ms=20.0,
    )
    assert rep7.archetype == ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL
    _exec_adapter(rep7.adapter_python_snippet)
    seen_archetypes.add(rep7.archetype)

    assert seen_archetypes == set(ALL_DECISION_ARCHETYPES)


def test_generalize_validation_errors_and_active_leakage() -> None:
    with pytest.raises(ValueError, match="sample_records"):
        generalize_problem(goal_summary="Empty problem with no rows or sub-ms budget")

    with pytest.raises(ValueError, match="fp_cost"):
        generalize_problem(
            sample_records=[{"y": 1, "prob": 0.7}],
            mistake_costs={"fp_cost": -1.0, "fn_cost": 1.0},
        )

    with pytest.raises(ValueError, match="bool"):
        generalize_problem(
            sample_records=[{"y": 1, "prob": 0.7}],
            mistake_costs={"fp_cost": True, "fn_cost": 1.0},  # type: ignore[dict-item]
        )

    leaked = generalize_problem(
        sample_records=[
            {"id": "1", "scene_id": "sc_1", "split": "train", "y": 1, "prob": 0.8},
            {"id": "2", "scene_id": "sc_1", "split": "val", "y": 1, "prob": 0.9},
            {"id": "3", "scene_id": "sc_2", "split": "holdout", "y": 0, "prob": 0.1},
        ]
    )
    assert leaked.group_leakage.active_split_leakage is True
    assert leaked.group_leakage.leaking_group_ids == ("sc_1",)


def test_prescription_branches_and_400_token_ceiling() -> None:
    prescriptions = []

    # 1. Missing baseline probability column
    rx_missing_base = prescribe_next_step(
        {
            "goal_summary": "Binary decision with only candidate probabilities",
            "mistake_costs": {"fp_cost": 2.0, "fn_cost": 1.0},
            "sample_records": [
                {"case_id": f"c_{i}", "user_id": f"u_{i}", "y": i % 2, "prob": 0.7 if i % 2 else 0.2}
                for i in range(10)
            ],
        }
    )
    assert rx_missing_base.diagnosed_bottleneck == "MISSING_BASELINE_COMPARISON"
    prescriptions.append(rx_missing_base)

    # 2. Pipeline ceiling saturated
    traces = [
        {"stage_states": {"intake": {"tier": "std", "urgent": True}, "compressed": {"tier": "std"}}, "target_action": "EXPEDITE"},
        {"stage_states": {"intake": {"tier": "std", "urgent": False}, "compressed": {"tier": "std"}}, "target_action": "DEFER"},
    ] * 12
    rx_ceil = prescribe_next_step({"pipeline_traces": traces, "target_accuracy": 0.90})
    assert rx_ceil.diagnosed_bottleneck == "FEATURE_CEILING_SATURATED"
    assert "urgent" in rx_ceil.evidence_numbers["rescue_fields"]
    prescriptions.append(rx_ceil)

    # 3. Scaling frontier saturated
    rx_scale = prescribe_next_step(
        {
            "scaling_rungs": [
                {"scale": 100, "loss": 0.42},
                {"scale": 400, "loss": 0.415},
                {"scale": 1600, "loss": 0.413},
            ]
        }
    )
    assert rx_scale.diagnosed_bottleneck == "FEATURE_CEILING_SATURATED"
    prescriptions.append(rx_scale)

    # 4. Selection gap on K-rollouts
    sel_rows = [
        {"case_id": f"s_{i}", "group_id": f"g_{i // 2}", "candidate_losses": [0.75, 0.08, 0.65, 0.80]}
        for i in range(20)
    ]
    rx_sel = prescribe_next_step(sel_rows, solve_threshold=0.20)
    assert rx_sel.diagnosed_bottleneck == "SELECTION_GAP"
    prescriptions.append(rx_sel)

    # 5. Hard-slice blindspot on K-rollouts
    slice_rows = []
    for i in range(20):
        is_hard = i >= 15
        cands = [0.85, 0.82, 0.78, 0.75] if is_hard else [0.12, 0.10, 0.25, 0.30]
        slice_rows.append(
            {
                "case_id": f"hs_{i}",
                "group_id": f"hg_{i}",
                "candidate_losses": cands,
                "baseline_loss": 0.80,
                "slices": ["disguised_shift"] if is_hard else ["nominal"],
            }
        )
    rx_slice = prescribe_next_step(slice_rows)
    assert rx_slice.diagnosed_bottleneck == "SLICE_BLINDSPOT"
    prescriptions.append(rx_slice)

    # 6. Calibration drift on K-rollouts
    cal_rows = [
        {"case_id": f"cal_{i}", "group_id": f"cg_{i}", "candidate_losses": [0.08, 0.08, 0.20, 0.30]}
        for i in range(16)
    ]
    rx_cal = prescribe_next_step(
        cal_rows,
        solve_threshold=0.20,
        empirical_coverage=0.74,
        target_coverage=0.90,
    )
    assert rx_cal.diagnosed_bottleneck == "CALIBRATION_DRIFT"
    prescriptions.append(rx_cal)

    # 7. Delayed observation where simple late rule beats learned
    rx_delay = prescribe_next_step(
        {
            "has_delayed_signal": True,
            "sample_records": [
                {"case_id": f"d_{i}", "group_id": f"dg_{i}", "early_loss": 1.2, "simple_loss": 0.40, "learned_loss": 0.55}
                for i in range(12)
            ],
        }
    )
    assert rx_delay.diagnosed_bottleneck == "SIMPLE_LATE_RULE_BEATS_LEARNED"
    prescriptions.append(rx_delay)

    # 8. Harmful & OR-escalate second check verdicts
    harmful_obs = (
        [{"y": 0, "c1": 0, "c2": 0}] * 80
        + [{"y": 0, "c1": 0, "c2": 1}] * 10
        + [{"y": 1, "c1": 1, "c2": 0}] * 25
        + [{"y": 1, "c1": 1, "c2": 1}] * 85
    )
    res_harm = check_second_verifier(harmful_obs, fp_fn_ratio=1.0)
    assert res_harm["diagnosed_bottleneck"] == "HARMFUL_SECOND_CHECK"
    assert res_harm["token_estimate"] < MAX_PRESCRIPTION_TOKENS

    or_obs = (
        [{"y": 0, "c1": 0, "c2": 0}] * 185
        + [{"y": 0, "c1": 0, "c2": 1}] * 4
        + [{"y": 0, "c1": 1, "c2": 1}] * 6
        + [{"y": 1, "c1": 0, "c2": 0}] * 10
        + [{"y": 1, "c1": 0, "c2": 1}] * 42
        + [{"y": 1, "c1": 1, "c2": 1}] * 153
    )
    res_or = check_second_verifier(or_obs, fp_fn_ratio=0.25, latency_c1_ms=5.0, latency_c2_ms=8.0)
    assert res_or["diagnosed_bottleneck"] == "SECOND_CHECK_OR_ESCALATE_READY"
    assert res_or["token_estimate"] < MAX_PRESCRIPTION_TOKENS

    for rx in prescriptions:
        payload = rx.to_dict()
        assert rx.token_estimate < MAX_PRESCRIPTION_TOKENS
        assert estimate_prescription_tokens(payload) < MAX_PRESCRIPTION_TOKENS


def test_couple_keyed_draws_stdlib_fallback_matches_invariants() -> None:
    before = [[f"id_{i}", f"fp_{i}", 1] for i in range(40)]
    after = [[f"id_{i}", f"fp_{i}", (0 if i == 3 else 1)] for i in range(40)]
    draws = [f"id_{i % 40}" for i in range(80)]

    rev_default, stats_default = couple_keyed_draws(before, after, draws, seed=23)
    assert stats_default["total_variation"] == pytest.approx(1.0 / 40.0)
    assert "id_3" not in rev_default

    real_import = builtins.__import__

    def _block_numpy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("numpy", "workshop.keyed_draws", "workshop.paired_draws"):
            raise ModuleNotFoundError("No module named 'numpy'", name="numpy")
        return real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=_block_numpy):
        rev_stdlib, stats_stdlib = couple_keyed_draws(before, after, draws, seed=23)

    assert stats_stdlib["total_variation"] == pytest.approx(1.0 / 40.0)
    assert "id_3" not in rev_stdlib
    assert stats_stdlib["changed"] <= 6

    # Changed fingerprint must raise ValueError in stdlib mode too
    bad_after = [[f"id_{i}", ("TAMPERED" if i == 5 else f"fp_{i}"), 1] for i in range(40)]
    with mock.patch("builtins.__import__", side_effect=_block_numpy):
        with pytest.raises(ValueError, match="fingerprint changed"):
            couple_keyed_draws(before, bad_after, draws, seed=23)


def test_stateful_ratchet_persistence_and_edge_bundle_compilation(tmp_path: Path) -> None:
    ratchet_path = tmp_path / ".workshop_ratchet.json"
    before = [
        {"case_id": f"c_{i}", "y": (1 if i >= 8 else 0), "prob": (0.72 if i == 8 else (0.90 if i >= 8 else 0.30)), "slices": ["clean" if i % 2 == 0 else "shifted"]}
        for i in range(10)
    ]
    # Regressed probe: breaks 2 negative cases across t*=0.80
    bad_after = [
        {"case_id": f"c_{i}", "y": r["y"], "prob": (0.85 if i in (0, 1) else (0.95 if r["y"] == 1 else 0.04)), "slices": r["slices"]}
        for i, r in enumerate(before)
    ]
    rep_bad = ratchet_evaluate(
        before,
        bad_after,
        ratchet_path=ratchet_path,
        fp_cost=4.0,
        fn_cost=1.0,
        candidate_label="brier_trap",
    )
    assert rep_bad.verdict == "REVERT_REGRESSION"
    assert rep_bad.champion_step == 0
    assert rep_bad.ratchet_state_updated is False

    # Require frontier/ratcheted check blocks compilation when champion_step == 0
    blocked_bundle = compile_advisor_edge_bundle(
        out_dir=tmp_path / "blocked_out",
        bundle_kind="precommit_instrument",
        ratchet_path=ratchet_path,
        require_frontier_ready=True,
    )
    assert blocked_bundle["passed"] is False
    assert blocked_bundle["status"] == "BLOCKED_NOT_RATCHETED"

    # Tampered case panel rejected
    tampered = bad_after[:-1] + [{"case_id": "c_999", "y": 1, "prob": 0.9, "slices": ["clean"]}]
    with pytest.raises(ValueError, match="case_id mismatch"):
        ratchet_compare(before, tampered, ratchet_path=ratchet_path)

    # True improvement fixes c_8 FN without adding FPs (omitting `before` loads persisted champion!)
    good_after = [
        {"case_id": f"c_{i}", "y": r["y"], "prob": (0.91 if r["y"] == 1 else 0.15), "slices": r["slices"]}
        for i, r in enumerate(before)
    ]
    rep_good = ratchet_compare(
        None,
        good_after,
        ratchet_path=ratchet_path,
        fp_cost=4.0,
        fn_cost=1.0,
        candidate_label="cost_aligned_win",
    )
    assert rep_good.verdict == "ACCEPT"
    assert rep_good.champion_step == 2
    assert rep_good.ratchet_state_updated is True

    # Now both precommit_instrument, native_c_kernel, and proof_carrying_policy compile cleanly!
    inst_res = compile_advisor_edge_bundle(
        out_dir=tmp_path / "inst_out",
        bundle_kind="precommit_instrument",
        ratchet_path=ratchet_path,
        require_frontier_ready=True,
    )
    assert inst_res["passed"] is True
    assert (tmp_path / "inst_out" / "instrument-lab.html").is_file()

    kern_res = compile_advisor_edge_bundle(
        out_dir=tmp_path / "kern_out",
        bundle_kind="native_c_kernel",
        ratchet_path=ratchet_path,
        require_frontier_ready=True,
        batch_size=4,
    )
    assert kern_res["passed"] is True
    assert kern_res["max_abs_diff"] <= 1e-12

    def _sample_policy(load: int, paused: bool) -> str:
        if paused:
            return "DEFER"
        if load < 70:
            return "RUN"
        return "DEFER"

    repaired = xray_policy_function(
        _sample_policy,
        action_order=("DEFER", "RUN"),
        monotone_specs=(MonotoneSpec("load", "non_increasing"),),
    )
    assert repaired.verified_policy is not None
    pol_file = tmp_path / "verified_policy.json"
    pol_file.write_text(repaired.verified_policy.to_json(), encoding="utf-8")
    pol_res = compile_advisor_edge_bundle(
        out_dir=tmp_path / "pol_out",
        bundle_kind="proof_carrying_policy",
        verified_policy_path=pol_file,
    )
    assert pol_res["passed"] is True


def test_real_subprocess_stdio_mcp_newline_and_content_length_round_trips(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}

    # 1. Standard MCP newline-delimited JSON-RPC 2.0 over real python3 -B -S subprocess
    proc = subprocess.Popen(
        [sys.executable, "-B", "-S", "-m", "workshop", "mcp"],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send_nl(obj: Any) -> dict[str, Any]:
        line = (json.dumps(obj) + "\n").encode("utf-8")
        proc.stdin.write(line)
        proc.stdin.flush()
        raw = proc.stdout.readline()
        assert raw, f"MCP subprocess closed unexpectedly: {proc.stderr.read().decode()}"
        return json.loads(raw.decode("utf-8"))

    try:
        init_resp = send_nl(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
            }
        )
        assert init_resp["result"]["protocolVersion"] == "2025-03-26"
        assert init_resp["result"]["serverInfo"]["name"] == "specialist-workshop"

        # Notification produces NO response; immediately follow with ping to prove zero framing drift!
        proc.stdin.write((json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n").encode("utf-8"))
        proc.stdin.flush()
        ping_resp = send_nl({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        assert ping_resp == {"id": 2, "jsonrpc": "2.0", "result": {}}

        list_resp = send_nl({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        assert tuple(t["name"] for t in list_resp["result"]["tools"]) == ALL_MCP_TOOL_NAMES

        # Malformed JSON -> -32700 without crashing server
        proc.stdin.write(b"{not_valid_json\n")
        proc.stdin.flush()
        parse_err = json.loads(proc.stdout.readline().decode("utf-8"))
        assert parse_err["error"]["code"] == JSONRPC_PARSE_ERROR

        # Invalid JSON-RPC version -> -32600
        ver_err = send_nl({"jsonrpc": "1.0", "id": 4, "method": "ping"})
        assert ver_err["error"]["code"] == JSONRPC_INVALID_REQUEST

        # Unknown method -> -32601
        meth_err = send_nl({"jsonrpc": "2.0", "id": 5, "method": "unknown/method"})
        assert meth_err["error"]["code"] == JSONRPC_METHOD_NOT_FOUND

        # Unknown tool -> -32602
        tool_err = send_nl(
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "nonexistent_tool", "arguments": {}}}
        )
        assert tool_err["error"]["code"] == JSONRPC_INVALID_PARAMS

        # Invalid tool argument -> structured isError=True without killing server
        arg_err = send_nl(
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": TOOL_GENERALIZE_PROBLEM, "arguments": {}}}
        )
        assert arg_err["result"]["isError"] is True

        # Subsequent valid tool call succeeds immediately
        intake_file = tmp_path / "intake.json"
        intake_file.write_text(json.dumps(build_demo_problem_intake()), encoding="utf-8")
        diag_ok = send_nl(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": TOOL_DIAGNOSE_NEXT_STEP, "arguments": {"records_path": str(intake_file)}},
            }
        )
        assert diag_ok["result"]["isError"] is False
        assert diag_ok["result"]["structuredContent"]["diagnosed_bottleneck"] == "BRIER_VS_COST_MISMATCH"
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
        assert proc.returncode == 0

    # 2. Content-Length LSP-style framing over real subprocess
    proc_cl = subprocess.Popen(
        [sys.executable, "-B", "-S", "-m", "workshop", "mcp"],
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc_cl.stdin is not None and proc_cl.stdout is not None
    try:
        req_bytes = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/list"}).encode("utf-8")
        proc_cl.stdin.write(f"Content-Length: {len(req_bytes)}\r\n\r\n".encode("ascii") + req_bytes)
        proc_cl.stdin.flush()
        hdr = proc_cl.stdout.readline().decode("ascii")
        assert hdr.lower().startswith("content-length:")
        resp_len = int(hdr.split(":", 1)[1].strip())
        blank = proc_cl.stdout.readline()
        assert blank in (b"\r\n", b"\n")
        payload_bytes = proc_cl.stdout.read(resp_len)
        cl_resp = json.loads(payload_bytes.decode("utf-8"))
        assert cl_resp["id"] == 99
        assert tuple(t["name"] for t in cl_resp["result"]["tools"]) == ALL_MCP_TOOL_NAMES
    finally:
        proc_cl.stdin.close()
        proc_cl.wait(timeout=10)
        assert proc_cl.returncode == 0


def test_cli_advise_subcommands_skill_constraints_and_8_trap_benchmark(tmp_path: Path) -> None:
    # Verify ask-workshop SKILL.md <= 60 lines and valid frontmatter + .mcp.json
    skill_md = REPO_ROOT / "skills" / "ask-workshop" / "SKILL.md"
    skill_lines = skill_md.read_text(encoding="utf-8").splitlines()
    assert len(skill_lines) <= 60, f"ask-workshop/SKILL.md must stay <= 60 lines, got {len(skill_lines)}"
    fm_match = re.match(r"^---\n(.*?)\n---\n", skill_md.read_text(encoding="utf-8"), re.S)
    assert fm_match is not None
    assert "name: ask-workshop" in fm_match.group(1)
    assert "user_invocable: true" in fm_match.group(1)

    openai_yaml = (REPO_ROOT / "skills" / "ask-workshop" / "agents" / "openai.yaml").read_text(encoding="utf-8")
    assert "$ask-workshop" in openai_yaml

    mcp_cfg = json.loads((REPO_ROOT / ".mcp.json").read_text(encoding="utf-8"))
    assert mcp_cfg["mcpServers"]["specialist-workshop"]["args"] == ["-B", "-m", "workshop", "mcp"]

    # Self-test in-process and CLI advise subcommands
    assert run_mcp_self_test()["passed"] is True

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    gen_out = tmp_path / "generalized.json"
    p_gen = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "workshop", "advise", "generalize", "--demo", "--out", str(gen_out)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(p_gen.stdout)["archetype"] == ARCHETYPE_ASYMMETRIC_BINARY_DECISION
    assert gen_out.is_file()

    # Run the 8-trap uplift benchmark under python3 -B -S (zero site-packages!)
    p_bench = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "experiments.advisor_lab.evaluate_advisor", "--format", "json"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(p_bench.stdout)
    assert summary["trap_count"] == 8
    assert summary["naive_resolved_count"] == 0
    assert summary["advised_resolved_count"] == 8
    assert summary["max_prescription_tokens"] < MAX_PRESCRIPTION_TOKENS
    assert summary["all_traps_resolved_by_advisor"] is True


@pytest.mark.parametrize(
    "trap_index,expected_id,expected_bottleneck",
    [
        (0, "1_brier_vs_asymmetric_cost", "BRIER_VS_COST_MISMATCH"),
        (1, "2_correlated_second_judge", "REDUNDANT_SECOND_CHECK"),
        (2, "3_zero_support_premature_grpo", "CAPABILITY_DEFICIT"),
        (3, "4_scene_id_group_leakage", "GROUP_LEAKAGE_DETECTED"),
        (4, "5_hard_slice_catastrophic_forgetting", "CATASTROPHIC_FORGETTING_REGRESSION"),
        (5, "6_coordinate_jitter_mirage", "SENSOR_JITTER_DOMINATES_SIGNAL"),
        (6, "7_seed_drift_ablation_mirage", "SEED_DRIFT_ABLATION_MIRAGE"),
        (7, "8_sub_ms_native_kernel_compile", "NATIVE_KERNEL_LATENCY_BREACH"),
    ],
)
def test_each_deceptive_trap_resolved_individually(
    trap_index: int,
    expected_id: str,
    expected_bottleneck: str,
) -> None:
    from experiments.advisor_lab.evaluate_advisor import evaluate_all_traps

    summary = evaluate_all_traps()
    item = summary["traps"][trap_index]
    assert item["trap_id"] == expected_id
    assert item["diagnosed_bottleneck"] == expected_bottleneck
    assert item["naive_passed"] is False
    assert item["advised_passed"] is True
    assert item["token_estimate"] < MAX_PRESCRIPTION_TOKENS


@pytest.mark.parametrize(
    "trivial_key",
    ["row_id", "index", "idx", "line_number", "random_split", "sample_index", "seq_no"],
)
def test_trivial_row_keys_never_accepted_as_group_identifiers(trivial_key: str) -> None:
    rep = generalize_problem(
        group_hint=trivial_key,
        sample_records=[
            {trivial_key: 0, "y": 0, "prob": 0.2},
            {trivial_key: 1, "y": 1, "prob": 0.8},
        ],
    )
    assert rep.schema_mapping.group_field is None
    assert trivial_key in rep.schema_mapping.rejected_trivial_group_fields
    assert rep.group_leakage.status == "TRIVIAL_ROW_KEY_REJECTED"


@pytest.mark.parametrize(
    "bad_costs",
    [
        {"fp_cost": 0.0, "fn_cost": 1.0},
        {"fp_cost": 1.0, "fn_cost": 0.0},
        {"fp_cost": -2.5, "fn_cost": 1.0},
        {"fp_cost": float("nan"), "fn_cost": 1.0},
        {"fp_cost": float("inf"), "fn_cost": 1.0},
        {"fp_fn_ratio": 0.0},
        {"fp_fn_ratio": -1.0},
    ],
)
def test_generalize_rejects_invalid_mistake_costs(bad_costs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        generalize_problem(
            sample_records=[{"y": 0, "prob": 0.2}, {"y": 1, "prob": 0.8}],
            mistake_costs=bad_costs,
        )


@pytest.mark.parametrize(
    "tool_name",
    list(ALL_MCP_TOOL_NAMES),
)
def test_mcp_tool_schemas_are_compact_and_well_formed(tool_name: str) -> None:
    server = WorkshopMCPServer()
    resp = server.handle_message({"jsonrpc": "2.0", "id": 10, "method": "tools/list"})
    assert isinstance(resp, dict)
    by_name = {t["name"]: t for t in resp["result"]["tools"]}
    assert tool_name in by_name
    spec = by_name[tool_name]
    assert len(spec["description"].split()) <= 25
    assert spec["inputSchema"]["type"] == "object"


def test_mcp_jsonrpc_batch_and_ratchet_cli_exit_codes(tmp_path: Path) -> None:
    server = WorkshopMCPServer()
    batch_resp = server.handle_message(
        [
            {"jsonrpc": "2.0", "id": "a", "method": "ping"},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": "b", "method": "tools/list"},
        ]
    )
    assert isinstance(batch_resp, list) and len(batch_resp) == 2
    assert batch_resp[0]["id"] == "a" and batch_resp[1]["id"] == "b"

    empty_batch = server.handle_message([])
    assert isinstance(empty_batch, dict) and empty_batch["error"]["code"] == JSONRPC_INVALID_REQUEST

    # CLI advise ratchet returns exit code 2 on REVERT_REGRESSION and exit code 0 on ACCEPT
    b_path = tmp_path / "before.json"
    bad_path = tmp_path / "bad_after.json"
    good_path = tmp_path / "good_after.json"
    r_path = tmp_path / "cli.ratchet.json"

    b_rows = [
        {"case_id": "1", "y": 0, "prob": 0.72, "slices": ["clean"]},
        {"case_id": "2", "y": 1, "prob": 0.70, "slices": ["shifted"]},
    ]
    bad_rows = [
        {"case_id": "1", "y": 0, "prob": 0.88, "slices": ["clean"]},
        {"case_id": "2", "y": 1, "prob": 0.90, "slices": ["shifted"]},
    ]
    good_rows = [
        {"case_id": "1", "y": 0, "prob": 0.20, "slices": ["clean"]},
        {"case_id": "2", "y": 1, "prob": 0.92, "slices": ["shifted"]},
    ]
    b_path.write_text(json.dumps(b_rows), encoding="utf-8")
    bad_path.write_text(json.dumps(bad_rows), encoding="utf-8")
    good_path.write_text(json.dumps(good_rows), encoding="utf-8")

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    p_revert = subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            "-m",
            "workshop",
            "advise",
            "ratchet",
            "--before",
            str(b_path),
            "--after",
            str(bad_path),
            "--ratchet",
            str(r_path),
            "--fp-cost",
            "4.0",
            "--fn-cost",
            "1.0",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_revert.returncode == 2
    assert json.loads(p_revert.stdout)["verdict"] == "REVERT_REGRESSION"

    p_accept = subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            "-m",
            "workshop",
            "advise",
            "ratchet",
            "--after",
            str(good_path),
            "--ratchet",
            str(r_path),
            "--fp-cost",
            "4.0",
            "--fn-cost",
            "1.0",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert p_accept.returncode == 0
    assert json.loads(p_accept.stdout)["verdict"] == "ACCEPT"


def test_cold_read_breaker_adversarial_regressions(tmp_path: Path) -> None:
    # 1a. Adapter execution on string outcomes ("true"/"false"/"approve"/"reject") & None baseline/IDs
    rep_bin = generalize_problem(
        sample_records=[
            {"case_id": None, "y": "true", "p_old": None, "p_new": "0.85"},
            {"case_id": None, "y": "reject", "p_old": "0.30", "p_new": "0.15"},
        ]
    )
    fn_bin = _exec_adapter(rep_bin.adapter_python_snippet)
    assert fn_bin([{"y": "true", "p_old": None, "p_new": "0.85"}, {"y": "false", "p_old": "0.3", "p_new": "0.1"}]) == [
        [1, 0.5, 0.85],
        [0, 0.3, 0.1],
    ]
    assert rep_bin.normalized_records[0]["case_id"] == "case_0"
    assert rep_bin.normalized_records[1]["case_id"] == "case_1"

    # 1b. Adapter execution on JSON-stringified K-rollouts and unnormalized >1.0 rollout scores
    rep_roll = generalize_problem(
        sample_records=[
            {"case_id": None, "rollout_scores": "[2.0, 10.0, 4.0]", "slice": None},
            {"case_id": "k2", "rollout_scores": "[1.0, 5.0, 3.0]", "slice": "hard,shift"},
        ]
    )
    fn_roll = _exec_adapter(rep_roll.adapter_python_snippet)
    adapted_roll = fn_roll([{"case_id": None, "rollout_scores": "[2.0, 10.0, 4.0]", "slice": None}])
    assert adapted_roll[0]["case_id"] == "case_0"
    assert adapted_roll[0]["candidate_losses"] == pytest.approx([8.0, 0.0, 6.0])

    # 1c. Mixed-case nested "Losses" mapping + boolean before_solved/after_solved adapter parity
    rep_nested = generalize_problem(
        sample_records=[
            {"case_id": "n1", "Losses": {"init": 0.20, "probe": 0.75}},
            {"case_id": "n2", "Losses": {"init": 0.80, "probe": 0.15}},
        ]
    )
    fn_nested = _exec_adapter(rep_nested.adapter_python_snippet)
    b_n, a_n = fn_nested([{"case_id": "n1", "Losses": {"init": 0.20, "probe": 0.75}}])
    assert b_n[0]["selected_loss"] == 0.20 and a_n[0]["selected_loss"] == 0.75

    rep_bool_ret = generalize_problem(
        sample_records=[
            {"case_id": "b1", "before_solved": True, "after_solved": False},
            {"case_id": "b2", "before_solved": False, "after_solved": True},
        ]
    )
    fn_bool_ret = _exec_adapter(rep_bool_ret.adapter_python_snippet)
    b_br, a_br = fn_bool_ret([{"case_id": "b1", "before_solved": True, "after_solved": False}])
    assert b_br[0]["selected_loss"] == 0.0 and a_br[0]["selected_loss"] == 2.0

    # 1d. Row >= 5 coordinate NaN, None coord_error, dt <= 0, bool metadata rejection, string "false" flag
    bad_coord_rows = [{"earlier": [0.0, 0.0], "later": [1.0, 0.0], "coord_error": None}] * 5 + [
        {"earlier": [float("nan"), 0.0], "later": [1.0, 0.0], "coord_error": None}
    ]
    with pytest.raises(ValueError, match="2-D points"):
        generalize_problem(sample_records=bad_coord_rows, coordinate_error_bound=0.1)

    rep_coord_none = generalize_problem(
        sample_records=[{"earlier": [0.0, 0.0], "later": [2.0, 0.0], "coord_error": None, "dt": None}],
        coordinate_error_bound=0.25,
    )
    fn_coord = _exec_adapter(rep_coord_none.adapter_python_snippet)
    assert fn_coord([{"earlier": [0.0, 0.0], "later": [2.0, 0.0], "coord_error": None, "dt": None}])[0]["verdict"] == "at_least"

    with pytest.raises(ValueError, match="elapsed"):
        generalize_problem(
            sample_records=[{"x0": 0, "y0": 0, "x1": 1, "y1": 1, "dt": 0}],
            coordinate_error_bound=0.1,
        )

    # Pure boolean metadata columns must not be mistaken for continuous probabilities
    with pytest.raises(ValueError):
        generalize_problem(sample_records=[{"flag_a": True, "flag_b": False}])

    # String "false" for has_second_check must parse to False
    rep_no_sec = generalize_problem(
        {"has_second_check": "false", "sample_records": [{"y": 1, "prob": 0.8}, {"y": 0, "prob": 0.2}]}
    )
    assert rep_no_sec.archetype == ARCHETYPE_ASYMMETRIC_BINARY_DECISION

    # selected_index bool or out-of-range rejected cleanly
    with pytest.raises(ValueError, match="selected_index"):
        generalize_problem(sample_records=[{"candidate_losses": [0.2, 0.4], "selected_index": True}])
    with pytest.raises(ValueError, match="selected_index"):
        generalize_problem(sample_records=[{"candidate_losses": [0.2, 0.4], "selected_index": 9}])

    # Active-leaking user_id prioritized over split-pure higher-repeat source_id
    mask_rows = []
    for i in range(12):
        sp = "train" if i < 6 else "val"
        src = "src_train" if i < 6 else "src_val"  # 5 repeats per split, zero cross-split leak
        uid = f"u_{i % 6}"  # 1 repeat each, ALL 6 leak across train and val!
        mask_rows.append({"id": str(i), "source_id": src, "user_id": uid, "split": sp, "y": i % 2, "prob": 0.5})
    rep_mask = generalize_problem(sample_records=mask_rows)
    assert rep_mask.group_leakage.active_split_leakage is True
    assert rep_mask.schema_mapping.group_field == "user_id"

    # 2a. < 400-token ceiling strictly holds even on 1,600-char leaking scene_id and slice names
    huge_gid = "scene_" + ("x" * 1600)
    rx_huge = prescribe_next_step(
        {
            "sample_records": [
                {"id": "1", "scene_id": huge_gid, "split": "train", "y": 1, "prob": 0.8},
                {"id": "2", "scene_id": huge_gid, "split": "val", "y": 1, "prob": 0.9},
            ]
        },
        ratchet_path=tmp_path / ("r_" + "z" * 200 + ".json"),
    )
    assert rx_huge.token_estimate < MAX_PRESCRIPTION_TOKENS
    assert estimate_prescription_tokens(rx_huge.to_dict()) < MAX_PRESCRIPTION_TOKENS

    # 2b. Stateful .workshop_ratchet.json single-panel reload (continuous & binary) + persisted fp_cost/fn_cost
    r_cont = tmp_path / "cont.ratchet.json"
    s1 = ratchet_compare(None, [{"case_id": "c1", "before_loss": 0.80, "after_loss": 0.20}], ratchet_path=r_cont)
    assert s1.verdict == "ACCEPT"
    s2 = ratchet_compare(None, [{"case_id": "c1", "after_loss": 0.70}], ratchet_path=r_cont)
    assert s2.verdict == "REVERT_REGRESSION"

    r_bin = tmp_path / "bin.ratchet.json"
    b1 = ratchet_compare(
        None,
        [
            {"case_id": "c1", "y": 0, "p_old": 0.85, "p_new": 0.20},
            {"case_id": "c2", "y": 1, "p_old": 0.90, "p_new": 0.92},
        ],
        ratchet_path=r_bin,
        fp_cost=4.0,
        fn_cost=1.0,
    )
    assert b1.verdict == "ACCEPT"
    # Omit fp_cost/fn_cost on step 2: must reload 4:1 ratio (t*=0.80) and reject p_new=0.84 FP!
    b2 = ratchet_compare(
        None,
        [
            {"case_id": "c1", "y": 0, "p_new": 0.84},
            {"case_id": "c2", "y": 1, "p_new": 0.95},
        ],
        ratchet_path=r_bin,
    )
    assert b2.verdict == "REVERT_REGRESSION"

    # 2c. Slice spoofing rejected, string slices="shifted" kept intact, c_hat supported, heldout+scene_id leak caught, 0-solved loss rise blocked
    with pytest.raises(ValueError, match="slice tags mutated"):
        ratchet_compare(
            [{"case_id": "1", "loss": 0.10, "slices": ["critical"]}],
            [{"case_id": "1", "loss": 0.45, "slices": ["merged"]}],
        )

    rep_str_slice = ratchet_compare(
        [{"case_id": "1", "loss": 0.80, "slices": "shifted"}],
        [{"case_id": "1", "loss": 0.20, "slices": "shifted"}],
    )
    assert "shifted" in rep_str_slice.slice_breakdown and "s" not in rep_str_slice.slice_breakdown

    rep_chat = ratchet_compare(
        [{"case_id": "1", "y": 1, "c_hat": 0}],
        [{"case_id": "1", "y": 1, "c_hat": 1}],
    )
    assert rep_chat.verdict == "ACCEPT"

    rep_leak_panel = ratchet_compare(
        [{"case_id": "1", "scene_id": "s1", "split": "train", "y": 1, "prob": 0.4}, {"case_id": "2", "scene_id": "s1", "split": "heldout", "y": 1, "prob": 0.4}],
        [{"case_id": "1", "scene_id": "s1", "split": "train", "y": 1, "prob": 0.9}, {"case_id": "2", "scene_id": "s1", "split": "heldout", "y": 1, "prob": 0.9}],
    )
    assert rep_leak_panel.verdict == "REVERT_REGRESSION"
    assert "GROUP_LEAKAGE_REJECTED" in rep_leak_panel.triggered_regressions

    rx_zero_solved = prescribe_next_step(
        [{"case_id": "z1", "before_loss": 0.90, "after_loss": 0.95, "slice": "shifted"}]
    )
    assert rx_zero_solved.diagnosed_bottleneck == "CAPABILITY_DEFICIT"

    # 2d. couple_keyed_draws stdlib fallback at TV=1.0 and u=0.0 never picks zero-mass "a"
    real_import = builtins.__import__

    def _no_np(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("numpy", "workshop.keyed_draws", "workshop.paired_draws"):
            raise ModuleNotFoundError("No module named 'numpy'", name="numpy")
        return real_import(name, *args, **kwargs)

    class _ZeroRNG:
        def __init__(self, _seed: int) -> None:
            pass

        def random(self) -> float:
            return 0.0

    with mock.patch("builtins.__import__", side_effect=_no_np):
        with mock.patch("workshop.next_step_advisor.random.Random", _ZeroRNG):
            rev_tv1, st_tv1 = couple_keyed_draws([["a", "fa", 1]], [["b", "fb", 1]], ["a"], seed=0)
    assert rev_tv1 == ["b"] and st_tv1["changed"] == 1

    # 3. Multi-header Content-Type before Content-Length with UTF-8 multi-byte payload + daemon survival on bad args
    import io
    from workshop.mcp_server import serve_stdio

    utf8_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": TOOL_DIAGNOSE_NEXT_STEP,
                "arguments": {
                    "goal_summary": "日本語テスト 🚀 café µs",
                    "coordinate_error_bound": 0.1,
                    "sample_records": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1, "dt": 0}],
                },
            },
        },
        ensure_ascii=False,
    ).encode("utf-8")
    ping_bytes = json.dumps({"jsonrpc": "2.0", "id": 43, "method": "ping"}).encode("utf-8")
    framed_in = (
        b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n"
        + f"Content-Length: {len(utf8_req)}\r\n\r\n".encode("ascii")
        + utf8_req
        + f"Content-Length: {len(ping_bytes)}\r\n\r\n".encode("ascii")
        + ping_bytes
    )
    out_buf = io.BytesIO()
    serve_stdio(io.BytesIO(framed_in), out_buf)
    raw_out = out_buf.getvalue()
    # Both responses must be cleanly Content-Length framed with zero spurious newline errors!
    assert raw_out.startswith(b"Content-Length:")
    pos = 0
    decoded_msgs = []
    while pos < len(raw_out):
        hdr_end = raw_out.index(b"\r\n\r\n", pos)
        hdr_line = raw_out[pos:hdr_end].decode("ascii")
        clen = int(hdr_line.split(":", 1)[1].strip())
        body_start = hdr_end + 4
        decoded_msgs.append(json.loads(raw_out[body_start : body_start + clen].decode("utf-8")))
        pos = body_start + clen
    assert len(decoded_msgs) == 2
    assert decoded_msgs[0]["id"] == 42 and decoded_msgs[0]["result"]["isError"] is True
    assert decoded_msgs[1] == {"id": 43, "jsonrpc": "2.0", "result": {}}

    # Round-2 cold-read breaker regressions:
    # R2-1: Single-panel Step-1 REVERT must NOT poison champion_records with rejected candidate
    rp_poison = tmp_path / "r2_poison.ratchet.json"
    r2_s1 = ratchet_compare(
        None,
        [{"case_id": "c1", "before_loss": 0.20, "selected_loss": 0.90}],
        ratchet_path=rp_poison,
    )
    assert r2_s1.verdict == "REVERT_REGRESSION"
    r2_s2 = ratchet_compare(None, [{"case_id": "c1", "selected_loss": 0.80}], ratchet_path=rp_poison)
    assert r2_s2.verdict == "REVERT_REGRESSION"
    assert r2_s2.metrics_before["mean_loss"] == pytest.approx(0.20)

    # R2-2: Leaked initial Step-1 panel must NOT lock out subsequent clean re-split; slice-asymmetric Step-1 revert works cleanly
    rp_leak = tmp_path / "r2_leak.ratchet.json"
    r2_l1 = ratchet_compare(
        [{"case_id": "1", "scene_id": "s1", "split": "train", "loss": 0.6}, {"case_id": "2", "scene_id": "s1", "split": "val", "loss": 0.6}],
        [{"case_id": "1", "scene_id": "s1", "split": "train", "loss": 0.2}, {"case_id": "2", "scene_id": "s1", "split": "val", "loss": 0.2}],
        ratchet_path=rp_leak,
    )
    assert r2_l1.verdict == "REVERT_REGRESSION"
    r2_l2 = ratchet_compare(
        [{"case_id": "1", "scene_id": "s1", "split": "train", "loss": 0.6}, {"case_id": "2", "scene_id": "s2", "split": "val", "loss": 0.6}],
        [{"case_id": "1", "scene_id": "s1", "split": "train", "loss": 0.2}, {"case_id": "2", "scene_id": "s2", "split": "val", "loss": 0.2}],
        ratchet_path=rp_leak,
    )
    assert r2_l2.verdict == "ACCEPT"

    rp_asym = tmp_path / "r2_asym.ratchet.json"
    with pytest.raises(ValueError, match="slice tags mutated"):
        ratchet_compare(
            [{"case_id": "1", "loss": 0.4}],
            [{"case_id": "1", "loss": 0.8, "slices": ["hard"]}],
            ratchet_path=rp_asym,
        )
    r2_a1 = ratchet_compare(
        [{"case_id": "1", "loss": 0.4, "slices": ["hard"]}],
        [{"case_id": "1", "loss": 0.8}],
        ratchet_path=rp_asym,
    )
    assert r2_a1.verdict == "REVERT_REGRESSION"
    r2_a2 = ratchet_compare(None, [{"case_id": "1", "loss": 0.1}], ratchet_path=rp_asym)
    assert r2_a2.verdict == "ACCEPT"

    # R2-3: < 400-token ceiling holds on Unicode/emoji pipeline stage & field names (\uXXXX JSON expansion)
    e30 = "🚀" * 30
    emo_traces = [
        {"stage_states": {"in_" + e30: {"tier": "s", "urg_" + e30: True}, "comp_" + e30: {"tier": "s"}}, "target_action": "A"},
        {"stage_states": {"in_" + e30: {"tier": "s", "urg_" + e30: False}, "comp_" + e30: {"tier": "s"}}, "target_action": "B"},
    ] * 6
    rx_emo = prescribe_next_step({"pipeline_traces": emo_traces, "target_accuracy": 0.95}, ratchet_path=tmp_path / (e30 + ".json"))
    assert rx_emo.token_estimate < MAX_PRESCRIPTION_TOKENS
    assert estimate_prescription_tokens(rx_emo.to_dict()) < MAX_PRESCRIPTION_TOKENS

    # R2-4: K_ROLLOUT_POSTTRAINING adapter preserves list slices cleanly; displacement e2 defaults to e1
    list_slice_rows = [{"case_id": "q1", "candidate_losses": [0.9, 0.1], "slices": ["clean", "day"]}]
    rep_ls = generalize_problem(sample_records=list_slice_rows)
    fn_ls = _exec_adapter(rep_ls.adapter_python_snippet)
    assert fn_ls(list_slice_rows)[0]["slices"] == ["clean", "day"]

    one_err_rows = [{"earlier": [0.0, 0.0], "later": [1.0, 0.0], "earlier_error": 0.40, "elapsed": 1.0, "threshold": 0.50}]
    rep_oe = generalize_problem(sample_records=one_err_rows)
    fn_oe = _exec_adapter(rep_oe.adapter_python_snippet)
    assert fn_oe(one_err_rows)[0]["verdict"] == "unknown"

    # R2-5: 0/1-valued `id` column never hijacks outcome_field
    rep_id01 = generalize_problem(
        sample_records=[
            {"id": 0, "churn_flag": 1, "p_old": 0.3, "p_new": 0.8},
            {"id": 1, "churn_flag": 0, "p_old": 0.7, "p_new": 0.2},
        ]
    )
    assert rep_id01.schema_mapping.outcome_field == "churn_flag"

    # R2-6: Stateful ratchet reload restores champion latency_ms when before_latency_ms is omitted
    rp_lat = tmp_path / "r2_lat.ratchet.json"
    lat_panel = [{"case_id": "k1", "loss": 0.40}]
    lat_panel_win = [{"case_id": "k1", "loss": 0.10}]
    assert ratchet_compare(lat_panel, lat_panel_win, ratchet_path=rp_lat, after_latency_ms=25.0).verdict == "ACCEPT"
    lat_native = ratchet_compare(None, lat_panel_win, ratchet_path=rp_lat, latency_budget_ms=0.20, after_latency_ms=0.12)
    assert lat_native.verdict == "ACCEPT"

    # R2-7: Non-binary float y rejected; boolean fp_cost=True rejected in ratchet_compare and MCP
    with pytest.raises(ValueError, match="non-binary"):
        ratchet_compare([{"case_id": "1", "y": 0.7, "prob": 0.3}], [{"case_id": "1", "y": 0.7, "prob": 0.6}])
    with pytest.raises(ValueError, match="bool"):
        ratchet_compare([{"case_id": "1", "y": 1, "prob": 0.3}], [{"case_id": "1", "y": 1, "prob": 0.8}], fp_cost=True)  # type: ignore[arg-type]
    mcp_srv = WorkshopMCPServer()
    bool_cost_resp = mcp_srv.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 77,
            "method": "tools/call",
            "params": {
                "name": TOOL_RATCHET_COMPARE,
                "arguments": {
                    "before": [{"case_id": "1", "y": 1, "prob": 0.3}],
                    "after": [{"case_id": "1", "y": 1, "prob": 0.8}],
                    "fp_cost": True,
                },
            },
        }
    )
    assert isinstance(bool_cost_resp, dict) and bool_cost_resp["result"]["isError"] is True



