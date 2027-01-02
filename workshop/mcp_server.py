"""Zero-dependency JSON-RPC 2.0 stdio Model Context Protocol (MCP) server for Specialist Workshop.

Exposes compact diagnostic, comparison and compilation tools to local clients.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, BinaryIO

from workshop._platform import require_distinct_output
from workshop.dataset_scope import (
    SCOPES, DatasetScope, ScopeMismatchError, _parse_json_float, _reject_non_finite_json,
    _record_rows, load_records_or_json_path, read_dataset,
)
from workshop.readiness_preflight import _ALIASES, _METRICS, _THRESHOLDS
from workshop.guide import GATES, guide_me
from workshop.next_step_advisor import (
    MAX_PRESCRIPTION_TOKENS,
    check_second_verifier,
    compile_advisor_edge_bundle,
    prescribe_next_step,
    ratchet_compare,
)
from workshop.problem_generalizer import _coerce_finite_float, build_demo_problem_intake, generalize_problem

MCP_PROTOCOL_DEFAULT = "2024-11-05"
SUPPORTED_MCP_PROTOCOLS: tuple[str, ...] = (
    "2024-11-05",
    "2025-03-26",
    "2025-06-18",
)
SERVER_NAME = "specialist-workshop"
SERVER_VERSION = "1.0.0"
MAX_MCP_MESSAGE_BYTES = 16 * 1024 * 1024

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

TOOL_GENERALIZE_PROBLEM = "workshop_generalize_problem"
TOOL_DIAGNOSE_NEXT_STEP = "workshop_diagnose_and_next_step"
TOOL_CHECK_SECOND_VERIFIER = "workshop_check_second_verifier"
TOOL_RATCHET_COMPARE = "workshop_ratchet_compare"
TOOL_COMPILE_EDGE_BUNDLE = "workshop_compile_edge_bundle"
TOOL_UTILITY_GATE = "workshop_utility_gate"
TOOL_CONFORMAL_POWER_AND_ABSTAIN = "workshop_conformal_power_and_abstain"
TOOL_BALANCE_SFT_MIX = "workshop_balance_sft_mix"
TOOL_VERIFIER_GAP = "workshop_verifier_gap"
TOOL_READINESS_PREFLIGHT = "workshop_readiness_preflight"
TOOL_FIVE_WAY_BAKEOFF = "workshop_five_way_bakeoff"
TOOL_TRACE_LEDGER = "workshop_trace_ledger"
TOOL_INTEGRATION_GATE = "workshop_integration_gate"
TOOL_GUIDE_ME = "workshop_guide_me"
TOOL_PLANTED_FAULTS = "workshop_planted_faults"
TOOL_ABSTAIN_AUDIT = "workshop_abstain_audit"
TOOL_MENU_VS_FREE = "workshop_menu_vs_free"
TOOL_MULTI_HEAD_XRAY = "workshop_multi_head_xray"
TOOL_CONFORMAL_ACTION_RANK = "workshop_conformal_action_rank"

ALL_MCP_TOOL_NAMES: tuple[str, ...] = (
    TOOL_GENERALIZE_PROBLEM,
    TOOL_DIAGNOSE_NEXT_STEP,
    TOOL_CHECK_SECOND_VERIFIER,
    TOOL_RATCHET_COMPARE,
    TOOL_COMPILE_EDGE_BUNDLE,
    TOOL_UTILITY_GATE,
    TOOL_CONFORMAL_POWER_AND_ABSTAIN,
    TOOL_BALANCE_SFT_MIX,
    TOOL_VERIFIER_GAP,
    TOOL_READINESS_PREFLIGHT,
    TOOL_FIVE_WAY_BAKEOFF,
    TOOL_TRACE_LEDGER,
    TOOL_INTEGRATION_GATE,
    TOOL_GUIDE_ME,
    TOOL_PLANTED_FAULTS,
    TOOL_ABSTAIN_AUDIT,
    TOOL_MENU_VS_FREE,
    TOOL_MULTI_HEAD_XRAY,
    TOOL_CONFORMAL_ACTION_RANK,
)

_ROWS = {"type": "array", "items": {"type": "object"}}
_PROVENANCE = {"scope": {"type": "string"}, "dataset": {"type": "string"}}
_RECORD_INPUT = {
    "records": _ROWS,
    "records_path": {"type": "string", "description": "JSON or JSONL path."},
    "demo": {"type": "boolean"},
}

_RATE = {"type": "number", "minimum": 0, "maximum": 1}
_OPEN_RATE = {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}
_FAULT_OPTIONS = {"target_recall": _OPEN_RATE, "alpha": _OPEN_RATE, "max_false_stop_rate": _RATE}
_NONNEGATIVE = {"type": "number", "minimum": 0}
_COUNT = {"type": "integer", "minimum": 0}
_CLAIM_FIELDS = {
    "n_cases": {"type": "integer", "minimum": 1},
    "model_wins": _COUNT, "search_wins": _COUNT, "gbdt_wins": _COUNT,
    "min_cases": {"type": "integer", "minimum": 1},
    "z": {"type": "number", "exclusiveMinimum": 0},
}
_BAKEOFF_FIELDS = {
    "max_verifier_evals": _COUNT,
    "min_lift": _RATE,
    "max_deploy_vram_gb": _NONNEGATIVE,
    "arm5_deploy_vram_gb": _NONNEGATIVE,
    "distilled_student_vram_gb": _NONNEGATIVE,
    "max_cycle_cost_ratio": _NONNEGATIVE,
    "max_action_count_ratio": _NONNEGATIVE,
    "max_context_switches_ratio": _NONNEGATIVE,
    "baseline_budgets": {"type": "object"},
    "bootstrap_rounds": {"type": "integer", "minimum": 1},
    "seed": {"type": "integer"},
}

MCP_TOOLS_SPEC: tuple[dict[str, Any], ...] = (
    {
        "name": TOOL_GENERALIZE_PROBLEM,
        "description": "Map messy rows and costs to 1 of 7 canonical decision archetypes, audit group-split leakage, and emit an adapter.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal_summary": {"type": "string", "description": "1-sentence problem goal."},
                "sample_records": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Raw sample rows (dicts).",
                },
                "records_path": {"type": "string", "description": "Optional JSON or JSONL file path."},
                "outcome_field": {"type": "string"},
                "candidate_field": {"type": "string"},
                "baseline_field": {"type": "string"},
                "secondary_check_field": {"type": "string"},
                "group_hint": {"type": "string"},
                "slice_field": {"type": "string"},
                "mistake_costs": {
                    "type": "object",
                    "properties": {
                        "fp_cost": {"type": "number"},
                        "fn_cost": {"type": "number"},
                    },
                },
                "latency_budget_ms": {"type": "number"},
                "current_latency_ms": {"type": "number"},
                "has_second_check": {"type": "boolean"},
                "has_delayed_signal": {"type": "boolean"},
                "coordinate_error_bound": {"type": "number"},
                "include_full_records": {"type": "boolean"},
            },
        },
    },
    {
        "name": TOOL_DIAGNOSE_NEXT_STEP,
        "description": "Diagnose exact bottleneck and return 1 DO_THIS_NEXT action, BLOCKED_TRAPS, and verify_command (<400 tokens).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal_summary": {"type": "string"},
                "sample_records": {"type": "array", "items": {"type": "object"}},
                "records_path": {"type": "string"},
                "mistake_costs": {"type": "object"},
                "fp_cost": {"type": "number"},
                "fn_cost": {"type": "number"},
                "solve_threshold": {"type": "number"},
                "hard_slice": {"type": "string"},
                "empirical_coverage": {"type": "number"},
                "target_coverage": {"type": "number"},
                "latency_budget_ms": {"type": "number"},
                "current_latency_ms": {"type": "number"},
                "latency_c1_ms": {"type": "number"},
                "latency_c2_ms": {"type": "number"},
                "draw_audit": {"type": "object"},
                "pipeline_traces": {"type": "array", "items": {"type": "object"}},
                "scaling_rungs": {"type": "array", "items": {"type": "object"}},
                "ratchet_path": {"type": "string"},
            },
        },
    },
    {
        "name": TOOL_CHECK_SECOND_VERIFIER,
        "description": "Check if a proposed 2nd verifier/judge adds independent conditional evidence or burns correlated latency.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "observations": {
                    "type": "array",
                    "description": "Paired records with {y, c1, c2} or [y, c1, c2].",
                },
                "records_path": {"type": "string"},
                "fp_fn_ratio": {"type": "number"},
                "threshold_c1": {"type": "number"},
                "threshold_c2": {"type": "number"},
                "latency_c1_ms": {"type": "number"},
                "latency_c2_ms": {"type": "number"},
                "latency_cost_per_ms": {"type": "number"},
                "max_extra_latency_ms": {"type": "number"},
                "min_net_gain": {"type": "number"},
                "proposed_mode": {"type": "string", "enum": ["auto", "and_gate", "or_escalate"]},
            },
        },
    },
    {
        "name": TOOL_RATCHET_COMPARE,
        "description": "Compare before vs after on asymmetric decision cost, keyed draws, slice loss, and retention (ACCEPT vs REVERT_REGRESSION).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "before": {"type": "array", "items": {"type": "object"}},
                "after": {"type": "array", "items": {"type": "object"}},
                "before_path": {"type": "string"},
                "after_path": {"type": "string"},
                **_PROVENANCE,
                "ratchet_path": {"type": "string"},
                "fp_cost": {"type": "number"},
                "fn_cost": {"type": "number"},
                "solve_threshold": {"type": "number"},
                "max_forgetting_rate": {"type": "number"},
                "retention_floor": {"type": "number"},
                "max_slice_regression": {"type": "number"},
                "latency_budget_ms": {"type": "number"},
                "before_latency_ms": {"type": "number"},
                "after_latency_ms": {"type": "number"},
                "observed_parity_diff": {"type": "number"},
                "draw_audit": {"type": "object"},
                "candidate_label": {"type": "string"},
            },
        },
    },
    {
        "name": TOOL_COMPILE_EDGE_BUNDLE,
        "description": "Compile a FRONTIER_READY specialist to a C11/C99 native shared library (<=1e-12 parity) or #FAF8F4 pre-commit instrument.",
        "inputSchema": {
            "type": "object",
            "required": ["out_dir"],
            "properties": {
                "out_dir": {"type": "string"},
                "bundle_kind": {
                    "type": "string",
                    "enum": ["native_c_kernel", "precommit_instrument", "proof_carrying_policy"],
                },
                "weights_path": {"type": "string"},
                "weights_spec": {"type": "object"},
                "instrument_spec": {"type": "object"},
                "verified_policy_path": {"type": "string"},
                "ratchet_path": {"type": "string"},
                "require_frontier_ready": {"type": "boolean"},
                "backend": {"type": "string", "enum": ["auto", "accelerate_c11", "portable_c99"]},
                "batch_size": {"type": "integer"},
            },
        },
    },
    {
        "name": TOOL_UTILITY_GATE,
        "description": "Check verified picks, abstentions and call budgets before comparing paired costs and regret by group.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **_RECORD_INPUT,
                "alpha_max": {"type": "number"},
                "verifier_call_budget": {"type": "number"},
                "max_verified_pass_drop": {"type": "number"},
                "max_regret": {"type": "number"},
                "min_cost_saving": {"type": "number"},
                "bootstrap_rounds": {"type": "integer", "minimum": 1},
                "seed": {"type": "integer"},
            },
        },
    },
    {
        "name": TOOL_CONFORMAL_POWER_AND_ABSTAIN,
        "description": "Audit group support or fit an abstention threshold on calibration menus and evaluate on separate groups.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **_RECORD_INPUT,
                "n_groups": {"type": "integer", "minimum": 0},
                "alpha": {"type": "number"},
                "alpha_max": {"type": "number"},
                "target_rel_se": {"type": "number"},
                "score_mode": {"type": "string", "enum": ["auto", "raw_max", "margin_gap"]},
                "calibration_records": _ROWS,
                "eval_records": _ROWS,
            },
        },
    },
    {
        "name": TOOL_BALANCE_SFT_MIX,
        "description": "Report training mix dilution, stratified sample counts, duplication and numeric prompt risks.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **_RECORD_INPUT,
                "tier0_dilution_threshold": {"type": "number"},
                "target_weights": {"type": "object"},
                "total_samples": {"type": "integer", "minimum": 1},
                "seed": {"type": "integer"},
            },
        },
    },
    {
        "name": TOOL_VERIFIER_GAP,
        "description": "Compare fast, simulator and reference checks. Identify unsafe passes and separate benchmark compatibility from execution.",
        "inputSchema": {
            "type": "object",
            "properties": {**_RECORD_INPUT, "max_witnesses": {"type": "integer", "minimum": 0}},
        },
    },
    {
        "name": TOOL_READINESS_PREFLIGHT,
        "description": "Check input integrity, verifier recall, false vetoes and candidate coverage before training. Return every block in repair order.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **_RECORD_INPUT, "metrics": {"type": "object"}, "intake": {"type": "object"},
                **_PROVENANCE, "target_dataset": {"type": "string"}, "target_scope": {"type": "string"},
                **dict.fromkeys((*_METRICS, *_ALIASES, *_THRESHOLDS), _RATE),
            },
        },
    },
    {
        "name": TOOL_FIVE_WAY_BAKEOFF,
        "description": "Compare five search policies on paired groups under one verifier budget, plan cost limits and a deployment memory cap.",
        "inputSchema": {"type": "object", "properties": {**_RECORD_INPUT, **_BAKEOFF_FIELDS}},
    },
    {
        "name": TOOL_TRACE_LEDGER,
        "description": "Pair failures with verified repairs, isolate regressions, record impossible cases and audit model wins against search and tree baselines.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **_RECORD_INPUT, "max_repair_cost_ratio": _NONNEGATIVE,
                "claim_audit": {"type": "object", "properties": _CLAIM_FIELDS},
                **_CLAIM_FIELDS,
            },
        },
    },
    {
        "name": TOOL_INTEGRATION_GATE,
        "description": "Compare new solutions with costly errors, check changed branch coverage and plan bisection of a regressing PR stack.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **_RECORD_INPUT, "pr_stack": _ROWS, "case_deltas": _ROWS, "before": _ROWS, "after": _ROWS,
                "newly_solved": _COUNT, "new_high_cost_errors": _COUNT,
                "fp_cost": _NONNEGATIVE, "fn_cost": _NONNEGATIVE,
                "payload": {"type": "object"},
            },
        },
    },
    {
        "name": TOOL_GUIDE_ME,
        "description": "Start here with a goal or local file. Get one next command, blocked actions and a resumable playbook.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {"type": "string"}, "input": {"type": "string", "description": "CSV, JSON or JSONL path."},
                "records_path": {"type": "string"}, "state": {"type": "string"},
                "group_key": {"type": "string"}, "label_key": {"type": "string"},
                "baseline_key": {"type": "string"}, "scope": {"type": "string", "enum": list(SCOPES)},
                "fp_cost": {"type": "number", "exclusiveMinimum": 0},
                "fn_cost": {"type": "number", "exclusiveMinimum": 0},
                "run": {"type": "string", "enum": list(GATES)},
                "shell": {"type": "string", "enum": ["posix", "powershell"]},
            },
        },
    },
    {
        "name": TOOL_PLANTED_FAULTS,
        "description": "Bound recall by family from planted and caught counts with measurement_mode. "
                       "Attribute false stops on clean controls (planted=false) by stop_rule.",
        "inputSchema": {"type": "object", "properties": {**_RECORD_INPUT, **_FAULT_OPTIONS}},
    },
    {
        "name": TOOL_ABSTAIN_AUDIT,
        "description": "Audit operation_id and item_id rows with verified passes, named handoffs, "
                       "missing checks, false stops, oracle feasibility and hard violations.",
        "inputSchema": {"type": "object", "properties": _RECORD_INPUT},
    },
    {
        "name": TOOL_MENU_VS_FREE,
        "description": "Pair menu and free proposals by group_id and decision_id. Supply nested records, "
                       "two arrays or two paths. Off-menu proposals need verifier_ok.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **_RECORD_INPUT, "menu": _ROWS, "free": _ROWS,
                "menu_path": {"type": "string"}, "free_path": {"type": "string"},
                "solve_threshold": _NONNEGATIVE,
            },
        },
    },
    {
        "name": TOOL_MULTI_HEAD_XRAY,
        "description": "Audit coupled multi-head Brier, asymmetric cost, cross-head conflicts, "
                       "disguise traps, and marginal observation value across sealed groups.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **_RECORD_INPUT,
                "head_specs": _ROWS,
                "state_premasks": _ROWS,
                "cross_head_rules": _ROWS,
                "tier_keys": {"type": "array", "items": {"type": "string"}},
                "baseline_tier": {"type": "string"},
                "ordered_stages": {"type": "array", "items": {"type": "string"}},
                "disguise_slice": {"type": "string"},
                "bootstrap_rounds": {"type": "integer", "minimum": 1},
                "seed": {"type": "integer"},
            },
        },
    },
    {
        "name": TOOL_CONFORMAL_ACTION_RANK,
        "description": "Calibrate group-split multi-head conformal prediction sets on out-of-train val rows "
                       "and rank counterfactual interventions under coupled utility + worst-decile CVaR.",
        "inputSchema": {
            "type": "object",
            "properties": {
                **_RECORD_INPUT,
                "head_specs": _ROWS,
                "state_premasks": _ROWS,
                "cross_head_rules": _ROWS,
                "source_tier": {"type": "string"},
                "uncalibrated_tier": {"type": "string"},
                "alpha": _OPEN_RATE,
                "score_method": {"type": "string", "enum": ["lac", "aps"]},
                "cluster_correction": {"type": "boolean"},
                "interventions": _ROWS,
                "utility_matrix": {"type": "object"},
                "baseline_action": {"type": "string"},
                "switching_margin": _NONNEGATIVE,
                "cvar_alpha": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                "cvar_weight": _RATE,
                "max_cvar_drop": _NONNEGATIVE,
                "query_state": {"type": "object"},
                "disguise_slice": {"type": "string"},
                "bootstrap_rounds": {"type": "integer", "minimum": 2},
                "seed": {"type": "integer"},
            },
        },
    },
)


def _opt_num(args: Mapping[str, Any], key: str) -> float | None:
    if args.get(key) is None:
        return None
    return _coerce_finite_float(args[key], key)


def _req_num(args: Mapping[str, Any], key: str, default: float) -> float:
    if args.get(key) is None:
        return default
    return _coerce_finite_float(args[key], key)


def _load_problem_input(path: str) -> dict[str, Any]:
    """Accept a problem envelope, a list of observations or a single menu."""
    data = load_records_or_json_path(path)
    if isinstance(data, dict):
        if "records" in data and "sample_records" not in data:
            data["sample_records"] = data.pop("records")
        if "sample_records" in data or not any(
            key in data for key in ("candidate_losses", "candidate_menu", "menu", "candidates")
        ):
            return data
    return {"sample_records": _record_rows(data)}


def _tool_rows(args: Mapping[str, Any], demo: Any = None) -> list[dict[str, Any]]:
    if sum([bool(args.get("demo")), args.get("records") is not None, bool(args.get("records_path"))]) != 1:
        raise ValueError("Provide exactly one of records, records_path or demo")
    if args.get("demo"):
        return demo()
    if args.get("records_path"):
        return _record_rows(load_records_or_json_path(args["records_path"]))
    return _record_rows(args["records"])


def _group_ids(records: Sequence[Mapping[str, Any]]) -> set[str]:
    groups = set()
    for row in records:
        key = row.get("group_id")
        if type(key) not in (str, int) or not str(key).strip():
            raise ValueError("Each calibration or evaluation row needs a group_id")
        groups.add(str(key).strip())
    return groups


def _power_and_abstain(args: dict[str, Any]) -> dict[str, Any]:
    from workshop.abstain_sink import AbstainSinkCalibrator, build_demo_abstain_sink_dataset
    from workshop.conformal import conformal_group_power_audit

    alpha = args.get("alpha_max", args.get("alpha", 0.05))
    target = args.get("target_rel_se", 0.25)
    evaluation = args.get("eval_records")
    if "n_groups" in args:
        if any(k in args for k in ("records", "records_path", "calibration_records", "eval_records")) or args.get("demo"):
            raise ValueError("Use n_groups alone for a power audit or supply calibration records")
        return conformal_group_power_audit(args["n_groups"], alpha, target).to_dict()
    if "calibration_records" in args:
        if "records" in args:
            raise ValueError("Provide just one calibration pool")
        args["records"] = args["calibration_records"]
    if args.get("demo"):
        if evaluation is not None or "records" in args or args.get("records_path"):
            raise ValueError("Use demo without external records")
        calibration, evaluation = build_demo_abstain_sink_dataset()
    else:
        calibration = _tool_rows(args)
    groups = _group_ids(calibration)
    if evaluation is None and not any("scores" in r for r in calibration):
        return conformal_group_power_audit(len(groups), alpha, target).to_dict()
    sink = AbstainSinkCalibrator(
        alpha_max=alpha, target_rel_se=target, score_mode=args.get("score_mode", "auto")
    ).fit(calibration)
    if evaluation is None:
        return {"power_audit": sink.power_audit.to_dict(), "score_mode": sink.score_mode,
                "s_abstain": None if sink.power_audit.degenerate_full_set else sink.s_abstain}
    evaluation = _record_rows(evaluation)
    if groups & _group_ids(evaluation):
        raise ValueError("Use disjoint calibration and evaluation groups")
    return sink.evaluate(evaluation).to_dict()


def _diagnostic_input(args: Mapping[str, Any], demo: Any, *, row_keys: tuple[str, ...] = ()) -> dict[str, Any]:
    """Read a document or rows once without mutating caller's dict. Explicit thresholds override file settings."""
    args = dict(args)
    use_demo = args.pop("demo", False)
    if type(use_demo) is not bool:
        raise ValueError("demo must be a boolean")
    if use_demo + ("records_path" in args) + ("records" in args) > 1:
        raise ValueError("Choose one of demo, records_path or records")
    if use_demo:
        data = demo()
    elif "records_path" in args:
        path = args.pop("records_path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("records_path must be a nonempty path")
        data = load_records_or_json_path(path)
    else:
        return args
    # A single JSONL line may itself be a summary or a full trial document.
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        if data[0].keys() & {"records", "metrics", "intake", "claim_audit", "n_cases", "pr_stack", *_METRICS, *_ALIASES}:
            data = data[0]
    if isinstance(data, list):
        data = {"records": data}
    elif not isinstance(data, dict):
        raise ValueError("Expected a JSON object or array of records")
    elif data.keys() & {"group_id", "menu_has_valid_candidate", *row_keys} and "records" not in data:
        data = {"records": [data]}
    evidence = {*_METRICS, *_ALIASES, "pr_stack", "case_deltas", "newly_solved", "new_high_cost_errors", "before", "after"}
    if data.keys() & args.keys() & evidence:
        raise ValueError("Provide observations inline or by file or demo, only once")
    if args.keys() & {"claim_audit", "n_cases", "model_wins", "search_wins", "gbdt_wins"}:
        # Never combine observed wins from two different trials.
        for key in ("claim_audit", "n_cases", "model_wins", "search_wins", "gbdt_wins"):
            data.pop(key, None)
    return {**data, **args}


def _ledger_result(args: dict[str, Any], out_dir: str | None) -> dict[str, Any]:
    from workshop.trace_ledger import (
        audit_repair_claim, build_demo_trace_ledger_payload, compile_trace_ledger, write_trace_ledger_outputs,
    )

    data = _diagnostic_input(args, build_demo_trace_ledger_payload)
    audit = None
    if "claim_audit" in data or _CLAIM_FIELDS.keys() & data.keys():
        claim = data.get("claim_audit", {})
        if not isinstance(claim, Mapping) or claim.keys() - _CLAIM_FIELDS.keys():
            raise ValueError("claim_audit must be an object with valid audit fields")
        direct = {key: data[key] for key in _CLAIM_FIELDS if key in data}
        # A new trial must supply its own wins, never inherit the demo baselines.
        if direct.keys() & {"n_cases", "model_wins", "search_wins", "gbdt_wins"}:
            claim = {}
        claim = {**claim, **direct}
        if "n_cases" not in claim or "model_wins" not in claim:
            raise ValueError("claim_audit requires n_cases and model_wins")
        audit = audit_repair_claim(**claim).to_dict()

    result = {}
    if "records" in data:
        report = compile_trace_ledger(
            data["records"], max_repair_cost_ratio=data.get("max_repair_cost_ratio", 1.25),
        )
        result = report.to_dict()
        if out_dir:
            write_trace_ledger_outputs(report, out_dir, claim_audit=audit)
    elif audit is None or out_dir or "max_repair_cost_ratio" in data:
        raise ValueError("Provide trace records for compilation or a standalone claim audit")
    if audit is not None:
        result["claim_audit"] = audit
    return result


def _run_diagnostic(tool: str, args: dict[str, Any], *, out_dir: str | None = None) -> dict[str, Any]:
    """Share the CLI and MCP input formats. Only the CLI supplies an output directory."""
    if tool == TOOL_PLANTED_FAULTS:
        from workshop.planted_fault_gate import build_demo_planted_fault_records, evaluate_planted_fault_gate

        data = _diagnostic_input(args, build_demo_planted_fault_records, row_keys=("family", "planted"))
        if "records" not in data or data.keys() - {"records", *_FAULT_OPTIONS}:
            raise ValueError("Provide fault records and optional recall, alpha and false-stop thresholds")
        return evaluate_planted_fault_gate(**data).to_dict()

    if tool == TOOL_ABSTAIN_AUDIT:
        from workshop.abstain_taxonomy import audit_abstain_taxonomy, build_demo_abstain_records

        data = _diagnostic_input(args, build_demo_abstain_records, row_keys=("operation_id",))
        if data.keys() != {"records"}:
            raise ValueError("Provide item records, records_path or demo")
        return audit_abstain_taxonomy(data["records"]).to_dict()

    if tool == TOOL_MENU_VS_FREE:
        from workshop.menu_vs_free import build_demo_menu_vs_free_records, compare_menu_vs_free, split_paired_records

        if "menu_path" in args or "free_path" in args:
            if any(not isinstance(args.get(key), str) or not args[key].strip() for key in ("menu_path", "free_path")):
                raise ValueError("Provide both menu_path (--menu) and free_path (--free)")
            if args.pop("demo", False) is not False or args.keys() - {"menu_path", "free_path", "solve_threshold"}:
                raise ValueError("Provide two distinct paths without other observations")
            if Path(args["menu_path"]).samefile(args["free_path"]):
                raise ValueError("Menu and free inputs must be different files")
            data = {key: _record_rows(load_records_or_json_path(args[key + "_path"])) for key in ("menu", "free")}
            data["solve_threshold"] = args.get("solve_threshold", 0.5)
        else:
            if args.keys() & {"menu", "free"} and ("records_path" in args or "records" in args):
                raise ValueError("Choose paired records or separate menu and free arrays")
            data = _diagnostic_input(args, build_demo_menu_vs_free_records)
        threshold = data.pop("solve_threshold", 0.5)
        if data.keys() == {"records"}:
            menu, free = split_paired_records(data["records"])
        elif data.keys() == {"menu", "free"}:
            menu, free = data["menu"], data["free"]
        else:
            raise ValueError("Provide paired records or separate menu and free arrays")
        return compare_menu_vs_free(menu, free, solve_threshold=threshold).to_dict()

    if tool == TOOL_READINESS_PREFLIGHT:
        from workshop.readiness_preflight import build_demo_readiness_preflight_intake, readiness_receipt

        if not isinstance(args, dict):
            raise TypeError("readiness preflight arguments must be a dictionary")
        fields = (*_PROVENANCE, "target_scope", "target_dataset")
        provenance = {key: args.pop(key) for key in fields if key in args}
        data = _diagnostic_input(args, build_demo_readiness_preflight_intake)
        return readiness_receipt(data, **provenance)

    if tool == TOOL_FIVE_WAY_BAKEOFF:
        from workshop.five_way_bakeoff import build_demo_five_way_bakeoff_payload, evaluate_five_way_bakeoff

        data = _diagnostic_input(args, build_demo_five_way_bakeoff_payload)
        if "records" not in data:
            raise ValueError("Provide records, records_path or demo")
        options = {key: data[key] for key in _BAKEOFF_FIELDS if key in data}
        return evaluate_five_way_bakeoff(data["records"], **options).to_dict()

    if tool == TOOL_TRACE_LEDGER:
        return _ledger_result(args, out_dir)

    if tool == TOOL_INTEGRATION_GATE:
        from workshop.integration_gate import _payload, build_demo_integration_gate_payload, evaluate_integration_gate

        data = _diagnostic_input(args, build_demo_integration_gate_payload)
        options = {key: data.pop(key) for key in ("fp_cost", "fn_cost") if key in data}
        for key in ("records", "payload"):
            if key in data:
                if len(data) != 1:
                    raise ValueError("Provide a single integration payload")
                data = data[key]
                break
        manifest = _payload(data)
        for key in ("fp_cost", "fn_cost"):
            if key in manifest:
                options.setdefault(key, manifest[key])
        return evaluate_integration_gate(manifest, **options).to_dict()

    if tool == TOOL_MULTI_HEAD_XRAY:
        from workshop.multi_head_diagnostics import (
            build_demo_multi_head_payload,
            evaluate_multi_head_bakeoff,
            price_observation_bundles,
        )

        data = _diagnostic_input(args, build_demo_multi_head_payload)
        if "records" not in data or "head_specs" not in data or data["records"] is None or data["head_specs"] is None:
            raise ValueError("Provide head_specs and records, records_path or demo")
        b_rounds = int(data["bootstrap_rounds"]) if data.get("bootstrap_rounds") is not None else 500
        b_seed = int(data["seed"]) if data.get("seed") is not None else 17
        disg_slice = str(data.get("disguise_slice") or "disguised_look")
        base_tier = str(data.get("baseline_tier") or "tier1_lookup")
        bakeoff_rep = evaluate_multi_head_bakeoff(
            data["records"],
            data["head_specs"],
            tier_keys=data.get("tier_keys") or (),
            baseline_tier=base_tier,
            state_premasks=data.get("state_premasks") or (),
            cross_head_rules=data.get("cross_head_rules") or (),
            disguise_slice=disg_slice,
            bootstrap_rounds=b_rounds,
            seed=b_seed,
        ).to_dict()
        stages = data.get("ordered_stages")
        if stages:
            raw_labels = data.get("stage_labels")
            stage_labels = dict(raw_labels) if isinstance(raw_labels, Mapping) else None
            bakeoff_rep["observation_pricing"] = price_observation_bundles(
                data["records"],
                data["head_specs"],
                ordered_stages=stages,
                stage_labels=stage_labels,
                disguise_slice=disg_slice,
                bootstrap_rounds=b_rounds,
                seed=b_seed,
            ).to_dict()
        return bakeoff_rep

    if tool == TOOL_CONFORMAL_ACTION_RANK:
        from workshop.multi_head_diagnostics import (
            _extract_row_tier_probs,
            _has_any_split_field,
            _normalize_split_bucket,
            _require_finite,
            _require_str,
            _select_eval_cohort,
            build_demo_conformal_action_payload,
            evaluate_intervention_policy,
            evaluate_multi_head_conformal,
            fit_multi_head_conformal_calibrator,
            predict_multi_head_conformal_sets,
            rank_counterfactual_interventions,
        )

        def _strict_int(val: Any, name: str) -> int:
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{name} must be an integer, got {val!r}")
            return val

        def _opt_str(val: Any, name: str, default: str | None = None) -> str | None:
            if val is None:
                return default
            return _require_str(val, name)

        data = _diagnostic_input(args, build_demo_conformal_action_payload)
        records = data.get("records")
        head_specs = data.get("head_specs")
        if not records or not head_specs:
            raise ValueError("Provide head_specs and records, records_path or demo")

        # Validate zero group overlap across all splits first.
        eval_rows, _, _, _ = _select_eval_cohort(records)
        has_splits = _has_any_split_field(records)
        if not has_splits:
            raise ValueError(
                "workshop_conformal_action_rank requires explicit 'split' tags with out-of-train 'val' calibration rows"
            )
        cal_pool = [
            r
            for idx, r in enumerate(records)
            if _normalize_split_bucket(r.get("split"), idx, has_explicit_splits=True) in ("train", "val")
        ]

        source_tier = _opt_str(data.get("source_tier"), "source_tier", None)
        if source_tier is None and isinstance(records[0], Mapping):
            t_map = records[0].get("tiers")
            if isinstance(t_map, Mapping) and t_map:
                source_tier = list(t_map.keys())[-1]

        alpha_val = _require_finite(data["alpha"], "alpha") if data.get("alpha") is not None else 0.10
        score_method = _opt_str(data.get("score_method"), "score_method", "lac") or "lac"
        premasks = data.get("state_premasks") or ()
        cross_rules = data.get("cross_head_rules") or ()
        disg_slice = _opt_str(data.get("disguise_slice"), "disguise_slice", "disguised_look") or "disguised_look"
        b_rounds = (
            _strict_int(data["bootstrap_rounds"], "bootstrap_rounds")
            if data.get("bootstrap_rounds") is not None
            else 500
        )
        b_seed = _strict_int(data["seed"], "seed") if data.get("seed") is not None else 19
        cluster_corr = data.get("cluster_correction")
        if cluster_corr is None:
            cluster_corr = False
        elif not isinstance(cluster_corr, bool):
            raise ValueError(f"cluster_correction must be a boolean, got {cluster_corr!r}")

        calibrator = fit_multi_head_conformal_calibrator(
            cal_pool,
            head_specs,
            source_tier=source_tier,
            alpha=alpha_val,
            score_method=score_method,
            state_premasks=premasks,
            cross_head_rules=cross_rules,
            cluster_correction=cluster_corr,
        )
        uncal_tier = _opt_str(data.get("uncalibrated_tier"), "uncalibrated_tier", None)
        conf_audit = evaluate_multi_head_conformal(
            records,
            calibrator,
            head_specs,
            tier_key=source_tier,
            uncalibrated_tier=uncal_tier,
            disguise_slice=disg_slice,
        )

        out_payload: dict[str, Any] = {
            "conformal_calibrator": calibrator.to_dict(),
            "conformal_audit": conf_audit.to_dict(),
        }

        interventions = data.get("interventions")
        utility_matrix = data.get("utility_matrix")
        if bool(interventions) != bool(utility_matrix):
            raise ValueError(
                "Provide both 'interventions' and 'utility_matrix' together for counterfactual action ranking"
            )
        margin_val = (
            _require_finite(data["switching_margin"], "switching_margin")
            if data.get("switching_margin") is not None
            else 0.03
        )
        cvar_alpha_val = (
            _require_finite(data["cvar_alpha"], "cvar_alpha")
            if data.get("cvar_alpha") is not None
            else 0.10
        )
        cvar_weight_val = (
            _require_finite(data["cvar_weight"], "cvar_weight")
            if data.get("cvar_weight") is not None
            else 0.25
        )
        max_cvar_drop_val = (
            _require_finite(data["max_cvar_drop"], "max_cvar_drop")
            if data.get("max_cvar_drop") is not None
            else None
        )
        base_act = _opt_str(data.get("baseline_action"), "baseline_action", None)

        if interventions and utility_matrix:
            pol_rep = evaluate_intervention_policy(
                records,
                head_specs,
                interventions,
                utility_matrix,
                source_tier=source_tier,
                baseline_action=base_act,
                switching_margin=margin_val,
                cvar_alpha=cvar_alpha_val,
                cvar_weight=cvar_weight_val,
                max_cvar_drop=max_cvar_drop_val,
                state_premasks=premasks,
                cross_head_rules=cross_rules,
                disguise_slice=disg_slice,
                bootstrap_rounds=b_rounds,
                seed=b_seed,
            )
            out_payload["intervention_policy"] = pol_rep.to_dict()

        raw_q = data.get("query_state")
        if raw_q is not None and not isinstance(raw_q, Mapping):
            raise ValueError("query_state must be a mapping/object when provided")
        query_row = (
            raw_q
            if isinstance(raw_q, Mapping)
            else next((r for r in eval_rows if r.get("is_disguised")), eval_rows[0])
        )
        q_feats = query_row.get("features") if isinstance(query_row.get("features"), Mapping) else {}
        q_tiers = query_row.get("tiers")
        q_act_probs = query_row.get("action_probs") if isinstance(query_row.get("action_probs"), Mapping) else None
        has_q_tier_match = source_tier is not None and (
            (isinstance(q_tiers, Mapping) and source_tier in q_tiers)
            or isinstance(query_row.get(source_tier), Mapping)
        )
        if has_q_tier_match:
            q_probs = _extract_row_tier_probs(query_row, source_tier, "query_state")
        elif any(isinstance(query_row.get(k), Mapping) for k in ("probs", "predictions")) or (
            isinstance(q_tiers, Mapping) and len(q_tiers) == 1
        ):
            q_probs = _extract_row_tier_probs(query_row, None, "query_state")
        else:
            q_probs = None

        if raw_q is not None and q_probs is None and q_act_probs is None:
            raise ValueError("Explicit query_state missing valid probability forecast ('probs', 'predictions', 'tiers', or 'action_probs')")

        if isinstance(q_probs, Mapping) or isinstance(q_act_probs, Mapping):
            sample_dec: dict[str, Any] = {
                "case_id": query_row.get("case_id", "query_state"),
            }
            if isinstance(q_probs, Mapping):
                sample_dec["conformal_sets"] = predict_multi_head_conformal_sets(
                    q_probs,
                    calibrator,
                    head_specs,
                    state_features=q_feats,
                )
            if interventions and utility_matrix:
                sample_dec["action_ranking"] = rank_counterfactual_interventions(
                    head_specs,
                    interventions,
                    utility_matrix,
                    state_features=q_feats,
                    base_probs=q_probs,
                    action_probs=q_act_probs,
                    baseline_action=base_act,
                    switching_margin=margin_val,
                    cvar_alpha=cvar_alpha_val,
                    cvar_weight=cvar_weight_val,
                    max_cvar_drop=max_cvar_drop_val,
                    state_premasks=premasks,
                    cross_head_rules=cross_rules,
                ).to_dict()
            out_payload["sample_state_decision"] = sample_dec

        return out_payload

    raise ValueError(f"Unknown diagnostic {tool!r}")


def _run_ratchet(args: Mapping[str, Any]) -> dict[str, Any]:
    from workshop.next_step_advisor import _reserved_panel, verify_panel_observations

    dataset = args.get("dataset")
    require_distinct_output(args.get("ratchet_path"), dataset, args.get("before_path"), args.get("after_path"))
    reference = None
    if dataset and Path(dataset).suffix.lower() in {".csv", ".jsonl", ".json"}:
        source, reference, _ = read_dataset(dataset, args.get("scope"))
    else:
        source = DatasetScope.from_path(args.get("scope"), dataset)

    def panel(name: str):
        rows = args.get(name)
        path = args.get(name + "_path")
        if path:
            if rows is not None:
                raise ValueError(f"Provide {name} or {name}_path, not both")
            rows = load_records_or_json_path(path)
        if isinstance(rows, Mapping):
            source.check_metadata(rows)
            if _reserved_panel(rows):
                raise ScopeMismatchError("A reserved panel cannot drive a development ratchet.")
        return _record_rows(rows) if rows is not None else None

    before_rows, after_rows = panel("before"), panel("after")
    if after_rows is None:
        raise ValueError("provide after records list or after_path")
    if reference is not None:
        verify_panel_observations(reference, before_rows, after_rows)
    rep = ratchet_compare(
        before_rows,
        after_rows,
        provenance=source,
        ratchet_path=args.get("ratchet_path"),
        fp_cost=_opt_num(args, "fp_cost"),
        fn_cost=_opt_num(args, "fn_cost"),
        solve_threshold=_opt_num(args, "solve_threshold"),
        max_forgetting_rate=_opt_num(args, "max_forgetting_rate"),
        retention_floor=_opt_num(args, "retention_floor"),
        max_slice_regression=_opt_num(args, "max_slice_regression"),
        latency_budget_ms=_opt_num(args, "latency_budget_ms"),
        before_latency_ms=_opt_num(args, "before_latency_ms"),
        after_latency_ms=_opt_num(args, "after_latency_ms"),
        max_parity_diff=_req_num(args, "max_parity_diff", 1e-12),
        observed_parity_diff=_opt_num(args, "observed_parity_diff"),
        draw_audit=args.get("draw_audit"),
        candidate_label=str(args.get("candidate_label", "candidate")),
    )
    return rep.to_dict()


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _mcp_tool_result(payload: Mapping[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    compact_text = json.dumps(payload, sort_keys=True, allow_nan=False)
    return {
        "content": [{"type": "text", "text": compact_text}],
        "structuredContent": dict(payload),
        "isError": is_error,
    }


class WorkshopMCPServer:
    """Stateful-capable zero-dependency JSON-RPC 2.0 MCP server for Specialist Workshop."""

    def __init__(self) -> None:
        self.initialized = False

    def dispatch_tool(self, tool_name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        args = dict(arguments)
        if tool_name == TOOL_GUIDE_ME:
            for alias in ("input", "records_path"):
                if alias in args:
                    if "input_path" in args:
                        raise ValueError("Provide one input file")
                    args["input_path"] = args.pop(alias)
            return guide_me(**args)

        if tool_name in (TOOL_GENERALIZE_PROBLEM, TOOL_DIAGNOSE_NEXT_STEP):
            path = args.pop("records_path", None)
            if "records" in args and not args.get("sample_records"):
                args["sample_records"] = args.pop("records")
            if path and not args.get("sample_records"):
                data = _load_problem_input(str(path))
                data.update({k: v for k, v in args.items() if v is not None})
                args = data

        if tool_name == TOOL_GENERALIZE_PROBLEM:
            include_full = bool(args.pop("include_full_records", False))
            report = generalize_problem(args)
            return report.to_dict(include_records=True) if include_full else report.compact_dict()

        if tool_name == TOOL_DIAGNOSE_NEXT_STEP:
            rx = prescribe_next_step(
                args,
                fp_cost=_opt_num(args, "fp_cost"),
                fn_cost=_opt_num(args, "fn_cost"),
                solve_threshold=_opt_num(args, "solve_threshold"),
                hard_slice=str(args["hard_slice"]) if args.get("hard_slice") else None,
                empirical_coverage=_opt_num(args, "empirical_coverage"),
                target_coverage=_opt_num(args, "target_coverage"),
                latency_budget_ms=_opt_num(args, "latency_budget_ms"),
                current_latency_ms=_opt_num(args, "current_latency_ms"),
                ratchet_path=args.get("ratchet_path"),
            )
            return rx.to_dict()

        if tool_name == TOOL_CHECK_SECOND_VERIFIER:
            obs = args.get("observations")
            if obs is None and args.get("records_path"):
                loaded = load_records_or_json_path(str(args["records_path"]))
                obs = loaded.get("observations") if isinstance(loaded, Mapping) else loaded
            if obs is None:
                raise ValueError("provide observations list or records_path")
            return check_second_verifier(
                obs,
                fp_fn_ratio=_req_num(args, "fp_fn_ratio", 1.0),
                threshold_c1=_req_num(args, "threshold_c1", 0.5),
                threshold_c2=_req_num(args, "threshold_c2", 0.5),
                latency_c1_ms=_req_num(args, "latency_c1_ms", 10.0),
                latency_c2_ms=_req_num(args, "latency_c2_ms", 10.0),
                latency_cost_per_ms=_req_num(args, "latency_cost_per_ms", 0.0),
                max_extra_latency_ms=_opt_num(args, "max_extra_latency_ms"),
                min_net_gain=_req_num(args, "min_net_gain", 0.0),
                proposed_mode=str(args.get("proposed_mode", "auto")),
                n_resamples=int(args.get("n_resamples", 1000)),
                seed=int(args.get("seed", 17)),
                include_full_report=bool(args.get("include_full_report", False)),
            )

        if tool_name == TOOL_RATCHET_COMPARE:
            if args.get("after") is None and not args.get("after_path"):
                raise ValueError("provide after records list or after_path")
            return _run_ratchet(args)

        if tool_name == TOOL_COMPILE_EDGE_BUNDLE:
            out_dir = args.get("out_dir")
            if not out_dir or not str(out_dir).strip():
                raise ValueError("out_dir is required for workshop_compile_edge_bundle")
            return compile_advisor_edge_bundle(
                out_dir=str(out_dir),
                bundle_kind=str(args.get("bundle_kind", "native_c_kernel")),
                weights_spec=args.get("weights_spec"),
                weights_path=args.get("weights_path"),
                instrument_spec=args.get("instrument_spec"),
                verified_policy_path=args.get("verified_policy_path"),
                verified_policy_dict=args.get("verified_policy_dict"),
                ratchet_path=args.get("ratchet_path"),
                require_frontier_ready=bool(args.get("require_frontier_ready", False)),
                backend=str(args.get("backend", "auto")),
                batch_size=int(args.get("batch_size", 8)),
            )

        if tool_name == TOOL_UTILITY_GATE:
            from workshop.lexicographic_gate import build_demo_utility_gate_records, evaluate_lexicographic_utility_gate

            return evaluate_lexicographic_utility_gate(
                _tool_rows(args, build_demo_utility_gate_records),
                alpha_max=_req_num(args, "alpha_max", 0.05),
                verifier_call_budget=_opt_num(args, "verifier_call_budget"),
                max_verified_pass_drop=_req_num(args, "max_verified_pass_drop", 0.0),
                max_regret=_opt_num(args, "max_regret"),
                min_cost_saving=_req_num(args, "min_cost_saving", 0.0),
                bootstrap_rounds=args.get("bootstrap_rounds", 2000),
                seed=args.get("seed", 17),
            ).to_dict()

        if tool_name == TOOL_CONFORMAL_POWER_AND_ABSTAIN:
            return _power_and_abstain(args)

        if tool_name == TOOL_BALANCE_SFT_MIX:
            from workshop.posttrain_mix import build_demo_dilution_dataset, diagnose_and_balance_sft_mix

            return diagnose_and_balance_sft_mix(
                _tool_rows(args, build_demo_dilution_dataset),
                tier0_dilution_threshold=_req_num(args, "tier0_dilution_threshold", 0.90),
                target_weights=args.get("target_weights"),
                total_samples=args.get("total_samples"),
                seed=args.get("seed", 17),
            ).summary_dict()

        if tool_name == TOOL_VERIFIER_GAP:
            from workshop.verifier_alignment import audit_verifier_alignment, build_demo_verifier_alignment_records

            return audit_verifier_alignment(
                _tool_rows(args, build_demo_verifier_alignment_records),
                max_witnesses=args.get("max_witnesses", 5),
            ).to_dict()

        if tool_name in (
            TOOL_READINESS_PREFLIGHT, TOOL_FIVE_WAY_BAKEOFF, TOOL_TRACE_LEDGER, TOOL_INTEGRATION_GATE,
            TOOL_PLANTED_FAULTS, TOOL_ABSTAIN_AUDIT, TOOL_MENU_VS_FREE, TOOL_MULTI_HEAD_XRAY,
            TOOL_CONFORMAL_ACTION_RANK,
        ):
            return _run_diagnostic(tool_name, args)

        raise KeyError(f"Unknown tool: {tool_name!r}")

    def handle_message(self, message: Any) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Process a single JSON-RPC 2.0 request/notification or a batch list."""
        if isinstance(message, list):
            if not message:
                return _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "Empty JSON-RPC batch")
            responses = []
            for item in message:
                resp = self._handle_single(item)
                if resp is not None:
                    responses.append(resp)
            return responses if responses else None
        return self._handle_single(message)

    def _handle_single(self, req: Any) -> dict[str, Any] | None:
        if not isinstance(req, Mapping):
            return _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "Request must be a JSON object")

        is_notification = "id" not in req
        req_id = req.get("id")
        if req.get("jsonrpc") != "2.0":
            return _jsonrpc_error(req_id, JSONRPC_INVALID_REQUEST, "jsonrpc version must be '2.0'")

        method = req.get("method")
        if not isinstance(method, str) or not method.strip():
            return _jsonrpc_error(req_id, JSONRPC_INVALID_REQUEST, "method must be a non-empty string")

        raw_params = req.get("params")
        if raw_params is None:
            params: Mapping[str, Any] = {}
        elif isinstance(raw_params, Mapping):
            params = raw_params
        else:
            if is_notification:
                return None
            return _jsonrpc_error(req_id, JSONRPC_INVALID_PARAMS, "params must be an object")

        if method == "notifications/initialized" or (is_notification and method.startswith("notifications/")):
            self.initialized = True
            return None

        if method == "initialize":
            client_proto = str(params.get("protocolVersion", MCP_PROTOCOL_DEFAULT))
            negotiated = (
                client_proto if client_proto in SUPPORTED_MCP_PROTOCOLS else MCP_PROTOCOL_DEFAULT
            )
            self.initialized = True
            result = {
                "protocolVersion": negotiated,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": (
                    "Start with workshop_guide_me for one next command. For detailed diagnostics use "
                    "(1) workshop_generalize_problem on raw rows/costs, "
                    "(2) workshop_diagnose_and_next_step for 1 DO_THIS_NEXT + BLOCKED_TRAPS, "
                    "(3) workshop_ratchet_compare to reject hidden cost or retention regressions."
                ),
            }
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "ping":
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            result = {"tools": list(MCP_TOOLS_SPEC)}
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": result}

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or tool_name not in ALL_MCP_TOOL_NAMES:
                if is_notification:
                    return None
                return _jsonrpc_error(
                    req_id,
                    JSONRPC_INVALID_PARAMS,
                    f"Unknown MCP tool {tool_name!r}; expected one of {list(ALL_MCP_TOOL_NAMES)}",
                )
            tool_args = params.get("arguments")
            if tool_args is None:
                tool_args = {}
            if not isinstance(tool_args, Mapping):
                if is_notification:
                    return None
                return _jsonrpc_error(
                    req_id, JSONRPC_INVALID_PARAMS, "tools/call arguments must be an object"
                )
            try:
                output = self.dispatch_tool(tool_name, tool_args)
                res = _mcp_tool_result(output, is_error=False)
            except ScopeMismatchError as exc:
                res = _mcp_tool_result({**exc.to_dict(), "tool": tool_name}, is_error=True)
            except Exception as exc:
                res = _mcp_tool_result(
                    {"error": type(exc).__name__, "message": str(exc), "tool": tool_name},
                    is_error=True,
                )
            return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": res}

        if is_notification:
            return None
        return _jsonrpc_error(req_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method!r}")


def _write_response(stdout: BinaryIO, payload: Any, *, use_content_length: bool) -> None:
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True, allow_nan=False).encode(
        "utf-8"
    )
    if use_content_length:
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stdout.write(header)
        stdout.write(encoded)
    else:
        stdout.write(encoded + b"\n")
    stdout.flush()


def serve_stdio(
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    *,
    server: WorkshopMCPServer | None = None,
) -> int:
    """Serve JSON-RPC 2.0 MCP over stdio supporting both newline and Content-Length framing."""
    in_stream = stdin if stdin is not None else sys.stdin.buffer
    out_stream = stdout if stdout is not None else sys.stdout.buffer
    mcp = server if server is not None else WorkshopMCPServer()

    while True:
        raw_line = in_stream.readline()
        if not raw_line:
            break
        stripped = raw_line.strip()
        if not stripped:
            continue

        use_content_length = False
        is_header_block = (
            not stripped.startswith((b"{", b"["))
            and b":" in stripped
            and stripped.split(b":", 1)[0].strip().lower() in (b"content-length", b"content-type")
        )
        if is_header_block:
            use_content_length = True
            headers: dict[bytes, bytes] = {}
            cur_hdr = stripped
            while True:
                if b":" in cur_hdr:
                    hk, hv = cur_hdr.split(b":", 1)
                    headers[hk.strip().lower()] = hv.strip()
                nxt = in_stream.readline()
                if not nxt or nxt in (b"\r\n", b"\n"):
                    break
                cur_hdr = nxt.strip()

            if b"content-length" not in headers:
                _write_response(
                    out_stream,
                    _jsonrpc_error(None, JSONRPC_PARSE_ERROR, "Missing Content-Length header"),
                    use_content_length=True,
                )
                continue
            try:
                byte_count = int(headers[b"content-length"])
            except ValueError:
                _write_response(
                    out_stream,
                    _jsonrpc_error(None, JSONRPC_PARSE_ERROR, "Invalid Content-Length header"),
                    use_content_length=True,
                )
                break
            if byte_count < 0 or byte_count > MAX_MCP_MESSAGE_BYTES:
                _write_response(
                    out_stream,
                    _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "Content-Length out of bounds"),
                    use_content_length=True,
                )
                break
            body = in_stream.read(byte_count)
            if len(body) < byte_count:
                break
        else:
            if len(stripped) > MAX_MCP_MESSAGE_BYTES:
                _write_response(
                    out_stream,
                    _jsonrpc_error(None, JSONRPC_INVALID_REQUEST, "Message exceeds 16MB limit"),
                    use_content_length=False,
                )
                continue
            body = stripped

        try:
            decoded = body.decode("utf-8")
            parsed = json.loads(decoded, parse_constant=_reject_non_finite_json, parse_float=_parse_json_float)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            _write_response(
                out_stream,
                _jsonrpc_error(None, JSONRPC_PARSE_ERROR, f"Parse error: {exc}"),
                use_content_length=use_content_length,
            )
            continue

        response = mcp.handle_message(parsed)
        if response is not None:
            _write_response(out_stream, response, use_content_length=use_content_length)

    return 0


def run_mcp_self_test() -> dict[str, Any]:
    """Execute a complete stdio JSON-RPC 2.0 round-trip across initialize, tools/list, and every tool."""
    demo_intake = build_demo_problem_intake()
    with tempfile.TemporaryDirectory(prefix="workshop-mcp-selftest-") as tmp:
        tmp_dir = Path(tmp)
        ratchet_file = tmp_dir / ".workshop_ratchet.json"
        bundle_dir = tmp_dir / "instrument_out"

        before_rows = [
            {"case_id": f"c_{i}", "group_id": f"g_{i // 2}", "y": r["approved"], "prob": r["p_old"], "slices": [r["regime"]]}
            for i, r in enumerate(demo_intake["sample_records"])
        ]
        regressed_after = [
            {"case_id": f"c_{i}", "group_id": f"g_{i // 2}", "y": r["approved"], "prob": r["p_new"], "slices": [r["regime"]]}
            for i, r in enumerate(demo_intake["sample_records"])
        ]
        improved_after = [
            {
                "case_id": f"c_{i}",
                "group_id": f"g_{i // 2}",
                "y": r["approved"],
                "prob": (0.92 if r["approved"] == 1 else 0.12),
                "slices": [r["regime"]],
            }
            for i, r in enumerate(demo_intake["sample_records"])
        ]
        second_check_obs = (
            [{"y": 0, "c1": 0, "c2": 0}] * 40
            + [{"y": 0, "c1": 1, "c2": 1}] * 9
            + [{"y": 0, "c1": 1, "c2": 0}] * 1
            + [{"y": 1, "c1": 0, "c2": 0}] * 9
            + [{"y": 1, "c1": 0, "c2": 1}] * 1
            + [{"y": 1, "c1": 1, "c2": 1}] * 40
        )

        requests: list[dict[str, Any]] = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_PROTOCOL_DEFAULT,
                    "capabilities": {},
                    "clientInfo": {"name": "self-test-agent", "version": "0.1.0"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": TOOL_GENERALIZE_PROBLEM, "arguments": demo_intake},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": TOOL_DIAGNOSE_NEXT_STEP, "arguments": demo_intake},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": TOOL_CHECK_SECOND_VERIFIER,
                    "arguments": {
                        "observations": second_check_obs,
                        "fp_fn_ratio": 1.0,
                        "latency_c1_ms": 8.0,
                        "latency_c2_ms": 12.0,
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": TOOL_RATCHET_COMPARE,
                    "arguments": {
                        "before": before_rows,
                        "after": regressed_after,
                        "ratchet_path": str(ratchet_file),
                        "fp_cost": 4.0,
                        "fn_cost": 1.0,
                        "candidate_label": "brier_trap_probe",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": TOOL_RATCHET_COMPARE,
                    "arguments": {
                        "before": before_rows,
                        "after": improved_after,
                        "ratchet_path": str(ratchet_file),
                        "fp_cost": 4.0,
                        "fn_cost": 1.0,
                        "candidate_label": "cost_aligned_fix",
                    },
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": TOOL_COMPILE_EDGE_BUNDLE,
                    "arguments": {
                        "out_dir": str(bundle_dir),
                        "bundle_kind": "precommit_instrument",
                        "ratchet_path": str(ratchet_file),
                        "require_frontier_ready": True,
                    },
                },
            },
        ]

        for request_id, tool in enumerate((
            TOOL_UTILITY_GATE, TOOL_CONFORMAL_POWER_AND_ABSTAIN, TOOL_BALANCE_SFT_MIX, TOOL_VERIFIER_GAP,
            TOOL_READINESS_PREFLIGHT, TOOL_FIVE_WAY_BAKEOFF, TOOL_TRACE_LEDGER, TOOL_INTEGRATION_GATE,
            TOOL_PLANTED_FAULTS, TOOL_ABSTAIN_AUDIT, TOOL_MENU_VS_FREE, TOOL_MULTI_HEAD_XRAY,
            TOOL_CONFORMAL_ACTION_RANK,
        ), start=9):
            requests.append({
                "jsonrpc": "2.0", "id": request_id, "method": "tools/call",
                "params": {"name": tool, "arguments": {"demo": True}},
            })
        requests.append({
            "jsonrpc": "2.0", "id": 22, "method": "tools/call",
            "params": {"name": TOOL_GUIDE_ME, "arguments": {
                "goal": "Route parcels with costly false alerts", "state": str(tmp_dir / "playbook.json"),
            }},
        })

        raw_in = b"".join(json.dumps(r).encode("utf-8") + b"\n" for r in requests)
        in_buf = io.BytesIO(raw_in)
        out_buf = io.BytesIO()
        serve_stdio(in_buf, out_buf)

        lines = [ln for ln in out_buf.getvalue().decode("utf-8").splitlines() if ln.strip()]
        by_id = {msg["id"]: msg for msg in (json.loads(ln) for ln in lines)}

        tools_listed = [t["name"] for t in by_id[2]["result"]["tools"]]
        gen_res = by_id[3]["result"]["structuredContent"]
        diag_res = by_id[4]["result"]["structuredContent"]
        sec_res = by_id[5]["result"]["structuredContent"]
        ratchet_revert = by_id[6]["result"]["structuredContent"]
        ratchet_accept = by_id[7]["result"]["structuredContent"]
        bundle_res = by_id[8]["result"]["structuredContent"]

        utility, abstain, mix, gap = [by_id[i]["result"]["structuredContent"] for i in range(9, 13)]
        readiness, bakeoff, ledger, integration = [by_id[i]["result"]["structuredContent"] for i in range(13, 17)]
        faults, handoffs, paired, multi_head, conf_act = [by_id[i]["result"]["structuredContent"] for i in range(17, 22)]
        guide = by_id[22]["result"]["structuredContent"]
        passed = (
            len(lines) == 22  # notification emitted zero response frames
            and tuple(tools_listed) == ALL_MCP_TOOL_NAMES
            and guide.get("archetype") == "ASYMMETRIC_BINARY_DECISION"
            and "workshop guide" in guide.get("next_command", "")
            and (tmp_dir / "playbook.json").is_file()
            and gen_res["archetype"] == "ASYMMETRIC_BINARY_DECISION"
            and diag_res["diagnosed_bottleneck"] == "BRIER_VS_COST_MISMATCH"
            and diag_res["token_estimate"] < MAX_PRESCRIPTION_TOKENS
            and sec_res["diagnosed_bottleneck"] == "REDUNDANT_SECOND_CHECK"
            and sec_res["token_estimate"] < MAX_PRESCRIPTION_TOKENS
            and ratchet_revert["verdict"] == "REVERT_REGRESSION"
            and ratchet_accept["verdict"] == "ACCEPT"
            and bundle_res["passed"] is True
            and utility.get("verdict") == "PROMOTE_UTILITY_WIN"
            and abstain.get("unsolvable_recall", 0) > 0
            and abstain.get("group_equal_false_abstain_rate", 1) <= 0.05
            and mix.get("diagnosis") == "TIER0_GRADIENT_DILUTION"
            and gap.get("verdict") == "CRITICAL_PHYSICAL_BLINDSPOT"
            and readiness.get("verdict") == "BLOCK_MENU_STARVATION"
            and bakeoff.get("verdict") == "KEEP_ARM4_SPECIALIST_GUIDED_SEARCH"
            and bool(ledger.get("repair_pairs"))
            and bool(ledger.get("abstain_anchors"))
            and bool(ledger.get("quarantined_repairs"))
            and ledger.get("claim_audit", {}).get("verdict") == "UNDERPOWERED_EVAL_SLICE"
            and integration.get("verdict") == "BLOCK_MERGE_AND_BISECT_PR_STACK"
            and integration.get("net_utility") == -128 and bool(integration.get("unverified_prs"))
            and faults.get("verdict") == "UNMEASURED_BLINDSPOT"
            and faults["families"]["wrong_zone"]["additional_trials_needed"] == 50
            and faults.get("dominant_false_stop_share") == 0.8
            and handoffs.get("top_unlock_lever") == "UNVERIFIED_SUBSTAGE_BLOCK"
            and handoffs["item_level"]["buckets"]["VALID_STAGE_HANDOFF"] == 1
            and handoffs["operation_level"]["projected_additional_passes"] == 2
            and paired.get("recommendation") == "EXPAND_MENU_GENERATOR"
            and paired.get("novel_valid_off_menu_win_rate") == 0.2
            and multi_head.get("verdict") == "PROMOTE_COHERENT_MULTI_HEAD_SPECIALIST"
            and multi_head.get("recommended_tier") == "tier3_coherent_posttrained"
            and conf_act.get("conformal_audit", {}).get("verdict") == "CERTIFIED_MULTI_HEAD_CONFORMAL_COVERAGE"
            and conf_act.get("intervention_policy", {}).get("verdict") == "PROMOTE_INTERVENTION_POLICY"
        )
        return {
            "passed": passed,
            "protocol_version": by_id[1]["result"]["protocolVersion"],
            "response_frame_count": len(lines),
            "tools": tools_listed,
            "guide_archetype": guide.get("archetype"),
            "diagnosed_bottleneck": diag_res["diagnosed_bottleneck"],
            "prescription_token_estimate": diag_res["token_estimate"],
            "second_verifier_verdict": sec_res["evidence_numbers"]["verdict"],
            "ratchet_trap_verdict": ratchet_revert["verdict"],
            "ratchet_fix_verdict": ratchet_accept["verdict"],
            "compiled_bundle_passed": bundle_res["passed"],
            "utility_verdict": utility.get("verdict"),
            "unsolvable_recall": abstain.get("unsolvable_recall"),
            "mix_diagnosis": mix.get("diagnosis"),
            "verifier_verdict": gap.get("verdict"),
            "readiness_verdict": readiness.get("verdict"),
            "bakeoff_verdict": bakeoff.get("verdict"),
            "repair_claim_verdict": ledger.get("claim_audit", {}).get("verdict"),
            "integration_verdict": integration.get("verdict"),
            "planted_faults_verdict": faults.get("verdict"),
            "abstain_top_unlock_lever": handoffs.get("top_unlock_lever"),
            "menu_vs_free_recommendation": paired.get("recommendation"),
            "multi_head_verdict": multi_head.get("verdict"),
            "conformal_action_verdict": conf_act.get("intervention_policy", {}).get("verdict"),
        }


def main(argv: Sequence[str] | None = None) -> int:
    args = list(argv) if argv is not None else sys.argv[1:]
    if "--self-test" in args:
        receipt = run_mcp_self_test()
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0 if receipt["passed"] else 1
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
