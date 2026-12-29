"""End-to-end diagnostics on synthetic query plans, packet routes and compiler passes."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from workshop.mcp_server import (
    ALL_MCP_TOOL_NAMES,
    MCP_TOOLS_SPEC,
    TOOL_FIVE_WAY_BAKEOFF,
    TOOL_INTEGRATION_GATE,
    TOOL_READINESS_PREFLIGHT,
    TOOL_TRACE_LEDGER,
    WorkshopMCPServer,
)
from workshop.readiness_preflight import (
    build_demo_readiness_preflight_intake,
    evaluate_readiness_preflight,
)
from workshop.five_way_bakeoff import (
    ARM1_DEFAULT_POLICY,
    ARM2_UNLOCKED_DOMAIN,
    ARM3_BLIND_SEARCH,
    ARM4_SPECIALIST_GUIDED_SEARCH,
    ARM5_HEAVY_LLM_OR_POSTTRAIN,
    BAKEOFF_ARMS,
    MissingMandatoryArmError,
    build_demo_five_way_bakeoff_payload,
    evaluate_five_way_bakeoff,
)
from workshop.trace_ledger import (
    TraceStepRecord,
    audit_repair_claim,
    build_demo_trace_ledger_payload,
    compile_trace_ledger,
    load_trace_ledger_jsonl,
    write_trace_ledger_jsonl,
    write_trace_ledger_outputs,
)
from workshop.integration_gate import build_demo_integration_gate_payload, evaluate_integration_gate


def _diagnostics():
    return [
        {"menu_has_valid_candidate": i != 0, "true_failure": i < 2, "verifier_flagged_failure": i in (1, 2),
         "feature_corrupted": i == 2, "missing_required_input": i in (0, 3)}
        for i in range(5)
    ]


def test_readiness_prioritizes_input_repairs_and_keeps_all_breaches():
    report = evaluate_readiness_preflight(_diagnostics())
    assert report.record_count == 5
    assert report.metrics == {
        "candidate_menu_oracle_coverage": 0.8, "verifier_failure_recall": 0.5,
        "verifier_false_veto_rate": 1 / 3, "corrupted_feature_fraction": 0.2,
        "known_missing_input_error_share": 0.5,
    }
    assert not report.go_for_training
    assert report.verdict == "BLOCK_FEATURE_PLUMBING_CORRUPTION"
    assert report.block_codes == ("BLOCK_FEATURE_PLUMBING_CORRUPTION", "BLOCK_BROKEN_JUDGE", "BLOCK_MENU_STARVATION")
    assert [block.comparison for block in report.blocks] == [">", ">", "<", ">", "<"]
    assert tuple(b.remediation for b in report.blocks) == report.remediations
    assert all(b.detail and b.remediation and b.observed == report.metrics[b.metric] for b in report.blocks)
    clear = evaluate_readiness_preflight(
        _diagnostics(), min_menu_coverage=0.8, min_verifier_recall=0.5, max_verifier_false_veto_rate=1 / 3,
        max_corrupted_feature_fraction=0.2, max_missing_input_error_share=0.5,
    )
    assert clear.verdict == "GO_FOR_TRAINING" and clear.go_for_training
    assert not clear.blocks and not clear.block_codes and not clear.remediations


def test_readiness_defaults_and_each_independent_boundary():
    summary = {"candidate_menu_oracle_coverage": 0.85, "verifier_failure_recall": 0.95, "verifier_false_veto_rate": 0.02}
    good = evaluate_readiness_preflight(summary)
    assert good.go_for_training and good.record_count is None
    assert good.metrics["corrupted_feature_fraction"] == good.metrics["known_missing_input_error_share"] == 0
    for field in summary:
        with pytest.raises(ValueError, match=field):
            evaluate_readiness_preflight({k: v for k, v in summary.items() if k != field})
    for field, bad, code in (
        ("candidate_menu_oracle_coverage", 0.849, "BLOCK_MENU_STARVATION"),
        ("verifier_failure_recall", 0.949, "BLOCK_BROKEN_JUDGE"),
        ("verifier_false_veto_rate", 0.0201, "BLOCK_BROKEN_JUDGE"),
        ("corrupted_feature_fraction", 0.0101, "BLOCK_FEATURE_PLUMBING_CORRUPTION"),
        ("known_missing_input_error_share", 0.101, "BLOCK_FEATURE_PLUMBING_CORRUPTION"),
    ):
        report = evaluate_readiness_preflight({**summary, field: bad})
        assert report.verdict == code and report.block_codes == (code,)
        assert report.blocks[0].metric == field
    demo = build_demo_readiness_preflight_intake()
    assert demo == {**summary, "candidate_menu_oracle_coverage": 0.16, "verifier_failure_recall": 0.98,
                    "verifier_false_veto_rate": 0.005, "corrupted_feature_fraction": 0, "known_missing_input_error_share": 0.02}
    assert evaluate_readiness_preflight(demo).verdict == "BLOCK_MENU_STARVATION"


@pytest.mark.parametrize("bad", [False, True, -0.1, 1.1, math.inf, -math.inf, math.nan, "0.9", None, 10**400])
def test_readiness_every_rate_and_threshold_requires_probability(bad):
    demo = build_demo_readiness_preflight_intake()
    for key in demo:
        with pytest.raises(ValueError, match=key):
            evaluate_readiness_preflight({**demo, key: bad})
    for key in evaluate_readiness_preflight(demo).thresholds:
        with pytest.raises(ValueError, match=key):
            evaluate_readiness_preflight(demo, **{key: bad})


def test_readiness_cannot_silently_pass_missing_classes_or_flags():
    cases = _diagnostics()
    for invalid in (cases[:2], cases[2:], [], "bad", None, [None]):
        with pytest.raises(ValueError):
            evaluate_readiness_preflight(invalid)
    for field in cases[0]:
        for bad in (2, "yes", 1.0, None):
            with pytest.raises(ValueError, match=field):
                evaluate_readiness_preflight([{**cases[0], field: bad}, *cases[1:]])
        with pytest.raises(ValueError, match=field):
            evaluate_readiness_preflight([{k: v for k, v in cases[0].items() if k != field}, *cases[1:]])


def _bakeoff_cases(scores=(0.1, 0.2, 0.3, 0.75, 0.77)):
    return [
        {
            "group_id": group,
            "arms": {
                arm: dict(score=score, verifier_evals=3, cycle_cost=10, action_count=4, context_switches=2)
                for arm, score in zip(BAKEOFF_ARMS, scores)
            },
        }
        for group in (0, 1)
    ]


def _bakeoff_flatten(rows):
    return [
        {**{k: v for k, v in row.items() if k != "arms"}, "arm": name, **result}
        for row in rows for name, result in row["arms"].items()
    ]


def test_bakeoff_rankings_pair_flat_or_nested_results_and_preserve_seed():
    demo = build_demo_five_way_bakeoff_payload()
    report = evaluate_five_way_bakeoff(**demo)
    rows = _bakeoff_flatten(demo.pop("records"))
    assert evaluate_five_way_bakeoff(rows[::-1], **demo) == report
    assert report.verdict == "KEEP_ARM4_SPECIALIST_GUIDED_SEARCH"
    assert report.winner == ARM4_SPECIALIST_GUIDED_SEARCH
    assert report.arm5_vs_arm3.ci95_low > report.min_lift
    assert report.arm5_vs_arm4.mean > report.min_lift > report.arm5_vs_arm4.ci95_low
    assert report.arm4_vs_arm3.ci95_low > 0
    assert report.arm4_guidance_spec["gpu_vram_gb"] == 0
    assert report.arm4_guidance_spec["cpu_latency_target"] == "< 2 ms"
    assert "ColumnMajorHistGBDT" in report.arm4_guidance_spec["ranker"]
    assert "AbstainSinkCalibrator" in report.arm4_guidance_spec["ranker"]
    assert (report.bootstrap_rounds, report.seed) == (2000, 17)


def test_bakeoff_groups_have_equal_weight_for_costs_and_all_three_lifts():
    first, second = _bakeoff_cases()
    first["arms"][ARM5_HEAVY_LLM_OR_POSTTRAIN].update(score=1, cycle_cost=14)
    second["arms"][ARM5_HEAVY_LLM_OR_POSTTRAIN].update(score=0.5)
    rows = [first] * 9 + [second]
    report = evaluate_five_way_bakeoff(_bakeoff_flatten(rows), seed=93, bootstrap_rounds=100)
    assert (report.group_count, report.case_count) == (2, 10)
    arm = report.arms[ARM5_HEAVY_LLM_OR_POSTTRAIN]
    assert arm.mean_costs["cycle_cost"] == 12 and arm.cost_ratios["cycle_cost"] == 1.2
    assert arm.fragmentation_passed and arm.mean_score == 0.75
    for interval, center, low, high in (
        (report.arm5_vs_arm4, 0, -0.25, 0.25),
        (report.arm5_vs_arm3, 0.45, 0.2, 0.7),
        (report.arm4_vs_arm3, 0.45, 0.45, 0.45),
    ):
        assert (interval.mean, interval.ci95_low, interval.ci95_high) == (center, low, high)


@pytest.mark.parametrize("arm", BAKEOFF_ARMS)
def test_bakeoff_omissions_and_verifier_cap_checked_on_every_arm(arm):
    rows = _bakeoff_cases()
    rows[1]["arms"][arm]["verifier_evals"] = 4
    with pytest.raises(ValueError, match="max_verifier_evals"):
        evaluate_five_way_bakeoff(rows, max_verifier_evals=3)
    del rows[1]["arms"][arm]
    for records in (rows, _bakeoff_flatten(rows)):
        error = MissingMandatoryArmError if arm == ARM4_SPECIALIST_GUIDED_SEARCH else ValueError
        with pytest.raises(error, match="arm"):
            evaluate_five_way_bakeoff(records)


def test_bakeoff_requires_paired_distinct_groups_and_cases():
    rows = _bakeoff_cases()
    with pytest.raises(ValueError, match="groups"):
        evaluate_five_way_bakeoff([rows[0], dict(rows[1], group_id=" 0 ")])
    flat = _bakeoff_flatten(rows)
    with pytest.raises(ValueError, match="unequal"):
        evaluate_five_way_bakeoff(flat + flat[:1])
    named = [dict(row, case_id="x") for row in rows]
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_five_way_bakeoff(named + named)
    flat = _bakeoff_flatten(named)
    flat[3]["case_id"] = "other"
    with pytest.raises(MissingMandatoryArmError, match=ARM4_SPECIALIST_GUIDED_SEARCH):
        evaluate_five_way_bakeoff(flat)


def test_bakeoff_lift_and_vram_limits_are_inclusive_and_require_deployment_evidence():
    rows = _bakeoff_cases()
    with pytest.raises(ValueError, match="deploy_vram"):
        evaluate_five_way_bakeoff(rows)
    exact = evaluate_five_way_bakeoff(rows, arm5_deploy_vram_gb=8, max_verifier_evals=3)
    assert exact.arm5_vs_arm4.ci95_low == exact.min_lift == 0.02
    assert exact.verdict == "APPROVE_STEP4_POSTTRAIN"
    assert exact.winner == ARM5_HEAVY_LLM_OR_POSTTRAIN
    assert evaluate_five_way_bakeoff(rows, min_lift=0.02001).winner == ARM4_SPECIALIST_GUIDED_SEARCH
    for student in (None, 8.1):
        report = evaluate_five_way_bakeoff(rows, arm5_deploy_vram_gb=24, distilled_student_vram_gb=student)
        assert report.verdict == "BLOCK_VRAM_BUDGET_EXCEEDED"
        assert report.winner == ARM4_SPECIALIST_GUIDED_SEARCH
    distilled = evaluate_five_way_bakeoff(
        rows, arm5_deploy_vram_gb=24, distilled_student_vram_gb=4, max_deploy_vram_gb=4,
    )
    assert distilled.verdict == "APPROVE_STEP4_POSTTRAIN"
    assert distilled.effective_deploy_vram_gb == 4


@pytest.mark.parametrize("field,baseline", [("cycle_cost", 10), ("action_count", 4), ("context_switches", 2)])
def test_bakeoff_each_cost_is_an_independent_limit(field, baseline):
    rows = _bakeoff_cases()
    for row in rows:
        row["arms"][ARM5_HEAVY_LLM_OR_POSTTRAIN][field] = 3 * baseline
    report = evaluate_five_way_bakeoff(rows, arm5_deploy_vram_gb=32)
    assert report.verdict == "BLOCK_FRAGMENTATION_REGRESSION"
    assert report.winner == ARM4_SPECIALIST_GUIDED_SEARCH
    heavy = report.arms[ARM5_HEAVY_LLM_OR_POSTTRAIN]
    assert heavy.cost_ratios[field] == 3 and not heavy.fragmentation_passed
    caps = {"cycle_cost": 10, "action_count": 4, "context_switches": 2}
    caps[field] *= 3
    exact = evaluate_five_way_bakeoff(rows, baseline_budgets=caps, arm5_deploy_vram_gb=6)
    assert exact.winner == ARM5_HEAVY_LLM_OR_POSTTRAIN
    caps[field] -= 0.01
    assert evaluate_five_way_bakeoff(rows, baseline_budgets=caps).verdict == "BLOCK_FRAGMENTATION_REGRESSION"


def test_bakeoff_zero_denominator_is_json_safe_and_does_not_disable_guard():
    rows = _bakeoff_cases()
    for row in rows:
        for arm in row["arms"].values():
            arm["context_switches"] = 0
        row["arms"][ARM5_HEAVY_LLM_OR_POSTTRAIN]["context_switches"] = 1
    report = evaluate_five_way_bakeoff(rows)
    assert report.arms[ARM1_DEFAULT_POLICY].cost_ratios["context_switches"] == 1
    assert report.arms[ARM5_HEAVY_LLM_OR_POSTTRAIN].cost_ratios["context_switches"] is None
    assert report.verdict == "BLOCK_FRAGMENTATION_REGRESSION"
    json.dumps(report.to_dict(), allow_nan=False)


def test_bakeoff_simplest_compliant_policy_wins_ties_and_fragmented_arms_cannot_win():
    rows = _bakeoff_cases((0.8, 0.9, 1, 1, 0.9))
    tied = evaluate_five_way_bakeoff(rows)
    assert tied.verdict == "KEEP_LOWER_ARM" and tied.winner == ARM3_BLIND_SEARCH
    for row in rows:
        row["arms"][ARM3_BLIND_SEARCH]["action_count"] = 7
        row["arms"][ARM4_SPECIALIST_GUIDED_SEARCH]["cycle_cost"] = 13
    assert evaluate_five_way_bakeoff(rows).winner == ARM2_UNLOCKED_DOMAIN
    stronger = evaluate_five_way_bakeoff(_bakeoff_cases((1, 0.2, 0.3, 0.8, 0.99)))
    assert stronger.verdict == "KEEP_LOWER_ARM" and stronger.winner == ARM1_DEFAULT_POLICY


@pytest.mark.parametrize("field,value", [
    ("seed", True), ("bootstrap_rounds", 0), ("bootstrap_rounds", True), ("max_verifier_evals", False),
    ("max_verifier_evals", -1), ("min_lift", 1.01), ("min_lift", -0.2), ("min_lift", True),
    ("arm5_deploy_vram_gb", float("inf")), ("distilled_student_vram_gb", False),
    ("max_deploy_vram_gb", -1), ("max_cycle_cost_ratio", float("nan")), ("max_action_count_ratio", -1),
    ("max_context_switches_ratio", True), ("baseline_budgets", {"cycle_cost": 20}),
])
def test_bakeoff_rejects_invalid_policy_parameters(field, value):
    with pytest.raises(ValueError, match=field):
        evaluate_five_way_bakeoff(_bakeoff_cases(), **{field: value})


@pytest.mark.parametrize("field,value", [
    ("group_id", True), ("group_id", " "), ("case_id", False), ("arm", "other"), ("verifier_evals", True),
    ("verifier_evals", -1), ("verifier_evals", 1.5), ("solved", "yes"), ("solved", 2), ("solved", False),
    ("score", None), ("score", True), ("score", -0.2), ("score", 1.1), ("score", float("inf")),
    ("cycle_cost", False), ("cycle_cost", float("nan")), ("action_count", -1), ("context_switches", None),
    ("cost_metrics", []), ("cost_metrics", {"cycle_cost": 99}),
])
def test_bakeoff_rejects_invalid_fields(field, value):
    rows = _bakeoff_flatten(_bakeoff_cases())
    rows[0][field] = value
    with pytest.raises(ValueError):
        evaluate_five_way_bakeoff(rows, arm5_deploy_vram_gb=8)


def test_bakeoff_large_integer_costs_cannot_round_down_to_the_limit():
    rows = _bakeoff_cases()
    for row in rows:
        for arm, result in row["arms"].items():
            result["cycle_cost"] = 2**53 + int(arm == ARM5_HEAVY_LLM_OR_POSTTRAIN)
    report = evaluate_five_way_bakeoff(rows, max_cycle_cost_ratio=1, arm5_deploy_vram_gb=6)
    assert report.verdict == "BLOCK_FRAGMENTATION_REGRESSION"


@pytest.mark.parametrize("key,value", [("group_id", 9), ("case_id", "other"), ("arm", ARM3_BLIND_SEARCH)])
def test_bakeoff_conflicting_nested_identities_cannot_reassign_a_result(key, value):
    rows = _bakeoff_cases()
    rows[0]["arms"][ARM4_SPECIALIST_GUIDED_SEARCH][key] = value
    with pytest.raises(ValueError, match=key):
        evaluate_five_way_bakeoff(rows, arm5_deploy_vram_gb=6)


def _trace_step(attempt="start", passed=False, cost=10, **overrides):
    return {
        "group_id": "loop", "attempt_id": attempt, "state_hash": f"ir_{attempt}",
        "operator_kind": "fold", "candidate_margins": {"fold": 0, "inline": -1},
        "verifier_ok": passed, "failure_code": None if passed else "NO_REGISTER",
        "cost_metrics": {"cycle_cost": cost, "action_count": 3, "context_switches": 1},
        **overrides,
    }


def test_trace_ledger_pairs_use_cheapest_verified_then_attempt_id():
    rows = [
        _trace_step(), _trace_step("retry", 0, 9, failure_code="BAD_ALIAS"),
        _trace_step("costly", 1, 11), _trace_step("z", True, 8), _trace_step("a", True, 8),
        _trace_step("alt", True, 1, case_id="other"), _trace_step("alt", True, 1, group_id="other"),
    ]
    result = compile_trace_ledger(rows)
    assert (result.group_count, result.case_count, result.record_count) == (2, 3, 7)
    assert [p.cost_delta for p in result.repair_pairs] == [-2, -1]
    assert not result.quarantined_repairs
    for pair, source in zip(result.repair_pairs, rows):
        assert pair.case_id == pair.group_id == "loop"
        assert pair.tried_options_count == 5
        assert pair.failure_codes_seen == ("NO_REGISTER", "BAD_ALIAS")
        assert pair.failed_attempt == TraceStepRecord.from_dict(source)
        assert pair.verified_minimal_repair == TraceStepRecord.from_dict(rows[4])
    assert compile_trace_ledger([TraceStepRecord.from_dict(row) for row in rows]) == result
    pair = result.to_dict()["repair_pairs"][0]
    restored = compile_trace_ledger([pair["failed_attempt"], pair["verified_minimal_repair"]])
    assert restored.repair_pairs[0].verified_minimal_repair.attempt_id == "a"


def test_trace_ledger_quarantines_marked_failures_and_every_cost_regression():
    rows = [
        _trace_step(cost=20), _trace_step("unchecked", False, 1, candidate_repair=True),
        _trace_step("first", True, 4), _trace_step("equal", True, 5), _trace_step("over", True, 5.001),
    ]
    report = compile_trace_ledger(rows)
    assert len(report.repair_pairs) == 1
    assert report.repair_pairs[0].verified_minimal_repair.attempt_id == "first"
    assert [(x.attempt.attempt_id, x.reason, x.reference_cost) for x in report.quarantined_repairs] == [
        ("unchecked", "UNVERIFIED_REPAIR", 20), ("over", "COST_REGRESSION", 4),
    ]
    rows[1]["baseline_cost"] = 1000
    assert compile_trace_ledger(rows).quarantined_repairs[-1].reason == "COST_REGRESSION"
    budget = [_trace_step(baseline_cost=0), _trace_step("inline", True, 1)]
    result = compile_trace_ledger(budget)
    assert not result.repair_pairs and result.quarantined_repairs[0].reference_cost == 0
    budget[1]["cost_metrics"]["cycle_cost"] = 0
    assert len(compile_trace_ledger(budget).repair_pairs) == 1


def test_trace_ledger_prefers_total_cost_and_honors_decimal_budget_boundary():
    rows = [_trace_step(cost_metrics={"total_cost": 1, "cycle_cost": 100}),
            _trace_step("repaired", 1, cost_metrics={"total_cost": 1.25, "cycle_cost": 1})]
    assert compile_trace_ledger(rows).repair_pairs[0].cost_delta == 0.25
    assert not compile_trace_ledger(rows, max_repair_cost_ratio=1.24).repair_pairs
    rows[1]["baseline_cost"] = 2
    assert compile_trace_ledger(rows, max_repair_cost_ratio=1).repair_pairs[0].reference_cost == 2


def test_trace_ledger_impossible_requires_strict_veto_or_explicit_label():
    proof = _trace_step(candidate_margins={"one": -2, "two": -1})
    other = _trace_step("retry", candidate_margins=[-1, -0.0])
    report = compile_trace_ledger([proof, other])
    assert not report.abstain_anchors and not report.repair_pairs
    assert [q.reason for q in report.quarantined_repairs] == ["UNVERIFIED_REPAIR"] * 2
    other["candidate_margins"] = [-0.01, -1]
    anchor, = compile_trace_ledger([proof, other]).abstain_anchors
    assert anchor.target == "impossible" and anchor.reason == "STRUCTURAL_IMPOSSIBLE"
    assert all(cert.abstain and cert.zero_false_abstain_guaranteed for cert in anchor.certificates)
    explicit = compile_trace_ledger([_trace_step(solvable=False)])
    assert explicit.abstain_anchors[0].reason == "EXPLICIT_UNSOLVABLE"
    assert not explicit.quarantined_repairs
    with pytest.raises(ValueError, match="solvable"):
        compile_trace_ledger([_trace_step(solvable=False), _trace_step("retry", True)])
    with pytest.raises(ValueError, match="candidate_margins"):
        compile_trace_ledger([_trace_step(passed=True, candidate_margins=[-1])])


def test_trace_ledger_validates_group_splits_before_export():
    train = [_trace_step(split="training"), _trace_step("retry", 1, split="Train")]
    holdout = [_trace_step(group_id="ir", split="test", solvable=False)]
    result = compile_trace_ledger(train + holdout)
    assert result.excluded_non_training_rows == 1 and result.group_count == 1
    assert len(result.repair_pairs) == 1 and not result.abstain_anchors
    with pytest.raises(ValueError, match="leakage"):
        compile_trace_ledger(train + [_trace_step(group_id=" loop ", case_id="other", split="test")])
    with pytest.raises(ValueError, match="split"):
        compile_trace_ledger(train + [_trace_step(group_id="other")])
    with pytest.raises(ValueError, match="attempt_id"):
        compile_trace_ledger([_trace_step(), _trace_step()])


@pytest.mark.parametrize("field,value", [
    ("group_id", False), ("case_id", []), ("attempt_id", " "), ("state_hash", ""),
    ("operator_kind", 42), ("candidate_margins", []), ("candidate_margins", {}),
    ("candidate_margins", [True]), ("candidate_margins", {"": 1}),
    ("candidate_margins", {"a": math.nan}), ("candidate_margins", [math.inf]),
    ("verifier_ok", "true"), ("verifier_ok", 0.0), ("failure_code", " "),
    ("cost_metrics", {}), ("cost_metrics", {"cycle_cost": False}),
    ("cost_metrics", {"cycle_cost": -1}), ("cost_metrics", {"total_cost": math.inf}),
    ("baseline_cost", True), ("baseline_cost", -1), ("solvable", 2), ("candidate_repair", "0"),
])
def test_trace_ledger_rejects_bad_rows(field, value):
    with pytest.raises(ValueError):
        compile_trace_ledger([_trace_step(**{field: value})])


def test_trace_ledger_required_fields_and_bounds():
    row = _trace_step()
    assert TraceStepRecord(**row).case_id == row["group_id"]
    for key in row:
        with pytest.raises(ValueError, match=key):
            compile_trace_ledger([{name: value for name, value in row.items() if name != key}])
    for value in (True, math.inf, math.nan, -1):
        with pytest.raises(ValueError, match="max_repair_cost_ratio"):
            compile_trace_ledger([row], max_repair_cost_ratio=value)
    for invalid in ([], [None], "row"):
        with pytest.raises(ValueError):
            compile_trace_ledger(invalid)


def test_trace_ledger_demo_round_trip_and_export(tmp_path):
    demo = build_demo_trace_ledger_payload()
    path = tmp_path / "raw.jsonl"
    write_trace_ledger_jsonl(path, demo["records"])
    records = load_trace_ledger_jsonl(path)
    assert records == demo["records"]
    report = compile_trace_ledger(records)
    assert report.repair_pairs[0].verified_minimal_repair.operator_kind == "fold"
    assert report.abstain_anchors[0].reason == "STRUCTURAL_IMPOSSIBLE"
    assert report.quarantined_repairs[0].reason == "COST_REGRESSION"
    audit = audit_repair_claim(**demo["claim_audit"]).to_dict()
    write_trace_ledger_outputs(report, tmp_path, claim_audit=audit)
    summary = json.loads((tmp_path / "ledger_summary.json").read_text())
    assert summary == {**report.summary_dict(), "claim_audit": audit}
    for key in ("repair_pairs", "abstain_anchors", "quarantined_repairs"):
        rows = load_trace_ledger_jsonl(tmp_path / f"{key}.jsonl")
        assert len(rows) == 1
        assert rows == json.loads(json.dumps(report.to_dict()[key], allow_nan=False))
    with pytest.raises(ValueError):
        write_trace_ledger_jsonl(path, [{"x": math.nan}])
    assert load_trace_ledger_jsonl(path) == records
    for bad in ('{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}', '{"x":1e999}', "[]", "{"):
        path.write_text(bad)
        with pytest.raises(ValueError, match="line 1"):
            load_trace_ledger_jsonl(path)


def test_repair_wilson_intervals_and_missing_baselines():
    result = audit_repair_claim(20, 17, 0, 20)
    assert result.verdict == "UNDERPOWERED_EVAL_SLICE" and not result.accepted
    assert result.model_ci.to_dict() == pytest.approx({
        "rate": 0.85, "lower": 0.639581135259, "upper": 0.947631254104,
        "width": 0.308050118845, "half_width": 0.154025059422,
    })
    z2 = result.z ** 2
    assert result.search_ci.lower == 0 and result.search_ci.upper == pytest.approx(z2 / (20 + z2))
    assert result.gbdt_ci.upper == 1 and result.gbdt_ci.lower == pytest.approx(20 / (20 + z2))
    for search, gbdt in ((None, 12), (12, None), (None, None)):
        audit = audit_repair_claim(20, 17, search, gbdt)
        assert not audit.accepted and audit.verdict == "REJECT_MISSING_BASELINES"
        assert set(audit.flags) == {"UNDERPOWERED_EVAL_SLICE", "MISSING_DETERMINISTIC_BASELINES"}
    assert audit_repair_claim(100, 100).flags == ("MISSING_DETERMINISTIC_BASELINES",)


def test_repair_claim_requires_count_lead_and_nonoverlap():
    for search, gbdt in ((79, 80), (81, 50)):
        audit = audit_repair_claim(100, 80, search, gbdt)
        assert not audit.accepted and audit.verdict == "REJECT_BEATEN_OR_TIED_BY_DETERMINISTIC_BASELINE"
    overlap = audit_repair_claim(100, 80, 60, 79)
    assert not overlap.accepted and overlap.verdict == "INCONCLUSIVE_CI_OVERLAP"
    touching = audit_repair_claim(4, 4, 0, 0, z=2, min_cases=4)
    assert touching.model_ci.lower == pytest.approx(touching.search_ci.upper)
    assert touching.verdict == "INCONCLUSIVE_CI_OVERLAP"
    supported = audit_repair_claim(100, 90, 40, 50)
    assert supported.accepted and supported.verdict == "SUPPORTED_NEURAL_REPAIR_LIFT"
    assert supported.model_ci.lower > supported.gbdt_ci.upper > supported.search_ci.upper
    assert not audit_repair_claim(100, 90, 40, 50, min_cases=101).accepted
    assert audit_repair_claim(20, 17, 3, 4, min_cases=20, z=1).accepted


@pytest.mark.parametrize("field,value", [
    ("n_cases", 0), ("n_cases", True), ("model_wins", False), ("model_wins", 2.5),
    ("model_wins", 101), ("gbdt_wins", -1), ("search_wins", True),
    ("min_cases", 0), ("min_cases", True), ("z", False), ("z", math.nan),
    ("z", math.inf), ("z", -1), ("z", 0),
])
def test_repair_claim_rejects_invalid_counts_and_confidence(field, value):
    with pytest.raises(ValueError, match=field):
        audit_repair_claim(**{"n_cases": 100, "model_wins": 80, field: value})


def test_integration_demo_reports_both_blocks_and_ordered_midpoints():
    payload = build_demo_integration_gate_payload()
    report = evaluate_integration_gate(payload)
    assert report.verdict == "BLOCK_MERGE_AND_BISECT_PR_STACK"
    assert not report.allow_merge and report.cost_regressed
    assert (report.newly_solved, report.new_high_cost_errors, report.net_utility) == (2, 13, -128.0)
    assert report.block_codes == ("ASYMMETRIC_COST_REGRESSION", "UNVERIFIED_PR_COVERAGE")
    assert report.unverified_prs == ("q3",)
    assert report.bisect_order == ("q3", "q1", "q2", "q5", "q4", "q6")
    assert report.max_bisect_steps == 3
    first = report.bisect_plan[0]
    assert (first.range_start, first.midpoint_index, first.range_end) == (0, 2, 5)
    assert first.left_pr_ids == ("q1", "q2")
    assert first.right_pr_ids == ("q4", "q5", "q6")
    assert evaluate_integration_gate([payload]) == report
    assert evaluate_integration_gate([{"newly_solved": 2, "new_high_cost_errors": 13}, *payload["pr_stack"]]) == report
    assert json.loads(json.dumps(report.to_dict(), allow_nan=False))["bisect_plan"][0]["midpoint_pr_id"] == "q3"


def test_integration_bisection_finds_any_first_failure_within_reported_bound():
    for size in range(1, 34):
        stack = [{"pr_id": i, "coverage_status": "FULL"} for i in range(size)]
        result = evaluate_integration_gate({"pr_stack": stack, "newly_solved": 0, "new_high_cost_errors": 1})
        assert result.block_codes == ("ASYMMETRIC_COST_REGRESSION",)
        assert result.max_bisect_steps == math.ceil(math.log2(size))
        assert sorted(map(int, result.bisect_order)) == list(range(size))
        steps = {(step.range_start, step.range_end): step for step in result.bisect_plan}
        for first_bad in range(size):
            low, high, known_bad, checks = 0, size - 1, size - 1, 0
            while low <= high and low < known_bad:
                mid = steps[low, high].midpoint_index
                assert low <= mid <= high and mid < known_bad
                if mid >= first_bad:
                    known_bad, high = mid, mid - 1
                else:
                    low = mid + 1
                checks += 1
            assert known_bad == first_bad and checks <= result.max_bisect_steps


def test_integration_coverage_and_decimal_utility_tie():
    stack = [
        {"pr_id": "a", "coverage_status": "full"},
        {"pr_id": "b", "coverage_status": " partial ", "synthetic_unit_fixture": "test_new_join"},
        {"pr_id": "c", "coverage_status": "not run", "synthetic_fixture": {
            "path": "tests/test_cache.py", "exercises_changed_branch": True,
        }},
        {"pr_id": "d", "coverage_status": "NOT_RUN", "synthetic_fixture": {
            "test_id": "test_prune", "exercises_changed_branch": True,
        }},
    ]
    payload = {"pr_stack": stack, "newly_solved": 1, "new_high_cost_errors": 3}
    report = evaluate_integration_gate(payload, fp_cost=0.1, fn_cost=0.3)
    assert report.verdict == "ALLOW_MERGE"
    assert report.allow_merge and not report.block_codes and not report.unverified_prs
    assert report.net_utility == 0 and not report.cost_regressed
    assert report.bisect_plan == report.bisect_order == () and report.max_bisect_steps == 0
    assert evaluate_integration_gate(payload, fp_cost=0.1, fn_cost=0.31).net_utility == pytest.approx(0.01)
    assert evaluate_integration_gate(payload, fp_cost=0.1, fn_cost=0.29).cost_regressed


@pytest.mark.parametrize("evidence", [
    {}, {"synthetic_fixture": " "}, {"synthetic_unit_fixture": "test", "exercises_changed_branch": False},
    {"synthetic_fixture": {"path": "test.py"}},
    {"synthetic_fixture": {"path": "test.py", "exercises_changed_branch": False}},
    {"synthetic_fixture": {"test_id": "  ", "exercises_changed_branch": True}},
    {"synthetic_fixture": {"path": "test.py", "exercises_changed_branch": 1}},
    {"synthetic_fixture": {"test_id": "test", "exercises_changed_branch": True}, "exercises_changed_branch": False},
])
def test_integration_unverified_when_fixture_cannot_cover_branch(evidence):
    stack = [{"pr_id": status, "coverage_status": status, **evidence} for status in ("PARTIAL", "NOT_RUN")]
    report = evaluate_integration_gate({"pr_stack": stack, "newly_solved": 20, "new_high_cost_errors": 0})
    assert report.verdict == "BLOCK_UNVERIFIED_PR_COVERAGE" and not report.allow_merge
    assert report.unverified_prs == ("PARTIAL", "NOT_RUN")
    assert report.block_codes == ("UNVERIFIED_PR_COVERAGE",) and not report.bisect_plan


def test_integration_counts_transitions_once_and_pairs_reordered_cases():
    stack = [{"pr_id": "a", "coverage_status": "FULL"}]
    before = [
        {"case_id": "a", "solved": False, "high_cost_error": False},
        {"case_id": "b", "solved": True, "high_cost_error": False},
        {"case_id": "c", "solved": False, "high_cost_error": True},
    ]
    after = [
        {"case_id": "a", "solved": True, "high_cost_error": False},
        {"case_id": "b", "solved": False, "high_cost_error": True},
        before[2],
    ]
    result = evaluate_integration_gate({"pr_stack": stack, "before": before, "after": after[::-1]})
    assert (result.newly_solved, result.new_high_cost_errors, result.net_utility) == (1, 1, -9)
    deltas = [
        {"before": before[0], "after": after[0]},
        {"case_id": "b", "before_solved": 1, "after_solved": 0, "high_cost_error_before": 0, "high_cost_error_after": 1},
        {"case_id": "c", "newly_solved": False, "new_high_cost_error": False},
    ]
    assert evaluate_integration_gate({"pr_stack": stack, "case_deltas": deltas}) == result
    assert evaluate_integration_gate([{"pr_stack": stack}, *deltas]) == result
    for record in before + after:
        record.pop("case_id", None)
    assert evaluate_integration_gate({"pr_stack": stack, "before": before, "after": after}) == result


@pytest.mark.parametrize("bad", [True, -1, math.nan, math.inf, "0", None])
def test_integration_rejects_malformed_costs_and_counts(bad):
    payload = build_demo_integration_gate_payload()
    for field in ("fp_cost", "fn_cost"):
        with pytest.raises(ValueError, match=field):
            evaluate_integration_gate(payload, **{field: bad})
    for field in ("newly_solved", "new_high_cost_errors"):
        with pytest.raises(ValueError, match=field):
            evaluate_integration_gate({**payload, field: bad})


def test_integration_rejects_missing_or_conflicting_evidence():
    pr = {"pr_id": "a", "coverage_status": "FULL"}
    case = {"case_id": "x", "solved": 1, "high_cost_error": 0}
    totals = {"newly_solved": 1, "new_high_cost_errors": 0}
    for invalid in (
        None, [], totals, [totals], {"pr_stack": [pr]}, {**totals, "pr_stack": [pr, pr]},
        {**totals, "pr_stack": [{**pr, "coverage_status": "UNKNOWN"}]},
        {**totals, "pr_stack": [{**pr, "pr_id": True}]},
        {**totals, "pr_stack": [{**pr, "pr_id": " "}]},
        {**totals, "pr_stack": [{**pr, "exercises_changed_branch": "false"}]},
        {**totals, "pr_stack": [{**pr, "changed_files": "path"}]},
        {**totals, "pr_stack": [pr], "case_deltas": []},
        {"pr_stack": [pr], "before": [case, case], "after": [case]},
        {"pr_stack": [pr], "before": [case], "after": [{**case, "case_id": "y"}]},
        {"pr_stack": [pr], "before": [case], "after": [{**case, "high_cost_error": "true"}]},
        {"pr_stack": [pr], "case_deltas": [{"before": case, "after": {"solved": 1}}]},
        {"pr_stack": [pr], "case_deltas": [{"before": case, "after": {**case, "case_id": "y"}}]},
        {"pr_stack": [pr], "case_deltas": [{"before": case, "after": case}] * 2},
        {"pr_stack": [pr], "case_deltas": [{"before": case, "after": case},
                                          {"newly_solved": 1, "new_high_cost_error": 0}]},
        {"pr_stack": [pr], "case_deltas": [{"before": case, "after": case, "newly_solved": 1}]},
    ):
        with pytest.raises(ValueError):
            evaluate_integration_gate(invalid)
    with pytest.raises(ValueError, match="net_utility"):
        evaluate_integration_gate(build_demo_integration_gate_payload(), fp_cost=1e308)


_ROOT = Path(__file__).resolve().parents[1]
_COMMANDS = (
    (("advise", "preflight"), TOOL_READINESS_PREFLIGHT, "BLOCK_MENU_STARVATION", 2),
    (("advise", "five-way-bakeoff"), TOOL_FIVE_WAY_BAKEOFF, "KEEP_ARM4_SPECIALIST_GUIDED_SEARCH", 0),
    (("posttrain", "trace-ledger"), TOOL_TRACE_LEDGER, "UNDERPOWERED_EVAL_SLICE", 0),
    (("advise", "integration-gate"), TOOL_INTEGRATION_GATE, "BLOCK_MERGE_AND_BISECT_PR_STACK", 2),
)


def _cli(*args, status=0, stdin=None):
    proc = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "workshop", *args], cwd=_ROOT, text=True,
        capture_output=True, input=stdin, timeout=30,
    )
    assert proc.returncode == status, (proc.stdout, proc.stderr)
    return proc


def _rpc(calls):
    messages = [
        {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": args}}
        for i, (name, args) in enumerate(calls)
    ]
    proc = _cli("mcp", stdin="".join(json.dumps(message) + "\n" for message in messages))
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [reply["id"] for reply in replies] == list(range(len(calls)))
    return [reply["result"] for reply in replies]


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def test_diagnostic_demos_agree_over_stdio_and_cli(tmp_path):
    replies = _rpc([(tool, {"demo": True}) for _, tool, _, _ in _COMMANDS])
    for reply, (cmd, tool, verdict, status) in zip(replies, _COMMANDS):
        assert not reply["isError"]
        path = tmp_path / f"{tool}.json"
        proc = _cli(*cmd, "--demo", "--out", path, status=status)
        data = json.loads(proc.stdout)
        assert json.loads(path.read_text()) == data == reply["structuredContent"]
        assert json.loads(reply["content"][0]["text"]) == data
        assert data.get("claim_audit", data)["verdict"] == verdict
    gated = _cli("advise", "five-way-bakeoff", "--demo", "--require-arm5-approval", status=2)
    assert json.loads(gated.stdout) == replies[1]["structuredContent"]


def test_preflight_summary_and_records_use_the_same_cli_and_mcp_thresholds(tmp_path):
    demo = build_demo_readiness_preflight_intake()
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(demo))
    cases = _jsonl(tmp_path / "cases.jsonl", _diagnostics())
    direct = [part for k, v in demo.items() for part in ("--" + k.replace("_", "-"), str(v))]
    flags = ["--min-menu-coverage", "0.16"]
    expected = json.loads(_cli("advise", "preflight", *direct, *flags).stdout)
    assert expected["go_for_training"]
    assert json.loads(_cli("advise", "preflight", "--input", path, *flags).stdout) == expected
    summary_inputs = (demo, {"intake": demo}, {"metrics": demo}, {"records_path": str(path)})
    replies = _rpc([(TOOL_READINESS_PREFLIGHT, {**source, "min_menu_coverage": 0.16}) for source in summary_inputs])
    assert all(reply["structuredContent"] == expected for reply in replies)
    blocked = json.loads(_cli("advise", "preflight", "--input", cases, status=2).stdout)
    assert blocked["record_count"] == 5 and len(blocked["block_codes"]) == 3
    for key, value in (("records", _diagnostics()), ("records_path", cases)):
        assert _rpc([(TOOL_READINESS_PREFLIGHT, {key: value})])[0]["structuredContent"] == blocked


def test_cli_bakeoff_file_overrides_and_approval(tmp_path):
    rows = _bakeoff_cases()
    path = tmp_path / "packet.json"
    path.write_text(json.dumps({"records": rows, "max_verifier_evals": 3, "arm5_deploy_vram_gb": 24}))
    base = ["advise", "five-way-bakeoff", "--input", path, "--require-arm5-approval"]
    assert json.loads(_cli(*base, status=2).stdout)["verdict"] == "BLOCK_VRAM_BUDGET_EXCEEDED"
    promoted = json.loads(_cli(
        *base, "--distilled-student-vram-gb", "6", "--max-deploy-vram-gb", "6", "--min-lift", "0.02",
        "--max-verifier-evals", "3", "--max-cycle-cost-ratio", "1", "--max-action-count-ratio", "1",
        "--max-context-switches-ratio", "1", "--bootstrap-rounds", "50", "--seed", "44",
    ).stdout)
    assert promoted["verdict"] == "APPROVE_STEP4_POSTTRAIN"
    assert promoted["seed"] == 44 and promoted["bootstrap_rounds"] == 50
    assert promoted["cost_budgets"] == {"cycle_cost": 10, "action_count": 4, "context_switches": 2}
    flat = _jsonl(tmp_path / "packet.jsonl", _bakeoff_flatten(rows))
    cli = _cli("advise", "five-way-bakeoff", "--input", flat, "--arm5-deploy-vram-gb", "5")
    args = {"records_path": flat, "arm5_deploy_vram_gb": 5}
    assert json.loads(cli.stdout) == _rpc([(TOOL_FIVE_WAY_BAKEOFF, args)])[0]["structuredContent"]
    assert "max_verifier_evals" in _cli(*base, "--max-verifier-evals", "2", status=2).stderr


def test_trace_ledger_cli_writes_outputs_and_audits_only_requested_claims(tmp_path):
    demo = build_demo_trace_ledger_payload()
    steps = _jsonl(tmp_path / "steps.jsonl", demo["records"])
    dest = tmp_path / "output"
    cmd = ("posttrain", "trace-ledger")
    flags = ("--n-cases", "20", "--model-wins", "17", "--search-wins", "15", "--gbdt-wins", "16")
    result = json.loads(_cli(*cmd, "--input", steps, "--out-dir", dest, *flags).stdout)
    assert result["claim_audit"]["verdict"] == "UNDERPOWERED_EVAL_SLICE"
    summary = json.loads((dest / "ledger_summary.json").read_text())
    assert summary["claim_audit"] == result["claim_audit"]
    for category in ("repair_pairs", "abstain_anchors", "quarantined_repairs"):
        assert load_trace_ledger_jsonl(dest / (category + ".jsonl")) == result[category]
    assert json.loads(_cli(*cmd, "--demo", "--max-repair-cost-ratio", "2").stdout)["repair_pair_count"] == 2
    missing = json.loads(_cli(*cmd, "--demo", *flags[:4]).stdout)["claim_audit"]
    assert missing["verdict"] == "REJECT_MISSING_BASELINES"
    audit = json.loads(_cli(*cmd, *flags, "--min-cases", "20").stdout)
    assert audit["claim_audit"]["verdict"] == "INCONCLUSIVE_CI_OVERLAP"
    replies = _rpc([(TOOL_TRACE_LEDGER, data) for data in (
        demo, {"records_path": steps, **demo["claim_audit"]},
        {"claim_audit": demo["claim_audit"], "min_cases": 20},
    )])
    assert [r["structuredContent"] for r in replies] == [result, result, audit]


def test_integration_cli_and_stdio_gate_allow_and_reject(tmp_path):
    payload = build_demo_integration_gate_payload()
    payload["new_high_cost_errors"] = 1
    path = tmp_path / "stack.json"
    path.write_text(json.dumps(payload))
    cmd = ("advise", "integration-gate", "--input")
    costs = ("--fp-cost", "2", "--fn-cost", "1")
    coverage = json.loads(_cli(*cmd, path, *costs, status=2).stdout)
    assert coverage["verdict"] == "BLOCK_UNVERIFIED_PR_COVERAGE"
    stack = payload.pop("pr_stack")
    stack[2]["synthetic_fixture"] = "test_reorder"
    rows = _jsonl(tmp_path / "stack.jsonl", [payload, *stack])
    allowed = json.loads(_cli(*cmd, rows, *costs).stdout)
    assert allowed["verdict"] == "ALLOW_MERGE" and allowed["net_utility"] == 0
    sources = ({"records_path": rows}, {**payload, "pr_stack": stack}, {"payload": {**payload, "pr_stack": stack}})
    replies = _rpc([(TOOL_INTEGRATION_GATE, {**source, "fp_cost": 2}) for source in sources])
    assert all(r["structuredContent"] == allowed for r in replies)


def test_diagnostics_reject_invalid_sources_and_nonfinite_files(tmp_path):
    bad = tmp_path / "input.json"
    for token in ("NaN", "Infinity", "-Infinity", "1e999"):
        bad.write_text('{"unused":' + token + '}')
        for cmd, tool, _, _ in _COMMANDS:
            proc = _cli(*cmd, "--input", bad, status=2)
            assert "Non-finite" in proc.stderr and "Traceback" not in proc.stderr
            with pytest.raises(ValueError, match="Non-finite"):
                WorkshopMCPServer().dispatch_tool(tool, {"records_path": str(bad)})
        req = '{"id":1,"jsonrpc":"2.0","method":"tools/call","params":{"arguments":{"x":' + token + '}}}'
        assert json.loads(_cli("mcp", stdin=req + "\n").stdout)["error"]["code"] == -32700
    invalid = [(tool, args) for _, tool, _, _ in _COMMANDS for args in (
        {}, {"demo": 1}, {"demo": True, "records": []}, {"records_path": False},
    )]
    invalid.extend([
        (TOOL_READINESS_PREFLIGHT, {"demo": True, "min_menu_coverage": False}),
        (TOOL_READINESS_PREFLIGHT, {"metrics": {}, "intake": {}}),
        (TOOL_FIVE_WAY_BAKEOFF, {"demo": True, "max_verifier_evals": True}),
        (TOOL_TRACE_LEDGER, {"claim_audit": {"n_cases": 20}}),
        (TOOL_TRACE_LEDGER, {"n_cases": 20, "model_wins": True}),
        (TOOL_INTEGRATION_GATE, {"demo": True, "fp_cost": True}),
    ])
    replies = _rpc(invalid)
    assert all(r["isError"] and r["structuredContent"]["error"] == "ValueError" for r in replies)


def test_public_exports_and_mcp_loopback_without_site_packages():
    import specialist_workshop
    import workshop

    names = {"TOOL_READINESS_PREFLIGHT", "TOOL_FIVE_WAY_BAKEOFF", "TOOL_TRACE_LEDGER", "TOOL_INTEGRATION_GATE"}
    for name in ("readiness_preflight", "five_way_bakeoff", "trace_ledger", "integration_gate"):
        module = importlib.import_module(f"workshop.{name}")
        names.update(module.__all__)
    for package in (workshop, specialist_workshop, specialist_workshop.advisor):
        assert names <= set(package.__all__)
        for name in names:
            assert getattr(package, name) is getattr(workshop, name)
    code = (
        "import sys; sys.path.insert(0, 'src'); import specialist_workshop, workshop; "
        "assert 'numpy' not in sys.modules and 'workshop.fast_hist_gbdt' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-S", "-c", code], check=True, cwd=_ROOT, timeout=30)
    assert "14-tool" in _cli("mcp", "--help").stdout
    receipt = json.loads(_cli("mcp", "--self-test").stdout)
    assert receipt["passed"] and receipt["response_frame_count"] == 17
    assert tuple(receipt["tools"]) == ALL_MCP_TOOL_NAMES and len(set(ALL_MCP_TOOL_NAMES)) == 14
    assert tuple(spec["name"] for spec in MCP_TOOLS_SPEC) == ALL_MCP_TOOL_NAMES
    assert all(len(spec["description"].split()) <= 25 for spec in MCP_TOOLS_SPEC)


def test_one_lucky_bootstrap_draw_cannot_promote_without_tail_support():
    payload = build_demo_five_way_bakeoff_payload()
    report = evaluate_five_way_bakeoff(**payload, bootstrap_rounds=1)
    assert report.arm5_vs_arm4.ci95_low == 0
    assert report.verdict == "KEEP_ARM4_SPECIALIST_GUIDED_SEARCH"


def test_repair_costs_use_consistent_units_and_check_later_failures():
    with pytest.raises(ValueError, match="cost_metrics"):
        compile_trace_ledger([_trace_step(), _trace_step("fold", True, cost_metrics={"action_count": 1})])
    rows = [_trace_step(), _trace_step("fold", True, 11), _trace_step("peel", cost=1)]
    report = compile_trace_ledger(rows)
    assert [pair.failed_attempt.attempt_id for pair in report.repair_pairs] == ["start"]


def test_contradictory_and_quarantined_attempts_stay_out_of_abstain_training():
    failed = _trace_step(candidate_margins=[-1])
    with pytest.raises(ValueError, match="solvable"):
        compile_trace_ledger([{**failed, "solvable": True}])
    candidate = dict(failed, attempt_id="retry", candidate_repair=True)
    report = compile_trace_ledger([candidate])
    assert report.quarantined_repairs and not report.abstain_anchors
    report = compile_trace_ledger([failed, candidate])
    anchor, = report.abstain_anchors
    assert len(anchor.attempts) == len(anchor.certificates) == 1
    assert not anchor.attempts[0].candidate_repair


def test_integration_nested_and_jsonl_costs_cannot_be_silently_ignored(tmp_path):
    pr = {"pr_id": "q", "coverage_status": "FULL"}
    header = {"newly_solved": 11, "new_high_cost_errors": 1, "fp_cost": 20}
    payload = {**header, "pr_stack": [pr]}
    path = _jsonl(tmp_path / "header.jsonl", [header, pr])
    args = [payload, {"payload": payload}, {"records": [payload]}, {"records_path": path}]
    for reply in _rpc([(TOOL_INTEGRATION_GATE, arg) for arg in args]):
        assert reply["structuredContent"]["net_utility"] == -9
        assert not reply["structuredContent"]["allow_merge"]
    override = _cli("advise", "integration-gate", "--input", path, "--fp-cost", "10")
    assert json.loads(override.stdout)["allow_merge"]


def test_large_integer_repair_budget_retains_single_unit_regressions():
    huge = 2**53
    for failed in (_trace_step(cost=huge), _trace_step(baseline_cost=huge)):
        result = compile_trace_ledger([failed, _trace_step("inline", True, huge + 1)], max_repair_cost_ratio=1)
        assert not result.repair_pairs
        assert result.quarantined_repairs[0].attempt.cost == huge + 1


def test_jsonl_single_documents_and_claim_sources_do_not_mix(tmp_path):
    server = WorkshopMCPServer()
    for tool, doc in (
        (TOOL_READINESS_PREFLIGHT, build_demo_readiness_preflight_intake()),
        (TOOL_FIVE_WAY_BAKEOFF, build_demo_five_way_bakeoff_payload()),
        (TOOL_TRACE_LEDGER, build_demo_trace_ledger_payload()),
        (TOOL_INTEGRATION_GATE, build_demo_integration_gate_payload()),
    ):
        path = _jsonl(tmp_path / f"{tool}.jsonl", [doc])
        assert server.dispatch_tool(tool, {"records_path": path}) == server.dispatch_tool(tool, {"demo": True})
    old = {"n_cases": 100, "model_wins": 80, "search_wins": 2, "gbdt_wins": 1}
    path = _jsonl(tmp_path / "old.jsonl", [old])
    result = server.dispatch_tool(TOOL_TRACE_LEDGER, {"records_path": path, "n_cases": 500, "model_wins": 450})
    assert result["claim_audit"]["verdict"] == "REJECT_MISSING_BASELINES"
