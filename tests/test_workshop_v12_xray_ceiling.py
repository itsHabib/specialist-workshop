"""Unit, integration, and property verification suite for Workshop v12 AST X-Ray and Pipeline Ceiling."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import types
from typing import Any

import pytest

from tests.test_domain_neutrality import (
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _compile_word_regex,
)
from workshop.ast_xray import (
    HarvestedAxis,
    PolicyXRayReport,
    VerifiedEdgePolicy,
    harvest_polyglot_thresholds,
    harvest_python_cell_space,
    xray_policy_function,
)
from workshop.cegis_repair import MAX_EDGE_BYTES
from workshop.handoff_contracts import (
    CODE_DOMAIN_ENVELOPE_EXCEEDED,
    CODE_TRIGGER_STARVATION_NOOP,
    StageContractSpec,
)
from workshop.pipeline_ceiling import (
    FieldRescueCandidate,
    PipelineCeilingReport,
    StageCeilingRow,
    diagnose_pipeline_ceiling,
)
from workshop.rule_prover import (
    CellSpaceOverflowError,
    FeatureAxis,
    MonotoneSpec,
    PolicyProofCertificate,
)


REPO_ROOT = Path(__file__).resolve().parent.parent

BUILDER_A_V12_FILES = (
    "workshop/ast_xray.py",
    "workshop/pipeline_ceiling.py",
    "tests/test_workshop_v12_xray_ceiling.py",
)

ROUTE_ACTION_ORDER = ("DEFER", "NORMAL", "EXPEDITE", "CRITICAL")

MODULE_URGENCY_HIGH = 80
MODULE_URGENCY_MEDIUM = 50
MODULE_MAX_RETRIES = 3
MODULE_MINIMUM_DELTA = -5
MODULE_PRIORITY_TIERS = ("gold", "platinum")


def _module_is_priority_tier(tier_value: str) -> bool:
    return tier_value in MODULE_PRIORITY_TIERS


def _hop2_live_band(score: int) -> str:
    if score >= 80:
        return "CRITICAL"
    elif score >= 40:
        return "EXPEDITE"
    else:
        return "NORMAL"


def _hop1_live_delegate(score: int) -> str:
    if score < 0:
        return "DEFER"
    return _hop2_live_band(score)


def _two_hop_live_policy(score: int, paused: bool) -> str:
    if paused:
        return "DEFER"
    return _hop1_live_delegate(score)


def _hop2_with_shadowed_branch(score: int) -> str:
    if score >= 80:
        return "CRITICAL"
    elif score >= 95:
        return "CRITICAL"  # shadowed dead branch inside 2-hop module helper
    return "NORMAL"


def _hop1_shadow_delegate(score: int) -> str:
    return _hop2_with_shadowed_branch(score)


def _two_hop_shadow_policy(score: int) -> str:
    return _hop1_shadow_delegate(score)


def _module_retry_over_limit(retries_count: int) -> bool:
    if retries_count > MODULE_MAX_RETRIES:
        return True
    elif retries_count > 99 and retries_count < 10:
        return True  # unreachable dead branch inside transitive module helper
    return False


def _legacy_dict_routing_policy(ctx: dict[str, Any]) -> str:
    urgency = ctx.get("urgency", 0)
    tier = ctx["tier"]
    retries = ctx.get("retries", 0)
    paused = ctx.get("paused", False)

    if paused:
        return "DEFER"
    if urgency < 10 and urgency > 40:
        return "DEFER"  # impossible dead branch inside main policy
    if _module_retry_over_limit(retries):
        return "DEFER"
    # Bug 1 (rule shadowing cliff): standard tier at urgency >= 80 drops to DEFER,
    # whereas urgency in [50, 79] below returns EXPEDITE!
    if urgency >= MODULE_URGENCY_HIGH and not _module_is_priority_tier(tier):
        return "DEFER"
    if urgency >= MODULE_URGENCY_HIGH and _module_is_priority_tier(tier):
        return "CRITICAL"
    if urgency >= MODULE_URGENCY_MEDIUM:
        return "EXPEDITE"
    return "NORMAL"


def _legacy_kwarg_routing_policy(urgency: int, tier: str, retries: int = 0) -> str:
    if _module_retry_over_limit(retries):
        return "DEFER"
    # Off-by-one `<` vs `<=` boundary cliff: urgency > 80 gets CRITICAL,
    # 50 <= urgency < 80 gets EXPEDITE, leaving urgency == 80 falling through to DEFER!
    if urgency > MODULE_URGENCY_HIGH:
        return "CRITICAL" if _module_is_priority_tier(tier) else "EXPEDITE"
    if MODULE_URGENCY_MEDIUM <= urgency < MODULE_URGENCY_HIGH:
        return "EXPEDITE"
    if urgency < MODULE_MINIMUM_DELTA:
        return "DEFER"
    return "NORMAL"


# ---------------------------------------------------------------------------
# 0. Strict Domain-Neutrality Gate
# ---------------------------------------------------------------------------


def test_v12_xray_and_ceiling_files_pass_strict_domain_neutrality() -> None:
    strict_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    offenses: list[str] = []
    for rel_path in BUILDER_A_V12_FILES:
        abs_path = REPO_ROOT / rel_path
        assert abs_path.is_file(), f"Expected file {rel_path} to exist"
        content = abs_path.read_text(encoding="utf-8")
        for lineno, line in enumerate(content.splitlines(), start=1):
            match = strict_pattern.search(line)
            if match is not None:
                offenses.append(f"{rel_path}:{lineno}: matched {match.group(0)!r}")
    assert not offenses, "Domain-neutrality violation:\n" + "\n".join(offenses)


# ---------------------------------------------------------------------------
# 1. Module 1: workshop/ast_xray.py
# ---------------------------------------------------------------------------


def test_harvest_python_cell_space_dict_input_constants_and_transitive_helpers() -> None:
    space, harvested = harvest_python_cell_space(_legacy_dict_routing_policy)
    by_name: dict[str, HarvestedAxis] = {h.name: h for h in harvested}

    assert set(by_name.keys()) == {"urgency", "tier", "retries", "paused"}
    assert by_name["urgency"].kind == "numeric"
    assert set(by_name["urgency"].raw_thresholds) == {10, 40, 50, 80}

    assert by_name["tier"].kind == "categorical"
    assert by_name["tier"].values == ("gold", "platinum", "__other__")

    assert by_name["retries"].kind == "numeric"
    assert set(by_name["retries"].raw_thresholds) == {3, 10, 99}

    assert by_name["paused"].kind == "boolean"
    assert by_name["paused"].values == (False, True)
    assert space.cell_count > 0


def test_harvest_python_cell_space_kwarg_chained_comparisons_and_negatives() -> None:
    space, harvested = harvest_python_cell_space(_legacy_kwarg_routing_policy)
    by_name = {h.name: h for h in harvested}

    assert [h.name for h in harvested] == ["urgency", "tier", "retries"]
    assert by_name["urgency"].raw_thresholds == (-5, 50, 80)
    # Must contain representative strictly below -5, exact boundaries -5/50/80, interior midpoints, and > 80.
    u_vals = by_name["urgency"].values
    assert any(v < -5 for v in u_vals)
    assert -5 in u_vals and 50 in u_vals and 80 in u_vals
    assert any(-5 < v < 50 for v in u_vals)
    assert any(50 < v < 80 for v in u_vals)
    assert any(v > 80 for v in u_vals)

    assert by_name["tier"].values == ("gold", "platinum", "__other__")
    assert space.index_of({"urgency": 79, "tier": "gold", "retries": 0}) != space.index_of(
        {"urgency": 80, "tier": "gold", "retries": 0}
    )


def test_harvest_python_source_string_floats_ternary_and_extra_axes_merge() -> None:
    source = """
    LOW_CONF = 0.5
    HIGH_CONF = 0.8

    def score_gate(req):
        if not req.active:
            return "DEFER"
        if 0.0 <= req.confidence < LOW_CONF:
            return "NORMAL"
        return "CRITICAL" if req.confidence >= HIGH_CONF and req.channel == "urgent" else "EXPEDITE"
    """
    extra = (
        FeatureAxis.numeric("confidence", 0.0, 1.0, (0.25,)),
        FeatureAxis.categorical("region", ("us", "eu")),
    )
    space, harvested = harvest_python_cell_space(source, fn_name="score_gate", extra_axes=extra)
    by_name = {h.name: h for h in harvested}

    assert set(by_name.keys()) == {"active", "confidence", "channel", "region"}
    assert by_name["active"].kind == "boolean"
    assert by_name["channel"].values == ("urgent", "__other__")
    assert by_name["region"].values == ("us", "eu")

    conf_axis = next(a for a in space.axes if a.name == "confidence")
    assert conf_axis.thresholds == (0.25, 0.5, 0.8)
    assert 0.5 in conf_axis.values and 0.8 in conf_axis.values
    assert any(0.5 < v < 0.8 for v in conf_axis.values)

    with pytest.raises(CellSpaceOverflowError):
        harvest_python_cell_space(source, fn_name="score_gate", extra_axes=extra, max_cells=5)


def test_xray_dict_policy_catches_shadowing_cliff_dead_branches_and_repairs_under_15kb() -> None:
    # Verify pre-repair shadowing bug directly on 79 -> 80:
    assert _legacy_dict_routing_policy(
        {"urgency": 79, "tier": "standard", "retries": 0, "paused": False}
    ) == "EXPEDITE"
    assert _legacy_dict_routing_policy(
        {"urgency": 80, "tier": "standard", "retries": 0, "paused": False}
    ) == "DEFER"

    # Install a dummy pre-existing trace function to prove xray_policy_function restores it in finally.
    trace_events: list[str] = []

    def _prior_tracer(frame: Any, event: str, arg: Any) -> Any:
        if event == "call" and frame.f_code.co_name == "_legacy_dict_routing_policy":
            trace_events.append(event)
        return _prior_tracer

    sys.settrace(_prior_tracer)
    try:
        report: PolicyXRayReport = xray_policy_function(
            _legacy_dict_routing_policy,
            action_order=ROUTE_ACTION_ORDER,
            monotone_specs=(
                MonotoneSpec("urgency", "non_decreasing"),
                MonotoneSpec("retries", "non_increasing"),
            ),
            repair=True,
        )
        assert sys.gettrace() is _prior_tracer
    finally:
        sys.settrace(None)

    assert len(trace_events) > 0
    assert report.function_name == "_legacy_dict_routing_policy"
    assert report.initial_certificate.totality_ok is True
    assert report.initial_certificate.monotonicity_ok is False
    assert report.initial_certificate.verified is False

    # Monotone cliff on urgency must be reported.
    assert len(report.non_monotone_cliffs) >= 1
    urgency_cliff = next(c for c in report.non_monotone_cliffs if c["feature"] == "urgency")
    assert urgency_cliff["action_low"] == "EXPEDITE"
    assert urgency_cliff["action_high"] == "DEFER"
    assert urgency_cliff["high_value"] == 80

    # Both dead branches (one in main policy, one in transitive helper) must be caught.
    assert len(report.dead_branch_lines) == 2
    source_lines = Path(__file__).read_text(encoding="utf-8").splitlines()
    dead_snippets = [source_lines[line_no - 1].strip() for line_no in report.dead_branch_lines]
    assert any("impossible dead branch inside main policy" in s for s in dead_snippets)
    assert any("unreachable dead branch inside transitive module helper" in s for s in dead_snippets)

    # Repaired VerifiedEdgePolicy must be verified, < 15 KB, and eliminate the 79 -> 80 drop.
    assert report.repaired_result is not None
    assert report.repaired_result.verified is True
    edge = report.repaired_result.edge_policy
    assert isinstance(edge, VerifiedEdgePolicy)
    encoded = edge.to_json()
    assert len(encoded.encode("utf-8")) < MAX_EDGE_BYTES
    assert report.changed_cell_count > 0

    reloaded = VerifiedEdgePolicy.from_json(encoded)
    act_79 = reloaded.evaluate({"urgency": 79, "tier": "__other__", "retries": 0, "paused": False})
    act_80 = reloaded.evaluate({"urgency": 80, "tier": "__other__", "retries": 0, "paused": False})
    assert ROUTE_ACTION_ORDER.index(act_80) >= ROUTE_ACTION_ORDER.index(act_79)
    assert act_79 == "EXPEDITE"
    assert act_80 == "EXPEDITE"

    serialized = json.dumps(report.to_dict())
    assert "_legacy_dict_routing_policy" in serialized


def test_xray_kwarg_policy_catches_off_by_one_boundary_and_invariant_violation() -> None:
    # At exact boundary urgency=80, `< 80` and `> 80` both fail -> falls through to NORMAL!
    assert _legacy_kwarg_routing_policy(urgency=79, tier="gold", retries=0) == "EXPEDITE"
    assert _legacy_kwarg_routing_policy(urgency=80, tier="gold", retries=0) == "NORMAL"
    assert _legacy_kwarg_routing_policy(urgency=81, tier="gold", retries=0) == "CRITICAL"

    def _tier0_guard(cell: dict[str, Any], action: str) -> tuple[bool, str]:
        if cell["urgency"] >= 80 and cell["tier"] in ("gold", "platinum") and cell["retries"] <= 3:
            return action == "CRITICAL", "priority_urgent_must_be_critical"
        return True, "ok"

    def _safe_fallback(urgency: int, tier: str, retries: int) -> str:
        if urgency >= 80 and tier in ("gold", "platinum") and retries <= 3:
            return "CRITICAL"
        return "NORMAL"

    report = xray_policy_function(
        _legacy_kwarg_routing_policy,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(
            MonotoneSpec("urgency", "non_decreasing"),
            MonotoneSpec("retries", "non_increasing"),
        ),
        tier0_invariant=_tier0_guard,
        tier0_safe_fallback=_safe_fallback,
        repair=True,
    )

    assert report.initial_certificate.monotonicity_ok is False
    assert report.initial_certificate.tier0_ok is False
    assert len(report.non_monotone_cliffs) >= 1
    assert len(report.invariant_violations) == 1
    assert report.invariant_violations[0]["clause"] == "priority_urgent_must_be_critical"
    assert report.invariant_violations[0]["x"]["urgency"] == 80

    assert report.repaired_result is not None
    assert report.repaired_result.verified is True
    edge = report.repaired_result.edge_policy
    assert edge is not None
    assert len(edge.to_json().encode("utf-8")) < MAX_EDGE_BYTES
    assert edge.evaluate({"urgency": 80, "tier": "gold", "retries": 0}) == "CRITICAL"
    assert edge.evaluate({"urgency": 80, "tier": "__other__", "retries": 0}) == "EXPEDITE"


def test_xray_verified_policy_and_repair_disabled_behavior() -> None:
    def _clean_monotone_policy(urgency: int, paused: bool) -> str:
        if paused:
            return "DEFER"
        if urgency >= 80:
            return "CRITICAL"
        if urgency >= 40:
            return "EXPEDITE"
        return "NORMAL"

    clean_report = xray_policy_function(
        _clean_monotone_policy,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(
            MonotoneSpec("urgency", "non_decreasing"),
            MonotoneSpec("paused", "non_increasing"),
        ),
        repair=True,
    )
    assert clean_report.initial_certificate.verified is True
    assert clean_report.non_monotone_cliffs == ()
    assert clean_report.invariant_violations == ()
    assert clean_report.dead_branch_lines == ()
    assert clean_report.repaired_result is None
    assert clean_report.changed_cell_count == 0

    no_repair_report = xray_policy_function(
        _legacy_kwarg_routing_policy,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(MonotoneSpec("urgency", "non_decreasing"),),
        repair=False,
    )
    assert no_repair_report.initial_certificate.verified is False
    assert no_repair_report.repaired_result is None
    assert no_repair_report.changed_cell_count == 0


def test_xray_attribute_request_container_policy() -> None:
    def _request_object_policy(req: Any) -> str:
        if req.locked:
            return "DEFER"
        if req.score >= 0.75 and req.segment == "enterprise":
            return "CRITICAL"
        if req.score >= 0.40:
            return "EXPEDITE"
        return "NORMAL"

    report = xray_policy_function(
        _request_object_policy,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(MonotoneSpec("score", "non_decreasing"),),
    )
    assert report.initial_certificate.verified is True
    assert {h.name for h in report.harvested_axes} == {"locked", "score", "segment"}


def test_harvest_polyglot_thresholds_go_policy() -> None:
    go_source = """
    package policy

    const (
        urgentThreshold = 80
        lowThreshold = 20
    )

    // Commented threshold must be ignored: if req.Urgency > 9999 { return "CRITICAL" }
    func DecideAction(req Request) string {
        u := req.Urgency
        if req.Paused || !req.Enabled {
            return "DEFER"
        }
        switch req.Tier {
        case "gold", "platinum":
            if u >= urgentThreshold || req.Confidence > 0.85 {
                return "CRITICAL"
            }
        case "standard":
            if u < lowThreshold {
                return "DEFER"
            }
        }
        return "NORMAL"
    }
    """
    space, harvested = harvest_polyglot_thresholds(go_source, language="go")
    by_name = {h.name: h for h in harvested}

    assert set(by_name.keys()) == {"Urgency", "Paused", "Enabled", "Tier", "Confidence"}
    assert by_name["Urgency"].kind == "numeric"
    assert by_name["Urgency"].raw_thresholds == (20, 80)
    assert 9999 not in by_name["Urgency"].raw_thresholds
    assert by_name["Confidence"].raw_thresholds == (0.85,)
    assert by_name["Tier"].values == ("gold", "platinum", "standard", "__other__")
    assert by_name["Paused"].values == (False, True)
    assert by_name["Enabled"].values == (False, True)
    assert space.cell_count > 0


def test_harvest_polyglot_thresholds_js_and_ts_policy() -> None:
    js_source = """
    const MAX_RETRIES = 4;
    const MIN_SCORE = -10;
    /* Ignore block comment: ctx.urgency >= 777 */
    function decideRoute(ctx) {
      if (ctx.maintenance || !ctx.verified) {
        return "DEFER";
      }
      if (["gold", "platinum"].includes(ctx.tier) && ctx.urgency >= 85) {
        return "CRITICAL";
      }
      if (ctx.retries > MAX_RETRIES || ctx.delta <= MIN_SCORE) {
        return "DEFER";
      }
      switch (ctx.channel) {
        case "api":
        case "batch":
          return ctx.ratio >= 0.6 ? "EXPEDITE" : "NORMAL";
        default:
          return "NORMAL";
      }
    }
    """
    space, harvested = harvest_polyglot_thresholds(js_source, language="js")
    by_name = {h.name: h for h in harvested}

    assert set(by_name.keys()) == {
        "maintenance",
        "verified",
        "tier",
        "urgency",
        "retries",
        "delta",
        "channel",
        "ratio",
    }
    assert by_name["maintenance"].kind == "boolean"
    assert by_name["verified"].kind == "boolean"
    assert by_name["tier"].values == ("gold", "platinum", "__other__")
    assert by_name["channel"].values == ("api", "batch", "__other__")
    assert by_name["urgency"].raw_thresholds == (85,)
    assert by_name["retries"].raw_thresholds == (4,)
    assert by_name["delta"].raw_thresholds == (-10,)
    assert by_name["ratio"].raw_thresholds == (0.6,)
    assert space.cell_count > 0

    with pytest.raises(ValueError, match="unsupported language"):
        harvest_polyglot_thresholds(js_source, language="fortran")


# ---------------------------------------------------------------------------
# 2. Module 2: workshop/pipeline_ceiling.py
# ---------------------------------------------------------------------------


def _build_four_stage_routing_records() -> list[dict[str, Any]]:
    """Construct a 4-stage trace where Stage 1->2 (`sanitize` -> `compact`) drops `retry_reason`.

    40 cases total across 2 tiers ("standard", "priority") and 2 retry reasons ("timeout", "quota"):
    - ("priority", "timeout"): 10 cases -> EXPEDITE
    - ("priority", "quota"):   10 cases -> DEFER
    - ("standard", "timeout"): 15 cases -> NORMAL
    - ("standard", "quota"):    5 cases -> NORMAL  (wait: make standard split 10 NORMAL vs 0, or 15 vs 5!)
    Let's check exact counts for 75% ceiling:
    - Bucket 1 (`tier="priority"`, 20 cases): 10 EXPEDITE (`timeout`) + 10 DEFER (`quota`) -> max wins = 10/20!
    - Bucket 2 (`tier="standard"`, 20 cases): 20 NORMAL (`timeout` and `quota` both NORMAL) -> max wins = 20/20!
    Total wins after dropping `retry_reason` = (10 + 20) / 40 = 30 / 40 = 75.0% exact!
    Total wins with `retry_reason` retained = (10 + 10 + 20) / 40 = 40 / 40 = 100.0% exact!
    """
    records: list[dict[str, Any]] = []
    specs = [
        ("priority", "timeout", "EXPEDITE", 10),
        ("priority", "quota", "DEFER", 10),
        ("standard", "timeout", "NORMAL", 10),
        ("standard", "quota", "NORMAL", 10),
    ]
    seq = 0
    for tier, retry_reason, target, count in specs:
        for _ in range(count):
            seq += 1
            records.append(
                {
                    "case_id": f"case_{seq:03d}",
                    "target_action": target,
                    "stage_states": {
                        "intake": {
                            "tier": tier,
                            "retry_reason": retry_reason,
                            "noise_flag": "const_v1",
                        },
                        "sanitize": {
                            "tier": tier,
                            "retry_reason": retry_reason,
                        },
                        "compact": {
                            # Drops `retry_reason` here (Stage 1 -> Stage 2 transition)!
                            "tier": tier,
                        },
                        "dispatch": {
                            "tier": tier,
                            "dispatch_ready": True,
                        },
                    },
                }
            )
    return records


def test_pipeline_ceiling_pinpoints_stage_drop_impossibility_and_single_field_rescue() -> None:
    records = _build_four_stage_routing_records()
    report: PipelineCeilingReport = diagnose_pipeline_ceiling(records, target_accuracy=0.95)

    assert len(report.stages) == 4
    s0, s1, s2, s3 = report.stages
    assert isinstance(s0, StageCeilingRow)

    assert (s0.stage_name, s0.distinct_buckets, s0.attainable_accuracy) == ("intake", 4, pytest.approx(1.0))
    assert (s1.stage_name, s1.distinct_buckets, s1.attainable_accuracy) == ("sanitize", 4, pytest.approx(1.0))
    assert s1.dropped_fields == ("noise_flag",)
    assert s1.accuracy_drop_from_previous == pytest.approx(0.0)

    assert s2.stage_name == "compact"
    assert s2.distinct_buckets == 2
    assert s2.attainable_wins == 30
    assert s2.total_cases == 40
    assert s2.attainable_accuracy == pytest.approx(0.75)
    assert s2.accuracy_drop_from_previous == pytest.approx(0.25)
    assert s2.dropped_fields == ("retry_reason",)

    assert s3.stage_name == "dispatch"
    assert s3.distinct_buckets == 2
    assert s3.attainable_accuracy == pytest.approx(0.75)
    assert s3.accuracy_drop_from_previous == pytest.approx(0.0)

    assert report.final_ceiling_accuracy == pytest.approx(0.75)
    assert report.target_mathematically_impossible is True
    assert report.bottleneck_stage == "compact"
    assert report.lookup_table_reaches_ceiling is True

    # Single-field rescue ("retry_reason",) must rank #1 ahead of ("noise_flag",) and 2-field subsets.
    assert len(report.top_field_rescues) >= 1
    best: FieldRescueCandidate = report.top_field_rescues[0]
    assert best.fields == ("retry_reason",)
    assert best.restored_accuracy == pytest.approx(1.0)
    assert best.accuracy_gain == pytest.approx(0.25)
    assert best.clears_target is True

    sankey = report.render_sankey_text()
    assert "compact" in sankey
    assert "BOTTLENECK" in sankey
    assert "75.0%" in sankey
    assert "retry_reason" in sankey
    assert "IMPOSSIBLE" in sankey

    as_dict = report.to_dict()
    assert json.loads(json.dumps(as_dict))["bottleneck_stage"] == "compact"


def test_pipeline_ceiling_binary_filter_bounds_integration() -> None:
    records = _build_four_stage_routing_records()
    # Under binary_positive_label="EXPEDITE" (10 positives, 30 negatives, target=0.95 -> need 38/40 wins,
    # requiring 28 negative removals when max_positive_loss=0):
    # - At intake/sanitize: 10 positives sit alone in ("priority", "timeout"), all 30 negatives can be removed -> attainable!
    # - At compact/dispatch: 10 positives merge with 10 negatives in ("priority",), leaving only 20 pure negatives -> impossible!
    report_zero_loss = diagnose_pipeline_ceiling(
        records,
        target_accuracy=0.95,
        binary_positive_label="EXPEDITE",
        max_positive_loss=0,
    )
    assert report_zero_loss.stages[0].filter_verdict == "attainable_in_sample"
    assert report_zero_loss.stages[1].filter_verdict == "attainable_in_sample"
    assert report_zero_loss.stages[2].filter_verdict == "impossible"
    assert report_zero_loss.stages[3].filter_verdict == "impossible"

    # Construct two mixed final buckets with (pos=3, neg=8 -> net_gain=5) and (pos=4, neg=10 -> net_gain=6)
    # at max_positive_loss=5 (7 total positives, 18 total negatives, 25 total cases).
    # At target_accuracy = 14/25: required_wins = 14 -> required_net_gain = 14 - 7 = 7;
    # FilterBounds(lower=5, upper=8) on net gains -> "unresolved"!
    fractional_cases: list[dict[str, Any]] = []
    for bucket_tag, pos_n, neg_n in (("g_a", 3, 8), ("g_b", 4, 10)):
        for i in range(pos_n):
            fractional_cases.append(
                {
                    "target_action": "EXPEDITE",
                    "stage_states": {
                        "intake": {"group": bucket_tag, "fine": f"p_{i}"},
                        "final": {"group": bucket_tag},
                    },
                }
            )
        for j in range(neg_n):
            fractional_cases.append(
                {
                    "target_action": "DEFER",
                    "stage_states": {
                        "intake": {"group": bucket_tag, "fine": f"n_{j}"},
                        "final": {"group": bucket_tag},
                    },
                }
            )
    report_partial_loss = diagnose_pipeline_ceiling(
        fractional_cases,
        target_accuracy=14.0 / 25.0,
        binary_positive_label="EXPEDITE",
        max_positive_loss=5,
    )
    assert report_partial_loss.stages[0].filter_verdict == "attainable_in_sample"
    assert report_partial_loss.stages[-1].filter_verdict == "unresolved"


def test_pipeline_ceiling_handoff_contracts_integration() -> None:
    records = _build_four_stage_routing_records()
    handoff_edges = [
        (
            StageContractSpec("intake", residual_output=0.10, max_emitted_skew=0.20),
            StageContractSpec("sanitize", activation_minimum=0.02, max_accepted_skew=0.25),
        ),
        (
            StageContractSpec("sanitize", residual_output=0.04, max_emitted_skew=0.50),
            StageContractSpec("compact", activation_minimum=0.04, max_accepted_skew=0.30),
        ),
    ]
    report = diagnose_pipeline_ceiling(records, target_accuracy=0.95, handoff_edges=handoff_edges)
    codes = {v["code"] for v in report.handoff_violations}
    assert codes == {CODE_TRIGGER_STARVATION_NOOP, CODE_DOMAIN_ENVELOPE_EXCEEDED}
    assert "Handoff contract violations: 2" in report.render_sankey_text()


def test_pipeline_ceiling_multi_field_rescue_ranking_and_coarsened_field_detection() -> None:
    # Construct 4 distinct regimes determined jointly by (latency_ms, payload_kb).
    # Stage 1 coarsens `latency_ms` from exact number to "any" (altered, not deleted!)
    # and drops `payload_kb`. Neither 1-field rescue alone reaches 1.0, while the 2-field rescue reaches 1.0.
    cases: list[dict[str, Any]] = []
    combos = [
        (15, 4, "FAST_SMALL"),
        (15, 512, "FAST_LARGE"),
        (250, 4, "SLOW_SMALL"),
        (250, 512, "SLOW_LARGE"),
    ]
    for lat, kb, action in combos:
        for _ in range(5):
            cases.append(
                {
                    "acceptable_actions": [action],
                    "stage_states": {
                        "intake": {"latency_ms": lat, "payload_kb": kb, "irrelevant": 1},
                        "final": {"latency_ms": "coarsened_bucket"},
                    },
                }
            )

    report = diagnose_pipeline_ceiling(cases, target_accuracy=0.95, max_rescue_arity=2)
    assert report.final_ceiling_accuracy == pytest.approx(0.25)
    assert report.target_mathematically_impossible is True

    # Only the 2-field rescue ("latency_ms", "payload_kb") clears target=0.95 (achieving 1.0),
    # so it must rank #1 ahead of 1-field rescues that only achieve 0.50 (`clears_target=False`).
    top = report.top_field_rescues[0]
    assert top.fields == ("latency_ms", "payload_kb")
    assert top.restored_accuracy == pytest.approx(1.0)
    assert top.clears_target is True

    one_field_candidates = [c for c in report.top_field_rescues if len(c.fields) == 1]
    assert one_field_candidates[0].restored_accuracy == pytest.approx(0.50)
    assert one_field_candidates[0].clears_target is False


def test_pipeline_ceiling_bottleneck_tie_breaks_by_earliest_drop_below_target() -> None:
    # 10 cases; target_accuracy = 0.80.
    # s0: 10/10 = 1.00
    # s1:  8/10 = 0.80 (drop = 0.20, still >= 0.80!)
    # s2:  6/10 = 0.60 (drop = 0.20, earliest stage among tied max-drops that drops below 0.80!)
    # s3:  6/10 = 0.60 (drop = 0.00)
    records: list[dict[str, Any]] = []
    for idx in range(10):
        action = "A" if idx < 6 else ("B" if idx < 8 else ("C" if idx == 8 else "D"))
        s0_key = idx
        # Merge idx 8 ("C") with idx 0 ("A") and idx 9 ("D") with idx 1 ("A") -> loses 2 wins (10 -> 8)
        s1_key = 0 if idx in (0, 8) else (1 if idx in (1, 9) else idx)
        # Merge idx 6 ("B") with idx 2 ("A") and idx 7 ("B") with idx 3 ("A") -> loses 2 more wins (8 -> 6)
        s2_key = 2 if idx in (2, 6) else (3 if idx in (3, 7) else s1_key)
        records.append(
            {
                "target_action": action,
                "stage_states": {
                    "s0": {"k": s0_key},
                    "s1": {"k": s1_key},
                    "s2": {"k": s2_key},
                    "s3": {"k": s2_key},
                },
            }
        )

    report = diagnose_pipeline_ceiling(records, target_accuracy=0.80)
    assert report.stages[1].accuracy_drop_from_previous == pytest.approx(0.20)
    assert report.stages[2].accuracy_drop_from_previous == pytest.approx(0.20)
    assert report.bottleneck_stage == "s2"


def test_pipeline_ceiling_input_validation_errors() -> None:
    valid_rec = {
        "target_action": "ALLOW",
        "stage_states": {"s0": {"x": 1}, "s1": {"x": 1}},
    }

    with pytest.raises(ValueError, match="non-empty sequence"):
        diagnose_pipeline_ceiling([])

    for bad_target in (0.0, -0.1, 1.05, True, float("nan")):
        with pytest.raises(ValueError):
            diagnose_pipeline_ceiling([valid_rec], target_accuracy=bad_target)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_positive_loss"):
        diagnose_pipeline_ceiling([valid_rec], max_positive_loss=-1)

    with pytest.raises(ValueError, match="max_rescue_arity"):
        diagnose_pipeline_ceiling([valid_rec], max_rescue_arity=0)

    # Disordered or mismatched stage keys across records must fail closed.
    mismatched_rec = {
        "target_action": "ALLOW",
        "stage_states": {"s1": {"x": 1}, "s0": {"x": 1}},
    }
    with pytest.raises(ValueError, match="disagree with expected order"):
        diagnose_pipeline_ceiling([valid_rec, mismatched_rec])

    # Missing both target_action and acceptable_actions must fail closed.
    with pytest.raises(ValueError, match="target_action"):
        diagnose_pipeline_ceiling([{"stage_states": {"s0": {"x": 1}}}])


def test_xray_nested_closure_helpers_and_match_statement_harvesting() -> None:
    local_limit = 60
    allowed_modes = frozenset({"auto", "turbo"})

    def _local_mode_allowed(mode_val: str) -> bool:
        return mode_val in allowed_modes

    def _local_policy(score: int, mode: str) -> str:
        match mode:
            case "paused":
                return "DEFER"
            case _:
                if _local_mode_allowed(mode) and score >= local_limit:
                    return "CRITICAL"
                return "NORMAL"

    report = xray_policy_function(
        _local_policy,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(MonotoneSpec("score", "non_decreasing"),),
    )
    by_name = {h.name: h for h in report.harvested_axes}
    assert by_name["score"].raw_thresholds == (60,)
    assert by_name["mode"].values == ("auto", "paused", "turbo", "__other__")
    assert report.initial_certificate.verified is True


def test_xray_totality_failure_skips_cegis_repair_safely() -> None:
    def _partial_policy(urgency: int) -> Any:
        if urgency >= 50:
            return "EXPEDITE"
        return None  # violates totality on urgency < 50

    report = xray_policy_function(
        _partial_policy,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(MonotoneSpec("urgency", "non_decreasing"),),
        repair=True,
    )
    assert report.initial_certificate.totality_ok is False
    assert report.initial_certificate.verified is False
    assert report.repaired_result is None
    assert report.changed_cell_count == 0


def test_harvest_polyglot_typed_scalar_signatures_go_and_typescript() -> None:
    go_scalars = """
    func Evaluate(latency int, region string, dryRun bool) string {
        if dryRun {
            return "DEFER"
        }
        if latency <= 25 && region == "eu" {
            return "EXPEDITE"
        }
        return "NORMAL"
    }
    """
    _, go_axes = harvest_polyglot_thresholds(go_scalars, language="golang")
    go_by_name = {a.name: a for a in go_axes}
    assert go_by_name["latency"].raw_thresholds == (25,)
    assert go_by_name["region"].values == ("eu", "__other__")
    assert go_by_name["dryRun"].kind == "boolean"

    ts_scalars = """
    function evaluate(latency: number, region: string, dryRun: boolean = false): string {
        if (dryRun) return "DEFER";
        if (latency >= 100 && region === "apac") return "CRITICAL";
        return "NORMAL";
    }
    """
    _, ts_axes = harvest_polyglot_thresholds(ts_scalars, language="typescript")
    ts_by_name = {a.name: a for a in ts_axes}
    assert ts_by_name["latency"].raw_thresholds == (100,)
    assert ts_by_name["region"].values == ("apac", "__other__")
    assert ts_by_name["dryRun"].kind == "boolean"


def test_pipeline_ceiling_unimpaired_trace_clears_target_with_no_bottleneck() -> None:
    records = [
        {
            "target_action": "EXPEDITE" if i % 2 == 0 else "NORMAL",
            "acceptable_actions": ["EXPEDITE", "CRITICAL"] if i % 2 == 0 else ["NORMAL"],
            "stage_states": {
                "intake": {"parity": i % 2, "trace_tag": "v1"},
                "final": {"parity": i % 2},
            },
        }
        for i in range(12)
    ]
    report = diagnose_pipeline_ceiling(records, target_accuracy=0.95)
    assert report.final_ceiling_accuracy == pytest.approx(1.0)
    assert report.target_mathematically_impossible is False
    assert report.bottleneck_stage is None
    assert report.lookup_table_reaches_ceiling is True
    assert "ATTAINABLE" in report.render_sankey_text()


def test_pipeline_ceiling_binary_filter_net_gain_witness_and_upper_bound_invariant() -> None:
    # Regression test for P0: 1-bucket (5 pos, 5 neg) stage at target_accuracy=0.80, max_positive_loss=5.
    # Rejecting the mixed bucket removes 5 negatives AND loses 5 positives (net win delta = 0),
    # so final ceiling is 5/10 = 0.50 and filter_verdict MUST be "impossible" (never "attainable_in_sample").
    witness_records: list[dict[str, Any]] = []
    for _ in range(5):
        witness_records.append(
            {
                "target_action": "EXPEDITE",
                "stage_states": {
                    "intake": {"bucket": "shared", "polarity": "pos"},
                    "collapsed": {"bucket": "shared"},
                },
            }
        )
    for _ in range(5):
        witness_records.append(
            {
                "target_action": "DEFER",
                "stage_states": {
                    "intake": {"bucket": "shared", "polarity": "neg"},
                    "collapsed": {"bucket": "shared"},
                },
            }
        )

    report = diagnose_pipeline_ceiling(
        witness_records,
        target_accuracy=0.80,
        binary_positive_label="EXPEDITE",
        max_positive_loss=5,
    )
    assert report.final_ceiling_accuracy == pytest.approx(0.50)
    assert report.target_mathematically_impossible is True
    assert report.stages[0].filter_verdict == "attainable_in_sample"
    assert report.stages[1].filter_verdict == "impossible"

    # Also verify across multiple binary bucket mixtures and positive-loss budgets that whenever
    # target_mathematically_impossible is True, filter_verdict is strictly "impossible".
    for budget in (0, 2, 5, 10):
        r_b = diagnose_pipeline_ceiling(
            witness_records,
            target_accuracy=0.60,
            binary_positive_label="EXPEDITE",
            max_positive_loss=budget,
        )
        assert r_b.target_mathematically_impossible is True
        assert r_b.stages[-1].filter_verdict == "impossible"


def test_xray_two_hop_transitive_helpers_trace_live_and_shadowed_branches() -> None:
    # Regression test for P1: 2-hop module helpers (`policy -> h1 -> h2`) and 2-hop closure helpers.
    live_report = xray_policy_function(
        _two_hop_live_policy,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(MonotoneSpec("score", "non_decreasing"),),
    )
    assert live_report.initial_certificate.verified is True
    assert live_report.dead_branch_lines == ()

    shadow_report = xray_policy_function(
        _two_hop_shadow_policy,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(MonotoneSpec("score", "non_decreasing"),),
    )
    assert shadow_report.initial_certificate.verified is True
    assert len(shadow_report.dead_branch_lines) == 1
    source_lines = Path(__file__).read_text(encoding="utf-8").splitlines()
    dead_line_text = source_lines[shadow_report.dead_branch_lines[0] - 1]
    assert "shadowed dead branch inside 2-hop module helper" in dead_line_text

    # Also verify 2-hop nested closure helpers (`_closure_policy -> _closure_h1 -> _closure_h2`).
    closure_high = 70

    def _closure_h2(val: int) -> str:
        if val >= closure_high:
            return "CRITICAL"
        return "NORMAL"

    def _closure_h1(val: int) -> str:
        return _closure_h2(val)

    def _closure_policy(val: int) -> str:
        return _closure_h1(val)

    closure_report = xray_policy_function(
        _closure_policy,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(MonotoneSpec("val", "non_decreasing"),),
    )
    assert closure_report.initial_certificate.verified is True
    assert closure_report.dead_branch_lines == ()


# ---------------------------------------------------------------------------
# 3. Hardening Regression Suite: Affine Inversion, Scope Multi-Constants,
#    Fail-Closed Unharvested Splits, Polyglot Arithmetic, Multi-Stage Rescue,
#    and Anti-Memorization High-Cardinality ID Quarantine
# ---------------------------------------------------------------------------


def test_xray_affine_float_equality_and_nextafter_ieee754_witnesses() -> None:
    def _float_spike_policy(x: float) -> str:
        if x * 10 == 2:
            return "B"
        return "A"

    assert _float_spike_policy(0.2) == "B"
    assert _float_spike_policy(0.3) == "A"

    report = xray_policy_function(
        _float_spike_policy,
        action_order=("A", "B"),
        monotone_specs=(MonotoneSpec("x", "non_decreasing"),),
        repair=True,
    )
    by_name = {h.name: h for h in report.harvested_axes}
    assert by_name["x"].kind == "numeric"
    assert 0.2 in by_name["x"].raw_thresholds
    assert report.dead_branch_lines == ()
    assert report.initial_certificate.monotonicity_ok is False
    assert report.initial_certificate.verified is False
    assert len(report.non_monotone_cliffs) >= 1
    assert report.non_monotone_cliffs[0]["action_low"] == "B"
    assert report.non_monotone_cliffs[0]["action_high"] == "A"

    # IEEE-754 rounding witness: `(1 / 49) * 49 == 0.9999999999999999 != 1`,
    # whereas `math.nextafter(1 / 49, math.inf) * 49 == 1.0 == 1`.
    assert (1.0 / 49.0) * 49.0 != 1
    assert math.nextafter(1.0 / 49.0, math.inf) * 49.0 == 1

    def _ieee_ulp_spike(x: float) -> str:
        if x * 49 == 1:
            return "B"
        return "A"

    ulp_report = xray_policy_function(
        _ieee_ulp_spike,
        action_order=("A", "B"),
        monotone_specs=(MonotoneSpec("x", "non_decreasing"),),
    )
    assert ulp_report.dead_branch_lines == ()
    assert ulp_report.initial_certificate.verified is False
    assert len(ulp_report.non_monotone_cliffs) >= 1


def test_xray_affine_single_feature_constant_folding_int_cast_and_abs() -> None:
    def _scaled_load_route(load: Any) -> str:
        if load * 2 > 150:
            return "SHED"
        return "SERVE"

    rep_load = xray_policy_function(
        _scaled_load_route,
        action_order=("SERVE", "SHED"),
        monotone_specs=(MonotoneSpec("load", "non_decreasing"),),
    )
    load_axis = {h.name: h for h in rep_load.harvested_axes}["load"]
    assert load_axis.kind == "numeric"
    assert 75.0 in load_axis.raw_thresholds
    assert rep_load.dead_branch_lines == ()
    assert rep_load.initial_certificate.verified is True

    # Single-assignment affine local alias + compile-time constant arithmetic folding (`LIMIT * 2`).
    base_limit = 75

    def _aliased_scaled_route(load: float, margin: float) -> str:
        scaled = load * 2
        if scaled > base_limit * 2:
            return "SHED"
        if 100 - margin >= 95:
            return "SERVE"
        if (margin + 10) / 4 >= 5:
            return "SHED"
        return "SERVE"

    rep_alias = xray_policy_function(
        _aliased_scaled_route,
        action_order=("SERVE", "SHED"),
        monotone_specs=(
            MonotoneSpec("load", "non_decreasing"),
            MonotoneSpec("margin", "non_decreasing"),
        ),
    )
    alias_axes = {h.name: h for h in rep_alias.harvested_axes}
    assert 75.0 in alias_axes["load"].raw_thresholds
    assert 5 in alias_axes["margin"].raw_thresholds
    assert 10.0 in alias_axes["margin"].raw_thresholds
    assert rep_alias.dead_branch_lines == ()
    assert rep_alias.initial_certificate.verified is True

    # `abs(a * feat + b)` solves both +c and -c; `int(feat) > 50` includes 49, 50, 51 so 50.5 vs 51.0 is split!
    def _int_and_abs_policy(x: float, drift: float) -> str:
        if abs(2 * drift - 6) >= 4:
            return "SHED"
        if int(x) > 50:
            return "SHED"
        return "SERVE"

    _, ia_axes = harvest_python_cell_space(_int_and_abs_policy)
    ia_by_name = {h.name: h for h in ia_axes}
    assert {49, 50, 51}.issubset(set(ia_by_name["x"].raw_thresholds))
    assert {1.0, 5.0}.issubset(set(ia_by_name["drift"].raw_thresholds))
    assert any(50 < v < 51 for v in ia_by_name["x"].values)
    assert 51 in ia_by_name["x"].values


def test_xray_branch_reassigned_local_multi_constants_harvest_all_splits() -> None:
    def _vip_dynamic_limit(vip: bool, score: int) -> str:
        limit = 50
        if vip:
            limit = 80
        if score >= limit:
            return "EXPEDITE"
        return "NORMAL"

    # At score=65: vip=False -> EXPEDITE, vip=True -> NORMAL (violates vip non_decreasing!).
    report = xray_policy_function(
        _vip_dynamic_limit,
        action_order=("NORMAL", "EXPEDITE"),
        monotone_specs=(
            MonotoneSpec("score", "non_decreasing"),
            MonotoneSpec("vip", "non_decreasing"),
        ),
        repair=True,
    )
    by_name = {h.name: h for h in report.harvested_axes}
    assert by_name["score"].raw_thresholds == (50, 80)
    assert any(50 < v < 80 for v in by_name["score"].values)
    assert report.initial_certificate.verified is False
    assert any(c["feature"] == "vip" for c in report.non_monotone_cliffs)
    assert report.repaired_result is not None
    assert report.repaired_result.verified is True


def test_xray_fail_closed_on_unharvested_multi_feature_nonlinear_and_unknown_calls() -> None:
    def _sum_policy(a: float, b: float) -> str:
        t = a + b
        if t == 0.37:
            return "DEFER"
        if t > 10:
            return "CRITICAL"
        return "NORMAL"

    def _product_policy(x: float, y: float) -> str:
        if x * y > 5:
            return "CRITICAL"
        return "NORMAL"

    def _modulo_policy(x: int) -> str:
        if x % 3 == 0:
            return "DEFER"
        return "NORMAL"

    def _opaque_transform(val: float) -> float:
        return math.sin(val)

    def _unknown_call_policy(x: float) -> str:
        if math.sin(x) > 0.999999:
            return "DEFER"
        if _opaque_transform(x) > 2.0:
            return "CRITICAL"
        return "NORMAL"

    for bad_fn in (_sum_policy, _product_policy, _modulo_policy, _unknown_call_policy):
        rep = xray_policy_function(
            bad_fn,
            action_order=ROUTE_ACTION_ORDER,
            monotone_specs=(),
            repair=True,
        )
        assert len(rep.unharvested_conditions) >= 1
        assert rep.initial_certificate.verified is False
        assert any(cx.kind == "unharvested_condition" for cx in rep.initial_certificate.counterexamples)
        # Certificate must remain cryptographically well-formed and round-trip cleanly.
        reloaded_cert = PolicyProofCertificate.from_dict(rep.initial_certificate.to_dict())
        assert reloaded_cert.verified is False
        # Must NOT synthesize a falsely-"verified" CEGIS table over an incomplete 1D grid!
        assert rep.repaired_result is None
        assert rep.changed_cell_count == 0
        # Branches sitting under unharvested conditions (like `t == 0.37`) must NOT be falsely accused as dead!
        assert rep.dead_branch_lines == ()
        assert len(rep.to_dict()["unharvested_conditions"]) >= 1


def test_xray_module_attribute_helpers_one_line_dead_branches_and_none_guards() -> None:
    # 1. Cross-module `mod.helper(...)` attribute call resolution.
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        helper_path = base / "ext_helper_rules.py"
        helper_path.write_text(
            "EXT_SCALE = 2\n"
            "EXT_LIMIT = 150\n"
            "def is_overloaded(load_val: float) -> bool:\n"
            "    return load_val * EXT_SCALE > EXT_LIMIT\n",
            encoding="utf-8",
        )
        policy_path = base / "ext_policy_entry.py"
        policy_path.write_text(
            "import ext_helper_rules as rules_mod\n"
            "def decide(load: float) -> str:\n"
            "    if rules_mod.is_overloaded(load):\n"
            "        return 'CRITICAL'\n"
            "    return 'NORMAL'\n",
            encoding="utf-8",
        )
        sys.path.insert(0, str(base))
        try:
            spec = importlib.util.spec_from_file_location("_tmp_ext_policy_entry", str(policy_path))
            assert spec is not None and spec.loader is not None
            mod_obj = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod_obj)

            ext_report = xray_policy_function(
                mod_obj.decide,
                action_order=ROUTE_ACTION_ORDER,
                monotone_specs=(MonotoneSpec("load", "non_decreasing"),),
            )
            ext_axes = {h.name: h for h in ext_report.harvested_axes}
            assert 75.0 in ext_axes["load"].raw_thresholds
            assert ext_report.dead_branch_lines == ()
            assert ext_report.initial_certificate.verified is True
        finally:
            sys.path.remove(str(base))
            sys.modules.pop("ext_helper_rules", None)
            sys.modules.pop("_tmp_ext_policy_entry", None)

    # Also verify same-file namespace attribute call `ns.helper(...)` with dead-branch tracing.
    def _ns_check(x: int) -> bool:
        if x > 90 and x < 10: return True  # one-line dead branch inside namespace helper
        return x >= 60

    ns = types.SimpleNamespace(check=_ns_check)

    def _ns_policy(x: int) -> str:
        if ns.check(x):
            return "EXPEDITE"
        return "NORMAL"

    ns_rep = xray_policy_function(
        _ns_policy,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(MonotoneSpec("x", "non_decreasing"),),
    )
    assert ns_rep.initial_certificate.verified is True
    assert len(ns_rep.dead_branch_lines) == 1

    # 2. Accurate single-line `if x > 80: return "CRITICAL"` shadowed after `if x > 50: return "EXPEDITE"`.
    def _single_line_shadow_policy(x: int) -> str:
        if x > 50: return "EXPEDITE"
        if x > 80: return "CRITICAL"  # single-line shadowed dead branch
        return "NORMAL"

    one_line_rep = xray_policy_function(
        _single_line_shadow_policy,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(MonotoneSpec("x", "non_decreasing"),),
    )
    assert len(one_line_rep.dead_branch_lines) == 1
    src_lines = Path(__file__).read_text(encoding="utf-8").splitlines()
    assert "single-line shadowed dead branch" in src_lines[one_line_rep.dead_branch_lines[0] - 1]

    # 3. Defensive `is None` and `is not None` guard branches on non-None axes must NOT trigger false dead branches.
    def _defensive_none_guarded(score: int | None, quota: int | None) -> str:
        if score is None: return "DEFER"
        if quota is not None:
            if score >= 70 and quota >= 10:
                return "CRITICAL"
        else:
            return "DEFER"
        return "NORMAL"

    none_rep = xray_policy_function(
        _defensive_none_guarded,
        action_order=ROUTE_ACTION_ORDER,
        monotone_specs=(
            MonotoneSpec("score", "non_decreasing"),
            MonotoneSpec("quota", "non_decreasing"),
        ),
    )
    assert none_rep.unharvested_conditions == ()
    assert none_rep.dead_branch_lines == ()
    assert none_rep.initial_certificate.verified is True


def test_harvest_polyglot_underscores_constant_arithmetic_loops_and_go_idioms() -> None:
    go_code = """
    package router

    const (
        baseTimeout = 5 * 1000
        burstCap    = 10_000
    )

    func RouteRequest(req Request) string {
        metaVal, ok := req.Headers["trace"]
        if !ok {
            return "DEFER"
        }
        parsed, err := parseHeader(metaVal)
        if err != nil || !isHealthy(parsed) {
            return "DEFER"
        }
        for i := 0; i < 10; i++ {
            if i < 3 {
                continue
            }
        }
        for idx, item := range req.Items {
            if idx == 0 && item == "" {
                continue
            }
        }
        if req.LatencyMs > baseTimeout || req.PayloadBytes >= burstCap {
            return "CRITICAL"
        }
        if req.AgeSec >= 10 * 60 && req.Score > 100 + 25 {
            return "EXPEDITE"
        }
        if req.LatencyMs > 5 * unknownDynamicLimit() {
            return "CRITICAL"
        }
        return "NORMAL"
    }
    """
    _, go_axes = harvest_polyglot_thresholds(go_code, language="go")
    go_by_name = {h.name: h for h in go_axes}

    assert "i" not in go_by_name
    assert "idx" not in go_by_name
    assert "ok" not in go_by_name
    assert "err" not in go_by_name
    assert "isHealthy" not in go_by_name
    assert "parseHeader" not in go_by_name
    # Partial prefix `5` from `5 * unknownDynamicLimit()` must NEVER be harvested!
    assert go_by_name["LatencyMs"].raw_thresholds == (5000,)
    assert go_by_name["PayloadBytes"].raw_thresholds == (10000,)
    assert go_by_name["AgeSec"].raw_thresholds == (600,)
    assert go_by_name["Score"].raw_thresholds == (125,)

    js_code = """
    const SLA_MS = 5 * 1000;
    const MAX_QUEUE = 10_000;
    function evaluateRoute(ctx) {
      for (let i = 0; i < 10; i++) {
        if (i < 2) continue;
      }
      if (!verifySignature(ctx)) {
        return "DEFER";
      }
      if (ctx.latency > SLA_MS || ctx.queueDepth >= MAX_QUEUE) {
        return "CRITICAL";
      }
      if (ctx.windowSec > 10 * 60 || ctx.credits >= 100 + 25) {
        return "EXPEDITE";
      }
      if (ctx.latency > 5 * unknownFn()) {
        return "CRITICAL";
      }
      return "NORMAL";
    }
    """
    _, js_axes = harvest_polyglot_thresholds(js_code, language="js")
    js_by_name = {h.name: h for h in js_axes}

    assert "i" not in js_by_name
    assert "verifySignature" not in js_by_name
    assert js_by_name["latency"].raw_thresholds == (5000,)
    assert js_by_name["queueDepth"].raw_thresholds == (10000,)
    assert js_by_name["windowSec"].raw_thresholds == (600,)
    assert js_by_name["credits"].raw_thresholds == (125,)


def test_pipeline_ceiling_multi_version_upstream_field_rescue() -> None:
    # `raw` has noisy `x` (50% ceiling: always 0 regardless of target),
    # `mid` overwrites `x` with refined label-bearing `x` (100% ceiling),
    # `final` drops `x` (collapsing to 50% ceiling).
    records: list[dict[str, Any]] = []
    for idx in range(20):
        label = "ALLOW" if idx % 2 == 0 else "BLOCK"
        noisy_x = idx % 2 if idx < 10 else ((idx + 1) % 2)  # 50% match on bucket 0 and 50% on bucket 1!
        refined_x = 1 if label == "ALLOW" else 0
        records.append(
            {
                "target_action": label,
                "stage_states": {
                    "raw": {"group": "all", "x": noisy_x},
                    "mid": {"group": "all", "x": refined_x},
                    "final": {"group": "all"},
                },
            }
        )

    report = diagnose_pipeline_ceiling(records, target_accuracy=0.95)
    assert report.stages[0].attainable_accuracy == pytest.approx(0.50)
    assert report.stages[1].attainable_accuracy == pytest.approx(1.00)
    assert report.stages[2].attainable_accuracy == pytest.approx(0.50)
    assert report.bottleneck_stage == "final"

    rescue_by_fields = {c.fields: c for c in report.top_field_rescues}
    assert ("mid.x",) in rescue_by_fields
    assert ("raw.x",) in rescue_by_fields
    assert report.top_field_rescues[0].fields == ("mid.x",)
    assert report.top_field_rescues[0].restored_accuracy == pytest.approx(1.00)
    assert report.top_field_rescues[0].clears_target is True
    assert rescue_by_fields[("raw.x",)].restored_accuracy == pytest.approx(0.50)


def test_pipeline_ceiling_quarantines_high_cardinality_ids_and_prefers_compact_buckets() -> None:
    # 1. Unique `request_id` at intake ("req-0", "req-1", ...) dropped at `sanitize`,
    # while real 2-bucket `signal` is dropped at `compact`.
    # Even with label noise on 2 cases (true generalizing ceiling = 18/20 = 0.90),
    # `request_id` must NOT fabricate a 100% Stage-0 memorization ceiling or rank #1 in rescues!
    records: list[dict[str, Any]] = []
    for idx in range(20):
        sig = "high" if idx < 10 else "low"
        # 9/10 consistent in each signal bucket -> true generalizing ceiling is 18/20 = 0.90.
        if idx < 10:
            action = "EXPEDITE" if idx < 9 else "NORMAL"
        else:
            action = "NORMAL" if idx < 19 else "EXPEDITE"
        records.append(
            {
                "target_action": action,
                "stage_states": {
                    "intake": {"request_id": f"req-{idx}", "signal": sig, "const_k": 1},
                    "sanitize": {"signal": sig, "const_k": 1},
                    "compact": {"const_k": 1},
                },
            }
        )

    report = diagnose_pipeline_ceiling(records, target_accuracy=0.85)
    assert report.quarantined_fields == ("request_id",)
    # Stage 0 (`intake`) and Stage 1 (`sanitize`) both reflect the true 90% generalizing ceiling, NOT 100%!
    assert report.stages[0].attainable_accuracy == pytest.approx(0.90)
    assert report.stages[1].attainable_accuracy == pytest.approx(0.90)
    assert report.stages[2].attainable_accuracy == pytest.approx(0.50)
    # `compact` (which dropped `signal`) is the true BOTTLENECK, never `sanitize` (which dropped `request_id`)!
    assert report.bottleneck_stage == "compact"
    assert all("request_id" not in c.fields for c in report.top_field_rescues)
    assert report.top_field_rescues[0].fields == ("signal",)
    assert report.top_field_rescues[0].restored_accuracy == pytest.approx(0.90)
    assert "request_id" in report.format_text()
    assert report.to_dict()["quarantined_fields"] == ["request_id"]

    # Opting out explicitly (`quarantine_high_cardinality_ids=False`) restores raw memorization behavior.
    raw_mem = diagnose_pipeline_ceiling(
        records,
        target_accuracy=0.85,
        quarantine_high_cardinality_ids=False,
    )
    assert raw_mem.quarantined_fields == ()
    assert raw_mem.stages[0].attainable_accuracy == pytest.approx(1.00)

    # 2. Among non-quarantined rescues tied on accuracy and arity, fewer induced buckets outranks alphabetical order!
    tie_records: list[dict[str, Any]] = []
    for idx in range(20):
        is_fast = idx < 10
        action = "FAST" if is_fast else "SLOW"
        # `a_fragmented` splits into 5 buckets of 4 cases each; `z_compact` splits into 2 buckets of 10 cases each!
        frag_bucket = f"b_{idx // 4}"  # b_0, b_1 (FAST), b_2 (Wait: make pure 4-buckets so accuracy is 1.0!)
        # Make 24 cases so 6 buckets of 4 (`a_fragmented`) and 2 buckets of 12 (`z_compact`) both achieve 100%!
        tie_records.append((idx, action, frag_bucket))

    tie_cases: list[dict[str, Any]] = []
    for idx in range(24):
        is_fast = idx < 12
        action = "FAST" if is_fast else "SLOW"
        frag_val = f"frag_{idx // 4}"  # 6 pure buckets of 4 cases each (0..2 FAST, 3..5 SLOW)
        compact_val = "comp_fast" if is_fast else "comp_slow"  # 2 pure buckets of 12 cases each
        tie_cases.append(
            {
                "target_action": action,
                "stage_states": {
                    "intake": {"a_fragmented": frag_val, "z_compact": compact_val, "base": 1},
                    "final": {"base": 1},
                },
            }
        )

    tie_rep = diagnose_pipeline_ceiling(tie_cases, target_accuracy=0.95)
    assert tie_rep.quarantined_fields == ()
    assert tie_rep.top_field_rescues[0].fields == ("z_compact",)
    assert tie_rep.top_field_rescues[0].distinct_buckets == 2
    assert tie_rep.top_field_rescues[1].fields == ("a_fragmented",)
    assert tie_rep.top_field_rescues[1].distinct_buckets == 6


def test_pipeline_ceiling_filter_impossibility_verdict_bounded_combos_and_format_text() -> None:
    # 1. Single collapsed bucket with (1 positive, 9 negatives) at target=0.80, max_positive_loss=0:
    # Unconstrained plurality predicts negative on all 10 cases (90% >= 80%),
    # whereas zero-positive-loss binary filter bounds prove target is IMPOSSIBLE!
    filter_cases: list[dict[str, Any]] = [
        {
            "target_action": "EXPEDITE",
            "stage_states": {
                "intake": {"group": "g", "kind": "pos"},
                "final": {"group": "g"},
            },
        }
    ]
    for _ in range(9):
        filter_cases.append(
            {
                "target_action": "DEFER",
                "stage_states": {
                    "intake": {"group": "g", "kind": "neg"},
                    "final": {"group": "g"},
                },
            }
        )

    f_rep = diagnose_pipeline_ceiling(
        filter_cases,
        target_accuracy=0.80,
        binary_positive_label="EXPEDITE",
        max_positive_loss=0,
    )
    assert f_rep.final_ceiling_accuracy == pytest.approx(0.90)
    assert f_rep.stages[-1].filter_verdict == "impossible"
    assert f_rep.verdict == "impossible_filter_bounds"
    assert f_rep.target_mathematically_impossible is True
    rendered_f = f_rep.format_text()
    assert "IMPOSSIBLE" in rendered_f
    assert "ATTAINABLE" not in rendered_f

    # 2. Bounded combinatorics (`max_rescue_combinations`):
    wide_cases = [
        {
            "target_action": "A" if idx % 2 == 0 else "B",
            "stage_states": {
                "intake": {**{f"f_{k}": (idx + k) % 2 for k in range(12)}, "keep": 1},
                "final": {"keep": 1},
            },
        }
        for idx in range(8)
    ]
    # Budget=20 allows all 12 arity-1 rescues (`comb(12, 1) == 12 <= 20`) and cleanly caps arity-2 (`12 + 66 > 20`).
    capped_rep = diagnose_pipeline_ceiling(
        wide_cases,
        target_accuracy=0.95,
        max_rescue_arity=3,
        max_rescue_combinations=20,
    )
    assert len(capped_rep.top_field_rescues) == 12
    assert all(len(c.fields) == 1 for c in capped_rep.top_field_rescues)

    with pytest.raises(ValueError, match="max_rescue_combinations"):
        diagnose_pipeline_ceiling(wide_cases, max_rescue_combinations=5)

    # 3. `format_text()` prints BOTH best 1-field rescue (non-clearing) AND minimal target-clearing multi-field rescue!
    xor_cases: list[dict[str, Any]] = []
    for a_val, b_val, act in ((0, 0, "A"), (0, 1, "B"), (1, 0, "B"), (1, 1, "A")):
        for _ in range(4):
            xor_cases.append(
                {
                    "target_action": act,
                    "stage_states": {
                        "intake": {"bit_a": a_val, "bit_b": b_val, "const": 1},
                        "final": {"const": 1},
                    },
                }
            )
    xor_rep = diagnose_pipeline_ceiling(xor_cases, target_accuracy=0.95, max_rescue_arity=2)
    xor_txt = xor_rep.format_text()
    assert "Top 1-field rescue:" in xor_txt
    assert "clears_target=False" in xor_txt
    assert "Minimal target-clearing rescue (2-field):" in xor_txt
    assert "clears_target=True" in xor_txt


def test_xray_ieee754_cancellation_except_handlers_and_comprehensions_fail_closed() -> None:
    """Astra Round-2 + Fable Round-2 regression: float absorption `(x+1e16)-1e16`, `except` bodies, and comprehensions."""
    # 1. Astra IEEE-754 absorption witness: returns B at 0.9 and A at 1.125!
    def _float_cancel(x: float) -> str:
        if 0.75 < x < 1.5 and (x + 1e16) - 1e16 == 0:
            return "B"
        return "A"

    assert _float_cancel(0.9) == "B"
    assert _float_cancel(1.125) == "A"
    rep_cancel = xray_policy_function(
        _float_cancel,
        action_order=("A", "B"),
        monotone_specs=(MonotoneSpec("x", "non_decreasing"),),
    )
    assert rep_cancel.dead_branch_lines == ()
    assert len(rep_cancel.unharvested_conditions) >= 1
    assert rep_cancel.initial_certificate.verified is False
    assert rep_cancel.repaired_result is None
    assert rep_cancel.verified_policy is None

    # 2. Fable ExceptHandler witness: thresholds inside `except` are harvested, and unharvested conditions fail closed.
    def _except_threshold(ctx: dict[str, Any]) -> str:
        try:
            if ctx.get("urgent", False):
                return "CRITICAL"
        except RuntimeError:
            if ctx.get("amount", 0) > 100:
                return "EXPEDITE"
        return "NORMAL"

    _, exc_axes = harvest_python_cell_space(_except_threshold)
    exc_by_name = {h.name: h for h in exc_axes}
    assert "amount" in exc_by_name
    assert 100 in exc_by_name["amount"].raw_thresholds

    # 3. Fable comprehension witness: constant table harvests thresholds; dynamic table fails closed!
    const_bands = ((50, "DEFER"), (100, "NORMAL"))

    def _const_comp(ctx: dict[str, Any]) -> str:
        if ctx.get("paused", False):
            return "DEFER"
        return next((act for lim, act in const_bands if ctx.get("amount", 0) <= lim), "EXPEDITE")

    rep_const_comp = xray_policy_function(
        _const_comp,
        action_order=("DEFER", "NORMAL", "EXPEDITE"),
        monotone_specs=(MonotoneSpec("amount", "non_decreasing"),),
    )
    comp_by_name = {h.name: h for h in rep_const_comp.harvested_axes}
    assert {50, 100}.issubset(set(comp_by_name["amount"].raw_thresholds))
    assert rep_const_comp.initial_certificate.verified is True

    def _dyn_comp(ctx: dict[str, Any]) -> str:
        if ctx.get("paused", False):
            return "DEFER"
        return next((act for lim, act in iter(const_bands) if ctx.get("amount", 0) <= lim), "EXPEDITE")

    rep_dyn_comp = xray_policy_function(
        _dyn_comp,
        action_order=("DEFER", "NORMAL", "EXPEDITE"),
    )
    assert len(rep_dyn_comp.unharvested_conditions) >= 1
    assert rep_dyn_comp.initial_certificate.verified is False

    # 4. Astra `abs((x + 1e16) - 1e16) == 0` wrapped non-affine float absorption fails closed!
    def _abs_float_cancel(x: float) -> str:
        if 0.75 < x < 1.5 and abs((x + 1e16) - 1e16) == 0:
            return "B"
        return "A"

    assert _abs_float_cancel(0.9) == "B"
    assert _abs_float_cancel(1.125) == "A"
    rep_abs_cancel = xray_policy_function(
        _abs_float_cancel,
        action_order=("A", "B"),
        monotone_specs=(MonotoneSpec("x", "non_decreasing"),),
    )
    assert rep_abs_cancel.dead_branch_lines == ()
    assert len(rep_abs_cancel.unharvested_conditions) >= 1
    assert rep_abs_cancel.initial_certificate.verified is False
    assert rep_abs_cancel.verified_policy is None

    # 5. Fable feature-bearing comprehension element `sum(row["x"] * w for w in (1, 2, 3)) > 10` fails closed!
    def _sum_comp_policy(row: dict[str, Any]) -> str:
        if row["x"] > 100:
            return "DENY"
        if sum(row["x"] * w for w in (1, 2, 3)) > 10:
            return "DENY"
        return "ALLOW"

    rep_sum_comp = xray_policy_function(
        _sum_comp_policy,
        action_order=("ALLOW", "DENY"),
    )
    assert len(rep_sum_comp.unharvested_conditions) >= 1
    assert rep_sum_comp.initial_certificate.verified is False
    assert rep_sum_comp.verified_policy is None

    # 6. Fable mid-try local binding overwritten before end of try (`v = row["x"]; risky(); v = 0` -> `except: if v > 5`)!
    def _risky_call() -> None:
        return None

    def _mid_try_binding(row: dict[str, Any]) -> str:
        v = 0
        try:
            v = row["x"]
            _risky_call()
            v = 0
        except RuntimeError:
            if v > 5:
                return "DENY"
        return "ALLOW"

    _, mid_axes = harvest_python_cell_space(_mid_try_binding)
    mid_by_name = {h.name: h for h in mid_axes}
    assert 5 in mid_by_name["x"].raw_thresholds


def test_pipeline_ceiling_stage_name_collision_and_exact_knapsack_positive_loss() -> None:
    """Astra Round-2 regression: literal `raw.x` collision avoidance and exact 0/1 knapsack filter verdict."""
    # 1. Literal `raw.x` (50% noisy) alongside multi-stage `x` (`raw` has 100% signal, `mid` clobbers `x` to constant 0)
    collision_cases: list[dict[str, Any]] = []
    for idx in range(8):
        label = "POS" if idx % 2 == 0 else "NEG"
        collision_cases.append(
            {
                "target_action": label,
                "stage_states": {
                    "raw": {"raw.x": idx // 4, "x": idx % 2, "k": 1},
                    "mid": {"raw.x": idx // 4, "x": 0, "k": 1},
                    "final": {"k": 1},
                },
            }
        )
    col_rep = diagnose_pipeline_ceiling(collision_cases, target_accuracy=0.95)
    assert col_rep.top_field_rescues[0].restored_accuracy == 1.0
    assert col_rep.top_field_rescues[0].clears_target is True
    assert col_rep.top_field_rescues[0].fields == ("raw::x",)

    # 2. Two buckets each with 2 positives and 4 negatives (12 total), max_positive_loss=3, target=7/12:
    # Rejecting both loses 4 > 3 positives; rejecting at most one yields 6/12 < 7/12 -> impossible!
    knap_cases: list[dict[str, Any]] = []
    for b_id in (0, 1):
        for _ in range(2):
            knap_cases.append(
                {
                    "target_action": "POS",
                    "stage_states": {
                        "intake": {"bucket": b_id, "keep": 1},
                        "final": {"keep": 1},
                    },
                }
            )
        for _ in range(4):
            knap_cases.append(
                {
                    "target_action": "NEG",
                    "stage_states": {
                        "intake": {"bucket": b_id, "keep": 1},
                        "final": {"keep": 1},
                    },
                }
            )
    knap_rep = diagnose_pipeline_ceiling(
        knap_cases,
        target_accuracy=7.0 / 12.0,
        binary_positive_label="POS",
        max_positive_loss=3,
    )
    assert knap_rep.top_field_rescues[0].fields == ("bucket",)
    assert knap_rep.top_field_rescues[0].clears_target is False
    knap_direct = diagnose_pipeline_ceiling(
        [
            {"target_action": r["target_action"], "stage_states": {"only": r["stage_states"]["intake"]}}
            for r in knap_cases
        ],
        target_accuracy=7.0 / 12.0,
        binary_positive_label="POS",
        max_positive_loss=3,
    )
    assert knap_direct.verdict == "unresolved_filter_bounds"


def test_round4_truthiness_absorption_walrus_nested_try_and_multiclass_filter() -> None:
    """Astra & Fable Round-4 regression witnesses across ast_xray and pipeline_ceiling."""
    # 1. Truthiness `not abs((x + 1e16) - 1e16)` and unit-scale `abs((x + 1.0) - 1.0) == 0` fail closed!
    def _truthy_abs_cancel(x: float) -> str:
        if 0.75 < x < 1.5 and not abs((x + 1e16) - 1e16):
            return "B"
        return "A"

    assert _truthy_abs_cancel(0.9) == "B"
    rep_truthy = xray_policy_function(_truthy_abs_cancel, action_order=("A", "B"))
    assert len(rep_truthy.unharvested_conditions) >= 1
    assert rep_truthy.initial_certificate.verified is False
    assert rep_truthy.verified_policy is None

    def _unit_abs_cancel(x: float) -> str:
        if 5e-17 < x < 4e-16 and abs((x + 1.0) - 1.0) == 0:
            return "B"
        return "A"

    assert _unit_abs_cancel(1e-16) == "B"
    assert _unit_abs_cancel(3e-16) == "A"
    rep_unit = xray_policy_function(_unit_abs_cancel, action_order=("A", "B"))
    assert len(rep_unit.unharvested_conditions) >= 1
    assert rep_unit.initial_certificate.verified is False
    assert rep_unit.verified_policy is None

    # 2. PEP 572 walrus assignment `[v := row["x"] for _ in (1,)]` leaks `v` to enclosing scope!
    def _comp_walrus_policy(row: dict[str, Any]) -> str:
        v = 0.0
        _ = [v := row["x"] for _ in (1,)]
        if 6.0 < v < 8.0:
            return "B"
        return "A"

    _, walrus_axes = harvest_python_cell_space(_comp_walrus_policy)
    walrus_by_name = {h.name: h for h in walrus_axes}
    assert 6.0 in walrus_by_name["x"].raw_thresholds
    assert 8.0 in walrus_by_name["x"].raw_thresholds
    rep_walrus = xray_policy_function(_comp_walrus_policy, action_order=("A", "B"))
    assert rep_walrus.unharvested_conditions == ()

    # 3. Nested `if` inside `try:` assigning `v = row["x"]` before `raise` or overwriting `v = 0` reaches `except`!
    def _maybe_fail() -> None:
        return None

    def _nested_try_raise(row: dict[str, Any]) -> str:
        v = 0.0
        try:
            if row["flag"]:
                v = row["x"]
                raise RuntimeError("boom")
        except RuntimeError:
            if 6.0 < v < 8.0:
                return "B"
        return "A"

    def _nested_try_overwrite(row: dict[str, Any]) -> str:
        v = 0
        try:
            if row["flag"]:
                v = row["x"]
                _maybe_fail()
                v = 0
        except RuntimeError:
            if v > 5:
                return "DENY"
        return "ALLOW"

    _, n_raise_axes = harvest_python_cell_space(_nested_try_raise)
    n_raise_by_name = {h.name: h for h in n_raise_axes}
    assert 6.0 in n_raise_by_name["x"].raw_thresholds
    assert 8.0 in n_raise_by_name["x"].raw_thresholds

    _, n_over_axes = harvest_python_cell_space(_nested_try_overwrite)
    n_over_by_name = {h.name: h for h in n_over_axes}
    assert 5 in n_over_by_name["x"].raw_thresholds

    # 4. Multi-class `PAAA` and `BBCC` buckets with `binary_positive_label="P"`, `max_positive_loss=0`:
    # Preserving every `P` yields at most 1 + 2 = 3/8 wins, so target 5/8 is `impossible_filter_bounds`!
    paaa_bbcc_cases = [
        {"target_action": lbl, "stage_states": {"only": {"bucket": 0}}}
        for lbl in ("P", "A", "A", "A")
    ] + [
        {"target_action": lbl, "stage_states": {"only": {"bucket": 1}}}
        for lbl in ("B", "B", "C", "C")
    ]
    mc_rep = diagnose_pipeline_ceiling(
        paaa_bbcc_cases,
        target_accuracy=5.0 / 8.0,
        binary_positive_label="P",
        max_positive_loss=0,
    )
    assert mc_rep.verdict == "impossible_filter_bounds"
    assert mc_rep.target_mathematically_impossible is True

    # 5. `5 < x < 6 and 100 - x >= 95` is reachable at `x = 5.000000000000003` (IEEE-754 multi-ulp rounding window)!
    def _sub_rounding_window(x: float) -> str:
        if 5.0 < x < 6.0 and 100 - x >= 95:
            return "B"
        return "A"

    assert _sub_rounding_window(5.000000000000003) == "B"
    rep_sub_win = xray_policy_function(_sub_rounding_window, action_order=("A", "B"))
    assert rep_sub_win.dead_branch_lines == ()
    assert rep_sub_win.initial_certificate.verified is True
    assert rep_sub_win.verified_policy is not None
    assert rep_sub_win.verified_policy.evaluate({"x": 5.000000000000003}) == "B"

    # 6. Affine-vs-affine `2 * x + 1.0 > x + 1.0` where offsets cancel fails closed instead of ignoring empty roots!
    def _affine_vs_affine_cancel(x: float) -> str:
        if 2 * x + 1.0 > x + 1.0:
            return "B"
        return "A"

    rep_aff_cancel = xray_policy_function(_affine_vs_affine_cancel, action_order=("A", "B"))
    assert len(rep_aff_cancel.unharvested_conditions) >= 1
    assert rep_aff_cancel.initial_certificate.verified is False
    assert rep_aff_cancel.verified_policy is None

    # 7. Sequential comprehension walrus `[v := v + 1 for _ in (0, 1)]` unrolls twice -> `x = 4.5` hits `6 < v < 8`!
    def _seq_comp_walrus(row: dict[str, Any]) -> str:
        v = row["x"]
        _ = [v := v + 1 for _ in (0, 1)]
        if 6.0 < v < 8.0:
            return "B"
        return "A"

    assert _seq_comp_walrus({"x": 4.5}) == "B"
    rep_seq_w = xray_policy_function(_seq_comp_walrus, action_order=("A", "B"))
    assert rep_seq_w.unharvested_conditions == ()
    assert rep_seq_w.verified_policy is not None
    assert rep_seq_w.verified_policy.evaluate({"x": 4.5}) == "B"

    # 8. Handler assigning `v = row["x"]` and raising before `v = 0` reaches `finally:` (`6 < v < 8`)!
    def _handler_raise_to_finally(row: dict[str, Any]) -> str:
        v = 0.0
        out = "A"
        try:
            if row["flag"]:
                raise RuntimeError("step1")
        except RuntimeError:
            v = row["x"]
            if row["flag2"]:
                raise ValueError("step2")
            v = 0.0
        finally:
            if 6.0 < v < 8.0:
                out = "B"
        return out

    _, fin_axes = harvest_python_cell_space(_handler_raise_to_finally)
    fin_by_name = {h.name: h for h in fin_axes}
    assert 6.0 in fin_by_name["x"].raw_thresholds
    assert 8.0 in fin_by_name["x"].raw_thresholds

    # 9. Equal-slope float cancellation (`x + 1.0 > x` and `(x + 1.0) - x > 0`) fails closed!
    def _eq_slope_cmp(x: float) -> str:
        if float(1 << 53) < x < float((1 << 53) + 24) and x + 1.0 > x:
            return "B"
        return "A"

    def _eq_slope_sub(x: float) -> str:
        if float(1 << 53) < x < float((1 << 53) + 24) and (x + 1.0) - x > 0:
            return "B"
        return "A"

    for fn_eq in (_eq_slope_cmp, _eq_slope_sub):
        assert fn_eq(float((1 << 53) + 2)) == "B"
        rep_eq = xray_policy_function(fn_eq, action_order=("A", "B"))
        assert len(rep_eq.unharvested_conditions) >= 1
        assert rep_eq.initial_certificate.verified is False
        assert rep_eq.verified_policy is None

    # 10. Conditional walrus `[(v := 0) if i else 0 for i in (0,)]` preserves prior `v = x` when `i == 0`!
    def _cond_walrus_comp(row: dict[str, Any]) -> str:
        v = row["x"]
        _ = [(v := 0.0) if i else 0.0 for i in (0,)]
        if 0.0 < row["x"] < 10.0 and 6.0 < v < 8.0:
            return "B"
        return "A"

    assert _cond_walrus_comp({"x": 7.0}) == "B"
    rep_cw = xray_policy_function(_cond_walrus_comp, action_order=("A", "B"))
    assert rep_cw.dead_branch_lines == ()
    assert rep_cw.verified_policy is not None
    assert rep_cw.verified_policy.evaluate({"x": 7.0}) == "B"

    # 11. Non-monotone IEEE-754 saw-tooth `2 * x + 4.0 >= x + 5.0` at `x = 1 - 5 * 2**-53` (`0.9999999999999994`)!
    def _sawtooth_affine_cmp(x: float) -> str:
        if 2 * x + 4.0 >= x + 5.0:
            return "B"
        return "A"

    probe_saw = 1.0 - 5.0 * (2.0**-53)
    assert _sawtooth_affine_cmp(probe_saw) == "B"
    assert _sawtooth_affine_cmp(1.0 - 4.0 * (2.0**-53)) == "A"
    rep_saw = xray_policy_function(_sawtooth_affine_cmp, action_order=("A", "B"))
    assert rep_saw.unharvested_conditions == ()
    assert rep_saw.verified_policy is not None
    assert rep_saw.verified_policy.evaluate({"x": probe_saw}) == "B"
    assert rep_saw.verified_policy.evaluate({"x": 1.0 - 4.0 * (2.0**-53)}) == "A"

    # 12. High-slope `23 * x >= 22 * x + 1048576` at `x = 1048575.9999999969`!
    def _high_slope_cmp(x: float) -> str:
        if 23.0 * x >= 22.0 * x + 1048576.0:
            return "B"
        return "A"

    probe_hs = 1048575.9999999969
    assert _high_slope_cmp(probe_hs) == "B"
    rep_hs = xray_policy_function(_high_slope_cmp, action_order=("A", "B"))
    assert rep_hs.unharvested_conditions == ()
    assert rep_hs.verified_policy is not None
    assert rep_hs.verified_policy.evaluate({"x": probe_hs}) == "B"

    # 13. `IfExp` test walrus `1 if (v := v + 1) else 1` evaluates test ONCE (`x = 5.5` -> `v = 6.5` in `6 < v < 8`)!
    def _ifexp_test_walrus(row: dict[str, Any]) -> str:
        v = row["x"]
        _ = 1 if (v := v + 1.0) else 1
        if 0.0 < row["x"] < 10.0 and 6.0 < v < 8.0:
            return "B"
        return "A"

    assert _ifexp_test_walrus({"x": 5.5}) == "B"
    rep_iew = xray_policy_function(_ifexp_test_walrus, action_order=("A", "B"))
    assert rep_iew.dead_branch_lines == ()
    assert rep_iew.verified_policy is not None
    assert rep_iew.verified_policy.evaluate({"x": 5.5}) == "B"

    # 14. Short-circuited chained comparison `0 < x < (v := 0)` preserves `v = x` when `x = -7 < 0`!
    def _chained_cmp_short_circuit(row: dict[str, Any]) -> str:
        v = row["x"]
        _ = 0.0 < row["x"] < (v := 0.0)
        if -10.0 < row["x"] < 0.0 and -8.0 < v < -6.0:
            return "B"
        return "A"

    assert _chained_cmp_short_circuit({"x": -7.0}) == "B"
    rep_cc = xray_policy_function(_chained_cmp_short_circuit, action_order=("A", "B"))
    assert rep_cc.dead_branch_lines == ()
    assert rep_cc.verified_policy is not None
    assert rep_cc.verified_policy.evaluate({"x": -7.0}) == "B"

    # 15. Very high slope*root `1089 * x >= 1087 * x + 3145728.0` never misclassifies `1572864.0 - 9 * 2**-32`!
    def _very_high_slope_cmp(x: float) -> str:
        if 1089 * x >= 1087 * x + 3145728.0:
            return "B"
        return "A"

    w_vhs = 1572864.0 - 9.0 * (2.0**-32)
    assert _very_high_slope_cmp(w_vhs) == "B"
    rep_vhs = xray_policy_function(_very_high_slope_cmp, action_order=("A", "B"))
    if rep_vhs.verified_policy is not None:
        assert rep_vhs.verified_policy.evaluate({"x": w_vhs}) == "B"
    else:
        assert len(rep_vhs.unharvested_conditions) >= 1
        assert rep_vhs.initial_certificate.verified is False

    # 16. Value-returning `BoolOp` (`v = row["x"] or 0`) preserves `row["x"]` operand value!
    def _boolop_value_fallback(row: dict[str, Any]) -> str:
        v = row["x"] or 0.0
        if 0.0 < row["x"] < 10.0 and 6.0 < v < 8.0:
            return "B"
        return "A"

    assert _boolop_value_fallback({"x": 7.0}) == "B"
    rep_bvf = xray_policy_function(_boolop_value_fallback, action_order=("A", "B"))
    assert rep_bvf.dead_branch_lines == ()
    assert rep_bvf.verified_policy is not None
    assert rep_bvf.verified_policy.evaluate({"x": 7.0}) == "B"

    # 17. `v + 2**53 == 2**53` distinguishing `int(1)` vs `float(1.0)` fails closed in `xray_policy_function`!
    c_2p53 = 1 << 53

    def _int_vs_float_xray(row: dict[str, Any]) -> str:
        v = row["x"] or 0
        if v == 1 and v + c_2p53 == c_2p53:
            return "B"
        return "A"

    assert _int_vs_float_xray({"x": 1}) == "A"
    assert _int_vs_float_xray({"x": 1.0}) == "B"
    rep_ivf = xray_policy_function(_int_vs_float_xray, action_order=("A", "B"))
    assert len(rep_ivf.unharvested_conditions) >= 1
    assert rep_ivf.initial_certificate.verified is False
    assert rep_ivf.verified_policy is None

    # 18. `int(...)` wrap: `int(x + 1024.0) >= 1025` certifies `1.0 - 2**-44`, and `int(1089*x - 1087*x)` fails closed!
    def _int_wrap_monotone(x: float) -> str:
        if int(x + 1024.0) >= 1025:
            return "B"
        return "A"

    w_iwm = 1.0 - (2.0**-44)
    assert _int_wrap_monotone(w_iwm) == "B"
    rep_iwm = xray_policy_function(_int_wrap_monotone, action_order=("A", "B"))
    assert rep_iwm.verified_policy is not None
    assert rep_iwm.verified_policy.evaluate({"x": w_iwm}) == "B"

    def _int_wrap_high_slope(x: float) -> str:
        if int(1089 * x - 1087 * x) >= 3145728:
            return "B"
        return "A"

    w_iwhs = 1572864.0 - 9.0 * (2.0**-32)
    assert _int_wrap_high_slope(w_iwhs) == "B"
    rep_iwhs = xray_policy_function(_int_wrap_high_slope, action_order=("A", "B"))
    if rep_iwhs.verified_policy is not None:
        assert rep_iwhs.verified_policy.evaluate({"x": w_iwhs}) == "B"
    else:
        assert len(rep_iwhs.unharvested_conditions) >= 1
        assert rep_iwhs.initial_certificate.verified is False

    # 19. `if (v := v + 1.0) != 0.0:` evaluates walrus ONCE despite `_classify_none_guard` pre-check!
    def _if_cmp_walrus_once(row: dict[str, Any]) -> str:
        v = row["x"]
        if (v := v + 1.0) != 0.0:
            if 0.0 < row["x"] < 10.0 and 6.0 < v < 8.0:
                return "B"
        return "A"

    assert _if_cmp_walrus_once({"x": 5.5}) == "B"
    assert _if_cmp_walrus_once({"x": 6.5}) == "B"
    rep_icw = xray_policy_function(_if_cmp_walrus_once, action_order=("A", "B"))
    assert rep_icw.dead_branch_lines == ()
    assert rep_icw.verified_policy is not None
    assert rep_icw.verified_policy.evaluate({"x": 5.5}) == "B"
    assert rep_icw.verified_policy.evaluate({"x": 6.5}) == "B"

    # 20. `int(x + float(2**56)) >= float(2**56) + 16` at `x = 9.0` & `int(float(x)) >= 2**54 + 9` at `2**54 + 10` / `+ 11`!
    c_2p56_f = float(1 << 56)

    def _int_multi_jump_cmp(x: float) -> str:
        if int(x + c_2p56_f) >= c_2p56_f + 16.0:
            return "B"
        return "A"

    assert _int_multi_jump_cmp(9.0) == "B"
    assert _int_multi_jump_cmp(7.0) == "A"
    rep_imj = xray_policy_function(_int_multi_jump_cmp, action_order=("A", "B"))
    assert rep_imj.verified_policy is not None
    assert rep_imj.verified_policy.evaluate({"x": 9.0}) == "B"
    assert rep_imj.verified_policy.evaluate({"x": 7.0}) == "A"

    c_2p54_9 = (1 << 54) + 9

    def _int_float_large_int(x: int) -> str:
        if int(float(x)) >= c_2p54_9:
            return "B"
        return "A"

    assert _int_float_large_int((1 << 54) + 10) == "A"
    assert _int_float_large_int((1 << 54) + 11) == "B"
    rep_ifli = xray_policy_function(_int_float_large_int, action_order=("A", "B"))
    assert rep_ifli.verified_policy is not None
    assert rep_ifli.verified_policy.evaluate({"x": (1 << 54) + 10}) == "A"
    assert rep_ifli.verified_policy.evaluate({"x": (1 << 54) + 11}) == "B"

    # 21. Fractional-root mixed int/float `3 * x + c == c + 20` (`c = 3 * 2**53`, `7` vs `7.0`) fails closed!
    c_3_2p53 = 3 * (1 << 53)

    def _frac_root_int_vs_float(row: dict[str, Any]) -> str:
        x = row["x"]
        if 3 * x + c_3_2p53 == c_3_2p53 + 20:
            return "B"
        return "A"

    assert _frac_root_int_vs_float({"x": 7}) == "A"
    assert _frac_root_int_vs_float({"x": 7.0}) == "B"
    rep_fr = xray_policy_function(_frac_root_int_vs_float, action_order=("A", "B"))
    assert len(rep_fr.unharvested_conditions) >= 1
    assert rep_fr.verified_policy is None

    # 22. `xray_policy_function` propagates unharvested `tier0_invariant` conditions (`x == 1 and x + 2**53 == 2**53`)!
    def _simple_eq_one(row: dict[str, Any]) -> str:
        return "B" if row["x"] == 1 else "A"

    def _inv_unharvested_float_absorb(row: dict[str, Any], act: str) -> tuple[bool, str]:
        return (not (row["x"] == 1 and row["x"] + c_2p53 == c_2p53 and act == "B"), "float_absorb_inv")

    rep_inv_unh = xray_policy_function(
        _simple_eq_one,
        action_order=("A", "B"),
        tier0_invariant=_inv_unharvested_float_absorb,
    )
    assert len(rep_inv_unh.unharvested_conditions) >= 1
    assert rep_inv_unh.initial_certificate.verified is False
    assert rep_inv_unh.verified_policy is None

    # 23. Exact integer outer offset `int(float(x)) + 2**60 >= 2**60 + 2**54 + 9` preserves exact comparison!
    def _int_float_large_outer_offset(x: int) -> str:
        offset = 1152921504606846976  # 2**60
        target = 1170935903116328969  # offset + 2**54 + 9
        if int(float(x)) + offset >= target:
            return "B"
        return "A"

    assert _int_float_large_outer_offset((1 << 54) + 10) == "A"
    assert _int_float_large_outer_offset((1 << 54) + 11) == "B"
    rep_iflo = xray_policy_function(_int_float_large_outer_offset, action_order=("A", "B"))
    assert rep_iflo.verified_policy is not None
    assert rep_iflo.verified_policy.evaluate({"x": (1 << 54) + 10}) == "A"
    assert rep_iflo.verified_policy.evaluate({"x": (1 << 54) + 11}) == "B"

    # 24. `abs(float(x) - float(2**53)) >= 17.0` & `x - 2**53 > 17.0` clamp at `abs` vertex and harvest exact int preimages!
    c_2p53_f = float(1 << 53)

    def _abs_float_near_vertex_large_int(x: int) -> str:
        return "B" if abs(float(x) - c_2p53_f) >= 17.0 else "A"

    assert _abs_float_near_vertex_large_int((1 << 53) + 17) == "A"
    assert _abs_float_near_vertex_large_int((1 << 53) + 18) == "B"
    assert _abs_float_near_vertex_large_int((1 << 53) - 16) == "A"
    assert _abs_float_near_vertex_large_int((1 << 53) - 17) == "B"
    rep_aflv = xray_policy_function(_abs_float_near_vertex_large_int, action_order=("A", "B"))
    assert rep_aflv.verified_policy is not None
    assert rep_aflv.verified_policy.evaluate({"x": (1 << 53) + 17}) == "A"
    assert rep_aflv.verified_policy.evaluate({"x": (1 << 53) + 18}) == "B"
    assert rep_aflv.verified_policy.evaluate({"x": (1 << 53) - 16}) == "A"
    assert rep_aflv.verified_policy.evaluate({"x": (1 << 53) - 17}) == "B"

    def _sub_int_cmp_float_large_int(x: int) -> str:
        return "B" if x - c_2p53 > 17.0 else "A"

    assert _sub_int_cmp_float_large_int((1 << 53) + 17) == "A"
    assert _sub_int_cmp_float_large_int((1 << 53) + 18) == "B"
    rep_sicf = xray_policy_function(_sub_int_cmp_float_large_int, action_order=("A", "B"))
    assert rep_sicf.verified_policy is not None
    assert rep_sicf.verified_policy.evaluate({"x": (1 << 53) + 17}) == "A"
    assert rep_sicf.verified_policy.evaluate({"x": (1 << 53) + 18}) == "B"

    # 25. IEEE-754 ordinal float bisection resolves adjacent float64 transitions across wide `2**75` outer-offset windows!
    def _wide_window_ordinal_bisect(x: float) -> str:
        offset = 37778931862957161709568  # 2**75
        base = 1.8014398509481984e16  # 2**54
        limit = 37778949877355671191553  # 2**75 + 2**54 + 1
        return "B" if int(3.0 * x + base) + offset >= limit else "A"

    assert _wide_window_ordinal_bisect(0.6666666666666666) == "A"
    assert _wide_window_ordinal_bisect(0.6666666666666667) == "A"
    assert _wide_window_ordinal_bisect(0.6666666666666669) == "B"
    rep_wwob = xray_policy_function(_wide_window_ordinal_bisect, action_order=("A", "B"))
    assert rep_wwob.verified_policy is not None
    assert rep_wwob.verified_policy.evaluate({"x": 0.6666666666666666}) == "A"
    assert rep_wwob.verified_policy.evaluate({"x": 0.6666666666666667}) == "A"
    assert rep_wwob.verified_policy.evaluate({"x": 0.6666666666666669}) == "B"








