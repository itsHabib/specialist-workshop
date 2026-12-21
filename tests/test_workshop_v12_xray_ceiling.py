"""Unit, integration, and property verification suite for Workshop v12 AST X-Ray and Pipeline Ceiling."""

from __future__ import annotations

import json
from pathlib import Path
import sys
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
from workshop.rule_prover import CellSpaceOverflowError, FeatureAxis, MonotoneSpec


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
    for i in range(5):
        witness_records.append(
            {
                "target_action": "EXPEDITE",
                "stage_states": {
                    "intake": {"bucket": "shared", "row": f"pos_{i}"},
                    "collapsed": {"bucket": "shared"},
                },
            }
        )
    for j in range(5):
        witness_records.append(
            {
                "target_action": "DEFER",
                "stage_states": {
                    "intake": {"bucket": "shared", "row": f"neg_{j}"},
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


