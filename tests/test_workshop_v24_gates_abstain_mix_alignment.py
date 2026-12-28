"""Grouped safety, utility, abstention, input projection and SFT integration checks."""

from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

import specialist_workshop
import workshop
from workshop.mcp_server import ALL_MCP_TOOL_NAMES
from workshop.posttrain_mix import (
    audit_prompt_representation,
    build_demo_dilution_dataset,
    diagnose_and_balance_sft_mix,
)
from workshop.verifier_alignment import (
    audit_verifier_alignment,
    build_demo_verifier_alignment_records,
)
from workshop.abstain_sink import (
    AbstainSinkCalibrator,
    NecessaryEnvelopeVeto,
    build_demo_abstain_sink_dataset,
)
from workshop.conformal import GroupSplitConformalSet, conformal_group_power_audit
from workshop.lexicographic_gate import (
    build_demo_utility_gate_records,
    evaluate_lexicographic_utility_gate,
)
from workshop.problem_generalizer import (
    ARCHETYPE_K_ROLLOUT_POSTTRAINING,
    generalize_problem,
    project_rollout_records,
)


def test_conformal_group_power_exact_thresholds_and_flags():
    audit = conformal_group_power_audit(35, 0.035)
    assert audit.order_statistic_k == 1
    assert audit.low_order_stat_flag and not audit.degenerate_full_set
    assert audit.flags == ("LOW_ORDER_STATISTIC_SUPPORT", "HIGH_RELATIVE_SE_UNCERTAINTY")
    assert audit.tau == pytest.approx(36 * 0.965 / 35)
    assert audit.miscoverage_se == pytest.approx(math.sqrt(0.035 * 0.965 / 35))
    assert audit.relative_se == pytest.approx(audit.miscoverage_se / 0.035)
    assert (audit.min_groups_for_order_stats, audit.min_groups_for_rel_se) == (114, 442)
    assert audit.recommended_min_groups == 442
    assert not conformal_group_power_audit(441, 0.035).adequately_powered
    assert conformal_group_power_audit(442, 0.035).adequately_powered
    assert conformal_group_power_audit(113, 0.035).low_order_stat_flag
    assert not conformal_group_power_audit(114, 0.035).low_order_stat_flag

    model = GroupSplitConformalSet(alpha=0.035)
    zero = model.power_audit()
    assert zero.degenerate_full_set and math.isinf(zero.tau) and math.isinf(zero.relative_se)
    assert "CONSERVATIVE_FULL_SET_DEGENERACY" in zero.flags
    assert zero.to_dict()["miscoverage_se"] is None
    json.dumps(zero.to_dict(), allow_nan=False)
    rows = [{"group_id": i % 35, "scores": {"a": 1.0}, "target": "a"} for i in range(70)]
    assert model.fit(rows).power_audit() == audit
    assert model.power_audit(0.5).recommended_min_groups == 114
    assert conformal_group_power_audit(18, 0.05).degenerate_full_set
    assert not conformal_group_power_audit(19, 0.05).degenerate_full_set
    tiny = conformal_group_power_audit(35, 3.398828272340004e-25)
    assert tiny.min_groups_for_order_stats > 2**53
    assert tiny.min_groups_for_rel_se > tiny.min_groups_for_order_stats


@pytest.mark.parametrize("args", [
    (-1, 0.1), (2.5, 0.1), (True, 0.1), (5, 0), (5, 1), (5, math.nan),
    (5, 0.1, 0), (5, 0.1, math.inf),
])
def test_conformal_power_bad_inputs(args):
    with pytest.raises(ValueError):
        conformal_group_power_audit(*args)


def test_envelope_veto_requires_every_legal_candidate_strictly_below_tolerance():
    veto = NecessaryEnvelopeVeto()
    cert = veto.evaluate({"a": [-0.2, 2.0], "b": {"min_margin": -0.1}, "c": -0.4})
    assert cert.abstain and cert.zero_false_abstain_guaranteed
    assert cert.certificate_kind == "STRUCTURAL_IMPOSSIBLE"
    assert cert.best_candidate == "b" and cert.envelope_upper_bound == -0.1
    assert cert.min_margins["a"] == -0.2
    possible = veto.evaluate([{"id": "r", "margins": [0.0, 0.2]}, {"id": "s", "min_margin": -0.2}])
    assert possible.best_candidate == "r"
    assert not possible.abstain and not possible.zero_false_abstain_guaranteed
    assert possible.certificate_kind == "ENVELOPE_FEASIBLE_OR_UNKNOWN"
    assert not NecessaryEnvelopeVeto(tol=0.1).evaluate([-0.1, -0.2]).abstain
    for invalid in ([], [[-1, math.nan]], [True], [{"margins": []}]):
        with pytest.raises(ValueError):
            veto.evaluate(invalid)
    with pytest.raises(ValueError):
        NecessaryEnvelopeVeto(tol=-0.1)


def test_sink_held_out_recall_and_shift_invariance():
    calibration, evaluation = build_demo_abstain_sink_dataset()
    assert {r["group_id"] for r in calibration}.isdisjoint(r["group_id"] for r in evaluation)
    sink = AbstainSinkCalibrator(alpha_max=0.05).fit(calibration)
    assert sink.score_mode == "margin_gap"
    report = sink.evaluate(evaluation)
    assert report.baseline_no_sink_unsolvable_recall == 0.0
    assert report.unsolvable_recall >= 0.95
    assert report.structural_veto_recall > 0 and report.statistical_abstain_recall > 0
    assert report.structural_veto_recall + report.statistical_abstain_recall == report.unsolvable_recall
    assert report.solvable_false_abstain_rate <= 0.05
    assert report.group_equal_false_abstain_rate <= 0.05
    assert report.power_audit.n_groups == 320
    json.dumps(report.to_dict(), allow_nan=False)
    for offset in (-500, 0, 500):
        unsure = sink.predict([offset, offset + 0.1])
        assert unsure.decision == "STATISTICAL_ABSTAIN" and unsure.selected_candidate is None
        sure = sink.predict([offset, offset + 0.5])
        assert sure.decision == "SELECT_CANDIDATE" and sure.selected_candidate == 1
    # A high-confidence ranking cannot override a structural veto.
    veto = sink.predict({"a": 100, "b": 0}, candidate_margins={"a": -0.2, "b": -0.1})
    assert veto.decision == "STRUCTURAL_IMPOSSIBLE" and veto.abstain
    assert veto.certificate.zero_false_abstain_guaranteed


def test_sink_group_equal_weighting_and_finite_group_inflation():
    # One large group carries only 1/10 of the weight. With alpha=.2, the
    # inflated quantile .88 needs nine of ten groups. Ties stay selectable.
    rows = [{"group_id": 0, "scores": [0], "solvable": True} for _ in range(100)]
    rows += [{"group_id": i, "scores": [i], "solvable": True} for i in range(1, 10)]
    rows += [{"group_id": 10, "scores": [-1], "solvable": False}]
    sink = AbstainSinkCalibrator(alpha_max=0.2, score_mode="raw_max").fit(rows)
    assert sink.s_abstain == 1.0 and sink.power_audit.n_groups == 10
    assert sink.predict({"a": 1, "b": 5}, legal_candidates=["a"]).selected_candidate == "a"
    report = sink.evaluate(rows)
    assert report.group_equal_false_abstain_rate == pytest.approx(0.1)
    assert report.solvable_false_abstain_rate == pytest.approx(100 / 109)
    assert report.unsolvable_recall == 1.0
    # Too few solvable groups disable statistical decisions only.
    sink.fit(rows[:100])
    assert sink.power_audit.degenerate_full_set
    assert not sink.predict([-100]).abstain
    assert sink.predict([-100], candidate_margins=[-1]).decision == "STRUCTURAL_IMPOSSIBLE"
    json.dumps(sink.evaluate(rows).to_dict(), allow_nan=False)


def test_sink_auto_features_legal_mask_and_validation():
    rows = [{"group_id": i, "scores": [0.5, 0.5], "solvable": True,
             "context_features": {"support": 1.0}} for i in range(20)]
    sink = AbstainSinkCalibrator().fit(rows)
    assert sink.score_mode == "margin_gap"
    assert sink.predict([0.5, 0.5], score_features=[-1]).decision == "STATISTICAL_ABSTAIN"
    assert not sink.predict([0.5, 0.5], score_features=[1]).abstain
    assert sink.predict({"a": 1, "b": 2}, legal_candidates=["a"],
                        candidate_margins=[-0.1, 0.5]).decision == "STRUCTURAL_IMPOSSIBLE"
    raw = AbstainSinkCalibrator().fit([dict(row, scores=[2.0, 4.0], context_features=[]) for row in rows])
    assert raw.score_mode == "raw_max"
    assert raw.predict([3.0, 2.0]).abstain and raw.predict([3.0, 4.0]).selected_candidate == 1
    named = raw.predict([4.0, 2.0], legal_candidates=["r", "s"], candidate_margins=[0, -1])
    assert named.selected_candidate == "r" and named.certificate.best_candidate == "r"
    with pytest.raises(ValueError):
        sink.predict([0, 1], legal_candidates=[True])
    with pytest.raises(ValueError):
        sink.predict({"a": 1, "b": 3}, candidate_margins={"a": -1})
    with pytest.raises(ValueError):
        sink.predict({"a": 1}, legal_candidates=["b"])
    with pytest.raises(ValueError):
        sink.predict([math.inf, 1])
    with pytest.raises(ValueError):
        sink.fit([dict(rows[0], margins=[-1, -2])])
    with pytest.raises(ValueError):
        sink.fit([{"scores": [0.0], "solvable": True}])
    with pytest.raises(ValueError):
        AbstainSinkCalibrator().predict([1.0])


def test_utility_safety_precedes_costs():
    rows = build_demo_utility_gate_records()
    rows[0].update(candidate_verified=False, candidate_cost=None)
    rows[1]["candidate_pass"] = False
    rows[2]["candidate_abstained"] = True
    result = evaluate_lexicographic_utility_gate(rows, verifier_call_budget=0.5)
    assert result.verdict == "SAFETY_FLOOR_VIOLATED"
    assert result.safety_floor.unverified_false_passes == 2
    assert result.safety_floor.false_abstain_rate == 1 / len(rows)
    assert result.safety_floor.mean_verifier_calls == 1
    assert set(result.violation_reasons) == {
        "UNVERIFIED_FALSE_PASSES", "FALSE_ABSTAIN_RATE_EXCEEDED",
        "VERIFIED_PASS_DROP_EXCEEDED", "VERIFIER_CALL_BUDGET_EXCEEDED",
    }
    assert result.utility is None


def test_utility_verified_pass_noninferiority_with_optional_tier0_flags():
    rows = build_demo_utility_gate_records()
    rows[0]["candidate_abstained"] = True
    rate = 1 / len(rows)
    assert evaluate_lexicographic_utility_gate(rows, alpha_max=rate).violation_reasons == (
        "VERIFIED_PASS_DROP_EXCEEDED",
    )
    tolerated = evaluate_lexicographic_utility_gate(rows, alpha_max=rate, max_verified_pass_drop=rate)
    assert tolerated.verdict == "PROMOTE_UTILITY_WIN"
    for row in rows:
        del row["tier0_pass"]
    assert evaluate_lexicographic_utility_gate(rows, alpha_max=rate).safety_floor.passed
    del rows[1]["candidate_verified"]
    assert evaluate_lexicographic_utility_gate(rows).safety_floor.unverified_false_passes == 1


def test_utility_pools_by_group_and_caps_mean_regret_only():
    base = dict(solvable=True, candidate_verified_pass=True, cheapest_valid_cost=10)
    rows = [
        *[dict(base, group_id="a", candidate_cost=10, tier0_cost=30) for _ in range(9)],
        dict(base, group_id="b", candidate_cost=15, tier0_cost=25),
        dict(group_id="c", solvable=False, abstained=True),
    ]
    report = evaluate_lexicographic_utility_gate(rows, max_regret=0.25, min_cost_saving=15)
    assert report.verdict == "PROMOTE_UTILITY_WIN"
    assert report.utility.group_count == 2 and report.utility.row_count == 10
    assert report.utility.cost_saved_vs_tier0.mean == 15
    assert report.utility.relative_cost_saved_vs_tier0.mean == pytest.approx((2 / 3 + 0.4) / 2)
    assert report.utility.to_dict()["multiplicative_regret"] == {"mean": 0.25, "ci95_low": 0, "ci95_high": 0.5}
    assert report.utility == evaluate_lexicographic_utility_gate(list(reversed(rows))).utility
    capped = evaluate_lexicographic_utility_gate(rows, max_regret=0.24, min_cost_saving=16)
    assert capped.verdict == "KEEP_TIER0"
    assert set(capped.reasons) == {"MAX_REGRET_EXCEEDED", "MIN_COST_SAVING_NOT_MET"}


def test_utility_groups_without_paired_evidence_cannot_enable_promotion():
    rows = [
        dict(group_id="a", solvable=False, abstained=True),
        dict(group_id="b", solvable=False, abstained=True),
    ]
    assert evaluate_lexicographic_utility_gate(rows).verdict == "KEEP_TIER0"
    assert evaluate_lexicographic_utility_gate(rows + build_demo_utility_gate_records()[:1]).verdict == "KEEP_TIER0"
    rows[0].update(abstained=False, candidate_verified=True)
    assert evaluate_lexicographic_utility_gate(rows).verdict == "SAFETY_FLOOR_VIOLATED"


def test_utility_max_regret_includes_boundary_and_rejects_missing_budget_data():
    rows = [
        dict(group_id=i, solvable=True, candidate_verified=True, candidate_cost=11,
             tier0_cost=20, cheapest_valid_cost=10)
        for i in range(11)
    ]
    assert evaluate_lexicographic_utility_gate(rows, max_regret=0.1).verdict == "PROMOTE_UTILITY_WIN"
    with pytest.raises(ValueError, match="verifier_calls"):
        evaluate_lexicographic_utility_gate(rows, verifier_call_budget=1)
    with pytest.raises(ValueError, match="bootstrap_rounds"):
        evaluate_lexicographic_utility_gate(rows, bootstrap_rounds=0)


def test_utility_ties_uncertain_gains_and_one_group_cannot_promote():
    rows = build_demo_utility_gate_records()
    assert evaluate_lexicographic_utility_gate(rows[:2]).verdict == "KEEP_TIER0"
    for row in rows:
        row["tier0_cost"] = row["candidate_cost"]
    assert evaluate_lexicographic_utility_gate(rows).verdict == "KEEP_TIER0"
    rows[0]["tier0_cost"] += 15
    rows[2]["tier0_cost"] -= 4
    report = evaluate_lexicographic_utility_gate(rows)
    assert report.utility.cost_saved_vs_tier0.mean > 0
    assert report.utility.cost_saved_vs_tier0.ci95_low <= 0
    assert report.verdict == "KEEP_TIER0"


@pytest.mark.parametrize("field,value", [
    ("cheapest_valid_cost", 0), ("tier0_cost", 0), ("candidate_cost", -1),
    ("candidate_cost", True), ("candidate_cost", float("inf")), ("cheapest_valid_cost", float("nan")),
    ("group_id", " "), ("candidate_verified", "false"),
])
def test_utility_rejects_malformed_records(field, value):
    rows = build_demo_utility_gate_records()
    rows[0][field] = value
    with pytest.raises(ValueError, match=field):
        evaluate_lexicographic_utility_gate(rows)


def _utility_bakeoff_row(group, costs=(30, 15, 10, 20)):
    return {
        "group_id": group,
        "tiers": {
            f"tier{i}": {"score": 1, "violations": 0, "latency_ms": 1, "cost": cost}
            for i, cost in enumerate(costs)
        },
    }


def _run_utility_bakeoff(rows, *args, expected=0):
    script = Path(__file__).resolve().parents[1] / "skills/invariant-cascade-bakeoff/scripts/bakeoff_gate.py"
    proc = subprocess.run(
        [sys.executable, "-B", "-S", str(script), "-", "--json", *args],
        input="\n".join(map(json.dumps, rows)), capture_output=True, text=True,
    )
    assert proc.returncode == expected, proc.stderr or proc.stdout
    return json.loads(proc.stdout)


def test_bakeoff_saturation_opt_in_and_paired_champion_costs():
    rows = [_utility_bakeoff_row("a"), _utility_bakeoff_row("b")]
    original = _run_utility_bakeoff(rows)
    assert original["occam_winner"] == "tier0"
    assert "group_pooled_mean_cost" not in original["tiers"]["tier0"]
    report = _run_utility_bakeoff(rows, "--cost-col", "cost", "--claim", "tier2")
    assert report["occam_winner"] == "tier2" and report["claim_accepted"]
    tier2 = report["tiers"]["tier2"]
    assert tier2["group_pooled_mean_cost"] == 10
    assert tier2["group_pooled_mean_regret"] == 0
    assert tier2["cost_saved_vs_tier0"] == {"mean": 20, "ci95_low": 20, "ci95_high": 20}
    paired = report["occam_comparisons"][1]
    assert paired["baseline"] == "tier1"
    assert paired["decision"] == "promoted_lexicographic_utility"
    assert paired["mean_cost_saved"] == paired["cost_saved_ci95_low"] == paired["cost_saved_ci95_high"] == 5
    assert paired["regret_ci95_low"] == paired["regret_ci95_high"] == 0


def test_bakeoff_gate_hard_constraints_regret_cap_and_oracle_override():
    rows = [_utility_bakeoff_row(key, costs=(12, 10, 1, 2)) for key in ("x", "x", "y")]
    for row in rows:
        row["tiers"]["tier2"]["violations"] = 1
        row["tiers"]["tier3"]["latency_ms"] = 8
    options = ("--cost-col", "cost", "--max-latency-ms", "4")
    report = _run_utility_bakeoff(rows, *options, "--max-regret", "0.1", "--claim", "tier0", expected=2)
    assert report["occam_winner"] == "tier1"
    assert report["tiers"]["tier0"]["group_pooled_mean_regret"] == pytest.approx(0.2)
    assert "MAX_REGRET_EXCEEDED" in report["refusal_reasons"][0]
    rows[0]["cheapest_valid_cost"] = rows[1]["oracle_cost"] = 5
    explicit = _run_utility_bakeoff(rows, *options)
    assert explicit["tiers"]["tier1"]["group_pooled_mean_regret"] == 0.5


def test_bakeoff_does_not_promote_uncertain_savings_or_regressed_score():
    rows = [_utility_bakeoff_row("a", (10, 2, 4, 12)), _utility_bakeoff_row("b", (10, 11, 4, 12))]
    for row in rows:
        row["tiers"]["tier2"]["score"] = 0.99
    report = _run_utility_bakeoff(rows, "--cost-col", "cost")
    assert report["occam_winner"] == "tier0"
    assert report["occam_comparisons"][0]["cost_saved_ci95_low"] < 0
    assert _run_utility_bakeoff(rows[:1], "--cost-col", "cost")["occam_winner"] == "tier0"


def test_bakeoff_cost_tie_break_respects_score_tolerance():
    rows = [_utility_bakeoff_row(group) for group in ("a", "b")]
    for row in rows:
        row["tiers"]["tier1"]["score"] = 1 - 5e-10
        row["tiers"]["tier2"]["score"] = 1 - 2e-9
    report = _run_utility_bakeoff(rows, "--cost-col", "cost")
    assert report["occam_winner"] == "tier1"
    assert report["occam_comparisons"][0]["decision"] == "promoted_lexicographic_utility"


def test_bakeoff_rejects_invalid_inputs():
    rows = [_utility_bakeoff_row("a"), _utility_bakeoff_row("b")]
    assert not _run_utility_bakeoff(rows, "--max-regret", "0.5", expected=2)["passed"]
    rows[0]["tiers"]["tier3"]["cost"] = -1
    result = _run_utility_bakeoff(rows, "--cost-col", "cost", expected=2)
    assert "tier3" in result["refusal_reasons"][0]


@pytest.mark.parametrize("menu_key,pick_key", [
    ("candidates", "selected_id"), ("candidate_menu", "picked_id"), ("menu", "chosen_id"),
])
def test_generalizer_projects_selected_menu_and_rule_ids(menu_key, pick_key):
    rows = [{
        "group_id": "group_a",
        menu_key: [
            {"candidate_id": "slow", "cost": 12.5, "valid": True},
            {"candidate_id": "fast", "cost": 4.5, "valid": False},
        ],
        pick_key: "fast",
        "tier0_candidate_id": "slow",
    }]
    report = generalize_problem(sample_records=rows)
    assert report.archetype == ARCHETYPE_K_ROLLOUT_POSTTRAINING
    assert report.schema_mapping.synthesized_deterministic_baseline
    assert not report.missing_baselines
    assert report.companion_cli_command == "python3 -m workshop posttrain diagnose <records.jsonl>"
    for payload in (report.compact_dict(), report.to_dict()):
        assert payload["companion_cli_command"] == report.companion_cli_command
    row, = report.normalized_records
    assert row["candidate_losses"] == [12.5, 4.5]
    assert row["selected_index"] == 1
    assert row["selected_candidate_id"] == "fast"
    assert row["selected_loss"] == 4.5
    assert row["baseline_loss"] == 12.5
    assert row["projected_selected_outcome"] is False
    namespace = {}
    exec(report.adapter_python_snippet, namespace)
    assert namespace["adapt_records"](rows) == project_rollout_records(rows) == [{**rows[0], **row}]
    assert project_rollout_records([row]) == [row]


def test_generalizer_preserves_indices_scores_and_flat_candidate_ids():
    records = [
        {"candidate_losses": [0.8, 0.1], "selected_index": 1, "baseline_pick": 0},
        {"candidate_losses": [0.9, 0.4], "candidate_ids": ["a", "b"],
         "selected_id": "b", "baseline_pick": "a", "target": "b"},
    ]
    report = generalize_problem(sample_records=records, input_path="trial data.jsonl")
    assert report.companion_cli_command == "python3 -m workshop posttrain diagnose 'trial data.jsonl'"
    first, second = report.normalized_records
    assert (first["selected_index"], first["selected_loss"], first["baseline_loss"]) == (1, 0.1, 0.8)
    assert second["selected_index"] == 1 and second["projected_selected_outcome"] is True
    assert second["baseline_loss"] == 0.9
    scores = project_rollout_records([{"menu": [{"id": "a", "score": 0.8}]}])
    assert scores[0]["candidate_losses"] == [0.2]
    by_loss = project_rollout_records([{
        "candidates": [{"id": "a", "loss": 0.4}, {"id": "b", "loss": 0.7}],
        "selected_index": 1,
    }])
    assert by_loss[0]["selected_candidate_id"] == "b" and by_loss[0]["selected_loss"] == 0.7


@pytest.mark.parametrize("bad_pick", [
    {"selected_id": "unknown"}, {"baseline_candidate_id": "unknown"},
    {"selected_index": 0, "picked_id": "b"}, {"candidate_ids": ["a", "a"]},
])
def test_generalizer_rejects_ambiguous_picks(bad_pick):
    with pytest.raises(ValueError, match="row 0"):
        project_rollout_records([{"candidate_losses": [0.6, 0.2], "candidate_ids": ["a", "b"], **bad_pick}])


@pytest.mark.parametrize("key", [
    "baseline_pick", "baseline_pred", "baseline_decision", "baseline_action",
    "rule_pick", "rule_decision", "tier0_pick", "tier0_decision",
    "baseline_candidate_id", "tier0_candidate_id", "baseline_approved", "rule_approved",
])
def test_generalizer_synthesizes_deterministic_binary_baseline(key):
    rows = [{key: False, "y": 1, "prob": 0.8}, {key: 1, "y": 0, "prob": 0.2}]
    report = generalize_problem(sample_records=rows)
    assert "MISSING_BASELINE_PROBABILITY_COLUMN" not in report.missing_baselines
    assert report.schema_mapping.synthesized_deterministic_baseline is True
    assert any("deterministic baseline" in reason for reason in report.classification_reasons)
    assert [r["baseline_prob"] for r in report.normalized_records] == [0.0, 1.0]
    namespace = {}
    exec(report.adapter_python_snippet, namespace)
    assert namespace["adapt_records"](rows) == [[1, 0.0, 0.8], [0, 1.0, 0.2]]


def test_generalizer_compares_picks_with_target_ids_and_prefers_explicit_probabilities():
    rows = [{"target": "a", "rule_pick": pick, "y": 0, "prob": 0.4} for pick in ("a", "b")]
    report = generalize_problem(sample_records=rows)
    assert [r["baseline_prob"] for r in report.normalized_records] == [1.0, 0.0]
    explicit = generalize_problem(sample_records=[{**rows[0], "baseline_prob": 0.75}])
    assert explicit.normalized_records[0]["baseline_prob"] == 0.75
    assert not explicit.schema_mapping.synthesized_deterministic_baseline
    missing = generalize_problem(sample_records=[{"y": 1, "prob": 0.4}])
    assert "MISSING_BASELINE_PROBABILITY_COLUMN" in missing.missing_baselines


def test_generalizer_warns_on_small_group_pool_without_hiding_leakage():
    rows = [{"group_id": i % 3, "y": i % 2, "prob": 0.7} for i in range(50)]
    report = generalize_problem(sample_records=rows)
    risk = report.group_leakage
    assert risk.status == "HIGH_REPEAT_GROUP_RISK"
    assert risk.unique_groups == 3 and risk.sample_too_small_for_group_audit
    assert "G >= 30" in risk.warning and "observed G = 3" in risk.warning
    for payload in (risk.to_dict(), report.compact_dict()["group_leakage"]):
        assert payload["sample_too_small_for_group_audit"]
        assert "SAMPLE_TOO_SMALL_FOR_GROUP_AUDIT" in payload["flags"]
    rows[0]["split"], rows[3]["split"] = "train", "test"
    leaked = generalize_problem(sample_records=rows).group_leakage
    assert leaked.status == "ACTIVE_CROSS_SPLIT_LEAKAGE" and leaked.sample_too_small_for_group_audit
    rows = [{"group_id": i, "y": 1, "prob": 0.7} for i in range(30)]
    assert not generalize_problem(sample_records=rows).group_leakage.flags
    rows[0]["group_id"] = None
    assert generalize_problem(sample_records=rows).group_leakage.sample_too_small_for_group_audit


def test_rollout_diagnosis_keeps_candidate_losses_with_extra_verifier_columns():
    rows = [{"candidate_losses": [0.1, 0.7], "selected_index": 1, "candidate_outcomes": [True, False],
             "check1": True, "check2": True, "y": 1}]
    row, = project_rollout_records(rows)
    assert row["selected_loss"] == 0.7 and row["projected_selected_outcome"] is False
    assert row["check1"] is True and row["check2"] is True


def test_generalizer_id_targets_and_invalid_losses():
    row, = project_rollout_records([{
        "menu": [{"id": "a"}, {"id": "b"}], "target": "a", "selected_id": "b", "rule_pick": "a",
    }])
    assert row["candidate_losses"] == [0.0, 1.0]
    assert row["baseline_loss"] == 0.0 and row["projected_selected_outcome"] is False
    with pytest.raises(ValueError, match="numeric K-rollout"):
        project_rollout_records([{"candidate_losses": [0.2, float("nan")], "candidate_scores": [0.7, 0.3]}])
    with pytest.raises(ValueError, match="Unable to map"):
        generalize_problem(sample_records=[{"candidate_id": 1, "baseline_pick": True, "prob": 0.8}])


def _cli(*args, expected=0):
    proc = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "workshop", *map(str, args)],
        cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True, timeout=30,
    )
    assert proc.returncode == expected, proc.stderr or proc.stdout
    return json.loads(proc.stdout)


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_utility_cli_exit_status_and_json_files(tmp_path):
    out = tmp_path / "reports" / "gate.json"
    result = _cli("advise", "utility-gate", "--demo", "--out", out, "--seed", "81", "--bootstrap-rounds", "120")
    assert result == json.loads(out.read_text())
    assert result["verdict"] == "PROMOTE_UTILITY_WIN"
    assert result["utility"]["seed"] == 81 and result["utility"]["bootstrap_rounds"] == 120
    records = build_demo_utility_gate_records()
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({"records": records}))
    keep = _cli("advise", "utility-gate", "--input", path, "--max-regret", "0")
    assert keep["verdict"] == "KEEP_TIER0" and keep["reasons"] == ["MAX_REGRET_EXCEEDED"]
    records[0]["candidate_pass"] = False
    rows = _write_rows(tmp_path / "gate.jsonl", records)
    fail = _cli("advise", "utility-gate", "--input", rows, "--verifier-budget", "0.99", expected=2)
    assert fail["verdict"] == "SAFETY_FLOOR_VIOLATED"
    assert set(fail["violation_reasons"]) >= {"UNVERIFIED_FALSE_PASSES", "VERIFIER_CALL_BUDGET_EXCEEDED"}


def test_conformal_power_cli_counts_groups_and_serializes_degeneracy(tmp_path):
    source = _write_rows(tmp_path / "rows.jsonl", [{"group_id": i // 4} for i in range(140)])
    out = tmp_path / "power.json"
    result = _cli("conformal-power", "--input", source, "--alpha", "0.035", "--out", out)
    assert result == json.loads(out.read_text()) == _cli("conformal-power", "--demo")
    assert result["n_groups"] == 35 and result["recommended_min_groups"] == 442
    zero = _cli("conformal-power", "--n-groups", 0, "--alpha", 0.035, "--target-rel-se", 0.5)
    assert zero["tau"] is None and zero["recommended_min_groups"] == 114


def test_companion_cli_replays_menu_and_flat_selections(tmp_path):
    for i, row in enumerate((
        {"menu": [{"id": "a", "cost": 9}, {"id": "b", "cost": 2}], "chosen_id": "b", "rule_pick": "a"},
        {"candidate_losses": [9, 2], "selected_index": 1, "baseline_pick": 0},
    )):
        path = _write_rows(tmp_path / f"trial {i}.jsonl", [dict(row, group_id="g1")])
        out = tmp_path / "adapted.json"
        report = _cli("advise", "generalize", "--input", path, "--out", out)
        command = shlex.split(report["companion_cli_command"])
        assert command == ["python3", "-m", "workshop", "posttrain", "diagnose", str(path)]
        assert json.loads(out.read_text())["companion_cli_command"] == report["companion_cli_command"]
        assert report["normalized_preview"][0]["selected_loss"] == 2
        assert report["group_leakage"]["sample_too_small_for_group_audit"]
        diagnosis = _cli(*command[3:])
        assert diagnosis["baseline_loss"] == 9 and diagnosis["selected_loss"] == 2


def test_mix_stratifies_training_only_and_bounds_repeat_counts():
    data = build_demo_dilution_dataset()
    data.append({"split": "test", "group_id": "reserved", "prompt": "outside training"})
    plan = diagnose_and_balance_sft_mix(data, total_samples=100)
    assert plan.diagnosis == "TIER0_GRADIENT_DILUTION" and plan.natural_tier0_solve_rate == 0.95
    assert plan.group_split_pure and plan.excluded_non_training_rows == 1
    assert plan.prompt_audit.record_count == 200
    assert plan.balanced_counts == {
        "tier0_easy_anchors": 20, "verifier_failure_repairs": 35,
        "multi_step_decompositions": 25, "unsolvable_abstain_cases": 20,
    }
    assert plan.balanced_counts == Counter(r["stratum"] for r in plan.balanced_records)
    repeats = Counter(r["case_id"] for r in plan.balanced_records)
    for row in plan.balanced_records:
        assert row["split"] == "train"
        assert repeats[row["case_id"]] <= math.ceil(plan.upsample_factor_by_stratum[row["stratum"]])
    assert "stratum" not in data[0]
    assert "balanced_records" not in plan.summary_dict()
    assert plan.to_dict() == diagnose_and_balance_sft_mix(data, total_samples=100).to_dict()
    assert plan.balanced_records != diagnose_and_balance_sft_mix(data, total_samples=100, seed=99).balanced_records
    assert diagnose_and_balance_sft_mix(data, tier0_dilution_threshold=0.95).diagnosis == "BALANCED_NATURAL_DISTRIBUTION"


def test_mix_split_leakage_and_invalid_configuration_fail_before_export():
    rows = build_demo_dilution_dataset()
    with pytest.raises(ValueError, match="leakage"):
        diagnose_and_balance_sft_mix([*rows, dict(rows[0], split="validation")])
    with pytest.raises(ValueError, match="group_id"):
        diagnose_and_balance_sft_mix([*rows, {"tier0_pass": True}])
    with pytest.raises(ValueError, match="training row"):
        diagnose_and_balance_sft_mix([dict(rows[0], split="holdout")])
    for options in ({"total_samples": 0}, {"total_samples": True}, {"tier0_dilution_threshold": math.nan},
                    {"target_weights": {"unknown": 1}}, {"target_weights": {"tier0_easy_anchors": -5}}):
        with pytest.raises(ValueError):
            diagnose_and_balance_sft_mix(rows, **options)


def test_mix_explicit_tags_missing_strata_and_inferred_steps():
    rows = [{"category": "easy"}, {"bucket": "verifier_failure_repairs"}, {"stratum": "repair"}]
    plan = diagnose_and_balance_sft_mix(rows, total_samples=11)
    assert plan.balanced_counts["tier0_easy_anchors"] == 4
    assert plan.balanced_counts["verifier_failure_repairs"] == 7
    assert len(plan.warnings) == 2 and any("unsolvable_abstain_cases" in w for w in plan.warnings)
    assert plan.group_split_pure is None and plan.prompt_audit is None
    inferred = [{"tier0_pass": True}, {"verifier_failed": True}, {"num_steps": 3},
                {"steps": ["split", "route"]}, {"is_multi_step": True}, {"decomposition": ["a", "b"]},
                {"unsolvable": True, "verifier_failed": True, "steps": 3}]
    custom = diagnose_and_balance_sft_mix(inferred, target_weights={"multi_step_decompositions": 1}, total_samples=4)
    assert custom.natural_counts == {
        "tier0_easy_anchors": 1, "verifier_failure_repairs": 1,
        "multi_step_decompositions": 4, "unsolvable_abstain_cases": 1,
    }
    assert all(row["stratum"] == "multi_step_decompositions" for row in custom.balanced_records)


@pytest.mark.parametrize("target", ["best 3", "best <key>", "pick 2", "candidate_4", "option B", "4", "B", "plan_a"])
def test_format_audit_requires_a_closed_menu_and_counts_precision(target):
    text = "Weights -0.48271, 0.121, .67302 and 1.2"
    report = audit_prompt_representation([{"input_text": text, "completion": target, "candidates": [{"id": "plan_a"}]}])
    assert report.float_token_friction_rate == report.closed_menu_argmax_rate == 1
    assert report.mean_floats_per_prompt == 4 and report.high_precision_float_rate == 0.75
    assert set(report.flags) == {"BPE_CONTINUOUS_FLOAT_FRICTION", "CLOSED_MENU_FREE_TEXT_ARGMAX"}
    assert set(report.prescribed_alternatives) == {
        "per_candidate_logprob_scoring", "tabular_or_margin_specialist_scoring_for_closed_menus",
        "restrict_sequence_generation_to_open_ended_multi_step_repair_operators",
    }
    assert not audit_prompt_representation([{"prompt": "Estimate 1.2", "label": target}]).flags


def test_format_audit_chat_and_low_precision_density():
    row = {"messages": [{"role": "user", "content": "0.1 " * 6}, {"role": "assistant", "content": "best 2"}],
           "candidate_losses": [1, 2, 3]}
    report = audit_prompt_representation([row])
    assert report.closed_menu_argmax_rate == report.float_token_friction_rate == 1
    assert report.high_precision_float_rate == 0


def test_mix_cli_exports_match_natural_prompt_audit(tmp_path):
    out = tmp_path / "reports"
    rows = build_demo_dilution_dataset()
    source = _write_rows(tmp_path / "training.jsonl", rows)
    report = _cli("posttrain", "balance-mix", source, "--out-dir", out, "--total-samples", 73, "--seed", 23)
    assert report == json.loads((out / "mix_summary.json").read_text())
    exported = [json.loads(line) for line in (out / "balanced_sft_mix.jsonl").read_text().splitlines()]
    assert exported == list(diagnose_and_balance_sft_mix(rows, total_samples=73, seed=23).balanced_records)
    assert len(exported) == 73
    audit = _cli("posttrain", "numeric-format-audit", "--demo", "--out", out / "format.json")
    assert report["prompt_audit"] == audit == json.loads((out / "format.json").read_text())
    assert _cli("posttrain", "balance-mix", "--demo", "--dilution-threshold", 1)["diagnosis"] == (
        "BALANCED_NATURAL_DISTRIBUTION"
    )


def test_alignment_all_eight_cells_overlaps_and_witness_limits():
    rows = [
        {"case_id": f"q{i}", "group_id": i // 2, "fast_guard": f, "simulator_oracle": s,
         "physical_reality_guard": p}
        for i, (f, s, p) in enumerate(product((0, 1), repeat=3))
    ]
    audit = audit_verifier_alignment(rows, max_witnesses=1)
    assert audit.truth_table == {f"{i:03b}": 1 for i in range(8)}
    assert audit.row_count == 8 and audit.group_count == 4
    assert list(audit.pass_rates.values()) == [0.5] * 3
    assert list(audit.pairwise_agreement_rates.values()) == [0.5] * 3
    assert {name: b["count"] for name, b in audit.buckets.items()} == {
        "sim_init_quirk_only": 1, "sim_blind_physical_hazard": 2,
        "fast_guard_false_pass": 2, "fast_guard_over_conservative": 2,
    }
    leak = audit.buckets["fast_guard_false_pass"]
    assert leak["group_count"] == 2 and leak["sample_case_ids"] == ["q4"]
    assert audit.verdict == "CRITICAL_PHYSICAL_BLINDSPOT"
    assert audit.benchmark_parity_gate == "sim_compat_guard"
    assert audit.production_gate == "physical_reality_guard"
    assert audit_verifier_alignment([rows[4], rows[5]]).verdict == "FAST_GUARD_LEAK"
    assert audit_verifier_alignment([rows[5]]).verdict == "ISOLATE_SIM_COMPAT_GUARD"
    assert audit_verifier_alignment([rows[0], rows[7]]).verdict == "ALIGNED"
    for bad in ({"fast_guard": 2}, {"simulator_oracle": "no"}, {"physical_reality_guard": None},
                {"group_id": ""}, {"case_id": None}):
        with pytest.raises(ValueError):
            audit_verifier_alignment([dict(rows[0], **bad)])


def test_alignment_cli_preserves_reason_tags(tmp_path):
    rows = build_demo_verifier_alignment_records()
    source = _write_rows(tmp_path / "plans.jsonl", rows)
    out = tmp_path / "audit.json"
    report = _cli("advise", "verifier-gap", "--input", source, "--out", out)
    assert report == json.loads(out.read_text()) == _cli("advise", "verifier-gap", "--demo")
    assert report["buckets"]["sim_init_quirk_only"]["witnesses"][0]["sim_init_quirk"] is True


def test_public_exports_resolve_to_the_same_implementations():
    for name in (
        "AbstainSinkCalibrator", "AbstainSinkEvalReport", "AbstainSinkPrediction", "EnvelopeVetoCertificate",
        "NecessaryEnvelopeVeto", "build_demo_abstain_sink_dataset", "ConformalPowerAudit", "conformal_group_power_audit",
        "LexicographicGateReport", "SafetyFloorAudit", "UtilityBootstrapAudit", "evaluate_lexicographic_utility_gate",
        "build_demo_utility_gate_records", "VerifierAlignmentReport", "audit_verifier_alignment",
        "build_demo_verifier_alignment_records", "project_rollout_records",
        "BalancedMixReport", "PromptRepresentationAudit", "audit_prompt_representation",
        "diagnose_and_balance_sft_mix", "build_demo_dilution_dataset",
    ):
        for package in (specialist_workshop.advisor, specialist_workshop):
            assert name in package.__all__
            assert getattr(package, name) is getattr(workshop, name)
    assert workshop.posttrain_foundry.diagnose_and_balance_sft_mix is diagnose_and_balance_sft_mix


def test_nine_tool_stdio_self_test_and_new_calls(tmp_path):
    receipt = _cli("mcp", "--self-test")
    assert receipt["passed"] and receipt["response_frame_count"] == 12
    assert tuple(receipt["tools"]) == ALL_MCP_TOOL_NAMES and len(set(receipt["tools"])) == 9
    calibration, evaluation = build_demo_abstain_sink_dataset()
    path = _write_rows(tmp_path / "utility.jsonl", build_demo_utility_gate_records())
    calls = [
        ("workshop_utility_gate", {"records_path": str(path), "max_regret": 0}),
        ("workshop_conformal_power_and_abstain", {"n_groups": 35, "alpha": 0.035}),
        ("workshop_conformal_power_and_abstain", {"calibration_records": calibration, "eval_records": calibration[:1]}),
        ("workshop_conformal_power_and_abstain", {"calibration_records": calibration, "eval_records": evaluation}),
        ("workshop_balance_sft_mix", {"records": build_demo_dilution_dataset(), "total_samples": 51}),
        ("workshop_verifier_gap", {"records": build_demo_verifier_alignment_records()}),
    ]
    requests = [
        {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": args}}
        for i, (name, args) in enumerate(calls)
    ]
    proc = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "workshop", "mcp"], text=True, capture_output=True,
        input="".join(json.dumps(req) + "\n" for req in requests), check=True, timeout=30,
        cwd=Path(__file__).resolve().parents[1],
    )
    replies = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [r["id"] for r in replies] == list(range(len(calls)))
    assert [r["result"]["isError"] for r in replies] == [False, False, True, False, False, False]
    results = [r["result"]["structuredContent"] for r in replies]
    assert results[0]["reasons"] == ["MAX_REGRET_EXCEEDED"]
    assert results[1]["order_statistic_k"] == 1
    assert "disjoint" in results[2]["message"]
    assert results[3]["unsolvable_recall"] > 0.9
    assert results[4]["total_samples"] == 51 and "balanced_records" not in results[4]
    assert results[5]["production_gate"] == "physical_reality_guard"


def test_group_identifiers_cannot_inflate_support():
    rows = build_demo_utility_gate_records()[:2]
    rows[0]["group_id"], rows[1]["group_id"] = 1, " 1 "
    report = evaluate_lexicographic_utility_gate(rows)
    assert report.group_count == 1 and report.verdict == "KEEP_TIER0"
    menus = [{"group_id": "group" + " " * i, "scores": [0.8, 0.2], "solvable": True} for i in range(20)]
    model = AbstainSinkCalibrator().fit(menus)
    assert model.power_audit.n_groups == 1 and not model.predict([0.5, 0.5]).abstain


@pytest.mark.parametrize("factor", [1, 10, 1000])
def test_regret_boundary_independent_of_cost_units(factor):
    cost = 1.1 * factor
    rows = [dict(group_id=key, candidate_verified=True, solvable=True, candidate_cost=cost,
                 tier0_cost=2 * factor, cheapest_valid_cost=factor) for key in ("a", "b")]
    report = evaluate_lexicographic_utility_gate(rows, max_regret=0.1)
    assert report.utility.multiplicative_regret.mean == 0.1
    assert report.verdict == "PROMOTE_UTILITY_WIN"
    tiers = [dict(_utility_bakeoff_row(key, (2 * factor, cost, 3 * factor, 4 * factor)), oracle_cost=factor)
             for key in ("a", "b")]
    result = _run_utility_bakeoff(tiers, "--cost-col", "cost", "--max-regret", "0.1")
    assert result["occam_winner"] == "tier1" and result["tiers"]["tier1"]["group_pooled_mean_regret"] == 0.1


def test_ambiguous_menu_evidence_does_not_relabel_a_pick():
    row = {"menu": [{"id": "bad", "cost": 9, "valid": False}, {"id": "good", "cost": 3, "valid": True}],
           "selected_id": "bad"}
    with pytest.raises(ValueError, match="conflicting candidate IDs"):
        project_rollout_records([dict(row, candidate_ids=["good", "bad"])])
    with pytest.raises(ValueError, match="selected_loss"):
        project_rollout_records([dict(row, selected_loss=3)])
    resolved, = project_rollout_records([{"menu": row["menu"], "selected_loss": 3}])
    assert resolved["selected_candidate_id"] == "good"
    ambiguous, = project_rollout_records([{"candidate_losses": [1, 1], "selected_loss": 1}])
    assert "selected_index" not in ambiguous


def test_companion_replays_schema_hints_and_custom_sequences(tmp_path):
    rows = [{"batch_name": "same", "ref": 7, "route_prices": [8, 3, 4], "selected_index": 1} for _ in range(3)]
    path = tmp_path / "intake.json"
    path.write_text(json.dumps({"records": rows, "group_hint": "batch_name", "baseline_field": "ref"}))
    intake = _cli("advise", "generalize", "--input", path)
    replay = _cli(*shlex.split(intake["companion_cli_command"])[3:])
    assert replay["group_count"] == 1 and replay["baseline_loss"] == 7
    path = _write_rows(tmp_path / "cases.jsonl", rows)
    intake = _cli("advise", "generalize", "--group-hint", "batch_name", "--input", path)
    replay = _cli(*shlex.split(intake["companion_cli_command"])[3:])
    assert replay["group_count"] == 1 and replay["selected_loss"] == 3


@pytest.mark.parametrize("envelope", [False, True])
def test_mcp_and_cli_agree_on_single_json_menu(tmp_path, envelope):
    row = {"group_id": "batch", "candidates": [{"id": "p", "loss": 0.2}, {"id": "q", "loss": 0.8}],
           "picked_id": "q", "rule_pick": "p"}
    path = tmp_path / "menu.json"
    path.write_text(json.dumps({"records": [row]} if envelope else row))
    summary = _cli("advise", "generalize", "--input", path)
    result = workshop.WorkshopMCPServer().dispatch_tool("workshop_generalize_problem", {"records_path": str(path)})
    assert result["normalized_preview"] == summary["normalized_preview"]
    assert result["normalized_preview"][0]["selected_loss"] == 0.8
