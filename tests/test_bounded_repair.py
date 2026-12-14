"""Tests for closed-loop bounded repair isolation, diagnostic-masked audit, and frozen coverage."""

from __future__ import annotations

import json
from typing import Any

import pytest

from experiments.bounded_repair import run as run_bounded_repair_experiment
from workshop.apply_repair_ledger import ExecutionFidelityClassifier, audit_vacuous_pass
from workshop.bounded_repair import ProbeVerdict, isolate_and_verify_obligations
from workshop.suggester import conjunctive_unit_coverage


def _assert_partition_invariant(
    report: dict[str, Any],
    frozen_obligations: tuple[str, ...],
) -> None:
    committed = report["committed_clean"]
    quarantined = report["quarantined_manual"]
    unresolved = report["unresolved"]

    assert len(committed) + len(quarantined) + len(unresolved) == len(frozen_obligations)
    assert set(committed).isdisjoint(quarantined)
    assert set(committed).isdisjoint(unresolved)
    assert set(quarantined).isdisjoint(unresolved)
    assert set(committed) | set(quarantined) | set(unresolved) == set(frozen_obligations)
    assert report["total_obligations"] == len(frozen_obligations)
    assert report["manual_work_charged"] == len(quarantined) + len(unresolved)
    assert report["verified_completion_rate"] == pytest.approx(
        len(committed) / len(frozen_obligations)
    )
    assert report["whole_request_clean"] is (len(committed) == len(frozen_obligations))
    json.dumps(report)


def test_probe_verdict_clean_pass_and_validation() -> None:
    ok = ProbeVerdict(passed=True)
    assert ok.clean_pass is True
    assert ok.diagnostics == ()

    masked_diag = ProbeVerdict(passed=True, diagnostics=["ERR_SCHEMA_DRIFT"])
    assert masked_diag.diagnostics == ("ERR_SCHEMA_DRIFT",)
    assert masked_diag.clean_pass is False

    zero_effect = ProbeVerdict(passed=True, has_effect=False)
    assert zero_effect.clean_pass is False

    timed_out = ProbeVerdict(passed=True, timed_out=True)
    assert timed_out.clean_pass is False

    failed = ProbeVerdict(passed=False)
    assert failed.clean_pass is False

    indeterminate = ProbeVerdict(passed=None)
    assert indeterminate.clean_pass is False

    with pytest.raises(ValueError):
        ProbeVerdict(passed=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ProbeVerdict(passed=True, diagnostics="ERR_RAW_STRING")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ProbeVerdict(passed=True, diagnostics=("   ",))
    with pytest.raises(ValueError):
        ProbeVerdict(passed=True, has_effect=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ProbeVerdict(passed=True, timed_out="no")  # type: ignore[arg-type]


def test_whole_batch_clean_fast_path() -> None:
    obligations = ("ob_01", "ob_02", "ob_03", "ob_04")
    calls: list[tuple[str, ...]] = []
    resets = 0

    def reset_fn() -> None:
        nonlocal resets
        resets += 1

    def probe_fn(subset: tuple[str, ...]) -> ProbeVerdict:
        calls.append(subset)
        return ProbeVerdict(passed=True)

    report = isolate_and_verify_obligations(
        obligations,
        probe_fn,
        reset_snapshot=reset_fn,
        max_probes=16,
    )
    _assert_partition_invariant(report, obligations)
    assert calls == [obligations]
    assert resets == 1
    assert report["probes_used"] == 1
    assert report["resets_used"] == 1
    assert report["whole_request_clean"] is True
    assert report["committed_clean"] == list(obligations)
    assert report["quarantined_manual"] == []
    assert report["unresolved"] == []

    report_no_reset = isolate_and_verify_obligations(obligations, probe_fn)
    assert report_no_reset["probes_used"] == 1
    assert report_no_reset["resets_used"] == 0


def test_16_obligation_masked_singleton_and_non_monotone_conflict() -> None:
    obligations = tuple(f"ob_{i:02d}" for i in range(1, 17))
    state = {"dirty": False}

    def reset_fn() -> None:
        state["dirty"] = False

    def probe_fn(subset: tuple[str, ...]) -> ProbeVerdict:
        assert state["dirty"] is False, "run_probe invoked without preceding reset_snapshot"
        state["dirty"] = True

        diags: list[str] = []
        passed = True
        if "ob_03" in subset and "ob_12" in subset:
            passed = False
            diags.append("ERR_CONFLICT:ob_03+ob_12")
        if "ob_05" in subset:
            diags.append("ERR_MASKED_DIAGNOSTIC:ob_05")
        return ProbeVerdict(passed=passed, diagnostics=diags, has_effect=passed)

    report = isolate_and_verify_obligations(
        obligations,
        probe_fn,
        reset_snapshot=reset_fn,
        max_probes=32,
    )
    _assert_partition_invariant(report, obligations)
    assert report["singleton_poisons"] == ["ob_05"]
    assert report["conflict_pairs"] == [["ob_03", "ob_12"]]
    assert report["quarantined_manual"] == ["ob_05", "ob_12"]
    assert report["unresolved"] == []
    assert len(report["committed_clean"]) == 14
    assert "ob_03" in report["committed_clean"]
    assert "ob_05" not in report["committed_clean"]
    assert "ob_12" not in report["committed_clean"]
    assert report["diagnostic_masked_failures"] >= 1
    assert report["verified_completion_rate"] == pytest.approx(14 / 16)
    assert report["manual_work_charged"] == 2
    assert report["whole_request_clean"] is False
    assert report["resets_used"] == report["probes_used"]


def test_multiple_non_monotone_conflicts_and_boundary_indices() -> None:
    obligations = ("a0", "a1", "a2", "a3", "b0", "b1", "b2", "b3")
    conflicts = {("a3", "b0"), ("a0", "b3")}
    verified_clean_tuples: set[tuple[str, ...]] = set()

    def probe_fn(subset: tuple[str, ...]) -> ProbeVerdict:
        for left_id, right_id in conflicts:
            if left_id in subset and right_id in subset:
                return ProbeVerdict(passed=False, diagnostics=(f"CONFLICT:{left_id}:{right_id}",))
        verified_clean_tuples.add(subset)
        return ProbeVerdict(passed=True)

    report = isolate_and_verify_obligations(obligations, probe_fn, max_probes=32)
    _assert_partition_invariant(report, obligations)
    assert report["conflict_pairs"] == [["a3", "b0"], ["a0", "b3"]]
    assert report["quarantined_manual"] == ["b0", "b3"]
    assert report["committed_clean"] == ["a0", "a1", "a2", "a3", "b1", "b2"]
    assert tuple(report["committed_clean"]) in verified_clean_tuples

    # Minimal 2-item conflicting pair
    pair_obs = ("x_primary", "x_duplicate")
    pair_report = isolate_and_verify_obligations(
        pair_obs,
        lambda sub: ProbeVerdict(passed=len(sub) < 2),
        max_probes=8,
    )
    _assert_partition_invariant(pair_report, pair_obs)
    assert pair_report["committed_clean"] == ["x_primary"]
    assert pair_report["quarantined_manual"] == ["x_duplicate"]
    assert pair_report["conflict_pairs"] == [["x_primary", "x_duplicate"]]


def test_zero_effect_masked_pass_and_timeout_circuit_breaker() -> None:
    obligations = ("ob_1", "ob_2", "ob_3", "ob_4")

    # Zero-effect pass on ob_2 is treated as masked failure and isolated
    rep_zero = isolate_and_verify_obligations(
        obligations,
        lambda sub: ProbeVerdict(passed=True, has_effect=("ob_2" not in sub)),
        max_probes=16,
    )
    _assert_partition_invariant(rep_zero, obligations)
    assert rep_zero["diagnostic_masked_failures"] >= 1
    assert rep_zero["singleton_poisons"] == ["ob_2"]
    assert rep_zero["committed_clean"] == ["ob_1", "ob_3", "ob_4"]

    # Timeout trips circuit breaker immediately and stops all subsequent probes
    call_count = 0

    def timeout_on_second_probe(subset: tuple[str, ...]) -> ProbeVerdict:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return ProbeVerdict(passed=False)
        return ProbeVerdict(passed=False, timed_out=True)

    rep_timeout = isolate_and_verify_obligations(
        obligations,
        timeout_on_second_probe,
        max_probes=16,
    )
    _assert_partition_invariant(rep_timeout, obligations)
    assert call_count == 2
    assert rep_timeout["probes_used"] == 2
    assert rep_timeout["circuit_broken"] is True
    assert rep_timeout["committed_clean"] == []
    assert rep_timeout["quarantined_manual"] == []
    assert rep_timeout["unresolved"] == list(obligations)


def test_probe_budget_exhaustion_never_commits_unverified_subset() -> None:
    obligations = tuple(f"m_{i}" for i in range(8))

    for budget in range(1, 14):
        clean_seen: set[tuple[str, ...]] = set()

        def probe_fn(subset: tuple[str, ...]) -> ProbeVerdict:
            if "m_2" in subset or ("m_1" in subset and "m_6" in subset):
                return ProbeVerdict(passed=False)
            clean_seen.add(subset)
            return ProbeVerdict(passed=True)

        rep = isolate_and_verify_obligations(obligations, probe_fn, max_probes=budget)
        _assert_partition_invariant(rep, obligations)
        assert rep["probes_used"] <= budget
        if rep["committed_clean"]:
            assert tuple(rep["committed_clean"]) in clean_seen


def test_flaky_repeats_and_indeterminate_verdicts() -> None:
    obligations = ("det_a", "flaky_b", "det_c", "indet_d")
    attempt_counts: dict[tuple[str, ...], int] = {}

    def probe_fn(subset: tuple[str, ...]) -> ProbeVerdict:
        attempt_counts[subset] = attempt_counts.get(subset, 0) + 1
        if "indet_d" in subset:
            return ProbeVerdict(passed=None)
        if "flaky_b" in subset:
            # Alternates True and False across repeat cycles
            is_odd = (attempt_counts[subset] % 2) == 1
            return ProbeVerdict(passed=is_odd)
        return ProbeVerdict(passed=True)

    report = isolate_and_verify_obligations(
        obligations,
        probe_fn,
        max_probes=40,
        repeats=2,
    )
    _assert_partition_invariant(report, obligations)
    assert report["flaky_detected"] is True
    assert report["committed_clean"] == ["det_a", "det_c"]
    assert report["quarantined_manual"] == []
    assert report["singleton_poisons"] == []
    assert report["unresolved"] == ["flaky_b", "indet_d"]


def test_isolate_and_verify_input_validation() -> None:
    valid_probe = lambda sub: ProbeVerdict(passed=True)
    with pytest.raises(ValueError):
        isolate_and_verify_obligations("ob_01", valid_probe)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        isolate_and_verify_obligations([], valid_probe)
    with pytest.raises(ValueError):
        isolate_and_verify_obligations(["ob_1", "ob_1"], valid_probe)
    with pytest.raises(ValueError):
        isolate_and_verify_obligations(["ob_1", ""], valid_probe)
    with pytest.raises(ValueError):
        isolate_and_verify_obligations(["ob_1"], "not_callable")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        isolate_and_verify_obligations(["ob_1"], valid_probe, reset_snapshot="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        isolate_and_verify_obligations(["ob_1"], valid_probe, max_probes=0)
    with pytest.raises(ValueError):
        isolate_and_verify_obligations(["ob_1"], valid_probe, max_probes=True)
    with pytest.raises(ValueError):
        isolate_and_verify_obligations(["ob_1"], valid_probe, repeats=0)
    with pytest.raises(ValueError):
        isolate_and_verify_obligations(["ob_1"], lambda sub: {"passed": True})  # type: ignore[return-value]


def test_apply_repair_ledger_diagnostic_masking_and_missing_evidence() -> None:
    # 1. audit_vacuous_pass catches diagnostic_errors and error_diagnostics on passed=True
    masked_1 = audit_vacuous_pass(
        {
            "passed": True,
            "effect_coverage": 1.0,
            "operations_emitted": 2,
            "diagnostic_errors": ["ERR_CONSTRAINT_VIOLATION"],
        }
    )
    assert masked_1["passed"] is False
    assert masked_1["vacuous_pass"] is True
    assert masked_1["code"] == "DIAGNOSTIC_MASKED_FAILURE"
    assert masked_1["vacuous_reasons"] == ["diagnostic_errors present on passed status"]

    masked_2 = audit_vacuous_pass(
        {
            "passed": True,
            "effect_coverage": 1.0,
            "error_diagnostics": "ERR_PARTIAL_ROLLBACK",
        }
    )
    assert masked_2["passed"] is False
    assert masked_2["vacuous_pass"] is True
    assert masked_2["code"] == "DIAGNOSTIC_MASKED_FAILURE"

    # Combined zero-effect + diagnostic_errors preserves VACUOUS_PASS_ZERO_EFFECT code
    both = audit_vacuous_pass(
        {
            "passed": True,
            "effect_coverage": 0.0,
            "diagnostic_errors": ["ERR_CONSTRAINT_VIOLATION"],
        }
    )
    assert both["passed"] is False
    assert both["vacuous_pass"] is True
    assert both["code"] == "VACUOUS_PASS_ZERO_EFFECT"
    assert "diagnostic_errors present on passed status" in both["vacuous_reasons"]

    # Empty diagnostic list remains clean pass
    clean = audit_vacuous_pass(
        {
            "passed": True,
            "effect_coverage": 1.0,
            "diagnostic_errors": [],
            "error_diagnostics": "",
        }
    )
    assert clean["passed"] is True
    assert clean["vacuous_pass"] is False

    # 2. ExecutionFidelityClassifier refuses to fabricate CLEAN_VERIFIED_MATCH or MODEL_RANKING_MISS
    clf = ExecutionFidelityClassifier()

    missing_ev = clf.classify_episode(
        {
            "case_id": "ep-missing-1",
            "group_id": "grp-1",
            "stage": "dispatch",
            "pre_stage_remaining_work": 5.0,
            "planned_choice": "PLAN_A",
            "applied_choice": "PLAN_A",
        }
    )
    assert missing_ev == {
        "case_id": "ep-missing-1",
        "group_id": "grp-1",
        "stage": "dispatch",
        "category": "MISSING_VERIFICATION_EVIDENCE",
        "train_eligible": False,
        "label_excluded": True,
        "defect_signature": None,
        "reason": "no verification outcome or verified target supplied",
    }

    missing_empty_dict = clf.classify_episode(
        {
            "case_id": "ep-missing-2",
            "group_id": "grp-1",
            "stage": "dispatch",
            "pre_stage_remaining_work": 5.0,
            "planned_choice": "PLAN_A",
            "applied_choice": "PLAN_A",
            "verification_result": {},
        }
    )
    assert missing_empty_dict["category"] == "MISSING_VERIFICATION_EVIDENCE"
    assert missing_empty_dict["train_eligible"] is False
    assert missing_empty_dict["label_excluded"] is True

    # Failed verification without verified_target mismatch and without alternative_succeeded=True
    unresolved_no_alt = clf.classify_episode(
        {
            "case_id": "ep-unres",
            "group_id": "grp-2",
            "stage": "dispatch",
            "pre_stage_remaining_work": 5.0,
            "planned_choice": "PLAN_A",
            "applied_choice": "PLAN_A",
            "verification_result": {
                "passed": False,
                "effect_coverage": 0.75,
                "operations_emitted": 1,
            },
        }
    )
    assert unresolved_no_alt["category"] == "UNRESOLVED_VERIFICATION_FAILURE"
    assert unresolved_no_alt["train_eligible"] is False
    assert unresolved_no_alt["label_excluded"] is True

    # Diagnostic-masked pass classified as VACUOUS_VERIFIER_DEFECT
    diag_ep = clf.classify_episode(
        {
            "case_id": "ep-diag",
            "group_id": "grp-3",
            "stage": "dispatch",
            "pre_stage_remaining_work": 5.0,
            "planned_choice": "PLAN_A",
            "applied_choice": "PLAN_A",
            "verification_result": {
                "passed": True,
                "effect_coverage": 1.0,
                "operations_emitted": 2,
                "diagnostic_errors": ["ERR_SILENT_REJECT"],
            },
        }
    )
    assert diag_ep["category"] == "VACUOUS_VERIFIER_DEFECT"
    assert diag_ep["code"] == "DIAGNOSTIC_MASKED_FAILURE"
    assert diag_ep["train_eligible"] is False
    assert diag_ep["label_excluded"] is True

    # Recursive empty nested diagnostic containers stay clean, while numeric counts trigger failure
    nested_clean = audit_vacuous_pass(
        {"passed": True, "effect_coverage": 1.0, "diagnostic_errors": {"errors": [], "count": 0, "flag": False}}
    )
    assert nested_clean["passed"] is True
    assert nested_clean["vacuous_pass"] is False
    numeric_err = audit_vacuous_pass({"passed": True, "effect_coverage": 1.0, "diagnostic_errors": 2})
    assert numeric_err["passed"] is False
    assert numeric_err["code"] == "DIAGNOSTIC_MASKED_FAILURE"

    # Empty verification_result={} with top-level counters or verification_passed=None stays untrainable
    for raw_ep in (
        {"case_id": "ep-empty-vr", "planned_choice": "A", "applied_choice": "A", "verification_result": {}, "operations_emitted": 0, "effect_coverage": 0.0},
        {"case_id": "ep-counters-only", "planned_choice": "A", "applied_choice": "A", "operations_emitted": 2},
        {"case_id": "ep-none-vp", "planned_choice": "A", "applied_choice": "A", "verification_passed": None, "operations_emitted": 2},
    ):
        res_ep = clf.classify_episode(raw_ep)
        assert res_ep["category"] == "MISSING_VERIFICATION_EVIDENCE"
        assert res_ep["train_eligible"] is False

    # Deterministic None verdict is unknown without false flaky_detected, and 3-way conflicts do not fabricate 2-way pairs
    det_none = isolate_and_verify_obligations(["indet"], lambda _s: ProbeVerdict(passed=None), max_probes=4, repeats=2)
    assert det_none["flaky_detected"] is False
    assert det_none["unresolved"] == ["indet"]
    three_way = isolate_and_verify_obligations(("a0", "a1", "b0"), lambda sub: ProbeVerdict(passed=len(sub) < 3))
    assert three_way["conflict_pairs"] == []
    assert three_way["committed_clean"] == ["a0", "a1"]
    assert three_way["quarantined_manual"] == ["b0"]

    # Empty generator and duplicate (unit_id, stage_id) handling in conjunctive_unit_coverage
    from workshop.suggester import conjunctive_unit_coverage

    assert conjunctive_unit_coverage(x for x in ())["total_units"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        conjunctive_unit_coverage(
            [{"unit_id": "u1", "stage_id": "s1", "covered": True}, {"unit_id": "u1", "stage_id": "s1", "covered": True}],
            expected_unit_stages={"u1": ["s1", "s2"]},
        )


def test_conjunctive_unit_coverage_expected_unit_stages_denominator_guard() -> None:
    partial_rows = [
        {"unit_id": "u0", "stage_id": "s1", "covered": True},
        {"unit_id": "u0", "stage_id": "s2", "covered": True},
        {"unit_id": "u1", "stage_id": "s1", "covered": True},
        # ("u1", "s2") and ("u2", "s1") were dropped after failing!
    ]

    # Without expected_unit_stages: legacy keys preserved identically
    legacy = conjunctive_unit_coverage(partial_rows)
    assert "omitted_obligations" not in legacy
    assert legacy["unit_coverage_rate"] == pytest.approx(1.0)

    # With Mapping expected_unit_stages: omitted rows injected as uncovered OMITTED_OBLIGATION
    expected_map = {
        "u0": ["s1", "s2"],
        "u1": ["s1", "s2"],
        "u2": ["s1"],
    }
    guarded_map = conjunctive_unit_coverage(partial_rows, expected_unit_stages=expected_map)
    assert guarded_map["total_units"] == 3
    assert guarded_map["covered_units"] == 1
    assert guarded_map["total_stages"] == 5
    assert guarded_map["covered_stages"] == 3
    assert guarded_map["omitted_obligations"] == 2
    assert guarded_map["stage_coverage_rate"] == pytest.approx(3 / 5)
    assert guarded_map["unit_coverage_rate"] == pytest.approx(1 / 3)
    assert guarded_map["blocking_reasons"] == [
        {
            "missing_asset": "OMITTED_OBLIGATION",
            "units_unlocked": 2,
            "stages_unlocked": 2,
            "unit_ids_unlocked": ["u1", "u2"],
        }
    ]

    # With Sequence[(unit_id, stage_id)] expected_unit_stages: identical result
    expected_seq = [("u0", "s1"), ("u0", "s2"), ("u1", "s1"), ("u1", "s2"), ("u2", "s1")]
    guarded_seq = conjunctive_unit_coverage(partial_rows, expected_unit_stages=expected_seq)
    assert guarded_seq == guarded_map

    # Dropping ALL rows cannot produce 1.0 when expected_unit_stages is non-empty
    all_dropped = conjunctive_unit_coverage([], expected_unit_stages={"u1": ["s1", "s2"]})
    assert all_dropped["total_units"] == 1
    assert all_dropped["covered_units"] == 0
    assert all_dropped["total_stages"] == 2
    assert all_dropped["omitted_obligations"] == 2
    assert all_dropped["unit_coverage_rate"] == pytest.approx(0.0)
    assert all_dropped["stage_coverage_rate"] == pytest.approx(0.0)

    # Validation errors on bad expected_unit_stages
    with pytest.raises(ValueError):
        conjunctive_unit_coverage(partial_rows, expected_unit_stages={"": ["s1"]})
    with pytest.raises(ValueError):
        conjunctive_unit_coverage(partial_rows, expected_unit_stages={"u0": "s1"})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        conjunctive_unit_coverage(partial_rows, expected_unit_stages=[("u0", "")])


def test_bounded_repair_experiment_entrypoint() -> None:
    report = run_bounded_repair_experiment()
    iso = report["isolation"]
    assert iso["total_obligations"] == 16
    assert iso["singleton_poisons"] == ["ob_05"]
    assert iso["conflict_pairs"] == [["ob_03", "ob_12"]]
    assert iso["quarantined_manual"] == ["ob_05", "ob_12"]
    assert iso["unresolved"] == []
    assert len(iso["committed_clean"]) == 14
    assert iso["manual_work_charged"] == 2
    assert iso["verified_completion_rate"] == pytest.approx(14 / 16)
    json.dumps(report)
