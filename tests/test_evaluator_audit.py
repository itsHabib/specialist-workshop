"""Tests for reference-free check calibration and planted-defect evaluator audits."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json

import pytest

from workshop.evaluator_audit import (
    EvaluationReading,
    audit_planted_defects,
    calibrate_reference_checks,
)


def test_evaluation_reading_accepts_three_valued_verdicts_and_finite_scores():
    plain = EvaluationReading(passed=None)
    assert plain.passed is None and plain.score is None

    scored_int = EvaluationReading(passed=True, score=10**30)
    assert scored_int.passed is True and scored_int.score == 10**30

    scored_float = EvaluationReading(passed=False, score=-0.25)
    assert scored_float.passed is False and scored_float.score == -0.25

    with pytest.raises(FrozenInstanceError):
        plain.passed = True  # type: ignore[misc]


@pytest.mark.parametrize("bad_passed", [1, 0, "true", [], 1.0])
def test_evaluation_reading_rejects_non_bool_passed(bad_passed):
    with pytest.raises(ValueError, match="passed"):
        EvaluationReading(passed=bad_passed)


@pytest.mark.parametrize(
    "bad_score",
    [True, False, float("nan"), float("inf"), float("-inf"), "0.5", []],
)
def test_evaluation_reading_rejects_bool_or_nonfinite_score(bad_score):
    with pytest.raises(ValueError, match="score"):
        EvaluationReading(passed=True, score=bad_score)


def test_calibrate_reference_checks_three_valued_counts_and_ordering():
    cases = iter(
        [
            ("c1", {"enclosed": True, "ok": True, "noisy": False}),
            ("c2", {"enclosed": True, "ok": True, "noisy": True}),
            ("c3", {"enclosed": False, "ok": True, "noisy": False}),
            ("c4", {"enclosed": False, "ok": True, "noisy": False}),
        ]
    )
    checks = {
        "noisy_rule": lambda item: item["noisy"],
        "always_valid": lambda item: item["ok"],
        "enclosed_only": lambda item: item["ok"] if item["enclosed"] else None,
        "rare_scope": lambda item: None,
    }

    report = calibrate_reference_checks(
        cases,
        checks,
        max_false_alarm_rate=0.05,
        min_applicable=2,
    )
    assert report["cases"] == 4
    assert report["max_false_alarm_rate"] == 0.05
    assert report["min_applicable"] == 2
    assert list(report["by_check"]) == [
        "noisy_rule",
        "always_valid",
        "enclosed_only",
        "rare_scope",
    ]
    assert report["kept_checks"] == ["always_valid", "enclosed_only"]
    assert report["rejected_checks"] == ["noisy_rule", "rare_scope"]

    assert report["by_check"]["noisy_rule"] == {
        "applicable": 4,
        "inapplicable": 0,
        "passed": 1,
        "flagged": 3,
        "false_alarm_rate": 0.75,
        "kept": False,
        "reason": "excess_false_alarms",
    }
    assert report["by_check"]["enclosed_only"] == {
        "applicable": 2,
        "inapplicable": 2,
        "passed": 2,
        "flagged": 0,
        "false_alarm_rate": 0.0,
        "kept": True,
        "reason": "kept",
    }
    assert report["by_check"]["rare_scope"] == {
        "applicable": 0,
        "inapplicable": 4,
        "passed": 0,
        "flagged": 0,
        "false_alarm_rate": None,
        "kept": False,
        "reason": "insufficient_applicable",
    }
    assert json.loads(json.dumps(report)) == report


def test_calibrate_reference_checks_boundary_precision_and_precedence():
    cases = [(f"case-{idx}", idx) for idx in range(100)]
    # In binary floating point, 0.29 * 100 is 28.999999999999996; exact 29/100 must still pass.
    checks = {
        "at_limit": lambda idx: idx >= 29,
        "over_limit": lambda idx: idx >= 30,
        "under_min_but_all_false": lambda idx: False if idx < 3 else None,
    }
    report = calibrate_reference_checks(
        cases,
        checks,
        max_false_alarm_rate=0.29,
        min_applicable=5,
    )
    assert report["by_check"]["at_limit"]["kept"] is True
    assert report["by_check"]["at_limit"]["reason"] == "kept"
    assert report["by_check"]["over_limit"]["kept"] is False
    assert report["by_check"]["over_limit"]["reason"] == "excess_false_alarms"
    assert report["by_check"]["under_min_but_all_false"]["reason"] == "insufficient_applicable"


def test_calibrate_reference_checks_isolates_payload_mutations():
    shared = {"entries": ["a", "b"]}
    cases = [("c1", shared), ("c2", shared)]

    def destructive_first(payload):
        assert payload == {"entries": ["a", "b"]}
        payload["entries"].clear()
        return True

    def reader_second(payload):
        return payload == {"entries": ["a", "b"]}

    report = calibrate_reference_checks(
        cases,
        {"first": destructive_first, "second": reader_second},
    )
    assert shared == {"entries": ["a", "b"]}
    assert report["kept_checks"] == ["first", "second"]
    assert report["by_check"]["second"]["passed"] == 2


@pytest.mark.parametrize(
    "bad_cases",
    [
        [],
        "ab",
        {"c1": {}},
        [("c1",)],
        [("c1", {}, {})],
        [("", {})],
        [("   ", {})],
        [(123, {})],
        [("dup", {}), ("dup", {})],
    ],
)
def test_calibrate_reference_checks_rejects_bad_cases(bad_cases):
    with pytest.raises(ValueError):
        calibrate_reference_checks(bad_cases, {"ok": lambda _: True})


def test_calibrate_reference_checks_rejects_bad_checks_and_parameters():
    valid_cases = [("c1", {"x": 1})]
    for bad_checks in ({}, [], {"": lambda _: True}, {"  ": lambda _: True}, {1: lambda _: True}, {"x": 5}):
        with pytest.raises(ValueError):
            calibrate_reference_checks(valid_cases, bad_checks)  # type: ignore[arg-type]

    for bad_rate in (-0.01, 1.01, True, False, float("nan"), float("inf"), "0.02"):
        with pytest.raises(ValueError, match="max_false_alarm_rate"):
            calibrate_reference_checks(
                valid_cases,
                {"ok": lambda _: True},
                max_false_alarm_rate=bad_rate,  # type: ignore[arg-type]
            )

    for bad_min in (0, -2, True, False, 1.5, "1"):
        with pytest.raises(ValueError, match="min_applicable"):
            calibrate_reference_checks(
                valid_cases,
                {"ok": lambda _: True},
                min_applicable=bad_min,  # type: ignore[arg-type]
            )

    for bad_return in (1, 0, "True", []):
        with pytest.raises(ValueError, match="must return True, False, or None"):
            calibrate_reference_checks(valid_cases, {"bad": lambda _: bad_return})


def test_audit_planted_defects_classifies_all_five_disjoint_buckets():
    # Six cases spanning baseline True, False, and None verdicts.
    cases = [
        ("pass_a", {"kind": "normal"}, {"mode": "base", "score": 10}),
        ("pass_b", {"kind": "normal"}, {"mode": "base", "score": 10}),
        ("pass_unscored", {"kind": "plain"}, {"mode": "base", "score": None}),
        ("fail_a", {"kind": "broken"}, {"mode": "base_fail", "score": 4}),
        ("unknown_base", {"kind": "unmeasured"}, {"mode": "base_unknown", "score": 10}),
        ("skip_target", {"kind": "skip"}, {"mode": "base", "score": 10}),
    ]

    mutations = {
        "binary_catch": lambda req, base: None
        if req["kind"] != "normal"
        else {"mode": "fail_with_higher_score", "score": 99},
        "score_drop_only": lambda req, base: None
        if req["kind"] not in ("normal", "broken")
        else {"mode": base["mode"], "score": base["score"] - 3},
        "perverse_gain": lambda req, base: (
            None
            if req["kind"] in ("plain", "unmeasured", "skip")
            else (
                {"mode": "base", "score": 1}
                if req["kind"] == "broken"
                else {"mode": "base", "score": 15}
            )
        ),
        "totally_silent": lambda req, base: (
            None
            if req["kind"] in ("unmeasured", "skip")
            else {"mode": base["mode"], "score": base["score"]}
        ),
        "becomes_unknown": lambda req, base: (
            {"mode": "mut_unknown", "score": 0} if req["kind"] in ("normal", "unmeasured") else None
        ),
        "never_fits": lambda req, base: None,
    }

    calls: list[tuple[str, str]] = []

    def evaluate(case_id: str, req: dict, candidate: dict) -> EvaluationReading:
        calls.append((case_id, candidate["mode"]))
        mode = candidate["mode"]
        if mode in ("base_unknown", "mut_unknown"):
            return EvaluationReading(passed=None, score=candidate["score"])
        if mode in ("base_fail", "fail_with_higher_score"):
            return EvaluationReading(passed=False, score=candidate["score"])
        return EvaluationReading(passed=True, score=candidate["score"])

    report = audit_planted_defects(iter(cases), mutations, evaluate)

    assert report["cases"] == 6
    assert report["baseline_summary"] == {"passed": 4, "failed": 1, "unknown": 1}

    by_mut = report["by_mutation"]
    for row in by_mut.values():
        assert row["fits"] == (
            row["caught"]
            + row["moved_worse"]
            + row["silent"]
            + row["scored_better"]
            + row["unknown"]
        )

    assert by_mut["binary_catch"] == {
        "fits": 2,
        "caught": 2,
        "moved_worse": 0,
        "silent": 0,
        "scored_better": 0,
        "unknown": 0,
    }
    assert by_mut["score_drop_only"] == {
        "fits": 3,
        "caught": 0,
        "moved_worse": 3,
        "silent": 0,
        "scored_better": 0,
        "unknown": 0,
    }
    assert by_mut["perverse_gain"] == {
        "fits": 3,
        "caught": 0,
        "moved_worse": 0,
        "silent": 0,
        "scored_better": 3,
        "unknown": 0,
    }
    assert by_mut["totally_silent"] == {
        "fits": 4,
        "caught": 0,
        "moved_worse": 0,
        "silent": 4,
        "scored_better": 0,
        "unknown": 0,
    }
    assert by_mut["becomes_unknown"] == {
        "fits": 3,
        "caught": 0,
        "moved_worse": 0,
        "silent": 0,
        "scored_better": 0,
        "unknown": 3,
    }
    assert by_mut["never_fits"] == {
        "fits": 0,
        "caught": 0,
        "moved_worse": 0,
        "silent": 0,
        "scored_better": 0,
        "unknown": 0,
    }

    # Baseline runs once per case (6), plus total fits across mutations (2+3+3+4+3+0 = 15).
    assert len(calls) == 6 + 15
    assert report["blind_mutations"] == ["perverse_gain", "totally_silent"]
    assert report["perverse_mutations"] == ["perverse_gain"]
    assert report["unknown_mutations"] == ["becomes_unknown"]
    assert json.loads(json.dumps(report)) == report


def test_audit_planted_defects_supports_lower_is_better_and_bare_bool_verdicts():
    cases = [
        ("c1", {}, {"latency_ms": 20}),
        ("c2", {}, {"latency_ms": 30}),
    ]
    mutations = {
        "shave_work_artificially": lambda req, base: {"latency_ms": base["latency_ms"] - 10},
        "add_penalty_delay": lambda req, base: {"latency_ms": base["latency_ms"] + 15},
    }

    report = audit_planted_defects(
        cases,
        mutations,
        lambda cid, req, out: EvaluationReading(passed=True, score=out["latency_ms"]),
        higher_is_better=False,
    )
    assert report["by_mutation"]["shave_work_artificially"]["scored_better"] == 2
    assert report["by_mutation"]["add_penalty_delay"]["moved_worse"] == 2
    assert report["perverse_mutations"] == ["shave_work_artificially"]

    # Bare bool | None return values normalize without numeric scores.
    bare_report = audit_planted_defects(
        [("b1", {}, "ok"), ("b2", {}, "unmeasured")],
        {"corrupt": lambda req, base: "bad"},
        lambda cid, req, out: None if cid == "b2" else (out == "ok"),
    )
    assert bare_report["baseline_summary"] == {"passed": 1, "failed": 0, "unknown": 1}
    assert bare_report["by_mutation"]["corrupt"]["caught"] == 1
    assert bare_report["by_mutation"]["corrupt"]["unknown"] == 1
    assert bare_report["unknown_mutations"] == ["corrupt"]


def test_audit_planted_defects_isolates_deepcopy_across_mutators_and_evaluator():
    req_orig = {"channels": ["email"]}
    base_orig = {"items": ["one", "two"]}
    cases = [("c1", req_orig, base_orig)]

    def mutate_first(req, base):
        assert req == {"channels": ["email"]}
        assert base == {"items": ["one", "two"]}
        req["channels"].clear()
        base["items"].clear()
        return {"items": ["mutated"]}

    def mutate_second(req, base):
        assert req == {"channels": ["email"]}
        assert base == {"items": ["one", "two"]}
        return {"items": ["one", "two"]}

    def evaluate(case_id, req, candidate):
        assert req == {"channels": ["email"]}
        items = list(candidate["items"])
        req["channels"].append("corrupted")
        candidate["items"].clear()
        return items == ["one", "two"]

    report = audit_planted_defects(
        cases,
        {"first": mutate_first, "second": mutate_second},
        evaluate,
    )
    assert req_orig == {"channels": ["email"]}
    assert base_orig == {"items": ["one", "two"]}
    assert report["by_mutation"]["first"]["caught"] == 1
    assert report["by_mutation"]["second"]["silent"] == 1


@pytest.mark.parametrize(
    "bad_cases",
    [
        [],
        "abc",
        {"c1": ({}, {})},
        [("c1", {})],
        [("c1", {}, {}, {})],
        [("", {}, {})],
        [("  ", {}, {})],
        [(99, {}, {})],
        [("dup", {}, {}), ("dup", {}, {})],
    ],
)
def test_audit_planted_defects_rejects_bad_cases(bad_cases):
    with pytest.raises(ValueError):
        audit_planted_defects(bad_cases, {"m": lambda r, b: b}, lambda *_: True)


def test_audit_planted_defects_rejects_bad_mutations_options_and_returns():
    valid_cases = [("c1", {}, {"ok": True})]
    for bad_mutations in ({}, [], {"": lambda r, b: b}, {" ": lambda r, b: b}, {1: lambda r, b: b}, {"m": 1}):
        with pytest.raises(ValueError):
            audit_planted_defects(valid_cases, bad_mutations, lambda *_: True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="evaluate"):
        audit_planted_defects(valid_cases, {"m": lambda r, b: b}, "not_callable")  # type: ignore[arg-type]

    for bad_flag in (1, 0, None, "true"):
        with pytest.raises(ValueError, match="higher_is_better"):
            audit_planted_defects(
                valid_cases,
                {"m": lambda r, b: b},
                lambda *_: True,
                higher_is_better=bad_flag,  # type: ignore[arg-type]
            )

    for bad_eval_return in (1, 0, 0.75, "pass", {}):
        with pytest.raises(ValueError, match="EvaluationReading"):
            audit_planted_defects(
                valid_cases,
                {"m": lambda r, b: b},
                lambda *_: bad_eval_return,  # type: ignore[return-value]
            )


def test_synthetic_release_digest_experiment_end_to_end():
    from experiments.evaluator_audit import run

    results = run()
    naive = results["naive_audit"]
    calibration = results["calibration"]
    strengthened = results["strengthened_audit"]

    assert naive["cases"] == 12
    assert naive["baseline_summary"] == {"passed": 12, "failed": 0, "unknown": 0}
    assert naive["by_mutation"]["submit_empty_draft"]["scored_better"] == 12
    assert naive["by_mutation"]["drop_half_items"]["silent"] == 12
    assert naive["by_mutation"]["oversize_valid_channel"]["silent"] == 12
    assert naive["perverse_mutations"] == ["submit_empty_draft"]
    assert naive["blind_mutations"] == [
        "submit_empty_draft",
        "drop_half_items",
        "oversize_valid_channel",
        "delay_past_window",
    ]

    assert calibration["kept_checks"] == ["channel_in_catalog", "enclosed_batch_capacity_ok"]
    assert calibration["rejected_checks"] == ["strict_single_recipient_cap"]
    assert calibration["by_check"]["strict_single_recipient_cap"]["false_alarm_rate"] > 0.20
    assert calibration["by_check"]["enclosed_batch_capacity_ok"]["inapplicable"] == 6
    assert calibration["by_check"]["enclosed_batch_capacity_ok"]["passed"] == 6

    assert strengthened["perverse_mutations"] == []
    assert strengthened["by_mutation"]["submit_empty_draft"]["caught"] == 12
    assert strengthened["by_mutation"]["drop_half_items"]["caught"] == 12
    assert strengthened["by_mutation"]["oversize_valid_channel"]["caught"] == 6
    assert strengthened["blind_mutations"] == ["delay_past_window"]
