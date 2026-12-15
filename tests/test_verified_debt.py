"""Unit tests for the fixed-ID verified intervention debt ledger."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import os
import subprocess
import sys

import pytest

from experiments.verified_debt import run
from tests.test_domain_neutrality import (
    REPO_ROOT,
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _V6_STRICT_FILES,
    _compile_word_regex,
)
import workshop
from workshop.verified_debt import (
    StepExecutionEvidence,
    classify_step_evidence,
    evaluate_verified_debt_budget,
)


def test_synthetic_experiment_end_to_end_and_stdlib_cli() -> None:
    report = run()
    assert json.loads(json.dumps(report)) == report

    # 1. Illusory savings caught: 24 failures + 33 unmeasured -> 1 question moves 2 failures to unmeasured.
    s1 = report["illusory_unmeasured_savings"]
    base_rep = s1["baseline"]
    reroute_rep = s1["after_unexecuted_reroute"]

    assert base_rep["total_steps"] == 57
    assert base_rep["known_edit_debt"] == 24
    assert base_rep["other_unresolved"] == 33
    assert base_rep["naive_reported_actions"] == 24
    assert base_rep["verified_conservative_actions_on_baseline_known"] == 24
    assert base_rep["lower_total_actions"] == 24
    assert base_rep["upper_total_actions"] == 57

    assert reroute_rep["human_questions_asked"] == 1
    assert reroute_rep["known_edit_debt"] == 22
    assert reroute_rep["retained_prior_failure_debt"] == 2
    assert reroute_rep["other_unresolved"] == 33
    assert reroute_rep["verified_rescues"] == 0
    assert reroute_rep["false_savings_from_unmeasured"] == 2
    assert reroute_rep["naive_reported_actions"] == 23
    assert reroute_rep["verified_conservative_actions_on_baseline_known"] == 25
    assert reroute_rep["lower_total_actions"] == 23
    assert reroute_rep["upper_total_actions"] == 58
    assert reroute_rep["meets_action_cap_verified"] is False
    assert reroute_rep["exceeds_action_cap_guaranteed"] is True

    # 2. Stale cached pass quarantined vs. fresh run-hashed deterministic rescue (24 -> 22 at 0 questions).
    s2 = report["stale_vs_fresh_execution"]
    stale_rep = s2["stale_cache_claim"]
    fresh_rep = s2["fresh_hashed_rescue"]

    assert stale_rep["deterministic_rules_applied"] == 2
    assert stale_rep["human_questions_asked"] == 0
    assert stale_rep["stale_or_unhashed_claims"] == 2
    assert stale_rep["verified_rescues"] == 0
    assert stale_rep["retained_prior_failure_debt"] == 2
    assert stale_rep["false_savings_from_unmeasured"] == 2
    assert stale_rep["naive_reported_actions"] == 22
    assert stale_rep["verified_conservative_actions_on_baseline_known"] == 24

    assert fresh_rep["deterministic_rules_applied"] == 2
    assert fresh_rep["human_questions_asked"] == 0
    assert fresh_rep["stale_or_unhashed_claims"] == 0
    assert fresh_rep["verified_rescues"] == 2
    assert fresh_rep["verified_done"] == 2
    assert fresh_rep["retained_prior_failure_debt"] == 0
    assert fresh_rep["false_savings_from_unmeasured"] == 0
    assert fresh_rep["naive_reported_actions"] == 22
    assert fresh_rep["verified_conservative_actions_on_baseline_known"] == 22
    assert fresh_rep["upper_total_actions"] == 55
    assert fresh_rep["meets_action_cap_verified"] is False

    # 3. Whole-stage action_cap=3 certification requires upper_total_actions <= 3.
    s3 = report["whole_stage_action_cap"]
    partial = s3["partial_unmeasured"]
    certified = s3["certified_within_cap"]
    over_cap = s3["guaranteed_over_cap"]

    assert partial["baseline_known_steps"] == 10
    assert partial["baseline_known_actions"] == 5
    assert partial["baseline_lower_total_actions"] == 5
    assert partial["baseline_upper_total_actions"] == 7
    assert partial["verified_conservative_actions_on_baseline_known"] == 2
    assert partial["lower_total_actions"] == 2
    assert partial["upper_total_actions"] == 4
    assert partial["meets_action_cap_verified"] is False
    assert partial["exceeds_action_cap_guaranteed"] is False

    assert certified["newly_discovered_failures"] == 1
    assert certified["verified_conservative_actions_on_baseline_known"] == 2
    assert certified["lower_total_actions"] == 3
    assert certified["upper_total_actions"] == 3
    assert certified["verified_done"] == 10
    assert certified["known_edit_debt"] == 2
    assert certified["meets_action_cap_verified"] is True
    assert certified["exceeds_action_cap_guaranteed"] is False

    assert over_cap["newly_discovered_failures"] == 2
    assert over_cap["verified_conservative_actions_on_baseline_known"] == 2
    assert over_cap["lower_total_actions"] == 4
    assert over_cap["upper_total_actions"] == 4
    assert over_cap["meets_action_cap_verified"] is False
    assert over_cap["exceeds_action_cap_guaranteed"] is True

    # Confirm python3 -S -m experiments.verified_debt runs cleanly without site-packages.
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT), PYTHONDONTWRITEBYTECODE="1")
    proc_text = subprocess.run(
        [sys.executable, "-S", "-m", "experiments.verified_debt"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "false_savings_from_unmeasured=2" in proc_text.stdout
    assert "meets_action_cap_verified=True" in proc_text.stdout

    proc_json = subprocess.run(
        [sys.executable, "-S", "-m", "experiments.verified_debt", "--json"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc_json.stdout) == report


def test_classify_step_evidence_branches_and_diagnostic_fail_closed() -> None:
    # Diagnostic errors always fail closed regardless of passed=True or passed=None.
    for passed_val in (True, False, None):
        ev_diag = StepExecutionEvidence(
            step_id="step-diag",
            passed=passed_val,
            fresh_run=True,
            run_id="run-1",
            output_hash="sha256:abc",
            diagnostic_error=True,
        )
        assert classify_step_evidence(ev_diag, require_fresh_hash=True) == "failed"
        assert classify_step_evidence(ev_diag, require_fresh_hash=False) == "failed"

    # Explicit passed=False is always failed even with fresh run metadata.
    ev_fail = StepExecutionEvidence(
        step_id="step-fail",
        passed=False,
        fresh_run=True,
        run_id="run-1",
        output_hash="sha256:abc",
    )
    assert classify_step_evidence(ev_fail, require_fresh_hash=True) == "failed"
    assert classify_step_evidence(ev_fail, require_fresh_hash=False) == "failed"

    # passed=None without diagnostic_error is always unmeasured.
    ev_unmeasured = StepExecutionEvidence(
        step_id="step-unm",
        passed=None,
        fresh_run=True,
        run_id="run-1",
        output_hash="sha256:abc",
    )
    assert classify_step_evidence(ev_unmeasured, require_fresh_hash=True) == "unmeasured"
    assert classify_step_evidence(ev_unmeasured, require_fresh_hash=False) == "unmeasured"

    # passed=True under require_fresh_hash=True requires fresh_run=True AND run_id AND output_hash.
    ev_full_fresh = StepExecutionEvidence(
        step_id="step-ok",
        passed=True,
        fresh_run=True,
        run_id="run-1",
        output_hash="sha256:abc",
    )
    assert classify_step_evidence(ev_full_fresh, require_fresh_hash=True) == "verified_pass"
    assert classify_step_evidence(ev_full_fresh, require_fresh_hash=False) == "verified_pass"

    ev_stale = StepExecutionEvidence(
        step_id="step-stale",
        passed=True,
        fresh_run=False,
        run_id="run-1",
        output_hash="sha256:abc",
    )
    assert classify_step_evidence(ev_stale, require_fresh_hash=True) == "unverified_stale_or_unhashed"
    assert classify_step_evidence(ev_stale, require_fresh_hash=False) == "unverified_stale_or_unhashed"

    ev_no_run_id = StepExecutionEvidence(
        step_id="step-norun",
        passed=True,
        fresh_run=True,
        run_id=None,
        output_hash="sha256:abc",
    )
    assert classify_step_evidence(ev_no_run_id, require_fresh_hash=True) == "unverified_stale_or_unhashed"
    assert classify_step_evidence(ev_no_run_id, require_fresh_hash=False) == "verified_pass"

    ev_no_hash = StepExecutionEvidence(
        step_id="step-nohash",
        passed=True,
        fresh_run=True,
        run_id="run-1",
        output_hash=None,
    )
    assert classify_step_evidence(ev_no_hash, require_fresh_hash=True) == "unverified_stale_or_unhashed"
    assert classify_step_evidence(ev_no_hash, require_fresh_hash=False) == "verified_pass"


def test_all_sixteen_state_transitions_omitted_defaults_and_zero_id_leakage() -> None:
    states = ("verified_pass", "failed", "unverified_stale_or_unhashed", "unmeasured")
    secret_steps: list[str] = []
    baseline_records: list[StepExecutionEvidence] = []
    candidate_records: list[StepExecutionEvidence] = []

    def _make_record(step_id: str, target_state: str, tag: str) -> StepExecutionEvidence | None:
        if target_state == "verified_pass":
            return StepExecutionEvidence(
                step_id=step_id,
                passed=True,
                fresh_run=True,
                run_id=f"secret-run-{tag}",
                output_hash=f"secret-hash-{tag}",
            )
        if target_state == "failed":
            return StepExecutionEvidence(step_id=step_id, passed=False)
        if target_state == "unverified_stale_or_unhashed":
            return StepExecutionEvidence(
                step_id=step_id,
                passed=True,
                fresh_run=False,
                run_id=f"secret-run-{tag}",
                output_hash=f"secret-hash-{tag}",
            )
        # Omit half of unmeasured entries to exercise default omission handling.
        return None if tag.endswith("omit") else StepExecutionEvidence(step_id=step_id, passed=None)

    idx = 0
    for b_state in states:
        for c_state in states:
            sid = f"private-tenant-job-{idx:02d}"
            secret_steps.append(sid)
            b_rec = _make_record(sid, b_state, f"b{idx}-omit" if idx % 2 == 0 else f"b{idx}")
            c_rec = _make_record(sid, c_state, f"c{idx}-omit" if idx % 3 == 0 else f"c{idx}")
            if b_rec is not None:
                baseline_records.append(b_rec)
            if c_rec is not None:
                candidate_records.append(c_rec)
            idx += 1

    # Pass single-use generators and frozenset expected_steps to verify iterator safety.
    report = evaluate_verified_debt_budget(
        frozenset(secret_steps),
        (r for r in baseline_records),
        (r for r in candidate_records),
        human_questions_asked=2,
        deterministic_rules_applied=7,
        action_cap=10,
    )

    serialized = json.dumps(report)
    assert json.loads(serialized) == report
    assert "private-tenant-job" not in serialized
    assert "secret-run" not in serialized
    assert "secret-hash" not in serialized

    assert report["total_steps"] == 16
    assert report["human_questions_asked"] == 2
    assert report["deterministic_rules_applied"] == 7
    assert report["baseline_counts"] == {s: 4 for s in states}
    assert report["candidate_counts"] == {s: 4 for s in states}

    # Across the 4x4 grid:
    # baseline_known_steps == 8 (4 verified_pass + 4 failed)
    # cand == verified_pass: 4 (2 on baseline_known, 2 on baseline_unresolved)
    # cand == failed: 4 (2 on baseline_known, 2 newly_discovered_failures)
    # base == failed and cand in (unmeasured, unverified_stale_or_unhashed): 2
    # base == verified_pass and cand in (unmeasured, unverified_stale_or_unhashed): 2
    # base in unresolved and cand in unresolved: 4
    assert report["baseline_known_steps"] == 8
    assert report["baseline_known_actions"] == 4
    assert report["baseline_lower_total_actions"] == 4
    assert report["baseline_upper_total_actions"] == 12
    assert report["verified_done"] == 4
    assert report["verified_done_on_baseline_known"] == 2
    assert report["known_edit_debt"] == 4
    assert report["known_failures_on_baseline_known"] == 2
    assert report["newly_discovered_failures"] == 2
    assert report["retained_prior_failure_debt"] == 2
    assert report["unverified_prior_pass_debt"] == 2
    assert report["other_unresolved"] == 4
    assert (
        report["verified_done"]
        + report["known_edit_debt"]
        + report["retained_prior_failure_debt"]
        + report["unverified_prior_pass_debt"]
        + report["other_unresolved"]
        == 16
    )
    assert (
        report["verified_done_on_baseline_known"]
        + report["known_failures_on_baseline_known"]
        + report["retained_prior_failure_debt"]
        + report["unverified_prior_pass_debt"]
        == report["baseline_known_steps"]
    )

    assert report["verified_rescues"] == 1
    assert report["verified_regressions"] == 1
    assert report["stale_or_unhashed_claims"] == 4
    assert report["false_savings_from_unmeasured"] == 4

    # deterministic_rules_applied=7 adds 0 human action cost.
    assert report["naive_reported_actions"] == 2 + 4
    assert report["lower_actions_on_baseline_known"] == 2 + 2
    assert report["verified_conservative_actions_on_baseline_known"] == 2 + 2 + 2 + 2
    assert report["lower_total_actions"] == 2 + 4
    assert report["upper_total_actions"] == 2 + 4 + 2 + 2 + 4
    assert report["meets_action_cap_verified"] is False
    assert report["exceeds_action_cap_guaranteed"] is False


def test_kleene_refinement_monotonicity_and_asymmetric_cohorts() -> None:
    def _ev_for(step_id: str, state: str, tag: str) -> StepExecutionEvidence:
        if state == "verified_pass":
            return StepExecutionEvidence(
                step_id=step_id,
                passed=True,
                fresh_run=True,
                run_id=f"run-{tag}",
                output_hash=f"hash-{tag}",
            )
        if state == "failed":
            return StepExecutionEvidence(step_id=step_id, passed=False)
        if state == "unverified_stale_or_unhashed":
            return StepExecutionEvidence(
                step_id=step_id,
                passed=True,
                fresh_run=False,
                run_id=f"run-{tag}",
                output_hash=f"hash-{tag}",
            )
        return StepExecutionEvidence(step_id=step_id, passed=None)

    # 1. Asymmetric VP -> U / USU: skipping a previously verified step charges unverified_prior_pass_debt.
    steps_vp = ("step-vp-1", "step-vp-2")
    base_vp = [_ev_for("step-vp-1", "verified_pass", "b"), _ev_for("step-vp-2", "verified_pass", "b")]
    cand_skipped = [_ev_for("step-vp-1", "unmeasured", "c"), _ev_for("step-vp-2", "unverified_stale_or_unhashed", "c")]
    rep_skipped = evaluate_verified_debt_budget(steps_vp, base_vp, cand_skipped, action_cap=0)
    assert rep_skipped["unverified_prior_pass_debt"] == 2
    assert rep_skipped["false_savings_from_unmeasured"] == 2
    assert rep_skipped["lower_actions_on_baseline_known"] == 0
    assert rep_skipped["verified_conservative_actions_on_baseline_known"] == 2
    assert rep_skipped["meets_action_cap_verified"] is False

    # 2. Asymmetric U / USU -> F: measuring previously unmeasured failures must not inflate baseline_known upper bound.
    steps_expand = ("step-known-fail", "step-prev-unm", "step-prev-stale")
    base_expand = [
        _ev_for("step-known-fail", "failed", "b"),
        _ev_for("step-prev-unm", "unmeasured", "b"),
        _ev_for("step-prev-stale", "unverified_stale_or_unhashed", "b"),
    ]
    cand_before_measure = [
        _ev_for("step-known-fail", "failed", "c0"),
        _ev_for("step-prev-unm", "unmeasured", "c0"),
        _ev_for("step-prev-stale", "unmeasured", "c0"),
    ]
    cand_after_measure = [
        _ev_for("step-known-fail", "failed", "c1"),
        _ev_for("step-prev-unm", "failed", "c1"),
        _ev_for("step-prev-stale", "failed", "c1"),
    ]
    rep_before = evaluate_verified_debt_budget(steps_expand, base_expand, cand_before_measure)
    rep_after = evaluate_verified_debt_budget(steps_expand, base_expand, cand_after_measure)
    assert rep_after["newly_discovered_failures"] == 2
    assert (
        rep_after["verified_conservative_actions_on_baseline_known"]
        == rep_before["verified_conservative_actions_on_baseline_known"]
        == 1
    )
    assert rep_after["upper_total_actions"] == rep_before["upper_total_actions"] == 3
    assert rep_before["lower_total_actions"] == 1
    assert rep_after["lower_total_actions"] == 3

    # 3. Exhaustive Kleene monotonicity across all 16 single-step unresolved -> resolved refinements.
    all_states = ("verified_pass", "failed", "unverified_stale_or_unhashed", "unmeasured")
    unresolved_states = ("unverified_stale_or_unhashed", "unmeasured")
    resolved_states = ("verified_pass", "failed")
    for base_state in all_states:
        for cand_unres in unresolved_states:
            for cand_res in resolved_states:
                r_unres = evaluate_verified_debt_budget(
                    ("single-step",),
                    [_ev_for("single-step", base_state, "b")],
                    [_ev_for("single-step", cand_unres, "c0")],
                    human_questions_asked=1,
                )
                r_res = evaluate_verified_debt_budget(
                    ("single-step",),
                    [_ev_for("single-step", base_state, "b")],
                    [_ev_for("single-step", cand_res, "c1")],
                    human_questions_asked=1,
                )
                assert r_unres["lower_actions_on_baseline_known"] <= r_res["lower_actions_on_baseline_known"]
                assert (
                    r_unres["verified_conservative_actions_on_baseline_known"]
                    >= r_res["verified_conservative_actions_on_baseline_known"]
                )
                assert r_unres["lower_total_actions"] <= r_res["lower_total_actions"]
                assert r_unres["upper_total_actions"] >= r_res["upper_total_actions"]
                assert r_res["lower_total_actions"] == r_res["upper_total_actions"]
                assert (
                    r_res["lower_actions_on_baseline_known"]
                    == r_res["verified_conservative_actions_on_baseline_known"]
                )


def test_require_fresh_hash_false_mode_in_budget_evaluation() -> None:
    steps = ("job-a", "job-b")
    baseline = [
        StepExecutionEvidence(step_id="job-a", passed=False),
        StepExecutionEvidence(step_id="job-b", passed=False),
    ]
    candidate = [
        # Fresh run without hash: verified only when require_fresh_hash=False.
        StepExecutionEvidence(step_id="job-a", passed=True, fresh_run=True),
        # Stale run without hash: remains unverified even when require_fresh_hash=False.
        StepExecutionEvidence(step_id="job-b", passed=True, fresh_run=False),
    ]

    strict_rep = evaluate_verified_debt_budget(
        steps, baseline, candidate, action_cap=1, require_fresh_hash=True
    )
    assert strict_rep["verified_done"] == 0
    assert strict_rep["verified_rescues"] == 0
    assert strict_rep["retained_prior_failure_debt"] == 2
    assert strict_rep["stale_or_unhashed_claims"] == 2

    relaxed_rep = evaluate_verified_debt_budget(
        steps, baseline, candidate, action_cap=1, require_fresh_hash=False
    )
    assert relaxed_rep["verified_done"] == 1
    assert relaxed_rep["verified_rescues"] == 1
    assert relaxed_rep["retained_prior_failure_debt"] == 1
    assert relaxed_rep["stale_or_unhashed_claims"] == 1
    assert relaxed_rep["upper_total_actions"] == 1
    assert relaxed_rep["meets_action_cap_verified"] is True


def test_dataclass_and_budget_input_validation() -> None:
    ev = StepExecutionEvidence(
        step_id="job-1",
        passed=True,
        fresh_run=True,
        run_id="r-1",
        output_hash="h-1",
    )
    with pytest.raises(FrozenInstanceError):
        ev.fresh_run = False  # type: ignore[misc]

    for bad_str in ("", "   ", 123, None, ["job"]):
        with pytest.raises(ValueError, match="step_id"):
            StepExecutionEvidence(step_id=bad_str, passed=None)  # type: ignore[arg-type]

    for bad_opt_str in ("", "   ", 123, True, ["id"]):
        with pytest.raises(ValueError, match="run_id"):
            StepExecutionEvidence(step_id="job-1", passed=True, run_id=bad_opt_str)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="output_hash"):
            StepExecutionEvidence(step_id="job-1", passed=True, output_hash=bad_opt_str)  # type: ignore[arg-type]

    for bad_passed in (1, 0, "true", []):
        with pytest.raises(ValueError, match="passed"):
            StepExecutionEvidence(step_id="job-1", passed=bad_passed)  # type: ignore[arg-type]

    for bad_bool in (1, 0, None, "false"):
        with pytest.raises(ValueError, match="fresh_run"):
            StepExecutionEvidence(step_id="job-1", passed=True, fresh_run=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="diagnostic_error"):
            StepExecutionEvidence(step_id="job-1", passed=True, diagnostic_error=bad_bool)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="StepExecutionEvidence"):
        classify_step_evidence({"step_id": "job-1"})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="require_fresh_hash"):
        classify_step_evidence(ev, require_fresh_hash=1)  # type: ignore[arg-type]

    for bad_steps in (
        [],
        "job-1",
        b"job-1",
        bytearray(b"job-1"),
        {"job-1": 1},
        ["job-1", "job-1"],
        [""],
        ["   "],
        [42],
    ):
        with pytest.raises(ValueError):
            evaluate_verified_debt_budget(bad_steps, [], [])  # type: ignore[arg-type]

    for bad_int in (-1, True, False, 1.5, "0", None):
        with pytest.raises(ValueError, match="human_questions_asked"):
            evaluate_verified_debt_budget(["job-1"], [], [], human_questions_asked=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="deterministic_rules_applied"):
            evaluate_verified_debt_budget(["job-1"], [], [], deterministic_rules_applied=bad_int)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="action_cap"):
            evaluate_verified_debt_budget(["job-1"], [], [], action_cap=bad_int)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="require_fresh_hash"):
        evaluate_verified_debt_budget(["job-1"], [], [], require_fresh_hash="yes")  # type: ignore[arg-type]

    for bad_records in ("job-1", b"job-1", bytearray(b"job-1"), {"job-1": ev}, ["not-ev"]):
        with pytest.raises(ValueError):
            evaluate_verified_debt_budget(["job-1"], bad_records, [])  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            evaluate_verified_debt_budget(["job-1"], [], bad_records)  # type: ignore[arg-type]

    # Duplicate step_id inside baseline or candidate must fail closed.
    dup = StepExecutionEvidence(step_id="job-1", passed=False)
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_verified_debt_budget(["job-1"], [ev, dup], [])
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_verified_debt_budget(["job-1"], [], [ev, dup])

    # Unknown step_id outside expected_steps must fail closed.
    unknown = StepExecutionEvidence(step_id="job-unknown", passed=False)
    with pytest.raises(ValueError, match="unknown step_id"):
        evaluate_verified_debt_budget(["job-1"], [unknown], [])
    with pytest.raises(ValueError, match="unknown step_id"):
        evaluate_verified_debt_budget(["job-1"], [], [unknown])


def test_package_lazy_exports_and_strict_v6_domain_neutrality() -> None:
    expected_exports = (
        "StepExecutionEvidence",
        "classify_step_evidence",
        "evaluate_verified_debt_budget",
    )
    assert workshop.__all__ == sorted(workshop.__all__)
    for name in expected_exports:
        assert name in workshop.__all__
        assert getattr(workshop, name) is not None

    owned_paths = (
        "workshop/verified_debt.py",
        "experiments/verified_debt.py",
        "tests/test_verified_debt.py",
    )
    for rel in owned_paths:
        assert rel in _V6_STRICT_FILES, f"{rel} must be registered in _V6_STRICT_FILES"

    strict_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    offenses: list[str] = []
    for rel in owned_paths:
        path = REPO_ROOT / rel
        assert path.is_file(), f"missing expected file {rel}"
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = strict_pattern.search(line)
            if match:
                offenses.append(f"{rel}:{lineno}: matched {match.group(0)!r}")
    assert not offenses, "Forbidden vocabulary detected:\n" + "\n".join(offenses)
