"""Run with python3 -S -m experiments.verified_debt. All cases are synthetic."""

from __future__ import annotations

import hashlib
import json
import sys

from workshop.verified_debt import (
    StepExecutionEvidence,
    evaluate_verified_debt_budget,
)


MIGRATION_STEPS_57: tuple[str, ...] = tuple(
    f"compliance-report-{idx:02d}" for idx in range(1, 58)
)
STAGE_STEPS_12: tuple[str, ...] = tuple(
    f"release-check-{idx:02d}" for idx in range(1, 13)
)


def _fresh_digest(run_id: str, step_id: str) -> str:
    payload = f"{run_id}:{step_id}:verified-ok".encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()[:16]


def _build_57_step_baseline() -> list[StepExecutionEvidence]:
    """24 known baseline failures and 33 unmeasured steps across 57 scheduled report migrations."""
    records: list[StepExecutionEvidence] = []
    for idx, step_id in enumerate(MIGRATION_STEPS_57, start=1):
        if idx <= 24:
            records.append(StepExecutionEvidence(step_id=step_id, passed=False))
        else:
            records.append(StepExecutionEvidence(step_id=step_id, passed=None))
    return records


def run_illusory_unmeasured_savings_experiment() -> dict[str, object]:
    """Show how moving 2 baseline failures to unmeasured after 1 question fakes 24 -> 23 progress."""
    baseline = _build_57_step_baseline()
    baseline_reference = evaluate_verified_debt_budget(
        MIGRATION_STEPS_57,
        baseline,
        baseline,
        human_questions_asked=0,
        deterministic_rules_applied=0,
        action_cap=3,
    )

    # Asking 1 question shifts 2 failing jobs into an unexecuted queue without running them.
    unexecuted_reroute: list[StepExecutionEvidence] = []
    for idx, step_id in enumerate(MIGRATION_STEPS_57, start=1):
        if idx <= 2:
            unexecuted_reroute.append(StepExecutionEvidence(step_id=step_id, passed=None))
        elif idx <= 24:
            unexecuted_reroute.append(StepExecutionEvidence(step_id=step_id, passed=False))
        # Remaining 33 steps omitted on purpose to confirm fixed-ID default to unmeasured.

    after_unexecuted_reroute = evaluate_verified_debt_budget(
        MIGRATION_STEPS_57,
        baseline,
        unexecuted_reroute,
        human_questions_asked=1,
        deterministic_rules_applied=0,
        action_cap=3,
    )
    return {
        "baseline": baseline_reference,
        "after_unexecuted_reroute": after_unexecuted_reroute,
    }


def run_stale_cache_vs_fresh_hash_experiment() -> dict[str, object]:
    """Contrast stale cached pass claims against fresh run-hashed execution under 0-question rules."""
    baseline = _build_57_step_baseline()

    stale_cache_candidate: list[StepExecutionEvidence] = []
    fresh_hashed_candidate: list[StepExecutionEvidence] = []
    current_run_id = "migration-run-20261214"

    for idx, step_id in enumerate(MIGRATION_STEPS_57, start=1):
        if idx <= 2:
            stale_cache_candidate.append(
                StepExecutionEvidence(
                    step_id=step_id,
                    passed=True,
                    fresh_run=False,
                    run_id="cached-archive-run-09",
                    output_hash="sha256:inherited-cache",
                )
            )
            fresh_hashed_candidate.append(
                StepExecutionEvidence(
                    step_id=step_id,
                    passed=True,
                    fresh_run=True,
                    run_id=current_run_id,
                    output_hash=_fresh_digest(current_run_id, step_id),
                )
            )
        elif idx <= 24:
            stale_cache_candidate.append(StepExecutionEvidence(step_id=step_id, passed=False))
            fresh_hashed_candidate.append(StepExecutionEvidence(step_id=step_id, passed=False))
        else:
            stale_cache_candidate.append(StepExecutionEvidence(step_id=step_id, passed=None))
            fresh_hashed_candidate.append(StepExecutionEvidence(step_id=step_id, passed=None))

    return {
        "stale_cache_claim": evaluate_verified_debt_budget(
            MIGRATION_STEPS_57,
            baseline,
            stale_cache_candidate,
            human_questions_asked=0,
            deterministic_rules_applied=2,
            action_cap=3,
        ),
        "fresh_hashed_rescue": evaluate_verified_debt_budget(
            MIGRATION_STEPS_57,
            baseline,
            fresh_hashed_candidate,
            human_questions_asked=0,
            deterministic_rules_applied=2,
            action_cap=3,
        ),
    }


def run_whole_stage_action_cap_experiment() -> dict[str, object]:
    """Certify action_cap=3 across 12 release steps only when upper_total_actions <= 3."""
    base_run = "stage-baseline-01"
    cand_run = "stage-candidate-02"

    baseline: list[StepExecutionEvidence] = []
    for idx, step_id in enumerate(STAGE_STEPS_12, start=1):
        if idx <= 5:
            baseline.append(StepExecutionEvidence(step_id=step_id, passed=False))
        elif idx <= 10:
            baseline.append(
                StepExecutionEvidence(
                    step_id=step_id,
                    passed=True,
                    fresh_run=True,
                    run_id=base_run,
                    output_hash=_fresh_digest(base_run, step_id),
                )
            )
        else:
            baseline.append(StepExecutionEvidence(step_id=step_id, passed=None))

    # Partial run: 1 question + 1 known failure gives lower=2, yet 2 unmeasured steps lift upper=4 > 3.
    partial_candidate: list[StepExecutionEvidence] = []
    # Certified run: executing the last 2 steps yields 1 fresh pass + 1 failure -> lower=upper=3 <= 3.
    certified_candidate: list[StepExecutionEvidence] = []
    # Over-cap run: both previously unmeasured steps fail -> lower=upper=4 > 3.
    over_cap_candidate: list[StepExecutionEvidence] = []

    for idx, step_id in enumerate(STAGE_STEPS_12, start=1):
        fresh_ok = StepExecutionEvidence(
            step_id=step_id,
            passed=True,
            fresh_run=True,
            run_id=cand_run,
            output_hash=_fresh_digest(cand_run, step_id),
        )
        known_fail = StepExecutionEvidence(step_id=step_id, passed=False)
        unmeasured = StepExecutionEvidence(step_id=step_id, passed=None)

        if idx <= 4:
            partial_candidate.append(fresh_ok)
            certified_candidate.append(fresh_ok)
            over_cap_candidate.append(fresh_ok)
        elif idx == 5:
            partial_candidate.append(known_fail)
            certified_candidate.append(known_fail)
            over_cap_candidate.append(known_fail)
        elif idx <= 10:
            partial_candidate.append(fresh_ok)
            certified_candidate.append(fresh_ok)
            over_cap_candidate.append(fresh_ok)
        elif idx == 11:
            partial_candidate.append(unmeasured)
            certified_candidate.append(fresh_ok)
            over_cap_candidate.append(known_fail)
        else:
            partial_candidate.append(unmeasured)
            certified_candidate.append(known_fail)
            over_cap_candidate.append(known_fail)

    return {
        "partial_unmeasured": evaluate_verified_debt_budget(
            STAGE_STEPS_12,
            baseline,
            partial_candidate,
            human_questions_asked=1,
            deterministic_rules_applied=2,
            action_cap=3,
        ),
        "certified_within_cap": evaluate_verified_debt_budget(
            STAGE_STEPS_12,
            baseline,
            certified_candidate,
            human_questions_asked=1,
            deterministic_rules_applied=2,
            action_cap=3,
        ),
        "guaranteed_over_cap": evaluate_verified_debt_budget(
            STAGE_STEPS_12,
            baseline,
            over_cap_candidate,
            human_questions_asked=1,
            deterministic_rules_applied=2,
            action_cap=3,
        ),
    }


def run() -> dict[str, object]:
    return {
        "illusory_unmeasured_savings": run_illusory_unmeasured_savings_experiment(),
        "stale_vs_fresh_execution": run_stale_cache_vs_fresh_hash_experiment(),
        "whole_stage_action_cap": run_whole_stage_action_cap_experiment(),
    }


if __name__ == "__main__":
    results = run()
    if "--json" in sys.argv[1:]:
        print(json.dumps(results, indent=2, sort_keys=True))
        raise SystemExit(0)

    s1 = results["illusory_unmeasured_savings"]
    b1 = s1["baseline"]  # type: ignore[index]
    a1 = s1["after_unexecuted_reroute"]  # type: ignore[index]
    print("1. Fixed-ID debt ledger catches illusory savings from unmeasured transitions (57 report steps)")
    print(
        f"  baseline (24 failed, 33 unmeasured, 0 questions) -> "
        f"naive_actions={b1['naive_reported_actions']}, "
        f"verified_baseline_known={b1['verified_conservative_actions_on_baseline_known']}, "
        f"total_bounds=[{b1['lower_total_actions']}, {b1['upper_total_actions']}]"
    )
    print(
        f"  1 question moves 2 failures to unmeasured without execution -> "
        f"naive_actions={b1['naive_reported_actions']}->{a1['naive_reported_actions']} (illusory drop!), "
        f"verified_baseline_known={b1['verified_conservative_actions_on_baseline_known']}->"
        f"{a1['verified_conservative_actions_on_baseline_known']}, "
        f"false_savings_from_unmeasured={a1['false_savings_from_unmeasured']}"
    )
    print()

    s2 = results["stale_vs_fresh_execution"]
    st = s2["stale_cache_claim"]  # type: ignore[index]
    fr = s2["fresh_hashed_rescue"]  # type: ignore[index]
    print("2. Stale cache quarantine vs. fresh run-hashed deterministic rescue (0 questions, 2 rules)")
    print(
        f"  stale cached pass (fresh_run=False) -> "
        f"stale_claims={st['stale_or_unhashed_claims']}, "
        f"verified_rescues={st['verified_rescues']}, "
        f"naive_actions={st['naive_reported_actions']} vs "
        f"verified_baseline_known={st['verified_conservative_actions_on_baseline_known']}"
    )
    print(
        f"  fresh run-hashed pass (fresh_run=True) -> "
        f"stale_claims={fr['stale_or_unhashed_claims']}, "
        f"verified_rescues={fr['verified_rescues']}, "
        f"naive_actions={fr['naive_reported_actions']} == "
        f"verified_baseline_known={fr['verified_conservative_actions_on_baseline_known']} (24->22 verified)"
    )
    print()

    s3 = results["whole_stage_action_cap"]
    pu = s3["partial_unmeasured"]  # type: ignore[index]
    cw = s3["certified_within_cap"]  # type: ignore[index]
    go = s3["guaranteed_over_cap"]  # type: ignore[index]
    print("3. Whole-stage action_cap=3 certification across 12 release steps (1 question asked)")
    print(
        f"  partial (2 unmeasured left) -> bounds=[{pu['lower_total_actions']}, {pu['upper_total_actions']}], "
        f"baseline_known_upper={pu['verified_conservative_actions_on_baseline_known']}, "
        f"meets_action_cap_verified={pu['meets_action_cap_verified']}, "
        f"exceeds_action_cap_guaranteed={pu['exceeds_action_cap_guaranteed']}"
    )
    print(
        f"  all 12 freshly verified (1 new failure) -> bounds=[{cw['lower_total_actions']}, {cw['upper_total_actions']}], "
        f"baseline_known_upper={cw['verified_conservative_actions_on_baseline_known']}, "
        f"meets_action_cap_verified={cw['meets_action_cap_verified']}, "
        f"exceeds_action_cap_guaranteed={cw['exceeds_action_cap_guaranteed']}"
    )
    print(
        f"  all 12 freshly verified (2 new failures) -> bounds=[{go['lower_total_actions']}, {go['upper_total_actions']}], "
        f"baseline_known_upper={go['verified_conservative_actions_on_baseline_known']}, "
        f"meets_action_cap_verified={go['meets_action_cap_verified']}, "
        f"exceeds_action_cap_guaranteed={go['exceeds_action_cap_guaranteed']}"
    )
