"""Run with python3 -m experiments.bounded_repair. All cases are synthetic."""

from __future__ import annotations

from typing import Any

from workshop.bounded_repair import ProbeVerdict, isolate_and_verify_obligations
from workshop.suggester import conjunctive_unit_coverage

BATCH_OBLIGATIONS: tuple[str, ...] = tuple(f"ob_{idx:02d}" for idx in range(1, 17))
SINGLETON_POISON = "ob_05"
CONFLICT_LEFT = "ob_03"
CONFLICT_RIGHT = "ob_12"


def run_batch_isolation_demo() -> dict[str, Any]:
    """Simulate a 16-obligation migration commit with masked diagnostics and pairwise conflict."""
    ledger_state: dict[str, Any] = {"tainted": False, "applied": []}

    def reset_snapshot() -> None:
        ledger_state["tainted"] = False
        ledger_state["applied"] = []

    def run_probe(subset: tuple[str, ...]) -> ProbeVerdict:
        if ledger_state["tainted"]:
            return ProbeVerdict(
                passed=False,
                diagnostics=("ERR_DIRTY_SNAPSHOT_REUSE",),
                has_effect=False,
            )

        ledger_state["tainted"] = True
        diagnostics: list[str] = []
        passed = True

        if CONFLICT_LEFT in subset and CONFLICT_RIGHT in subset:
            passed = False
            diagnostics.append(
                f"ERR_EXCLUSIVE_KEY_COLLISION:{CONFLICT_LEFT}_vs_{CONFLICT_RIGHT}"
            )

        if SINGLETON_POISON in subset:
            # Host status stays True when no key collision occurs, masking the diagnostic error.
            diagnostics.append(f"ERR_SCHEMA_CONSTRAINT_MASKED:{SINGLETON_POISON}")

        has_effect = passed and len(subset) > 0
        if passed and not diagnostics:
            ledger_state["applied"] = list(subset)

        return ProbeVerdict(
            passed=passed,
            diagnostics=tuple(diagnostics),
            has_effect=has_effect,
        )

    return isolate_and_verify_obligations(
        BATCH_OBLIGATIONS,
        run_probe,
        reset_snapshot=reset_snapshot,
        max_probes=32,
    )


def run_denominator_preservation_comparison(isolation_report: dict[str, Any]) -> dict[str, Any]:
    """Contrast dropped-row reporting against frozen expected obligation coverage."""
    committed_rows = [
        {"unit_id": "migration_batch_01", "stage_id": ob_id, "covered": True}
        for ob_id in isolation_report["committed_clean"]
    ]
    naive_dropped = conjunctive_unit_coverage(committed_rows)
    frozen_denominator = conjunctive_unit_coverage(
        committed_rows,
        expected_unit_stages={"migration_batch_01": BATCH_OBLIGATIONS},
    )
    return {
        "naive_dropped_unit_coverage_rate": naive_dropped["unit_coverage_rate"],
        "naive_dropped_stage_coverage_rate": naive_dropped["stage_coverage_rate"],
        "frozen_unit_coverage_rate": frozen_denominator["unit_coverage_rate"],
        "frozen_stage_coverage_rate": frozen_denominator["stage_coverage_rate"],
        "omitted_obligations": frozen_denominator["omitted_obligations"],
    }


def run() -> dict[str, Any]:
    isolation = run_batch_isolation_demo()
    denominator_audit = run_denominator_preservation_comparison(isolation)
    return {
        "isolation": isolation,
        "denominator_audit": denominator_audit,
    }


if __name__ == "__main__":
    report = run()
    iso = report["isolation"]
    denom = report["denominator_audit"]
    print("1. Closed-loop 16-obligation batch commit isolation & non-monotone conflict search")
    print(
        f"total_obligations={iso['total_obligations']} "
        f"committed_clean={len(iso['committed_clean'])}/{iso['total_obligations']} "
        f"verified_completion_rate={iso['verified_completion_rate']:.3f} "
        f"whole_request_clean={iso['whole_request_clean']}"
    )
    print(
        f"singleton_poisons={iso['singleton_poisons']} "
        f"conflict_pairs={iso['conflict_pairs']} "
        f"diagnostic_masked_failures={iso['diagnostic_masked_failures']}"
    )
    print(
        f"quarantined_manual={iso['quarantined_manual']} "
        f"unresolved={iso['unresolved']} "
        f"manual_work_charged={iso['manual_work_charged']}"
    )
    print(
        f"probes_used={iso['probes_used']} "
        f"resets_used={iso['resets_used']} "
        f"circuit_broken={iso['circuit_broken']} "
        f"flaky_detected={iso['flaky_detected']}"
    )
    print()
    print("2. Conjunctive denominator preservation when manual items are omitted by caller")
    print(
        f"naive dropped-row report: stage_rate={denom['naive_dropped_stage_coverage_rate']:.3f}, "
        f"unit_rate={denom['naive_dropped_unit_coverage_rate']:.3f}"
    )
    print(
        f"frozen expected-obligation report: stage_rate={denom['frozen_stage_coverage_rate']:.3f}, "
        f"unit_rate={denom['frozen_unit_coverage_rate']:.3f}, "
        f"omitted_obligations={denom['omitted_obligations']}"
    )
