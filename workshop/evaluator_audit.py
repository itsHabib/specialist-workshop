"""Calibrate reference-free checks and stress-test evaluators with planted defects."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class EvaluationReading:
    """Three-valued whole-case verdict with an optional finite numeric score."""

    passed: bool | None
    score: int | float | None = None

    def __post_init__(self) -> None:
        if self.passed is not None and type(self.passed) is not bool:
            raise ValueError("passed must be True, False, or None")
        if self.score is not None:
            if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
                raise ValueError("score must be a finite int or float, or None")
            if isinstance(self.score, float) and not math.isfinite(self.score):
                raise ValueError("score must be a finite int or float, or None")


def _validate_nonempty_name(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _normalize_reading(raw: object) -> EvaluationReading:
    if isinstance(raw, EvaluationReading):
        return raw
    if raw is None or type(raw) is bool:
        return EvaluationReading(passed=raw, score=None)
    raise ValueError("evaluate must return an EvaluationReading, bool, or None")


def calibrate_reference_checks(
    cases: Iterable[tuple[str, object]],
    checks: Mapping[str, Callable[[object], bool | None]],
    *,
    max_false_alarm_rate: float = 0.02,
    min_applicable: int = 1,
) -> dict:
    """Run candidate reference-free checks against accepted reference cases.

    Each check returns True (applies and passes), False (applies and raises a
    false alarm on an accepted case), or None (inapplicable or insufficient
    evidence; excluded from both applicable and passed counts).

    Output preserves the iteration order of checks across by_check,
    kept_checks, and rejected_checks.
    """
    if (
        isinstance(max_false_alarm_rate, bool)
        or not isinstance(max_false_alarm_rate, (int, float))
        or not math.isfinite(max_false_alarm_rate)
        or not (0.0 <= float(max_false_alarm_rate) <= 1.0)
    ):
        raise ValueError("max_false_alarm_rate must be a finite number in [0.0, 1.0]")
    if type(min_applicable) is not int or min_applicable < 1:
        raise ValueError("min_applicable must be an integer >= 1")
    if isinstance(cases, (str, bytes, Mapping)):
        raise ValueError("cases must be an iterable of (case_id, payload) pairs")
    if not isinstance(checks, Mapping) or not checks:
        raise ValueError("checks must be a nonempty mapping of check names to callables")

    prepared_checks: list[tuple[str, Callable[[object], bool | None]]] = []
    for name, check_fn in checks.items():
        _validate_nonempty_name(name, "check name")
        if not callable(check_fn):
            raise ValueError(f"check {name!r} must be callable")
        prepared_checks.append((name, check_fn))

    seen_ids: set[str] = set()
    prepared_cases: list[tuple[str, object]] = []
    for entry in cases:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError("each case must be a (case_id, payload) pair")
        case_id, payload = entry
        _validate_nonempty_name(case_id, "case_id")
        if case_id in seen_ids:
            raise ValueError(f"duplicate case_id: {case_id!r}")
        seen_ids.add(case_id)
        prepared_cases.append((case_id, deepcopy(payload)))
    if not prepared_cases:
        raise ValueError("provide at least one case")

    rate_limit = float(max_false_alarm_rate)
    kept_checks: list[str] = []
    rejected_checks: list[str] = []
    by_check: dict[str, dict[str, object]] = {}

    for name, check_fn in prepared_checks:
        passed = 0
        flagged = 0
        inapplicable = 0
        for _, payload in prepared_cases:
            verdict = check_fn(deepcopy(payload))
            if verdict is True:
                passed += 1
            elif verdict is False:
                flagged += 1
            elif verdict is None:
                inapplicable += 1
            else:
                raise ValueError(f"check {name!r} must return True, False, or None")

        applicable = passed + flagged
        false_alarm_rate = (flagged / applicable) if applicable > 0 else None
        if applicable < min_applicable:
            kept = False
            reason = "insufficient_applicable"
        elif flagged > rate_limit * applicable + 1e-12:
            kept = False
            reason = "excess_false_alarms"
        else:
            kept = True
            reason = "kept"

        if kept:
            kept_checks.append(name)
        else:
            rejected_checks.append(name)

        by_check[name] = {
            "applicable": applicable,
            "inapplicable": inapplicable,
            "passed": passed,
            "flagged": flagged,
            "false_alarm_rate": false_alarm_rate,
            "kept": kept,
            "reason": reason,
        }

    return {
        "cases": len(prepared_cases),
        "max_false_alarm_rate": rate_limit,
        "min_applicable": min_applicable,
        "kept_checks": kept_checks,
        "rejected_checks": rejected_checks,
        "by_check": by_check,
    }


def _score_improved(base_score: int | float, mut_score: int | float, higher_is_better: bool) -> bool:
    return mut_score > base_score if higher_is_better else mut_score < base_score


def _score_worsened(base_score: int | float, mut_score: int | float, higher_is_better: bool) -> bool:
    return mut_score < base_score if higher_is_better else mut_score > base_score


def audit_planted_defects(
    cases: Iterable[tuple[str, object, object]],
    mutations: Mapping[str, Callable[[object, object], object | None]],
    evaluate: Callable[[str, object, object], EvaluationReading | bool | None],
    *,
    higher_is_better: bool = True,
) -> dict:
    """Audit an evaluator against planted defects on baseline outputs.

    Every applicable (case, mutation) pair where the mutator returns a non-None
    candidate is placed into one of five disjoint buckets: unknown, caught,
    scored_better, moved_worse, or silent.
    """
    if type(higher_is_better) is not bool:
        raise ValueError("higher_is_better must be a bool")
    if not callable(evaluate):
        raise ValueError("evaluate must be callable")
    if isinstance(cases, (str, bytes, Mapping)):
        raise ValueError("cases must be an iterable of (case_id, problem_input, baseline_output) triples")
    if not isinstance(mutations, Mapping) or not mutations:
        raise ValueError("mutations must be a nonempty mapping of mutation names to callables")

    prepared_mutations: list[tuple[str, Callable[[object, object], object | None]]] = []
    for name, mutate_fn in mutations.items():
        _validate_nonempty_name(name, "mutation name")
        if not callable(mutate_fn):
            raise ValueError(f"mutation {name!r} must be callable")
        prepared_mutations.append((name, mutate_fn))

    seen_ids: set[str] = set()
    prepared_cases: list[tuple[str, object, object]] = []
    for entry in cases:
        if not isinstance(entry, (tuple, list)) or len(entry) != 3:
            raise ValueError("each case must be a (case_id, problem_input, baseline_output) triple")
        case_id, problem_input, baseline_output = entry
        _validate_nonempty_name(case_id, "case_id")
        if case_id in seen_ids:
            raise ValueError(f"duplicate case_id: {case_id!r}")
        seen_ids.add(case_id)
        prepared_cases.append((case_id, deepcopy(problem_input), deepcopy(baseline_output)))
    if not prepared_cases:
        raise ValueError("provide at least one case")

    baseline_summary = {"passed": 0, "failed": 0, "unknown": 0}
    baseline_readings: list[EvaluationReading] = []
    for case_id, problem_input, baseline_output in prepared_cases:
        reading = _normalize_reading(
            evaluate(case_id, deepcopy(problem_input), deepcopy(baseline_output))
        )
        baseline_readings.append(reading)
        if reading.passed is True:
            baseline_summary["passed"] += 1
        elif reading.passed is False:
            baseline_summary["failed"] += 1
        else:
            baseline_summary["unknown"] += 1

    by_mutation: dict[str, dict[str, int]] = {}
    for name, mutate_fn in prepared_mutations:
        counts = {
            "fits": 0,
            "caught": 0,
            "moved_worse": 0,
            "silent": 0,
            "scored_better": 0,
            "unknown": 0,
        }
        for (case_id, problem_input, baseline_output), base in zip(
            prepared_cases, baseline_readings
        ):
            mutated_output = mutate_fn(deepcopy(problem_input), deepcopy(baseline_output))
            if mutated_output is None:
                continue
            counts["fits"] += 1
            mut = _normalize_reading(
                evaluate(case_id, deepcopy(problem_input), deepcopy(mutated_output))
            )

            if base.passed is None or mut.passed is None:
                counts["unknown"] += 1
            elif base.passed is True and mut.passed is False:
                counts["caught"] += 1
            elif (base.passed is False and mut.passed is True) or (
                mut.passed == base.passed
                and base.score is not None
                and mut.score is not None
                and _score_improved(base.score, mut.score, higher_is_better)
            ):
                counts["scored_better"] += 1
            elif (
                mut.passed == base.passed
                and base.score is not None
                and mut.score is not None
                and _score_worsened(base.score, mut.score, higher_is_better)
            ):
                counts["moved_worse"] += 1
            else:
                counts["silent"] += 1

        by_mutation[name] = counts

    blind_mutations = [
        name
        for name, row in by_mutation.items()
        if (row["silent"] + row["scored_better"]) > 0
        and row["caught"] == 0
        and row["moved_worse"] == 0
    ]
    perverse_mutations = [
        name for name, row in by_mutation.items() if row["scored_better"] > 0
    ]
    unknown_mutations = [
        name for name, row in by_mutation.items() if row["unknown"] > 0
    ]

    return {
        "cases": len(prepared_cases),
        "baseline_summary": baseline_summary,
        "by_mutation": by_mutation,
        "blind_mutations": blind_mutations,
        "perverse_mutations": perverse_mutations,
        "unknown_mutations": unknown_mutations,
    }
