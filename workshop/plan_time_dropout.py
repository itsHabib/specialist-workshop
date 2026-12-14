"""Causal plan-time lifecycle simulator exposing cold-start vs. archive-hindsight gaps."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Mapping, Sequence


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


@dataclass(frozen=True)
class LifecycleStageSpec:
    """Project a record to a stage. A control must preserve the previous decision."""

    stage_id: str
    description: str
    projector: Callable[[Mapping[str, Any]], dict[str, Any]]
    is_archive_reference: bool = False
    expect_unchanged: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.stage_id, str) or not self.stage_id:
            raise ValueError("stage_id must be a non-empty string")
        if not callable(self.projector):
            raise TypeError("projector must be callable")
        if not isinstance(self.expect_unchanged, bool):
            raise TypeError("expect_unchanged must be a boolean")


@dataclass(frozen=True)
class PolicyStageOutcome:
    """Supply a canonical decision_key at every observation to track changes."""

    record_id: str
    correct: bool
    emitted_count: int
    expected_count: int
    false_veto: bool = False
    explicit_caveat: bool = False
    decision_key: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id:
            raise ValueError("record_id must be a non-empty string")
        if self.emitted_count < 0 or self.expected_count < 0:
            raise ValueError("emitted_count and expected_count must be >= 0")
        if self.decision_key is not None and (
            not isinstance(self.decision_key, str) or not self.decision_key.strip()
        ):
            raise ValueError("decision_key must be a non-empty string when supplied")

    @property
    def is_silent_suppression(self) -> bool:
        """Expected non-empty output dropped to zero without surfacing an explicit caveat."""
        return self.expected_count > 0 and self.emitted_count == 0 and not self.explicit_caveat


@dataclass(frozen=True)
class LifecycleStageReport:
    """Aggregated policy metrics at a single causal lifecycle stage."""

    stage_id: str
    description: str
    record_count: int
    accuracy_rate: float
    coverage_rate: float
    false_veto_rate: float
    silent_suppression_rate: float
    caveated_empty_rate: float
    accuracy_delta_vs_archive: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "description": self.description,
            "record_count": self.record_count,
            "accuracy_rate": self.accuracy_rate,
            "coverage_rate": self.coverage_rate,
            "false_veto_rate": self.false_veto_rate,
            "silent_suppression_rate": self.silent_suppression_rate,
            "caveated_empty_rate": self.caveated_empty_rate,
            "accuracy_delta_vs_archive": self.accuracy_delta_vs_archive,
        }


@dataclass(frozen=True)
class LifecycleTransitionReport:
    """Adjacent observations, with correctness changes counted among changed decisions."""

    from_stage: str
    to_stage: str
    expect_unchanged: bool
    record_count: int
    changed: int
    regressions: int
    recoveries: int
    reversals: int


@dataclass(frozen=True)
class CausalLifecycleReport:
    """Multi-stage causal evaluation comparing cold-start, partial, and archive states."""

    archive_stage_id: str
    stages: tuple[LifecycleStageReport, ...]
    worst_cold_start_drop: float
    max_silent_suppression_rate: float
    cold_start_safe: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)
    transitions: tuple[LifecycleTransitionReport, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        report = {
            "archive_stage_id": self.archive_stage_id,
            "stages": [s.to_dict() for s in self.stages],
            "worst_cold_start_drop": self.worst_cold_start_drop,
            "max_silent_suppression_rate": self.max_silent_suppression_rate,
            "cold_start_safe": self.cold_start_safe,
            "warnings": list(self.warnings),
        }
        if self.transitions:
            report["transitions"] = [asdict(t) for t in self.transitions]
        return report


def _paired_transitions(
    stages: Sequence[LifecycleStageSpec],
    outcomes: Mapping[str, list[PolicyStageOutcome]],
) -> tuple[LifecycleTransitionReport, ...]:
    """Reuse the scored observations without rerunning policies."""
    if not any(s.expect_unchanged for s in stages) and not any(
        row.decision_key is not None for rows in outcomes.values() for row in rows
    ):
        return ()

    # The simulator visits the same input records in the same order at each stage.
    ids = [row.record_id for row in outcomes[stages[0].stage_id]]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate record_id in paired observations")
    for stage_id, rows in outcomes.items():
        if [row.record_id for row in rows] != ids:
            raise ValueError(f"stage {stage_id!r} changed record_id for a paired observation")
        if any(row.decision_key is None for row in rows):
            raise ValueError(f"stage {stage_id!r} requires a decision_key for every record")

    previous_distinct: dict[str, str] = {}
    reports = []
    for before, after in zip(stages, stages[1:]):
        changed = regressions = recoveries = reversals = 0
        for old, new in zip(outcomes[before.stage_id], outcomes[after.stage_id], strict=True):
            if old.decision_key == new.decision_key:
                continue
            changed += 1
            regressions += int(old.correct and not new.correct)
            recoveries += int(not old.correct and new.correct)
            # A -> B -> B -> A counts once, on the return to A.
            reversals += int(previous_distinct.get(old.record_id) == new.decision_key)
            previous_distinct[old.record_id] = old.decision_key
        reports.append(LifecycleTransitionReport(
            from_stage=before.stage_id, to_stage=after.stage_id,
            expect_unchanged=after.expect_unchanged, record_count=len(ids),
            changed=changed, regressions=regressions, recoveries=recoveries, reversals=reversals,
        ))
    return tuple(reports)


def drop_keys_projector(
    keys_to_clear: Sequence[str],
    *,
    empty_value_factory: Callable[[], Any] | None = None,
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """Build a projector simulating cold start by stripping upstream context keys."""
    key_tuple = tuple(str(k) for k in keys_to_clear)

    def _project(record: Mapping[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(dict(record))
        for key in key_tuple:
            if empty_value_factory is not None:
                out[key] = empty_value_factory()
            elif key in out and isinstance(out[key], list):
                out[key] = []
            elif key in out and isinstance(out[key], dict):
                out[key] = {}
            else:
                out.pop(key, None)
        return out

    return _project


def prefix_phase_projector(
    history_key: str,
    phase_field: str,
    allowed_phases: Sequence[str],
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """Keep only upstream history entries whose phase appears in allowed_phases."""
    allowed = frozenset(str(p) for p in allowed_phases)

    def _project(record: Mapping[str, Any]) -> dict[str, Any]:
        out = copy.deepcopy(dict(record))
        raw = out.get(history_key)
        if isinstance(raw, list):
            out[history_key] = [
                item
                for item in raw
                if isinstance(item, Mapping) and str(item.get(phase_field, "")) in allowed
            ]
        return out

    return _project


class CausalPlanTimeStateSimulator:
    """Tests whether a policy trained/tuned on finished archives degrades on bare live sessions."""

    def __init__(
        self,
        *,
        max_cold_start_drop: float = 0.10,
        max_silent_suppression_rate: float = 0.05,
        max_false_veto_rate: float = 0.02,
    ) -> None:
        self.max_cold_start_drop = _finite(max_cold_start_drop, "max_cold_start_drop")
        self.max_silent_suppression_rate = _finite(
            max_silent_suppression_rate, "max_silent_suppression_rate"
        )
        self.max_false_veto_rate = _finite(max_false_veto_rate, "max_false_veto_rate")
        if (
            self.max_cold_start_drop < 0.0
            or self.max_silent_suppression_rate < 0.0
            or self.max_false_veto_rate < 0.0
        ):
            raise ValueError("thresholds must be >= 0")

    def evaluate(
        self,
        records: Sequence[Mapping[str, Any]],
        policy: Callable[[dict[str, Any]], Any],
        stages: Sequence[LifecycleStageSpec],
        scorer: Callable[[Mapping[str, Any], Any], PolicyStageOutcome],
    ) -> CausalLifecycleReport:
        if not records:
            raise ValueError("records must not be empty")
        if not stages:
            raise ValueError("stages must not be empty")
        if stages[0].expect_unchanged:
            raise ValueError("the first stage has no previous decision to compare")

        stage_ids = [s.stage_id for s in stages]
        if len(set(stage_ids)) != len(stage_ids):
            raise ValueError("LifecycleStageSpec.stage_id values must be unique")

        archive_specs = [s for s in stages if s.is_archive_reference]
        archive_id = (
            archive_specs[0].stage_id if archive_specs else stages[-1].stage_id
        )

        raw_metrics: dict[str, list[PolicyStageOutcome]] = {}
        for spec in stages:
            outcomes: list[PolicyStageOutcome] = []
            for rec in records:
                projected = spec.projector(rec)
                prediction = policy(projected)
                outcomes.append(scorer(rec, prediction))
            raw_metrics[spec.stage_id] = outcomes

        archive_outcomes = raw_metrics[archive_id]
        archive_acc = sum(1 for o in archive_outcomes if o.correct) / len(archive_outcomes)

        reports: list[LifecycleStageReport] = []
        warnings: list[str] = []
        worst_drop = 0.0
        max_silent = 0.0
        safe = True
        transitions = _paired_transitions(stages, raw_metrics)
        for transition in transitions:
            if transition.expect_unchanged and transition.changed:
                safe = False
                warnings.append(
                    f"stage {transition.to_stage!r} expected unchanged decisions after "
                    f"{transition.from_stage!r}, but {transition.changed}/{transition.record_count} changed"
                )

        for spec in stages:
            outcomes = raw_metrics[spec.stage_id]
            n = len(outcomes)
            acc = sum(1 for o in outcomes if o.correct) / n
            cov_denom = sum(1 for o in outcomes if o.expected_count > 0)
            cov = (
                sum(1 for o in outcomes if o.expected_count > 0 and o.emitted_count > 0)
                / cov_denom
                if cov_denom > 0
                else 1.0
            )
            fv = sum(1 for o in outcomes if o.false_veto) / n
            silent = sum(1 for o in outcomes if o.is_silent_suppression) / n
            caveated_empty = (
                sum(
                    1
                    for o in outcomes
                    if o.expected_count > 0 and o.emitted_count == 0 and o.explicit_caveat
                )
                / n
            )
            delta = acc - archive_acc
            if spec.stage_id != archive_id:
                drop = max(0.0, archive_acc - acc)
                worst_drop = max(worst_drop, drop)
                max_silent = max(max_silent, silent)
                if silent > self.max_silent_suppression_rate + 1e-12:
                    safe = False
                    warnings.append(
                        f"stage {spec.stage_id!r} silently suppresses "
                        f"{silent:.1%} of expected outputs without caveats"
                    )
                if drop > self.max_cold_start_drop + 1e-12:
                    safe = False
                    warnings.append(
                        f"stage {spec.stage_id!r} drops {drop:.1%} accuracy vs archive {archive_id!r}"
                    )
                if fv > self.max_false_veto_rate + 1e-12:
                    safe = False
                    warnings.append(
                        f"stage {spec.stage_id!r} exceeds false-veto bar ({fv:.1%})"
                    )

            reports.append(
                LifecycleStageReport(
                    stage_id=spec.stage_id,
                    description=spec.description,
                    record_count=n,
                    accuracy_rate=acc,
                    coverage_rate=cov,
                    false_veto_rate=fv,
                    silent_suppression_rate=silent,
                    caveated_empty_rate=caveated_empty,
                    accuracy_delta_vs_archive=delta,
                )
            )

        return CausalLifecycleReport(
            archive_stage_id=archive_id,
            stages=tuple(reports),
            worst_cold_start_drop=worst_drop,
            max_silent_suppression_rate=max_silent,
            cold_start_safe=safe,
            warnings=tuple(warnings),
            transitions=transitions,
        )


def evaluate_causal_lifecycle(
    records: Sequence[Mapping[str, Any]],
    policy: Callable[[dict[str, Any]], Any],
    stages: Sequence[LifecycleStageSpec],
    scorer: Callable[[Mapping[str, Any], Any], PolicyStageOutcome],
    *,
    max_cold_start_drop: float = 0.10,
    max_silent_suppression_rate: float = 0.05,
    max_false_veto_rate: float = 0.02,
) -> CausalLifecycleReport:
    """Convenience wrapper for CausalPlanTimeStateSimulator.evaluate."""
    sim = CausalPlanTimeStateSimulator(
        max_cold_start_drop=max_cold_start_drop,
        max_silent_suppression_rate=max_silent_suppression_rate,
        max_false_veto_rate=max_false_veto_rate,
    )
    return sim.evaluate(records, policy, stages, scorer)
