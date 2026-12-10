"""Feasibility-first vs. habit-agreement scorecard with group-level bootstrap intervals."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any, Mapping, Sequence


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _positive(value: Any, name: str) -> float:
    out = _finite(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return out


def _non_negative(value: Any, name: str) -> float:
    out = _finite(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return out


@dataclass(frozen=True)
class FeasibilityObservation:
    """Single evaluated decision separating hard feasibility, cost, and human habit."""

    record_id: str
    group_id: str
    ground_truth_action: str
    proposed_action: str | None
    ground_truth_blocked: bool
    proposed_feasible: bool
    weight: float = 1.0
    baseline_cost: float = 1.0
    proposed_cost: float = 1.0
    equivalent_actions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id:
            raise ValueError("record_id must be a non-empty string")
        if not isinstance(self.group_id, str) or not self.group_id:
            raise ValueError("group_id must be a non-empty string")
        if not isinstance(self.ground_truth_action, str) or not self.ground_truth_action:
            raise ValueError("ground_truth_action must be a non-empty string")
        _positive(self.weight, "weight")
        _non_negative(self.baseline_cost, "baseline_cost")
        _non_negative(self.proposed_cost, "proposed_cost")
        if not isinstance(self.ground_truth_blocked, bool):
            raise TypeError("ground_truth_blocked must be bool")
        if not isinstance(self.proposed_feasible, bool):
            raise TypeError("proposed_feasible must be bool")

    @property
    def is_exact_agreement(self) -> bool:
        return self.proposed_action is not None and self.proposed_action == self.ground_truth_action

    @property
    def is_equivalent_agreement(self) -> bool:
        if self.is_exact_agreement:
            return True
        if self.proposed_action is None:
            return False
        return self.proposed_action in self.equivalent_actions


@dataclass(frozen=True)
class FeasibilityGateReport:
    """Dual-axis evaluation separating hard feasibility defects from habit agreement."""

    record_count: int
    group_count: int
    false_veto_rate_weighted: float
    false_veto_rate_unweighted: float
    proposed_infeasible_rate_weighted: float
    abstention_rate_weighted: float
    median_cost_ratio: float
    total_cost_ratio: float
    exact_habit_agreement_weighted: float
    equivalent_habit_agreement_weighted: float
    passes_feasibility_gate: bool
    passes_cost_gate: bool
    passed_all_gates: bool
    failed_gates: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_count": self.record_count,
            "group_count": self.group_count,
            "feasibility": {
                "false_veto_rate_weighted": self.false_veto_rate_weighted,
                "false_veto_rate_unweighted": self.false_veto_rate_unweighted,
                "proposed_infeasible_rate_weighted": self.proposed_infeasible_rate_weighted,
                "abstention_rate_weighted": self.abstention_rate_weighted,
                "passed": self.passes_feasibility_gate,
            },
            "cost": {
                "median_cost_ratio": self.median_cost_ratio,
                "total_cost_ratio": self.total_cost_ratio,
                "passed": self.passes_cost_gate,
            },
            "habit_agreement_diagnostic": {
                "exact_weighted": self.exact_habit_agreement_weighted,
                "equivalent_weighted": self.equivalent_habit_agreement_weighted,
            },
            "passed_all_gates": self.passed_all_gates,
            "failed_gates": list(self.failed_gates),
        }


@dataclass(frozen=True)
class PairedFeasibilityComparison:
    """Group-bootstrapped paired comparison between a baseline and candidate policy."""

    baseline: FeasibilityGateReport
    candidate: FeasibilityGateReport
    group_count: int
    false_veto_delta: float
    false_veto_ci: tuple[float, float]
    habit_agreement_delta: float
    habit_agreement_ci: tuple[float, float]
    better_groups: int
    worse_groups: int
    tied_groups: int
    candidate_promoted: bool
    rejection_reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "group_count": self.group_count,
            "false_veto_delta": self.false_veto_delta,
            "false_veto_ci": list(self.false_veto_ci),
            "habit_agreement_delta": self.habit_agreement_delta,
            "habit_agreement_ci": list(self.habit_agreement_ci),
            "better_groups": self.better_groups,
            "worse_groups": self.worse_groups,
            "tied_groups": self.tied_groups,
            "candidate_promoted": self.candidate_promoted,
            "rejection_reasons": list(self.rejection_reasons),
        }


def _median(values: Sequence[float]) -> float:
    if not values:
        return 1.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


class FeasibilityVsHabitScorecard:
    """Grade policies on hard feasibility first, resource cost second, habit third.

    A candidate can never trade away hard feasibility (blocking valid ground-truth
    actions or emitting infeasible actions) for higher human-habit mimicry.
    """

    def __init__(
        self,
        *,
        max_false_veto_rate: float = 0.02,
        max_infeasible_rate: float = 0.0,
        max_cost_ratio: float = 1.15,
    ) -> None:
        self.max_false_veto_rate = _non_negative(max_false_veto_rate, "max_false_veto_rate")
        self.max_infeasible_rate = _non_negative(max_infeasible_rate, "max_infeasible_rate")
        self.max_cost_ratio = _positive(max_cost_ratio, "max_cost_ratio")

    def evaluate(
        self,
        observations: Sequence[FeasibilityObservation],
    ) -> FeasibilityGateReport:
        if not observations:
            raise ValueError("observations must not be empty")

        total_w = sum(obs.weight for obs in observations)
        groups = {obs.group_id for obs in observations}

        false_veto_w = sum(obs.weight for obs in observations if obs.ground_truth_blocked)
        false_veto_count = sum(1 for obs in observations if obs.ground_truth_blocked)
        infeasible_w = sum(
            obs.weight
            for obs in observations
            if obs.proposed_action is not None and not obs.proposed_feasible
        )
        abstain_w = sum(obs.weight for obs in observations if obs.proposed_action is None)

        exact_w = sum(obs.weight for obs in observations if obs.is_exact_agreement)
        equiv_w = sum(obs.weight for obs in observations if obs.is_equivalent_agreement)

        ratios: list[float] = []
        total_base_cost = 0.0
        total_prop_cost = 0.0
        for obs in observations:
            total_base_cost += obs.baseline_cost
            total_prop_cost += obs.proposed_cost
            if obs.baseline_cost > 0.0:
                ratios.append(obs.proposed_cost / obs.baseline_cost)

        false_veto_rate_w = false_veto_w / total_w
        false_veto_rate_u = false_veto_count / len(observations)
        infeasible_rate_w = infeasible_w / total_w
        abstain_rate_w = abstain_w / total_w
        exact_rate_w = exact_w / total_w
        equiv_rate_w = equiv_w / total_w

        median_ratio = _median(ratios)
        total_ratio = (
            total_prop_cost / total_base_cost if total_base_cost > 0.0 else 1.0
        )

        failed: list[str] = []
        passes_feas = True
        if false_veto_rate_w > self.max_false_veto_rate + 1e-12:
            passes_feas = False
            failed.append("false_veto_rate_exceeded")
        if infeasible_rate_w > self.max_infeasible_rate + 1e-12:
            passes_feas = False
            failed.append("proposed_infeasible_rate_exceeded")

        passes_cost = True
        if total_ratio > self.max_cost_ratio + 1e-12:
            passes_cost = False
            failed.append("total_cost_ratio_exceeded")

        return FeasibilityGateReport(
            record_count=len(observations),
            group_count=len(groups),
            false_veto_rate_weighted=false_veto_rate_w,
            false_veto_rate_unweighted=false_veto_rate_u,
            proposed_infeasible_rate_weighted=infeasible_rate_w,
            abstention_rate_weighted=abstain_rate_w,
            median_cost_ratio=median_ratio,
            total_cost_ratio=total_ratio,
            exact_habit_agreement_weighted=exact_rate_w,
            equivalent_habit_agreement_weighted=equiv_rate_w,
            passes_feasibility_gate=passes_feas,
            passes_cost_gate=passes_cost,
            passed_all_gates=passes_feas and passes_cost,
            failed_gates=tuple(failed),
        )

    def compare(
        self,
        baseline_observations: Sequence[FeasibilityObservation],
        candidate_observations: Sequence[FeasibilityObservation],
        *,
        n_resamples: int = 1000,
        seed: int = 0,
        require_positive_agreement_ci: bool = False,
    ) -> PairedFeasibilityComparison:
        if n_resamples < 50:
            raise ValueError("n_resamples must be >= 50")
        base_by_id: dict[str, FeasibilityObservation] = {
            obs.record_id: obs for obs in baseline_observations
        }
        cand_by_id: dict[str, FeasibilityObservation] = {
            obs.record_id: obs for obs in candidate_observations
        }
        if len(base_by_id) != len(baseline_observations) or len(cand_by_id) != len(
            candidate_observations
        ):
            raise ValueError("record_id values must be unique within each arm")
        if set(base_by_id.keys()) != set(cand_by_id.keys()):
            raise ValueError("baseline and candidate must evaluate identical record_ids")

        base_report = self.evaluate(baseline_observations)
        cand_report = self.evaluate(candidate_observations)

        # Group paired records by group_id for cluster bootstrap.
        by_group: dict[str, list[tuple[FeasibilityObservation, FeasibilityObservation]]] = {}
        for rid in sorted(base_by_id.keys()):
            b_obs = base_by_id[rid]
            c_obs = cand_by_id[rid]
            if b_obs.group_id != c_obs.group_id:
                raise ValueError(f"group_id mismatch for record {rid!r}")
            by_group.setdefault(b_obs.group_id, []).append((b_obs, c_obs))

        group_ids = sorted(by_group.keys())
        group_stats: list[tuple[float, float, float, float, float]] = []
        better = 0
        worse = 0
        tied = 0
        for gid in group_ids:
            pairs = by_group[gid]
            gw = sum(b.weight for b, _ in pairs)
            b_veto = sum(b.weight for b, _ in pairs if b.ground_truth_blocked)
            c_veto = sum(c.weight for _, c in pairs if c.ground_truth_blocked)
            b_agree = sum(b.weight for b, _ in pairs if b.is_equivalent_agreement)
            c_agree = sum(c.weight for _, c in pairs if c.is_equivalent_agreement)
            group_stats.append((gw, b_veto, c_veto, b_agree, c_agree))

            veto_diff = (c_veto - b_veto) / gw
            agree_diff = (c_agree - b_agree) / gw
            # Group wins if feasibility improves or stays equal while agreement improves.
            if veto_diff < -1e-12 or (abs(veto_diff) <= 1e-12 and agree_diff > 1e-12):
                better += 1
            elif veto_diff > 1e-12 or (abs(veto_diff) <= 1e-12 and agree_diff < -1e-12):
                worse += 1
            else:
                tied += 1

        rng = random.Random(seed)
        veto_deltas: list[float] = []
        agree_deltas: list[float] = []
        n_groups = len(group_stats)
        for _ in range(n_resamples):
            sw = 0.0
            sbv = 0.0
            scv = 0.0
            sba = 0.0
            sca = 0.0
            for _ in range(n_groups):
                gw, bv, cv, ba, ca = group_stats[rng.randrange(n_groups)]
                sw += gw
                sbv += bv
                scv += cv
                sba += ba
                sca += ca
            veto_deltas.append((scv - sbv) / sw)
            agree_deltas.append((sca - sba) / sw)

        veto_deltas.sort()
        agree_deltas.sort()
        veto_ci = (_percentile(veto_deltas, 0.025), _percentile(veto_deltas, 0.975))
        agree_ci = (_percentile(agree_deltas, 0.025), _percentile(agree_deltas, 0.975))

        veto_delta = (
            cand_report.false_veto_rate_weighted - base_report.false_veto_rate_weighted
        )
        agree_delta = (
            cand_report.equivalent_habit_agreement_weighted
            - base_report.equivalent_habit_agreement_weighted
        )

        reasons: list[str] = []
        if not cand_report.passes_feasibility_gate:
            reasons.append("candidate_failed_feasibility_gate")
        if not cand_report.passes_cost_gate:
            reasons.append("candidate_failed_cost_gate")
        if veto_ci[0] > 1e-12:
            reasons.append("candidate_significantly_worsens_false_vetoes")
        if require_positive_agreement_ci and agree_ci[0] <= 0.0:
            reasons.append("habit_agreement_ci_crosses_zero")
        if worse > better and veto_delta >= -1e-12:
            reasons.append("more_groups_worse_than_better")

        return PairedFeasibilityComparison(
            baseline=base_report,
            candidate=cand_report,
            group_count=n_groups,
            false_veto_delta=veto_delta,
            false_veto_ci=veto_ci,
            habit_agreement_delta=agree_delta,
            habit_agreement_ci=agree_ci,
            better_groups=better,
            worse_groups=worse,
            tied_groups=tied,
            candidate_promoted=len(reasons) == 0,
            rejection_reasons=tuple(reasons),
        )


def evaluate_feasibility_and_agreement(
    observations: Sequence[FeasibilityObservation | Mapping[str, Any]],
    *,
    max_false_veto_rate: float = 0.02,
    max_infeasible_rate: float = 0.0,
    max_cost_ratio: float = 1.15,
) -> FeasibilityGateReport:
    """Convenience entry point accepting dataclasses or plain dictionaries."""
    normalized: list[FeasibilityObservation] = []
    for item in observations:
        if isinstance(item, FeasibilityObservation):
            normalized.append(item)
        elif isinstance(item, Mapping):
            eq = item.get("equivalent_actions", ())
            normalized.append(
                FeasibilityObservation(
                    record_id=str(item["record_id"]),
                    group_id=str(item["group_id"]),
                    ground_truth_action=str(item["ground_truth_action"]),
                    proposed_action=(
                        None
                        if item.get("proposed_action") is None
                        else str(item["proposed_action"])
                    ),
                    ground_truth_blocked=bool(item["ground_truth_blocked"]),
                    proposed_feasible=bool(item["proposed_feasible"]),
                    weight=float(item.get("weight", 1.0)),
                    baseline_cost=float(item.get("baseline_cost", 1.0)),
                    proposed_cost=float(item.get("proposed_cost", 1.0)),
                    equivalent_actions=tuple(str(x) for x in eq),
                )
            )
        else:
            raise TypeError(f"Unsupported observation type: {type(item).__name__}")
    scorecard = FeasibilityVsHabitScorecard(
        max_false_veto_rate=max_false_veto_rate,
        max_infeasible_rate=max_infeasible_rate,
        max_cost_ratio=max_cost_ratio,
    )
    return scorecard.evaluate(normalized)
