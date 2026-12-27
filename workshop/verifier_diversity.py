"""Second-check evidence, conditional error overlap, and latency-frontier audit.

Answers when stacking a second check C2 on top of a primary check C1 adds genuine
new evidence versus burning latency on correlated blind spots or vetoing valid items.
Uses only the Python standard library and integrates directly with
``workshop.decision_cost`` for asymmetric cutoff and interval cost auditing.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import math
import random
from typing import Any

from workshop import decision_cost

VERDICT_ADD_AND_GATE = "ADD_AND_GATE"
VERDICT_ADD_OR_ESCALATE = "ADD_OR_ESCALATE"
VERDICT_REDUNDANT_DROP = "REDUNDANT_DROP"
VERDICT_HARMFUL_VETO = "HARMFUL_VETO"

ALL_SECOND_CHECK_VERDICTS: tuple[str, ...] = (
    VERDICT_ADD_AND_GATE,
    VERDICT_ADD_OR_ESCALATE,
    VERDICT_REDUNDANT_DROP,
    VERDICT_HARMFUL_VETO,
)

POLICY_C1_ONLY = "C1_ONLY"
POLICY_C2_ONLY = "C2_ONLY"
POLICY_AND_GATE = "AND_GATE"
POLICY_OR_ESCALATE = "OR_ESCALATE"

_VALID_PROPOSED_MODES: frozenset[str] = frozenset({"auto", "and_gate", "or_escalate"})
_VALID_SCORE_COMBINATIONS: frozenset[str] = frozenset(
    {"min", "max", "mean", "product", "noisy_or"}
)


def _to_finite_float(value: Any, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite number")
    try:
        as_float = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite IEEE-754 number") from exc
    if not math.isfinite(as_float):
        raise ValueError(f"{label} must be a finite number")
    return 0.0 if as_float == 0.0 else as_float


def _validate_binary_label(value: Any, label: str = "y") -> int:
    if type(value) is not int or value not in (0, 1):
        raise ValueError(f"{label} must be integer 0 or 1")
    return value


def _validate_check_value(value: Any, label: str) -> float:
    as_float = _to_finite_float(value, label)
    if not (0.0 <= as_float <= 1.0):
        raise ValueError(f"{label} must be a finite int or float in [0.0, 1.0]")
    return as_float


def _validate_threshold(value: Any, label: str) -> float:
    as_float = _to_finite_float(value, label)
    if not (0.0 <= as_float <= 1.0):
        raise ValueError(f"{label} must be a finite number in [0.0, 1.0]")
    return as_float


def _validate_positive_finite(value: Any, label: str) -> float:
    as_float = _to_finite_float(value, label)
    if as_float <= 0.0:
        raise ValueError(f"{label} must be a finite number > 0")
    return as_float


def _validate_non_negative_finite(value: Any, label: str) -> float:
    as_float = _to_finite_float(value, label)
    if as_float < 0.0:
        raise ValueError(f"{label} must be a finite number >= 0")
    return as_float


def _validate_confidence(value: Any) -> float:
    as_float = _to_finite_float(value, "confidence")
    if not (0.0 < as_float < 1.0):
        raise ValueError("confidence must be a finite number strictly between 0.0 and 1.0")
    return as_float


def _validate_group_id(value: Any) -> str | int:
    if type(value) is int:
        return value
    if type(value) is str and value.strip():
        return value
    raise ValueError("group_id must be a non-empty string or integer")


def _ratio_to_exact_fraction(ratio: float | int) -> Fraction:
    r_float = _validate_positive_finite(ratio, "fp_fn_ratio")
    if not math.isfinite(1.0 + r_float):
        raise ValueError("fp_fn_ratio is too large for finite IEEE-754 cost scaling")
    frac = Fraction(str(ratio))
    if frac <= 0:
        raise ValueError("fp_fn_ratio must be > 0")
    try:
        as_f = float(frac)
    except OverflowError as exc:
        raise ValueError("fp_fn_ratio overflows IEEE-754 float") from exc
    if not math.isfinite(as_f) or not math.isfinite(1.0 + as_f):
        raise ValueError("fp_fn_ratio is too large for finite IEEE-754 cost scaling")
    return frac


def _validate_latency_budget(
    latency_c1_ms: Any,
    latency_c2_ms: Any,
    latency_cost_per_ms: Any,
    max_extra_latency_ms: Any,
    min_net_gain: Any,
) -> tuple[float, float, float, float | None, float]:
    l1 = _validate_non_negative_finite(latency_c1_ms, "latency_c1_ms")
    l2 = _validate_non_negative_finite(latency_c2_ms, "latency_c2_ms")
    if not math.isfinite(l1 + l2):
        raise ValueError("latency_c1_ms + latency_c2_ms must be a finite IEEE-754 number")
    lat_cost = _validate_non_negative_finite(latency_cost_per_ms, "latency_cost_per_ms")
    if not math.isfinite(lat_cost * (l1 + l2)):
        raise ValueError(
            "latency_cost_per_ms * (latency_c1_ms + latency_c2_ms) must be a finite IEEE-754 number"
        )
    max_extra = (
        None
        if max_extra_latency_ms is None
        else _validate_non_negative_finite(max_extra_latency_ms, "max_extra_latency_ms")
    )
    min_gain = _validate_non_negative_finite(min_net_gain, "min_net_gain")
    return l1, l2, lat_cost, max_extra, min_gain


def _fraction_or_none_to_float(value: Fraction | float | None) -> float | None:
    if value is None:
        return None
    return float(value)


def _sample_binomial(rng: random.Random, n: int, p: float) -> int:
    """Draw exact Binomial(n, p) using stdlib C binomialvariate with pure-stdlib fallback."""
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    if hasattr(rng, "binomialvariate"):
        return rng.binomialvariate(n, p)
    hits = 0
    rand = rng.random
    for _ in range(n):
        if rand() < p:
            hits += 1
    return hits


def _quantile_sorted(sorted_values: Sequence[float], q: float) -> float:
    count = len(sorted_values)
    if count == 0:
        return 0.0
    if count == 1:
        return sorted_values[0]
    pos = q * (count - 1)
    lo = int(pos)
    hi = min(lo + 1, count - 1)
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    lo_val = sorted_values[lo]
    hi_val = sorted_values[hi]
    if (lo_val >= 0.0 and hi_val >= 0.0) or (lo_val <= 0.0 and hi_val <= 0.0):
        return lo_val + (hi_val - lo_val) * frac
    return lo_val * (1.0 - frac) + hi_val * frac


@dataclass(frozen=True)
class PairedCheckObservation:
    """Single paired binary ground-truth label and check readings (y, c1, c2)."""

    y: int
    c1: int | float
    c2: int | float
    group_id: str | int | None = None

    def __post_init__(self) -> None:
        _validate_binary_label(self.y, "y")
        _validate_check_value(self.c1, "c1")
        _validate_check_value(self.c2, "c2")
        if self.group_id is not None:
            _validate_group_id(self.group_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "y": self.y,
            "c1": self.c1,
            "c2": self.c2,
            "group_id": self.group_id,
        }


@dataclass(frozen=True)
class ContingencyCube2x2x2:
    """Exact 2x2x2 sufficiency counts n_{y, c1_hat, c2_hat} over {0, 1}^3."""

    n000: int
    n001: int
    n010: int
    n011: int
    n100: int
    n101: int
    n110: int
    n111: int

    def __post_init__(self) -> None:
        for field_name in ("n000", "n001", "n010", "n011", "n100", "n101", "n110", "n111"):
            val = getattr(self, field_name)
            if type(val) is not int or val < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")

    @property
    def total(self) -> int:
        return (
            self.n000
            + self.n001
            + self.n010
            + self.n011
            + self.n100
            + self.n101
            + self.n110
            + self.n111
        )

    @property
    def n_neg(self) -> int:
        return self.n000 + self.n001 + self.n010 + self.n011

    @property
    def n_pos(self) -> int:
        return self.n100 + self.n101 + self.n110 + self.n111

    @property
    def c1_positives(self) -> int:
        return self.n010 + self.n011 + self.n110 + self.n111

    @property
    def c1_negatives(self) -> int:
        return self.n000 + self.n001 + self.n100 + self.n101

    @property
    def c2_positives(self) -> int:
        return self.n001 + self.n011 + self.n101 + self.n111

    @property
    def c2_negatives(self) -> int:
        return self.n000 + self.n010 + self.n100 + self.n110

    def count(self, y: int, c1_hat: int, c2_hat: int) -> int:
        _validate_binary_label(y, "y")
        _validate_binary_label(c1_hat, "c1_hat")
        _validate_binary_label(c2_hat, "c2_hat")
        return self.as_tuple()[(y << 2) | (c1_hat << 1) | c2_hat]

    def as_tuple(self) -> tuple[int, int, int, int, int, int, int, int]:
        return (
            self.n000,
            self.n001,
            self.n010,
            self.n011,
            self.n100,
            self.n101,
            self.n110,
            self.n111,
        )

    def as_cell_dict(self) -> dict[str, int]:
        return {
            "000": self.n000,
            "001": self.n001,
            "010": self.n010,
            "011": self.n011,
            "100": self.n100,
            "101": self.n101,
            "110": self.n110,
            "111": self.n111,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "n_neg": self.n_neg,
            "n_pos": self.n_pos,
            "c1_positives": self.c1_positives,
            "c1_negatives": self.c1_negatives,
            "c2_positives": self.c2_positives,
            "c2_negatives": self.c2_negatives,
            "cells": self.as_cell_dict(),
        }


@dataclass(frozen=True)
class ErrorCorrelationAudit:
    """Conditional error overlap and naive-independence illusion diagnostics."""

    n: int
    errors_c1: int
    errors_c2: int
    joint_errors: int
    error_rate_c1: float
    error_rate_c2: float
    accuracy_c1: float
    accuracy_c2: float
    agreement_rate: float
    disagreement_rate: float
    naive_independent_joint_error: float
    empirical_joint_error: float
    excess_joint_error: float
    independence_inflation_ratio: float | None
    conditional_error_overlap: float | None
    reverse_conditional_error_overlap: float | None
    fp_conditional_overlap: float | None
    fn_conditional_overlap: float | None
    error_phi_correlation: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "errors_c1": self.errors_c1,
            "errors_c2": self.errors_c2,
            "joint_errors": self.joint_errors,
            "error_rate_c1": self.error_rate_c1,
            "error_rate_c2": self.error_rate_c2,
            "accuracy_c1": self.accuracy_c1,
            "accuracy_c2": self.accuracy_c2,
            "agreement_rate": self.agreement_rate,
            "disagreement_rate": self.disagreement_rate,
            "naive_independent_joint_error": self.naive_independent_joint_error,
            "empirical_joint_error": self.empirical_joint_error,
            "excess_joint_error": self.excess_joint_error,
            "independence_inflation_ratio": self.independence_inflation_ratio,
            "conditional_error_overlap": self.conditional_error_overlap,
            "reverse_conditional_error_overlap": self.reverse_conditional_error_overlap,
            "fp_conditional_overlap": self.fp_conditional_overlap,
            "fn_conditional_overlap": self.fn_conditional_overlap,
            "error_phi_correlation": self.error_phi_correlation,
        }


@dataclass(frozen=True)
class ConditionalInformationAudit:
    """Exact empirical plug-in Shannon entropies and conditional mutual information in bits."""

    h_y: float
    h_y_given_c1: float
    h_y_given_c2: float
    h_y_given_c1_c2: float
    mi_y_c1: float
    mi_y_c2: float
    cmi_y_c2_given_c1: float
    joint_mi_y_c1_c2: float
    normalized_cmi: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "h_y": self.h_y,
            "h_y_given_c1": self.h_y_given_c1,
            "h_y_given_c2": self.h_y_given_c2,
            "h_y_given_c1_c2": self.h_y_given_c1_c2,
            "mi_y_c1": self.mi_y_c1,
            "mi_y_c2": self.mi_y_c2,
            "cmi_y_c2_given_c1": self.cmi_y_c2_given_c1,
            "joint_mi_y_c1_c2": self.joint_mi_y_c1_c2,
            "normalized_cmi": self.normalized_cmi,
        }


@dataclass(frozen=True)
class AsymmetricCostPoint:
    """Decision cost comparison at a single FP/FN asymmetric cost ratio r = c_FP / c_FN."""

    fp_fn_ratio: float
    normalized_threshold: float
    baseline_cost: float
    policy_cost: float
    delta_cost: float
    cost_gain: float
    raw_baseline_cost: float
    raw_policy_cost: float
    raw_delta_cost: float
    raw_cost_gain: float
    fixed_errors: int
    broken_errors: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "fp_fn_ratio": self.fp_fn_ratio,
            "normalized_threshold": self.normalized_threshold,
            "baseline_cost": self.baseline_cost,
            "policy_cost": self.policy_cost,
            "delta_cost": self.delta_cost,
            "cost_gain": self.cost_gain,
            "raw_baseline_cost": self.raw_baseline_cost,
            "raw_policy_cost": self.raw_policy_cost,
            "raw_delta_cost": self.raw_delta_cost,
            "raw_cost_gain": self.raw_cost_gain,
            "fixed_errors": self.fixed_errors,
            "broken_errors": self.broken_errors,
        }


@dataclass(frozen=True)
class PolicyCostAudit:
    """Net rescued vs. newly broken audit and decision_cost curve for a composite policy."""

    policy: str
    rescued: int
    newly_broken: int
    net_rescued: int
    rescued_rate: float
    newly_broken_rate: float
    net_rescued_rate: float
    target_cost: AsymmetricCostPoint
    ratio_curve: tuple[AsymmetricCostPoint, ...]
    window_low_threshold: float
    window_high_threshold: float
    window_worst_gain: float
    window_witness_threshold: float | None
    window_witness_fp_fn_ratio: float | None
    integrated_gain: float
    min_profitable_fp_fn_ratio: float | None
    max_profitable_fp_fn_ratio: float | None
    always_profitable: bool
    never_profitable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "rescued": self.rescued,
            "newly_broken": self.newly_broken,
            "net_rescued": self.net_rescued,
            "rescued_rate": self.rescued_rate,
            "newly_broken_rate": self.newly_broken_rate,
            "net_rescued_rate": self.net_rescued_rate,
            "target_cost": self.target_cost.to_dict(),
            "ratio_curve": [pt.to_dict() for pt in self.ratio_curve],
            "window_low_threshold": self.window_low_threshold,
            "window_high_threshold": self.window_high_threshold,
            "window_worst_gain": self.window_worst_gain,
            "window_witness_threshold": self.window_witness_threshold,
            "window_witness_fp_fn_ratio": self.window_witness_fp_fn_ratio,
            "integrated_gain": self.integrated_gain,
            "min_profitable_fp_fn_ratio": self.min_profitable_fp_fn_ratio,
            "max_profitable_fp_fn_ratio": self.max_profitable_fp_fn_ratio,
            "always_profitable": self.always_profitable,
            "never_profitable": self.never_profitable,
        }


@dataclass(frozen=True)
class BootstrapEstimate:
    """Distribution-free paired bootstrap interval and positive-gain probability."""

    point_estimate: float
    mean: float
    ci_low: float
    ci_high: float
    prob_positive: float
    confidence: float
    n_resamples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_estimate": self.point_estimate,
            "mean": self.mean,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "prob_positive": self.prob_positive,
            "confidence": self.confidence,
            "n_resamples": self.n_resamples,
        }


@dataclass(frozen=True)
class PolicyBootstrapAudit:
    """Paired bootstrap confidence bounds for net rescued decisions and cost gain."""

    policy: str
    net_rescued_decisions: BootstrapEstimate
    net_rescued_rate: BootstrapEstimate
    cost_gain: BootstrapEstimate
    raw_cost_gain: BootstrapEstimate
    resampling_unit: str
    unit_count: int
    seed: int
    n_resamples: int
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "net_rescued_decisions": self.net_rescued_decisions.to_dict(),
            "net_rescued_rate": self.net_rescued_rate.to_dict(),
            "cost_gain": self.cost_gain.to_dict(),
            "raw_cost_gain": self.raw_cost_gain.to_dict(),
            "resampling_unit": self.resampling_unit,
            "unit_count": self.unit_count,
            "seed": self.seed,
            "n_resamples": self.n_resamples,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class FrontierPolicyPoint:
    """Cost and sequential selective-invocation latency coordinate for one policy."""

    policy: str
    policy_cost: float
    cost_gain_vs_c1: float
    invocation_rate_c2: float
    expected_latency_ms: float
    extra_latency_ms: float
    within_latency_cap: bool
    net_utility_vs_c1: float
    pareto_optimal: bool
    dominated_by: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "policy_cost": self.policy_cost,
            "cost_gain_vs_c1": self.cost_gain_vs_c1,
            "invocation_rate_c2": self.invocation_rate_c2,
            "expected_latency_ms": self.expected_latency_ms,
            "extra_latency_ms": self.extra_latency_ms,
            "within_latency_cap": self.within_latency_cap,
            "net_utility_vs_c1": self.net_utility_vs_c1,
            "pareto_optimal": self.pareto_optimal,
            "dominated_by": list(self.dominated_by),
        }


@dataclass(frozen=True)
class LatencyFrontierAudit:
    """Pareto dominance over (policy_cost, expected_latency_ms) and deployment verdict."""

    latency_c1_ms: float
    latency_c2_ms: float
    latency_cost_per_ms: float
    max_extra_latency_ms: float | None
    min_net_gain: float
    require_ci_positive: bool
    proposed_mode: str
    policies: tuple[FrontierPolicyPoint, ...]
    pareto_frontier: tuple[str, ...]
    selected_policy: str
    verdict: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "latency_c1_ms": self.latency_c1_ms,
            "latency_c2_ms": self.latency_c2_ms,
            "latency_cost_per_ms": self.latency_cost_per_ms,
            "max_extra_latency_ms": self.max_extra_latency_ms,
            "min_net_gain": self.min_net_gain,
            "require_ci_positive": self.require_ci_positive,
            "proposed_mode": self.proposed_mode,
            "policies": [p.to_dict() for p in self.policies],
            "pareto_frontier": list(self.pareto_frontier),
            "selected_policy": self.selected_policy,
            "verdict": self.verdict,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class SecondCheckEvidenceReport:
    """Complete evidence report deciding whether a second check earns its place."""

    n: int
    group_count: int | None
    threshold_c1: float
    threshold_c2: float
    fp_fn_ratio: float
    cube: ContingencyCube2x2x2
    correlation: ErrorCorrelationAudit
    information: ConditionalInformationAudit
    and_gate_cost: PolicyCostAudit
    or_escalate_cost: PolicyCostAudit
    and_gate_bootstrap: PolicyBootstrapAudit
    or_escalate_bootstrap: PolicyBootstrapAudit
    frontier: LatencyFrontierAudit
    verdict: str
    selected_policy: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "group_count": self.group_count,
            "threshold_c1": self.threshold_c1,
            "threshold_c2": self.threshold_c2,
            "fp_fn_ratio": self.fp_fn_ratio,
            "verdict": self.verdict,
            "selected_policy": self.selected_policy,
            "cube": self.cube.to_dict(),
            "correlation": self.correlation.to_dict(),
            "information": self.information.to_dict(),
            "and_gate_cost": self.and_gate_cost.to_dict(),
            "or_escalate_cost": self.or_escalate_cost.to_dict(),
            "and_gate_bootstrap": self.and_gate_bootstrap.to_dict(),
            "or_escalate_bootstrap": self.or_escalate_bootstrap.to_dict(),
            "frontier": self.frontier.to_dict(),
        }


def _normalize_observations(
    observations: Iterable[Any] | None = None,
    check1: Sequence[int | float] | None = None,
    check2: Sequence[int | float] | None = None,
    *,
    y_true: Sequence[int] | None = None,
    group_ids: Sequence[str | int] | None = None,
) -> tuple[list[tuple[int, float, float]], list[str | int] | None]:
    """Validate and normalize triples, dataclasses, mappings, or parallel sequences."""
    parallel_mode = (y_true is not None) or (check1 is not None) or (check2 is not None)

    if parallel_mode:
        if observations is not None and y_true is not None:
            raise ValueError("pass either observations or (y_true, check1, check2), not both")
        raw_y = observations if y_true is None else y_true
        if raw_y is None or check1 is None or check2 is None:
            raise ValueError("parallel input requires y_true, check1, and check2")
        for seq, name in ((raw_y, "y_true"), (check1, "check1"), (check2, "check2")):
            if isinstance(seq, (str, bytes, Mapping)) or not isinstance(seq, Iterable):
                raise ValueError(f"{name} must be a sequence of values")
        y_list = list(raw_y)
        c1_list = list(check1)
        c2_list = list(check2)
        if not (len(y_list) == len(c1_list) == len(c2_list)):
            raise ValueError("y_true, check1, and check2 must have equal length")
        if not y_list:
            raise ValueError("provide at least one paired observation")
        rows = [
            (
                _validate_binary_label(y_val, "y"),
                _validate_check_value(c1_val, "c1"),
                _validate_check_value(c2_val, "c2"),
            )
            for y_val, c1_val, c2_val in zip(y_list, c1_list, c2_list)
        ]
        norm_groups: list[str | int] | None = None
        if group_ids is not None:
            if isinstance(group_ids, (str, bytes, Mapping)) or not isinstance(group_ids, Iterable):
                raise ValueError("group_ids must be a sequence of group identifiers")
            g_list = list(group_ids)
            if len(g_list) != len(rows):
                raise ValueError("group_ids must have the same length as observations")
            norm_groups = [_validate_group_id(g) for g in g_list]
        return rows, norm_groups

    if observations is None:
        raise ValueError("provide observations or parallel (y_true, check1, check2) sequences")
    if isinstance(observations, (str, bytes, Mapping)) or not isinstance(observations, Iterable):
        raise ValueError("observations must be an iterable of (y, c1, c2) records")

    rows = []
    inline_groups: list[str | int | None] = []
    has_any_inline_group = False

    for item in observations:
        if isinstance(item, PairedCheckObservation):
            rows.append((item.y, float(item.c1), float(item.c2)))
            inline_groups.append(item.group_id)
            if item.group_id is not None:
                has_any_inline_group = True
        elif isinstance(item, Mapping):
            if "y" not in item or "c1" not in item or "c2" not in item:
                raise ValueError("mapping observation must contain 'y', 'c1', and 'c2'")
            y_val = _validate_binary_label(item["y"], "y")
            c1_val = _validate_check_value(item["c1"], "c1")
            c2_val = _validate_check_value(item["c2"], "c2")
            gid_raw = item.get("group_id")
            gid = _validate_group_id(gid_raw) if gid_raw is not None else None
            rows.append((y_val, c1_val, c2_val))
            inline_groups.append(gid)
            if gid is not None:
                has_any_inline_group = True
        elif isinstance(item, (tuple, list)) and len(item) in (3, 4):
            y_val = _validate_binary_label(item[0], "y")
            c1_val = _validate_check_value(item[1], "c1")
            c2_val = _validate_check_value(item[2], "c2")
            gid = None
            if len(item) == 4 and item[3] is not None:
                gid = _validate_group_id(item[3])
                has_any_inline_group = True
            rows.append((y_val, c1_val, c2_val))
            inline_groups.append(gid)
        else:
            raise ValueError(
                "each observation must be PairedCheckObservation, a mapping, or a (y, c1, c2[, group_id]) tuple"
            )

    if not rows:
        raise ValueError("provide at least one paired observation")

    if group_ids is not None:
        if has_any_inline_group:
            raise ValueError("specify group_ids either per observation or via group_ids=, not both")
        if isinstance(group_ids, (str, bytes, Mapping)) or not isinstance(group_ids, Iterable):
            raise ValueError("group_ids must be a sequence of group identifiers")
        g_list = list(group_ids)
        if len(g_list) != len(rows):
            raise ValueError("group_ids must have the same length as observations")
        return rows, [_validate_group_id(g) for g in g_list]

    if has_any_inline_group:
        if any(g is None for g in inline_groups):
            raise ValueError("if any observation specifies group_id, every observation must specify group_id")
        return rows, [g for g in inline_groups if g is not None]

    return rows, None


def _cube_from_normalized(
    rows: Sequence[tuple[int, float, float]],
    threshold_c1: float,
    threshold_c2: float,
) -> tuple[ContingencyCube2x2x2, list[tuple[int, int, int]]]:
    counts = [0, 0, 0, 0, 0, 0, 0, 0]
    binarized: list[tuple[int, int, int]] = []
    for y_val, c1_val, c2_val in rows:
        c1_hat = 1 if c1_val >= threshold_c1 else 0
        c2_hat = 1 if c2_val >= threshold_c2 else 0
        counts[(y_val << 2) | (c1_hat << 1) | c2_hat] += 1
        binarized.append((y_val, c1_hat, c2_hat))
    return ContingencyCube2x2x2(*counts), binarized


def build_contingency_cube(
    observations: Iterable[Any] | None = None,
    check1: Sequence[int | float] | None = None,
    check2: Sequence[int | float] | None = None,
    *,
    y_true: Sequence[int] | None = None,
    threshold_c1: float = 0.5,
    threshold_c2: float = 0.5,
) -> ContingencyCube2x2x2:
    """Build the exact 2x2x2 contingency cube n_{y, c1_hat, c2_hat}."""
    t1 = _validate_threshold(threshold_c1, "threshold_c1")
    t2 = _validate_threshold(threshold_c2, "threshold_c2")
    rows, _ = _normalize_observations(observations, check1, check2, y_true=y_true)
    cube, _ = _cube_from_normalized(rows, t1, t2)
    return cube


def compute_error_correlation(cube: ContingencyCube2x2x2) -> ErrorCorrelationAudit:
    """Audit marginal errors, conditional error overlap, and naive independence inflation."""
    if not isinstance(cube, ContingencyCube2x2x2):
        raise ValueError("cube must be a ContingencyCube2x2x2")
    n = cube.total
    if n <= 0:
        raise ValueError("contingency cube must contain at least one observation")

    e11 = cube.n011 + cube.n100
    e10 = cube.n010 + cube.n101
    e01 = cube.n001 + cube.n110
    e00 = cube.n000 + cube.n111

    errors_c1 = e10 + e11
    errors_c2 = e01 + e11

    eps1 = errors_c1 / n
    eps2 = errors_c2 / n
    eps_indep = (errors_c1 * errors_c2) / (n * n)
    eps_joint = e11 / n
    excess_joint = eps_joint - eps_indep

    inflation_ratio: float | None = None
    if errors_c1 > 0 and errors_c2 > 0:
        inflation_ratio = (e11 * n) / (errors_c1 * errors_c2)

    rho_err = (e11 / errors_c1) if errors_c1 > 0 else None
    rev_rho_err = (e11 / errors_c2) if errors_c2 > 0 else None

    c1_fp = cube.n010 + cube.n011
    c1_fn = cube.n100 + cube.n101
    rho_fp = (cube.n011 / c1_fp) if c1_fp > 0 else None
    rho_fn = (cube.n100 / c1_fn) if c1_fn > 0 else None

    r1 = errors_c1
    r0 = e00 + e01
    col1 = errors_c2
    col0 = e00 + e10
    denom_sq = r1 * r0 * col1 * col0
    phi_err: float | None = None
    if denom_sq > 0:
        raw_phi = (e11 * e00 - e10 * e01) / math.sqrt(denom_sq)
        phi_err = max(-1.0, min(1.0, raw_phi))

    agree_count = cube.n000 + cube.n011 + cube.n100 + cube.n111
    agreement_rate = agree_count / n

    return ErrorCorrelationAudit(
        n=n,
        errors_c1=errors_c1,
        errors_c2=errors_c2,
        joint_errors=e11,
        error_rate_c1=eps1,
        error_rate_c2=eps2,
        accuracy_c1=(e00 + e01) / n,
        accuracy_c2=(e00 + e10) / n,
        agreement_rate=agreement_rate,
        disagreement_rate=(n - agree_count) / n,
        naive_independent_joint_error=eps_indep,
        empirical_joint_error=eps_joint,
        excess_joint_error=excess_joint,
        independence_inflation_ratio=inflation_ratio,
        conditional_error_overlap=rho_err,
        reverse_conditional_error_overlap=rev_rho_err,
        fp_conditional_overlap=rho_fp,
        fn_conditional_overlap=rho_fn,
        error_phi_correlation=phi_err,
    )


def _binary_entropy_from_counts(pos_count: int, total_count: int) -> float:
    if total_count <= 0 or pos_count <= 0 or pos_count >= total_count:
        return 0.0
    p = pos_count / total_count
    q = (total_count - pos_count) / total_count
    return -math.fsum([p * math.log2(p), q * math.log2(q)])


def _slice_mi_bits(n00: int, n01: int, n10: int, n11: int) -> float:
    """Exact mutual information in bits for a 2x2 slice table (0 when determinant is 0)."""
    total = n00 + n01 + n10 + n11
    if total <= 0:
        return 0.0
    if n00 * n11 == n01 * n10:
        return 0.0
    r0 = n00 + n01
    r1 = n10 + n11
    c0 = n00 + n10
    c1 = n01 + n11
    terms: list[float] = []
    for cell, row_sum, col_sum in (
        (n00, r0, c0),
        (n01, r0, c1),
        (n10, r1, c0),
        (n11, r1, c1),
    ):
        if cell > 0:
            terms.append((cell / total) * math.log2((cell * total) / (row_sum * col_sum)))
    val = math.fsum(terms)
    return 0.0 if val <= 0.0 else val


def compute_conditional_information(cube: ContingencyCube2x2x2) -> ConditionalInformationAudit:
    """Compute exact empirical Shannon entropies and I(Y; C2 | C1) in bits."""
    if not isinstance(cube, ContingencyCube2x2x2):
        raise ValueError("cube must be a ContingencyCube2x2x2")
    n = cube.total
    if n <= 0:
        raise ValueError("contingency cube must contain at least one observation")

    h_y = _binary_entropy_from_counts(cube.n_pos, n)

    n_c1_0 = cube.c1_negatives
    n_c1_1 = cube.c1_positives
    h_y_c1 = math.fsum(
        [
            (n_c1_0 / n) * _binary_entropy_from_counts(cube.n100 + cube.n101, n_c1_0),
            (n_c1_1 / n) * _binary_entropy_from_counts(cube.n110 + cube.n111, n_c1_1),
        ]
    )

    n_c2_0 = cube.c2_negatives
    n_c2_1 = cube.c2_positives
    h_y_c2 = math.fsum(
        [
            (n_c2_0 / n) * _binary_entropy_from_counts(cube.n100 + cube.n110, n_c2_0),
            (n_c2_1 / n) * _binary_entropy_from_counts(cube.n101 + cube.n111, n_c2_1),
        ]
    )

    joint_slices = (
        (cube.n000 + cube.n100, cube.n100),
        (cube.n001 + cube.n101, cube.n101),
        (cube.n010 + cube.n110, cube.n110),
        (cube.n011 + cube.n111, cube.n111),
    )
    h_y_c1_c2 = math.fsum(
        [(tot / n) * _binary_entropy_from_counts(pos, tot) for tot, pos in joint_slices if tot > 0]
    )

    mi_y_c1 = _slice_mi_bits(
        cube.n000 + cube.n001,
        cube.n010 + cube.n011,
        cube.n100 + cube.n101,
        cube.n110 + cube.n111,
    )
    mi_y_c2 = _slice_mi_bits(
        cube.n000 + cube.n010,
        cube.n001 + cube.n011,
        cube.n100 + cube.n110,
        cube.n101 + cube.n111,
    )

    cmi_terms: list[float] = []
    if n_c1_0 > 0:
        cmi_terms.append((n_c1_0 / n) * _slice_mi_bits(cube.n000, cube.n001, cube.n100, cube.n101))
    if n_c1_1 > 0:
        cmi_terms.append((n_c1_1 / n) * _slice_mi_bits(cube.n010, cube.n011, cube.n110, cube.n111))
    cmi = math.fsum(cmi_terms)
    if cmi <= 0.0:
        cmi = 0.0

    joint_mi = math.fsum([mi_y_c1, cmi])
    norm_cmi = min(1.0, cmi / h_y_c1) if h_y_c1 > 0.0 else 0.0

    return ConditionalInformationAudit(
        h_y=h_y,
        h_y_given_c1=h_y_c1,
        h_y_given_c2=h_y_c2,
        h_y_given_c1_c2=h_y_c1_c2,
        mi_y_c1=mi_y_c1,
        mi_y_c2=mi_y_c2,
        cmi_y_c2_given_c1=cmi,
        joint_mi_y_c1_c2=joint_mi,
        normalized_cmi=norm_cmi,
    )


def _validate_fp_fn_ratios(fp_fn_ratios: Sequence[float]) -> tuple[float, ...]:
    if isinstance(fp_fn_ratios, (str, bytes, Mapping)) or not isinstance(fp_fn_ratios, (list, tuple)):
        raise ValueError("fp_fn_ratios must be a non-empty list or tuple of positive numbers")
    if not fp_fn_ratios:
        raise ValueError("fp_fn_ratios must be non-empty")
    return tuple(_validate_positive_finite(r, "fp_fn_ratio") for r in fp_fn_ratios)


def _build_single_policy_cost_audit(
    policy: str,
    cube: ContingencyCube2x2x2,
    binarized: Sequence[tuple[int, int, int]],
    *,
    rescued: int,
    newly_broken: int,
    min_profitable_ratio: float | None,
    max_profitable_ratio: float | None,
    always_profitable: bool,
    never_profitable: bool,
    target_ratio: float,
    curve_ratios: tuple[float, ...],
) -> PolicyCostAudit:
    n = cube.total
    if policy == POLICY_AND_GATE:
        rows = [[y_val, c1_hat, 1 if (c1_hat and c2_hat) else 0] for y_val, c1_hat, c2_hat in binarized]
    elif policy == POLICY_OR_ESCALATE:
        rows = [[y_val, c1_hat, 1 if (c1_hat or c2_hat) else 0] for y_val, c1_hat, c2_hat in binarized]
    else:
        raise ValueError(f"unsupported composite policy: {policy!r}")

    all_ratios = list(curve_ratios)
    target_idx = None
    for idx, r_val in enumerate(all_ratios):
        if r_val == target_ratio:
            target_idx = idx
            break
    if target_idx is None:
        target_idx = len(all_ratios)
        all_ratios.append(target_ratio)

    exact_ratios = [_ratio_to_exact_fraction(r_val) for r_val in all_ratios]
    exact_thresholds = [r_frac / (1 + r_frac) for r_frac in exact_ratios]
    float_thresholds = [float(t_frac) for t_frac in exact_thresholds]

    cmp_report = decision_cost.compare(rows, thresholds=float_thresholds)
    cmp_points = cmp_report["points"]

    low_t_frac = min(exact_thresholds[: len(curve_ratios)])
    high_t_frac = max(exact_thresholds[: len(curve_ratios)])
    win_report = decision_cost.window(rows, low=low_t_frac, high=high_t_frac)

    c1_fp = cube.n010 + cube.n011
    c1_fn = cube.n100 + cube.n101
    if policy == POLICY_AND_GATE:
        pol_fp = cube.n011
        pol_fn = cube.n100 + cube.n101 + cube.n110
    else:
        pol_fp = cube.n001 + cube.n010 + cube.n011
        pol_fn = cube.n100

    built_points: list[AsymmetricCostPoint] = []
    for idx, r_val in enumerate(all_ratios):
        r_frac = exact_ratios[idx]
        t_frac = exact_thresholds[idx]
        pt = cmp_points[idx]

        # Exact rational cost evaluation avoids 1 - (2/3) float sign-flip at break-even ratios.
        raw_base_frac = Fraction(c1_fp) * r_frac + Fraction(c1_fn)
        raw_pol_frac = Fraction(pol_fp) * r_frac + Fraction(pol_fn)
        raw_delta_frac = (raw_pol_frac - raw_base_frac) / n
        raw_gain_frac = -raw_delta_frac
        denom = 1 + r_frac
        base_cost_frac = (raw_base_frac / n) / denom
        pol_cost_frac = (raw_pol_frac / n) / denom
        delta_cost_frac = raw_delta_frac / denom
        gain_cost_frac = raw_gain_frac / denom

        built_points.append(
            AsymmetricCostPoint(
                fp_fn_ratio=r_val,
                normalized_threshold=float(t_frac),
                baseline_cost=float(base_cost_frac),
                policy_cost=float(pol_cost_frac),
                delta_cost=float(delta_cost_frac),
                cost_gain=float(gain_cost_frac),
                raw_baseline_cost=float(raw_base_frac / n),
                raw_policy_cost=float(raw_pol_frac / n),
                raw_delta_cost=float(raw_delta_frac),
                raw_cost_gain=float(raw_gain_frac),
                fixed_errors=rescued,
                broken_errors=newly_broken,
            )
        )

    curve_points = tuple(built_points[: len(curve_ratios)])
    target_point = built_points[target_idx]

    witness_t_frac: Fraction | None = win_report["witness"]
    witness_ratio: float | None = None
    if witness_t_frac is not None and witness_t_frac < 1:
        witness_ratio = float(witness_t_frac / (1 - witness_t_frac))

    net_rescued = rescued - newly_broken
    return PolicyCostAudit(
        policy=policy,
        rescued=rescued,
        newly_broken=newly_broken,
        net_rescued=net_rescued,
        rescued_rate=rescued / n,
        newly_broken_rate=newly_broken / n,
        net_rescued_rate=net_rescued / n,
        target_cost=target_point,
        ratio_curve=curve_points,
        window_low_threshold=float(low_t_frac),
        window_high_threshold=float(high_t_frac),
        window_worst_gain=float(win_report["worst"]),
        window_witness_threshold=_fraction_or_none_to_float(witness_t_frac),
        window_witness_fp_fn_ratio=witness_ratio,
        integrated_gain=float(cmp_report["integrated_gain"]),
        min_profitable_fp_fn_ratio=min_profitable_ratio,
        max_profitable_fp_fn_ratio=max_profitable_ratio,
        always_profitable=always_profitable,
        never_profitable=never_profitable,
    )


def _evaluate_costs_from_prepared(
    cube: ContingencyCube2x2x2,
    binarized: Sequence[tuple[int, int, int]],
    *,
    fp_fn_ratio: float,
    fp_fn_ratios: tuple[float, ...],
) -> tuple[PolicyCostAudit, PolicyCostAudit]:
    and_min_ratio = (cube.n110 / cube.n010) if cube.n010 > 0 else None
    and_audit = _build_single_policy_cost_audit(
        POLICY_AND_GATE,
        cube,
        binarized,
        rescued=cube.n010,
        newly_broken=cube.n110,
        min_profitable_ratio=and_min_ratio,
        max_profitable_ratio=None,
        always_profitable=(cube.n010 > 0 and cube.n110 == 0),
        never_profitable=(cube.n010 == 0),
        target_ratio=fp_fn_ratio,
        curve_ratios=fp_fn_ratios,
    )

    or_min_ratio = 0.0 if cube.n101 > 0 else None
    or_max_ratio = (cube.n101 / cube.n001) if (cube.n101 > 0 and cube.n001 > 0) else None
    or_audit = _build_single_policy_cost_audit(
        POLICY_OR_ESCALATE,
        cube,
        binarized,
        rescued=cube.n101,
        newly_broken=cube.n001,
        min_profitable_ratio=or_min_ratio,
        max_profitable_ratio=or_max_ratio,
        always_profitable=(cube.n101 > 0 and cube.n001 == 0),
        never_profitable=(cube.n101 == 0),
        target_ratio=fp_fn_ratio,
        curve_ratios=fp_fn_ratios,
    )
    return and_audit, or_audit


def evaluate_composite_costs(
    observations: Iterable[Any] | None = None,
    check1: Sequence[int | float] | None = None,
    check2: Sequence[int | float] | None = None,
    *,
    y_true: Sequence[int] | None = None,
    threshold_c1: float = 0.5,
    threshold_c2: float = 0.5,
    fp_fn_ratio: float = 1.0,
    fp_fn_ratios: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
) -> dict[str, PolicyCostAudit]:
    """Evaluate AND_GATE and OR_ESCALATE decision costs across asymmetric FP/FN ratios."""
    t1 = _validate_threshold(threshold_c1, "threshold_c1")
    t2 = _validate_threshold(threshold_c2, "threshold_c2")
    _ratio_to_exact_fraction(fp_fn_ratio)
    target_r = _validate_positive_finite(fp_fn_ratio, "fp_fn_ratio")
    curve_rs = _validate_fp_fn_ratios(fp_fn_ratios)
    for r_item in curve_rs:
        _ratio_to_exact_fraction(r_item)
    rows, _ = _normalize_observations(observations, check1, check2, y_true=y_true)
    cube, binarized = _cube_from_normalized(rows, t1, t2)
    and_audit, or_audit = _evaluate_costs_from_prepared(
        cube,
        binarized,
        fp_fn_ratio=target_r,
        fp_fn_ratios=curve_rs,
    )
    return {
        POLICY_AND_GATE: and_audit,
        POLICY_OR_ESCALATE: or_audit,
    }


def evaluate_score_ensemble_cost(
    observations: Iterable[Any] | None = None,
    check1: Sequence[int | float] | None = None,
    check2: Sequence[int | float] | None = None,
    *,
    y_true: Sequence[int] | None = None,
    combination: str = "mean",
    fp_fn_ratios: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
) -> dict[str, Any]:
    """Evaluate continuous score-ensemble calibration and cutoff cost via decision_cost."""
    if type(combination) is not str or combination.lower() not in _VALID_SCORE_COMBINATIONS:
        raise ValueError(f"combination must be one of {sorted(_VALID_SCORE_COMBINATIONS)}")
    mode = combination.lower()
    curve_rs = _validate_fp_fn_ratios(fp_fn_ratios)
    norm_rows, _ = _normalize_observations(observations, check1, check2, y_true=y_true)

    cost_rows: list[list[int | float]] = []
    for y_val, p1, p2 in norm_rows:
        if mode == "min":
            ens = min(p1, p2)
        elif mode == "max":
            ens = max(p1, p2)
        elif mode == "mean":
            ens = 0.5 * (p1 + p2)
        elif mode == "product":
            ens = p1 * p2
        else:
            ens = 1.0 - (1.0 - p1) * (1.0 - p2)
        cost_rows.append([y_val, p1, min(1.0, max(0.0, ens))])

    exact_ratios = [_ratio_to_exact_fraction(r_val) for r_val in curve_rs]
    exact_thresholds = [r_frac / (1 + r_frac) for r_frac in exact_ratios]
    float_thresholds = [float(t_frac) for t_frac in exact_thresholds]

    cmp_report = decision_cost.compare(cost_rows, thresholds=float_thresholds)
    win_report = decision_cost.window(
        cost_rows,
        low=min(exact_thresholds),
        high=max(exact_thresholds),
    )

    exact_score_rows = [
        (int(y_val), Fraction(str(p1)), Fraction(str(ens))) for y_val, p1, ens in cost_rows
    ]
    n_rows = len(exact_score_rows)
    ratio_points = []
    for r_val, r_frac, t_frac in zip(curve_rs, exact_ratios, exact_thresholds):
        bf = bn = cf = cn = fixed = broken = 0
        for y_val, b_frac, c_frac in exact_score_rows:
            be = (b_frac >= t_frac) != bool(y_val)
            ce = (c_frac >= t_frac) != bool(y_val)
            fixed += be and not ce
            broken += ce and not be
            bf += be and y_val == 0
            bn += be and y_val == 1
            cf += ce and y_val == 0
            cn += ce and y_val == 1
        bc_frac = (bf * t_frac + bn * (1 - t_frac)) / n_rows
        cc_frac = (cf * t_frac + cn * (1 - t_frac)) / n_rows
        delta_frac = cc_frac - bc_frac
        gain_frac = bc_frac - cc_frac
        raw_delta_frac = (1 + r_frac) * delta_frac
        ratio_points.append(
            {
                "fp_fn_ratio": r_val,
                "normalized_threshold": float(t_frac),
                "baseline_cost": float(bc_frac),
                "policy_cost": float(cc_frac),
                "delta_cost": float(delta_frac),
                "cost_gain": float(gain_frac),
                "raw_delta_cost": float(raw_delta_frac),
                "fixed_errors": fixed,
                "broken_errors": broken,
            }
        )

    witness_t: Fraction | None = win_report["witness"]
    return {
        "combination": mode,
        "n": cmp_report["n"],
        "baseline_brier": cmp_report["baseline_brier"],
        "ensemble_brier": cmp_report["candidate_brier"],
        "brier_gain": cmp_report["baseline_brier"] - cmp_report["candidate_brier"],
        "integrated_gain": cmp_report["integrated_gain"],
        "gross_help": cmp_report["gross_help"],
        "gross_harm": cmp_report["gross_harm"],
        "ratio_points": ratio_points,
        "window": {
            "worst_gain": float(win_report["worst"]),
            "at": float(win_report["at"]),
            "side": win_report["side"],
            "witness_threshold": _fraction_or_none_to_float(witness_t),
            "witness_fp_fn_ratio": (
                float(witness_t / (1 - witness_t))
                if witness_t is not None and witness_t < 1
                else None
            ),
            "witness_gain": _fraction_or_none_to_float(win_report["witness_gain"]),
        },
    }


def _summarize_bootstrap_samples(
    samples: list[float],
    *,
    point_estimate: float,
    confidence: float,
) -> BootstrapEstimate:
    samples.sort()
    n_resamples = len(samples)
    alpha = 1.0 - confidence
    mean_val = math.fsum(x / n_resamples for x in samples)
    ci_low = _quantile_sorted(samples, 0.5 * alpha)
    ci_high = _quantile_sorted(samples, 1.0 - 0.5 * alpha)
    prob_pos = sum(1 for x in samples if x > 0.0) / n_resamples
    return BootstrapEstimate(
        point_estimate=point_estimate,
        mean=mean_val,
        ci_low=ci_low,
        ci_high=ci_high,
        prob_positive=prob_pos,
        confidence=confidence,
        n_resamples=n_resamples,
    )


def _bootstrap_from_prepared(
    cube: ContingencyCube2x2x2,
    binarized: Sequence[tuple[int, int, int]],
    norm_groups: Sequence[str | int] | None,
    *,
    fp_fn_ratio: float,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> tuple[PolicyBootstrapAudit, PolicyBootstrapAudit, int | None]:
    n = cube.total
    r_frac = _ratio_to_exact_fraction(fp_fn_ratio)
    r_num = r_frac.numerator
    r_den = r_frac.denominator
    r_sum = r_num + r_den

    and_net_pt = float(cube.n010 - cube.n110)
    and_rate_pt = and_net_pt / n
    and_pt_num = cube.n010 * r_num - cube.n110 * r_den
    and_raw_gain_pt = 0.0 if and_pt_num == 0 else and_pt_num / (n * r_den)
    and_cost_gain_pt = 0.0 if and_pt_num == 0 else and_pt_num / (n * r_sum)

    or_net_pt = float(cube.n101 - cube.n001)
    or_rate_pt = or_net_pt / n
    or_pt_num = cube.n101 * r_den - cube.n001 * r_num
    or_raw_gain_pt = 0.0 if or_pt_num == 0 else or_pt_num / (n * r_den)
    or_cost_gain_pt = 0.0 if or_pt_num == 0 else or_pt_num / (n * r_sum)

    rng = random.Random(seed)

    and_count_samples: list[float] = []
    and_rate_samples: list[float] = []
    and_gain_samples: list[float] = []
    and_raw_gain_samples: list[float] = []

    or_count_samples: list[float] = []
    or_rate_samples: list[float] = []
    or_gain_samples: list[float] = []
    or_raw_gain_samples: list[float] = []

    if norm_groups is None:
        counts_tuple = cube.as_tuple()
        active = [(idx, cnt) for idx, cnt in enumerate(counts_tuple) if cnt > 0]
        last_idx = active[-1][0]
        active_steps: list[tuple[int, float]] = []
        rem_total = n
        for idx, cnt in active[:-1]:
            active_steps.append((idx, cnt / rem_total))
            rem_total -= cnt

        draw = [0, 0, 0, 0, 0, 0, 0, 0]
        inv_n = 1.0 / n
        n_r_den = n * r_den
        n_r_sum = n * r_sum

        for _ in range(n_resamples):
            rem = n
            for idx, prob in active_steps:
                if rem > 0:
                    k = _sample_binomial(rng, rem, prob)
                    draw[idx] = k
                    rem -= k
                else:
                    draw[idx] = 0
            draw[last_idx] = rem

            d001 = draw[1]
            d010 = draw[2]
            d101 = draw[5]
            d110 = draw[6]

            and_net = d010 - d110
            and_num = d010 * r_num - d110 * r_den
            and_count_samples.append(float(and_net))
            and_rate_samples.append(0.0 if and_net == 0 else and_net * inv_n)
            and_raw_gain_samples.append(0.0 if and_num == 0 else and_num / n_r_den)
            and_gain_samples.append(0.0 if and_num == 0 else and_num / n_r_sum)

            or_net = d101 - d001
            or_num = d101 * r_den - d001 * r_num
            or_count_samples.append(float(or_net))
            or_rate_samples.append(0.0 if or_net == 0 else or_net * inv_n)
            or_raw_gain_samples.append(0.0 if or_num == 0 else or_num / n_r_den)
            or_gain_samples.append(0.0 if or_num == 0 else or_num / n_r_sum)

        resampling_unit = "observation"
        unit_count = n
        group_count: int | None = None
    else:
        by_group: dict[tuple[int, str | int], list[int]] = {}
        for (y_val, c1_hat, c2_hat), gid in zip(binarized, norm_groups):
            g_key = (0, gid) if type(gid) is int else (1, gid)
            vec = by_group.get(g_key)
            if vec is None:
                vec = [0, 0, 0, 0, 0]  # [n_g, c001, c010, c101, c110]
                by_group[g_key] = vec
            vec[0] += 1
            cell_idx = (y_val << 2) | (c1_hat << 1) | c2_hat
            if cell_idx == 1:
                vec[1] += 1
            elif cell_idx == 2:
                vec[2] += 1
            elif cell_idx == 5:
                vec[3] += 1
            elif cell_idx == 6:
                vec[4] += 1

        ordered_keys = sorted(by_group.keys())
        group_count = len(ordered_keys)

        # Collapse identical 5-element group sufficiency profiles by exact multiplicity.
        profile_counts: dict[tuple[int, int, int, int, int], int] = {}
        for g_key in ordered_keys:
            prof = tuple(by_group[g_key])
            profile_counts[prof] = profile_counts.get(prof, 0) + 1

        profiles = list(profile_counts.items())
        last_prof, _ = profiles[-1]
        prof_steps: list[tuple[tuple[int, int, int, int, int], float]] = []
        rem_groups = group_count
        for prof, mult in profiles[:-1]:
            prof_steps.append((prof, mult / rem_groups))
            rem_groups -= mult

        for _ in range(n_resamples):
            rem = group_count
            n_draw = 0
            d001 = 0
            d010 = 0
            d101 = 0
            d110 = 0
            for (ng, c001, c010, c101, c110), prob in prof_steps:
                if rem <= 0:
                    break
                k = _sample_binomial(rng, rem, prob)
                if k:
                    n_draw += k * ng
                    d001 += k * c001
                    d010 += k * c010
                    d101 += k * c101
                    d110 += k * c110
                    rem -= k
            if rem > 0:
                ng, c001, c010, c101, c110 = last_prof
                n_draw += rem * ng
                d001 += rem * c001
                d010 += rem * c010
                d101 += rem * c101
                d110 += rem * c110

            and_net = d010 - d110
            and_num = d010 * r_num - d110 * r_den
            and_rate = 0.0 if and_net == 0 else and_net / n_draw
            and_rate_samples.append(and_rate)
            and_count_samples.append(0.0 if and_net == 0 else (and_net * n) / n_draw)
            and_raw_gain_samples.append(0.0 if and_num == 0 else and_num / (n_draw * r_den))
            and_gain_samples.append(0.0 if and_num == 0 else and_num / (n_draw * r_sum))

            or_net = d101 - d001
            or_num = d101 * r_den - d001 * r_num
            or_rate = 0.0 if or_net == 0 else or_net / n_draw
            or_rate_samples.append(or_rate)
            or_count_samples.append(0.0 if or_net == 0 else (or_net * n) / n_draw)
            or_raw_gain_samples.append(0.0 if or_num == 0 else or_num / (n_draw * r_den))
            or_gain_samples.append(0.0 if or_num == 0 else or_num / (n_draw * r_sum))

        resampling_unit = "group"
        unit_count = group_count

    and_boot = PolicyBootstrapAudit(
        policy=POLICY_AND_GATE,
        net_rescued_decisions=_summarize_bootstrap_samples(
            and_count_samples, point_estimate=and_net_pt, confidence=confidence
        ),
        net_rescued_rate=_summarize_bootstrap_samples(
            and_rate_samples, point_estimate=and_rate_pt, confidence=confidence
        ),
        cost_gain=_summarize_bootstrap_samples(
            and_gain_samples, point_estimate=and_cost_gain_pt, confidence=confidence
        ),
        raw_cost_gain=_summarize_bootstrap_samples(
            and_raw_gain_samples, point_estimate=and_raw_gain_pt, confidence=confidence
        ),
        resampling_unit=resampling_unit,
        unit_count=unit_count,
        seed=seed,
        n_resamples=n_resamples,
        confidence=confidence,
    )

    or_boot = PolicyBootstrapAudit(
        policy=POLICY_OR_ESCALATE,
        net_rescued_decisions=_summarize_bootstrap_samples(
            or_count_samples, point_estimate=or_net_pt, confidence=confidence
        ),
        net_rescued_rate=_summarize_bootstrap_samples(
            or_rate_samples, point_estimate=or_rate_pt, confidence=confidence
        ),
        cost_gain=_summarize_bootstrap_samples(
            or_gain_samples, point_estimate=or_cost_gain_pt, confidence=confidence
        ),
        raw_cost_gain=_summarize_bootstrap_samples(
            or_raw_gain_samples, point_estimate=or_raw_gain_pt, confidence=confidence
        ),
        resampling_unit=resampling_unit,
        unit_count=unit_count,
        seed=seed,
        n_resamples=n_resamples,
        confidence=confidence,
    )
    return and_boot, or_boot, group_count


def bootstrap_second_check(
    observations: Iterable[Any] | None = None,
    check1: Sequence[int | float] | None = None,
    check2: Sequence[int | float] | None = None,
    *,
    y_true: Sequence[int] | None = None,
    group_ids: Sequence[str | int] | None = None,
    threshold_c1: float = 0.5,
    threshold_c2: float = 0.5,
    fp_fn_ratio: float = 1.0,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 17,
) -> dict[str, PolicyBootstrapAudit]:
    """Compute seeded paired (or group-cluster) bootstrap bounds for AND_GATE and OR_ESCALATE."""
    t1 = _validate_threshold(threshold_c1, "threshold_c1")
    t2 = _validate_threshold(threshold_c2, "threshold_c2")
    target_r = _validate_positive_finite(fp_fn_ratio, "fp_fn_ratio")
    if type(n_resamples) is not int or n_resamples < 1:
        raise ValueError("n_resamples must be an integer >= 1")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    conf_val = _validate_confidence(confidence)

    rows, norm_groups = _normalize_observations(
        observations, check1, check2, y_true=y_true, group_ids=group_ids
    )
    cube, binarized = _cube_from_normalized(rows, t1, t2)
    and_boot, or_boot, _ = _bootstrap_from_prepared(
        cube,
        binarized,
        norm_groups,
        fp_fn_ratio=target_r,
        n_resamples=n_resamples,
        confidence=conf_val,
        seed=seed,
    )
    return {
        POLICY_AND_GATE: and_boot,
        POLICY_OR_ESCALATE: or_boot,
    }


def evaluate_latency_frontier(
    cube: ContingencyCube2x2x2,
    and_gate_cost: PolicyCostAudit,
    or_escalate_cost: PolicyCostAudit,
    and_gate_bootstrap: PolicyBootstrapAudit,
    or_escalate_bootstrap: PolicyBootstrapAudit,
    *,
    latency_c1_ms: float = 10.0,
    latency_c2_ms: float = 10.0,
    latency_cost_per_ms: float = 0.0,
    max_extra_latency_ms: float | None = None,
    min_net_gain: float = 0.0,
    require_ci_positive: bool = True,
    proposed_mode: str = "auto",
) -> LatencyFrontierAudit:
    """Compute Pareto frontier over (policy_cost, expected_latency_ms) and deployment verdict."""
    if not isinstance(cube, ContingencyCube2x2x2) or cube.total <= 0:
        raise ValueError("cube must be a non-empty ContingencyCube2x2x2")
    if not isinstance(and_gate_cost, PolicyCostAudit) or and_gate_cost.policy != POLICY_AND_GATE:
        raise ValueError("and_gate_cost must be a PolicyCostAudit for AND_GATE")
    if not isinstance(or_escalate_cost, PolicyCostAudit) or or_escalate_cost.policy != POLICY_OR_ESCALATE:
        raise ValueError("or_escalate_cost must be a PolicyCostAudit for OR_ESCALATE")
    if (
        not isinstance(and_gate_bootstrap, PolicyBootstrapAudit)
        or and_gate_bootstrap.policy != POLICY_AND_GATE
    ):
        raise ValueError("and_gate_bootstrap must be a PolicyBootstrapAudit for AND_GATE")
    if (
        not isinstance(or_escalate_bootstrap, PolicyBootstrapAudit)
        or or_escalate_bootstrap.policy != POLICY_OR_ESCALATE
    ):
        raise ValueError("or_escalate_bootstrap must be a PolicyBootstrapAudit for OR_ESCALATE")
    if and_gate_cost.target_cost.fp_fn_ratio != or_escalate_cost.target_cost.fp_fn_ratio:
        raise ValueError("and_gate_cost and or_escalate_cost must share the same target fp_fn_ratio")
    l1, l2, lat_cost, max_extra, min_gain = _validate_latency_budget(
        latency_c1_ms,
        latency_c2_ms,
        latency_cost_per_ms,
        max_extra_latency_ms,
        min_net_gain,
    )
    if type(require_ci_positive) is not bool:
        raise ValueError("require_ci_positive must be a bool")
    if type(proposed_mode) is not str or proposed_mode.lower() not in _VALID_PROPOSED_MODES:
        raise ValueError(f"proposed_mode must be one of {sorted(_VALID_PROPOSED_MODES)}")
    mode = proposed_mode.lower()

    n = cube.total
    r_val = and_gate_cost.target_cost.fp_fn_ratio
    r_frac = _ratio_to_exact_fraction(r_val)
    denom = 1 + r_frac

    c1_fp = cube.n010 + cube.n011
    c1_fn = cube.n100 + cube.n101
    c2_fp = cube.n001 + cube.n011
    c2_fn = cube.n100 + cube.n110

    c1_cost_frac = ((Fraction(c1_fp) * r_frac + Fraction(c1_fn)) / n) / denom
    c2_cost_frac = ((Fraction(c2_fp) * r_frac + Fraction(c2_fn)) / n) / denom
    and_gain_frac = ((Fraction(cube.n010) * r_frac - Fraction(cube.n110)) / n) / denom
    or_gain_frac = ((Fraction(cube.n101) - Fraction(cube.n001) * r_frac) / n) / denom
    and_cost_frac = c1_cost_frac - and_gain_frac
    or_cost_frac = c1_cost_frac - or_gain_frac
    c2_gain_frac = c1_cost_frac - c2_cost_frac

    p_c1_pos = cube.c1_positives / n
    p_c1_neg = cube.c1_negatives / n

    raw_specs = (
        (POLICY_C1_ONLY, float(c1_cost_frac), 0.0, 0.0, l1, 0.0),
        (POLICY_C2_ONLY, float(c2_cost_frac), float(c2_gain_frac), 1.0, l2, l2 - l1),
        (
            POLICY_AND_GATE,
            float(and_cost_frac),
            float(and_gain_frac),
            p_c1_pos,
            l1 + p_c1_pos * l2,
            p_c1_pos * l2,
        ),
        (
            POLICY_OR_ESCALATE,
            float(or_cost_frac),
            float(or_gain_frac),
            p_c1_neg,
            l1 + p_c1_neg * l2,
            p_c1_neg * l2,
        ),
    )

    tol = 1e-15
    policy_points: list[FrontierPolicyPoint] = []
    pareto_names: list[str] = []

    for name, p_cost, c_gain, inv_rate, exp_lat, extra_lat in raw_specs:
        dominators: list[str] = []
        for other_name, other_cost, _, _, _, other_extra in raw_specs:
            if other_name == name:
                continue
            no_worse = (other_cost <= p_cost + tol) and (other_extra <= extra_lat + tol)
            strictly_better = (other_cost < p_cost - tol) or (other_extra < extra_lat - tol)
            if no_worse and strictly_better:
                dominators.append(other_name)
        is_pareto = len(dominators) == 0
        if is_pareto:
            pareto_names.append(name)
        within_cap = True if max_extra is None else ((extra_lat - max_extra) <= 1e-12)
        net_util = c_gain - lat_cost * extra_lat
        policy_points.append(
            FrontierPolicyPoint(
                policy=name,
                policy_cost=p_cost,
                cost_gain_vs_c1=c_gain,
                invocation_rate_c2=inv_rate,
                expected_latency_ms=exp_lat,
                extra_latency_ms=extra_lat,
                within_latency_cap=within_cap,
                net_utility_vs_c1=net_util,
                pareto_optimal=is_pareto,
                dominated_by=tuple(dominators),
            )
        )

    by_name = {pt.policy: pt for pt in policy_points}
    and_pt = by_name[POLICY_AND_GATE]
    or_pt = by_name[POLICY_OR_ESCALATE]

    def _clears_deployment_gates(
        gain_frac: Fraction,
        pt: FrontierPolicyPoint,
        boot: PolicyBootstrapAudit,
    ) -> bool:
        if gain_frac <= 0:
            return False
        if not pt.within_latency_cap:
            return False
        if not (pt.net_utility_vs_c1 > min_gain):
            return False
        if require_ci_positive and not (boot.cost_gain.ci_low > 0.0):
            return False
        return True

    and_clears = _clears_deployment_gates(and_gain_frac, and_pt, and_gate_bootstrap)
    or_clears = _clears_deployment_gates(or_gain_frac, or_pt, or_escalate_bootstrap)

    if mode == "and_gate":
        if and_gain_frac < 0:
            verdict = VERDICT_HARMFUL_VETO
            selected = POLICY_C1_ONLY
            rationale = (
                f"AND_GATE increases expected decision cost (cost_gain={and_pt.cost_gain_vs_c1:+.4f}, "
                f"rescued={and_gate_cost.rescued}, newly_broken={and_gate_cost.newly_broken})."
            )
        elif and_clears:
            verdict = VERDICT_ADD_AND_GATE
            selected = POLICY_AND_GATE
            rationale = (
                f"AND_GATE clears cost, CI, and latency gates (net_utility={and_pt.net_utility_vs_c1:+.4f}, "
                f"extra_latency_ms={and_pt.extra_latency_ms:.2f})."
            )
        else:
            verdict = VERDICT_REDUNDANT_DROP
            selected = POLICY_C1_ONLY
            rationale = (
                f"AND_GATE fails deployment gates (cost_gain={and_pt.cost_gain_vs_c1:+.4f}, "
                f"ci_low={and_gate_bootstrap.cost_gain.ci_low:+.4f}, "
                f"net_utility={and_pt.net_utility_vs_c1:+.4f}, within_cap={and_pt.within_latency_cap})."
            )
    elif mode == "or_escalate":
        if or_gain_frac < 0:
            verdict = VERDICT_HARMFUL_VETO
            selected = POLICY_C1_ONLY
            rationale = (
                f"OR_ESCALATE increases expected decision cost (cost_gain={or_pt.cost_gain_vs_c1:+.4f}, "
                f"rescued={or_escalate_cost.rescued}, newly_broken={or_escalate_cost.newly_broken})."
            )
        elif or_clears:
            verdict = VERDICT_ADD_OR_ESCALATE
            selected = POLICY_OR_ESCALATE
            rationale = (
                f"OR_ESCALATE clears cost, CI, and latency gates (net_utility={or_pt.net_utility_vs_c1:+.4f}, "
                f"extra_latency_ms={or_pt.extra_latency_ms:.2f})."
            )
        else:
            verdict = VERDICT_REDUNDANT_DROP
            selected = POLICY_C1_ONLY
            rationale = (
                f"OR_ESCALATE fails deployment gates (cost_gain={or_pt.cost_gain_vs_c1:+.4f}, "
                f"ci_low={or_escalate_bootstrap.cost_gain.ci_low:+.4f}, "
                f"net_utility={or_pt.net_utility_vs_c1:+.4f}, within_cap={or_pt.within_latency_cap})."
            )
    else:
        if and_clears and or_clears:
            util_diff = and_pt.net_utility_vs_c1 - or_pt.net_utility_vs_c1
            lat_diff = and_pt.extra_latency_ms - or_pt.extra_latency_ms
            pick_and = (
                True
                if util_diff > tol
                else (
                    False
                    if util_diff < -tol
                    else (True if lat_diff < -tol else (False if lat_diff > tol else True))
                )
            )
            if pick_and:
                verdict = VERDICT_ADD_AND_GATE
                selected = POLICY_AND_GATE
                rationale = (
                    f"Both composite rules clear gates; AND_GATE wins on latency-adjusted utility "
                    f"({and_pt.net_utility_vs_c1:+.4f} vs {or_pt.net_utility_vs_c1:+.4f})."
                )
            else:
                verdict = VERDICT_ADD_OR_ESCALATE
                selected = POLICY_OR_ESCALATE
                rationale = (
                    f"Both composite rules clear gates; OR_ESCALATE wins on latency-adjusted utility "
                    f"({or_pt.net_utility_vs_c1:+.4f} vs {and_pt.net_utility_vs_c1:+.4f})."
                )
        elif and_clears:
            verdict = VERDICT_ADD_AND_GATE
            selected = POLICY_AND_GATE
            rationale = (
                f"AND_GATE clears all deployment gates (net_utility={and_pt.net_utility_vs_c1:+.4f}, "
                f"ci_low={and_gate_bootstrap.cost_gain.ci_low:+.4f}, "
                f"extra_latency_ms={and_pt.extra_latency_ms:.2f})."
            )
        elif or_clears:
            verdict = VERDICT_ADD_OR_ESCALATE
            selected = POLICY_OR_ESCALATE
            rationale = (
                f"OR_ESCALATE clears all deployment gates (net_utility={or_pt.net_utility_vs_c1:+.4f}, "
                f"ci_low={or_escalate_bootstrap.cost_gain.ci_low:+.4f}, "
                f"extra_latency_ms={or_pt.extra_latency_ms:.2f})."
            )
        elif max(and_gain_frac, or_gain_frac) < 0:
            verdict = VERDICT_HARMFUL_VETO
            selected = POLICY_C1_ONLY
            rationale = (
                f"Both AND_GATE (cost_gain={and_pt.cost_gain_vs_c1:+.4f}) and OR_ESCALATE "
                f"(cost_gain={or_pt.cost_gain_vs_c1:+.4f}) actively degrade C1 decisions."
            )
        else:
            verdict = VERDICT_REDUNDANT_DROP
            selected = POLICY_C1_ONLY
            rationale = (
                f"Neither composite rule clears cost, bootstrap CI, and latency gates "
                f"(AND gain={and_pt.cost_gain_vs_c1:+.4f}, CI low={and_gate_bootstrap.cost_gain.ci_low:+.4f}; "
                f"OR gain={or_pt.cost_gain_vs_c1:+.4f}, CI low={or_escalate_bootstrap.cost_gain.ci_low:+.4f})."
            )

    return LatencyFrontierAudit(
        latency_c1_ms=l1,
        latency_c2_ms=l2,
        latency_cost_per_ms=lat_cost,
        max_extra_latency_ms=max_extra,
        min_net_gain=min_gain,
        require_ci_positive=require_ci_positive,
        proposed_mode=mode,
        policies=tuple(policy_points),
        pareto_frontier=tuple(pareto_names),
        selected_policy=selected,
        verdict=verdict,
        rationale=rationale,
    )


def evaluate_second_check(
    observations: Iterable[Any] | None = None,
    check1: Sequence[int | float] | None = None,
    check2: Sequence[int | float] | None = None,
    *,
    y_true: Sequence[int] | None = None,
    group_ids: Sequence[str | int] | None = None,
    threshold_c1: float = 0.5,
    threshold_c2: float = 0.5,
    fp_fn_ratio: float = 1.0,
    fp_fn_ratios: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 17,
    latency_c1_ms: float = 10.0,
    latency_c2_ms: float = 10.0,
    latency_cost_per_ms: float = 0.0,
    max_extra_latency_ms: float | None = None,
    min_net_gain: float = 0.0,
    require_ci_positive: bool = True,
    proposed_mode: str = "auto",
) -> SecondCheckEvidenceReport:
    """Run the full second-check conditional error, CMI, cost, bootstrap, and frontier audit."""
    t1 = _validate_threshold(threshold_c1, "threshold_c1")
    t2 = _validate_threshold(threshold_c2, "threshold_c2")
    _ratio_to_exact_fraction(fp_fn_ratio)
    target_r = _validate_positive_finite(fp_fn_ratio, "fp_fn_ratio")
    curve_rs = _validate_fp_fn_ratios(fp_fn_ratios)
    for r_item in curve_rs:
        _ratio_to_exact_fraction(r_item)
    _validate_latency_budget(
        latency_c1_ms,
        latency_c2_ms,
        latency_cost_per_ms,
        max_extra_latency_ms,
        min_net_gain,
    )
    if type(n_resamples) is not int or n_resamples < 1:
        raise ValueError("n_resamples must be an integer >= 1")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    conf_val = _validate_confidence(confidence)

    rows, norm_groups = _normalize_observations(
        observations, check1, check2, y_true=y_true, group_ids=group_ids
    )
    cube, binarized = _cube_from_normalized(rows, t1, t2)
    correlation = compute_error_correlation(cube)
    information = compute_conditional_information(cube)
    and_cost, or_cost = _evaluate_costs_from_prepared(
        cube,
        binarized,
        fp_fn_ratio=target_r,
        fp_fn_ratios=curve_rs,
    )
    and_boot, or_boot, group_count = _bootstrap_from_prepared(
        cube,
        binarized,
        norm_groups,
        fp_fn_ratio=target_r,
        n_resamples=n_resamples,
        confidence=conf_val,
        seed=seed,
    )
    frontier = evaluate_latency_frontier(
        cube,
        and_cost,
        or_cost,
        and_boot,
        or_boot,
        latency_c1_ms=latency_c1_ms,
        latency_c2_ms=latency_c2_ms,
        latency_cost_per_ms=latency_cost_per_ms,
        max_extra_latency_ms=max_extra_latency_ms,
        min_net_gain=min_net_gain,
        require_ci_positive=require_ci_positive,
        proposed_mode=proposed_mode,
    )

    return SecondCheckEvidenceReport(
        n=cube.total,
        group_count=group_count,
        threshold_c1=t1,
        threshold_c2=t2,
        fp_fn_ratio=target_r,
        cube=cube,
        correlation=correlation,
        information=information,
        and_gate_cost=and_cost,
        or_escalate_cost=or_cost,
        and_gate_bootstrap=and_boot,
        or_escalate_bootstrap=or_boot,
        frontier=frontier,
        verdict=frontier.verdict,
        selected_policy=frontier.selected_policy,
    )


__all__ = [
    "ALL_SECOND_CHECK_VERDICTS",
    "AsymmetricCostPoint",
    "BootstrapEstimate",
    "ConditionalInformationAudit",
    "ContingencyCube2x2x2",
    "ErrorCorrelationAudit",
    "FrontierPolicyPoint",
    "LatencyFrontierAudit",
    "POLICY_AND_GATE",
    "POLICY_C1_ONLY",
    "POLICY_C2_ONLY",
    "POLICY_OR_ESCALATE",
    "PairedCheckObservation",
    "PolicyBootstrapAudit",
    "PolicyCostAudit",
    "SecondCheckEvidenceReport",
    "VERDICT_ADD_AND_GATE",
    "VERDICT_ADD_OR_ESCALATE",
    "VERDICT_HARMFUL_VETO",
    "VERDICT_REDUNDANT_DROP",
    "bootstrap_second_check",
    "build_contingency_cube",
    "compute_conditional_information",
    "compute_error_correlation",
    "evaluate_composite_costs",
    "evaluate_latency_frontier",
    "evaluate_score_ensemble_cost",
    "evaluate_second_check",
]
