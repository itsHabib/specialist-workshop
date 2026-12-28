"""Compare verified decisions by cost once the candidate clears every safety floor."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
import math
import random
from statistics import fmean, mean
from typing import Any


@dataclass(frozen=True)
class SafetyFloorAudit:
    solvable_count: int
    unverified_false_passes: int
    false_abstain_rate: float
    mean_verifier_calls: float | None
    candidate_verified_pass_rate: float
    tier0_verified_pass_rate: float | None
    violation_reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.violation_reasons

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed}


@dataclass(frozen=True)
class _Interval:
    mean: float
    ci95_low: float
    ci95_high: float


@dataclass(frozen=True)
class UtilityBootstrapAudit:
    row_count: int
    group_count: int
    bootstrap_rounds: int
    seed: int
    multiplicative_regret: _Interval
    cost_saved_vs_tier0: _Interval
    relative_cost_saved_vs_tier0: _Interval

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LexicographicGateReport:
    verdict: str
    row_count: int
    group_count: int
    safety_floor: SafetyFloorAudit
    utility: UtilityBootstrapAudit | None
    reasons: tuple[str, ...]

    @property
    def violation_reasons(self) -> tuple[str, ...]:
        return self.safety_floor.violation_reasons

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "row_count": self.row_count,
            "group_count": self.group_count,
            "safety_floor": self.safety_floor.to_dict(),
            "utility": self.utility.to_dict() if self.utility else None,
            "violation_reasons": list(self.violation_reasons),
            "reasons": list(self.reasons),
        }


def _number(value: Any, field: str, *, positive: bool = False) -> float:
    if type(value) not in (float, int):
        raise ValueError(f"{field} must be numeric")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} exceeds the finite range") from exc
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        bound = "positive" if positive else "non-negative"
        raise ValueError(f"{field} must be finite and {bound}")
    return result


def _flag(row: Mapping[str, Any], *fields: str, default: bool | None = None) -> bool | None:
    values = []
    for field in fields:
        if field in row:
            value = row[field]
            if type(value) not in (bool, int) or value not in (0, 1):
                raise ValueError(f"{field} must be boolean or 0/1")
            values.append(bool(value))
    if len(set(values)) > 1:
        raise ValueError(f"conflicting flags for {fields[0]}")
    return values[0] if values else default


def _draw_mean(values: Sequence[float]) -> float:
    try:
        return fmean(values)
    except OverflowError:
        # A sum can overflow while its mean is still representable.
        return mean(values)


def _bootstrap(
    pairs: Sequence[tuple[str, Mapping[str, Any]]], rounds: int, seed: int,
) -> UtilityBootstrapAudit:
    groups = defaultdict(list)
    for gid, row in pairs:
        picked = _number(row.get("candidate_cost", row.get("picked_cost")), "candidate_cost")
        oracle = _number(row.get("cheapest_valid_cost", row.get("oracle_cost")), "cheapest_valid_cost", positive=True)
        tier0 = _number(row.get("tier0_cost"), "tier0_cost", positive=True)
        # Preserve decimal boundaries such as a 10% cap for costs 1.1 and 1.
        cost, best, baseline = (Fraction(str(x)) for x in (picked, oracle, tier0))
        saved = baseline - cost
        groups[gid].append((cost / best - 1, saved, saved / baseline))

    # Each group gets one vote regardless of the number of rows it contains.
    exact = [tuple(map(mean, zip(*groups[gid]))) for gid in sorted(groups)]
    try:
        means = [tuple(map(float, row)) for row in exact]
    except OverflowError as exc:
        raise ValueError("cost ratio exceeds the finite range") from exc
    rng = random.Random(seed)
    n = len(means)
    samples = [[], [], []]
    for _ in range(rounds):
        draw = rng.choices(means, k=n)
        for estimates, column in zip(samples, zip(*draw)):
            estimates.append(_draw_mean(column))
    intervals = []
    for estimates, column in zip(samples, zip(*exact)):
        estimates.sort()
        intervals.append(_Interval(
            float(mean(column)), estimates[math.ceil(rounds * 0.025) - 1], estimates[math.ceil(rounds * 0.975) - 1],
        ))
    return UtilityBootstrapAudit(len(pairs), n, rounds, seed, *intervals)


def evaluate_lexicographic_utility_gate(
    records: Sequence[Mapping[str, Any]],
    *,
    alpha_max: float = 0.05,
    verifier_call_budget: float | None = None,
    max_verified_pass_drop: float | None = 0.0,
    max_regret: float | None = None,
    min_cost_saving: float = 0.0,
    bootstrap_rounds: int = 2000,
    seed: int = 17,
) -> LexicographicGateReport:
    """Check row-level safety first, then bootstrap paired group means.

    A non-abstention releases a pick. It must have affirmative candidate_verified
    evidence and pass verification. A combined candidate_verified_pass flag
    can supply both. Solvable rows may all supply tier0_pass for non-inferiority.
    Cost comparisons require a solved pair, positive tier0_cost and
    cheapest_valid_cost, and nonnegative candidate_cost. The regret ceiling
    applies to the observed group-equal mean, regardless of the upper CI.
    """
    if not records:
        raise ValueError("records must be non-empty")
    if type(bootstrap_rounds) is not int or bootstrap_rounds < 1 or type(seed) is not int:
        raise ValueError("bootstrap_rounds must be a positive integer and seed an integer")
    if _number(alpha_max, "alpha_max") > 1:
        raise ValueError("alpha_max must be at most 1")
    if max_verified_pass_drop is not None and _number(max_verified_pass_drop, "max_verified_pass_drop") > 1:
        raise ValueError("max_verified_pass_drop must be at most 1")
    _number(min_cost_saving, "min_cost_saving")
    if max_regret is not None:
        _number(max_regret, "max_regret")
    if verifier_call_budget is not None:
        _number(verifier_call_budget, "verifier_call_budget")

    groups = set()
    pairs = []
    calls = []
    tier0_flags = []
    solvable_count = false_passes = false_abstains = verified_count = 0
    for index, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {index} must be a mapping")
        gid = row.get("group_id")
        if type(gid) not in (str, int) or not str(gid).strip():
            raise ValueError(f"row {index} needs a non-empty group_id")
        gid = str(gid).strip()
        groups.add(gid)
        solvable = _flag(row, "solvable")
        if solvable is None:
            raise ValueError(f"row {index} needs a solvable flag")
        abstained = _flag(row, "candidate_abstained", "candidate_abstain", "abstained", "abstain", default=False)
        combined = _flag(row, "candidate_verified_pass", "verified_pass")
        verified = _flag(row, "candidate_verified", "verified", default=combined)
        passed = _flag(
            row, "candidate_pass", "candidate_passed", "verification_passed", "verifier_pass", "verifier_passed",
            default=True,
        )
        valid = solvable and verified and passed and combined is not False
        if "verifier_calls" in row or verifier_call_budget is not None:
            calls.append(_number(row.get("verifier_calls"), "verifier_calls"))
        if not abstained and not valid:
            false_passes += 1
        if solvable:
            solvable_count += 1
            baseline = _flag(row, "tier0_pass", "tier0_passed", "tier0_verified_pass")
            if baseline is not None:
                tier0_flags.append(baseline)
            if abstained:
                false_abstains += 1
            elif valid:
                verified_count += 1
                if baseline is not False:
                    pairs.append((gid, row))

    if tier0_flags and len(tier0_flags) != solvable_count:
        raise ValueError("tier0_pass must be supplied for all solvable rows or none")
    rate = false_abstains / solvable_count if solvable_count else 0.0
    mean_calls = mean(calls) if len(calls) == len(records) else None
    failures = []
    if false_passes:
        failures.append("UNVERIFIED_FALSE_PASSES")
    if rate > alpha_max:
        failures.append("FALSE_ABSTAIN_RATE_EXCEEDED")
    if verifier_call_budget is not None and mean_calls > verifier_call_budget:
        failures.append("VERIFIER_CALL_BUDGET_EXCEEDED")
    if tier0_flags and max_verified_pass_drop is not None:
        if (sum(tier0_flags) - verified_count) / solvable_count > max_verified_pass_drop:
            failures.append("VERIFIED_PASS_DROP_EXCEEDED")
    safety = SafetyFloorAudit(
        solvable_count, false_passes, rate, mean_calls,
        verified_count / solvable_count if solvable_count else 0.0,
        sum(tier0_flags) / solvable_count if tier0_flags else None, tuple(failures),
    )
    if not safety.passed:
        return LexicographicGateReport(
            "SAFETY_FLOOR_VIOLATED", len(records), len(groups), safety, None, safety.violation_reasons,
        )

    utility = _bootstrap(pairs, bootstrap_rounds, seed) if pairs else None
    reasons = []
    if not utility or utility.group_count < 2:
        reasons.append("INSUFFICIENT_GROUPS")
    if utility:
        if utility.cost_saved_vs_tier0.ci95_low <= 0:
            reasons.append("COST_SAVING_CI_NOT_POSITIVE")
        if utility.cost_saved_vs_tier0.mean < min_cost_saving:
            reasons.append("MIN_COST_SAVING_NOT_MET")
        if max_regret is not None and utility.multiplicative_regret.mean > max_regret:
            reasons.append("MAX_REGRET_EXCEEDED")
    verdict = "KEEP_TIER0" if reasons else "PROMOTE_UTILITY_WIN"
    return LexicographicGateReport(verdict, len(records), len(groups), safety, utility, tuple(reasons))


def build_demo_utility_gate_records() -> list[dict[str, Any]]:
    """Two equivalent query plans per group with different retrieval costs."""
    return [
        {
            "group_id": f"query-{group}", "solvable": True, "candidate_abstained": False,
            "candidate_verified": True, "candidate_pass": True, "tier0_pass": True,
            "verifier_calls": 1, "candidate_cost": 10 + group + step,
            "tier0_cost": 30 + 3 * group, "cheapest_valid_cost": 10 + group,
        }
        for group in range(8) for step in range(2)
    ]
