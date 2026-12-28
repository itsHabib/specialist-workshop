"""Compare five search policies on paired cases under one verifier budget."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
import math
import random
from statistics import mean
from typing import Any

from .lexicographic_gate import _flag, _number
from .verifier_alignment import _identifier


ARM1_DEFAULT_POLICY = "arm1_default_policy"
ARM2_UNLOCKED_DOMAIN = "arm2_unlocked_domain"
ARM3_BLIND_SEARCH = "arm3_blind_search"
ARM4_SPECIALIST_GUIDED_SEARCH = "arm4_specialist_guided_search"
ARM5_HEAVY_LLM_OR_POSTTRAIN = "arm5_heavy_llm_or_posttrain"
BAKEOFF_ARMS = (
    ARM1_DEFAULT_POLICY, ARM2_UNLOCKED_DOMAIN, ARM3_BLIND_SEARCH,
    ARM4_SPECIALIST_GUIDED_SEARCH, ARM5_HEAVY_LLM_OR_POSTTRAIN,
)
_COSTS = ("cycle_cost", "action_count", "context_switches")
_Grouped = dict[str, list[tuple[Fraction, ...]]]

__all__ = [
    "ARM1_DEFAULT_POLICY", "ARM2_UNLOCKED_DOMAIN", "ARM3_BLIND_SEARCH",
    "ARM4_SPECIALIST_GUIDED_SEARCH", "ARM5_HEAVY_LLM_OR_POSTTRAIN", "BAKEOFF_ARMS",
    "MissingMandatoryArmError", "BakeoffArmReport", "BakeoffLift", "FiveWayBakeoffReport",
    "evaluate_five_way_bakeoff", "build_demo_five_way_bakeoff_payload",
]


class MissingMandatoryArmError(ValueError):
    """A paired comparison lacks the specialist-guided search control."""


@dataclass(frozen=True)
class BakeoffArmReport:
    mean_score: float
    mean_costs: dict[str, float]
    cost_ratios: dict[str, float | None]
    fragmentation_passed: bool
    max_observed_verifier_evals: int


@dataclass(frozen=True)
class BakeoffLift:
    mean: float
    ci95_low: float
    ci95_high: float


@dataclass(frozen=True)
class FiveWayBakeoffReport:
    verdict: str
    winner: str | None
    group_count: int
    case_count: int
    arms: dict[str, BakeoffArmReport]
    arm5_vs_arm4: BakeoffLift
    arm5_vs_arm3: BakeoffLift
    arm4_vs_arm3: BakeoffLift
    max_verifier_evals: int
    min_lift: float
    bootstrap_rounds: int
    seed: int
    cost_budgets: dict[str, float]
    max_deploy_vram_gb: float
    arm5_deploy_vram_gb: float | None
    distilled_student_vram_gb: float | None
    effective_deploy_vram_gb: float | None
    arm4_guidance_spec: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cost(value: Any, field: str) -> Fraction:
    # Preserve integer counters beyond 2**53 and decimal budget boundaries.
    _number(value, field)
    return Fraction(str(value))


def _observation(row: Mapping[str, Any]) -> tuple[Fraction, ...]:
    solved = _flag(row, "solved")
    if "score" in row:
        score = _number(row["score"], "score")
        if score > 1:
            raise ValueError("score must be in [0, 1]")
        if solved is not None and score != solved:
            raise ValueError("conflicting solved and score")
    elif solved is not None:
        score = int(solved)
    else:
        raise ValueError("each arm needs solved or score")

    metrics = row.get("cost_metrics", {})
    if not isinstance(metrics, Mapping):
        raise ValueError("cost_metrics must be a mapping")
    values = [Fraction(str(score))]
    for field in _COSTS:
        value = _cost(metrics.get(field, row.get(field)), field)
        if field in metrics and field in row and value != _cost(row[field], field):
            raise ValueError(f"conflicting {field} values")
        values.append(value)
    return tuple(values)


def _require_arms(present: Mapping) -> None:
    if ARM4_SPECIALIST_GUIDED_SEARCH not in present:
        raise MissingMandatoryArmError(f"missing mandatory arm {ARM4_SPECIALIST_GUIDED_SEARCH}")
    if set(present) != set(BAKEOFF_ARMS):
        raise ValueError("each case must include exactly the five canonical arms")


def _paired_groups(
    records: Sequence[Mapping], budget: int,
) -> tuple[_Grouped, int, dict[str, int]]:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("records must be a nonempty sequence of arm results")
    groups = defaultdict(lambda: defaultdict(list))
    pairs = defaultdict(Counter)
    peaks = dict.fromkeys(BAKEOFF_ARMS, 0)
    for i, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"row {i} must be a mapping")
        gid = _identifier(row, "group_id", i)
        case = _identifier(row, "case_id", i) if "case_id" in row else None
        if "arms" in row:
            batch = row["arms"]
            if "arm" in row or not isinstance(batch, Mapping):
                raise ValueError(f"row {i} needs either arm or an arms mapping")
            _require_arms(batch)
        else:
            arm = row.get("arm")
            if arm not in BAKEOFF_ARMS:
                raise ValueError(f"row {i} needs a canonical arm")
            batch = {arm: row}
        for arm, result in batch.items():
            if not isinstance(result, Mapping):
                raise ValueError(f"row {i} needs a mapping for {arm}")
            if "arms" in row:
                if result.get("arm", arm) != arm:
                    raise ValueError(f"row {i} has conflicting arm names")
                for key, expected in (("group_id", gid), ("case_id", case)):
                    if key in result and _identifier(result, key, i) != expected:
                        raise ValueError(f"row {i} has conflicting {key} values")
            calls = result.get("verifier_evals")
            if type(calls) is not int or not 0 <= calls <= budget:
                raise ValueError(f"{arm} verifier_evals must be an integer in [0, max_verifier_evals={budget}]")
            peaks[arm] = max(peaks[arm], calls)
            pairs[gid, case][arm] += 1
            groups[gid][arm].append(_observation(result))

    for (_, case), counts in pairs.items():
        _require_arms(counts)
        if len(set(counts.values())) != 1 or (case is not None and max(counts.values()) > 1):
            raise ValueError("duplicate case_id or unequal case counts across arms")
    if len(groups) < 2:
        raise ValueError("at least two independent groups are required")
    grouped = {
        arm: [tuple(map(mean, zip(*groups[gid][arm]))) for gid in sorted(groups)]
        for arm in BAKEOFF_ARMS
    }
    return grouped, sum(c[ARM1_DEFAULT_POLICY] for c in pairs.values()), peaks


def _lifts(grouped: _Grouped, rounds: int, seed: int) -> tuple[BakeoffLift, ...]:
    """Use the same group draws for all three paired differences."""
    blind, guided, heavy = (grouped[arm] for arm in BAKEOFF_ARMS[2:])
    deltas = [(h[0] - g[0], h[0] - b[0], g[0] - b[0]) for b, g, h in zip(blind, guided, heavy)]
    # Sum integer units so a constant lift of 0.02 cannot round below its cutoff.
    unit = math.lcm(*(v.denominator for row in deltas for v in row))
    units = [tuple(int(v * unit) for v in row) for row in deltas]
    n = len(units)
    rng = random.Random(seed)
    draws = [[], [], []]
    for _ in range(rounds):
        sample = rng.choices(units, k=n)
        for col, estimates in zip(zip(*sample), draws):
            estimates.append(sum(col))
    intervals = []
    for col, estimates in zip(zip(*units), draws):
        estimates.sort()
        # With fewer than one draw per 2.5% tail, use the full support
        # of the bootstrap mean instead of treating a lucky draw as proof.
        if rounds < 40:
            low, high = min(col) * n, max(col) * n
        else:
            low = estimates[math.ceil(rounds * 0.025) - 1]
            high = estimates[math.ceil(rounds * 0.975) - 1]
        intervals.append(BakeoffLift(sum(col) / (unit * n), low / (unit * n), high / (unit * n)))
    return tuple(intervals)


def _finite(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError("cost ratio or budget exceeds the finite range") from exc


def _compare_costs(
    grouped: _Grouped,
    peaks: dict[str, int],
    ratios: dict[str, Fraction],
    baseline_budgets: Mapping[str, float] | None,
) -> tuple[dict[str, BakeoffArmReport], dict[str, float]]:
    means = {arm: tuple(map(mean, zip(*rows))) for arm, rows in grouped.items()}
    reference = dict(zip(_COSTS, means[ARM1_DEFAULT_POLICY][1:]))
    if baseline_budgets is None:
        caps = {k: reference[k] * ratios[k] for k in _COSTS}
    else:
        if not isinstance(baseline_budgets, Mapping) or set(baseline_budgets) != set(_COSTS):
            raise ValueError(f"baseline_budgets requires exactly {_COSTS}")
        caps = {k: _cost(baseline_budgets[k], k) for k in _COSTS}

    arms = {}
    for arm, (score, *values) in means.items():
        costs = dict(zip(_COSTS, values))
        relative = {}
        for k, cost in costs.items():
            if reference[k]:
                relative[k] = _finite(cost / reference[k])
            else:
                relative[k] = None if cost else 1.0
        arms[arm] = BakeoffArmReport(
            float(score), {k: float(cost) for k, cost in costs.items()}, relative,
            all(costs[k] <= caps[k] for k in _COSTS), peaks[arm],
        )
    return arms, {k: _finite(cap) for k, cap in caps.items()}


def evaluate_five_way_bakeoff(
    records: Sequence[Mapping[str, Any]],
    *,
    max_verifier_evals: int = 16,
    min_lift: float = 0.02,
    max_deploy_vram_gb: float = 8.0,
    max_cycle_cost_ratio: float = 1.25,
    max_action_count_ratio: float = 1.5,
    max_context_switches_ratio: float = 1.5,
    bootstrap_rounds: int = 2000,
    seed: int = 17,
    baseline_budgets: Mapping[str, float] | None = None,
    arm5_deploy_vram_gb: float | None = None,
    distilled_student_vram_gb: float | None = None,
) -> FiveWayBakeoffReport:
    """Compare complete groups with paired 95% percentile bootstrap intervals.

    All arms face the same per-case call cap. Explicit baseline_budgets are
    absolute cost limits. Ratios always compare with arm 1, using 1 for 0/0
    and null for a positive cost over zero. A deployment estimate is required
    before approval. Guidance metadata records the resource targets.
    """
    if type(max_verifier_evals) is not int or max_verifier_evals < 0:
        raise ValueError("max_verifier_evals must be a nonnegative integer")
    if type(bootstrap_rounds) is not int or bootstrap_rounds < 1 or type(seed) is not int:
        raise ValueError("bootstrap_rounds must be a positive integer and seed an integer")
    if _number(min_lift, "min_lift") > 1:
        raise ValueError("min_lift must be at most 1")
    ratios = {
        "cycle_cost": _cost(max_cycle_cost_ratio, "max_cycle_cost_ratio"),
        "action_count": _cost(max_action_count_ratio, "max_action_count_ratio"),
        "context_switches": _cost(max_context_switches_ratio, "max_context_switches_ratio"),
    }
    _number(max_deploy_vram_gb, "max_deploy_vram_gb")
    if arm5_deploy_vram_gb is not None:
        _number(arm5_deploy_vram_gb, "arm5_deploy_vram_gb")
    if distilled_student_vram_gb is not None:
        _number(distilled_student_vram_gb, "distilled_student_vram_gb")
    effective = arm5_deploy_vram_gb
    if distilled_student_vram_gb is not None and (
        effective is None or distilled_student_vram_gb <= max_deploy_vram_gb < effective
    ):
        effective = distilled_student_vram_gb

    grouped, cases, peaks = _paired_groups(records, max_verifier_evals)
    arms, budgets = _compare_costs(grouped, peaks, ratios, baseline_budgets)
    vs_guided, vs_blind, guidance = _lifts(grouped, bootstrap_rounds, seed)
    guided, heavy = ARM4_SPECIALIST_GUIDED_SEARCH, ARM5_HEAVY_LLM_OR_POSTTRAIN
    # Stable tie breaking favors the simpler compliant policy.
    eligible = [arm for arm in BAKEOFF_ARMS[:-1] if arms[arm].fragmentation_passed]
    winner = max(eligible, key=lambda arm: arms[arm].mean_score, default=None)
    if not arms[heavy].fragmentation_passed:
        verdict = "BLOCK_FRAGMENTATION_REGRESSION"
    elif vs_guided.ci95_low < min_lift or (winner and arms[winner].mean_score >= arms[heavy].mean_score):
        if winner is None:
            verdict = "BLOCK_FRAGMENTATION_REGRESSION"
        elif winner == guided:
            verdict = "KEEP_ARM4_SPECIALIST_GUIDED_SEARCH"
        else:
            verdict = "KEEP_LOWER_ARM"
    elif effective is None:
        raise ValueError("arm5_deploy_vram_gb or distilled_student_vram_gb is required for approval")
    elif effective > max_deploy_vram_gb:
        verdict = "BLOCK_VRAM_BUDGET_EXCEEDED"
    else:
        verdict = "APPROVE_STEP4_POSTTRAIN"
        winner = heavy
    return FiveWayBakeoffReport(
        verdict, winner, len(grouped[guided]), cases, arms, vs_guided, vs_blind, guidance,
        max_verifier_evals, min_lift, bootstrap_rounds, seed, budgets, max_deploy_vram_gb,
        arm5_deploy_vram_gb, distilled_student_vram_gb, effective,
        {
            "ranker": "ColumnMajorHistGBDT or margin scorer with AbstainSinkCalibrator",
            "role": "Order search mutations locally, then verify candidates.",
            "cpu_latency_target": "< 2 ms",
            "gpu_vram_gb": 0,
        },
    )


def build_demo_five_way_bakeoff_payload() -> dict[str, Any]:
    """Synthetic packet routes with two supplied rankings of available paths.

    A local queue hint occasionally goes stale. A second ranking has fresher
    information. These traces illustrate the decision rule without model calls.
    """
    records = []
    routes = list(range(8))
    for group in range(8):
        for case in range(2):
            recent = (group + 4 * case) % len(routes)
            hint = 0 if group == 7 else recent
            # A later queue change is unavailable to either ranking.
            destination = 0 if (group, case) == (6, 0) else recent
            orders = (
                [0], routes[:2], routes[:4],
                sorted(routes, key=lambda i: abs(i - hint))[:4],
                sorted(routes, key=lambda i: abs(i - recent))[:4],
            )
            arms = {}
            for arm, order in zip(BAKEOFF_ARMS, orders):
                arms[arm] = {
                    "solved": destination in order,
                    "verifier_evals": order.index(destination) + 1 if destination in order else len(order),
                    "cost_metrics": {"cycle_cost": 8 + case, "action_count": 4, "context_switches": 1},
                }
            records.append({"group_id": f"route-{group}", "case_id": case, "arms": arms})
    return {"records": records, "max_verifier_evals": 4, "arm5_deploy_vram_gb": 8.0}
