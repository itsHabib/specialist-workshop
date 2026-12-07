"""Specialist Workshop 7.0: Reachable-horizon regret, monotone abstention guards,
candidate-conditioned spatial patch projection, and shrink-vs-split bottleneck sizing.

All primitives are strictly domain-neutral and zero-dependency (Python stdlib only).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


@dataclass(frozen=True)
class UnitResidualObservation:
    """Per-unit outcome measurement for evaluating a candidate chain against feasible primitives."""

    unit_id: str
    candidate_loss: float
    primitive_losses: tuple[float, ...]
    allowance: float = 0.0
    dominant_axis: str = "primary"


@dataclass(frozen=True)
class ReachableRegretResult:
    """Separates true candidate suboptimality from structural environment floors."""

    max_excess_regret: float
    mean_excess_regret: float
    raw_unadjusted_max: float
    false_failure_gap: float
    passes_budget: bool
    violating_unit_ids: tuple[str, ...]
    unreachable_floor_unit_ids: tuple[str, ...]
    per_unit_excess: Mapping[str, float]


class ReachableHorizonRegretScorer:
    """Grades candidate chains by excess regret above the union of feasible single primitives.

    Raw worst-case loss ``max_u loss(u, chain)`` conflates policy suboptimality with units
    that no feasible primitive in the catalog can drive to zero. Subtracting each unit's
    achievable oracle floor ``min_p loss(u, p)`` plus allowance & numerical tolerance isolates
    actionable excess regret.
    """

    def __init__(self, *, tolerance: float = 0.15, budget: float = 0.0, floor_threshold: float = 1.0) -> None:
        if tolerance < 0.0:
            raise ValueError("tolerance must be non-negative")
        if budget < 0.0:
            raise ValueError("budget must be non-negative")
        self.tolerance = float(tolerance)
        self.budget = float(budget)
        self.floor_threshold = float(floor_threshold)

    def score(self, observations: Sequence[UnitResidualObservation]) -> ReachableRegretResult:
        if not observations:
            raise ValueError("observations must be non-empty")

        per_unit: dict[str, float] = {}
        violating: list[str] = []
        floor_units: list[str] = []
        raw_max = 0.0

        for obs in observations:
            if not obs.primitive_losses:
                raise ValueError(f"unit {obs.unit_id!r} must supply at least one feasible primitive loss")
            oracle_floor = min(float(x) for x in obs.primitive_losses)
            cand_loss = float(obs.candidate_loss)
            raw_max = max(raw_max, cand_loss)
            if oracle_floor > self.floor_threshold:
                floor_units.append(obs.unit_id)

            excess = max(0.0, cand_loss - oracle_floor - float(obs.allowance) - self.tolerance)
            per_unit[obs.unit_id] = excess
            if excess > self.budget:
                violating.append(obs.unit_id)

        max_excess = max(per_unit.values())
        mean_excess = sum(per_unit.values()) / len(per_unit)
        return ReachableRegretResult(
            max_excess_regret=max_excess,
            mean_excess_regret=mean_excess,
            raw_unadjusted_max=raw_max,
            false_failure_gap=max(0.0, raw_max - max_excess),
            passes_budget=(len(violating) == 0),
            violating_unit_ids=tuple(violating),
            unreachable_floor_unit_ids=tuple(floor_units),
            per_unit_excess=per_unit,
        )


@dataclass(frozen=True)
class AbstentionTraceRow:
    """Out-of-fold record comparing a primary tier's pick against its downstream fallback."""

    record_id: str
    group_id: str
    confidence: float
    tier_choice: str
    fallback_choice: str
    valid_choices: frozenset[str]


@dataclass(frozen=True)
class AbstentionAuditReport:
    """Result of auditing whether abstaining to a downstream fallback improves accuracy."""

    recommended_threshold: float
    fallback_disabled: bool
    full_tier_accuracy: float
    full_fallback_accuracy: float
    calibrated_cascade_accuracy: float
    declined_slice_count: int
    declined_slice_tier_accuracy: float
    declined_slice_fallback_accuracy: float
    declined_slice_lift: float
    improved_groups: int
    degraded_groups: int


class MonotoneAbstentionGuard:
    """Prevents accuracy-losing abstention when a downstream fallback is weaker than a true oracle.

    A tier is only permitted to abstain below ``tau`` if the downstream fallback achieves
    strictly positive accuracy lift on the declined slice ``confidence < tau`` without
    degrading more held-out groups than it improves. Otherwise ``recommended_threshold`` is
    locked to ``-inf`` (``fallback_disabled=True``).
    """

    def __init__(self, *, min_declined_support: int = 5, min_lift: float = 0.01) -> None:
        if min_declined_support < 1:
            raise ValueError("min_declined_support must be >= 1")
        self.min_declined_support = int(min_declined_support)
        self.min_lift = float(min_lift)

    def calibrate(
        self,
        rows: Sequence[AbstentionTraceRow],
        candidate_thresholds: Sequence[float] | None = None,
    ) -> AbstentionAuditReport:
        if not rows:
            raise ValueError("rows must be non-empty")

        n = len(rows)
        tier_hits = [r.tier_choice in r.valid_choices for r in rows]
        fb_hits = [r.fallback_choice in r.valid_choices for r in rows]
        full_tier_acc = sum(tier_hits) / n
        full_fb_acc = sum(fb_hits) / n

        if candidate_thresholds is None:
            uniq = sorted({round(float(r.confidence), 6) for r in rows})
            thresholds = uniq
        else:
            thresholds = sorted(float(t) for t in candidate_thresholds)

        groups = sorted({r.group_id for r in rows})
        best_tau = -math.inf
        best_acc = full_tier_acc
        best_stats = (0, full_tier_acc, full_fb_acc, 0.0, 0, 0)

        for tau in thresholds:
            declined_idx = [i for i, r in enumerate(rows) if r.confidence < tau]
            if len(declined_idx) < self.min_declined_support:
                continue

            dec_tier_acc = sum(tier_hits[i] for i in declined_idx) / len(declined_idx)
            dec_fb_acc = sum(fb_hits[i] for i in declined_idx) / len(declined_idx)
            lift = dec_fb_acc - dec_tier_acc
            if lift < self.min_lift:
                continue

            # Group-level non-degradation check
            imp_g = 0
            deg_g = 0
            for g in groups:
                g_idx = [i for i, r in enumerate(rows) if r.group_id == g]
                base_g = sum(tier_hits[i] for i in g_idx)
                casc_g = sum(fb_hits[i] if rows[i].confidence < tau else tier_hits[i] for i in g_idx)
                if casc_g > base_g:
                    imp_g += 1
                elif casc_g < base_g:
                    deg_g += 1

            if deg_g > imp_g:
                continue

            casc_acc = sum(
                fb_hits[i] if rows[i].confidence < tau else tier_hits[i]
                for i in range(n)
            ) / n
            if casc_acc > best_acc + 1e-12:
                best_acc = casc_acc
                best_tau = tau
                best_stats = (len(declined_idx), dec_tier_acc, dec_fb_acc, lift, imp_g, deg_g)

        disabled = not math.isfinite(best_tau)
        return AbstentionAuditReport(
            recommended_threshold=best_tau,
            fallback_disabled=disabled,
            full_tier_accuracy=full_tier_acc,
            full_fallback_accuracy=full_fb_acc,
            calibrated_cascade_accuracy=best_acc,
            declined_slice_count=best_stats[0],
            declined_slice_tier_accuracy=best_stats[1],
            declined_slice_fallback_accuracy=best_stats[2],
            declined_slice_lift=best_stats[3],
            improved_groups=best_stats[4],
            degraded_groups=best_stats[5],
        )


@dataclass(frozen=True)
class CandidateFootprintSpec:
    """Action parameters conditioned against a 2D spatial context grid."""

    candidate_id: str
    footprint_scale: float
    reach_limit: float
    orientation_quarters: int = 0


@dataclass(frozen=True)
class ProjectedCandidatePatch:
    """Candidate-conditioned spatial residual patch and ranker-differentiating descriptors."""

    candidate_id: str
    residual_grid: tuple[tuple[float, ...], ...]
    descriptor_names: tuple[str, ...]
    descriptors: tuple[float, ...]


class CandidateRelativePatchProjector:
    """Projects a 2D context grid through each candidate's parameters for listwise ranking.

    A context-only patch ``P(x)`` is identical across all candidates ``c_1, ..., c_m`` of a
    record, causing additive features to cancel out in listwise score differences. Conditioning
    each cell on ``(clearance(x) - footprint(c), reach(c) - depth(x))`` and rotating into the
    candidate's orientation frame breaks candidate invariance cleanly.
    """

    DESCRIPTOR_NAMES: tuple[str, ...] = (
        "fit_coverage",
        "tight_clearance_fraction",
        "bottleneck_margin_p10",
        "footprint_utilization",
        "excess_reach_ratio",
        "orientation_top_heavy_delta",
        "interior_slack_mean",
        "boundary_violation_fraction",
    )

    @staticmethod
    def _rotate_grid(grid: Sequence[Sequence[float]], quarters: int) -> list[list[float]]:
        mat = [list(map(float, row)) for row in grid]
        q = quarters % 4
        for _ in range(q):
            mat = [list(row) for row in zip(*mat[::-1])]
        return mat

    def project(
        self,
        clearance_grid: Sequence[Sequence[float]],
        depth_grid: Sequence[Sequence[float]],
        candidate: CandidateFootprintSpec,
    ) -> ProjectedCandidatePatch:
        if not clearance_grid or not clearance_grid[0]:
            raise ValueError("clearance_grid must be non-empty 2D")
        h = len(clearance_grid)
        w = len(clearance_grid[0])
        if len(depth_grid) != h or any(len(r) != w for r in depth_grid) or any(len(r) != w for r in clearance_grid):
            raise ValueError("clearance_grid and depth_grid must share identical HxW shape")
        if candidate.footprint_scale <= 0.0 or candidate.reach_limit <= 0.0:
            raise ValueError("candidate footprint_scale and reach_limit must be positive")

        c_rot = self._rotate_grid(clearance_grid, candidate.orientation_quarters)
        d_rot = self._rotate_grid(depth_grid, candidate.orientation_quarters)
        hr, wr = len(c_rot), len(c_rot[0])

        residuals: list[tuple[float, ...]] = []
        margins: list[float] = []
        fit_cells = 0
        tight_cells = 0
        util_sum = 0.0
        max_depth = 0.0
        interior_slack: list[float] = []
        boundary_violations = 0
        boundary_total = 0
        top_sum = 0.0
        bot_sum = 0.0

        for r in range(hr):
            row_vals: list[float] = []
            is_boundary_r = (r == 0 or r == hr - 1)
            for col in range(wr):
                clr = c_rot[r][col]
                dep = d_rot[r][col]
                max_depth = max(max_depth, dep)
                clr_margin = clr - candidate.footprint_scale
                reach_margin = candidate.reach_limit - dep
                eff_margin = min(clr_margin, reach_margin)
                row_vals.append(eff_margin)
                margins.append(eff_margin)

                if eff_margin >= 0.0:
                    fit_cells += 1
                    if clr > 0.0:
                        util_sum += min(1.0, candidate.footprint_scale / clr)
                    if clr_margin <= 0.15 * candidate.footprint_scale:
                        tight_cells += 1

                is_boundary = is_boundary_r or col == 0 or col == wr - 1
                if is_boundary:
                    boundary_total += 1
                    if eff_margin < 0.0:
                        boundary_violations += 1
                else:
                    interior_slack.append(eff_margin)

                if r < hr / 2.0:
                    top_sum += eff_margin
                else:
                    bot_sum += eff_margin

            residuals.append(tuple(row_vals))

        total_cells = hr * wr
        sorted_m = sorted(margins)
        p10_idx = min(len(sorted_m) - 1, max(0, int(0.10 * (len(sorted_m) - 1))))

        descriptors = (
            fit_cells / total_cells,
            tight_cells / total_cells,
            sorted_m[p10_idx],
            (util_sum / fit_cells) if fit_cells > 0 else 0.0,
            candidate.reach_limit / max(max_depth, 1e-6),
            (top_sum - bot_sum) / total_cells,
            (sum(interior_slack) / len(interior_slack)) if interior_slack else sorted_m[len(sorted_m) // 2],
            (boundary_violations / boundary_total) if boundary_total > 0 else 0.0,
        )
        return ProjectedCandidatePatch(
            candidate_id=candidate.candidate_id,
            residual_grid=tuple(residuals),
            descriptor_names=self.DESCRIPTOR_NAMES,
            descriptors=descriptors,
        )


@dataclass(frozen=True)
class PrimitiveThroughputOption:
    """Throughput primitive characterized by capacity limit, processing rate, and endurance."""

    primitive_id: str
    capacity: float
    throughput_rate: float
    max_workload_endurance: float = math.inf


@dataclass(frozen=True)
class ShrinkVsSplitDecision:
    """Cost-optimal choice between a single shrunk primitive and a coarse + rest split."""

    strategy: str  # "single_shrunk" | "two_pass_split"
    primary_primitive_id: str
    rest_primitive_id: str | None
    total_cost: float
    single_shrunk_cost: float
    two_pass_split_cost: float
    cost_advantage: float
    breakeven_bottleneck_fraction: float


class ShrinkVsSplitBottleneckSelector:
    """Resolves whether to shrink one primary primitive to fit a tight bottleneck or split into coarse + rest.

    Given total workload ``W``, bottleneck fraction ``f_tight in (0, 1]`` requiring capacity
    ``<= bottleneck_capacity``, and open fraction ``1 - f_tight`` permitting ``<= open_capacity``,
    compares:
      - ``single_shrunk``: run the fastest primitive fitting ``bottleneck_capacity`` across all ``W``
        (zero changeover or boundary-blending penalty).
      - ``two_pass_split``: run the fastest primitive fitting ``open_capacity`` on ``(1 - f_tight) * W``
        plus a rest pass fitting ``bottleneck_capacity`` on ``f_tight * W``, paying
        ``changeover_cost + blend_risk_cost``.
    """

    def __init__(self, *, changeover_cost: float, blend_risk_cost: float = 0.0) -> None:
        if changeover_cost < 0.0 or blend_risk_cost < 0.0:
            raise ValueError("changeover_cost and blend_risk_cost must be non-negative")
        self.changeover_cost = float(changeover_cost)
        self.blend_risk_cost = float(blend_risk_cost)

    def select(
        self,
        *,
        total_workload: float,
        bottleneck_fraction: float,
        bottleneck_capacity: float,
        open_capacity: float,
        catalog: Sequence[PrimitiveThroughputOption],
    ) -> ShrinkVsSplitDecision:
        if total_workload <= 0.0:
            raise ValueError("total_workload must be positive")
        if not (0.0 <= bottleneck_fraction <= 1.0):
            raise ValueError("bottleneck_fraction must be in [0, 1]")
        if bottleneck_capacity <= 0.0 or open_capacity < bottleneck_capacity:
            raise ValueError("require 0 < bottleneck_capacity <= open_capacity")

        tight_pool = [
            p for p in catalog
            if p.capacity <= bottleneck_capacity and p.throughput_rate > 0.0
        ]
        if not tight_pool:
            raise ValueError("no primitive in catalog fits bottleneck_capacity")

        # Best tight primitive capable of covering the full workload alone (if any)
        single_feasible = [p for p in tight_pool if p.max_workload_endurance >= total_workload]
        best_single = max(single_feasible, key=lambda p: p.throughput_rate) if single_feasible else None

        # Best tight primitive for just the rest workload
        rest_workload = bottleneck_fraction * total_workload
        rest_feasible = [p for p in tight_pool if p.max_workload_endurance >= rest_workload]
        if not rest_feasible:
            raise ValueError("no tight primitive has endurance for bottleneck rest workload")
        best_rest = max(rest_feasible, key=lambda p: p.throughput_rate)

        open_workload = (1.0 - bottleneck_fraction) * total_workload
        coarse_pool = [
            p for p in catalog
            if p.capacity <= open_capacity and p.throughput_rate > 0.0 and p.max_workload_endurance >= open_workload
        ]
        if not coarse_pool:
            raise ValueError("no coarse primitive in catalog fits open_capacity")
        best_coarse = max(coarse_pool, key=lambda p: p.throughput_rate)

        single_cost = (total_workload / best_single.throughput_rate) if best_single is not None else math.inf
        overhead = self.changeover_cost + self.blend_risk_cost

        if best_coarse.primitive_id == best_rest.primitive_id or bottleneck_fraction >= 1.0:
            split_cost = math.inf
            breakeven_f = 0.0
        else:
            split_cost = (
                (open_workload / best_coarse.throughput_rate)
                + (rest_workload / best_rest.throughput_rate)
                + overhead
            )
            # Solve W / R_single == (1 - f)*W / R_coarse + f*W / R_rest + overhead
            if best_single is not None and best_coarse.throughput_rate > best_rest.throughput_rate:
                unit_saving = total_workload * (
                    (1.0 / best_rest.throughput_rate) - (1.0 / best_coarse.throughput_rate)
                )
                # When R_single == R_rest: saving = (1 - f) * unit_saving vs overhead -> 1 - f* = overhead / unit_saving
                single_vs_coarse_gap = single_cost - (total_workload / best_coarse.throughput_rate) - overhead
                breakeven_f = max(0.0, min(1.0, single_vs_coarse_gap / unit_saving)) if unit_saving > 0 else 0.0
            else:
                breakeven_f = 1.0

        if single_cost <= split_cost:
            assert best_single is not None
            return ShrinkVsSplitDecision(
                strategy="single_shrunk",
                primary_primitive_id=best_single.primitive_id,
                rest_primitive_id=None,
                total_cost=single_cost,
                single_shrunk_cost=single_cost,
                two_pass_split_cost=split_cost,
                cost_advantage=split_cost - single_cost,
                breakeven_bottleneck_fraction=breakeven_f,
            )

        return ShrinkVsSplitDecision(
            strategy="two_pass_split",
            primary_primitive_id=best_coarse.primitive_id,
            rest_primitive_id=best_rest.primitive_id,
            total_cost=split_cost,
            single_shrunk_cost=single_cost,
            two_pass_split_cost=split_cost,
            cost_advantage=single_cost - split_cost,
            breakeven_bottleneck_fraction=breakeven_f,
        )
