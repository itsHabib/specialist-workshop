"""Domain-neutral post-training diagnostics: Pass@K vs Top-1 selection, checkpoint retention/forgetting, scaling frontiers, and counterfactual sensitivity."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Mapping, Sequence


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _grouped_bootstrap_ci(
    groups: Mapping[str, Sequence[float]],
    *,
    iters: int = 1000,
    seed: int = 17,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute (low, point_mean, high) bootstrap CI resampling whole groups."""
    if not groups:
        return (0.0, 0.0, 0.0)
    keys = sorted(groups.keys())
    group_means = [_mean(groups[k]) for k in keys]
    point = _mean(group_means)
    if len(group_means) == 1:
        return (round(point, 6), round(point, 6), round(point, 6))
    rng = random.Random(seed)
    n = len(group_means)
    samples = []
    for _ in range(max(100, iters)):
        draw = [group_means[rng.randrange(n)] for _ in range(n)]
        samples.append(sum(draw) / n)
    samples.sort()
    lo = _quantile(samples, alpha / 2.0)
    hi = _quantile(samples, 1.0 - alpha / 2.0)
    return (round(lo, 6), round(point, 6), round(hi, 6))


@dataclass(frozen=True)
class CapabilitySelectionReport:
    case_count: int
    group_count: int
    baseline_loss: float
    generator_top1_loss: float
    selected_loss: float
    pass_at_k_loss: dict[int, float]
    pass_at_k_solve_rate: dict[int, float]
    selection_gap: float
    verifier_recovered: float
    verifier_recovery_ratio: float
    gain_over_baseline_ci95: tuple[float, float, float]
    gain_over_top1_ci95: tuple[float, float, float]
    slice_summaries: dict[str, dict[str, Any]]
    prescription: str
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_count": self.case_count,
            "group_count": self.group_count,
            "baseline_loss": round(self.baseline_loss, 6),
            "generator_top1_loss": round(self.generator_top1_loss, 6),
            "selected_loss": round(self.selected_loss, 6),
            "pass_at_k_loss": {str(k): round(v, 6) for k, v in self.pass_at_k_loss.items()},
            "pass_at_k_solve_rate": {str(k): round(v, 6) for k, v in self.pass_at_k_solve_rate.items()},
            "selection_gap": round(self.selection_gap, 6),
            "verifier_recovered": round(self.verifier_recovered, 6),
            "verifier_recovery_ratio": round(self.verifier_recovery_ratio, 6),
            "gain_over_baseline_ci95": list(self.gain_over_baseline_ci95),
            "gain_over_top1_ci95": list(self.gain_over_top1_ci95),
            "slice_summaries": self.slice_summaries,
            "prescription": self.prescription,
            "rationale": self.rationale,
        }


def audit_capability_vs_selection(
    records: Sequence[Mapping[str, Any]],
    *,
    k_values: Sequence[int] = (1, 2, 4, 8),
    solve_threshold: float | None = None,
    shifted_slice: str | None = None,
    seed: int = 17,
) -> CapabilitySelectionReport:
    """Decompose multi-candidate decision errors into generator support (Pass@K) vs top-1 selection regret.

    Each record requires:
      - ``candidate_losses``: non-empty sequence of non-negative losses ordered by generator ranking
      - optional ``selected_loss`` or ``selected_index`` (defaults to ``candidate_losses[0]``)
      - optional ``baseline_loss`` (defaults to ``candidate_losses[0]``)
      - optional ``group_id`` (defaults to case index)
      - optional ``slices`` (iterable of slice tags)
    """
    if not records:
        raise ValueError("records must be non-empty")
    ks = tuple(sorted({int(k) for k in k_values if int(k) >= 1}))
    if not ks:
        raise ValueError("k_values must contain at least one integer >= 1")

    base_losses: list[float] = []
    top1_losses: list[float] = []
    sel_losses: list[float] = []
    pass_k_lists: dict[int, list[float]] = {k: [] for k in ks}
    solve_k_lists: dict[int, list[float]] = {k: [] for k in ks}

    grp_gain_base: dict[str, list[float]] = {}
    grp_gain_top1: dict[str, list[float]] = {}
    by_slice: dict[str, list[tuple[float, float, float, float]]] = {}

    max_k = ks[-1]
    for idx, rec in enumerate(records):
        raw_cands = rec.get("candidate_losses")
        if not isinstance(raw_cands, Sequence) or len(raw_cands) == 0:
            raise ValueError(f"record {idx} missing non-empty candidate_losses")
        cands = [float(v) for v in raw_cands]
        if any(math.isnan(v) or math.isinf(v) for v in cands):
            raise ValueError(f"record {idx} contains non-finite candidate_losses")

        top1 = cands[0]
        if "selected_loss" in rec and rec["selected_loss"] is not None:
            sel = float(rec["selected_loss"])
        elif "selected_index" in rec and rec["selected_index"] is not None:
            sel = cands[int(rec["selected_index"])]
        else:
            sel = top1
        base = float(rec.get("baseline_loss", top1))
        gid = str(rec.get("group_id", f"g_{idx}"))

        base_losses.append(base)
        top1_losses.append(top1)
        sel_losses.append(sel)
        for k in ks:
            best_k = min(cands[:k])
            pass_k_lists[k].append(best_k)
            if solve_threshold is not None:
                solve_k_lists[k].append(1.0 if best_k <= solve_threshold else 0.0)

        grp_gain_base.setdefault(gid, []).append(base - sel)
        grp_gain_top1.setdefault(gid, []).append(top1 - sel)

        best_max = min(cands[:max_k])
        for tag in rec.get("slices", ()) or ():
            by_slice.setdefault(str(tag), []).append((base, top1, sel, best_max))

    mean_base = _mean(base_losses)
    mean_top1 = _mean(top1_losses)
    mean_sel = _mean(sel_losses)
    pass_k_mean = {k: _mean(pass_k_lists[k]) for k in ks}
    pass_k_solve = (
        {k: _mean(solve_k_lists[k]) for k in ks}
        if solve_threshold is not None
        else {}
    )

    oracle_best = pass_k_mean[max_k]
    sel_gap = max(0.0, mean_top1 - oracle_best)
    recovered = mean_top1 - mean_sel
    rec_ratio = recovered / sel_gap if sel_gap > 1e-9 else 0.0

    ci_base = _grouped_bootstrap_ci(grp_gain_base, seed=seed)
    ci_top1 = _grouped_bootstrap_ci(grp_gain_top1, seed=seed + 1)

    slice_out: dict[str, dict[str, Any]] = {}
    for tag, rows in sorted(by_slice.items()):
        s_base = _mean([r[0] for r in rows])
        s_top1 = _mean([r[1] for r in rows])
        s_sel = _mean([r[2] for r in rows])
        s_ora = _mean([r[3] for r in rows])
        slice_out[tag] = {
            "count": len(rows),
            "baseline_loss": round(s_base, 6),
            "top1_loss": round(s_top1, 6),
            "selected_loss": round(s_sel, 6),
            f"pass@{max_k}_loss": round(s_ora, 6),
            "gain_over_baseline": round(s_base - s_sel, 6),
            "remaining_selection_gap": round(max(0.0, s_sel - s_ora), 6),
        }

    remaining_sel = max(0.0, mean_sel - oracle_best)
    shifted_failed = (
        shifted_slice is not None
        and shifted_slice in slice_out
        and slice_out[shifted_slice]["gain_over_baseline"] <= 0.0
    )

    if shifted_failed:
        prescription = "SHORTCUT_TRANSFER_COLLAPSE"
        rationale = (
            f"Shifted slice {shifted_slice!r} showed non-positive gain "
            f"({slice_out[shifted_slice]['gain_over_baseline']:.4f}); mine paired counterfactuals to break surface shortcuts."
        )
    elif remaining_sel >= 0.35 * max(1e-6, mean_sel):
        prescription = "SELECTION_RERANKER_OPPORTUNITY"
        rationale = (
            f"Remaining gap between selected ({mean_sel:.4f}) and Pass@{max_k} ({oracle_best:.4f}) is "
            f"{remaining_sel:.4f} ({100.0 * remaining_sel / max(1e-6, mean_sel):.1f}% of total loss); improve listwise verifier before expanding generator."
        )
    elif solve_threshold is not None and pass_k_solve.get(max_k, 1.0) < 0.55:
        prescription = "GENERATOR_SUPPORT_BOTTLENECK"
        rationale = (
            f"Oracle Pass@{max_k} solve rate is {pass_k_solve[max_k]:.3f} at threshold {solve_threshold}; "
            "candidate support lacks accurate hypotheses — post-train generator weights or enrich causal state."
        )
    elif ci_base[0] > 0.0:
        prescription = "VERIFIED_WIN"
        rationale = (
            f"Selected policy beats baseline across {len(grp_gain_base)} groups "
            f"(95% CI [{ci_base[0]:.4f}, {ci_base[2]:.4f}]) and recovered {100.0 * rec_ratio:.1f}% of Top-1 selection gap."
        )
    else:
        prescription = "GENERATOR_SUPPORT_BOTTLENECK"
        rationale = (
            f"Gain over baseline 95% CI [{ci_base[0]:.4f}, {ci_base[2]:.4f}] overlaps zero with limited selection slack ({remaining_sel:.4f})."
        )

    return CapabilitySelectionReport(
        case_count=len(records),
        group_count=len(grp_gain_base),
        baseline_loss=mean_base,
        generator_top1_loss=mean_top1,
        selected_loss=mean_sel,
        pass_at_k_loss=pass_k_mean,
        pass_at_k_solve_rate=pass_k_solve,
        selection_gap=sel_gap,
        verifier_recovered=recovered,
        verifier_recovery_ratio=rec_ratio,
        gain_over_baseline_ci95=ci_base,
        gain_over_top1_ci95=ci_top1,
        slice_summaries=slice_out,
        prescription=prescription,
        rationale=rationale,
    )


@dataclass(frozen=True)
class RetentionMatrixReport:
    checkpoints: tuple[str, ...]
    solve_threshold: float
    case_count: int
    solve_rates: dict[str, float]
    pairwise_transitions: dict[str, dict[str, int]]
    end_to_end: dict[str, int]
    oscillating_count: int
    forgotten_case_ids: tuple[str, ...]
    newly_solved_case_ids: tuple[str, ...]
    forgetting_rate: float
    plasticity_to_forgetting_ratio: float
    gate_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoints": list(self.checkpoints),
            "solve_threshold": self.solve_threshold,
            "case_count": self.case_count,
            "solve_rates": {k: round(v, 6) for k, v in self.solve_rates.items()},
            "pairwise_transitions": self.pairwise_transitions,
            "end_to_end": self.end_to_end,
            "oscillating_count": self.oscillating_count,
            "forgotten_case_ids": list(self.forgotten_case_ids),
            "newly_solved_case_ids": list(self.newly_solved_case_ids),
            "forgetting_rate": round(self.forgetting_rate, 6),
            "plasticity_to_forgetting_ratio": round(self.plasticity_to_forgetting_ratio, 6),
            "gate_passed": self.gate_passed,
        }


def compute_retention_matrix(
    checkpoints: Sequence[str],
    case_records: Sequence[Mapping[str, Any]],
    *,
    solve_threshold: float,
    max_forgetting_rate: float = 0.08,
) -> RetentionMatrixReport:
    """Audit per-case retention, newly unlocked wins, oscillations, and catastrophic forgetting across checkpoints."""
    ckpts = tuple(str(c) for c in checkpoints)
    if len(ckpts) < 2:
        raise ValueError("checkpoints must contain at least 2 stage names")
    if not case_records:
        raise ValueError("case_records must be non-empty")

    solved_by_ckpt: dict[str, list[bool]] = {c: [] for c in ckpts}
    case_ids: list[str] = []
    oscillating = 0

    for idx, rec in enumerate(case_records):
        cid = str(rec.get("case_id", f"case_{idx}"))
        losses = rec.get("losses")
        if not isinstance(losses, Mapping):
            raise ValueError(f"case {cid} missing losses mapping")
        seq: list[bool] = []
        for c in ckpts:
            if c not in losses:
                raise ValueError(f"case {cid} missing loss for checkpoint {c!r}")
            ok = float(losses[c]) <= solve_threshold
            solved_by_ckpt[c].append(ok)
            seq.append(ok)
        case_ids.append(cid)
        # Oscillating: solved at some stage t, then unsolved at stage u > t
        flips = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        if flips >= 2:
            oscillating += 1

    def _counts(a: Sequence[bool], b: Sequence[bool]) -> dict[str, int]:
        return {
            "retained": sum(1 for x, y in zip(a, b) if x and y),
            "newly_solved": sum(1 for x, y in zip(a, b) if (not x) and y),
            "forgotten": sum(1 for x, y in zip(a, b) if x and (not y)),
            "persistent_unsolved": sum(1 for x, y in zip(a, b) if (not x) and (not y)),
        }

    pairwise: dict[str, dict[str, int]] = {}
    for left, right in zip(ckpts, ckpts[1:]):
        pairwise[f"{left}->{right}"] = _counts(solved_by_ckpt[left], solved_by_ckpt[right])

    first_s = solved_by_ckpt[ckpts[0]]
    last_s = solved_by_ckpt[ckpts[-1]]
    e2e = _counts(first_s, last_s)

    forgotten_ids = tuple(cid for cid, x, y in zip(case_ids, first_s, last_s) if x and (not y))
    new_ids = tuple(cid for cid, x, y in zip(case_ids, first_s, last_s) if (not x) and y)
    init_solved = max(1, sum(1 for x in first_s if x))
    f_rate = len(forgotten_ids) / init_solved if any(first_s) else 0.0
    p_ratio = len(new_ids) / max(1, len(forgotten_ids))
    gate_ok = (len(new_ids) > len(forgotten_ids)) and (f_rate <= max_forgetting_rate)

    return RetentionMatrixReport(
        checkpoints=ckpts,
        solve_threshold=float(solve_threshold),
        case_count=len(case_ids),
        solve_rates={c: sum(1 for x in solved_by_ckpt[c] if x) / len(case_ids) for c in ckpts},
        pairwise_transitions=pairwise,
        end_to_end=e2e,
        oscillating_count=oscillating,
        forgotten_case_ids=forgotten_ids,
        newly_solved_case_ids=new_ids,
        forgetting_rate=f_rate,
        plasticity_to_forgetting_ratio=float(p_ratio),
        gate_passed=gate_ok,
    )


@dataclass(frozen=True)
class ScalingFrontierReport:
    rung_count: int
    asymptote_floor: float
    amplitude: float
    exponent_alpha: float
    fit_rmse: float
    current_scale: float
    current_loss: float
    forecast_2x: float
    forecast_4x: float
    forecast_10x: float
    marginal_gain_next_doubling: float
    regime: str
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rung_count": self.rung_count,
            "asymptote_floor": round(self.asymptote_floor, 6),
            "amplitude": round(self.amplitude, 6),
            "exponent_alpha": round(self.exponent_alpha, 6),
            "fit_rmse": round(self.fit_rmse, 6),
            "current_scale": self.current_scale,
            "current_loss": round(self.current_loss, 6),
            "forecast_2x": round(self.forecast_2x, 6),
            "forecast_4x": round(self.forecast_4x, 6),
            "forecast_10x": round(self.forecast_10x, 6),
            "marginal_gain_next_doubling": round(self.marginal_gain_next_doubling, 6),
            "regime": self.regime,
            "recommendation": self.recommendation,
        }


def fit_scaling_frontier(
    rungs: Sequence[Mapping[str, Any]],
    *,
    min_meaningful_doubling_gain: float = 0.03,
) -> ScalingFrontierReport:
    """Fit saturating power law L(N) = L_inf + A * N^(-alpha) to diagnose compute/data scaling vs feature ceiling."""
    if len(rungs) < 3:
        raise ValueError("fit_scaling_frontier requires at least 3 scaling rungs")
    pts = sorted(
        (
            float(r["scale"]),
            float(r["loss"]),
            float(r["shifted_loss"]) if "shifted_loss" in r and r["shifted_loss"] is not None else None,
        )
        for r in rungs
    )
    if any(n <= 0 or math.isnan(l) or math.isinf(l) for n, l, _ in pts):
        raise ValueError("scales must be > 0 and losses must be finite")

    ns = [p[0] for p in pts]
    ls = [p[1] for p in pts]
    min_l = min(ls)

    # Profile grid search over (L_inf, alpha) with closed-form non-negative OLS for A
    best_sse = float("inf")
    best_params = (max(0.0, min_l * 0.8), 0.0, 0.25)

    floor_candidates = [max(0.0, min_l * f) for f in [0.0, 0.2, 0.4, 0.55, 0.7, 0.8, 0.88, 0.94, 0.98, 1.0]]
    alpha_candidates = [0.05 * i for i in range(1, 25)]  # 0.05 .. 1.20

    for l_inf in floor_candidates:
        for alpha in alpha_candidates:
            basis = [n ** (-alpha) for n in ns]
            denom = sum(b * b for b in basis)
            num = sum(b * (y - l_inf) for b, y in zip(basis, ls))
            amp = max(0.0, num / max(1e-12, denom))
            sse = sum(((l_inf + amp * b) - y) ** 2 for b, y in zip(basis, ls))
            if sse < best_sse:
                best_sse = sse
                best_params = (l_inf, amp, alpha)

    l_inf, amp, alpha = best_params
    rmse = math.sqrt(best_sse / len(pts))
    cur_n, cur_l, _ = pts[-1]

    def _pred(scale_val: float) -> float:
        return l_inf + amp * (scale_val ** (-alpha))

    f_cur = _pred(cur_n)
    f_2x = _pred(cur_n * 2.0)
    f_4x = _pred(cur_n * 4.0)
    f_10x = _pred(cur_n * 10.0)
    next_gain = max(0.0, f_cur - f_2x)
    rel_gain = next_gain / max(1e-6, cur_l)

    shifted_vals = [p[2] for p in pts if p[2] is not None]
    shift_diverging = len(shifted_vals) >= 2 and (shifted_vals[-1] > shifted_vals[-2] + 1e-4) and (ls[-1] < ls[-2])

    if shift_diverging:
        regime = "SHIFT_DIVERGENCE"
        rec = "In-distribution loss improved while shifted loss degraded; stop blind scaling and add counterfactual invariance pairs."
    elif rel_gain >= min_meaningful_doubling_gain:
        regime = "ACTIVE_SCALING"
        rec = (
            f"Doubling scale forecasts -{next_gain:.4f} loss ({100.0 * rel_gain:.1f}% reduction, alpha={alpha:.2f}) "
            f"toward floor {l_inf:.4f}; scaling GPU compute/groups is high-leverage."
        )
    else:
        regime = "FEATURE_CEILING_SATURATED"
        rec = (
            f"Approaching irreducible floor {l_inf:.4f} (next 2x gain only {100.0 * rel_gain:.2f}%); "
            "enrich state representation or listwise verifier rather than adding raw data/GPU epochs."
        )

    return ScalingFrontierReport(
        rung_count=len(pts),
        asymptote_floor=l_inf,
        amplitude=amp,
        exponent_alpha=alpha,
        fit_rmse=rmse,
        current_scale=cur_n,
        current_loss=cur_l,
        forecast_2x=f_2x,
        forecast_4x=f_4x,
        forecast_10x=f_10x,
        marginal_gain_next_doubling=next_gain,
        regime=regime,
        recommendation=rec,
    )
