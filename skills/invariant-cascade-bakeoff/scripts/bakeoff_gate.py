#!/usr/bin/env python3
"""Four-tier Occam baseline bakeoff and zero-violation admissibility gate (stdlib only)."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Optional, Sequence

TIER_ORDER: tuple[str, ...] = ("tier0", "tier1", "tier2", "tier3")
_EXACT_BOOTSTRAP_MAX_STATES = 50_000
_EXACT_BOOTSTRAP_MAX_GROUPS = 64
_MAX_FINITE_FLOAT_FRAC = Fraction(sys.float_info.max)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except (OverflowError, TypeError, ValueError):
        return False


def _frac_to_finite_float(val: Fraction) -> Optional[float]:
    if abs(val) > _MAX_FINITE_FLOAT_FRAC:
        return None
    try:
        out = float(val)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def _inverse_cdf_quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(q * len(sorted_vals)) - 1))
    return float(sorted_vals[idx])


def _weighted_exact_quantile(
    sorted_weighted_means: Sequence[tuple[float, int]],
    total_weight: int,
    q_permille: int,
) -> float:
    if not sorted_weighted_means or total_weight <= 0:
        return 0.0
    if total_weight == 1 or len(sorted_weighted_means) == 1:
        return float(sorted_weighted_means[0][0])
    pos_frac = Fraction(q_permille, 1000) * (total_weight - 1)
    lo_idx = int(pos_frac)
    hi_idx = min(lo_idx + 1, total_weight - 1)
    rem = float(pos_frac - lo_idx)

    lo_val: Optional[float] = None
    hi_val: Optional[float] = None
    cum = 0
    for val, weight in sorted_weighted_means:
        next_cum = cum + weight
        if lo_val is None and lo_idx < next_cum:
            lo_val = val
        if hi_val is None and hi_idx < next_cum:
            hi_val = val
            break
        cum = next_cum
    assert lo_val is not None and hi_val is not None
    return float(lo_val) * (1.0 - rem) + float(hi_val) * rem


def _exact_multinomial_bootstrap_ci(group_diffs: Sequence[Fraction]) -> Optional[tuple[Fraction, Fraction]]:
    n_groups = len(group_diffs)
    if n_groups > _EXACT_BOOTSTRAP_MAX_GROUPS:
        return None
    counts_by_val = Counter(group_diffs)
    unique_items = sorted(counts_by_val.items(), key=lambda kv: kv[0])
    n_unique = len(unique_items)
    if n_unique == 1:
        only = unique_items[0][0]
        return (only, only)
    if math.comb(n_groups + n_unique - 1, n_unique - 1) > _EXACT_BOOTSTRAP_MAX_STATES:
        return None

    vals = [kv[0] for kv in unique_items]
    mults = [kv[1] for kv in unique_items]
    factorials = [math.factorial(i) for i in range(n_groups + 1)]
    n_fact = factorials[n_groups]
    weight_by_sum: dict[Fraction, int] = {}

    def _enum(idx: int, remaining: int, partial_sum: Fraction, denom_prod: int, mult_pow: int) -> None:
        if idx == n_unique - 1:
            k_last = remaining
            total_sum = partial_sum + vals[idx] * k_last
            w = (n_fact // (denom_prod * factorials[k_last])) * mult_pow * (mults[idx] ** k_last)
            weight_by_sum[total_sum] = weight_by_sum.get(total_sum, 0) + w
            return
        v_cur = vals[idx]
        m_cur = mults[idx]
        m_pow = 1
        for k_cur in range(remaining + 1):
            _enum(
                idx + 1,
                remaining - k_cur,
                partial_sum + v_cur * k_cur,
                denom_prod * factorials[k_cur],
                mult_pow * m_pow,
            )
            m_pow *= m_cur

    _enum(0, n_groups, Fraction(0), 1, 1)
    total_weight = n_groups ** n_groups
    sorted_sums = sorted(weight_by_sum.items(), key=lambda kv: kv[0])

    def _weighted_frac_quantile(q_permille: int) -> Fraction:
        threshold = q_permille * total_weight
        cum = 0
        for s_val, weight in sorted_sums:
            cum += weight
            if cum * 1000 >= threshold:
                return s_val / n_groups
        return sorted_sums[-1][0] / n_groups

    return (_weighted_frac_quantile(25), _weighted_frac_quantile(975))


def _cluster_bootstrap_ci(
    group_diffs: Sequence[Fraction],
    rounds: int,
    seed: int,
) -> Optional[tuple[float, float]]:
    n_groups = len(group_diffs)
    if n_groups == 0:
        return (0.0, 0.0)
    if n_groups == 1:
        f_one = _frac_to_finite_float(group_diffs[0])
        return None if f_one is None else (f_one, f_one)
    exact_ci = _exact_multinomial_bootstrap_ci(group_diffs)
    if exact_ci is not None:
        lo_f = _frac_to_finite_float(exact_ci[0])
        hi_f = _frac_to_finite_float(exact_ci[1])
        if lo_f is None or hi_f is None:
            return None
        return (lo_f, hi_f)
    effective_rounds = max(rounds, 10_000)
    rng = random.Random(seed)
    float_diffs: list[float] = []
    can_use_fast_float = True
    for d_frac in group_diffs:
        df = _frac_to_finite_float(d_frac)
        if df is None or abs(df) > 1e300 / max(1, n_groups):
            can_use_fast_float = False
            break
        float_diffs.append(df)
    means: list[float] = []
    if can_use_fast_float:
        for _ in range(effective_rounds):
            total_f = 0.0
            for _ in range(n_groups):
                total_f += float_diffs[rng.randrange(n_groups)]
            means.append(total_f / n_groups)
    else:
        for _ in range(effective_rounds):
            total = Fraction(0)
            for _ in range(n_groups):
                total += group_diffs[rng.randrange(n_groups)]
            m_f = _frac_to_finite_float(total / n_groups)
            if m_f is None:
                return None
            means.append(m_f)
    means.sort()
    return (_inverse_cdf_quantile(means, 0.025), _inverse_cdf_quantile(means, 0.975))


def _build_demo_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # 10 distinct groups, 2 steps per group:
    # tier0 (~0.72) -> tier1 (~0.81) -> tier2 (~0.89, clear Occam winner).
    # tier3 (~0.892) ties tier2 within noise (+0.002 mean lift, 95% CI spans <= 0).
    t3_offsets = (0.008, -0.005, 0.006, -0.004, 0.007, -0.006, 0.005, -0.003, 0.006, -0.004)
    for g_idx in range(10):
        gid = f"grp-{g_idx + 1:02d}"
        base = 0.70 + 0.004 * (g_idx % 5)
        for step in range(2):
            step_shift = 0.01 if step == 1 else 0.0
            t0 = round(base + step_shift, 4)
            t1 = round(t0 + 0.085 + 0.002 * (g_idx % 3), 4)
            t2 = round(t1 + 0.078 + 0.002 * ((g_idx + 1) % 3), 4)
            t3 = round(t2 + t3_offsets[g_idx], 4)
            rows.append(
                {
                    "group_id": gid,
                    "tiers": {
                        "tier0": {"score": t0, "violations": 0, "latency_ms": 0.02},
                        "tier1": {"score": t1, "violations": 0, "latency_ms": 0.01},
                        "tier2": {"score": t2, "violations": 0, "latency_ms": 0.55 + 0.03 * step},
                        "tier3": {"score": t3, "violations": 0, "latency_ms": 14.2 + 0.8 * step},
                    },
                }
            )
    return rows


def _parse_rows(
    lines: Sequence[str], cost_col: Optional[str] = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(
                stripped,
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite JSON constant {c}")),
            )
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            errors.append(f"line {idx}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            errors.append(f"line {idx}: expected JSON object")
            continue
        gid = obj.get("group_id")
        if not isinstance(gid, str) or not gid.strip():
            errors.append(f"line {idx}: missing non-empty string 'group_id'")
            continue
        tiers = obj.get("tiers")
        if not isinstance(tiers, dict):
            errors.append(f"line {idx}: missing object 'tiers'")
            continue
        row_tiers: dict[str, dict[str, Any]] = {}
        bad_row = False
        for tier_name in TIER_ORDER:
            entry = tiers.get(tier_name)
            if not isinstance(entry, dict):
                errors.append(f"line {idx}: missing tier entry '{tier_name}'")
                bad_row = True
                continue
            score = entry.get("score")
            violations = entry.get("violations")
            latency_ms = entry.get("latency_ms")
            if not _is_finite_number(score):
                errors.append(f"line {idx} ({tier_name}): 'score' must be a finite number")
                bad_row = True
                continue
            if isinstance(violations, bool) or not isinstance(violations, int) or violations < 0:
                errors.append(f"line {idx} ({tier_name}): 'violations' must be a non-negative integer")
                bad_row = True
                continue
            if not _is_finite_number(latency_ms) or float(latency_ms) < 0.0:
                errors.append(f"line {idx} ({tier_name}): 'latency_ms' must be a non-negative finite number")
                bad_row = True
                continue
            row_tiers[tier_name] = {
                "score": float(score),
                "score_exact": Fraction(score),
                "violations": int(violations),
                "latency_ms": float(latency_ms),
            }
            if cost_col is not None:
                row_tiers[tier_name][cost_col] = entry.get(cost_col)
        if not bad_row:
            row = {"group_id": gid.strip(), "tiers": row_tiers}
            if cost_col is not None:
                for key in ("cheapest_valid_cost", "oracle_cost"):
                    if key in obj:
                        row[key] = obj[key]
            rows.append(row)
    if not rows and not errors:
        errors.append("input contained zero bakeoff rows")
    return rows, errors


def _grouped_costs(
    rows: Sequence[Mapping[str, Any]],
    sorted_groups: Sequence[str],
    cost_col: str,
    max_latency_ms: Optional[float],
) -> tuple[dict[str, list[Fraction]], dict[str, list[Fraction]]]:
    """Average row costs and row ratios separately within each group."""
    if not cost_col.strip() or cost_col == "score_exact":
        raise ValueError("--cost-col must name an input field")
    grouped: dict[str, list[tuple[dict[str, Fraction], Fraction]]] = {}
    for idx, row in enumerate(rows, 1):
        costs = {}
        admissible_costs = []
        for tier in TIER_ORDER:
            entry = row["tiers"][tier]
            value = entry.get(cost_col)
            if not _is_finite_number(value) or value < 0:
                raise ValueError(f"row {idx} ({tier}): '{cost_col}' must be a non-negative finite number")
            costs[tier] = Fraction(str(value))
            if entry["violations"] == 0 and (max_latency_ms is None or entry["latency_ms"] <= max_latency_ms):
                admissible_costs.append(costs[tier])
        if "cheapest_valid_cost" in row or "oracle_cost" in row:
            reference = row.get("cheapest_valid_cost", row.get("oracle_cost"))
            if not _is_finite_number(reference) or reference <= 0:
                raise ValueError(f"row {idx}: cheapest_valid_cost or oracle_cost must be finite and positive")
            oracle = Fraction(str(reference))
        else:
            if not admissible_costs or min(admissible_costs) <= 0:
                raise ValueError(f"row {idx}: need a positive cheapest_valid_cost for multiplicative regret")
            oracle = min(admissible_costs)
        grouped.setdefault(str(row["group_id"]), []).append((costs, oracle))

    group_costs = {t: [] for t in TIER_ORDER}
    group_regrets = {t: [] for t in TIER_ORDER}
    for gid in sorted_groups:
        entries = grouped[gid]
        for tier in TIER_ORDER:
            group_costs[tier].append(sum(c[tier] for c, _ in entries) / len(entries))
            group_regrets[tier].append(sum(c[tier] / ref - 1 for c, ref in entries) / len(entries))
    return group_costs, group_regrets


def _cost_interval(values: Sequence[Fraction], rounds: int, seed: int) -> dict[str, float]:
    mean = _frac_to_finite_float(sum(values) / len(values))
    if mean is not None and all(value == values[0] for value in values):
        return {"mean": mean, "ci95_low": mean, "ci95_high": mean}
    ci = _cluster_bootstrap_ci(values, rounds, seed)
    if mean is None or ci is None:
        raise ValueError("NUMERIC_RANGE_OVERFLOW: non-finite cost or regret estimate")
    return {"mean": mean, "ci95_low": ci[0], "ci95_high": ci[1]}


def evaluate_bakeoff(
    rows: Sequence[Mapping[str, Any]],
    *,
    claim: Optional[str],
    min_lift: float,
    max_latency_ms: Optional[float],
    bootstrap_rounds: int,
    seed: int,
    cost_col: Optional[str] = None,
    max_regret: Optional[float] = None,
) -> dict[str, Any]:
    if max_regret is not None:
        if cost_col is None:
            raise ValueError("--max-regret requires --cost-col")
        if not _is_finite_number(max_regret) or max_regret < 0:
            raise ValueError("--max-regret must be finite and non-negative")
    by_group: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        gid = str(row["group_id"])
        by_group.setdefault(gid, []).append(row["tiers"])

    sorted_groups = sorted(by_group.keys())
    group_count = len(sorted_groups)
    row_count = len(rows)
    cost_settings = {}
    if cost_col is not None:
        costs, regrets = _grouped_costs(rows, sorted_groups, cost_col, max_latency_ms)
        cost_settings = {"cost_col": cost_col, "max_regret": max_regret}

    group_means_frac: dict[str, dict[str, Fraction]] = {t: {} for t in TIER_ORDER}
    tier_summaries: dict[str, dict[str, Any]] = {}

    for tier in TIER_ORDER:
        total_violations = 0
        max_lat = 0.0
        sum_lat_frac = Fraction(0)
        for row in rows:
            entry = row["tiers"][tier]
            total_violations += int(entry["violations"])
            lat = float(entry["latency_ms"])
            if lat > max_lat:
                max_lat = lat
            sum_lat_frac += Fraction(lat)
        for gid in sorted_groups:
            g_entries = by_group[gid]
            group_means_frac[tier][gid] = sum(
                (
                    e[tier]["score_exact"]
                    if isinstance(e[tier].get("score_exact"), Fraction)
                    else Fraction(e[tier]["score"])
                    for e in g_entries
                ),
                Fraction(0),
            ) / len(g_entries)
        pooled_mean_frac = sum(
            (group_means_frac[tier][gid] for gid in sorted_groups),
            Fraction(0),
        ) / group_count
        pooled_mean = _frac_to_finite_float(pooled_mean_frac)
        mean_lat = _frac_to_finite_float(sum_lat_frac / row_count)

        reasons: list[str] = []
        if pooled_mean is None or mean_lat is None:
            reasons.append("NUMERIC_SCORE_OVERFLOW")
        if total_violations > 0:
            reasons.append(f"HARD_INVARIANT_VIOLATIONS({total_violations})")
        if max_latency_ms is not None and max_lat > max_latency_ms:
            reasons.append(f"MAX_LATENCY_EXCEEDED({max_lat:.4f}>{max_latency_ms:.4f})")

        tier_summaries[tier] = {
            "admissible": len(reasons) == 0,
            "disqualification_reasons": reasons,
            "group_pooled_mean_score": round(pooled_mean, 6) if pooled_mean is not None else 0.0,
            "total_violations": total_violations,
            "mean_latency_ms": round(mean_lat, 6) if mean_lat is not None else 0.0,
            "max_latency_ms": round(max_lat, 6),
        }

        if cost_col is not None:
            tier_seed = seed + TIER_ORDER.index(tier) * 101
            regret = _cost_interval(regrets[tier], bootstrap_rounds, tier_seed)
            saved = [base - cost for base, cost in zip(costs["tier0"], costs[tier])]
            if max_regret is not None and regret["mean"] > max_regret:
                reasons.append(f"MAX_REGRET_EXCEEDED({regret['mean']:.6g}>{max_regret:.6g})")
            tier_summaries[tier].update(
                admissible=not reasons,
                group_pooled_mean_cost=float(sum(costs[tier]) / group_count),
                group_pooled_mean_regret=regret["mean"],
                regret_ci95_low=regret["ci95_low"],
                regret_ci95_high=regret["ci95_high"],
                cost_saved_vs_tier0=_cost_interval(saved, bootstrap_rounds, tier_seed),
            )

    admissible_tiers = [t for t in TIER_ORDER if tier_summaries[t]["admissible"]]
    refusal_reasons: list[str] = []

    if not admissible_tiers:
        refusal_reasons.append(
            "NO_ADMISSIBLE_TIER: every tier failed a hard, latency or regret constraint"
            if cost_col is not None else
            "NO_ADMISSIBLE_TIER: every tier had violations > 0 or exceeded --max-latency-ms"
        )
        return {
            "passed": False,
            **cost_settings,
            "row_count": row_count,
            "group_count": group_count,
            "occam_winner": None,
            "claimed_tier": claim,
            "claim_accepted": False,
            "refusal_reasons": refusal_reasons,
            "tiers": tier_summaries,
            "occam_comparisons": [],
        }

    pair_cache: dict[tuple[str, str], dict[str, Any]] = {}

    overflow_errors: list[str] = []

    def _compare_pair(challenger: str, simpler: str) -> dict[str, Any]:
        key = (challenger, simpler)
        if key in pair_cache:
            return dict(pair_cache[key])
        pair_seed = seed + TIER_ORDER.index(challenger) * 101 + TIER_ORDER.index(simpler) * 17
        diffs_frac = [group_means_frac[challenger][gid] - group_means_frac[simpler][gid] for gid in sorted_groups]
        lift_frac = sum(diffs_frac, Fraction(0)) / group_count
        lift_f = _frac_to_finite_float(lift_frac)
        ci_pair = _cluster_bootstrap_ci(diffs_frac, bootstrap_rounds, pair_seed)
        if lift_f is None or ci_pair is None or any(_frac_to_finite_float(d) is None for d in diffs_frac):
            msg = (
                f"NUMERIC_RANGE_OVERFLOW: pairwise difference between {challenger} and {simpler} "
                "exceeds IEEE-754 finite float64 range"
            )
            if msg not in overflow_errors:
                overflow_errors.append(msg)
            res_ov = {
                "challenger": challenger,
                "baseline": simpler,
                "mean_lift": 0.0,
                "ci95_low": 0.0,
                "ci95_high": 0.0,
                "meets_min_lift": False,
                "meets_ci_above_zero": False,
                "overflow": True,
                "clears_occam_step": False,
            }
            pair_cache[key] = res_ov
            return dict(res_ov)
        ci_lo, ci_hi = ci_pair
        min_lift_frac = Fraction(str(min_lift))
        meets_lift = lift_frac >= min_lift_frac
        meets_ci = (group_count >= 2) and (ci_lo > 0.0)
        res = {
            "challenger": challenger,
            "baseline": simpler,
            "mean_lift": round(lift_f, 6),
            "ci95_low": round(ci_lo, 6),
            "ci95_high": round(ci_hi, 6),
            "meets_min_lift": meets_lift,
            "meets_ci_above_zero": meets_ci,
            "clears_occam_step": meets_lift and meets_ci,
        }
        if cost_col is not None:
            if simpler == "tier0":
                savings = tier_summaries[challenger]["cost_saved_vs_tier0"]
            else:
                saved = [base - cost for base, cost in zip(costs[simpler], costs[challenger])]
                savings = _cost_interval(saved, bootstrap_rounds, pair_seed)
            tied = -1e-9 <= lift_f and not meets_lift and (ci_lo >= -1e-9 or lift_f >= 0)
            utility_win = tied and group_count >= 2 and savings["ci95_low"] > 0 and savings["mean"] > 0
            summary = tier_summaries[challenger]
            res.update(
                mean_cost_saved=savings["mean"],
                cost_saved_ci95_low=savings["ci95_low"],
                cost_saved_ci95_high=savings["ci95_high"],
                mean_multiplicative_regret=summary["group_pooled_mean_regret"],
                regret_ci95_low=summary["regret_ci95_low"],
                regret_ci95_high=summary["regret_ci95_high"],
                utility_win=utility_win,
                clears_occam_step=res["clears_occam_step"] or utility_win,
            )
        pair_cache[key] = res
        return dict(res)

    champion = admissible_tiers[0]
    utility_baselines: dict[str, str] = {}
    comparisons: list[dict[str, Any]] = []
    for idx_c, challenger in enumerate(admissible_tiers[1:], start=1):
        simpler_slice = admissible_tiers[:idx_c]
        step_checks = [_compare_pair(challenger, s) for s in simpler_slice]
        primary = next((c for c in step_checks if c["baseline"] == champion), step_checks[-1])
        blocking = next((c for c in step_checks if not c["clears_occam_step"]), None)
        comp = dict(blocking if blocking is not None else primary)
        if primary.get("utility_win"):
            # A cost tie-break compares against the current simpler champion.
            utility_baselines[challenger] = champion
            comp = dict(primary, decision="promoted_lexicographic_utility")
            champion = challenger
        elif blocking is None:
            comp["decision"] = "promoted"
            champion = challenger
        else:
            comp["decision"] = "keep_simpler_champion"
        comparisons.append(comp)

    claim_accepted = True
    claim_checks: list[dict[str, Any]] = []
    if claim is not None:
        if not tier_summaries[claim]["admissible"]:
            claim_accepted = False
            reasons_joined = ", ".join(tier_summaries[claim]["disqualification_reasons"])
            refusal_reasons.append(f"CLAIMED_TIER_DISQUALIFIED: {claim} failed admissibility ({reasons_joined})")
        else:
            claim_pos = TIER_ORDER.index(claim)
            champ_pos = TIER_ORDER.index(champion)
            simpler_admissible = [t for t in admissible_tiers if TIER_ORDER.index(t) < claim_pos]
            if claim in utility_baselines:
                simpler_admissible = [utility_baselines[claim]]
            for simpler in simpler_admissible:
                chk = _compare_pair(claim, simpler)
                claim_checks.append(chk)
                if not chk["clears_occam_step"]:
                    claim_accepted = False
                    refusal_reasons.append(
                        f"OCCAM_GATE_REFUSAL: claimed {claim} failed against simpler admissible {simpler} "
                        f"(mean_lift={chk['mean_lift']:.6f}, min_lift={min_lift:.6f}, "
                        f"ci95=[{chk['ci95_low']:.6f}, {chk['ci95_high']:.6f}])"
                    )
            if claim_pos < champ_pos:
                claim_accepted = False
                chk_dom = _compare_pair(champion, claim)
                claim_checks.append(chk_dom)
                refusal_reasons.append(
                    f"OCCAM_GATE_REFUSAL: claimed {claim} is dominated by admissible occam_winner {champion} "
                    f"(mean_lift={chk_dom['mean_lift']:.6f}, min_lift={min_lift:.6f}, "
                    f"ci95=[{chk_dom['ci95_low']:.6f}, {chk_dom['ci95_high']:.6f}])"
                )

    if overflow_errors:
        refusal_reasons.extend(overflow_errors)
        claim_accepted = False
    passed = len(admissible_tiers) > 0 and not overflow_errors and (claim_accepted if claim is not None else True)
    return {
        "passed": passed,
        **cost_settings,
        "row_count": row_count,
        "group_count": group_count,
        "min_lift": min_lift,
        "max_latency_ms": max_latency_ms,
        "bootstrap_rounds": bootstrap_rounds,
        "seed": seed,
        "occam_winner": champion,
        "claimed_tier": claim,
        "claim_accepted": claim_accepted if claim is not None else None,
        "refusal_reasons": refusal_reasons,
        "tiers": tier_summaries,
        "occam_comparisons": comparisons,
        "claim_comparisons": claim_checks,
    }


def _render_text(report: Mapping[str, Any]) -> str:
    status = "PASS" if report["passed"] else "REFUSED"
    lines = [
        f"Bakeoff Gate: {status} (rows={report['row_count']}, groups={report['group_count']}, "
        f"occam_winner={report['occam_winner']}, claimed={report['claimed_tier']})"
    ]
    for tier in TIER_ORDER:
        info = report["tiers"].get(tier)
        if not info:
            continue
        tag = "ADMISSIBLE" if info["admissible"] else f"DISQUALIFIED({','.join(info['disqualification_reasons'])})"
        lines.append(
            f"  {tier}: score={info['group_pooled_mean_score']:.4f} "
            f"violations={info['total_violations']} max_lat={info['max_latency_ms']:.3f}ms [{tag}]"
        )
        if "cost_saved_vs_tier0" in info:
            saved = info["cost_saved_vs_tier0"]
            lines.append(
                f"    cost={info['group_pooled_mean_cost']:.6g} regret={info['group_pooled_mean_regret']:.6g} "
                f"saved_vs_tier0={saved['mean']:.6g} ci95=[{saved['ci95_low']:.6g}, {saved['ci95_high']:.6g}]"
            )
    for comp in report.get("occam_comparisons", ()):
        lines.append(
            f"  {comp['challenger']} vs {comp['baseline']}: lift={comp['mean_lift']:+.4f} "
            f"ci95=[{comp['ci95_low']:+.4f}, {comp['ci95_high']:+.4f}] -> {comp['decision']}"
        )
        if "mean_cost_saved" in comp:
            lines.append(
                f"    saved={comp['mean_cost_saved']:.6g} "
                f"ci95=[{comp['cost_saved_ci95_low']:.6g}, {comp['cost_saved_ci95_high']:.6g}] "
                f"regret_ci95=[{comp['regret_ci95_low']:.6g}, {comp['regret_ci95_high']:.6g}]"
            )
    for reason in report.get("refusal_reasons", ()):
        lines.append(f"  REFUSAL: {reason}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce zero-violation admissibility and cluster-bootstrap Occam selection across Tier 0..3."
    )
    parser.add_argument("input_path", nargs="?", help="Path to bakeoff.jsonl or '-' for stdin.")
    parser.add_argument("--demo", action="store_true", help="Run embedded noisy tier3 claim demo (exits 2).")
    parser.add_argument("--demo-clean", action="store_true", help="Run embedded valid Occam winner demo (exits 0).")
    parser.add_argument("--claim", choices=TIER_ORDER, default=None, help="Tier claimed for deployment.")
    parser.add_argument("--min-lift", type=float, default=0.01, help="Minimum group-pooled lift required to advance.")
    parser.add_argument("--max-latency-ms", type=float, default=None, help="Optional maximum allowed latency_ms.")
    parser.add_argument("--cost-col", help="Tier cost field for paired cost tie-breaking, e.g. latency_ms.")
    parser.add_argument("--max-regret", type=float, help="Limit group-pooled mean cost / cheapest valid cost - 1.")
    parser.add_argument(
        "--bootstrap-rounds",
        type=int,
        default=10_000,
        help="Cluster-bootstrap Monte Carlo fallback resamples (default: 10000; exact analytical used when <=50k states).",
    )
    parser.add_argument("--seed", type=int, default=17, help="Deterministic RNG seed (default: 17).")
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    args = parser.parse_args(argv)

    if args.demo and args.demo_clean:
        sys.stderr.write("error: choose at most one of --demo or --demo-clean\n")
        return 2
    if args.bootstrap_rounds < 1:
        sys.stderr.write("error: --bootstrap-rounds must be >= 1\n")
        return 2
    if not math.isfinite(args.min_lift) or args.min_lift < 0.0:
        sys.stderr.write("error: --min-lift must be a finite non-negative float\n")
        return 2
    if args.max_latency_ms is not None and (not math.isfinite(args.max_latency_ms) or args.max_latency_ms < 0.0):
        sys.stderr.write("error: --max-latency-ms must be a finite non-negative float\n")
        return 2

    claim = args.claim
    if args.demo:
        rows = _build_demo_rows()
        if claim is None:
            claim = "tier3"
    elif args.demo_clean:
        rows = _build_demo_rows()
        if claim is None:
            claim = "tier2"
    else:
        if not args.input_path:
            sys.stderr.write("error: supply <bakeoff.jsonl>, '-', --demo, or --demo-clean\n")
            return 2
        try:
            if args.input_path == "-":
                raw_lines = sys.stdin.read().splitlines()
            else:
                path = Path(args.input_path)
                if not path.is_file():
                    sys.stderr.write(f"error: file not found: {args.input_path}\n")
                    return 2
                raw_lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            sys.stderr.write(f"error: unable to read input ({exc})\n")
            return 2
        rows, parse_errors = _parse_rows(raw_lines, args.cost_col)
        if parse_errors:
            payload = {"passed": False, "refusal_reasons": parse_errors}
            if args.json:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                for err in parse_errors:
                    sys.stderr.write(f"SCHEMA_ERROR: {err}\n")
            return 2

    try:
        report = evaluate_bakeoff(
            rows,
            claim=claim,
            min_lift=args.min_lift,
            max_latency_ms=args.max_latency_ms,
            bootstrap_rounds=args.bootstrap_rounds,
            seed=args.seed,
            cost_col=args.cost_col,
            max_regret=args.max_regret,
        )
    except (ValueError, RecursionError) as exc:
        msg = str(exc) if isinstance(exc, ValueError) else f"maximum recursion depth exceeded ({exc})"
        if args.json:
            print(json.dumps({"passed": False, "refusal_reasons": [msg]}, indent=2, sort_keys=True))
        else:
            sys.stderr.write(f"SCHEMA_ERROR: {msg}\n")
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_render_text(report))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
