"""Monotone fixed-scope metrics, reference-diff scoring, and Step-0 reference sanity gates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math
import random
from typing import Any, Callable, Mapping, Sequence


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _non_negative_finite(value: Any, name: str) -> float:
    fval = _finite_number(value, name)
    if fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fval!r}")
    return fval


def _sha256_seed(label: str) -> int:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = float(q) * float(len(sorted_vals) - 1)
    lo = int(pos)
    hi = lo if pos == float(lo) else min(len(sorted_vals) - 1, lo + 1)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - float(lo)
    return (1.0 - frac) * float(sorted_vals[lo]) + frac * float(sorted_vals[hi])


def _quantile_label(q: float) -> str:
    pct = q * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"p{int(round(pct))}"
    return f"p{pct:g}"


class ReferenceSanityError(RuntimeError):
    """Raised when Step-0 reference baselines fail minimum pass-rate sanity checks."""

    def __init__(self, report: dict[str, Any], message: str | None = None) -> None:
        self.report = dict(report)
        default_msg = (
            f"Reference sanity gate refused benchmark: pass_rate={report.get('pass_rate', 0.0):.3f} "
            f"< min_pass_rate={report.get('min_pass_rate', 0.90):.3f} "
            f"({report.get('passed_count', 0)}/{report.get('total_count', 0)} passed)"
        )
        super().__init__(message or default_msg)


class FixedScopeQuantileScorer:
    """Computes monotone quantiles over a fixed workload universe W_total.

    Clearing small backlog items sets their residuals to 0.0 inside the fixed W_total
    vector rather than dropping them from the denominator. This prevents the
    conditioned-subset non-monotonicity paradox where clearing 95% of small items
    causes nonzero-only P99 to jump upward.
    """

    def __init__(
        self,
        *,
        scope_ids: Sequence[str] | None = None,
        total_scope_size: int | None = None,
        quantiles: Sequence[float] = (0.50, 0.95, 0.99),
        noise_epsilon: float = 0.0,
    ) -> None:
        if scope_ids is not None:
            unique_ids = list(dict.fromkeys(str(s) for s in scope_ids))
            if not unique_ids:
                raise ValueError("scope_ids must be non-empty when provided")
            self.scope_ids: tuple[str, ...] | None = tuple(unique_ids)
        else:
            self.scope_ids = None

        if total_scope_size is not None:
            if isinstance(total_scope_size, bool) or not isinstance(total_scope_size, int) or total_scope_size < 1:
                raise ValueError(f"total_scope_size must be an int >= 1, got {total_scope_size!r}")
            if self.scope_ids is not None and total_scope_size < len(self.scope_ids):
                raise ValueError("total_scope_size cannot be smaller than len(scope_ids)")
        self.total_scope_size = total_scope_size

        clean_q: list[float] = []
        for q in quantiles:
            fq = _finite_number(q, "quantile")
            if not (0.0 <= fq <= 1.0):
                raise ValueError(f"quantile must be in [0, 1], got {fq!r}")
            clean_q.append(fq)
        if not clean_q:
            raise ValueError("quantiles must be non-empty")
        self.quantiles: tuple[float, ...] = tuple(clean_q)
        self.noise_epsilon = _non_negative_finite(noise_epsilon, "noise_epsilon")

    def _expand_vector(
        self,
        residuals: Sequence[float] | Mapping[str, float],
        scope_ids: Sequence[str] | None,
        total_scope_size: int | None,
    ) -> list[float]:
        eff_ids = tuple(dict.fromkeys(str(s) for s in scope_ids)) if scope_ids is not None else self.scope_ids
        eff_total = total_scope_size if total_scope_size is not None else self.total_scope_size

        if isinstance(residuals, Mapping):
            if eff_ids is None:
                eff_ids = tuple(str(k) for k in residuals.keys())
            id_set = set(eff_ids)
            unknown = [str(k) for k in residuals.keys() if str(k) not in id_set]
            if unknown:
                raise ValueError(f"residuals contain unknown ids outside fixed scope: {unknown[:5]}")
            vec = [_non_negative_finite(residuals.get(sid, 0.0), f"residuals[{sid!r}]") for sid in eff_ids]
        else:
            vec = [_non_negative_finite(v, f"residuals[{i}]") for i, v in enumerate(residuals)]
            if eff_ids is not None and len(vec) > len(eff_ids):
                raise ValueError(f"residuals length ({len(vec)}) exceeds scope_ids length ({len(eff_ids)})")

        target_len = eff_total if eff_total is not None else (len(eff_ids) if eff_ids is not None else len(vec))
        if target_len < 1:
            raise ValueError("fixed scope size must be >= 1")
        if len(vec) > target_len:
            raise ValueError(f"residuals length ({len(vec)}) exceeds total_scope_size ({target_len})")
        if len(vec) < target_len:
            vec.extend([0.0] * (target_len - len(vec)))
        return vec

    def score(
        self,
        residuals: Sequence[float] | Mapping[str, float],
        *,
        scope_ids: Sequence[str] | None = None,
        total_scope_size: int | None = None,
        quantiles: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        vec = self._expand_vector(residuals, scope_ids, total_scope_size)
        q_list = self.quantiles
        if quantiles is not None:
            q_list = tuple(_finite_number(q, "quantile") for q in quantiles)
            for fq in q_list:
                if not (0.0 <= fq <= 1.0):
                    raise ValueError(f"quantile must be in [0, 1], got {fq!r}")

        sorted_all = sorted(vec)
        q_map: dict[str, float] = {}
        for q in q_list:
            q_map[_quantile_label(q)] = _linear_quantile(sorted_all, q)

        nonzero_sorted = [v for v in sorted_all if v > self.noise_epsilon]
        conditioned_q_map = {
            _quantile_label(q): _linear_quantile(nonzero_sorted, q) if nonzero_sorted else 0.0
            for q in q_list
        }

        total_sum = sum(sorted_all)
        return {
            "total_scope_size": len(sorted_all),
            "nonzero_count": len(nonzero_sorted),
            "zero_count": len(sorted_all) - len(nonzero_sorted),
            "quantiles": q_map,
            "conditioned_nonzero_quantiles": conditioned_q_map,
            "mean": total_sum / float(len(sorted_all)),
            "max": float(sorted_all[-1]),
            "sum": total_sum,
        }


class ExceedanceBudgetScorer:
    """Computes monotone fixed-scope exceedance counts, rates, and excess area over thresholds."""

    def __init__(
        self,
        *,
        thresholds: Sequence[float] = (1.0,),
        total_scope_size: int | None = None,
    ) -> None:
        clean_t = [_non_negative_finite(t, f"thresholds[{i}]") for i, t in enumerate(thresholds)]
        if not clean_t:
            raise ValueError("thresholds must be non-empty")
        self.thresholds: tuple[float, ...] = tuple(sorted(dict.fromkeys(clean_t)))
        if total_scope_size is not None:
            if isinstance(total_scope_size, bool) or not isinstance(total_scope_size, int) or total_scope_size < 1:
                raise ValueError(f"total_scope_size must be an int >= 1, got {total_scope_size!r}")
        self.total_scope_size = total_scope_size

    def score(
        self,
        residuals: Sequence[float] | Mapping[str, float],
        *,
        thresholds: Sequence[float] | None = None,
        total_scope_size: int | None = None,
    ) -> dict[str, Any]:
        if isinstance(residuals, Mapping):
            vec = [_non_negative_finite(v, f"residuals[{k!r}]") for k, v in residuals.items()]
        else:
            vec = [_non_negative_finite(v, f"residuals[{i}]") for i, v in enumerate(residuals)]

        eff_total = total_scope_size if total_scope_size is not None else self.total_scope_size
        target_len = eff_total if eff_total is not None else len(vec)
        if target_len < 1:
            raise ValueError("total_scope_size must be >= 1")
        if len(vec) > target_len:
            raise ValueError(f"residuals length ({len(vec)}) exceeds total_scope_size ({target_len})")
        if len(vec) < target_len:
            vec.extend([0.0] * (target_len - len(vec)))

        t_list = (
            tuple(sorted(dict.fromkeys(_non_negative_finite(t, f"thresholds[{i}]") for i, t in enumerate(thresholds))))
            if thresholds is not None
            else self.thresholds
        )
        if not t_list:
            raise ValueError("thresholds must be non-empty")

        by_threshold: dict[str, dict[str, float]] = {}
        for tau in t_list:
            exc_vals = [v - tau for v in vec if v > tau]
            key = f"{tau:g}"
            by_threshold[key] = {
                "threshold": tau,
                "exceedance_count": len(exc_vals),
                "exceedance_rate": len(exc_vals) / float(target_len),
                "excess_area": sum(exc_vals),
            }

        return {
            "total_scope_size": target_len,
            "total_residual": sum(vec),
            "max_residual": max(vec),
            "by_threshold": by_threshold,
        }


def _extract_numeric_views(result: Any) -> dict[str, float]:
    if isinstance(result, bool):
        raise ValueError("metric_fn must return a finite float/int or dict of floats, not bool")
    if isinstance(result, (int, float)):
        return {"metric": _finite_number(result, "metric")}
    if isinstance(result, Mapping):
        out: dict[str, float] = {}
        for k, v in result.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[str(k)] = _finite_number(v, f"metric[{k!r}]")
        if not out:
            raise ValueError("metric_fn dict result contained no numeric fields")
        return out
    raise TypeError(f"unsupported metric_fn return type: {type(result).__name__}")


def verify_metric_monotonicity(
    metric_fn: Callable[[list[float]], Any],
    rng_seed: int = 0,
    *,
    n_trials: int = 200,
    vector_len: int = 64,
    max_value: float = 100.0,
    tol: float = 1e-12,
    raise_on_violation: bool = False,
) -> dict[str, Any]:
    """Randomized dominance checker verifying 0 <= B[i] <= A[i] => metric(B) <= metric(A)."""
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be an int >= 1")
    if isinstance(vector_len, bool) or not isinstance(vector_len, int) or vector_len < 4:
        raise ValueError("vector_len must be an int >= 4")
    max_v = _finite_number(max_value, "max_value")
    if max_v <= 0.0:
        raise ValueError("max_value must be > 0")
    tol_v = _non_negative_finite(tol, "tol")

    rng = random.Random(rng_seed)
    violations: list[dict[str, Any]] = []

    for trial in range(n_trials):
        mode = trial % 4
        if mode == 0:
            # Conditioned-subset paradox generator: 95% small items + 5% heavy tail, then zero small items.
            n_tail = max(1, vector_len // 20)
            a_vec = [rng.uniform(0.5, 0.15 * max_v) for _ in range(vector_len - n_tail)]
            a_vec.extend(rng.uniform(0.25 * max_v, max_v) for _ in range(n_tail))
            rng.shuffle(a_vec)
            threshold = 0.20 * max_v
            b_vec = [
                0.0 if (v <= threshold and rng.random() < 0.95) else v * rng.uniform(0.85, 1.0)
                for v in a_vec
            ]
            pattern = "conditioned_subset_cleanup"
        elif mode == 1:
            a_vec = [rng.uniform(0.0, max_v) for _ in range(vector_len)]
            b_vec = [v * rng.uniform(0.0, 1.0) for v in a_vec]
            pattern = "uniform_domination"
        elif mode == 2:
            a_vec = [rng.uniform(0.0, max_v) for _ in range(vector_len)]
            drop_prob = rng.uniform(0.1, 0.95)
            b_vec = [0.0 if rng.random() < drop_prob else v for v in a_vec]
            pattern = "sparse_zeroing"
        else:
            a_vec = [rng.uniform(0.0, max_v) for _ in range(vector_len)]
            idx = rng.randrange(vector_len)
            b_vec = list(a_vec)
            b_vec[idx] = b_vec[idx] * rng.uniform(0.0, 0.9)
            pattern = "single_coordinate_drop"

        scores_a = _extract_numeric_views(metric_fn(list(a_vec)))
        scores_b = _extract_numeric_views(metric_fn(list(b_vec)))
        common_keys = sorted(set(scores_a.keys()) & set(scores_b.keys()))
        for key in common_keys:
            va = scores_a[key]
            vb = scores_b[key]
            if vb > va + tol_v:
                violations.append(
                    {
                        "trial": trial,
                        "pattern": pattern,
                        "key": key,
                        "score_a": va,
                        "score_b": vb,
                        "inversion_delta": vb - va,
                    }
                )
                break

    passed = len(violations) == 0
    report = {
        "passed": passed,
        "trials": n_trials,
        "vector_len": vector_len,
        "rng_seed": rng_seed,
        "violation_count": len(violations),
        "violations": violations[:10],
    }
    if raise_on_violation and not passed:
        first = violations[0]
        raise AssertionError(
            f"Metric monotonicity violated on trial {first['trial']} ({first['pattern']}): "
            f"{first['key']} increased from {first['score_a']:.6g} to {first['score_b']:.6g}"
        )
    return report


class ReferenceOutcomeDiffScorer:
    """Computes delta(i) = residual_candidate(i) - residual_reference(i).

    Identical unowned cross-stage residuals automatically cancel to 0.0. Uses SHA-256
    deterministic seeding per case_id and filters clusters below min_cluster_weight.
    """

    def __init__(
        self,
        *,
        min_cluster_weight: float = 0.0,
        epsilon: float = 1e-9,
        bootstrap_samples: int = 200,
    ) -> None:
        self.min_cluster_weight = _non_negative_finite(min_cluster_weight, "min_cluster_weight")
        self.epsilon = _non_negative_finite(epsilon, "epsilon")
        if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or bootstrap_samples < 10:
            raise ValueError("bootstrap_samples must be an int >= 10")
        self.bootstrap_samples = bootstrap_samples

    @staticmethod
    def _index_outcomes(rows: Sequence[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise TypeError(f"{label}[{idx}] must be a dict")
            raw_id = row.get("item_id") if "item_id" in row else row.get("node_id")
            if raw_id is None:
                raw_id = f"item-{idx}"
            item_id = str(raw_id)
            if item_id in indexed:
                raise ValueError(f"duplicate item_id {item_id!r} in {label}")
            indexed[item_id] = dict(row)
        return indexed

    def score(
        self,
        candidate_outcomes: Sequence[dict[str, Any]],
        reference_outcomes: Sequence[dict[str, Any]],
        *,
        case_id: str = "default",
        active_stage: str | None = None,
        min_cluster_weight: float | None = None,
        epsilon: float | None = None,
    ) -> dict[str, Any]:
        if not case_id or not isinstance(case_id, str):
            raise ValueError("case_id must be a non-empty string")
        min_cw = self.min_cluster_weight if min_cluster_weight is None else _non_negative_finite(
            min_cluster_weight, "min_cluster_weight"
        )
        eps = self.epsilon if epsilon is None else _non_negative_finite(epsilon, "epsilon")

        cand_map = self._index_outcomes(candidate_outcomes, "candidate_outcomes")
        ref_map = self._index_outcomes(reference_outcomes, "reference_outcomes")
        all_ids = sorted(set(cand_map.keys()) | set(ref_map.keys()))
        if not all_ids:
            raise ValueError("candidate_outcomes and reference_outcomes cannot both be empty")

        seed_digest = hashlib.sha256(f"refdiff:{case_id}".encode("utf-8")).hexdigest()
        item_deltas: dict[str, float] = {}
        cluster_items: dict[str, list[tuple[str, float, float]]] = defaultdict(list)

        canceled_count = 0
        canceled_unowned_count = 0
        improvement_count = 0
        regression_count = 0

        for iid in all_ids:
            if iid not in cand_map:
                raise ValueError(
                    f"item_id {iid!r} present in reference_outcomes is missing from candidate_outcomes"
                )
            if iid not in ref_map:
                raise ValueError(
                    f"item_id {iid!r} present in candidate_outcomes is missing from reference_outcomes"
                )
            c_row = cand_map[iid]
            r_row = ref_map[iid]
            if "residual" not in c_row:
                raise ValueError(f"candidate[{iid!r}] is missing required 'residual' field")
            if "residual" not in r_row:
                raise ValueError(f"reference[{iid!r}] is missing required 'residual' field")
            c_res = _non_negative_finite(c_row["residual"], f"candidate[{iid!r}].residual")
            r_res = _non_negative_finite(r_row["residual"], f"reference[{iid!r}].residual")
            raw_delta = c_res - r_res
            delta = 0.0 if abs(raw_delta) <= eps else raw_delta
            item_deltas[iid] = delta

            owner_c = c_row.get("owner_stage")
            owner_r = r_row.get("owner_stage")
            in_scope = c_row.get("in_scope", r_row.get("in_scope", True))
            if delta == 0.0:
                canceled_count += 1
                is_unowned = (in_scope is False) or (
                    active_stage is not None
                    and owner_c is not None
                    and owner_c == owner_r
                    and str(owner_c) != str(active_stage)
                )
                if is_unowned:
                    canceled_unowned_count += 1
            elif delta < 0.0:
                improvement_count += 1
            else:
                regression_count += 1

            weight = _non_negative_finite(
                c_row.get("weight", r_row.get("weight", 1.0)),
                f"weight[{iid!r}]",
            )
            cluster_id = str(
                c_row.get("cluster_id")
                or r_row.get("cluster_id")
                or c_row.get("group_id")
                or r_row.get("group_id")
                or iid
            )
            cluster_items[cluster_id].append((iid, delta, weight))

        active_clusters: dict[str, dict[str, Any]] = {}
        filtered_noise_clusters: list[str] = []
        for cid in sorted(cluster_items.keys()):
            entries = cluster_items[cid]
            total_w = sum(w for _, _, w in entries)
            if total_w < min_cw:
                filtered_noise_clusters.append(cid)
                continue
            weighted_sum = sum(d * w for _, d, w in entries)
            active_clusters[cid] = {
                "cluster_id": cid,
                "weight": total_w,
                "weighted_delta_sum": weighted_sum,
                "mean_delta": (weighted_sum / total_w) if total_w > 0.0 else 0.0,
                "item_count": len(entries),
            }

        total_active_weight = sum(c["weight"] for c in active_clusters.values())
        net_weighted_delta = sum(c["weighted_delta_sum"] for c in active_clusters.values())
        mean_delta = (
            net_weighted_delta / total_active_weight
            if total_active_weight > 0.0
            else 0.0
        )

        # Deterministic SHA-256 cluster bootstrap CI over active clusters
        cluster_list = [active_clusters[cid] for cid in sorted(active_clusters.keys())]
        if len(cluster_list) >= 2 and total_active_weight > 0.0:
            rng = random.Random(_sha256_seed(f"{case_id}|{seed_digest}"))
            boot_means: list[float] = []
            n_cl = len(cluster_list)
            for _ in range(self.bootstrap_samples):
                sample_w = 0.0
                sample_num = 0.0
                for _j in range(n_cl):
                    picked = cluster_list[rng.randrange(n_cl)]
                    sample_w += picked["weight"]
                    sample_num += picked["weighted_delta_sum"]
                boot_means.append(sample_num / sample_w if sample_w > 0.0 else 0.0)
            boot_means.sort()
            ci_low = _linear_quantile(boot_means, 0.025)
            ci_high = _linear_quantile(boot_means, 0.975)
        else:
            ci_low = mean_delta
            ci_high = mean_delta

        return {
            "case_id": case_id,
            "seed_digest": seed_digest,
            "item_count": len(all_ids),
            "active_cluster_count": len(active_clusters),
            "filtered_noise_clusters": filtered_noise_clusters,
            "total_active_weight": total_active_weight,
            "net_weighted_delta": net_weighted_delta,
            "mean_delta": mean_delta,
            "improvement_count": improvement_count,
            "regression_count": regression_count,
            "canceled_count": canceled_count,
            "canceled_unowned_count": canceled_unowned_count,
            "bootstrap_ci_95": (ci_low, ci_high),
            "cluster_deltas": active_clusters,
            "item_deltas": item_deltas,
        }


class Step0ReferenceSanityGate:
    """Refuses broken reference thresholds and calibrates group-weighted conformal bounds at Step 0."""

    @staticmethod
    def evaluate_reference_pass_rate(
        reference_runs: Sequence[Any],
        validator: Callable[[Any], bool | Mapping[str, Any]],
        *,
        min_pass_rate: float = 0.90,
    ) -> dict[str, Any]:
        min_rate = _finite_number(min_pass_rate, "min_pass_rate")
        if not (0.0 < min_rate <= 1.0):
            raise ValueError(f"min_pass_rate must be in (0, 1], got {min_rate!r}")
        runs = list(reference_runs)
        if not runs:
            return {
                "passed": False,
                "pass_rate": 0.0,
                "passed_count": 0,
                "total_count": 0,
                "min_pass_rate": min_rate,
                "failures": [{"run_index": None, "reason": "empty reference_runs"}],
            }

        passed_count = 0
        failures: list[dict[str, Any]] = []
        for idx, run in enumerate(runs):
            res = validator(run)
            if isinstance(res, Mapping):
                ok = bool(res.get("passed", False))
                reason = res.get("reason") or res.get("code")
            else:
                ok = bool(res)
                reason = None
            if ok:
                passed_count += 1
            else:
                run_id = run.get("case_id", run.get("run_id", idx)) if isinstance(run, Mapping) else idx
                failures.append({"run_index": idx, "run_id": run_id, "reason": reason})

        pass_rate = passed_count / float(len(runs))
        return {
            "passed": pass_rate + 1e-12 >= min_rate,
            "pass_rate": pass_rate,
            "passed_count": passed_count,
            "total_count": len(runs),
            "min_pass_rate": min_rate,
            "failures": failures[:20],
        }

    @classmethod
    def assert_reference_pass_rate(
        cls,
        reference_runs: Sequence[Any],
        validator: Callable[[Any], bool | Mapping[str, Any]],
        *,
        min_pass_rate: float = 0.90,
    ) -> dict[str, Any]:
        report = cls.evaluate_reference_pass_rate(
            reference_runs,
            validator,
            min_pass_rate=min_pass_rate,
        )
        if not report["passed"]:
            raise ReferenceSanityError(report)
        return report

    @staticmethod
    def fit_one_sided_conformal_envelope(
        reference_values: Sequence[float],
        group_keys: Sequence[str] | None = None,
        *,
        alpha: float = 0.05,
    ) -> dict[str, Any]:
        """Fit a group-weighted one-sided upper conformal bound for Step-0 threshold calibration."""
        alpha_v = _finite_number(alpha, "alpha")
        if not (0.0 < alpha_v < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha_v!r}")

        vals = [_finite_number(v, f"reference_values[{i}]") for i, v in enumerate(reference_values)]
        if not vals:
            raise ValueError("reference_values must be non-empty")

        if group_keys is not None:
            if len(group_keys) != len(vals):
                raise ValueError(
                    f"group_keys length ({len(group_keys)}) must match reference_values length ({len(vals)})"
                )
            keys = [str(g) for g in group_keys]
        else:
            keys = [f"singleton_{i}" for i in range(len(vals))]

        grouped: dict[str, list[float]] = defaultdict(list)
        for v, g in zip(vals, keys):
            grouped[g].append(v)

        g_count = len(grouped)
        tau = ((float(g_count) + 1.0) * (1.0 - alpha_v)) / float(g_count)
        observed_max = max(vals)

        if tau > 1.0 + 1e-12:
            return {
                "upper_envelope": float("inf"),
                "conservative_inf": True,
                "observed_max": observed_max,
                "alpha": alpha_v,
                "n_observations": len(vals),
                "n_groups": g_count,
                "tau": tau,
                "empirical_coverage": 1.0,
                "group_coverage": 1.0,
            }

        weighted: list[tuple[float, float]] = []
        for g in sorted(grouped.keys()):
            g_vals = grouped[g]
            w = 1.0 / (float(g_count) * float(len(g_vals)))
            for v in g_vals:
                weighted.append((v, w))

        weighted.sort(key=lambda item: (item[0], item[1]))
        cum_w = 0.0
        upper = weighted[-1][0]
        for val, w in weighted:
            cum_w += w
            if cum_w >= tau - 1e-12:
                upper = val
                break

        covered_obs = sum(1 for v in vals if v <= upper + 1e-12)
        per_group_cov = [
            sum(1 for v in g_vals if v <= upper + 1e-12) / float(len(g_vals))
            for g_vals in grouped.values()
        ]
        return {
            "upper_envelope": float(upper),
            "conservative_inf": False,
            "observed_max": observed_max,
            "alpha": alpha_v,
            "n_observations": len(vals),
            "n_groups": g_count,
            "tau": tau,
            "empirical_coverage": covered_obs / float(len(vals)),
            "group_coverage": sum(per_group_cov) / float(len(per_group_cov)),
        }


__all__ = [
    "ExceedanceBudgetScorer",
    "FixedScopeQuantileScorer",
    "ReferenceOutcomeDiffScorer",
    "ReferenceSanityError",
    "Step0ReferenceSanityGate",
    "verify_metric_monotonicity",
]
