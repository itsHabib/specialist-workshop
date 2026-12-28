"""Hierarchical group-weighted split conformal prediction for routing and decision sets."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
import math
from typing import Any


_VALID_SCORE_TYPES = ("one_minus_prob", "margin_deficit", "aps")


def _validate_score_value(cand: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"score for candidate {cand!r} must be a finite number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"score for candidate {cand!r} must be finite, got {val!r}")
    return fval


def _extract_group_id(row: dict[str, Any], idx: int) -> str:
    for key in ("group_id", "family_id", "group", "family", "case_id"):
        gid = row.get(key)
        if gid is not None and not isinstance(gid, bool):
            text = str(gid).strip()
            if text:
                return text
    return f"group_{idx}"


def _extract_scores(row: dict[str, Any]) -> dict[str, float]:
    raw = row.get("scores_by_candidate")
    if raw is None:
        raw = row.get("scores")
    if raw is None:
        raw = row.get("probs")
    if not isinstance(raw, dict):
        raise ValueError("record must provide a dict in 'scores_by_candidate', 'scores', or 'probs'")
    return {str(k): _validate_score_value(str(k), v) for k, v in raw.items()}


def _extract_legal(row: dict[str, Any], scores: dict[str, float]) -> list[str]:
    raw = row.get("legal_candidates")
    if raw is None:
        raw = row.get("legal_actions")
    if raw is None:
        return list(dict.fromkeys(str(k) for k in scores.keys()))
    return list(dict.fromkeys(str(c) for c in raw))


def _extract_valid_targets(row: dict[str, Any], legal_set: set[str]) -> list[str]:
    if "valid_targets" in row and row["valid_targets"] is not None:
        targets = [str(t) for t in row["valid_targets"] if str(t) in legal_set]
        if not targets:
            raise ValueError("calibration/eval record has 'valid_targets' with zero legal targets")
        return targets
    target = row.get("target")
    if target is not None and str(target) in legal_set:
        return [str(target)]
    raise ValueError("calibration/eval record has no legal target or valid_targets")


@dataclass(frozen=True)
class ConformalPowerAudit:
    """Support for the requested tail probability, measured in independent groups."""

    n_groups: int
    alpha: float
    target_rel_se: float
    order_statistic_k: int
    tau: float
    degenerate_full_set: bool
    low_order_stat_flag: bool
    miscoverage_se: float
    relative_se: float
    min_groups_for_order_stats: int
    min_groups_for_rel_se: int
    recommended_min_groups: int
    adequately_powered: bool
    flags: tuple[str, ...]
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["flags"] = list(self.flags)
        for key in ("tau", "miscoverage_se", "relative_se"):
            if not math.isfinite(result[key]):
                result[key] = None
        return result


def conformal_group_power_audit(
    n_groups: int, alpha: float, target_rel_se: float = 0.25
) -> ConformalPowerAudit:
    """Estimate group requirements using order support and binomial relative error.

    This planning calculation assumes independent groups. It cannot establish
    exchangeability or certify the error rate of an individual subgroup.
    """
    if type(n_groups) is not int or n_groups < 0:
        raise ValueError("n_groups must be a non-negative integer")
    if type(alpha) not in (int, float) or not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if type(target_rel_se) not in (int, float) or not math.isfinite(target_rel_se) or target_rel_se <= 0:
        raise ValueError("target_rel_se must be positive and finite")

    k = math.floor((n_groups + 1) * alpha)
    tau = (n_groups + 1.0) * (1.0 - alpha) / n_groups if n_groups else math.inf
    se = math.sqrt(alpha * (1.0 - alpha) / n_groups) if n_groups else math.inf
    if se == 0.0:  # Avoid underflow when alpha is subnormal.
        se = math.sqrt(alpha * (1.0 - alpha)) / math.sqrt(n_groups)
    rel_se = se / alpha
    # Above the exact-integer range of a float, incrementing a group count
    # may leave its product with alpha unchanged for arbitrarily many steps.
    if 4.0 / alpha > 2**53:
        min_order = math.ceil(4 / Fraction(alpha)) - 1
    else:
        min_order = max(1, math.ceil(4.0 / alpha) - 1)
        while math.floor((min_order + 1) * alpha) <= 3:
            min_order += 1
    denominator = alpha * target_rel_se * target_rel_se
    if denominator < 2**-53:
        a = Fraction(alpha)
        min_se = math.ceil((1 - a) / (a * Fraction(target_rel_se)**2))
    else:
        min_se = max(1, math.ceil((1.0 - alpha) / denominator))
    required = max(min_order, min_se)
    flags = []
    if k < 1:
        flags.append("CONSERVATIVE_FULL_SET_DEGENERACY")
    if k <= 3:
        flags.append("LOW_ORDER_STATISTIC_SUPPORT")
    if rel_se > target_rel_se:
        flags.append("HIGH_RELATIVE_SE_UNCERTAINTY")
    recommendation = (
        f"Collect at least {required} independent calibration groups in total "
        "before relying on the requested tail rate."
        if flags else "Evaluate coverage on fresh groups and monitor changes in the group distribution."
    )
    return ConformalPowerAudit(
        n_groups=n_groups, alpha=alpha, target_rel_se=target_rel_se,
        order_statistic_k=k, tau=tau, degenerate_full_set=k < 1,
        low_order_stat_flag=k <= 3, miscoverage_se=se, relative_se=rel_se,
        min_groups_for_order_stats=min_order, min_groups_for_rel_se=min_se,
        recommended_min_groups=required, adequately_powered=not flags,
        flags=tuple(flags), recommendation=recommendation,
    )


def _weighted_quantile(weighted_scores: list[tuple[float, float]], tau: float) -> float:
    """Smallest observed score whose cumulative weight reaches tau."""
    weighted_scores.sort()
    cum_weight = 0.0
    for score, weight in weighted_scores:
        cum_weight += weight
        if cum_weight >= tau - 1e-12:
            return score
    return weighted_scores[-1][0]


@dataclass
class ConformalPredictionResult:
    """Structured conformal prediction set output."""

    candidate_set: list[str]
    set_size: int
    decision_mode: str
    ood_flagged: bool
    scores: dict[str, float]
    nonconformity_scores: dict[str, float]
    q_hat: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_set": list(self.candidate_set),
            "set_size": self.set_size,
            "decision_mode": self.decision_mode,
            "ood_flagged": self.ood_flagged,
            "scores": dict(self.scores),
            "nonconformity_scores": dict(self.nonconformity_scores),
            "q_hat": None if math.isinf(self.q_hat) else float(self.q_hat),
        }


class GroupSplitConformalSet:
    """Hierarchical group-weighted split conformal predictor (Lee, Barber & Willett 2023).

    Assigns weight 1 / (G * n_g) to each row i in group g across G calibration groups
    so that correlated cluster sizes never drown out small groups. Uses the finite-group
    inflated quantile tau = (G + 1) * (1 - alpha) / G and falls back to q_hat = inf
    when tau > 1.0 (alpha < 1 / (G + 1)) or G == 0.
    """

    FORMAT = "specialist-workshop/group-conformal-v1"

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        score_type: str = "one_minus_prob",
        normalize_probs: bool = False,
        min_top_confidence: float = 0.0,
        q_hat: float | None = None,
        conservative_full_set: bool = False,
        n_calibration_groups: int = 0,
        group_sizes: dict[str, int] | None = None,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        if score_type not in _VALID_SCORE_TYPES:
            raise ValueError(f"unsupported score_type {score_type!r}; expected one of {_VALID_SCORE_TYPES}")
        if not (0.0 <= float(min_top_confidence) <= 1.0):
            raise ValueError(f"min_top_confidence must be in [0, 1], got {min_top_confidence!r}")
        self.alpha = float(alpha)
        self.score_type = str(score_type)
        self.normalize_probs = bool(normalize_probs)
        self.min_top_confidence = float(min_top_confidence)
        self.q_hat = float("inf") if q_hat is None else float(q_hat)
        self.conservative_full_set = bool(conservative_full_set)
        self.n_calibration_groups = int(n_calibration_groups)
        self.group_sizes: dict[str, int] = {str(k): int(v) for k, v in (group_sizes or {}).items()}

    def _prepare_scores(
        self,
        scores_by_candidate: dict[str, float],
        legal: list[str],
    ) -> dict[str, float]:
        if not legal:
            return {}
        if self.normalize_probs:
            raw = {c: max(0.0, float(scores_by_candidate.get(c, 0.0))) for c in legal}
            total = sum(raw.values())
            if total > 0.0:
                return {c: raw[c] / total for c in legal}
            return {c: 0.0 for c in legal}
        return {c: float(scores_by_candidate.get(c, 0.0)) for c in legal}

    def _nonconformity_scores(
        self,
        prepared: dict[str, float],
        legal: list[str],
    ) -> dict[str, float]:
        if not legal:
            return {}
        if self.score_type == "one_minus_prob":
            return {y: 1.0 - prepared[y] for y in legal}
        if self.score_type == "margin_deficit":
            top_score = max(prepared.values())
            return {y: top_score - prepared[y] for y in legal}
        # Deterministic conservative Adaptive Prediction Sets (APS)
        vals = list(prepared.values())
        return {
            y: sum(v for v in vals if v > prepared[y]) + prepared[y]
            for y in legal
        }

    def power_audit(self, target_rel_se: float = 0.25) -> ConformalPowerAudit:
        return conformal_group_power_audit(self.n_calibration_groups, self.alpha, target_rel_se)

    def fit(self, calibration_records: list[dict[str, Any]]) -> "GroupSplitConformalSet":
        """Calibrate q_hat using hierarchical group-equal weights 1 / (G * n_g)."""
        grouped_rows: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
        for idx, row in enumerate(calibration_records):
            gid = _extract_group_id(row, idx)
            grouped_rows[gid].append((idx, row))

        g_count = len(grouped_rows)
        self.n_calibration_groups = g_count
        self.group_sizes = {gid: len(rows) for gid, rows in sorted(grouped_rows.items())}

        audit = self.power_audit()
        if audit.degenerate_full_set:
            self.q_hat = float("inf")
            self.conservative_full_set = True
            return self

        weighted_scores: list[tuple[float, float]] = []
        for gid in sorted(grouped_rows.keys()):
            rows = grouped_rows[gid]
            n_g = len(rows)
            row_weight = 1.0 / (float(g_count) * float(n_g))
            for _, row in rows:
                raw_scores = _extract_scores(row)
                legal = _extract_legal(row, raw_scores)
                if not legal:
                    raise ValueError(f"calibration row in group {gid!r} has empty legal_candidates")
                targets = _extract_valid_targets(row, set(legal))
                prepared = self._prepare_scores(raw_scores, legal)
                nc = self._nonconformity_scores(prepared, legal)
                row_score = min(nc[t] for t in targets)
                weighted_scores.append((float(row_score), row_weight))

        self.q_hat = _weighted_quantile(weighted_scores, audit.tau)
        self.conservative_full_set = False
        return self

    def calibrate(self, calibration_records: list[dict[str, Any]]) -> "GroupSplitConformalSet":
        """Alias for fit(calibration_records)."""
        return self.fit(calibration_records)

    def predict_set(
        self,
        scores_by_candidate: dict[str, float],
        legal_candidates: list[str] | None = None,
    ) -> dict[str, Any]:
        """Construct the conformal prediction set over legal candidates."""
        clean_scores = {str(k): _validate_score_value(str(k), v) for k, v in scores_by_candidate.items()}
        legal = (
            list(dict.fromkeys(str(c) for c in legal_candidates))
            if legal_candidates is not None
            else list(dict.fromkeys(clean_scores.keys()))
        )
        is_inf = math.isinf(self.q_hat)
        if not legal:
            return {
                "candidate_set": [],
                "set_size": 0,
                "decision_mode": "no_legal_candidates",
                "ood_flagged": False,
                "scores": {},
                "nonconformity_scores": {},
                "q_hat": self.q_hat,
                "q_hat_is_inf": is_inf,
            }

        prepared = self._prepare_scores(clean_scores, legal)
        nc = self._nonconformity_scores(prepared, legal)
        top_conf = max(prepared.values())

        if self.min_top_confidence > 0.0 and top_conf < self.min_top_confidence:
            included: list[str] = []
        else:
            included = [y for y in legal if nc[y] <= self.q_hat + 1e-12]
            included.sort(key=lambda y: (-prepared[y], legal.index(y)))

        size = len(included)
        if size == 0:
            mode = "ood_abstain"
            ood_flagged = True
        elif size == 1:
            mode = "auto_apply"
            ood_flagged = False
        else:
            mode = "operator_card"
            ood_flagged = False

        return {
            "candidate_set": included,
            "set_size": size,
            "decision_mode": mode,
            "ood_flagged": ood_flagged,
            "scores": prepared,
            "nonconformity_scores": nc,
            "q_hat": self.q_hat,
            "q_hat_is_inf": is_inf,
        }

    def evaluate(self, eval_records: list[dict[str, Any]]) -> dict[str, Any]:
        """Evaluate marginal and group-equal coverage, set-size distribution, and OOD rate."""
        if not eval_records:
            raise ValueError("eval_records must be non-empty")

        total_rows = len(eval_records)
        cov_denom = 0
        covered_rows = 0
        singleton_count = 0
        multi_choice_count = 0
        large_set_count = 0
        ood_abstain_count = 0
        no_legal_count = 0
        total_set_size = 0

        group_hits: dict[str, int] = defaultdict(int)
        group_counts: dict[str, int] = defaultdict(int)

        for idx, row in enumerate(eval_records):
            gid = _extract_group_id(row, idx)
            raw_scores = _extract_scores(row)
            legal = _extract_legal(row, raw_scores)
            pred = self.predict_set(raw_scores, legal_candidates=legal)
            cset = pred["candidate_set"]
            size = int(pred["set_size"])
            total_set_size += size

            if not legal:
                no_legal_count += 1
                continue

            targets = _extract_valid_targets(row, set(legal))
            is_covered = bool(set(targets) & set(cset))
            cov_denom += 1
            if is_covered:
                covered_rows += 1
                group_hits[gid] += 1
            group_counts[gid] += 1

            if pred["decision_mode"] == "ood_abstain":
                ood_abstain_count += 1
            elif size == 1:
                singleton_count += 1
            elif 2 <= size <= 3:
                multi_choice_count += 1
            else:
                large_set_count += 1

        per_group_coverage = {
            gid: group_hits[gid] / float(count)
            for gid, count in sorted(group_counts.items())
        }
        group_equal_cov = (
            sum(per_group_coverage.values()) / float(len(per_group_coverage))
            if per_group_coverage
            else 0.0
        )

        return {
            "marginal_coverage": covered_rows / float(cov_denom) if cov_denom > 0 else 0.0,
            "group_equal_coverage": group_equal_cov,
            "per_group_coverage": per_group_coverage,
            "singleton_rate": singleton_count / float(total_rows),
            "multi_choice_rate": multi_choice_count / float(total_rows),
            "large_set_rate": large_set_count / float(total_rows),
            "ood_abstain_rate": ood_abstain_count / float(total_rows),
            "no_legal_rate": no_legal_count / float(total_rows),
            "n_no_legal_rows": no_legal_count,
            "mean_set_size": total_set_size / float(total_rows),
            "n_calibration_groups": self.n_calibration_groups,
            "n_eval_groups": len(per_group_coverage),
            "n_eval_rows": total_rows,
            "q_hat": self.q_hat,
            "q_hat_is_inf": math.isinf(self.q_hat),
            "conservative_full_set": self.conservative_full_set,
            "target_coverage": 1.0 - self.alpha,
        }

    def to_dict(self) -> dict[str, Any]:
        is_inf = math.isinf(self.q_hat)
        return {
            "format": self.FORMAT,
            "alpha": self.alpha,
            "score_type": self.score_type,
            "normalize_probs": self.normalize_probs,
            "min_top_confidence": self.min_top_confidence,
            "q_hat": None if is_inf else float(self.q_hat),
            "q_hat_is_inf": is_inf,
            "conservative_full_set": self.conservative_full_set,
            "n_calibration_groups": self.n_calibration_groups,
            "group_sizes": dict(self.group_sizes),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "GroupSplitConformalSet":
        if payload.get("format") not in (None, cls.FORMAT):
            raise ValueError(f"unsupported conformal format: {payload.get('format')!r}")
        raw_q = payload.get("q_hat")
        if payload.get("q_hat_is_inf") or raw_q is None or raw_q == "inf":
            q_val = float("inf")
        else:
            q_val = float(raw_q)
        return cls(
            alpha=float(payload.get("alpha", 0.10)),
            score_type=str(payload.get("score_type", "one_minus_prob")),
            normalize_probs=bool(payload.get("normalize_probs", False)),
            min_top_confidence=float(payload.get("min_top_confidence", 0.0)),
            q_hat=q_val,
            conservative_full_set=bool(payload.get("conservative_full_set", math.isinf(q_val))),
            n_calibration_groups=int(payload.get("n_calibration_groups", 0)),
            group_sizes=dict(payload.get("group_sizes", {})),
        )
