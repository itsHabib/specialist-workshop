"""Multi-head coupled decision diagnostics, conformal prediction sets, counterfactual action ranking, and observation pricing.

Audits multi-head probability forecasts produced from one shared causal state:
  1. Per-head and macro group-split Brier, Log-Loss, 10-bin ECE, Top-1/Top-2 accuracy,
     and asymmetric decision cost at both symmetric 0.50 and Bayes-optimal t* = fp/(fp+fn).
  2. Declarative state-conditional pre-masks and cross-head incompatibility rules with
     <= 2% guard false-veto verification and iterative log-domain coherent projection.
  3. Deceptive disguise-slice degradation diagnostics, decoy-trap attribution, leak-free
     post-training disguise-residual + per-head temperature calibration, and direct
     export to ``posttrain_foundry`` rollouts, repair pairs, and replay-mix probes.
  4. Incremental observation-bundle pricing across ordered feature stages with
     whole-group cluster-bootstrap 95% confidence intervals.
  5. Group-split multi-head conformal prediction sets (LAC / APS) calibrated strictly on
     out-of-train ``val`` groups with zero group overlap, singleton confidence flags, and
     marginal + disguised-slice coverage & set-size efficiency audits.
  6. Coupled multi-head counterfactual intervention / action-delta ranking with worst-decile
     downside ``CVaR_alpha`` tail risk, primary neutralized hazard attribution, and no-op
     dominance + invariant guards.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import random
from typing import Any

__all__ = [
    "HeadSpec",
    "CrossHeadRule",
    "StatePreMaskRule",
    "MultiHeadBakeoffReport",
    "ObservationBundleReport",
    "MultiHeadPostTrainCalibrator",
    "MultiHeadConformalCalibrator",
    "MultiHeadConformalEvalReport",
    "ActionGuardRule",
    "InterventionSpec",
    "InterventionRankingReport",
    "InterventionPolicyEvalReport",
    "project_coherent_multi_head",
    "evaluate_multi_head_bakeoff",
    "price_observation_bundles",
    "fit_multi_head_posttrain_calibrator",
    "export_multi_head_posttrain_bundle",
    "fit_multi_head_conformal_calibrator",
    "predict_multi_head_conformal_sets",
    "evaluate_multi_head_conformal",
    "rank_counterfactual_interventions",
    "evaluate_intervention_policy",
    "build_demo_multi_head_payload",
    "build_demo_conformal_action_payload",
]

_TRAIN_SPLITS = frozenset({"train", "training", "fit"})
_VAL_SPLITS = frozenset({"val", "valid", "validation", "dev", "cal", "calibration"})
_EVAL_SPLITS = frozenset({"test", "holdout", "heldout", "holdout_eval", "eval", "sealed"})


def _require_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a non-empty trimmed string")
    return value


def _require_group_id(row: Mapping[str, Any], idx: int | str) -> str:
    raw = row.get("group_id")
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (str, int)):
        raise ValueError(f"record[{idx}].group_id must be a non-empty string or integer, got {raw!r}")
    return _require_str(str(raw), f"record[{idx}].group_id")


def _has_any_split_field(records: Sequence[Mapping[str, Any]]) -> bool:
    for r in records:
        if not isinstance(r, Mapping):
            continue
        raw = r.get("split")
        if raw is not None and not (isinstance(raw, str) and not raw.strip()):
            return True
    return False


def _normalize_split_bucket(raw_split: Any, idx: int | str, *, has_explicit_splits: bool) -> str:
    if not has_explicit_splits:
        return "test"
    if raw_split is None or not isinstance(raw_split, str) or not raw_split.strip():
        raise ValueError(f"record {idx} missing explicit split string")
    s = raw_split.strip().lower()
    if s in _TRAIN_SPLITS:
        return "train"
    if s in _VAL_SPLITS:
        return "val"
    if s in _EVAL_SPLITS:
        return "test"
    raise ValueError(f"record {idx} has unrecognized split {raw_split!r}")


def _select_eval_cohort(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], set[str], set[str], str]:
    """Validate group_id + split across all records, enforce zero group leakage, and pick eval cohort."""
    train_only_groups: set[str] = set()
    val_groups: set[str] = set()
    test_groups: set[str] = set()
    val_rows: list[Mapping[str, Any]] = []
    test_rows: list[Mapping[str, Any]] = []
    has_explicit_splits = _has_any_split_field(records)

    for idx, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"record {idx} must be a mapping")
        gid = _require_group_id(row, idx)
        bucket = _normalize_split_bucket(row.get("split"), idx, has_explicit_splits=has_explicit_splits)
        if bucket == "test":
            test_groups.add(gid)
            test_rows.append(row)
        elif bucket == "val":
            val_groups.add(gid)
            val_rows.append(row)
        else:
            train_only_groups.add(gid)

    overlap = sorted(
        (train_only_groups & val_groups)
        | (train_only_groups & test_groups)
        | (val_groups & test_groups)
    )
    if overlap:
        raise ValueError(f"Group split leakage across train/eval for group_id(s): {overlap[:5]}")

    if test_rows:
        return test_rows, test_groups, train_only_groups | val_groups, "test"
    if val_rows:
        return val_rows, val_groups, train_only_groups, "val_fallback"
    return list(records), set(train_only_groups), set(), "train_exploratory"


def _require_finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return out


def _require_positive(value: Any, label: str) -> float:
    out = _require_finite(value, label)
    if out <= 0.0:
        raise ValueError(f"{label} must be > 0, got {out!r}")
    return out


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(math.fsum(values) / len(values))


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


def _group_bootstrap_ci(
    by_group: Mapping[str, Sequence[float]],
    *,
    rounds: int = 1000,
    seed: int = 17,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return (lo, group_equal_mean, hi) resampling whole groups."""
    if not by_group:
        return (0.0, 0.0, 0.0)
    keys = sorted(by_group.keys())
    g_means = [_mean(by_group[k]) for k in keys if by_group[k]]
    if not g_means:
        return (0.0, 0.0, 0.0)
    point = _mean(g_means)
    if len(g_means) == 1 or rounds < 2:
        r_pt = round(point, 6)
        return (r_pt, r_pt, r_pt)
    rng = random.Random(seed)
    n = len(g_means)
    draws: list[float] = []
    for _ in range(rounds):
        sample = [g_means[rng.randrange(n)] for _ in range(n)]
        draws.append(math.fsum(sample) / n)
    draws.sort()
    return (
        round(_quantile(draws, alpha / 2.0), 6),
        round(point, 6),
        round(_quantile(draws, 1.0 - alpha / 2.0), 6),
    )


@dataclass(frozen=True)
class HeadSpec:
    """Specification of one categorical decision head within a coupled multi-head state."""

    name: str
    labels: tuple[str, ...]
    positive_labels: tuple[str, ...] = ()
    fp_cost: float = 1.0
    fn_cost: float = 1.0
    conditional_head: str | None = None
    conditional_labels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_str(self.name, "head.name")
        if not isinstance(self.labels, Sequence) or isinstance(self.labels, (str, bytes)):
            raise ValueError(f"head {self.name!r}: labels must be a sequence of strings")
        clean_labels = tuple(_require_str(x, f"{self.name}.label") for x in self.labels)
        if len(clean_labels) < 2 or len(set(clean_labels)) != len(clean_labels):
            raise ValueError(f"head {self.name!r}: require >= 2 unique labels")
        object.__setattr__(self, "labels", clean_labels)

        pos = tuple(_require_str(x, f"{self.name}.positive_label") for x in self.positive_labels)
        if any(x not in clean_labels for x in pos) or len(set(pos)) != len(pos):
            raise ValueError(f"head {self.name!r}: positive_labels must be unique members of labels")
        if len(pos) == len(clean_labels):
            raise ValueError(f"head {self.name!r}: positive_labels cannot include every label")
        object.__setattr__(self, "positive_labels", pos)

        object.__setattr__(self, "fp_cost", _require_positive(self.fp_cost, f"{self.name}.fp_cost"))
        object.__setattr__(self, "fn_cost", _require_positive(self.fn_cost, f"{self.name}.fn_cost"))

        if self.conditional_head is not None:
            _require_str(self.conditional_head, f"{self.name}.conditional_head")
            cond_lbls = tuple(_require_str(x, f"{self.name}.conditional_label") for x in self.conditional_labels)
            if not cond_lbls:
                raise ValueError(f"head {self.name!r}: conditional_labels required when conditional_head is set")
            object.__setattr__(self, "conditional_labels", cond_lbls)

    @property
    def bayes_threshold(self) -> float:
        return float(self.fp_cost / (self.fp_cost + self.fn_cost))

    @classmethod
    def from_obj(cls, raw: "HeadSpec | Mapping[str, Any]") -> "HeadSpec":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping) or "name" not in raw or "labels" not in raw:
            raise ValueError("HeadSpec must be an object containing 'name' and 'labels'")
        return cls(
            name=str(raw["name"]),
            labels=tuple(raw["labels"]),
            positive_labels=tuple(raw.get("positive_labels", ()) or ()),
            fp_cost=raw.get("fp_cost", 1.0),
            fn_cost=raw.get("fn_cost", 1.0),
            conditional_head=raw.get("conditional_head"),
            conditional_labels=tuple(raw.get("conditional_labels", ()) or ()),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "labels": list(self.labels),
            "positive_labels": list(self.positive_labels),
            "fp_cost": round(self.fp_cost, 6),
            "fn_cost": round(self.fn_cost, 6),
            "bayes_threshold": round(self.bayes_threshold, 6),
            "conditional_head": self.conditional_head,
            "conditional_labels": list(self.conditional_labels),
        }


@dataclass(frozen=True)
class CrossHeadRule:
    """Declarative joint incompatibility constraint between two heads."""

    head_a: str
    label_a: str
    head_b: str
    label_b: str
    code: str = "CROSS_HEAD_CONFLICT"
    penalty: float = 10.0

    def __post_init__(self) -> None:
        _require_str(self.head_a, "head_a")
        _require_str(self.label_a, "label_a")
        _require_str(self.head_b, "head_b")
        _require_str(self.label_b, "label_b")
        _require_str(self.code, "code")
        if self.head_a == self.head_b:
            raise ValueError("CrossHeadRule requires two distinct heads")
        object.__setattr__(self, "penalty", _require_positive(self.penalty, "penalty"))

    @classmethod
    def from_obj(cls, raw: "CrossHeadRule | Mapping[str, Any]") -> "CrossHeadRule":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise ValueError("CrossHeadRule must be an object")
        return cls(
            head_a=str(raw["head_a"]),
            label_a=str(raw["label_a"]),
            head_b=str(raw["head_b"]),
            label_b=str(raw["label_b"]),
            code=str(raw.get("code", "CROSS_HEAD_CONFLICT")),
            penalty=float(raw.get("penalty", 10.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "head_a": self.head_a,
            "label_a": self.label_a,
            "head_b": self.head_b,
            "label_b": self.label_b,
            "code": self.code,
            "penalty": round(self.penalty, 6),
        }


@dataclass(frozen=True)
class StatePreMaskRule:
    """Deterministic causal pre-mask vetoing a label when state feature breaches a physical bound."""

    head: str
    label: str
    feature: str
    op: str
    threshold: float
    code: str = "STATE_PREMASK_VETO"

    def __post_init__(self) -> None:
        _require_str(self.head, "head")
        _require_str(self.label, "label")
        _require_str(self.feature, "feature")
        _require_str(self.code, "code")
        if self.op not in ("<=", "<", ">=", ">", "=="):
            raise ValueError(f"Unsupported StatePreMaskRule op {self.op!r}")
        object.__setattr__(self, "threshold", _require_finite(self.threshold, "threshold"))

    def matches(self, features: Mapping[str, Any] | None) -> bool:
        if not isinstance(features, Mapping) or self.feature not in features:
            return False
        raw = features[self.feature]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return False
        val = float(raw)
        if not math.isfinite(val):
            return False
        if self.op == "<=":
            return val <= self.threshold
        if self.op == "<":
            return val < self.threshold
        if self.op == ">=":
            return val >= self.threshold
        if self.op == ">":
            return val > self.threshold
        return val == self.threshold

    @classmethod
    def from_obj(cls, raw: "StatePreMaskRule | Mapping[str, Any]") -> "StatePreMaskRule":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise ValueError("StatePreMaskRule must be an object")
        return cls(
            head=str(raw["head"]),
            label=str(raw["label"]),
            feature=str(raw["feature"]),
            op=str(raw["op"]),
            threshold=float(raw["threshold"]),
            code=str(raw.get("code", "STATE_PREMASK_VETO")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "head": self.head,
            "label": self.label,
            "feature": self.feature,
            "op": self.op,
            "threshold": round(self.threshold, 6),
            "code": self.code,
        }


def _normalize_head_probs(
    raw: Mapping[str, Any],
    labels: tuple[str, ...],
    *,
    floor: float = 1e-6,
) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ValueError("Head distribution must be a mapping of label -> probability")
    vals: dict[str, float] = {}
    for lbl in labels:
        v = _require_finite(raw.get(lbl, 0.0), f"prob[{lbl}]")
        if v < 0.0:
            raise ValueError(f"prob[{lbl}] must be >= 0, got {v}")
        vals[lbl] = max(floor, v)
    total = math.fsum(vals.values())
    if total <= 0.0:
        u = 1.0 / len(labels)
        return dict.fromkeys(labels, u)
    return {lbl: vals[lbl] / total for lbl in labels}


def _softmax_dict(logits: Mapping[str, float], labels: tuple[str, ...]) -> dict[str, float]:
    max_z = max(logits[lbl] for lbl in labels)
    exps = {lbl: math.exp(max(-60.0, min(60.0, logits[lbl] - max_z))) for lbl in labels}
    denom = math.fsum(exps.values())
    return {lbl: exps[lbl] / denom for lbl in labels}


def project_coherent_multi_head(
    raw_probs: Mapping[str, Mapping[str, Any]],
    head_specs: Sequence[HeadSpec | Mapping[str, Any]],
    *,
    state_features: Mapping[str, Any] | None = None,
    state_premasks: Sequence[StatePreMaskRule | Mapping[str, Any]] = (),
    cross_head_rules: Sequence[CrossHeadRule | Mapping[str, Any]] = (),
    damping_steps: int = 3,
    floor: float = 1e-6,
) -> tuple[dict[str, dict[str, float]], tuple[str, ...], tuple[str, ...]]:
    """Apply deterministic state pre-masks and resolve cross-head contradictions in log-space."""
    specs = _parse_unique_head_specs(head_specs)
    premasks = tuple(StatePreMaskRule.from_obj(r) for r in state_premasks)
    cross_rules = tuple(CrossHeadRule.from_obj(r) for r in cross_head_rules)
    spec_by_name = {s.name: s for s in specs}
    if not isinstance(raw_probs, Mapping):
        raise ValueError("raw_probs must be a mapping of head_name -> label probabilities")
    for s in specs:
        if s.name not in raw_probs:
            raise ValueError(f"Missing probability forecast for head {s.name!r}")

    probs: dict[str, dict[str, float]] = {
        s.name: _normalize_head_probs(raw_probs[s.name], s.labels, floor=floor)
        for s in specs
    }
    logits: dict[str, dict[str, float]] = {
        s.name: {lbl: math.log(max(floor, probs[s.name][lbl])) for lbl in s.labels}
        for s in specs
    }

    fired_premasks: list[str] = []
    vetoed_by_head: dict[str, set[str]] = defaultdict(set)
    for rule in premasks:
        if rule.head not in spec_by_name or rule.label not in spec_by_name[rule.head].labels:
            continue
        if rule.matches(state_features):
            # Never veto every label of a head.
            if len(vetoed_by_head[rule.head]) + 1 < len(spec_by_name[rule.head].labels):
                vetoed_by_head[rule.head].add(rule.label)
                logits[rule.head][rule.label] -= 18.0
                fired_premasks.append(rule.code)

    probs = {s.name: _softmax_dict(logits[s.name], s.labels) for s in specs}

    fired_cross: list[str] = []
    if cross_rules and damping_steps > 0:
        for _ in range(damping_steps):
            changed = False
            for rule in cross_rules:
                if (
                    rule.head_a not in spec_by_name
                    or rule.label_a not in spec_by_name[rule.head_a].labels
                    or rule.head_b not in spec_by_name
                    or rule.label_b not in spec_by_name[rule.head_b].labels
                ):
                    continue
                pa = probs[rule.head_a][rule.label_a]
                pb = probs[rule.head_b][rule.label_b]
                joint_cap = 0.02 * math.exp(-0.15 * max(0.0, rule.penalty - 5.0))
                if pa * pb <= joint_cap:
                    continue
                if rule.code not in fired_cross:
                    fired_cross.append(rule.code)
                # Exact Csiszár Minimum-KL I-Projection onto {p_A(la) * p_B(lb) <= joint_cap}:
                # leave already-coherent beliefs untouched, and when pa * pb > joint_cap, shift
                # ONLY the weaker conflicting marginal belief's log-odds to p_target = joint_cap / p_strong.
                kl_a = -math.log(max(1e-12, 1.0 - min(1.0 - 1e-12, pa)))
                kl_b = -math.log(max(1e-12, 1.0 - min(1.0 - 1e-12, pb)))
                if kl_a >= kl_b:
                    if len(vetoed_by_head[rule.head_b]) + 1 < len(spec_by_name[rule.head_b].labels):
                        p_target = max(floor, min(pb, joint_cap / max(pa, 1e-6)))
                        if p_target < pb - 1e-12:
                            old_lo = math.log(max(1e-12, pb) / max(1e-12, 1.0 - pb))
                            new_lo = math.log(p_target / max(1e-12, 1.0 - p_target))
                            logits[rule.head_b][rule.label_b] -= max(0.0, old_lo - new_lo)
                            probs[rule.head_b] = _softmax_dict(logits[rule.head_b], spec_by_name[rule.head_b].labels)
                            changed = True
                else:
                    if len(vetoed_by_head[rule.head_a]) + 1 < len(spec_by_name[rule.head_a].labels):
                        p_target = max(floor, min(pa, joint_cap / max(pb, 1e-6)))
                        if p_target < pa - 1e-12:
                            old_lo = math.log(max(1e-12, pa) / max(1e-12, 1.0 - pa))
                            new_lo = math.log(p_target / max(1e-12, 1.0 - p_target))
                            logits[rule.head_a][rule.label_a] -= max(0.0, old_lo - new_lo)
                            probs[rule.head_a] = _softmax_dict(logits[rule.head_a], spec_by_name[rule.head_a].labels)
                            changed = True
            if not changed:
                break

    return probs, tuple(dict.fromkeys(fired_premasks)), tuple(dict.fromkeys(fired_cross))


def _ece_10bin(conf_hit_pairs: Sequence[tuple[float, float]], bins: int = 10) -> float:
    if not conf_hit_pairs:
        return 0.0
    bucket_conf: list[list[float]] = [[] for _ in range(bins)]
    bucket_hit: list[list[float]] = [[] for _ in range(bins)]
    for conf, hit in conf_hit_pairs:
        idx = min(bins - 1, max(0, int(conf * bins)))
        bucket_conf[idx].append(conf)
        bucket_hit[idx].append(hit)
    n = len(conf_hit_pairs)
    ece = 0.0
    for c_vals, h_vals in zip(bucket_conf, bucket_hit):
        if c_vals:
            ece += (len(c_vals) / n) * abs(_mean(c_vals) - _mean(h_vals))
    return float(ece)


def _condition_is_satisfied(
    spec: HeadSpec,
    targets: Mapping[str, Any],
    by_name: Mapping[str, HeadSpec] | None = None,
) -> bool:
    seen: set[str] = set()
    cur: HeadSpec | None = spec
    while cur is not None and cur.conditional_head is not None:
        if cur.name in seen:
            raise ValueError(f"Cyclic conditional_head dependency involving {cur.name!r}")
        seen.add(cur.name)
        p_name = cur.conditional_head
        parent_val = targets.get(p_name)
        if parent_val is None or str(parent_val) not in cur.conditional_labels:
            return False
        cur = by_name.get(p_name) if by_name is not None else None
    return True


def _head_is_active(
    spec: HeadSpec,
    targets: Mapping[str, Any],
    by_name: Mapping[str, HeadSpec] | None = None,
) -> bool:
    if spec.name not in targets or targets[spec.name] is None:
        return False
    return _condition_is_satisfied(spec, targets, by_name)


def _transitive_active_prob(
    spec: HeadSpec,
    probs_map: Mapping[str, Mapping[str, float]],
    by_name: Mapping[str, HeadSpec],
) -> float:
    p_act = 1.0
    cur: HeadSpec | None = spec
    seen: set[str] = set()
    while cur is not None and cur.conditional_head is not None:
        if cur.name in seen:
            break
        seen.add(cur.name)
        p_name = cur.conditional_head
        if p_name not in probs_map:
            break
        parent_d = probs_map[p_name]
        p_act *= math.fsum(parent_d.get(cl, 0.0) for cl in cur.conditional_labels)
        cur = by_name.get(p_name)
    return p_act


def _parse_unique_head_specs(head_specs: Sequence[HeadSpec | Mapping[str, Any]]) -> tuple[HeadSpec, ...]:
    if not isinstance(head_specs, Sequence) or isinstance(head_specs, (str, bytes)):
        raise ValueError("head_specs must be a sequence of HeadSpec objects")
    specs = tuple(HeadSpec.from_obj(s) for s in head_specs)
    if not specs:
        raise ValueError("head_specs must be non-empty")
    seen: set[str] = set()
    for sp in specs:
        if sp.name in seen:
            raise ValueError(f"Duplicate HeadSpec name {sp.name!r}")
        seen.add(sp.name)
    return specs


def _validate_cross_rules_specs(
    specs: Sequence[HeadSpec],
    premasks: Sequence[StatePreMaskRule],
    cross_rules: Sequence[CrossHeadRule],
) -> None:
    by_name: dict[str, HeadSpec] = {}
    for sp in specs:
        if sp.name in by_name:
            raise ValueError(f"Duplicate HeadSpec name {sp.name!r}")
        by_name[sp.name] = sp
    for sp in specs:
        if sp.conditional_head is not None:
            if sp.conditional_head not in by_name:
                raise ValueError(
                    f"HeadSpec {sp.name!r} references unknown conditional_head {sp.conditional_head!r}"
                )
            parent_sp = by_name[sp.conditional_head]
            bad_cl = [cl for cl in sp.conditional_labels if cl not in parent_sp.labels]
            if bad_cl:
                raise ValueError(
                    f"HeadSpec {sp.name!r} conditional_labels {bad_cl!r} not in {parent_sp.name!r} labels"
                )
    for sp in specs:
        seen_c: set[str] = set()
        cur_c: HeadSpec | None = sp
        while cur_c is not None and cur_c.conditional_head is not None:
            if cur_c.name in seen_c:
                raise ValueError(f"Cyclic conditional_head dependency involving {cur_c.name!r}")
            seen_c.add(cur_c.name)
            cur_c = by_name.get(cur_c.conditional_head)
    for pm in premasks:
        if pm.head not in by_name or pm.label not in by_name[pm.head].labels:
            raise ValueError(f"StatePreMaskRule references unknown ({pm.head!r}, {pm.label!r})")
    for cr in cross_rules:
        if cr.head_a not in by_name or cr.label_a not in by_name[cr.head_a].labels:
            raise ValueError(f"CrossHeadRule references unknown ({cr.head_a!r}, {cr.label_a!r})")
        if cr.head_b not in by_name or cr.label_b not in by_name[cr.head_b].labels:
            raise ValueError(f"CrossHeadRule references unknown ({cr.head_b!r}, {cr.label_b!r})")


def _score_single_tier(
    eval_rows: Sequence[Mapping[str, Any]],
    specs: Sequence[HeadSpec],
    tier_key: str,
    cross_rules: Sequence[CrossHeadRule],
    disguise_slice: str,
) -> tuple[dict[str, Any], dict[str, list[float]], dict[str, list[float]]]:
    per_head_brier: dict[str, list[float]] = {s.name: [] for s in specs}
    per_head_logloss: dict[str, list[float]] = {s.name: [] for s in specs}
    per_head_top1: dict[str, list[float]] = {s.name: [] for s in specs}
    per_head_top2: dict[str, list[float]] = {s.name: [] for s in specs}
    per_head_ece_pairs: dict[str, list[tuple[float, float]]] = {s.name: [] for s in specs}
    per_head_argmax_cost: dict[str, list[float]] = {s.name: [] for s in specs if s.positive_labels}
    per_head_bayes_cost: dict[str, list[float]] = {s.name: [] for s in specs if s.positive_labels}

    disguised_brier: dict[str, list[float]] = {s.name: [] for s in specs}
    standard_brier: dict[str, list[float]] = {s.name: [] for s in specs}
    disguised_ece: dict[str, list[tuple[float, float]]] = {s.name: [] for s in specs}
    disguised_bayes_cost: dict[str, list[float]] = {s.name: [] for s in specs if s.positive_labels}
    decoy_hits = 0
    decoy_opportunities = 0

    contradictions = 0
    forbidden_masses: list[float] = []
    group_macro_brier: dict[str, list[float]] = defaultdict(list)
    group_total_bayes_cost: dict[str, list[float]] = defaultdict(list)

    spec_by_name = {s.name: s for s in specs}
    for idx, row in enumerate(eval_rows):
        tiers_map = row.get("tiers")
        raw_pred = (
            tiers_map[tier_key]
            if isinstance(tiers_map, Mapping) and tier_key in tiers_map
            else row.get(tier_key)
        )
        if not isinstance(raw_pred, Mapping):
            raise ValueError(f"eval record {idx} missing predictions for tier {tier_key!r}")
        targets = row.get("targets")
        if not isinstance(targets, Mapping):
            raise ValueError(f"eval record {idx} missing 'targets' mapping")

        gid = _require_group_id(row, idx)
        slices = {str(x) for x in (row.get("slices", ()) or ())}
        is_disguised = bool(row.get("is_disguised")) or (disguise_slice in slices)
        decoys = row.get("decoy_targets") if isinstance(row.get("decoy_targets"), Mapping) else {}

        norm_probs: dict[str, dict[str, float]] = {}
        top1_by_head: dict[str, str] = {}
        case_briers: list[float] = []
        case_bayes_costs: list[float] = []

        for spec in specs:
            dist = _normalize_head_probs(raw_pred[spec.name], spec.labels)
            norm_probs[spec.name] = dist
            ranked = sorted(spec.labels, key=lambda k: (-dist[k], k))
            top1_lbl = ranked[0]
            top1_by_head[spec.name] = top1_lbl

            if not _head_is_active(spec, targets, spec_by_name):
                continue
            truth = str(targets[spec.name])
            if truth not in spec.labels:
                raise ValueError(f"record {idx} head {spec.name!r} target {truth!r} not in {spec.labels}")

            brier = math.fsum((dist[k] - (1.0 if k == truth else 0.0)) ** 2 for k in spec.labels)
            ll = -math.log(max(1e-12, min(1.0, dist[truth])))
            hit1 = 1.0 if top1_lbl == truth else 0.0
            hit2 = 1.0 if truth in ranked[:2] else 0.0

            per_head_brier[spec.name].append(brier)
            per_head_logloss[spec.name].append(ll)
            per_head_top1[spec.name].append(hit1)
            per_head_top2[spec.name].append(hit2)
            per_head_ece_pairs[spec.name].append((dist[top1_lbl], hit1))
            case_briers.append(brier)

            if is_disguised:
                disguised_brier[spec.name].append(brier)
                disguised_ece[spec.name].append((dist[top1_lbl], hit1))
                decoy_lbl = decoys.get(spec.name)
                if isinstance(decoy_lbl, str) and decoy_lbl in spec.labels and decoy_lbl != truth:
                    decoy_opportunities += 1
                    if top1_lbl == decoy_lbl:
                        decoy_hits += 1
            else:
                standard_brier[spec.name].append(brier)

            if spec.positive_labels:
                actual_pos = truth in spec.positive_labels
                p_pos = math.fsum(dist[k] for k in spec.positive_labels)
                call_argmax = (top1_lbl in spec.positive_labels) or (p_pos >= 0.5)
                call_bayes = p_pos >= spec.bayes_threshold

                c_arg = (
                    spec.fp_cost if (call_argmax and not actual_pos)
                    else (spec.fn_cost if (actual_pos and not call_argmax) else 0.0)
                )
                c_bay = (
                    spec.fp_cost if (call_bayes and not actual_pos)
                    else (spec.fn_cost if (actual_pos and not call_bayes) else 0.0)
                )
                per_head_argmax_cost[spec.name].append(c_arg)
                per_head_bayes_cost[spec.name].append(c_bay)
                case_bayes_costs.append(c_bay)
                if is_disguised:
                    disguised_bayes_cost[spec.name].append(c_bay)

        if case_briers:
            group_macro_brier[gid].append(_mean(case_briers))
        if case_bayes_costs:
            group_total_bayes_cost[gid].append(math.fsum(case_bayes_costs))

        violated = False
        f_mass = 0.0
        for cr in cross_rules:
            pa = norm_probs[cr.head_a][cr.label_a]
            pb = norm_probs[cr.head_b][cr.label_b]
            f_mass += pa * pb
            if top1_by_head[cr.head_a] == cr.label_a and top1_by_head[cr.head_b] == cr.label_b:
                violated = True
        if violated:
            contradictions += 1
        forbidden_masses.append(f_mass)

    heads_out: dict[str, dict[str, Any]] = {}
    brier_vals: list[float] = []
    ll_vals: list[float] = []
    ece_vals: list[float] = []
    top1_vals: list[float] = []
    argmax_cost_sum = 0.0
    bayes_cost_sum = 0.0

    for spec in specs:
        h = spec.name
        h_brier = _mean(per_head_brier[h])
        h_ll = _mean(per_head_logloss[h])
        h_ece = _ece_10bin(per_head_ece_pairs[h])
        h_t1 = _mean(per_head_top1[h])
        h_t2 = _mean(per_head_top2[h])
        brier_vals.append(h_brier)
        ll_vals.append(h_ll)
        ece_vals.append(h_ece)
        top1_vals.append(h_t1)

        d_brier = _mean(disguised_brier[h]) if disguised_brier[h] else None
        s_brier = _mean(standard_brier[h]) if standard_brier[h] else None
        deg_ratio = (
            d_brier / max(1e-6, s_brier)
            if (d_brier is not None and s_brier is not None)
            else None
        )
        entry: dict[str, Any] = {
            "scored_count": len(per_head_brier[h]),
            "brier": round(h_brier, 6),
            "log_loss": round(h_ll, 6),
            "ece": round(h_ece, 6),
            "top1_accuracy": round(h_t1, 6),
            "top2_accuracy": round(h_t2, 6),
            "disguised_brier": round(d_brier, 6) if d_brier is not None else None,
            "standard_brier": round(s_brier, 6) if s_brier is not None else None,
            "disguise_degradation_ratio": round(deg_ratio, 6) if deg_ratio is not None else None,
            "disguised_ece": round(_ece_10bin(disguised_ece[h]), 6) if disguised_ece[h] else None,
        }
        if spec.positive_labels:
            ac = _mean(per_head_argmax_cost[h])
            bc = _mean(per_head_bayes_cost[h])
            argmax_cost_sum += ac
            bayes_cost_sum += bc
            entry.update(
                {
                    "bayes_threshold": round(spec.bayes_threshold, 6),
                    "argmax_cost": round(ac, 6),
                    "bayes_cost": round(bc, 6),
                    "cost_saved_by_bayes_cutoff": round(ac - bc, 6),
                    "disguised_bayes_cost": (
                        round(_mean(disguised_bayes_cost[h]), 6)
                        if disguised_bayes_cost[h]
                        else None
                    ),
                }
            )
        heads_out[h] = entry

    disg_all = [v for vals in disguised_brier.values() for v in vals]
    std_all = [v for vals in standard_brier.values() for v in vals]
    macro_disg = _mean(disg_all) if disg_all else None
    macro_std = _mean(std_all) if std_all else None
    macro_deg = (
        macro_disg / max(1e-6, macro_std)
        if (macro_disg is not None and macro_std is not None)
        else None
    )

    summary = {
        "eval_cases": len(eval_rows),
        "eval_groups": len(group_macro_brier),
        "macro_brier": round(_mean(brier_vals), 6),
        "macro_log_loss": round(_mean(ll_vals), 6),
        "macro_ece": round(_mean(ece_vals), 6),
        "macro_top1_accuracy": round(_mean(top1_vals), 6),
        "total_argmax_cost": round(argmax_cost_sum, 6),
        "total_bayes_cost": round(bayes_cost_sum, 6),
        "cost_saved_by_bayes_cutoff": round(argmax_cost_sum - bayes_cost_sum, 6),
        "cross_head_contradiction_rate": round(contradictions / max(1, len(eval_rows)), 6),
        "forbidden_joint_mass_mean": round(_mean(forbidden_masses), 6),
        "disguise_summary": {
            "disguised_eval_observations": len(disg_all),
            "macro_disguised_brier": round(macro_disg, 6) if macro_disg is not None else None,
            "macro_standard_brier": round(macro_std, 6) if macro_std is not None else None,
            "macro_degradation_ratio": round(macro_deg, 6) if macro_deg is not None else None,
            "decoy_trap_rate": (
                round(decoy_hits / decoy_opportunities, 6) if decoy_opportunities > 0 else None
            ),
        },
        "heads": heads_out,
    }
    return summary, dict(group_macro_brier), dict(group_total_bayes_cost)


@dataclass(frozen=True)
class MultiHeadBakeoffReport:
    verdict: str
    recommended_tier: str
    total_records: int
    eval_records: int
    train_group_count: int
    eval_group_count: int
    zero_group_leakage: bool
    guard_false_veto_rate: float
    guard_false_veto_ok: bool
    baseline_tier: str
    tier_summaries: dict[str, dict[str, Any]]
    lifts_vs_baseline: dict[str, dict[str, Any]]
    head_specs: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "recommended_tier": self.recommended_tier,
            "total_records": self.total_records,
            "eval_records": self.eval_records,
            "train_group_count": self.train_group_count,
            "eval_group_count": self.eval_group_count,
            "zero_group_leakage": self.zero_group_leakage,
            "guard_false_veto_rate": round(self.guard_false_veto_rate, 6),
            "guard_false_veto_ok": self.guard_false_veto_ok,
            "baseline_tier": self.baseline_tier,
            "tier_summaries": self.tier_summaries,
            "lifts_vs_baseline": self.lifts_vs_baseline,
            "head_specs": list(self.head_specs),
        }


def evaluate_multi_head_bakeoff(
    records: Sequence[Mapping[str, Any]],
    head_specs: Sequence[HeadSpec | Mapping[str, Any]],
    *,
    tier_keys: Sequence[str] = (),
    baseline_tier: str = "tier1_lookup",
    state_premasks: Sequence[StatePreMaskRule | Mapping[str, Any]] = (),
    cross_head_rules: Sequence[CrossHeadRule | Mapping[str, Any]] = (),
    disguise_slice: str = "disguised_look",
    max_false_veto_rate: float = 0.02,
    min_brier_lift: float = 0.005,
    bootstrap_rounds: int = 1000,
    seed: int = 17,
) -> MultiHeadBakeoffReport:
    """Compare multi-head cascade tiers on strictly group-disjoint evaluation groups."""
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("records must be a non-empty sequence")
    specs = tuple(HeadSpec.from_obj(s) for s in head_specs)
    if not specs:
        raise ValueError("head_specs must be non-empty")
    premasks = tuple(StatePreMaskRule.from_obj(r) for r in state_premasks)
    cross_rules = tuple(CrossHeadRule.from_obj(r) for r in cross_head_rules)
    _validate_cross_rules_specs(specs, premasks, cross_rules)

    eval_rows, eval_groups, train_groups, cohort_source = _select_eval_cohort(records)
    no_holdout_split = cohort_source == "train_exploratory"
    val_fallback_split = cohort_source == "val_fallback"

    # Guard false-veto audit against ground-truth observed labels across all records.
    false_vetoes = 0
    for row in records:
        targets = row.get("targets")
        if not isinstance(targets, Mapping):
            continue
        feats = row.get("features") if isinstance(row.get("features"), Mapping) else {}
        row_vetoed = False
        for pm in premasks:
            if pm.matches(feats) and targets.get(pm.head) == pm.label:
                row_vetoed = True
        for cr in cross_rules:
            if targets.get(cr.head_a) == cr.label_a and targets.get(cr.head_b) == cr.label_b:
                row_vetoed = True
        if row_vetoed:
            false_vetoes += 1
    false_veto_rate = false_vetoes / len(records)
    false_veto_ok = false_veto_rate <= max_false_veto_rate

    if not tier_keys:
        first_tiers = eval_rows[0].get("tiers")
        if not isinstance(first_tiers, Mapping) or not first_tiers:
            raise ValueError("Specify tier_keys or provide a non-empty 'tiers' mapping on records")
        inferred_tiers = tuple(str(k) for k in first_tiers.keys())
    else:
        inferred_tiers = tuple(_require_str(k, "tier_key") for k in tier_keys)

    if baseline_tier not in inferred_tiers:
        raise ValueError(f"baseline_tier {baseline_tier!r} must be in tier_keys {inferred_tiers}")

    tier_summaries: dict[str, dict[str, Any]] = {}
    brier_by_tier_group: dict[str, dict[str, list[float]]] = {}
    cost_by_tier_group: dict[str, dict[str, list[float]]] = {}

    for t_key in inferred_tiers:
        t_sum, g_brier, g_cost = _score_single_tier(
            eval_rows, specs, t_key, cross_rules, disguise_slice
        )
        tier_summaries[t_key] = t_sum
        brier_by_tier_group[t_key] = g_brier
        cost_by_tier_group[t_key] = g_cost

    base_g_brier = brier_by_tier_group[baseline_tier]
    base_g_cost = cost_by_tier_group[baseline_tier]
    lifts: dict[str, dict[str, Any]] = {}

    for idx, t_key in enumerate(inferred_tiers):
        diff_brier = {
            g: [_mean(base_g_brier[g]) - _mean(brier_by_tier_group[t_key][g])]
            for g in sorted(base_g_brier)
            if g in brier_by_tier_group[t_key]
        }
        diff_cost = {
            g: [_mean(base_g_cost[g]) - _mean(cost_by_tier_group[t_key][g])]
            for g in sorted(base_g_cost)
            if g in cost_by_tier_group[t_key]
        }
        b_ci = _group_bootstrap_ci(diff_brier, rounds=bootstrap_rounds, seed=seed + idx)
        c_ci = _group_bootstrap_ci(diff_cost, rounds=bootstrap_rounds, seed=seed + 100 + idx)
        lifts[t_key] = {
            "macro_brier_lift_ci95": list(b_ci),
            "total_bayes_cost_lift_ci95": list(c_ci),
            "contradiction_reduction": round(
                tier_summaries[baseline_tier]["cross_head_contradiction_rate"]
                - tier_summaries[t_key]["cross_head_contradiction_rate"],
                6,
            ),
        }

    # Occam promotion rule: require guard false-veto <= limit, zero/lowest contradiction rate,
    # and cluster-bootstrap lower CI > min_brier_lift over baseline.
    if not false_veto_ok:
        verdict = "BLOCK_OVER_ZEALOUS_MULTI_HEAD_GUARD"
        recommended = baseline_tier
    else:
        has_asymmetric_head = any(bool(s.positive_labels) and s.fp_cost != s.fn_cost for s in specs)
        best_tier = baseline_tier

        def _tier_objective(t_name: str) -> tuple[float, float, float]:
            ts = tier_summaries[t_name]
            # Lexicographic priority: lowest contradiction rate, then combined Brier + asymmetric Bayes cost + ECE, then forbidden joint mass.
            cost_term = 0.25 * ts["total_bayes_cost"] if has_asymmetric_head else 0.0
            return (
                round(ts["cross_head_contradiction_rate"], 4),
                ts["macro_brier"] + cost_term + 0.15 * ts["macro_ece"],
                ts["forbidden_joint_mass_mean"],
            )

        best_obj = _tier_objective(baseline_tier)
        for t_key in inferred_tiers:
            if t_key == baseline_tier:
                continue
            b_ci = lifts[t_key]["macro_brier_lift_ci95"]
            c_ci = lifts[t_key]["total_bayes_cost_lift_ci95"]
            contrad = tier_summaries[t_key]["cross_head_contradiction_rate"]
            base_contrad = tier_summaries[baseline_tier]["cross_head_contradiction_rate"]
            cand_obj = _tier_objective(t_key)
            if (
                b_ci[0] >= min_brier_lift
                and c_ci[0] >= -1e-6
                and contrad <= base_contrad + 1e-9
                and cand_obj < best_obj
            ):
                best_tier = t_key
                best_obj = cand_obj

        if no_holdout_split:
            verdict = "EXPLORATORY_NO_HOLDOUT_SPLIT"
            recommended = baseline_tier
        elif best_tier == baseline_tier:
            verdict = "KEEP_EMPIRICAL_LOOKUP_BASELINE"
            recommended = baseline_tier
        elif val_fallback_split:
            verdict = "EXPLORATORY_VAL_SPLIT_ONLY"
            recommended = best_tier
        else:
            deg = tier_summaries[best_tier]["disguise_summary"]["macro_degradation_ratio"]
            if deg is not None and deg >= 1.35:
                verdict = "PROMOTE_WITH_DISGUISE_POSTTRAIN_WARNING"
            else:
                verdict = "PROMOTE_COHERENT_MULTI_HEAD_SPECIALIST"
            recommended = best_tier

    return MultiHeadBakeoffReport(
        verdict=verdict,
        recommended_tier=recommended,
        total_records=len(records),
        eval_records=len(eval_rows),
        train_group_count=len(train_groups),
        eval_group_count=len(eval_groups),
        zero_group_leakage=True,
        guard_false_veto_rate=false_veto_rate,
        guard_false_veto_ok=false_veto_ok,
        baseline_tier=baseline_tier,
        tier_summaries=tier_summaries,
        lifts_vs_baseline=lifts,
        head_specs=tuple(s.to_dict() for s in specs),
    )


@dataclass(frozen=True)
class MultiHeadPostTrainCalibrator:
    """Leak-free post-trained disguise-residual logit corrector and per-head temperature scaler."""

    head_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    feature_means: tuple[float, ...]
    feature_stds: tuple[float, ...]
    weights_by_head: dict[str, dict[str, tuple[float, ...]]]
    biases_by_head: dict[str, dict[str, float]]
    temperatures_by_head: dict[str, float]
    mined_hard_negatives: int
    train_groups: int
    val_groups: int

    def _standardize(self, features: Mapping[str, Any]) -> list[float]:
        return [
            (float(features.get(f, 0.0) or 0.0) - m) / s
            for f, m, s in zip(self.feature_names, self.feature_means, self.feature_stds)
        ]

    def predict_one(
        self,
        base_probs: Mapping[str, Mapping[str, Any]],
        features: Mapping[str, Any],
        head_specs: Sequence[HeadSpec | Mapping[str, Any]],
        *,
        state_premasks: Sequence[StatePreMaskRule | Mapping[str, Any]] = (),
        cross_head_rules: Sequence[CrossHeadRule | Mapping[str, Any]] = (),
    ) -> dict[str, dict[str, float]]:
        specs = tuple(HeadSpec.from_obj(s) for s in head_specs)
        feat_vec = self._standardize(features)
        adjusted: dict[str, dict[str, float]] = {}
        for spec in specs:
            dist = _normalize_head_probs(base_probs[spec.name], spec.labels)
            temp = self.temperatures_by_head.get(spec.name, 1.0)
            w_map = self.weights_by_head[spec.name]
            b_map = self.biases_by_head[spec.name]
            logits: dict[str, float] = {}
            for lbl in spec.labels:
                w_vec = w_map[lbl]
                delta = b_map[lbl] + math.fsum(w * x for w, x in zip(w_vec, feat_vec))
                logits[lbl] = (math.log(max(1e-6, dist[lbl])) + delta) / temp
            adjusted[spec.name] = _softmax_dict(logits, spec.labels)
        coherent, _, _ = project_coherent_multi_head(
            adjusted,
            specs,
            state_features=features,
            state_premasks=state_premasks,
            cross_head_rules=cross_head_rules,
        )
        return coherent

    def to_dict(self) -> dict[str, Any]:
        return {
            "head_names": list(self.head_names),
            "feature_names": list(self.feature_names),
            "temperatures_by_head": {k: round(v, 6) for k, v in self.temperatures_by_head.items()},
            "head_log_scales": {
                k: round(-math.log(v), 6) for k, v in self.temperatures_by_head.items()
            },
            "mined_hard_negatives": self.mined_hard_negatives,
            "train_groups": self.train_groups,
            "val_groups": self.val_groups,
        }


def fit_multi_head_posttrain_calibrator(
    records: Sequence[Mapping[str, Any]],
    head_specs: Sequence[HeadSpec | Mapping[str, Any]],
    *,
    source_tier: str,
    feature_names: Sequence[str],
    disguise_slice: str = "disguised_look",
    hard_negative_boost: float = 2.5,
    l2_reg: float = 0.25,
    lr: float = 0.22,
    steps: int = 90,
) -> MultiHeadPostTrainCalibrator:
    """Fit counterfactual disguise-residual weights on train groups and temperatures on val groups."""
    specs = tuple(HeadSpec.from_obj(s) for s in head_specs)
    feats = tuple(_require_str(f, "feature_name") for f in feature_names)
    if not feats:
        raise ValueError("feature_names must be non-empty")

    train_rows: list[Mapping[str, Any]] = []
    val_rows: list[Mapping[str, Any]] = []
    train_groups: set[str] = set()
    val_groups: set[str] = set()

    has_explicit_splits = _has_any_split_field(records)
    for idx, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"record {idx} must be a mapping")
        gid = _require_group_id(row, idx)
        if not has_explicit_splits:
            bucket = "train"
        else:
            bucket = _normalize_split_bucket(row.get("split"), idx, has_explicit_splits=True)
        if bucket == "test":
            raise ValueError("Holdout/test rows cannot be passed into fit_multi_head_posttrain_calibrator")
        if bucket == "val":
            val_rows.append(row)
            val_groups.add(gid)
        else:
            train_rows.append(row)
            train_groups.add(gid)

    if train_groups & val_groups:
        raise ValueError("Leakage between train and val groups in post-training calibrator")
    if not train_rows:
        raise ValueError("fit_multi_head_posttrain_calibrator requires non-empty training rows")
    if not val_rows:
        val_rows = train_rows

    # Fit feature standardization strictly on train_rows (scale-invariant gradients).
    feat_means_list: list[float] = []
    feat_stds_list: list[float] = []
    for f in feats:
        col_vals = [
            float((r.get("features") or {}).get(f, 0.0) or 0.0)
            for r in train_rows
            if isinstance(r.get("features"), Mapping)
        ]
        m_f = _mean(col_vals)
        var_f = _mean([(v - m_f) ** 2 for v in col_vals]) if col_vals else 0.0
        s_f = math.sqrt(var_f)
        feat_means_list.append(m_f)
        feat_stds_list.append(s_f if s_f > 1e-6 else 1.0)
    feat_means = tuple(feat_means_list)
    feat_stds = tuple(feat_stds_list)

    def _std_vec(raw_f: Mapping[str, Any]) -> list[float]:
        return [
            (float(raw_f.get(f, 0.0) or 0.0) - m_f) / s_f
            for f, m_f, s_f in zip(feats, feat_means, feat_stds)
        ]

    def _get_tier_probs(row: Mapping[str, Any], h_spec: HeadSpec) -> dict[str, float]:
        tiers = row.get("tiers")
        src = tiers[source_tier] if isinstance(tiers, Mapping) and source_tier in tiers else row[source_tier]
        return _normalize_head_probs(src[h_spec.name], h_spec.labels)

    spec_by_name = {s.name: s for s in specs}
    weights_by_head: dict[str, dict[str, tuple[float, ...]]] = {}
    biases_by_head: dict[str, dict[str, float]] = {}
    temps_by_head: dict[str, float] = {}
    mined_count = 0

    for spec in specs:
        d = len(feats)
        w: dict[str, list[float]] = {lbl: [0.0] * d for lbl in spec.labels}
        b: dict[str, float] = dict.fromkeys(spec.labels, 0.0)

        active_train: list[tuple[list[float], dict[str, float], str, float]] = []
        for row in train_rows:
            targets = row.get("targets")
            if not isinstance(targets, Mapping) or not _head_is_active(spec, targets, spec_by_name):
                continue
            truth = str(targets[spec.name])
            base_dist = _get_tier_probs(row, spec)
            base_logits = {lbl: math.log(max(1e-6, base_dist[lbl])) for lbl in spec.labels}
            raw_f = row.get("features") if isinstance(row.get("features"), Mapping) else {}
            x_vec = _std_vec(raw_f)

            slices = {str(s) for s in (row.get("slices", ()) or ())}
            is_disg = bool(row.get("is_disguised")) or (disguise_slice in slices)
            top1_base = max(spec.labels, key=lambda k: base_dist[k])
            is_hard_neg = is_disg and (top1_base != truth or base_dist[truth] < 0.55)
            if is_hard_neg:
                mined_count += 1
            sample_w = hard_negative_boost if is_hard_neg else 1.0
            if spec.positive_labels and truth in spec.positive_labels and spec.fn_cost > spec.fp_cost:
                sample_w *= min(2.0, math.sqrt(spec.fn_cost / spec.fp_cost))
            active_train.append((x_vec, base_logits, truth, sample_w))

        if active_train:
            total_w = math.fsum(sw for _, _, _, sw in active_train)
            for _ in range(steps):
                grad_w = {lbl: [0.0] * d for lbl in spec.labels}
                grad_b = dict.fromkeys(spec.labels, 0.0)
                for x_vec, base_logits, truth, sw in active_train:
                    cur_logits = {
                        lbl: base_logits[lbl] + b[lbl] + math.fsum(w[lbl][j] * x_vec[j] for j in range(d))
                        for lbl in spec.labels
                    }
                    probs = _softmax_dict(cur_logits, spec.labels)
                    for lbl in spec.labels:
                        err = (probs[lbl] - (1.0 if lbl == truth else 0.0)) * (sw / total_w)
                        grad_b[lbl] += err
                        for j in range(d):
                            grad_w[lbl][j] += err * x_vec[j]
                for lbl in spec.labels:
                    b[lbl] -= lr * (grad_b[lbl] + 0.02 * l2_reg * b[lbl])
                    for j in range(d):
                        w[lbl][j] -= lr * (grad_w[lbl][j] + l2_reg * w[lbl][j])

        weights_by_head[spec.name] = {lbl: tuple(vals) for lbl, vals in w.items()}
        biases_by_head[spec.name] = dict(b)

        # Per-head temperature search on held-out val groups minimizing NLL.
        val_logits_truth: list[tuple[dict[str, float], str]] = []
        for row in val_rows:
            targets = row.get("targets")
            if not isinstance(targets, Mapping) or not _head_is_active(spec, targets, spec_by_name):
                continue
            truth = str(targets[spec.name])
            base_dist = _get_tier_probs(row, spec)
            raw_f = row.get("features") if isinstance(row.get("features"), Mapping) else {}
            x_vec = _std_vec(raw_f)
            unscaled = {
                lbl: math.log(max(1e-6, base_dist[lbl]))
                + b[lbl]
                + math.fsum(w[lbl][j] * x_vec[j] for j in range(d))
                for lbl in spec.labels
            }
            val_logits_truth.append((unscaled, truth))

        best_temp = 1.0
        if val_logits_truth:
            best_nll = float("inf")
            for step_i in range(45, 225, 5):
                cand_t = step_i / 100.0
                nll = 0.0
                for unscaled, truth in val_logits_truth:
                    scaled = {lbl: unscaled[lbl] / cand_t for lbl in spec.labels}
                    p_t = _softmax_dict(scaled, spec.labels)[truth]
                    nll -= math.log(max(1e-12, p_t))
                if nll < best_nll:
                    best_nll = nll
                    best_temp = cand_t
        temps_by_head[spec.name] = best_temp

    return MultiHeadPostTrainCalibrator(
        head_names=tuple(s.name for s in specs),
        feature_names=feats,
        feature_means=feat_means,
        feature_stds=feat_stds,
        weights_by_head=weights_by_head,
        biases_by_head=biases_by_head,
        temperatures_by_head=temps_by_head,
        mined_hard_negatives=mined_count,
        train_groups=len(train_groups),
        val_groups=len(val_groups),
    )


def export_multi_head_posttrain_bundle(
    records: Sequence[Mapping[str, Any]],
    head_specs: Sequence[HeadSpec | Mapping[str, Any]],
    *,
    candidate_tiers: Sequence[str],
    selected_tier: str,
    baseline_tier: str = "tier1_lookup",
    before_tier: str | None = None,
    disguise_slice: str = "disguised_look",
) -> dict[str, list[dict[str, Any]]]:
    """Convert multi-head tier records into canonical ``posttrain_foundry`` JSONL tables."""
    specs = tuple(HeadSpec.from_obj(s) for s in head_specs)
    spec_by_name = {s.name: s for s in specs}
    cand_tiers = tuple(_require_str(t, "candidate_tier") for t in candidate_tiers)
    if len(cand_tiers) < 2:
        raise ValueError("Provide >= 2 candidate_tiers to export Pass@K rollouts")
    prior_tier = before_tier or cand_tiers[0]

    rollout_rows: list[dict[str, Any]] = []
    before_probe: list[dict[str, Any]] = []
    after_probe: list[dict[str, Any]] = []
    repair_pairs: list[dict[str, Any]] = []

    def _case_loss(row: Mapping[str, Any], tier_name: str) -> tuple[float, dict[str, str]]:
        tiers = row["tiers"]
        pred = tiers[tier_name]
        targets = row["targets"]
        losses: list[float] = []
        top1s: dict[str, str] = {}
        for spec in specs:
            dist = _normalize_head_probs(pred[spec.name], spec.labels)
            top1s[spec.name] = max(spec.labels, key=lambda k: dist[k])
            if not _head_is_active(spec, targets, spec_by_name):
                continue
            truth = str(targets[spec.name])
            brier = math.fsum((dist[k] - (1.0 if k == truth else 0.0)) ** 2 for k in spec.labels)
            weight = (spec.fn_cost / spec.fp_cost) if (spec.positive_labels and truth in spec.positive_labels) else 1.0
            losses.append(brier * min(2.0, math.sqrt(weight)))
        return (_mean(losses), top1s)

    has_explicit_splits = _has_any_split_field(records)
    for idx, row in enumerate(records):
        case_id = str(row.get("case_id", f"mh_{idx:04d}"))
        gid = _require_group_id(row, idx)
        if has_explicit_splits:
            _normalize_split_bucket(row.get("split"), idx, has_explicit_splits=True)
            split = str(row["split"]).strip()
        else:
            split = "train"
        slices = [str(s) for s in (row.get("slices", ()) or ())]
        if bool(row.get("is_disguised")) and disguise_slice not in slices:
            slices.append(disguise_slice)

        cand_losses: list[float] = []
        top1_by_tier: dict[str, dict[str, str]] = {}
        for t_name in cand_tiers:
            loss_val, t1_map = _case_loss(row, t_name)
            cand_losses.append(round(loss_val, 6))
            top1_by_tier[t_name] = t1_map

        sel_loss, sel_top1 = _case_loss(row, selected_tier)
        base_loss, _ = _case_loss(row, baseline_tier)
        bef_loss, bef_top1 = _case_loss(row, prior_tier)

        rollout_rows.append(
            {
                "case_id": case_id,
                "group_id": gid,
                "split": split,
                "slices": slices,
                "candidate_ids": list(cand_tiers),
                "candidate_losses": cand_losses,
                "selected_loss": round(sel_loss, 6),
                "baseline_loss": round(base_loss, 6),
            }
        )
        if split.lower() not in _TRAIN_SPLITS:
            before_probe.append(
                {
                    "case_id": case_id,
                    "group_id": gid,
                    "slices": slices,
                    "selected_loss": round(bef_loss, 6),
                }
            )
            after_probe.append(
                {
                    "case_id": case_id,
                    "group_id": gid,
                    "slices": slices,
                    "selected_loss": round(sel_loss, 6),
                }
            )

        if split.lower() in (_TRAIN_SPLITS | _VAL_SPLITS) and (bef_loss - sel_loss) >= 0.05:
            changed_heads = [
                {
                    "head": s.name,
                    "failed_surface_pick": bef_top1[s.name],
                    "repaired_causal_pick": sel_top1[s.name],
                    "verified_target": row["targets"].get(s.name),
                }
                for s in specs
                if _head_is_active(s, row["targets"], spec_by_name)
                and bef_top1[s.name] != sel_top1[s.name]
                and sel_top1[s.name] == row["targets"].get(s.name)
            ]
            if changed_heads:
                repair_pairs.append(
                    {
                        "case_id": case_id,
                        "group_id": gid,
                        "split": split,
                        "slices": slices,
                        "loss_before": round(bef_loss, 6),
                        "loss_after": round(sel_loss, 6),
                        "loss_gain": round(bef_loss - sel_loss, 6),
                        "head_repairs": changed_heads,
                    }
                )

    return {
        "rollout_records": rollout_rows,
        "before_probe": before_probe,
        "after_probe": after_probe,
        "counterfactual_repairs": repair_pairs,
    }


@dataclass(frozen=True)
class ObservationBundleReport:
    eval_cases: int
    eval_groups: int
    ordered_stages: tuple[str, ...]
    stage_metrics: dict[str, dict[str, Any]]
    incremental_pricing: tuple[dict[str, Any], ...]
    total_brier_gain_ci95: tuple[float, float, float]
    total_cost_gain_ci95: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_cases": self.eval_cases,
            "eval_groups": self.eval_groups,
            "ordered_stages": list(self.ordered_stages),
            "stage_metrics": self.stage_metrics,
            "incremental_pricing": list(self.incremental_pricing),
            "total_brier_gain_ci95": list(self.total_brier_gain_ci95),
            "total_cost_gain_ci95": list(self.total_cost_gain_ci95),
        }


def price_observation_bundles(
    records: Sequence[Mapping[str, Any]],
    head_specs: Sequence[HeadSpec | Mapping[str, Any]],
    *,
    ordered_stages: Sequence[str],
    stage_labels: Mapping[str, str] | None = None,
    disguise_slice: str = "disguised_look",
    bootstrap_rounds: int = 1000,
    seed: int = 23,
) -> ObservationBundleReport:
    """Price marginal Brier, Log-Loss, and asymmetric cost gains across incremental observation bundles."""
    if not records:
        raise ValueError("records must be non-empty")
    specs = tuple(HeadSpec.from_obj(s) for s in head_specs)
    stages = tuple(_require_str(st, "stage") for st in ordered_stages)
    if len(stages) < 2 or len(set(stages)) != len(stages):
        raise ValueError("ordered_stages must contain >= 2 unique stage keys")

    eval_rows, _, _, cohort_source = _select_eval_cohort(records)

    # Normalize stage container: allow predictions under row["observation_stages"][st] or row["tiers"][st] or row[st].
    adapted_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(eval_rows):
        obs_map = r.get("observation_stages")
        tiers_map = r.get("tiers")
        merged_tiers: dict[str, Any] = {}
        for st in stages:
            if isinstance(obs_map, Mapping) and st in obs_map:
                merged_tiers[st] = obs_map[st]
            elif isinstance(tiers_map, Mapping) and st in tiers_map:
                merged_tiers[st] = tiers_map[st]
            elif st in r:
                merged_tiers[st] = r[st]
            else:
                raise ValueError(f"record {idx} missing observation stage {st!r}")
        adapted_rows.append({**r, "tiers": merged_tiers})

    stage_metrics: dict[str, dict[str, Any]] = {}
    g_brier_by_stage: dict[str, dict[str, list[float]]] = {}
    g_cost_by_stage: dict[str, dict[str, list[float]]] = {}

    for st in stages:
        s_sum, g_brier, g_cost = _score_single_tier(adapted_rows, specs, st, (), disguise_slice)
        stage_metrics[st] = s_sum
        g_brier_by_stage[st] = g_brier
        g_cost_by_stage[st] = g_cost

    increments: list[dict[str, Any]] = []
    for step_idx in range(1, len(stages)):
        prev_st = stages[step_idx - 1]
        curr_st = stages[step_idx]
        g_b_diff = {
            g: [_mean(g_brier_by_stage[prev_st][g]) - _mean(g_brier_by_stage[curr_st][g])]
            for g in sorted(g_brier_by_stage[prev_st])
            if g in g_brier_by_stage[curr_st]
        }
        g_c_diff = {
            g: [_mean(g_cost_by_stage[prev_st][g]) - _mean(g_cost_by_stage[curr_st][g])]
            for g in sorted(g_cost_by_stage[prev_st])
            if g in g_cost_by_stage[curr_st]
        }
        b_ci = _group_bootstrap_ci(g_b_diff, rounds=bootstrap_rounds, seed=seed + step_idx)
        c_ci = _group_bootstrap_ci(g_c_diff, rounds=bootstrap_rounds, seed=seed + 50 + step_idx)

        if cohort_source == "train_exploratory":
            verdict = "EXPLORATORY_IN_SAMPLE"
        elif b_ci[0] > 0.0:
            verdict = "SIGNIFICANT_GAIN"
        elif b_ci[2] < 0.0:
            verdict = "HARMFUL_OBSERVATION"
        elif b_ci[1] > 0.001:
            verdict = "POSITIVE_POINT_GAIN"
        else:
            verdict = "NEUTRAL_OR_REDUNDANT"

        head_deltas = {
            s.name: round(
                stage_metrics[prev_st]["heads"][s.name]["brier"]
                - stage_metrics[curr_st]["heads"][s.name]["brier"],
                6,
            )
            for s in specs
        }
        increments.append(
            {
                "from_stage": prev_st,
                "to_stage": curr_st,
                "added_bundle": (
                    stage_labels[curr_st]
                    if isinstance(stage_labels, Mapping) and curr_st in stage_labels
                    else curr_st
                ),
                "marginal_brier_gain_ci95": list(b_ci),
                "marginal_log_loss_gain": round(
                    stage_metrics[prev_st]["macro_log_loss"] - stage_metrics[curr_st]["macro_log_loss"],
                    6,
                ),
                "marginal_bayes_cost_gain_ci95": list(c_ci),
                "per_head_brier_gain": head_deltas,
                "verdict": verdict,
            }
        )

    first_st, last_st = stages[0], stages[-1]
    tot_b_diff = {
        g: [_mean(g_brier_by_stage[first_st][g]) - _mean(g_brier_by_stage[last_st][g])]
        for g in sorted(g_brier_by_stage[first_st])
        if g in g_brier_by_stage[last_st]
    }
    tot_c_diff = {
        g: [_mean(g_cost_by_stage[first_st][g]) - _mean(g_cost_by_stage[last_st][g])]
        for g in sorted(g_cost_by_stage[first_st])
        if g in g_cost_by_stage[last_st]
    }

    return ObservationBundleReport(
        eval_cases=len(adapted_rows),
        eval_groups=len(g_brier_by_stage[first_st]),
        ordered_stages=stages,
        stage_metrics=stage_metrics,
        incremental_pricing=tuple(increments),
        total_brier_gain_ci95=_group_bootstrap_ci(tot_b_diff, rounds=bootstrap_rounds, seed=seed + 99),
        total_cost_gain_ci95=_group_bootstrap_ci(tot_c_diff, rounds=bootstrap_rounds, seed=seed + 199),
    )


def build_demo_multi_head_payload(seed: int = 17) -> dict[str, Any]:
    """Build a domain-neutral 3-head coupled decision dataset with disguised states and observation ladder."""
    rng = random.Random(seed)
    head_specs = [
        HeadSpec("mode_family", ("direct", "staged", "buffered"), (), 1.0, 1.0),
        HeadSpec("surge_alert", ("surge_active", "standard_load", "idle_drop"), ("surge_active",), 1.0, 3.5),
        HeadSpec("route_corridor", ("north_fast", "central_mesh", "deep_express"), (), 1.0, 1.0),
    ]
    premasks = [
        StatePreMaskRule("route_corridor", "deep_express", "headroom_span", "<=", 5.0, "SPAN_CEILING_VETO"),
    ]
    cross_rules = [
        CrossHeadRule("surge_alert", "idle_drop", "mode_family", "buffered", "IDLE_BUFFER_CONFLICT", 10.0),
        CrossHeadRule("mode_family", "buffered", "route_corridor", "deep_express", "BUFFER_EXPRESS_CONFLICT", 10.0),
    ]

    records: list[dict[str, Any]] = []
    for g_idx in range(36):
        gid = f"episode_grp_{g_idx:02d}"
        split = "train" if g_idx < 18 else ("val" if g_idx < 24 else "test")
        for c_idx in range(4):
            span = 4.0 if c_idx == 3 else float(12 + (c_idx * 6))
            disguised = (c_idx == 1)
            surface_load = 0.86 if disguised else (0.82 if c_idx == 2 else 0.24)
            late_relief_tell = 0.90 if disguised else 0.10
            motion_cue = 1.0 if (c_idx in (1, 2)) else 0.0

            if disguised:
                t_surge = "idle_drop"
                t_mode = "staged"
                t_corr = "central_mesh"
                decoys = {"surge_alert": "surge_active", "mode_family": "buffered"}
            elif c_idx == 2:
                t_surge = "surge_active"
                t_mode = "buffered"
                t_corr = "north_fast"
                decoys = {}
            elif span <= 5.0:
                t_surge = "standard_load"
                t_mode = "direct"
                t_corr = "north_fast"
                decoys = {}
            else:
                t_surge = "standard_load"
                t_mode = "direct"
                t_corr = "deep_express" if rng.random() < 0.65 else "central_mesh"
                decoys = {}

            tier1 = {
                "mode_family": {"direct": 0.45, "staged": 0.30, "buffered": 0.25},
                "surge_alert": {"surge_active": 0.30, "standard_load": 0.50, "idle_drop": 0.20},
                "route_corridor": {"north_fast": 0.36, "central_mesh": 0.34, "deep_express": 0.30},
            }
            # Surface-only specialist gets fooled by disguised high surface_load AND emits cross-head contradiction.
            if disguised:
                tier2 = {
                    "mode_family": {"direct": 0.15, "staged": 0.25, "buffered": 0.60},
                    "surge_alert": {"surge_active": 0.68, "standard_load": 0.20, "idle_drop": 0.12},
                    "route_corridor": {"north_fast": 0.20, "central_mesh": 0.25, "deep_express": 0.55},
                }
            elif c_idx == 2:
                tier2 = {
                    "mode_family": {"direct": 0.18, "staged": 0.22, "buffered": 0.60},
                    "surge_alert": {"surge_active": 0.66, "standard_load": 0.24, "idle_drop": 0.10},
                    "route_corridor": {"north_fast": 0.62, "central_mesh": 0.24, "deep_express": 0.14},
                }
            else:
                tier2 = {
                    "mode_family": {"direct": 0.64, "staged": 0.24, "buffered": 0.12},
                    "surge_alert": {"surge_active": 0.12, "standard_load": 0.74, "idle_drop": 0.14},
                    "route_corridor": (
                        {"north_fast": 0.60, "central_mesh": 0.28, "deep_express": 0.12}
                        if span <= 5.0
                        else {"north_fast": 0.16, "central_mesh": 0.30, "deep_express": 0.54}
                    ),
                }

            raw_tier3 = {
                "mode_family": (
                    {"direct": 0.14, "staged": 0.76, "buffered": 0.10}
                    if disguised
                    else tier2["mode_family"]
                ),
                "surge_alert": (
                    {"surge_active": 0.10, "standard_load": 0.18, "idle_drop": 0.72}
                    if disguised
                    else tier2["surge_alert"]
                ),
                "route_corridor": (
                    {"north_fast": 0.18, "central_mesh": 0.72, "deep_express": 0.10}
                    if disguised
                    else (
                        {"north_fast": 0.72, "central_mesh": 0.27, "deep_express": 0.01}
                        if span <= 5.0
                        else tier2["route_corridor"]
                    )
                ),
            }
            feats = {
                "headroom_span": span,
                "surface_load": surface_load,
                "late_relief_tell": late_relief_tell,
                "motion_cue": motion_cue,
            }
            tier3, _, _ = project_coherent_multi_head(
                raw_tier3,
                head_specs,
                state_features=feats,
                state_premasks=premasks,
                cross_head_rules=cross_rules,
            )

            records.append(
                {
                    "case_id": f"{gid}_c{c_idx}",
                    "group_id": gid,
                    "split": split,
                    "is_disguised": disguised,
                    "slices": ["disguised_look"] if disguised else ["standard_look"],
                    "features": feats,
                    "targets": {
                        "mode_family": t_mode,
                        "surge_alert": t_surge,
                        "route_corridor": t_corr,
                    },
                    "decoy_targets": decoys,
                    "tiers": {
                        "tier1_lookup": tier1,
                        "tier2_surface_specialist": tier2,
                        "tier3_coherent_posttrained": tier3,
                    },
                    "observation_stages": {
                        "stage0_base": tier1,
                        "stage1_plus_surface": tier2,
                        "stage2_plus_relief_and_motion": tier3,
                    },
                }
            )

    return {
        "head_specs": [s.to_dict() for s in head_specs],
        "state_premasks": [r.to_dict() for r in premasks],
        "cross_head_rules": [r.to_dict() for r in cross_rules],
        "ordered_stages": ["stage0_base", "stage1_plus_surface", "stage2_plus_relief_and_motion"],
        "records": records,
    }


_CONFORMAL_SCORE_METHODS = ("lac", "aps")


def _extract_row_tier_probs(
    row: Mapping[str, Any],
    source_tier: str | None,
    idx: int | str,
) -> Mapping[str, Any]:
    if source_tier is not None:
        _require_str(source_tier, "source_tier")
        tiers = row.get("tiers")
        if isinstance(tiers, Mapping) and source_tier in tiers and isinstance(tiers[source_tier], Mapping):
            return tiers[source_tier]
        direct = row.get(source_tier)
        if isinstance(direct, Mapping):
            return direct
        raise ValueError(f"record {idx} missing predictions for tier {source_tier!r}")
    for key in ("probs", "predictions"):
        cand = row.get(key)
        if isinstance(cand, Mapping):
            return cand
    tiers = row.get("tiers")
    if isinstance(tiers, Mapping) and len(tiers) == 1:
        only_val = next(iter(tiers.values()))
        if isinstance(only_val, Mapping):
            return only_val
    raise ValueError(f"record {idx} requires source_tier or a 'probs' mapping")


def _head_nonconformity_by_label(
    dist: Mapping[str, float],
    labels: tuple[str, ...],
    score_method: str,
) -> tuple[tuple[str, ...], dict[str, float]]:
    ranked = tuple(sorted(labels, key=lambda k: (-dist[k], k)))
    if score_method == "lac":
        scores = {lbl: max(0.0, min(1.0, 1.0 - dist[lbl])) for lbl in ranked}
        return ranked, scores
    if score_method == "aps":
        scores = {}
        cum_before = 0.0
        for lbl in ranked:
            scores[lbl] = max(0.0, min(1.0, cum_before))
            cum_before += dist[lbl]
        return ranked, scores
    raise ValueError(f"Unsupported score_method {score_method!r}; expected one of {_CONFORMAL_SCORE_METHODS}")


def _estimate_intracluster_icc(
    group_scores: Mapping[str, Sequence[float]],
) -> float:
    """One-way random-effects ANOVA intracluster correlation (ICC) clamped to [0, 0.95]."""
    groups = [vals for vals in group_scores.values() if len(vals) >= 1]
    g_count = len(groups)
    n_tot = sum(len(v) for v in groups)
    if g_count < 2 or n_tot <= g_count:
        return 0.0
    grand_mean = math.fsum(x for vals in groups for x in vals) / n_tot
    ss_between = math.fsum(len(vals) * ((_mean(vals) - grand_mean) ** 2) for vals in groups)
    ss_within = math.fsum(
        math.fsum((x - _mean(vals)) ** 2 for x in vals)
        for vals in groups
    )
    ms_b = ss_between / (g_count - 1)
    ms_w = ss_within / (n_tot - g_count)
    sum_n2 = math.fsum(len(vals) ** 2 for vals in groups)
    n_0 = (n_tot - (sum_n2 / n_tot)) / (g_count - 1)
    if n_0 <= 1.0:
        return 0.0
    denom = ms_b + (n_0 - 1.0) * ms_w
    if denom <= 1e-12:
        # Zero within- and between-cluster variance across repeated cluster draws (0/0 indeterminate):
        # treat each constant cluster conservatively as 1 cluster-level observation rather than n_tot i.i.d. draws.
        return 0.95
    return max(0.0, min(0.95, (ms_b - ms_w) / denom))


@dataclass(frozen=True)
class MultiHeadConformalCalibrator:
    """Group-disjoint finite-sample split conformal calibrator across coupled decision heads."""

    alpha: float
    target_coverage: float
    score_method: str
    head_names: tuple[str, ...]
    q_hat_by_head: dict[str, float]
    calibration_counts_by_head: dict[str, int]
    conservative_full_set_by_head: dict[str, bool]
    calibration_groups: tuple[str, ...]
    train_group_count: int
    train_groups: tuple[str, ...] = ()
    source_tier: str | None = None
    project_coherence: bool = True
    cluster_correction: bool = False
    effective_n_by_head: dict[str, float] | None = None
    state_premasks: tuple[StatePreMaskRule, ...] = ()
    cross_head_rules: tuple[CrossHeadRule, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "alpha": round(self.alpha, 6),
            "target_coverage": round(self.target_coverage, 6),
            "score_method": self.score_method,
            "source_tier": self.source_tier,
            "project_coherence": self.project_coherence,
            "cluster_correction": self.cluster_correction,
            "head_names": list(self.head_names),
            "q_hat_by_head": {k: round(v, 6) for k, v in self.q_hat_by_head.items()},
            "calibration_counts_by_head": dict(self.calibration_counts_by_head),
            "conservative_full_set_by_head": dict(self.conservative_full_set_by_head),
            "calibration_group_count": len(self.calibration_groups),
            "calibration_groups": list(self.calibration_groups),
            "train_group_count": self.train_group_count,
            "train_groups": list(self.train_groups),
        }
        if self.effective_n_by_head is not None:
            out["effective_n_by_head"] = {k: round(v, 3) for k, v in self.effective_n_by_head.items()}
        return out


def fit_multi_head_conformal_calibrator(
    records: Sequence[Mapping[str, Any]],
    head_specs: Sequence[HeadSpec | Mapping[str, Any]],
    *,
    source_tier: str | None = None,
    alpha: float = 0.10,
    score_method: str = "lac",
    state_premasks: Sequence[StatePreMaskRule | Mapping[str, Any]] = (),
    cross_head_rules: Sequence[CrossHeadRule | Mapping[str, Any]] = (),
    project_coherence: bool = True,
    cluster_correction: bool = False,
) -> MultiHeadConformalCalibrator:
    """Calibrate per-head finite-sample split conformal thresholds strictly on out-of-train val groups."""
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("records must be a non-empty sequence")
    alpha_val = _require_finite(alpha, "alpha")
    if not (0.0 < alpha_val < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if score_method not in _CONFORMAL_SCORE_METHODS:
        raise ValueError(f"score_method must be one of {_CONFORMAL_SCORE_METHODS}, got {score_method!r}")

    specs = tuple(HeadSpec.from_obj(s) for s in head_specs)
    if not specs:
        raise ValueError("head_specs must be non-empty")
    premasks = tuple(StatePreMaskRule.from_obj(r) for r in state_premasks)
    cross_rules = tuple(CrossHeadRule.from_obj(r) for r in cross_head_rules)
    _validate_cross_rules_specs(specs, premasks, cross_rules)

    has_explicit_splits = _has_any_split_field(records)
    if not has_explicit_splits:
        raise ValueError(
            "fit_multi_head_conformal_calibrator requires explicit 'split' tags with out-of-train 'val' calibration rows"
        )
    train_groups: set[str] = set()
    val_groups: set[str] = set()
    val_rows: list[Mapping[str, Any]] = []

    for idx, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"record {idx} must be a mapping")
        gid = _require_group_id(row, idx)
        bucket = _normalize_split_bucket(row.get("split"), idx, has_explicit_splits=True)
        if bucket == "test":
            raise ValueError("Holdout/test rows cannot be passed into fit_multi_head_conformal_calibrator")
        if bucket == "val":
            val_groups.add(gid)
            val_rows.append(row)
        else:
            train_groups.add(gid)

    overlap = sorted(train_groups & val_groups)
    if overlap:
        raise ValueError(f"Group split leakage between train and val for group_id(s): {overlap[:5]}")
    if not val_rows:
        raise ValueError(
            "fit_multi_head_conformal_calibrator requires non-empty out-of-train 'val' calibration rows"
        )

    spec_by_name = {s.name: s for s in specs}
    scores_by_head: dict[str, list[float]] = {s.name: [] for s in specs}
    group_scores_by_head: dict[str, dict[str, list[float]]] = {
        s.name: defaultdict(list) for s in specs
    }
    for idx, row in enumerate(val_rows):
        gid = _require_group_id(row, idx)
        targets = row.get("targets")
        if not isinstance(targets, Mapping):
            raise ValueError(f"calibration record {idx} missing 'targets' mapping")
        raw_pred = _extract_row_tier_probs(row, source_tier, idx)
        feats = row.get("features") if isinstance(row.get("features"), Mapping) else None
        if project_coherence:
            probs, _, _ = project_coherent_multi_head(
                raw_pred,
                specs,
                state_features=feats,
                state_premasks=premasks,
                cross_head_rules=cross_rules,
            )
        else:
            probs = {s.name: _normalize_head_probs(raw_pred[s.name], s.labels, floor=0.0) for s in specs}

        for spec in specs:
            if not _head_is_active(spec, targets, spec_by_name):
                continue
            truth = str(targets[spec.name])
            if truth not in spec.labels:
                raise ValueError(
                    f"calibration record {idx} head {spec.name!r} target {truth!r} not in {spec.labels}"
                )
            _, nonconf = _head_nonconformity_by_label(probs[spec.name], spec.labels, score_method)
            sc_val = nonconf[truth]
            scores_by_head[spec.name].append(sc_val)
            group_scores_by_head[spec.name][gid].append(sc_val)

    q_hat_by_head: dict[str, float] = {}
    counts_by_head: dict[str, int] = {}
    full_set_by_head: dict[str, bool] = {}
    eff_n_by_head: dict[str, float] = {}

    for spec in specs:
        s_sorted = sorted(scores_by_head[spec.name])
        n = len(s_sorted)
        if n == 0:
            raise ValueError(f"Head {spec.name!r} has zero active calibration observations in val cohort")
        counts_by_head[spec.name] = n
        rank = math.ceil((n + 1) * (1.0 - alpha_val))
        if cluster_correction:
            g_map = group_scores_by_head[spec.name]
            if len(g_map) < 2:
                # Only 1 calibration cluster -> 1 effective independent cluster observation -> conservative full set.
                eff_n_by_head[spec.name] = float(max(1, len(g_map)))
                rank = n + 1
            else:
                icc = _estimate_intracluster_icc(g_map)
                sum_m2 = math.fsum(len(v) ** 2 for v in g_map.values())
                m_star = sum_m2 / n
                deff = 1.0 + max(0.0, m_star - 1.0) * icc
                min_cluster_eff = min(float(len(g_map)), (n * n) / max(1.0, sum_m2))
                n_eff = max(min_cluster_eff, n / deff)
                eff_n_by_head[spec.name] = n_eff
                # Inflate quantile rank using Kish effective sample size + finite-cluster binomial SE pad.
                se_pad = 0.65 * math.sqrt(alpha_val * (1.0 - alpha_val) / max(1.0, n_eff))
                tau_eff = ((n_eff + 1.0) * (1.0 - alpha_val) / n_eff) + se_pad
                if tau_eff > 1.0:
                    rank = n + 1
                else:
                    rank = max(rank, math.ceil(n * tau_eff))
        else:
            eff_n_by_head[spec.name] = float(n)

        if rank > n:
            q_hat_by_head[spec.name] = 1.0
            full_set_by_head[spec.name] = True
        else:
            idx_q = max(0, min(n - 1, rank - 1))
            q_hat_by_head[spec.name] = max(0.0, min(1.0, float(s_sorted[idx_q])))
            full_set_by_head[spec.name] = False

    return MultiHeadConformalCalibrator(
        alpha=alpha_val,
        target_coverage=1.0 - alpha_val,
        score_method=score_method,
        head_names=tuple(s.name for s in specs),
        q_hat_by_head=q_hat_by_head,
        calibration_counts_by_head=counts_by_head,
        conservative_full_set_by_head=full_set_by_head,
        calibration_groups=tuple(sorted(val_groups)),
        train_group_count=len(train_groups),
        train_groups=tuple(sorted(train_groups)),
        source_tier=source_tier,
        project_coherence=bool(project_coherence),
        cluster_correction=bool(cluster_correction),
        effective_n_by_head=eff_n_by_head,
        state_premasks=premasks if project_coherence else (),
        cross_head_rules=cross_rules if project_coherence else (),
    )


def predict_multi_head_conformal_sets(
    raw_probs: Mapping[str, Mapping[str, Any]],
    calibrator: MultiHeadConformalCalibrator,
    head_specs: Sequence[HeadSpec | Mapping[str, Any]],
    *,
    state_features: Mapping[str, Any] | None = None,
    state_premasks: Sequence[StatePreMaskRule | Mapping[str, Any]] | None = None,
    cross_head_rules: Sequence[CrossHeadRule | Mapping[str, Any]] | None = None,
    project_coherence: bool | None = None,
    nonempty: bool = True,
) -> dict[str, Any]:
    """Emit guaranteed finite-sample (1 - alpha) prediction sets and singleton confidence flags per head."""
    specs = _parse_unique_head_specs(head_specs)
    if not isinstance(raw_probs, Mapping):
        raise ValueError("raw_probs must be a mapping of head_name -> label probabilities")
    for s in specs:
        if s.name not in raw_probs:
            raise ValueError(f"Missing probability forecast for head {s.name!r}")
    use_coherence = calibrator.project_coherence if project_coherence is None else bool(project_coherence)
    premasks = (
        calibrator.state_premasks
        if state_premasks is None
        else tuple(StatePreMaskRule.from_obj(r) for r in state_premasks)
    )
    cross_rules = (
        calibrator.cross_head_rules
        if cross_head_rules is None
        else tuple(CrossHeadRule.from_obj(r) for r in cross_head_rules)
    )

    if use_coherence:
        coherent, pm_fired, cr_fired = project_coherent_multi_head(
            raw_probs,
            specs,
            state_features=state_features,
            state_premasks=premasks,
            cross_head_rules=cross_rules,
        )
    else:
        coherent = {s.name: _normalize_head_probs(raw_probs[s.name], s.labels, floor=0.0) for s in specs}
        pm_fired = ()
        cr_fired = ()

    spec_by_name = {s.name: s for s in specs}
    vetoed_by_head: dict[str, set[str]] = defaultdict(set)
    if use_coherence:
        for rule in premasks:
            if rule.head in spec_by_name and rule.label in spec_by_name[rule.head].labels:
                if rule.matches(state_features):
                    if len(vetoed_by_head[rule.head]) + 1 < len(spec_by_name[rule.head].labels):
                        vetoed_by_head[rule.head].add(rule.label)

    heads_out: dict[str, dict[str, Any]] = {}
    sizes: list[int] = []
    all_singleton = True

    for spec in specs:
        if spec.name not in calibrator.q_hat_by_head:
            raise ValueError(f"Calibrator missing quantile q_hat for head {spec.name!r}")
        dist = coherent[spec.name]
        q_hat = calibrator.q_hat_by_head[spec.name]
        is_full = calibrator.conservative_full_set_by_head.get(spec.name, False)
        ranked, nonconf = _head_nonconformity_by_label(dist, spec.labels, calibrator.score_method)
        vetoed = vetoed_by_head[spec.name]
        eligible = [lbl for lbl in ranked if lbl not in vetoed]
        if not eligible:
            eligible = list(ranked)

        if is_full:
            pred_set = list(eligible)
        else:
            pred_set = [lbl for lbl in eligible if nonconf[lbl] <= q_hat + 1e-12]
        if not pred_set and nonempty:
            pred_set = [eligible[0]]

        singleton = len(pred_set) == 1
        all_singleton = all_singleton and singleton
        sizes.append(len(pred_set))
        heads_out[spec.name] = {
            "prediction_set": pred_set,
            "set_size": len(pred_set),
            "singleton_confident": singleton,
            "top1_label": eligible[0],
            "top1_prob": round(dist[eligible[0]], 6),
            "covered_mass": round(math.fsum(dist[lbl] for lbl in pred_set), 6),
            "q_hat": round(q_hat, 6),
            "conservative_full_set": is_full,
            "nonconformity_scores": {lbl: round(nonconf[lbl], 6) for lbl in spec.labels},
        }

    return {
        "alpha": round(calibrator.alpha, 6),
        "target_coverage": round(calibrator.target_coverage, 6),
        "score_method": calibrator.score_method,
        "coherent_probs": {
            h: {lbl: round(val, 6) for lbl, val in dist.items()} for h, dist in coherent.items()
        },
        "premasks_fired": list(pm_fired),
        "cross_rules_fired": list(cr_fired),
        "heads": heads_out,
        "all_heads_singleton": all_singleton,
        "mean_set_size": round(_mean([float(x) for x in sizes]), 6),
    }


@dataclass(frozen=True)
class MultiHeadConformalEvalReport:
    """Empirical marginal & disguised-slice coverage and set-size efficiency audit on sealed groups."""

    verdict: str
    eval_cohort_source: str
    eval_cases: int
    eval_groups: int
    calibration_groups: int
    zero_group_leakage: bool
    alpha: float
    target_coverage: float
    score_method: str
    tier_key: str
    macro_empirical_coverage: float
    macro_disguised_coverage: float | None
    macro_standard_coverage: float | None
    macro_mean_set_size: float
    macro_singleton_rate: float
    macro_singleton_accuracy: float | None
    uncalibrated_tier: str | None
    uncalibrated_macro_coverage: float | None
    uncalibrated_macro_mean_set_size: float | None
    mean_set_size_reduction_vs_uncalibrated: float | None
    relative_set_size_reduction_pct: float | None
    per_head: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "eval_cohort_source": self.eval_cohort_source,
            "eval_cases": self.eval_cases,
            "eval_groups": self.eval_groups,
            "calibration_groups": self.calibration_groups,
            "zero_group_leakage": self.zero_group_leakage,
            "alpha": round(self.alpha, 6),
            "target_coverage": round(self.target_coverage, 6),
            "score_method": self.score_method,
            "tier_key": self.tier_key,
            "macro_empirical_coverage": round(self.macro_empirical_coverage, 6),
            "macro_disguised_coverage": (
                round(self.macro_disguised_coverage, 6)
                if self.macro_disguised_coverage is not None
                else None
            ),
            "macro_standard_coverage": (
                round(self.macro_standard_coverage, 6)
                if self.macro_standard_coverage is not None
                else None
            ),
            "macro_mean_set_size": round(self.macro_mean_set_size, 6),
            "macro_singleton_rate": round(self.macro_singleton_rate, 6),
            "macro_singleton_accuracy": (
                round(self.macro_singleton_accuracy, 6)
                if self.macro_singleton_accuracy is not None
                else None
            ),
            "uncalibrated_tier": self.uncalibrated_tier,
            "uncalibrated_macro_coverage": (
                round(self.uncalibrated_macro_coverage, 6)
                if self.uncalibrated_macro_coverage is not None
                else None
            ),
            "uncalibrated_macro_mean_set_size": (
                round(self.uncalibrated_macro_mean_set_size, 6)
                if self.uncalibrated_macro_mean_set_size is not None
                else None
            ),
            "mean_set_size_reduction_vs_uncalibrated": (
                round(self.mean_set_size_reduction_vs_uncalibrated, 6)
                if self.mean_set_size_reduction_vs_uncalibrated is not None
                else None
            ),
            "relative_set_size_reduction_pct": (
                round(self.relative_set_size_reduction_pct, 4)
                if self.relative_set_size_reduction_pct is not None
                else None
            ),
            "per_head": self.per_head,
        }


def evaluate_multi_head_conformal(
    records: Sequence[Mapping[str, Any]],
    calibrator: MultiHeadConformalCalibrator,
    head_specs: Sequence[HeadSpec | Mapping[str, Any]],
    *,
    tier_key: str | None = None,
    uncalibrated_tier: str | None = None,
    uncalibrated_calibrator: MultiHeadConformalCalibrator | None = None,
    disguise_slice: str = "disguised_look",
    coverage_slack: float = 0.03,
) -> MultiHeadConformalEvalReport:
    """Audit out-of-sample conformal coverage (marginal & disguised slice) and set-size efficiency."""
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("records must be a non-empty sequence")
    specs = _parse_unique_head_specs(head_specs)
    resolved_tier = tier_key if tier_key is not None else calibrator.source_tier
    if resolved_tier is not None:
        _require_str(resolved_tier, "tier_key")

    eval_rows, eval_groups, _, cohort_source = _select_eval_cohort(records)
    cal_group_set = set(calibrator.calibration_groups)
    train_group_set = set(calibrator.train_groups)
    if cohort_source != "train_exploratory" and (eval_groups & train_group_set):
        overlap = sorted(eval_groups & train_group_set)
        raise ValueError(
            f"Group split leakage between train and conformal evaluation: {overlap[:5]}"
        )
    if cohort_source == "test" and (eval_groups & cal_group_set):
        overlap = sorted(eval_groups & cal_group_set)
        raise ValueError(
            f"Group split leakage between conformal calibration and test evaluation: {overlap[:5]}"
        )

    ref_uncal = uncalibrated_calibrator
    if uncalibrated_tier is not None and ref_uncal is None:
        _require_str(uncalibrated_tier, "uncalibrated_tier")
        has_splits = _has_any_split_field(records)
        if has_splits:
            open_rows = [
                r
                for i, r in enumerate(records)
                if _normalize_split_bucket(r.get("split"), i, has_explicit_splits=True) in ("train", "val")
            ]
            if any(
                _normalize_split_bucket(r.get("split"), i, has_explicit_splits=True) == "val"
                for i, r in enumerate(open_rows)
            ):
                ref_uncal = fit_multi_head_conformal_calibrator(
                    open_rows,
                    specs,
                    source_tier=uncalibrated_tier,
                    alpha=calibrator.alpha,
                    score_method=calibrator.score_method,
                    project_coherence=False,
                    cluster_correction=calibrator.cluster_correction,
                )
        if ref_uncal is None:
            raise ValueError(
                "uncalibrated_tier requires either out-of-train 'val' calibration rows in records "
                "or an explicit uncalibrated_calibrator"
            )

    cov_by_head: dict[str, list[float]] = {s.name: [] for s in specs}
    disg_cov_by_head: dict[str, list[float]] = {s.name: [] for s in specs}
    std_cov_by_head: dict[str, list[float]] = {s.name: [] for s in specs}
    size_by_head: dict[str, list[float]] = {s.name: [] for s in specs}
    disg_size_by_head: dict[str, list[float]] = {s.name: [] for s in specs}
    singleton_flags: dict[str, list[float]] = {s.name: [] for s in specs}
    singleton_hits: dict[str, list[float]] = {s.name: [] for s in specs}

    uncal_cov_by_head: dict[str, list[float]] = {s.name: [] for s in specs}
    uncal_size_by_head: dict[str, list[float]] = {s.name: [] for s in specs}

    spec_by_name = {s.name: s for s in specs}
    for idx, row in enumerate(eval_rows):
        targets = row.get("targets")
        if not isinstance(targets, Mapping):
            raise ValueError(f"eval record {idx} missing 'targets' mapping")
        feats = row.get("features") if isinstance(row.get("features"), Mapping) else None
        slices = {str(x) for x in (row.get("slices", ()) or ())}
        is_disg = bool(row.get("is_disguised")) or (disguise_slice in slices)

        raw_pred = _extract_row_tier_probs(row, resolved_tier, idx)
        pred_sets = predict_multi_head_conformal_sets(
            raw_pred,
            calibrator,
            specs,
            state_features=feats,
        )
        uncal_sets = None
        if uncalibrated_tier is not None and ref_uncal is not None:
            raw_uncal = _extract_row_tier_probs(row, uncalibrated_tier, idx)
            uncal_sets = predict_multi_head_conformal_sets(
                raw_uncal,
                ref_uncal,
                specs,
                state_features=feats,
                project_coherence=False,
            )

        for spec in specs:
            if not _head_is_active(spec, targets, spec_by_name):
                continue
            truth = str(targets[spec.name])
            if truth not in spec.labels:
                raise ValueError(f"eval record {idx} head {spec.name!r} unknown target {truth!r}")
            h_res = pred_sets["heads"][spec.name]
            c_set = h_res["prediction_set"]
            hit = 1.0 if truth in c_set else 0.0
            sz = float(h_res["set_size"])
            is_sing = bool(h_res["singleton_confident"])

            cov_by_head[spec.name].append(hit)
            size_by_head[spec.name].append(sz)
            singleton_flags[spec.name].append(1.0 if is_sing else 0.0)
            if is_sing:
                singleton_hits[spec.name].append(hit)
            if is_disg:
                disg_cov_by_head[spec.name].append(hit)
                disg_size_by_head[spec.name].append(sz)
            else:
                std_cov_by_head[spec.name].append(hit)

            if uncal_sets is not None:
                u_res = uncal_sets["heads"][spec.name]
                uncal_cov_by_head[spec.name].append(1.0 if truth in u_res["prediction_set"] else 0.0)
                uncal_size_by_head[spec.name].append(float(u_res["set_size"]))

    per_head_out: dict[str, dict[str, Any]] = {}
    head_cov_means: list[float] = []
    head_size_means: list[float] = []
    head_sing_rates: list[float] = []
    uncal_cov_means: list[float] = []
    uncal_size_means: list[float] = []

    for spec in specs:
        h = spec.name
        if not cov_by_head[h]:
            per_head_out[h] = {
                "scored_count": 0,
                "q_hat": round(calibrator.q_hat_by_head[h], 6),
                "empirical_coverage": None,
                "disguised_coverage": None,
                "standard_coverage": None,
                "mean_set_size": None,
                "disguised_mean_set_size": None,
                "singleton_rate": None,
                "singleton_accuracy": None,
                "coverage_ok": None,
            }
            continue
        h_cov = _mean(cov_by_head[h])
        h_sz = _mean(size_by_head[h])
        h_sr = _mean(singleton_flags[h])
        h_sa = _mean(singleton_hits[h]) if singleton_hits[h] else None
        d_cov = _mean(disg_cov_by_head[h]) if disg_cov_by_head[h] else None
        s_cov = _mean(std_cov_by_head[h]) if std_cov_by_head[h] else None
        d_sz = _mean(disg_size_by_head[h]) if disg_size_by_head[h] else None
        head_cov_means.append(h_cov)
        head_size_means.append(h_sz)
        head_sing_rates.append(h_sr)

        entry: dict[str, Any] = {
            "scored_count": len(cov_by_head[h]),
            "q_hat": round(calibrator.q_hat_by_head[h], 6),
            "empirical_coverage": round(h_cov, 6),
            "disguised_coverage": round(d_cov, 6) if d_cov is not None else None,
            "standard_coverage": round(s_cov, 6) if s_cov is not None else None,
            "mean_set_size": round(h_sz, 6),
            "disguised_mean_set_size": round(d_sz, 6) if d_sz is not None else None,
            "singleton_rate": round(h_sr, 6),
            "singleton_accuracy": round(h_sa, 6) if h_sa is not None else None,
            "coverage_ok": h_cov + coverage_slack >= calibrator.target_coverage - 1e-9,
        }
        if uncal_size_by_head[h]:
            u_cov = _mean(uncal_cov_by_head[h])
            u_sz = _mean(uncal_size_by_head[h])
            uncal_cov_means.append(u_cov)
            uncal_size_means.append(u_sz)
            entry["uncalibrated_empirical_coverage"] = round(u_cov, 6)
            entry["uncalibrated_mean_set_size"] = round(u_sz, 6)
            entry["set_size_reduction"] = round(u_sz - h_sz, 6)
        per_head_out[h] = entry

    if not head_cov_means:
        raise ValueError("Zero active target observations in conformal evaluation cohort")

    all_disg = [v for vals in disg_cov_by_head.values() for v in vals]
    all_std = [v for vals in std_cov_by_head.values() for v in vals]
    all_sing_hits = [v for vals in singleton_hits.values() for v in vals]
    macro_cov = _mean(head_cov_means)
    macro_disg_cov = _mean(all_disg) if all_disg else None
    macro_std_cov = _mean(all_std) if all_std else None
    macro_size = _mean(head_size_means)
    macro_sing_rate = _mean(head_sing_rates)
    macro_sing_acc = _mean(all_sing_hits) if all_sing_hits else None

    uncal_macro_cov = _mean(uncal_cov_means) if uncal_cov_means else None
    uncal_macro_sz = _mean(uncal_size_means) if uncal_size_means else None
    sz_red = (uncal_macro_sz - macro_size) if uncal_macro_sz is not None else None
    rel_red_pct = (
        (100.0 * (uncal_macro_sz - macro_size) / max(1e-9, uncal_macro_sz))
        if uncal_macro_sz is not None
        else None
    )

    if cohort_source == "train_exploratory":
        verdict = "EXPLORATORY_NO_HOLDOUT_SPLIT"
    elif cohort_source == "val_fallback":
        verdict = "EXPLORATORY_IN_CALIBRATION_COHORT"
    elif (
        macro_cov + coverage_slack < calibrator.target_coverage - 1e-9
        or any(entry["coverage_ok"] is False for entry in per_head_out.values())
    ):
        verdict = "CONFORMAL_UNDERCALIBRATED"
    elif macro_disg_cov is not None and macro_disg_cov + max(0.05, coverage_slack * 2.0) < calibrator.target_coverage:
        verdict = "MARGINAL_COVERED_DISGUISED_SLICE_UNDERCOVERED"
    else:
        verdict = "CERTIFIED_MULTI_HEAD_CONFORMAL_COVERAGE"

    return MultiHeadConformalEvalReport(
        verdict=verdict,
        eval_cohort_source=cohort_source,
        eval_cases=len(eval_rows),
        eval_groups=len(eval_groups),
        calibration_groups=len(calibrator.calibration_groups),
        zero_group_leakage=(
            cohort_source == "test" and not bool(eval_groups & (cal_group_set | train_group_set))
        ),
        alpha=calibrator.alpha,
        target_coverage=calibrator.target_coverage,
        score_method=calibrator.score_method,
        tier_key=str(resolved_tier or "direct_probs"),
        macro_empirical_coverage=macro_cov,
        macro_disguised_coverage=macro_disg_cov,
        macro_standard_coverage=macro_std_cov,
        macro_mean_set_size=macro_size,
        macro_singleton_rate=macro_sing_rate,
        macro_singleton_accuracy=macro_sing_acc,
        uncalibrated_tier=uncalibrated_tier if ref_uncal is not None else None,
        uncalibrated_macro_coverage=uncal_macro_cov,
        uncalibrated_macro_mean_set_size=uncal_macro_sz,
        mean_set_size_reduction_vs_uncalibrated=sz_red,
        relative_set_size_reduction_pct=rel_red_pct,
        per_head=per_head_out,
    )


@dataclass(frozen=True)
class ActionGuardRule:
    """Deterministic causal state guard blocking an intervention when a state bound triggers."""

    feature: str
    op: str
    threshold: float
    code: str = "ACTION_INVARIANT_VETO"

    def __post_init__(self) -> None:
        _require_str(self.feature, "guard.feature")
        _require_str(self.code, "guard.code")
        if self.op not in ("<=", "<", ">=", ">", "=="):
            raise ValueError(f"Unsupported ActionGuardRule op {self.op!r}")
        object.__setattr__(self, "threshold", _require_finite(self.threshold, "guard.threshold"))

    def matches(self, features: Mapping[str, Any] | None) -> bool:
        if not isinstance(features, Mapping) or self.feature not in features:
            return False
        raw = features[self.feature]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            return False
        val = float(raw)
        if not math.isfinite(val):
            return False
        if self.op == "<=":
            return val <= self.threshold
        if self.op == "<":
            return val < self.threshold
        if self.op == ">=":
            return val >= self.threshold
        if self.op == ">":
            return val > self.threshold
        return val == self.threshold

    @classmethod
    def from_obj(cls, raw: "ActionGuardRule | Mapping[str, Any]") -> "ActionGuardRule":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise ValueError("ActionGuardRule must be an object")
        return cls(
            feature=_require_str(raw.get("feature"), "guard.feature"),
            op=_require_str(raw.get("op"), "guard.op"),
            threshold=raw.get("threshold"),
            code=_require_str(raw.get("code", "ACTION_INVARIANT_VETO"), "guard.code"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "op": self.op,
            "threshold": round(self.threshold, 6),
            "code": self.code,
        }


@dataclass(frozen=True)
class InterventionSpec:
    """Declarative counterfactual action / feature-delta operator over a multi-head decision state."""

    name: str
    label: str = ""
    is_noop: bool = False
    feature_deltas: tuple[tuple[str, float], ...] = ()
    feature_overrides: tuple[tuple[str, float], ...] = ()
    feature_bounds: tuple[tuple[str, tuple[float, float]], ...] = ()
    head_logit_deltas: tuple[tuple[str, tuple[tuple[str, float], ...]], ...] = ()
    action_cost: float = 0.0
    forbidden_when: tuple[ActionGuardRule, ...] = ()
    worst_case_cvar_floor: float | None = None
    transform_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None

    def __post_init__(self) -> None:
        _require_str(self.name, "intervention.name")
        lbl = self.label.strip() if isinstance(self.label, str) and self.label.strip() else self.name
        object.__setattr__(self, "label", lbl)
        if not isinstance(self.is_noop, bool):
            raise ValueError(f"intervention {self.name!r}: is_noop must be a boolean")
        cost_val = _require_finite(self.action_cost, f"{self.name}.action_cost")
        if cost_val < 0.0:
            raise ValueError(f"intervention {self.name!r}: action_cost must be >= 0, got {cost_val}")
        object.__setattr__(self, "action_cost", cost_val)
        if self.worst_case_cvar_floor is not None:
            object.__setattr__(
                self,
                "worst_case_cvar_floor",
                _require_finite(self.worst_case_cvar_floor, f"{self.name}.worst_case_cvar_floor"),
            )

        clean_deltas_list: list[tuple[str, float]] = []
        seen_fd: set[str] = set()
        for k, v in self.feature_deltas:
            fk = _require_str(str(k), f"{self.name}.feature_delta_key")
            if fk in seen_fd:
                raise ValueError(f"intervention {self.name!r}: duplicate feature_deltas key {fk!r}")
            seen_fd.add(fk)
            clean_deltas_list.append((fk, _require_finite(v, f"{self.name}.delta[{k}]")))
        object.__setattr__(self, "feature_deltas", tuple(clean_deltas_list))

        clean_ov_list: list[tuple[str, float]] = []
        seen_fo: set[str] = set()
        for k, v in self.feature_overrides:
            fk = _require_str(str(k), f"{self.name}.feature_override_key")
            if fk in seen_fo:
                raise ValueError(f"intervention {self.name!r}: duplicate feature_overrides key {fk!r}")
            seen_fo.add(fk)
            clean_ov_list.append((fk, _require_finite(v, f"{self.name}.override[{k}]")))
        object.__setattr__(self, "feature_overrides", tuple(clean_ov_list))

        clean_bounds: list[tuple[str, tuple[float, float]]] = []
        seen_fb: set[str] = set()
        for k, bnd in self.feature_bounds:
            fk = _require_str(str(k), f"{self.name}.feature_bound_key")
            if fk in seen_fb:
                raise ValueError(f"intervention {self.name!r}: duplicate feature_bounds key {fk!r}")
            seen_fb.add(fk)
            if not isinstance(bnd, Sequence) or len(bnd) != 2:
                raise ValueError(f"intervention {self.name!r}: bound for {fk!r} must be (lo, hi)")
            lo = _require_finite(bnd[0], f"{self.name}.bound_lo[{fk}]")
            hi = _require_finite(bnd[1], f"{self.name}.bound_hi[{fk}]")
            if lo > hi:
                raise ValueError(f"intervention {self.name!r}: bound lo > hi for {fk!r}")
            clean_bounds.append((fk, (lo, hi)))
        object.__setattr__(self, "feature_bounds", tuple(clean_bounds))

        clean_hl: list[tuple[str, tuple[tuple[str, float], ...]]] = []
        seen_hl_heads: set[str] = set()
        for h_name, pairs in self.head_logit_deltas:
            hk = _require_str(str(h_name), f"{self.name}.head_logit_key")
            if hk in seen_hl_heads:
                raise ValueError(f"intervention {self.name!r}: duplicate head_logit_deltas head {hk!r}")
            seen_hl_heads.add(hk)
            seen_hl_labels: set[str] = set()
            inner_list: list[tuple[str, float]] = []
            for lk, lv in pairs:
                clean_lk = _require_str(str(lk), f"{self.name}.logit_label")
                if clean_lk in seen_hl_labels:
                    raise ValueError(
                        f"intervention {self.name!r}: duplicate head_logit_deltas label {clean_lk!r} on head {hk!r}"
                    )
                seen_hl_labels.add(clean_lk)
                inner_list.append((clean_lk, _require_finite(lv, f"{self.name}.logit[{hk}.{clean_lk}]")))
            clean_hl.append((hk, tuple(inner_list)))
        object.__setattr__(self, "head_logit_deltas", tuple(clean_hl))

        clean_guards = tuple(ActionGuardRule.from_obj(g) for g in self.forbidden_when)
        object.__setattr__(self, "forbidden_when", clean_guards)

    def apply_to_features(self, state_features: Mapping[str, Any] | None) -> dict[str, Any]:
        out: dict[str, Any] = dict(state_features or {})
        if self.transform_fn is not None:
            out = dict(self.transform_fn(out))
        for k, delta in self.feature_deltas:
            cur_raw = out.get(k, 0.0)
            if cur_raw is None or isinstance(cur_raw, bool):
                cur = 0.0
            else:
                cur = _require_finite(cur_raw, f"state_features[{k}]")
            out[k] = cur + delta
        for k, val in self.feature_overrides:
            out[k] = val
        for k, (lo, hi) in self.feature_bounds:
            if k in out and out[k] is not None and not isinstance(out[k], bool):
                val_f = _require_finite(out[k], f"state_features[{k}]")
                out[k] = max(lo, min(hi, val_f))
        return out

    def apply_head_logit_shifts(
        self,
        probs: Mapping[str, Mapping[str, Any]],
        specs: Sequence[HeadSpec],
        *,
        floor: float = 1e-6,
    ) -> dict[str, dict[str, float]]:
        spec_by_name = {s.name: s for s in specs}
        shift_map: dict[str, dict[str, float]] = {}
        for hk, pairs in self.head_logit_deltas:
            if hk not in spec_by_name:
                raise ValueError(
                    f"intervention {self.name!r}: head_logit_deltas references unknown head {hk!r}"
                )
            valid_lbls = spec_by_name[hk].labels
            h_dict: dict[str, float] = {}
            for lk, lv in pairs:
                if lk not in valid_lbls:
                    raise ValueError(
                        f"intervention {self.name!r}: head_logit_deltas[{hk!r}] unknown label {lk!r}"
                    )
                h_dict[lk] = lv
            shift_map[hk] = h_dict
        out: dict[str, dict[str, float]] = {}
        for spec in specs:
            base_dist = _normalize_head_probs(probs[spec.name], spec.labels, floor=floor)
            h_shifts = shift_map.get(spec.name)
            if not h_shifts:
                out[spec.name] = base_dist
            else:
                logits = {
                    lbl: math.log(max(floor, base_dist[lbl])) + float(h_shifts.get(lbl, 0.0))
                    for lbl in spec.labels
                }
                out[spec.name] = _softmax_dict(logits, spec.labels)
        return out

    @classmethod
    def from_obj(cls, raw: "InterventionSpec | Mapping[str, Any]") -> "InterventionSpec":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise ValueError("InterventionSpec must be an object")
        raw_fd = raw.get("feature_deltas") or {}
        fd_items = tuple(raw_fd.items()) if isinstance(raw_fd, Mapping) else tuple(raw_fd)
        raw_fo = raw.get("feature_overrides") or {}
        fo_items = tuple(raw_fo.items()) if isinstance(raw_fo, Mapping) else tuple(raw_fo)
        raw_fb = raw.get("feature_bounds") or {}
        fb_items = (
            tuple((k, tuple(v)) for k, v in raw_fb.items())
            if isinstance(raw_fb, Mapping)
            else tuple((k, tuple(v)) for k, v in raw_fb)
        )
        raw_hl = raw.get("head_logit_deltas") or {}
        if isinstance(raw_hl, Mapping):
            hl_items = tuple(
                (hk, tuple(hv.items()) if isinstance(hv, Mapping) else tuple(hv))
                for hk, hv in raw_hl.items()
            )
        else:
            hl_items = tuple(
                (hk, tuple(hv.items()) if isinstance(hv, Mapping) else tuple(hv))
                for hk, hv in raw_hl
            )
        raw_name = _require_str(raw.get("name"), "intervention.name")
        raw_lbl = raw.get("label")
        if raw_lbl is not None and not isinstance(raw_lbl, str):
            raise ValueError(f"intervention {raw_name!r}: label must be a string")
        return cls(
            name=raw_name,
            label=raw_lbl if isinstance(raw_lbl, str) and raw_lbl.strip() else raw_name,
            is_noop=raw.get("is_noop", False),
            feature_deltas=fd_items,
            feature_overrides=fo_items,
            feature_bounds=fb_items,
            head_logit_deltas=hl_items,
            action_cost=raw.get("action_cost", 0.0),
            forbidden_when=tuple(ActionGuardRule.from_obj(g) for g in (raw.get("forbidden_when") or ())),
            worst_case_cvar_floor=raw.get("worst_case_cvar_floor"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "is_noop": self.is_noop,
            "feature_deltas": {k: round(v, 6) for k, v in self.feature_deltas},
            "feature_overrides": {k: round(v, 6) for k, v in self.feature_overrides},
            "feature_bounds": {k: [round(lo, 6), round(hi, 6)] for k, (lo, hi) in self.feature_bounds},
            "head_logit_deltas": {
                hk: {lk: round(lv, 6) for lk, lv in pairs} for hk, pairs in self.head_logit_deltas
            },
            "action_cost": round(self.action_cost, 6),
            "forbidden_when": [g.to_dict() for g in self.forbidden_when],
            "worst_case_cvar_floor": (
                round(self.worst_case_cvar_floor, 6) if self.worst_case_cvar_floor is not None else None
            ),
        }


def _resolve_action_head_utilities(
    action_name: str,
    specs: Sequence[HeadSpec],
    utility_matrix: Mapping[str, Any],
) -> dict[str, dict[str, float]]:
    if not isinstance(utility_matrix, Mapping) or not utility_matrix:
        raise ValueError("utility_matrix must be a non-empty mapping of action -> head -> label -> utility")
    default_block = utility_matrix.get("default")
    act_block = utility_matrix.get(action_name)
    if act_block is None and default_block is None:
        raise ValueError(
            f"utility_matrix missing entry for action {action_name!r} and has no 'default' fallback"
        )
    if act_block is not None and not isinstance(act_block, Mapping):
        raise ValueError(f"utility_matrix[{action_name!r}] must be a mapping")
    if default_block is not None and not isinstance(default_block, Mapping):
        raise ValueError("utility_matrix['default'] must be a mapping")

    resolved: dict[str, dict[str, float]] = {}
    for spec in specs:
        h_def = default_block.get(spec.name, {}) if isinstance(default_block, Mapping) else {}
        h_act = act_block.get(spec.name, {}) if isinstance(act_block, Mapping) else {}
        if not isinstance(h_def, Mapping) or not isinstance(h_act, Mapping):
            raise ValueError(f"utility_matrix head {spec.name!r} entry must be a mapping")
        h_map: dict[str, float] = {}
        for lbl in spec.labels:
            if lbl in h_act:
                raw_u = h_act[lbl]
            elif lbl in h_def:
                raw_u = h_def[lbl]
            else:
                raw_u = 0.0
            h_map[lbl] = _require_finite(raw_u, f"utility[{action_name}.{spec.name}.{lbl}]")
        resolved[spec.name] = h_map
    return resolved


def _sample_sorted_bucket_particles(
    sig_v: tuple[tuple[int, int], ...],
    s_items: list[tuple[float, float]],
    s_mass: float,
    k_sig: int,
    seed_idx: int,
) -> list[tuple[float, float, tuple[tuple[int, int], ...]]]:
    """Draw k_sig >= 1 mass-exact stratified particles within a single signature bucket (sum(weights) == s_mass)."""
    s_items.sort(key=lambda pair: pair[0])
    if len(s_items) <= k_sig:
        return [(u_v, p_v, sig_v) for u_v, p_v in s_items]
    phi = 0.6180339887498949
    if k_sig <= 1:
        q_pos = (((seed_idx + 1) * phi) % 1.0) * s_mass
        cum = 0.0
        u_pick = s_items[-1][0]
        for u_c, p_c in s_items:
            cum += p_c
            if q_pos <= cum:
                u_pick = u_c
                break
        return [(u_pick, s_mass, sig_v)]

    # Isolate exact worst atom when smaller than 1 sub-stratum, then sample k_rem Weyl-jittered sub-strata.
    out_p: list[tuple[float, float, tuple[tuple[int, int], ...]]] = []
    u0, p0 = s_items[0]
    if p0 < (s_mass / k_sig) and len(s_items) > 1:
        out_p.append((u0, p0, sig_v))
        rem_items = s_items[1:]
        rem_mass = s_mass - p0
        k_rem = k_sig - 1
    else:
        rem_items = s_items
        rem_mass = s_mass
        k_rem = k_sig

    if rem_mass <= 1e-15 or not rem_items:
        return out_p

    w_sub = rem_mass / k_rem
    cur_i = 0
    cur_u, cur_p = rem_items[0]
    cum_end = cur_p
    last_u = cur_u
    run_c = 0
    for j in range(k_rem):
        phase_j = (((seed_idx * 131 + j + 1) * phi) % 1.0)
        t_pos = (j + phase_j) * w_sub
        while t_pos > cum_end and cur_i + 1 < len(rem_items):
            cur_i += 1
            cur_u, cur_p = rem_items[cur_i]
            cum_end += cur_p
        if run_c > 0 and cur_u == last_u:
            run_c += 1
        else:
            if run_c > 0:
                out_p.append((last_u, run_c * w_sub, sig_v))
            last_u = cur_u
            run_c = 1
    if run_c > 0:
        out_p.append((last_u, run_c * w_sub, sig_v))
    return out_p


def _stratified_resample_dp_states(
    next_states: list[tuple[float, float, tuple[tuple[int, int], ...]]],
    max_states: int,
) -> list[tuple[float, float, tuple[tuple[int, int], ...]]]:
    """Exact (u, sig) deduplication + per-signature & per-atomic-condition mass-exact stratified resampling.

    Guarantees:
      1. When active signature count <= max_states // 2, EVERY signature receives k_sig >= 1
         particles whose weights sum to that signature's EXACT probability mass (zero Weyl gap extinction!).
      2. When composite signature count > max_states // 2, EVERY rare atomic (head_idx, eid) condition
         is explicitly protected with mass-exact stratified particles before bulk resampling (zero FIFO starvation!).
    """
    dedup: dict[tuple[int, tuple[tuple[int, int], ...]], list[float]] = {}
    for u_v, p_v, sig_v in next_states:
        key = (round(u_v * 1_000_000_000.0), sig_v)
        acc = dedup.get(key)
        if acc is None:
            dedup[key] = [u_v * p_v, p_v]
        else:
            acc[0] += u_v * p_v
            acc[1] += p_v

    unique_states = [
        (wp[0] / wp[1], wp[1], key[1])
        for key, wp in dedup.items()
        if wp[1] > 1e-15
    ]
    if len(unique_states) <= max_states:
        return unique_states

    tot_m = math.fsum(s[1] for s in unique_states)
    if tot_m <= 1e-15:
        return unique_states[:max_states]

    m_particles = max(1024, max_states // 2)
    by_sig: dict[tuple[tuple[int, int], ...], list[tuple[float, float]]] = defaultdict(list)
    for u_v, p_v, sig_v in unique_states:
        by_sig[sig_v].append((u_v, p_v))

    # Case 1: Active signature count fits in particle budget -> allocate k_sig >= 1 mass-exact particles per signature!
    if len(by_sig) <= m_particles:
        min_per_sig = 4 if len(by_sig) <= (max_states // 8) else (2 if len(by_sig) <= (max_states // 4) else 1)
        out_exact_sigs: list[tuple[float, float, tuple[tuple[int, int], ...]]] = []
        for sig_idx, (sig_v, s_items) in enumerate(by_sig.items()):
            s_mass = math.fsum(p_v for _, p_v in s_items)
            if s_mass <= 1e-15:
                continue
            k_sig = max(min_per_sig, round(m_particles * (s_mass / tot_m)))
            out_exact_sigs.extend(
                _sample_sorted_bucket_particles(sig_v, s_items, s_mass, k_sig, sig_idx)
            )
        return out_exact_sigs

    # Case 2: Ultra-high composite signature count (> m_particles) in a single connected component.
    # First guarantee survival of every rare atomic (head_idx, eid) condition with exact marginal mass!
    approx_step = tot_m / m_particles
    atom_mass: dict[tuple[int, int], float] = defaultdict(float)
    for _, p_v, sig_v in unique_states:
        for pair in sig_v:
            atom_mass[pair] += p_v

    rare_atoms = {pair for pair, m_a in atom_mass.items() if m_a < 8.0 * approx_step}
    preserved: list[tuple[float, float, tuple[tuple[int, int], ...]]] = []
    bulk_states: list[tuple[float, float, tuple[tuple[int, int], ...]]] = []

    if rare_atoms:
        # Group states that carry any rare atomic condition by their primary (rarest) atomic condition
        by_rare_atom: dict[tuple[int, int], list[tuple[float, float, tuple[tuple[int, int], ...]]]] = defaultdict(list)
        for u_v, p_v, sig_v in unique_states:
            hit_atoms = [pair for pair in sig_v if pair in rare_atoms]
            if hit_atoms:
                rarest = min(hit_atoms, key=lambda pr: atom_mass[pr])
                by_rare_atom[rarest].append((u_v, p_v, sig_v))
            else:
                bulk_states.append((u_v, p_v, sig_v))

        phi = 0.6180339887498949
        for a_idx, (_, a_states) in enumerate(by_rare_atom.items()):
            a_states.sort(key=lambda item: (item[0], item[2]))
            a_mass = math.fsum(s[1] for s in a_states)
            if len(a_states) <= 8:
                preserved.extend(a_states)
                continue
            # Keep worst atom + 7 Weyl-stratified particles with exact total mass a_mass
            u0, p0, s0 = a_states[0]
            preserved.append((u0, p0, s0))
            rem_a = a_mass - p0
            if rem_a > 1e-15:
                w_a = rem_a / 7.0
                ci = 1
                cu, cp, cs = a_states[1]
                ce = cp
                for j in range(7):
                    tp = (j + (((a_idx * 37 + j + 1) * phi) % 1.0)) * w_a
                    while tp > ce and ci + 1 < len(a_states):
                        ci += 1
                        cu, cp, cs = a_states[ci]
                        ce += cp
                    preserved.append((cu, w_a, cs))
    else:
        bulk_states = list(unique_states)

    if not bulk_states:
        return preserved

    # Global extreme lower-tail preservation + Weyl golden-ratio stratified resampling on bulk_states
    bulk_states.sort(key=lambda item: (item[0], item[2]))
    bulk_tot = math.fsum(s[1] for s in bulk_states)
    max_tail_keep = max(32, max_states // 16)
    tail_mass_cap = 0.002 * bulk_tot
    exact_tail_m = 0.0
    idx_start = 0
    if bulk_states[0][1] <= 0.05 * bulk_tot:
        preserved.append(bulk_states[0])
        exact_tail_m += bulk_states[0][1]
        idx_start = 1
    while (
        idx_start < len(bulk_states)
        and idx_start < max_tail_keep
        and (exact_tail_m + bulk_states[idx_start][1]) <= tail_mass_cap
    ):
        preserved.append(bulk_states[idx_start])
        exact_tail_m += bulk_states[idx_start][1]
        idx_start += 1

    rem_states = bulk_states[idx_start:]
    rem_m = bulk_tot - exact_tail_m
    if not rem_states or rem_m <= 1e-15:
        return preserved

    rem_states.sort(key=lambda item: (item[2], item[0]))
    phi = 0.6180339887498949
    w_unit = rem_m / m_particles
    step_c = rem_m / m_particles
    cur_idx = 0
    cur_u, cur_p, cur_sig = rem_states[0]
    cum_end = cur_p
    last_u = cur_u
    last_sig = cur_sig
    run_count = 0

    for k in range(m_particles):
        t_pos = (k + (((k + 1) * phi) % 1.0)) * step_c
        while t_pos > cum_end and cur_idx + 1 < len(rem_states):
            cur_idx += 1
            cur_u, cur_p, cur_sig = rem_states[cur_idx]
            cum_end += cur_p
        if run_count > 0 and cur_u == last_u and cur_sig == last_sig:
            run_count += 1
        else:
            if run_count > 0:
                preserved.append((last_u, run_count * w_unit, last_sig))
            last_u = cur_u
            last_sig = cur_sig
            run_count = 1
    if run_count > 0:
        preserved.append((last_u, run_count * w_unit, last_sig))
    return preserved


def _convolve_1d_utility_distributions(
    acc_dist: list[tuple[float, float]],
    comp_dist: list[tuple[float, float]],
    max_states: int,
) -> list[tuple[float, float]]:
    """Convolve two independent 1D discrete utility distributions with tail-preserving deduplication."""
    if len(comp_dist) == 1 and abs(comp_dist[0][0]) <= 1e-15:
        return acc_dist
    dedup_1d: dict[int, list[float]] = {}
    for u_a, p_a in acc_dist:
        if p_a <= 1e-15:
            continue
        for u_b, p_b in comp_dist:
            p_ab = p_a * p_b
            if p_ab <= 1e-15:
                continue
            u_ab = u_a + u_b
            k_u = round(u_ab * 1_000_000_000.0)
            entry = dedup_1d.get(k_u)
            if entry is None:
                dedup_1d[k_u] = [u_ab * p_ab, p_ab]
            else:
                entry[0] += u_ab * p_ab
                entry[1] += p_ab

    merged = [(wp[0] / wp[1], wp[1]) for wp in dedup_1d.values() if wp[1] > 1e-15]
    if len(merged) <= max_states:
        return merged

    merged.sort(key=lambda pair: pair[0])
    tot = math.fsum(p for _, p in merged)
    # Keep lowest 1,024 tail atoms exact, then sample remaining mass across m_1d equal strata
    keep_n = min(len(merged) - 1, max(256, max_states // 8))
    kept = list(merged[:keep_n])
    kept_m = math.fsum(p for _, p in kept)
    rem = merged[keep_n:]
    rem_m = tot - kept_m
    if not rem or rem_m <= 1e-15:
        return kept
    n_b = max(1024, max_states // 2)
    step = rem_m / n_b
    cur_w = 0.0
    cur_p = 0.0
    for u_v, p_v in rem:
        if p_v >= step:
            if cur_p > 1e-15:
                kept.append((cur_w / cur_p, cur_p))
                cur_w = 0.0
                cur_p = 0.0
            kept.append((u_v, p_v))
            continue
        if cur_p > 1e-15 and (cur_p + p_v > step):
            kept.append((cur_w / cur_p, cur_p))
            cur_w = 0.0
            cur_p = 0.0
        cur_w += u_v * p_v
        cur_p += p_v
    if cur_p > 1e-15:
        kept.append((cur_w / cur_p, cur_p))
    return kept


def _solve_connected_component_dp(
    comp_specs: Sequence[HeadSpec],
    coherent_probs: Mapping[str, Mapping[str, float]],
    action_utilities: Mapping[str, Mapping[str, float]],
    comp_rules: Sequence[CrossHeadRule],
    max_states: int,
) -> list[tuple[float, float]] | None:
    """Solve exact or signature-stratified joint utility distribution for one connected head component."""
    comp_by_name = {s.name: s for s in comp_specs}
    cond_children: dict[str, list[HeadSpec]] = defaultdict(list)
    for sp in comp_specs:
        if sp.conditional_head is not None and sp.conditional_head in comp_by_name:
            cond_children[sp.conditional_head].append(sp)

    ordered: list[HeadSpec] = []
    visited: set[str] = set()
    visiting: set[str] = set()

    def _check_ancestors(sp: HeadSpec) -> None:
        if sp.name in visited:
            return
        if sp.name in visiting:
            raise ValueError(f"Cyclic conditional_head dependency involving {sp.name!r}")
        visiting.add(sp.name)
        if sp.conditional_head is not None and sp.conditional_head in comp_by_name:
            _check_ancestors(comp_by_name[sp.conditional_head])
        visiting.remove(sp.name)
        visited.add(sp.name)

    for sp in comp_specs:
        _check_ancestors(sp)

    emitted: set[str] = set()

    def _emit_subtree(sp: HeadSpec) -> None:
        if sp.name in emitted:
            return
        emitted.add(sp.name)
        ordered.append(sp)
        for child_sp in cond_children.get(sp.name, ()):
            _emit_subtree(child_sp)

    for sp in comp_specs:
        if sp.conditional_head is None or sp.conditional_head not in comp_by_name:
            _emit_subtree(sp)
    dp_specs = tuple(ordered)

    head_index = {s.name: idx for idx, s in enumerate(dp_specs)}
    max_dependent_step: dict[int, int] = defaultdict(lambda: -1)
    future_rule_effects: dict[int, dict[str, list[tuple[str, int, str, float]]]] = {
        idx: defaultdict(list) for idx in range(len(dp_specs))
    }
    raw_rules_by_second: dict[int, list[tuple[int, str, str, float]]] = defaultdict(list)

    for rule in comp_rules:
        ia = head_index[rule.head_a]
        ib = head_index[rule.head_b]
        if ia < ib:
            raw_rules_by_second[ib].append((ia, rule.label_a, rule.label_b, rule.penalty))
            future_rule_effects[ia][rule.label_a].append(("R", ib, rule.label_b, rule.penalty))
            max_dependent_step[ia] = max(max_dependent_step[ia], ib)
        else:
            raw_rules_by_second[ia].append((ib, rule.label_b, rule.label_a, rule.penalty))
            future_rule_effects[ib][rule.label_b].append(("R", ia, rule.label_a, rule.penalty))
            max_dependent_step[ib] = max(max_dependent_step[ib], ia)

    for idx, sp in enumerate(dp_specs):
        if sp.conditional_head is not None and sp.conditional_head in head_index:
            p_idx = head_index[sp.conditional_head]
            max_dependent_step[p_idx] = max(max_dependent_step[p_idx], idx)
            for cl in sp.conditional_labels:
                future_rule_effects[p_idx][cl].append(("C", idx, sp.name, 1.0))

    effect_id_by_head_lbl: dict[int, dict[str, int]] = {}
    for h_idx, sp in enumerate(dp_specs):
        profile_to_id: dict[tuple[tuple[str, int, str, float], ...], int] = {}
        lbl_to_eid: dict[str, int] = {}
        for lbl in sp.labels:
            prof = tuple(sorted(future_rule_effects[h_idx].get(lbl, ())))
            if not prof:
                continue
            if prof not in profile_to_id:
                profile_to_id[prof] = len(profile_to_id) + 1
            lbl_to_eid[lbl] = profile_to_id[prof]
        effect_id_by_head_lbl[h_idx] = lbl_to_eid

    rules_by_second_head: dict[int, list[tuple[int, int, str, float]]] = defaultdict(list)
    for ib, r_list in raw_rules_by_second.items():
        seen_e_rules: set[tuple[int, int, str, float]] = set()
        for ia, lbl_a, lbl_b, pen in r_list:
            eid = effect_id_by_head_lbl[ia].get(lbl_a)
            if eid is not None:
                key_r = (ia, eid, lbl_b, pen)
                if key_r not in seen_e_rules:
                    seen_e_rules.add(key_r)
                    rules_by_second_head[ib].append(key_r)

    cond_eids_by_head: dict[int, tuple[int, frozenset[int]] | None] = {}
    for idx, sp in enumerate(dp_specs):
        if sp.conditional_head is not None and sp.conditional_head in head_index:
            p_idx = head_index[sp.conditional_head]
            eids = frozenset(
                effect_id_by_head_lbl[p_idx][cl]
                for cl in sp.conditional_labels
                if cl in effect_id_by_head_lbl[p_idx]
            )
            cond_eids_by_head[idx] = (p_idx, eids)
        else:
            cond_eids_by_head[idx] = None

    states: list[tuple[float, float, tuple[tuple[int, int], ...]]] = [(0.0, 1.0, ())]
    for h_idx, spec in enumerate(dp_specs):
        dist = coherent_probs[spec.name]
        u_map = action_utilities[spec.name]
        active_rules = rules_by_second_head.get(h_idx, ())
        cond_info = cond_eids_by_head[h_idx]
        keep_cur = max_dependent_step[h_idx] > h_idx
        eid_map = effect_id_by_head_lbl[h_idx]

        next_states: list[tuple[float, float, tuple[tuple[int, int], ...]]] = []
        for u_acc, p_acc, sig in states:
            if p_acc <= 1e-15:
                continue
            is_active = True
            if cond_info is not None:
                c_pidx, c_eids = cond_info
                is_active = any(pi == c_pidx and pe in c_eids for pi, pe in sig)
            pruned_sig = tuple(pair for pair in sig if max_dependent_step[pair[0]] > h_idx)
            if not is_active:
                next_states.append((u_acc, p_acc, pruned_sig))
                continue

            for lbl in spec.labels:
                p_lbl = dist[lbl]
                if p_lbl <= 1e-15:
                    continue
                p_new = p_acc * p_lbl
                if active_rules and sig:
                    blocked = False
                    for prev_idx, prev_eid, cur_lbl, penalty in active_rules:
                        if cur_lbl == lbl and (prev_idx, prev_eid) in sig:
                            if penalty >= 8.0:
                                blocked = True
                                break
                            p_new *= math.exp(-penalty)
                    if blocked or p_new <= 1e-15:
                        continue
                eid_cur = eid_map.get(lbl) if keep_cur else None
                new_sig = (*pruned_sig, (h_idx, eid_cur)) if eid_cur is not None else pruned_sig
                next_states.append((u_acc + u_map[lbl], p_new, new_sig))

        if len(next_states) > max_states:
            states = _stratified_resample_dp_states(next_states, max_states)
        else:
            states = next_states

    comp_mass = math.fsum(s[1] for s in states)
    if comp_mass <= 1e-15:
        return None
    inv_c = 1.0 / comp_mass
    return [(u_v, p_v * inv_c) for u_v, p_v, _ in states]


def _coherent_joint_utility_stats(
    coherent_probs: Mapping[str, Mapping[str, float]],
    action_utilities: Mapping[str, Mapping[str, float]],
    action_cost: float,
    specs: Sequence[HeadSpec],
    cross_rules: Sequence[CrossHeadRule],
    cvar_alpha: float,
    *,
    max_states: int = 16384,
) -> tuple[float, float, float]:
    """Compute exact (expected_utility, cvar_alpha, worst_case_utility) over coherent joint posterior."""
    spec_by_name = {s.name: s for s in specs}
    adj: dict[str, set[str]] = {s.name: set() for s in specs}
    valid_rules: list[CrossHeadRule] = []
    for rule in cross_rules:
        if rule.head_a in spec_by_name and rule.head_b in spec_by_name:
            adj[rule.head_a].add(rule.head_b)
            adj[rule.head_b].add(rule.head_a)
            valid_rules.append(rule)
    for sp in specs:
        if sp.conditional_head is not None and sp.conditional_head in spec_by_name:
            adj[sp.name].add(sp.conditional_head)
            adj[sp.conditional_head].add(sp.name)

    # Partition into independent connected components so disconnected sub-graphs never dilute each other's state budget!
    seen_comp: set[str] = set()
    components: list[list[HeadSpec]] = []
    for sp in specs:
        if sp.name in seen_comp:
            continue
        comp_names: list[str] = []
        queue = [sp.name]
        seen_comp.add(sp.name)
        q_i = 0
        while q_i < len(queue):
            cur_n = queue[q_i]
            q_i += 1
            comp_names.append(cur_n)
            for nb in adj[cur_n]:
                if nb not in seen_comp:
                    seen_comp.add(nb)
                    queue.append(nb)
        name_set = set(comp_names)
        components.append([s for s in specs if s.name in name_set])

    acc_1d: list[tuple[float, float]] = [(-action_cost, 1.0)]
    for comp_specs in components:
        c_names = {s.name for s in comp_specs}
        if len(comp_specs) == 1 and comp_specs[0].conditional_head is None:
            s0 = comp_specs[0]
            c_dist: list[tuple[float, float]] | None = [
                (action_utilities[s0.name][lbl], coherent_probs[s0.name][lbl])
                for lbl in s0.labels
                if coherent_probs[s0.name][lbl] > 1e-15
            ]
        else:
            c_rules = [r for r in valid_rules if r.head_a in c_names and r.head_b in c_names]
            c_dist = _solve_connected_component_dp(
                comp_specs, coherent_probs, action_utilities, c_rules, max_states
            )
        if c_dist is None:
            exp_u = -action_cost + math.fsum(
                _transitive_active_prob(s, coherent_probs, spec_by_name)
                * coherent_probs[s.name][lbl]
                * action_utilities[s.name][lbl]
                for s in specs
                for lbl in s.labels
            )
            return (exp_u, exp_u, exp_u)
        acc_1d = _convolve_1d_utility_distributions(acc_1d, c_dist, max_states)

    total_mass = math.fsum(p_v for _, p_v in acc_1d)
    inv_mass = 1.0 / max(1e-15, total_mass)
    norm_outcomes = [(u_v, p_v * inv_mass) for u_v, p_v in acc_1d]
    norm_outcomes.sort(key=lambda pair: pair[0])

    exp_u = math.fsum(u_v * p_v for u_v, p_v in norm_outcomes)
    rem = cvar_alpha
    tail_weighted = 0.0
    for u_v, p_v in norm_outcomes:
        take = min(rem, p_v)
        tail_weighted += take * u_v
        rem -= take
        if rem <= 1e-15:
            break
    cvar_val = tail_weighted / cvar_alpha

    worst_u = norm_outcomes[0][0]
    cum_worst_p = 0.0
    for u_v, p_v in norm_outcomes:
        cum_worst_p += p_v
        if cum_worst_p >= 1e-4 - 1e-15:
            worst_u = u_v
            break
    return (float(exp_u), float(cvar_val), float(worst_u))


@dataclass(frozen=True)
class InterventionRankingReport:
    """Single-state counterfactual intervention ranking with CVaR downside risk and no-op dominance guard."""

    recommended_action: str
    recommended_label: str
    baseline_action: str
    noop_dominance_held: bool
    switching_margin: float
    cvar_alpha: float
    cvar_weight: float
    baseline_expected_utility: float
    baseline_cvar_utility: float
    baseline_risk_adjusted_utility: float
    recommended_expected_utility: float
    recommended_cvar_utility: float
    recommended_delta_utility: float
    ranked_interventions: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommended_action": self.recommended_action,
            "recommended_label": self.recommended_label,
            "baseline_action": self.baseline_action,
            "noop_dominance_held": self.noop_dominance_held,
            "switching_margin": round(self.switching_margin, 6),
            "cvar_alpha": round(self.cvar_alpha, 6),
            "cvar_weight": round(self.cvar_weight, 6),
            "baseline_expected_utility": round(self.baseline_expected_utility, 6),
            "baseline_cvar_utility": round(self.baseline_cvar_utility, 6),
            "baseline_risk_adjusted_utility": round(self.baseline_risk_adjusted_utility, 6),
            "recommended_expected_utility": round(self.recommended_expected_utility, 6),
            "recommended_cvar_utility": round(self.recommended_cvar_utility, 6),
            "recommended_delta_utility": round(self.recommended_delta_utility, 6),
            "ranked_interventions": list(self.ranked_interventions),
        }


def rank_counterfactual_interventions(
    head_specs: Sequence[HeadSpec | Mapping[str, Any]],
    interventions: Sequence[InterventionSpec | Mapping[str, Any]],
    utility_matrix: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    state_features: Mapping[str, Any] | None = None,
    base_probs: Mapping[str, Mapping[str, Any]] | None = None,
    action_probs: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    predictor_fn: Callable[[Mapping[str, Any]], Mapping[str, Mapping[str, Any]]] | None = None,
    baseline_action: str | None = None,
    switching_margin: float = 0.03,
    cvar_alpha: float = 0.10,
    cvar_weight: float = 0.25,
    max_cvar_drop: float | None = None,
    state_premasks: Sequence[StatePreMaskRule | Mapping[str, Any]] = (),
    cross_head_rules: Sequence[CrossHeadRule | Mapping[str, Any]] = (),
) -> InterventionRankingReport:
    """Rank counterfactual interventions under coupled multi-head posterior utility and CVaR downside risk."""
    specs = _parse_unique_head_specs(head_specs)
    if not isinstance(interventions, Sequence) or isinstance(interventions, (str, bytes)) or not interventions:
        raise ValueError("interventions must be a non-empty sequence")
    iv_specs = [InterventionSpec.from_obj(iv) for iv in interventions]

    margin_val = _require_finite(switching_margin, "switching_margin")
    if margin_val < 0.0:
        raise ValueError(f"switching_margin must be >= 0, got {switching_margin!r}")
    ca_val = _require_finite(cvar_alpha, "cvar_alpha")
    if not (0.0 < ca_val <= 1.0):
        raise ValueError(f"cvar_alpha must be in (0, 1], got {cvar_alpha!r}")
    cw_val = _require_finite(cvar_weight, "cvar_weight")
    if not (0.0 <= cw_val <= 1.0):
        raise ValueError(f"cvar_weight must be in [0, 1], got {cvar_weight!r}")
    max_drop_val = (
        _require_finite(max_cvar_drop, "max_cvar_drop") if max_cvar_drop is not None else None
    )
    if max_drop_val is not None and max_drop_val < 0.0:
        raise ValueError(f"max_cvar_drop must be >= 0, got {max_cvar_drop!r}")

    if predictor_fn is None and base_probs is None and action_probs is None:
        raise ValueError("Provide at least one of predictor_fn, base_probs, or action_probs")

    premasks = tuple(StatePreMaskRule.from_obj(r) for r in state_premasks)
    cross_rules = tuple(CrossHeadRule.from_obj(r) for r in cross_head_rules)
    _validate_cross_rules_specs(specs, premasks, cross_rules)

    # Ensure unique intervention names and resolve baseline_action (inserting synthetic noop if absent).
    seen_names: set[str] = set()
    for iv in iv_specs:
        if iv.name in seen_names:
            raise ValueError(f"Duplicate InterventionSpec name {iv.name!r}")
        seen_names.add(iv.name)

    if baseline_action is not None:
        base_name = _require_str(baseline_action, "baseline_action")
        if base_name not in seen_names:
            iv_specs.insert(0, InterventionSpec(name=base_name, label="Baseline (No-Op)", is_noop=True))
            seen_names.add(base_name)
    else:
        noop_cands = [iv.name for iv in iv_specs if iv.is_noop]
        if noop_cands:
            base_name = noop_cands[0]
        elif "noop" in seen_names:
            base_name = "noop"
        else:
            base_name = "noop"
            iv_specs.insert(0, InterventionSpec(name="noop", label="Baseline (No-Op)", is_noop=True))
            seen_names.add("noop")

    spec_by_name = {s.name: s for s in specs}
    cached_unchanged_coherent: tuple[dict[str, dict[str, float]], tuple[str, ...], tuple[str, ...]] | None = None

    def _eval_single(iv: InterventionSpec) -> dict[str, Any]:
        nonlocal cached_unchanged_coherent
        is_pure_utility = (
            (action_probs is None or iv.name not in action_probs)
            and predictor_fn is None
            and base_probs is not None
            and not iv.feature_deltas
            and not iv.feature_overrides
            and not iv.feature_bounds
            and not iv.head_logit_deltas
            and iv.transform_fn is None
        )
        if is_pure_utility:
            x_iv = dict(state_features or {})
            if cached_unchanged_coherent is None:
                shifted_p = iv.apply_head_logit_shifts(base_probs, specs)
                cached_unchanged_coherent = project_coherent_multi_head(
                    shifted_p,
                    specs,
                    state_features=x_iv,
                    state_premasks=premasks,
                    cross_head_rules=cross_rules,
                )
            coherent, pm_fired, cr_fired = cached_unchanged_coherent
        else:
            x_iv = iv.apply_to_features(state_features)
            if action_probs is not None and iv.name in action_probs:
                raw_p = action_probs[iv.name]
            elif predictor_fn is not None:
                raw_p = predictor_fn(x_iv)
            elif base_probs is not None:
                raw_p = base_probs
            else:
                raise ValueError(f"Missing probability forecast for intervention {iv.name!r}")

            shifted_p = iv.apply_head_logit_shifts(raw_p, specs)
            coherent, pm_fired, cr_fired = project_coherent_multi_head(
                shifted_p,
                specs,
                state_features=x_iv,
                state_premasks=premasks,
                cross_head_rules=cross_rules,
            )
        u_table = _resolve_action_head_utilities(iv.name, specs, utility_matrix)
        exp_u, cvar_u, worst_u = _coherent_joint_utility_stats(
            coherent,
            u_table,
            iv.action_cost,
            specs,
            cross_rules,
            ca_val,
        )
        risk_adj_u = (1.0 - cw_val) * exp_u + cw_val * cvar_u
        violations = [g.code for g in iv.forbidden_when if g.matches(state_features)]
        if iv.worst_case_cvar_floor is not None and cvar_u < iv.worst_case_cvar_floor - 1e-12:
            violations.append("WORST_DECILE_CVAR_FLOOR")
        return {
            "spec": iv,
            "features": x_iv,
            "coherent_probs": coherent,
            "u_table": u_table,
            "expected_utility": exp_u,
            "cvar_utility": cvar_u,
            "worst_case_utility": worst_u,
            "risk_adjusted_utility": risk_adj_u,
            "violations": violations,
            "premasks_fired": pm_fired,
            "cross_rules_fired": cr_fired,
        }

    eval_by_name = {iv.name: _eval_single(iv) for iv in iv_specs}
    base_ev = eval_by_name[base_name]
    base_exp = base_ev["expected_utility"]
    base_cvar = base_ev["cvar_utility"]
    base_risk_adj = base_ev["risk_adjusted_utility"]
    base_probs_coh = base_ev["coherent_probs"]
    base_u_table = base_ev["u_table"]

    candidates_out: list[dict[str, Any]] = []
    for iv in iv_specs:
        ev = eval_by_name[iv.name]
        violations = list(ev["violations"])
        if (
            iv.name != base_name
            and max_drop_val is not None
            and (base_cvar - ev["cvar_utility"]) > max_drop_val + 1e-12
        ):
            violations.append("EXCESS_DOWNSIDE_TAIL_REGRESSION")
        guard_ok = len(violations) == 0

        delta_exp = ev["expected_utility"] - base_exp
        delta_cvar = ev["cvar_utility"] - base_cvar
        delta_risk_adj = ev["risk_adjusted_utility"] - base_risk_adj

        # Attribute primary neutralized hazard head/label vs baseline.
        hazard_gains: list[tuple[float, str, str, float, float]] = []
        general_gains: list[tuple[float, str, str, float, float]] = []
        for s in specs:
            p0_act = _transitive_active_prob(s, base_probs_coh, spec_by_name)
            pa_act = _transitive_active_prob(s, ev["coherent_probs"], spec_by_name)
            for lbl in s.labels:
                u0 = base_u_table[s.name][lbl]
                p0 = p0_act * base_probs_coh[s.name][lbl]
                ua = ev["u_table"][s.name][lbl]
                pa = pa_act * ev["coherent_probs"][s.name][lbl]
                contrib_gain = (pa * ua) - (p0 * u0)
                item = (contrib_gain, s.name, lbl, p0, pa)
                if u0 < -1e-9:
                    hazard_gains.append(item)
                general_gains.append(item)

        best_hazard_obj: dict[str, Any] | None = None
        pool = [x for x in hazard_gains if x[0] > 1e-6] or [x for x in general_gains if x[0] > 1e-6]
        if iv.name != base_name and pool:
            pool.sort(key=lambda tup: (-tup[0], tup[1], tup[2]))
            gain_v, h_best, l_best, p0_best, pa_best = pool[0]
            best_hazard_obj = {
                "head": h_best,
                "label": l_best,
                "utility_gain": round(gain_v, 6),
                "baseline_prob": round(p0_best, 6),
                "post_intervention_prob": round(pa_best, 6),
            }

        top1_by_head = {
            s.name: max(s.labels, key=lambda k: ev["coherent_probs"][s.name][k])
            for s in specs
        }
        candidates_out.append(
            {
                "action": iv.name,
                "label": iv.label,
                "is_noop": iv.name == base_name or iv.is_noop,
                "guard_ok": guard_ok,
                "guard_violations": violations,
                "expected_utility": round(ev["expected_utility"], 6),
                "worst_decile_cvar": round(ev["cvar_utility"], 6),
                "worst_case_utility": round(ev["worst_case_utility"], 6),
                "risk_adjusted_utility": round(ev["risk_adjusted_utility"], 6),
                "delta_expected_utility": round(delta_exp, 6),
                "delta_cvar": round(delta_cvar, 6),
                "delta_utility": round(delta_risk_adj, 6),
                "action_cost": round(iv.action_cost, 6),
                "primary_neutralized_hazard": best_hazard_obj,
                "post_intervention_top1": top1_by_head,
                "_raw_risk_adj": ev["risk_adjusted_utility"],
                "_raw_exp": ev["expected_utility"],
                "_raw_delta_risk": delta_risk_adj,
                "_raw_delta_exp": delta_exp,
            }
        )

    candidates_out.sort(
        key=lambda c: (
            0 if c["guard_ok"] else 1,
            -c["_raw_risk_adj"],
            -c["_raw_exp"],
            0 if c["action"] == base_name else 1,
            c["action"],
        )
    )

    base_guard_ok = len(base_ev["violations"]) == 0

    def _beats_baseline(c: Mapping[str, Any]) -> bool:
        if c["action"] == base_name or not c["guard_ok"]:
            return False
        if not base_guard_ok:
            return True
        return bool(c["_raw_delta_risk"] > margin_val + 1e-12)

    chosen_name = base_name
    noop_held = True
    for cand in candidates_out:
        if _beats_baseline(cand):
            chosen_name = cand["action"]
            noop_held = False
            break

    final_ranked: list[dict[str, Any]] = []
    chosen_entry: dict[str, Any] | None = None
    for rank_idx, cand in enumerate(candidates_out, start=1):
        clean_c = {k: v for k, v in cand.items() if not k.startswith("_")}
        clean_c["rank"] = rank_idx
        clean_c["recommended"] = clean_c["action"] == chosen_name
        clean_c["beats_switching_margin"] = _beats_baseline(cand)
        if clean_c["action"] == chosen_name:
            chosen_entry = clean_c
        final_ranked.append(clean_c)

    assert chosen_entry is not None
    chosen_ev = eval_by_name[chosen_name]
    return InterventionRankingReport(
        recommended_action=chosen_name,
        recommended_label=str(chosen_entry["label"]),
        baseline_action=base_name,
        noop_dominance_held=noop_held,
        switching_margin=margin_val,
        cvar_alpha=ca_val,
        cvar_weight=cw_val,
        baseline_expected_utility=base_exp,
        baseline_cvar_utility=base_cvar,
        baseline_risk_adjusted_utility=base_risk_adj,
        recommended_expected_utility=chosen_ev["expected_utility"],
        recommended_cvar_utility=chosen_ev["cvar_utility"],
        recommended_delta_utility=chosen_ev["risk_adjusted_utility"] - base_risk_adj,
        ranked_interventions=tuple(final_ranked),
    )


@dataclass(frozen=True)
class InterventionPolicyEvalReport:
    """Group-sealed evaluation of counterfactual intervention policy vs default no-op action."""

    verdict: str
    eval_cohort_source: str
    eval_cases: int
    eval_groups: int
    baseline_action: str
    switching_margin: float
    cvar_alpha: float
    switch_rate: float
    noop_retention_rate: float
    guard_blocked_candidates_total: int
    baseline_expected_utility_mean: float
    policy_expected_utility_mean: float
    expected_utility_lift_ci95: tuple[float, float, float]
    cvar_lift_ci95: tuple[float, float, float]
    realized_utility_lift_ci95: tuple[float, float, float] | None
    disguised_realized_utility_lift_mean: float | None
    action_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "eval_cohort_source": self.eval_cohort_source,
            "eval_cases": self.eval_cases,
            "eval_groups": self.eval_groups,
            "baseline_action": self.baseline_action,
            "switching_margin": round(self.switching_margin, 6),
            "cvar_alpha": round(self.cvar_alpha, 6),
            "switch_rate": round(self.switch_rate, 6),
            "noop_retention_rate": round(self.noop_retention_rate, 6),
            "guard_blocked_candidates_total": self.guard_blocked_candidates_total,
            "baseline_expected_utility_mean": round(self.baseline_expected_utility_mean, 6),
            "policy_expected_utility_mean": round(self.policy_expected_utility_mean, 6),
            "expected_utility_lift_ci95": list(self.expected_utility_lift_ci95),
            "cvar_lift_ci95": list(self.cvar_lift_ci95),
            "realized_utility_lift_ci95": (
                list(self.realized_utility_lift_ci95)
                if self.realized_utility_lift_ci95 is not None
                else None
            ),
            "disguised_realized_utility_lift_mean": (
                round(self.disguised_realized_utility_lift_mean, 6)
                if self.disguised_realized_utility_lift_mean is not None
                else None
            ),
            "action_counts": dict(self.action_counts),
        }


def evaluate_intervention_policy(
    records: Sequence[Mapping[str, Any]],
    head_specs: Sequence[HeadSpec | Mapping[str, Any]],
    interventions: Sequence[InterventionSpec | Mapping[str, Any]],
    utility_matrix: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    source_tier: str | None = None,
    predictor_fn: Callable[[Mapping[str, Any]], Mapping[str, Mapping[str, Any]]] | None = None,
    baseline_action: str | None = None,
    switching_margin: float = 0.03,
    cvar_alpha: float = 0.10,
    cvar_weight: float = 0.25,
    max_cvar_drop: float | None = None,
    state_premasks: Sequence[StatePreMaskRule | Mapping[str, Any]] = (),
    cross_head_rules: Sequence[CrossHeadRule | Mapping[str, Any]] = (),
    disguise_slice: str = "disguised_look",
    bootstrap_rounds: int = 500,
    seed: int = 29,
) -> InterventionPolicyEvalReport:
    """Evaluate counterfactual intervention ranking across sealed holdout groups."""
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("records must be a non-empty sequence")
    if isinstance(bootstrap_rounds, bool) or not isinstance(bootstrap_rounds, int) or bootstrap_rounds < 2:
        raise ValueError(f"bootstrap_rounds must be an integer >= 2, got {bootstrap_rounds!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    specs = tuple(HeadSpec.from_obj(s) for s in head_specs)
    iv_specs = [InterventionSpec.from_obj(iv) for iv in interventions]
    iv_cost_map = {iv.name: iv.action_cost for iv in iv_specs}

    eval_rows, eval_groups, _, cohort_source = _select_eval_cohort(records)

    base_exp_vals: list[float] = []
    pol_exp_vals: list[float] = []
    exp_lift_by_group: dict[str, list[float]] = defaultdict(list)
    cvar_lift_by_group: dict[str, list[float]] = defaultdict(list)
    realized_lift_by_group: dict[str, list[float]] = defaultdict(list)
    disg_realized_lifts: list[float] = []
    action_counts: dict[str, int] = defaultdict(int)
    switches = 0
    guard_blocks = 0
    resolved_base_action = baseline_action or "noop"

    spec_by_name = {s.name: s for s in specs}
    for idx, row in enumerate(eval_rows):
        gid = _require_group_id(row, idx)
        feats = row.get("features") if isinstance(row.get("features"), Mapping) else {}
        act_probs = row.get("action_probs") if isinstance(row.get("action_probs"), Mapping) else None
        has_usable_row_probs = (
            source_tier is not None
            or isinstance(row.get("probs"), Mapping)
            or isinstance(row.get("predictions"), Mapping)
            or (isinstance(row.get("tiers"), Mapping) and len(row["tiers"]) == 1)
        )
        if (predictor_fn is None or source_tier is not None) and has_usable_row_probs:
            raw_p = _extract_row_tier_probs(row, source_tier, idx)
        elif predictor_fn is None and act_probs is None:
            raw_p = _extract_row_tier_probs(row, source_tier, idx)
        else:
            raw_p = None

        ranking = rank_counterfactual_interventions(
            specs,
            iv_specs,
            utility_matrix,
            state_features=feats,
            base_probs=raw_p if predictor_fn is None else None,
            action_probs=act_probs,
            predictor_fn=predictor_fn,
            baseline_action=baseline_action,
            switching_margin=switching_margin,
            cvar_alpha=cvar_alpha,
            cvar_weight=cvar_weight,
            max_cvar_drop=max_cvar_drop,
            state_premasks=state_premasks,
            cross_head_rules=cross_head_rules,
        )
        resolved_base_action = ranking.baseline_action
        chosen = ranking.recommended_action
        action_counts[chosen] += 1
        if not ranking.noop_dominance_held:
            switches += 1
        guard_blocks += sum(1 for item in ranking.ranked_interventions if not item["guard_ok"])

        base_exp_vals.append(ranking.baseline_expected_utility)
        pol_exp_vals.append(ranking.recommended_expected_utility)
        exp_lift_by_group[gid].append(
            ranking.recommended_expected_utility - ranking.baseline_expected_utility
        )
        cvar_lift_by_group[gid].append(
            ranking.recommended_cvar_utility - ranking.baseline_cvar_utility
        )

        # Score realized utility against observed holdout targets when present.
        targets = row.get("targets")
        if targets is not None and not isinstance(targets, Mapping):
            raise ValueError(f"eval record {idx} 'targets' must be a mapping when provided")
        if isinstance(targets, Mapping) and any(v is not None for v in targets.values()):
            required_specs = [s for s in specs if _condition_is_satisfied(s, targets, spec_by_name)]
            if required_specs:
                for s in required_specs:
                    if s.name not in targets or targets[s.name] is None:
                        raise ValueError(
                            f"eval record {idx} active head {s.name!r} missing target label"
                        )
                    t_lbl = str(targets[s.name])
                    if t_lbl not in s.labels:
                        raise ValueError(
                            f"eval record {idx} head {s.name!r} unknown target {t_lbl!r}; expected one of {s.labels}"
                        )
                u_base_tbl = _resolve_action_head_utilities(resolved_base_action, specs, utility_matrix)
                u_pol_tbl = _resolve_action_head_utilities(chosen, specs, utility_matrix)
                base_cost = iv_cost_map.get(resolved_base_action, 0.0)
                pol_cost = iv_cost_map.get(chosen, 0.0)
                u_real_base = -base_cost + math.fsum(
                    u_base_tbl[s.name][str(targets[s.name])] for s in required_specs
                )
                u_real_pol = -pol_cost + math.fsum(
                    u_pol_tbl[s.name][str(targets[s.name])] for s in required_specs
                )
                r_lift = u_real_pol - u_real_base
                realized_lift_by_group[gid].append(r_lift)
                slices = {str(x) for x in (row.get("slices", ()) or ())}
                if bool(row.get("is_disguised")) or (disguise_slice in slices):
                    disg_realized_lifts.append(r_lift)

    exp_ci = _group_bootstrap_ci(exp_lift_by_group, rounds=bootstrap_rounds, seed=seed)
    cvar_ci = _group_bootstrap_ci(cvar_lift_by_group, rounds=bootstrap_rounds, seed=seed + 31)
    real_ci = (
        _group_bootstrap_ci(realized_lift_by_group, rounds=bootstrap_rounds, seed=seed + 63)
        if realized_lift_by_group
        else None
    )

    if cohort_source == "train_exploratory":
        verdict = "EXPLORATORY_NO_HOLDOUT_SPLIT"
    elif cohort_source == "val_fallback":
        verdict = "EXPLORATORY_VAL_SPLIT_ONLY"
    elif switches == 0:
        verdict = "KEEP_DEFAULT_NOOP_POLICY"
    elif len(eval_groups) < 2:
        verdict = "INSUFFICIENT_GROUPS_FOR_PROMOTION"
    elif real_ci is not None:
        if len(realized_lift_by_group) < 2:
            verdict = "INSUFFICIENT_GROUPS_FOR_PROMOTION"
        elif real_ci[0] > 0.0 and cvar_ci[0] >= -1e-6:
            verdict = "PROMOTE_INTERVENTION_POLICY"
        else:
            verdict = "KEEP_DEFAULT_NOOP_POLICY"
    elif exp_ci[0] > 0.0 and cvar_ci[0] >= -1e-6:
        verdict = "PROMOTE_INTERVENTION_POLICY"
    else:
        verdict = "KEEP_DEFAULT_NOOP_POLICY"

    n_eval = len(eval_rows)
    return InterventionPolicyEvalReport(
        verdict=verdict,
        eval_cohort_source=cohort_source,
        eval_cases=n_eval,
        eval_groups=len(eval_groups),
        baseline_action=resolved_base_action,
        switching_margin=switching_margin,
        cvar_alpha=cvar_alpha,
        switch_rate=switches / max(1, n_eval),
        noop_retention_rate=1.0 - (switches / max(1, n_eval)),
        guard_blocked_candidates_total=guard_blocks,
        baseline_expected_utility_mean=_mean(base_exp_vals),
        policy_expected_utility_mean=_mean(pol_exp_vals),
        expected_utility_lift_ci95=exp_ci,
        cvar_lift_ci95=cvar_ci,
        realized_utility_lift_ci95=real_ci,
        disguised_realized_utility_lift_mean=_mean(disg_realized_lifts) if disg_realized_lifts else None,
        action_counts=dict(sorted(action_counts.items())),
    )


def build_demo_conformal_action_payload(seed: int = 19) -> dict[str, Any]:
    """Build a domain-neutral 3-head conformal & counterfactual action-ranking benchmark payload."""
    base = build_demo_multi_head_payload(seed=seed)
    interventions = [
        InterventionSpec(
            name="noop_default",
            label="Default Unmodified Dispatch",
            is_noop=True,
            action_cost=0.0,
        ),
        InterventionSpec(
            name="engage_surge_shield",
            label="Engage Surge Shield & North Fast Reroute",
            head_logit_deltas=(
                ("mode_family", (("buffered", 0.9),)),
                ("route_corridor", (("north_fast", 1.1), ("deep_express", -0.8))),
            ),
            action_cost=0.04,
        ),
        InterventionSpec(
            name="staged_relief_reroute",
            label="Staged Central Mesh Relief Routing",
            head_logit_deltas=(
                ("mode_family", (("staged", 1.2), ("buffered", -1.1))),
                ("route_corridor", (("central_mesh", 1.2), ("deep_express", -0.9))),
            ),
            action_cost=0.03,
        ),
        InterventionSpec(
            name="high_span_express_boost",
            label="High-Span Express Corridor Boost",
            head_logit_deltas=(("route_corridor", (("deep_express", 1.3),)),),
            action_cost=0.02,
            forbidden_when=(
                ActionGuardRule("headroom_span", "<=", 5.0, "SPAN_CEILING_BLOCKS_EXPRESS"),
            ),
        ),
    ]

    utility_matrix: dict[str, dict[str, dict[str, float]]] = {
        "default": {
            "mode_family": {"direct": 0.44, "staged": 0.24, "buffered": 0.16},
            "surge_alert": {"surge_active": -1.35, "standard_load": 0.50, "idle_drop": 0.12},
            "route_corridor": {"north_fast": 0.38, "central_mesh": 0.30, "deep_express": 0.48},
        },
        "noop_default": {},
        "engage_surge_shield": {
            "mode_family": {"direct": 0.24, "staged": 0.20, "buffered": 0.34},
            "surge_alert": {"surge_active": -0.18, "standard_load": 0.26, "idle_drop": -0.18},
            "route_corridor": {"north_fast": 0.36, "central_mesh": 0.26, "deep_express": 0.18},
        },
        "staged_relief_reroute": {
            "mode_family": {"direct": 0.22, "staged": 0.46, "buffered": 0.10},
            "surge_alert": {"surge_active": -0.85, "standard_load": 0.32, "idle_drop": 0.64},
            "route_corridor": {"north_fast": 0.26, "central_mesh": 0.46, "deep_express": 0.24},
        },
        "high_span_express_boost": {
            "surge_alert": {"surge_active": -1.55, "standard_load": 0.54, "idle_drop": 0.20},
            "route_corridor": {"north_fast": 0.20, "central_mesh": 0.26, "deep_express": 0.62},
        },
    }

    return {
        **base,
        "source_tier": "tier3_coherent_posttrained",
        "uncalibrated_tier": "tier2_surface_specialist",
        "alpha": 0.10,
        "score_method": "lac",
        "baseline_action": "noop_default",
        "switching_margin": 0.04,
        "cvar_alpha": 0.10,
        "cvar_weight": 0.25,
        "interventions": [iv.to_dict() for iv in interventions],
        "utility_matrix": utility_matrix,
    }
