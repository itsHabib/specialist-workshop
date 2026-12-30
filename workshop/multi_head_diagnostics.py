"""Multi-head coupled decision diagnostics, disguise hard-negative mining, and incremental observation pricing.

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
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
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
    "project_coherent_multi_head",
    "evaluate_multi_head_bakeoff",
    "price_observation_bundles",
    "fit_multi_head_posttrain_calibrator",
    "export_multi_head_posttrain_bundle",
    "build_demo_multi_head_payload",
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
        if not isinstance(raw, Mapping):
            raise ValueError("HeadSpec must be an object")
        return cls(
            name=str(raw["name"]),
            labels=tuple(raw["labels"]),
            positive_labels=tuple(raw.get("positive_labels", ()) or ()),
            fp_cost=float(raw.get("fp_cost", 1.0)),
            fn_cost=float(raw.get("fn_cost", 1.0)),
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
    specs = tuple(HeadSpec.from_obj(s) for s in head_specs)
    premasks = tuple(StatePreMaskRule.from_obj(r) for r in state_premasks)
    cross_rules = tuple(CrossHeadRule.from_obj(r) for r in cross_head_rules)
    spec_by_name = {s.name: s for s in specs}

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


def _head_is_active(spec: HeadSpec, targets: Mapping[str, Any]) -> bool:
    if spec.name not in targets or targets[spec.name] is None:
        return False
    if spec.conditional_head is not None:
        parent_val = targets.get(spec.conditional_head)
        if parent_val not in spec.conditional_labels:
            return False
    return True


def _validate_cross_rules_specs(
    specs: Sequence[HeadSpec],
    premasks: Sequence[StatePreMaskRule],
    cross_rules: Sequence[CrossHeadRule],
) -> None:
    by_name = {s.name: s for s in specs}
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

            if not _head_is_active(spec, targets):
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
            if not isinstance(targets, Mapping) or not _head_is_active(spec, targets):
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
            if not isinstance(targets, Mapping) or not _head_is_active(spec, targets):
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
            if not _head_is_active(spec, targets):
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
                if _head_is_active(s, row["targets"])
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
