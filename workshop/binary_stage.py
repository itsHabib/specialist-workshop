"""Asymmetric binary include/skip stage-activation cascade with regime policies and <50KB edge export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

from workshop.cascade import DeclarativeRule
from workshop.fast_hist_gbdt import (
    ColumnMajorHistGBDT,
    _c_ident,
    _c_str,
    _fmt_float,
    _sigmoid_scalar,
    deterministic_group_folds,
)


MAX_BINARY_EDGE_BYTES = 50_000
_VALID_UNCERTAIN_ACTIONS = ("flagged_review", "auto_include")


@dataclass
class RegimePolicy:
    """Regime-conditioned asymmetric thresholds and omission-safety policy."""

    name: str
    include_threshold: float
    skip_threshold: float
    allow_auto_skip: bool
    uncertain_action: str = "flagged_review"

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("RegimePolicy.name must be a non-empty string")
        self.include_threshold = float(self.include_threshold)
        self.skip_threshold = float(self.skip_threshold)
        self.allow_auto_skip = bool(self.allow_auto_skip)
        if not (0.0 <= self.include_threshold <= 1.0):
            raise ValueError(f"include_threshold must be in [0, 1], got {self.include_threshold!r}")
        if not (0.0 <= self.skip_threshold <= 1.0):
            raise ValueError(f"skip_threshold must be in [0, 1], got {self.skip_threshold!r}")
        if self.uncertain_action not in _VALID_UNCERTAIN_ACTIONS:
            raise ValueError(
                f"uncertain_action must be one of {_VALID_UNCERTAIN_ACTIONS}, got {self.uncertain_action!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RegimePolicy":
        return cls(
            name=str(payload["name"]),
            include_threshold=float(payload["include_threshold"]),
            skip_threshold=float(payload["skip_threshold"]),
            allow_auto_skip=bool(payload["allow_auto_skip"]),
            uncertain_action=str(payload.get("uncertain_action", "flagged_review")),
        )


DEFAULT_REGIME_POLICIES: dict[str, RegimePolicy] = {
    "fast_internal": RegimePolicy(
        name="fast_internal",
        include_threshold=0.55,
        skip_threshold=0.80,
        allow_auto_skip=True,
        uncertain_action="flagged_review",
    ),
    "high_assurance": RegimePolicy(
        name="high_assurance",
        include_threshold=0.35,
        skip_threshold=0.85,
        allow_auto_skip=False,
        uncertain_action="flagged_review",
    ),
}


def _normalize_binary_target(target: Any) -> int:
    if isinstance(target, bool):
        return 1 if target else 0
    if isinstance(target, (int, np.integer)) and target in (0, 1):
        return int(target)
    if isinstance(target, str):
        norm = target.strip().lower()
        if norm in ("include", "auto_include", "1", "true"):
            return 1
        if norm in ("skip", "auto_skip", "0", "false"):
            return 0
    raise ValueError(f"unsupported binary target {target!r}; expected bool, 0/1, 'include', or 'skip'")


def _coerce_rule(rule: DeclarativeRule | dict[str, Any]) -> DeclarativeRule:
    if isinstance(rule, DeclarativeRule):
        return rule
    if isinstance(rule, dict):
        return DeclarativeRule.from_dict(rule)
    raise TypeError(f"expected DeclarativeRule or dict, got {type(rule).__name__}")


def _infer_state_schema(states: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not states:
        return [], []
    common = set(states[0].keys())
    for st in states[1:]:
        common &= set(st.keys())

    numeric_specs: list[dict[str, Any]] = []
    categorical_specs: list[dict[str, Any]] = []
    for name in sorted(common):
        vals = [st[name] for st in states if st[name] is not None]
        if not vals:
            numeric_specs.append({"name": str(name), "is_bool": False})
        elif all(isinstance(v, bool) for v in vals):
            numeric_specs.append({"name": str(name), "is_bool": True})
        elif all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in vals):
            numeric_specs.append({"name": str(name), "is_bool": False})
        elif all(isinstance(v, str) for v in vals):
            cats = sorted({str(v) for v in vals})
            categorical_specs.append({"name": str(name), "categories": cats})
    return numeric_specs, categorical_specs


def _merge_rule_schema(
    rules: list[DeclarativeRule],
    numeric_specs: list[dict[str, Any]],
    categorical_specs: list[dict[str, Any]],
) -> None:
    known_num = {s["name"] for s in numeric_specs}
    known_cat = {s["name"]: s for s in categorical_specs}
    for rule in rules:
        for clause in list(rule.all_of) + list(rule.any_of):
            fname = str(clause["field"])
            val = clause["value"]
            if fname in known_num or fname in known_cat:
                if fname in known_cat:
                    vals = val if clause["op"] == "in" else [val]
                    for v in vals:
                        if isinstance(v, str) and v not in known_cat[fname]["categories"]:
                            known_cat[fname]["categories"].append(v)
                continue
            if isinstance(val, bool):
                numeric_specs.append({"name": fname, "is_bool": True})
                known_num.add(fname)
            elif isinstance(val, (int, float)):
                numeric_specs.append({"name": fname, "is_bool": False})
                known_num.add(fname)
            elif isinstance(val, str):
                entry = {"name": fname, "categories": [val]}
                categorical_specs.append(entry)
                known_cat[fname] = entry
            elif isinstance(val, (list, tuple, set)):
                vals_list = list(val)
                if vals_list and all(isinstance(v, bool) for v in vals_list):
                    numeric_specs.append({"name": fname, "is_bool": True})
                    known_num.add(fname)
                elif vals_list and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals_list):
                    numeric_specs.append({"name": fname, "is_bool": False})
                    known_num.add(fname)
                elif vals_list and all(isinstance(v, str) for v in vals_list):
                    entry = {"name": fname, "categories": sorted(set(vals_list))}
                    categorical_specs.append(entry)
                    known_cat[fname] = entry


def _encode_states_matrix(
    states: list[dict[str, Any]],
    numeric_specs: list[dict[str, Any]],
    categorical_specs: list[dict[str, Any]],
) -> tuple[np.ndarray, list[str]]:
    feat_names: list[str] = [str(s["name"]) for s in numeric_specs]
    for s in categorical_specs:
        fname = str(s["name"])
        for cat in s["categories"]:
            feat_names.append(f"{fname}=={cat}")

    n_rows = len(states)
    n_cols = len(feat_names)
    if n_cols == 0:
        return np.zeros((n_rows, 1), dtype=np.float64), ["_bias_zero"]

    mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    for i, st in enumerate(states):
        col = 0
        for s in numeric_specs:
            raw = st.get(s["name"])
            if raw is None:
                mat[i, col] = float("nan")
            elif s.get("is_bool", False):
                mat[i, col] = 1.0 if raw else 0.0
            else:
                mat[i, col] = float(raw)
            col += 1
        for s in categorical_specs:
            val = st.get(s["name"])
            for cat in s["categories"]:
                mat[i, col] = 1.0 if val == cat else 0.0
                col += 1
    return mat, feat_names


def _fit_platt_calibrator(logits: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    """Fit regularized Platt calibration p = sigmoid(a * z + b) with a > 0."""
    n = len(logits)
    if n < 12 or len(np.unique(targets)) < 2:
        return 1.0, 0.0

    a = 1.0
    b = 0.0
    reg = 1e-2
    for _ in range(30):
        z = np.clip(a * logits + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-6)
        diff = p - targets

        g_a = float(np.sum(diff * logits)) + reg * (a - 1.0)
        g_b = float(np.sum(diff)) + reg * b
        h_aa = float(np.sum(w * logits * logits)) + reg
        h_ab = float(np.sum(w * logits))
        h_bb = float(np.sum(w)) + reg

        det = h_aa * h_bb - h_ab * h_ab
        if det <= 1e-12:
            break
        step_a = (h_bb * g_a - h_ab * g_b) / det
        step_b = (-h_ab * g_a + h_aa * g_b) / det
        new_a = max(0.05, a - step_a)
        new_b = b - step_b
        if abs(new_a - a) < 1e-8 and abs(new_b - b) < 1e-8:
            a, b = new_a, new_b
            break
        a, b = new_a, new_b
    return float(a), float(b)


class AsymmetricBinaryGateCascade:
    """Two-tier binary include/skip gate with deterministic guards and regime-conditioned mapping."""

    FORMAT = "specialist-workshop/binary-stage-v1"

    def __init__(
        self,
        *,
        must_include_rules: list[DeclarativeRule | dict[str, Any]] | None = None,
        must_skip_rules: list[DeclarativeRule | dict[str, Any]] | None = None,
        regimes: dict[str, RegimePolicy] | None = None,
        n_estimators: int = 15,
        max_depth: int = 3,
        min_leaf: int = 2,
        learning_rate: float = 0.2,
        l2_reg: float = 1.0,
        max_bins: int = 64,
    ) -> None:
        self.must_include_rules: list[DeclarativeRule] = [_coerce_rule(r) for r in (must_include_rules or [])]
        self.must_skip_rules: list[DeclarativeRule] = [_coerce_rule(r) for r in (must_skip_rules or [])]
        if regimes is not None:
            if not regimes:
                raise ValueError("regimes must be non-empty")
            self.regimes: dict[str, RegimePolicy] = {
                str(k): (v if isinstance(v, RegimePolicy) else RegimePolicy.from_dict(v))
                for k, v in regimes.items()
            }
        else:
            self.regimes = {
                k: RegimePolicy(**v.to_dict()) for k, v in DEFAULT_REGIME_POLICIES.items()
            }

        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_leaf)
        self.learning_rate = float(learning_rate)
        self.l2_reg = float(l2_reg)
        self.max_bins = int(max_bins)

        self.numeric_specs: list[dict[str, Any]] = []
        self.categorical_specs: list[dict[str, Any]] = []
        self.encoded_feature_names: list[str] = []
        self.scorer: ColumnMajorHistGBDT | None = None
        self.platt_scale: float = 1.0
        self.platt_bias: float = 0.0

    def _get_regime(self, regime: str) -> RegimePolicy:
        if regime not in self.regimes:
            raise ValueError(f"unknown regime {regime!r}; available: {sorted(self.regimes)}")
        return self.regimes[regime]

    def fit(self, rows: list[dict[str, Any]]) -> "AsymmetricBinaryGateCascade":
        if not rows:
            raise ValueError("rows must be non-empty")

        states = [dict(r["state"]) for r in rows]
        targets = np.asarray([_normalize_binary_target(r["target"]) for r in rows], dtype=np.float64)

        num_specs, cat_specs = _infer_state_schema(states)
        _merge_rule_schema(self.must_include_rules + self.must_skip_rules, num_specs, cat_specs)
        self.numeric_specs = num_specs
        self.categorical_specs = cat_specs

        X, enc_names = _encode_states_matrix(states, self.numeric_specs, self.categorical_specs)
        self.encoded_feature_names = enc_names

        # Out-of-fold logits for Platt calibration
        n_rows = len(rows)
        n_pos = int(np.sum(targets == 1.0))
        n_neg = int(n_rows - n_pos)
        if n_rows >= 12 and min(n_pos, n_neg) >= 3:
            gids = [
                str(r.get("group_id") if r.get("group_id") is not None else f"row_{i}")
                for i, r in enumerate(rows)
            ]
            n_folds = min(3, min(n_pos, n_neg))
            folds = np.asarray(deterministic_group_folds(gids, n_folds=n_folds, salt="platt-cal"), dtype=np.int64)
            oof_logits = np.zeros(n_rows, dtype=np.float64)
            valid_oof = True
            for fold in range(n_folds):
                tr_mask = folds != fold
                va_mask = folds == fold
                if not np.any(va_mask) or len(np.unique(targets[tr_mask])) < 2:
                    valid_oof = False
                    break
                fold_model = ColumnMajorHistGBDT(
                    loss="binary_logloss",
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    min_leaf=self.min_leaf,
                    max_bins=self.max_bins,
                    learning_rate=self.learning_rate,
                    l2_reg=self.l2_reg,
                    allow_missing=True,
                    feature_names=enc_names,
                    classes=[0, 1],
                ).fit(X[tr_mask], targets[tr_mask].astype(int))
                oof_logits[va_mask] = fold_model.predict_logits(X[va_mask])
            if valid_oof:
                self.platt_scale, self.platt_bias = _fit_platt_calibrator(oof_logits, targets)
            else:
                self.platt_scale, self.platt_bias = 1.0, 0.0
        else:
            self.platt_scale, self.platt_bias = 1.0, 0.0

        self.scorer = ColumnMajorHistGBDT(
            loss="binary_logloss",
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_leaf=self.min_leaf,
            max_bins=self.max_bins,
            learning_rate=self.learning_rate,
            l2_reg=self.l2_reg,
            allow_missing=True,
            feature_names=enc_names,
            classes=[0, 1],
        ).fit(X, targets.astype(int))
        return self

    def predict_proba(self, state: dict[str, Any]) -> tuple[float, float]:
        if self.scorer is None:
            return 0.5, 0.5
        X, _ = _encode_states_matrix([state], self.numeric_specs, self.categorical_specs)
        raw_logit = float(self.scorer.predict_logits(X)[0])
        cal_logit = self.platt_scale * raw_logit + self.platt_bias
        p_include = _sigmoid_scalar(cal_logit)
        p_skip = 1.0 - p_include
        return p_include, p_skip

    def decide(self, state: dict[str, Any], *, regime: str = "fast_internal") -> dict[str, Any]:
        policy = self._get_regime(regime)

        # Tier 0: must_include_rules always take precedence over must_skip_rules
        for rule in self.must_include_rules:
            if rule.matches(state):
                return {
                    "action": "auto_include",
                    "regime": policy.name,
                    "p_include": 1.0,
                    "p_skip": 0.0,
                    "tier_used": "must_include_guard",
                    "omission_blocked": False,
                }

        for rule in self.must_skip_rules:
            if rule.matches(state):
                return {
                    "action": "auto_skip",
                    "regime": policy.name,
                    "p_include": 0.0,
                    "p_skip": 1.0,
                    "tier_used": "must_skip_guard",
                    "omission_blocked": False,
                }

        p_include, p_skip = self.predict_proba(state)
        if p_include >= policy.include_threshold:
            return {
                "action": "auto_include",
                "regime": policy.name,
                "p_include": p_include,
                "p_skip": p_skip,
                "tier_used": "binary_scorer",
                "omission_blocked": False,
            }

        if p_skip >= policy.skip_threshold:
            if policy.allow_auto_skip:
                return {
                    "action": "auto_skip",
                    "regime": policy.name,
                    "p_include": p_include,
                    "p_skip": p_skip,
                    "tier_used": "binary_scorer",
                    "omission_blocked": False,
                }
            return {
                "action": "flagged_review",
                "regime": policy.name,
                "p_include": p_include,
                "p_skip": p_skip,
                "tier_used": "binary_scorer",
                "omission_blocked": True,
            }

        return {
            "action": policy.uncertain_action,
            "regime": policy.name,
            "p_include": p_include,
            "p_skip": p_skip,
            "tier_used": "binary_scorer",
            "omission_blocked": False,
        }

    def calibrate_thresholds_for_for(
        self,
        cal_rows: list[dict[str, Any]],
        *,
        max_false_omission_rate: float = 0.02,
        group_key: str = "group_id",
        regime: str | None = None,
        min_skip_support: int = 1,
    ) -> dict[str, Any]:
        """Tune skip_threshold so empirical False Omission Rate P(y=1 | predicted skip) <= max_false_omission_rate."""
        if not cal_rows:
            raise ValueError("cal_rows must be non-empty")
        if not (0.0 <= float(max_false_omission_rate) <= 1.0):
            raise ValueError(f"max_false_omission_rate must be in [0, 1], got {max_false_omission_rate!r}")
        if int(min_skip_support) < 1:
            raise ValueError(f"min_skip_support must be >= 1, got {min_skip_support!r}")
        if regime is not None and regime not in self.regimes:
            raise ValueError(f"unknown regime {regime!r}")

        records: list[tuple[str, int, float, str]] = []
        group_sizes: dict[str, int] = {}
        for idx, row in enumerate(cal_rows):
            st = row["state"]
            y = _normalize_binary_target(row["target"])
            raw_gid = row.get(group_key)
            if raw_gid is None:
                raw_gid = row.get("group_id")
            gid = str(raw_gid).strip() if (raw_gid is not None and str(raw_gid).strip()) else f"row_{idx}"
            group_sizes[gid] = group_sizes.get(gid, 0) + 1

            if any(r.matches(st) for r in self.must_include_rules):
                records.append((gid, y, 0.0, "must_include"))
            elif any(r.matches(st) for r in self.must_skip_rules):
                records.append((gid, y, 1.0, "must_skip"))
            else:
                _, p_skip = self.predict_proba(st)
                records.append((gid, y, p_skip, "scorer"))

        n_groups = max(1, len(group_sizes))
        cand_set: set[float] = {0.5, 1.0}
        for _, y, p_skip, kind in records:
            if kind == "scorer":
                val = min(1.0, max(0.5, p_skip))
                cand_set.add(val)
                if y == 1:
                    cand_set.add(min(1.0, val + 1e-9))
        candidates = sorted(cand_set)

        def eval_threshold(thr: float) -> tuple[float, float, float, int]:
            pred_skip_count = 0
            pred_skip_pos = 0
            gw_num = 0.0
            gw_den = 0.0
            for gid, y, p_skip, kind in records:
                is_skip = (kind == "must_skip") or (kind == "scorer" and p_skip >= thr)
                if not is_skip:
                    continue
                pred_skip_count += 1
                pred_skip_pos += y
                w = 1.0 / (n_groups * group_sizes[gid])
                gw_den += w
                if y == 1:
                    gw_num += w
            unweighted_for = (pred_skip_pos / pred_skip_count) if pred_skip_count > 0 else 0.0
            group_for = (gw_num / gw_den) if gw_den > 0.0 else 0.0
            skip_rate = pred_skip_count / len(records)
            return unweighted_for, group_for, skip_rate, pred_skip_count

        chosen_thr = 1.0
        chosen_metrics = eval_threshold(1.0)
        for thr in candidates:
            uw_for, gw_for, skip_rate, pred_skip_cnt = eval_threshold(thr)
            if pred_skip_cnt < int(min_skip_support):
                continue
            if max(uw_for, gw_for) <= float(max_false_omission_rate) + 1e-12:
                chosen_thr = float(thr)
                chosen_metrics = (uw_for, gw_for, skip_rate, pred_skip_cnt)
                break

        target_regimes = [regime] if regime is not None else list(self.regimes.keys())
        for rname in target_regimes:
            self.regimes[rname].skip_threshold = chosen_thr

        return {
            "skip_threshold": chosen_thr,
            "empirical_for": float(chosen_metrics[0]),
            "group_weighted_for": float(chosen_metrics[1]),
            "predicted_skip_rate": float(chosen_metrics[2]),
            "predicted_skip_count": int(chosen_metrics[3]),
            "n_groups": n_groups,
            "n_rows": len(cal_rows),
            "regimes_updated": target_regimes,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.FORMAT,
            "must_include_rules": [r.to_dict() for r in self.must_include_rules],
            "must_skip_rules": [r.to_dict() for r in self.must_skip_rules],
            "regimes": {k: v.to_dict() for k, v in self.regimes.items()},
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_leaf": self.min_leaf,
            "learning_rate": self.learning_rate,
            "l2_reg": self.l2_reg,
            "max_bins": self.max_bins,
            "numeric_specs": [dict(s) for s in self.numeric_specs],
            "categorical_specs": [
                {"name": s["name"], "categories": list(s["categories"])}
                for s in self.categorical_specs
            ],
            "encoded_feature_names": list(self.encoded_feature_names),
            "platt_scale": float(self.platt_scale),
            "platt_bias": float(self.platt_bias),
            "scorer": self.scorer.to_dict() if self.scorer is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AsymmetricBinaryGateCascade":
        if payload.get("format") != cls.FORMAT:
            raise ValueError(f"unsupported binary gate format: {payload.get('format')!r}")
        gate = cls(
            must_include_rules=[DeclarativeRule.from_dict(r) for r in payload.get("must_include_rules", [])],
            must_skip_rules=[DeclarativeRule.from_dict(r) for r in payload.get("must_skip_rules", [])],
            regimes={
                k: RegimePolicy.from_dict(v)
                for k, v in payload.get("regimes", {}).items()
            },
            n_estimators=int(payload.get("n_estimators", 15)),
            max_depth=int(payload.get("max_depth", 3)),
            min_leaf=int(payload.get("min_leaf", 2)),
            learning_rate=float(payload.get("learning_rate", 0.2)),
            l2_reg=float(payload.get("l2_reg", 1.0)),
            max_bins=int(payload.get("max_bins", 64)),
        )
        gate.numeric_specs = [dict(s) for s in payload.get("numeric_specs", [])]
        gate.categorical_specs = [
            {"name": s["name"], "categories": list(s["categories"])}
            for s in payload.get("categorical_specs", [])
        ]
        gate.encoded_feature_names = list(payload.get("encoded_feature_names", []))
        gate.platt_scale = float(payload.get("platt_scale", 1.0))
        gate.platt_bias = float(payload.get("platt_bias", 0.0))
        scorer_payload = payload.get("scorer")
        gate.scorer = ColumnMajorHistGBDT.from_dict(scorer_payload) if scorer_payload is not None else None
        return gate


# ---------------------------------------------------------------------------
# < 50 KB Zero-Dependency Edge Export & Parity Verification
# ---------------------------------------------------------------------------

def _collect_binary_schema(gate: AsymmetricBinaryGateCascade) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    num_specs = [dict(s) for s in gate.numeric_specs]
    cat_specs = [{"name": s["name"], "categories": list(s["categories"])} for s in gate.categorical_specs]
    _merge_rule_schema(gate.must_include_rules + gate.must_skip_rules, num_specs, cat_specs)
    return num_specs, cat_specs


def _py_clause(clause: dict[str, Any]) -> str:
    f = repr(clause["field"])
    op = clause["op"]
    val = clause["value"]
    if op == "in":
        return f"(state.get({f}) in {repr(tuple(val))})"
    return f"({f} in state and state[{f}] is not None and state[{f}] {op} {repr(val)})"


def _py_rule_expr(rule: DeclarativeRule) -> str:
    parts: list[str] = []
    if rule.all_of:
        parts.append("(" + " and ".join(_py_clause(c) for c in rule.all_of) + ")")
    if rule.any_of:
        parts.append("(" + " or ".join(_py_clause(c) for c in rule.any_of) + ")")
    return " and ".join(parts) if parts else "False"


def _js_clause(clause: dict[str, Any]) -> str:
    f = json.dumps(clause["field"])
    op = clause["op"]
    val = clause["value"]
    if op == "in":
        return f"({json.dumps(list(val))}.includes(state[{f}]))"
    js_op = "===" if op == "==" else ("!==" if op == "!=" else op)
    return f"(state[{f}] !== undefined && state[{f}] !== null && state[{f}] {js_op} {json.dumps(val)})"


def _js_rule_expr(rule: DeclarativeRule) -> str:
    parts: list[str] = []
    if rule.all_of:
        parts.append("(" + " && ".join(_js_clause(c) for c in rule.all_of) + ")")
    if rule.any_of:
        parts.append("(" + " || ".join(_js_clause(c) for c in rule.any_of) + ")")
    return " && ".join(parts) if parts else "false"


def _c_clause(clause: dict[str, Any], cat_fields: set[str]) -> str:
    fname = _c_ident(clause["field"])
    op = clause["op"]
    val = clause["value"]
    if clause["field"] in cat_fields or isinstance(val, str) or (
        op == "in" and isinstance(val, (list, tuple, set)) and bool(val) and all(isinstance(v, str) for v in val)
    ):
        if op == "in":
            parts = [f"(state->{fname} != NULL && strcmp(state->{fname}, {_c_str(str(v))}) == 0)" for v in val]
            return "(" + " || ".join(parts) + ")" if parts else "0"
        if op == "==":
            return f"(state->{fname} != NULL && strcmp(state->{fname}, {_c_str(str(val))}) == 0)"
        if op == "!=":
            return f"(state->{fname} != NULL && strcmp(state->{fname}, {_c_str(str(val))}) != 0)"
        raise ValueError(f"unsupported C string operator {op!r}")
    if op == "in":
        parts = [f"(!isnan(state->{fname}) && state->{fname} == {_fmt_float(float(v))})" for v in val]
        return "(" + " || ".join(parts) + ")" if parts else "0"
    num_val = (1.0 if val else 0.0) if isinstance(val, bool) else float(val)
    return f"(!isnan(state->{fname}) && state->{fname} {op} {_fmt_float(num_val)})"


def _c_rule_expr(rule: DeclarativeRule, cat_fields: set[str]) -> str:
    parts: list[str] = []
    if rule.all_of:
        parts.append("(" + " && ".join(_c_clause(c, cat_fields) for c in rule.all_of) + ")")
    if rule.any_of:
        parts.append("(" + " || ".join(_c_clause(c, cat_fields) for c in rule.any_of) + ")")
    return " && ".join(parts) if parts else "0"


def _flatten_binary_scorer(gate: AsymmetricBinaryGateCascade) -> dict[str, Any]:
    if gate.scorer is None:
        return {"has_scorer": False, "base_score": 0.0, "roots": [], "nodes": [], "leaf_vals": []}
    nodes: list[tuple[int, float, int, int, int, int]] = []
    leaf_vals: list[float] = []
    roots: list[int] = []

    def visit(node: dict[str, Any]) -> int:
        if "value" in node:
            lf = len(leaf_vals)
            leaf_vals.append(float(node["value"]))
            idx = len(nodes)
            nodes.append((-1, 0.0, 1, -1, -1, lf))
            return idx
        left_i = visit(node["left"])
        right_i = visit(node["right"])
        idx = len(nodes)
        nodes.append((
            int(node["feature_idx"]),
            float(node["threshold"]),
            1 if node.get("missing_goes_left", True) else 0,
            left_i,
            right_i,
            -1,
        ))
        return idx

    for t in gate.scorer.trees:
        roots.append(visit(t["root"]))

    return {
        "has_scorer": True,
        "base_score": float(gate.scorer.base_scores[0]),
        "roots": roots,
        "nodes": nodes,
        "leaf_vals": leaf_vals,
    }


def _compile_binary_py(gate: AsymmetricBinaryGateCascade) -> str:
    num_specs, cat_specs = _collect_binary_schema(gate)
    flat = _flatten_binary_scorer(gate)
    regimes_dict = {k: v.to_dict() for k, v in gate.regimes.items()}

    nodes_src = ", ".join(
        f"({f}, {_fmt_float(thr)}, {ml}, {l}, {r}, {lf})"
        for f, thr, ml, l, r, lf in flat["nodes"]
    )
    if len(flat["nodes"]) == 1:
        nodes_src += ","
    roots_src = ", ".join(str(r) for r in flat["roots"])
    if len(flat["roots"]) == 1:
        roots_src += ","
    leaves_src = ", ".join(_fmt_float(v) for v in flat["leaf_vals"])
    if len(flat["leaf_vals"]) == 1:
        leaves_src += ","

    lines: list[str] = [
        '"""Generated by workshop.binary_stage — standalone pure-stdlib binary gate."""',
        "import math",
        "",
        f"REGIMES = {repr(regimes_dict)}",
        f"NUM_SPECS = {repr([(s['name'], bool(s.get('is_bool', False))) for s in num_specs])}",
        f"CAT_SPECS = {repr([(s['name'], tuple(s['categories'])) for s in cat_specs])}",
        f"HAS_SCORER = {repr(flat['has_scorer'])}",
        f"BASE_SCORE = {_fmt_float(flat['base_score'])}",
        f"PLATT_SCALE = {_fmt_float(gate.platt_scale)}",
        f"PLATT_BIAS = {_fmt_float(gate.platt_bias)}",
        f"ROOTS = ({roots_src})",
        f"NODES = ({nodes_src})",
        f"LEAVES = ({leaves_src})",
        "",
        "def _must_include(state):",
    ]
    if not gate.must_include_rules:
        lines.append("    return False")
    else:
        for rule in gate.must_include_rules:
            lines.append(f"    if {_py_rule_expr(rule)}:")
            lines.append("        return True")
        lines.append("    return False")

    lines.append("")
    lines.append("def _must_skip(state):")
    if not gate.must_skip_rules:
        lines.append("    return False")
    else:
        for rule in gate.must_skip_rules:
            lines.append(f"    if {_py_rule_expr(rule)}:")
            lines.append("        return True")
        lines.append("    return False")

    lines.append("""
def _encode_state(state):
    if not NUM_SPECS and not CAT_SPECS:
        return [0.0]
    x = []
    for name, is_bool in NUM_SPECS:
        raw = state.get(name)
        if raw is None:
            x.append(float("nan"))
        elif is_bool:
            x.append(1.0 if raw else 0.0)
        else:
            x.append(float(raw))
    for name, cats in CAT_SPECS:
        val = state.get(name)
        for c in cats:
            x.append(1.0 if val == c else 0.0)
    return x

def _sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)

def predict_proba(state):
    if not HAS_SCORER:
        return 0.5, 0.5
    x = _encode_state(state)
    margin = BASE_SCORE
    for root in ROOTS:
        cur = root
        while NODES[cur][5] < 0:
            f_idx, thr, miss_left, left_i, right_i, _ = NODES[cur]
            v = x[f_idx]
            go_left = bool(miss_left) if math.isnan(v) else (v <= thr)
            cur = left_i if go_left else right_i
        margin += LEAVES[NODES[cur][5]]
    p_include = _sigmoid(PLATT_SCALE * margin + PLATT_BIAS)
    return p_include, 1.0 - p_include

def decide(state, regime="fast_internal"):
    if regime not in REGIMES:
        raise ValueError(f"unknown regime: {regime!r}")
    pol = REGIMES[regime]
    if _must_include(state):
        return {
            "action": "auto_include",
            "regime": pol["name"],
            "p_include": 1.0,
            "p_skip": 0.0,
            "tier_used": "must_include_guard",
            "omission_blocked": False,
        }
    if _must_skip(state):
        return {
            "action": "auto_skip",
            "regime": pol["name"],
            "p_include": 0.0,
            "p_skip": 1.0,
            "tier_used": "must_skip_guard",
            "omission_blocked": False,
        }
    p_include, p_skip = predict_proba(state)
    if p_include >= pol["include_threshold"]:
        return {
            "action": "auto_include",
            "regime": pol["name"],
            "p_include": p_include,
            "p_skip": p_skip,
            "tier_used": "binary_scorer",
            "omission_blocked": False,
        }
    if p_skip >= pol["skip_threshold"]:
        if pol["allow_auto_skip"]:
            return {
                "action": "auto_skip",
                "regime": pol["name"],
                "p_include": p_include,
                "p_skip": p_skip,
                "tier_used": "binary_scorer",
                "omission_blocked": False,
            }
        return {
            "action": "flagged_review",
            "regime": pol["name"],
            "p_include": p_include,
            "p_skip": p_skip,
            "tier_used": "binary_scorer",
            "omission_blocked": True,
        }
    return {
        "action": pol["uncertain_action"],
        "regime": pol["name"],
        "p_include": p_include,
        "p_skip": p_skip,
        "tier_used": "binary_scorer",
        "omission_blocked": False,
    }
""")
    return "\n".join(lines)


def _compile_binary_js(gate: AsymmetricBinaryGateCascade) -> str:
    num_specs, cat_specs = _collect_binary_schema(gate)
    flat = _flatten_binary_scorer(gate)
    regimes_dict = {k: v.to_dict() for k, v in gate.regimes.items()}

    nodes_src = ",".join(
        f"[{f},{_fmt_float(thr)},{ml},{l},{r},{lf}]"
        for f, thr, ml, l, r, lf in flat["nodes"]
    )
    roots_src = ",".join(str(r) for r in flat["roots"])
    leaves_src = ",".join(_fmt_float(v) for v in flat["leaf_vals"])

    lines: list[str] = [
        "// Generated by workshop.binary_stage — standalone zero-dependency ES module",
        f"export const REGIMES = {json.dumps(regimes_dict, separators=(',', ':'))};",
        f"const NUM_SPECS = {json.dumps([[s['name'], bool(s.get('is_bool', False))] for s in num_specs], separators=(',', ':'))};",
        f"const CAT_SPECS = {json.dumps([[s['name'], list(s['categories'])] for s in cat_specs], separators=(',', ':'))};",
        f"const HAS_SCORER = {'true' if flat['has_scorer'] else 'false'};",
        f"const BASE_SCORE = {_fmt_float(flat['base_score'])};",
        f"const PLATT_SCALE = {_fmt_float(gate.platt_scale)};",
        f"const PLATT_BIAS = {_fmt_float(gate.platt_bias)};",
        f"const ROOTS = [{roots_src}];",
        f"const NODES = [{nodes_src}];",
        f"const LEAVES = [{leaves_src}];",
        "",
        "function mustInclude(state) {",
    ]
    for rule in gate.must_include_rules:
        lines.append(f"  if ({_js_rule_expr(rule)}) return true;")
    lines.append("  return false;")
    lines.append("}")
    lines.append("")
    lines.append("function mustSkip(state) {")
    for rule in gate.must_skip_rules:
        lines.append(f"  if ({_js_rule_expr(rule)}) return true;")
    lines.append("  return false;")
    lines.append("}")
    lines.append("""
function encodeState(state) {
  if (NUM_SPECS.length === 0 && CAT_SPECS.length === 0) return [0.0];
  const x = [];
  for (const [name, isBool] of NUM_SPECS) {
    const raw = state[name];
    if (raw === undefined || raw === null) x.push(NaN);
    else if (isBool) x.push(raw ? 1.0 : 0.0);
    else x.push(Number(raw));
  }
  for (const [name, cats] of CAT_SPECS) {
    const val = state[name];
    for (const c of cats) x.push(val === c ? 1.0 : 0.0);
  }
  return x;
}

function sigmoid(z) {
  if (z >= 0.0) return 1.0 / (1.0 + Math.exp(-z));
  const ez = Math.exp(z);
  return ez / (1.0 + ez);
}

export function predictProba(state) {
  if (!HAS_SCORER) return [0.5, 0.5];
  const x = encodeState(state);
  let margin = BASE_SCORE;
  for (const root of ROOTS) {
    let cur = root;
    while (NODES[cur][5] < 0) {
      const nd = NODES[cur];
      const v = x[nd[0]];
      const goLeft = Number.isNaN(v) ? (nd[2] === 1) : (v <= nd[1]);
      cur = goLeft ? nd[3] : nd[4];
    }
    margin += LEAVES[NODES[cur][5]];
  }
  const pInclude = sigmoid(PLATT_SCALE * margin + PLATT_BIAS);
  return [pInclude, 1.0 - pInclude];
}

export function decide(state, regime = "fast_internal") {
  const pol = REGIMES[regime];
  if (!pol) throw new Error(`unknown regime: ${regime}`);
  if (mustInclude(state)) {
    return {
      action: "auto_include",
      regime: pol.name,
      p_include: 1.0,
      p_skip: 0.0,
      tier_used: "must_include_guard",
      omission_blocked: false,
    };
  }
  if (mustSkip(state)) {
    return {
      action: "auto_skip",
      regime: pol.name,
      p_include: 0.0,
      p_skip: 1.0,
      tier_used: "must_skip_guard",
      omission_blocked: false,
    };
  }
  const [pInclude, pSkip] = predictProba(state);
  if (pInclude >= pol.include_threshold) {
    return {
      action: "auto_include",
      regime: pol.name,
      p_include: pInclude,
      p_skip: pSkip,
      tier_used: "binary_scorer",
      omission_blocked: false,
    };
  }
  if (pSkip >= pol.skip_threshold) {
    if (pol.allow_auto_skip) {
      return {
        action: "auto_skip",
        regime: pol.name,
        p_include: pInclude,
        p_skip: pSkip,
        tier_used: "binary_scorer",
        omission_blocked: false,
      };
    }
    return {
      action: "flagged_review",
      regime: pol.name,
      p_include: pInclude,
      p_skip: pSkip,
      tier_used: "binary_scorer",
      omission_blocked: true,
    };
  }
  return {
    action: pol.uncertain_action,
    regime: pol.name,
    p_include: pInclude,
    p_skip: pSkip,
    tier_used: "binary_scorer",
    omission_blocked: false,
  };
}
""")
    return "\n".join(lines)


def _compile_binary_c(gate: AsymmetricBinaryGateCascade) -> str:
    num_specs, cat_specs = _collect_binary_schema(gate)
    cat_fields = {s["name"] for s in cat_specs}
    flat = _flatten_binary_scorer(gate)
    regimes = list(gate.regimes.values())
    n_regimes = max(1, len(regimes))
    enc_dim = max(1, len(num_specs) + sum(len(s["categories"]) for s in cat_specs))

    lines: list[str] = [
        "/* Generated by workshop.binary_stage — standalone zero-malloc C99 binary gate header */",
        "#ifndef WORKSHOP_BINARY_GATE_H",
        "#define WORKSHOP_BINARY_GATE_H",
        "",
        "#include <math.h>",
        "#include <stddef.h>",
        "#include <string.h>",
        "",
        f"#define BG_NUM_REGIMES {n_regimes}",
        f"#define BG_ENC_DIM {enc_dim}",
        f"#define BG_HAS_SCORER {1 if flat['has_scorer'] else 0}",
        f"#define BG_BASE_SCORE {_fmt_float(flat['base_score'])}",
        f"#define BG_PLATT_SCALE {_fmt_float(gate.platt_scale)}",
        f"#define BG_PLATT_BIAS {_fmt_float(gate.platt_bias)}",
        "",
        "typedef struct {",
    ]
    for s in num_specs:
        lines.append(f"    double {_c_ident(s['name'])};")
    for s in cat_specs:
        lines.append(f"    const char *{_c_ident(s['name'])};")
    if not num_specs and not cat_specs:
        lines.append("    int _unused;")
    lines.extend([
        "} BinaryGateState;",
        "",
        "typedef struct {",
        "    const char *name;",
        "    double include_threshold;",
        "    double skip_threshold;",
        "    int allow_auto_skip;",
        "    const char *uncertain_action;",
        "} BinaryGateRegime;",
        "",
        "typedef struct {",
        "    const char *action;",
        "    const char *regime;",
        "    double p_include;",
        "    double p_skip;",
        "    const char *tier_used;",
        "    int omission_blocked;",
        "} BinaryGateDecision;",
        "",
        f"static const BinaryGateRegime BG_REGIMES[{n_regimes}] = {{",
    ])
    for pol in regimes:
        lines.append(
            f"    {{{_c_str(pol.name)}, {_fmt_float(pol.include_threshold)}, "
            f"{_fmt_float(pol.skip_threshold)}, {1 if pol.allow_auto_skip else 0}, "
            f"{_c_str(pol.uncertain_action)}}},"
        )
    lines.append("};")
    lines.append("")

    # Must include / must skip
    lines.append("static inline int bg_must_include(const BinaryGateState *state) {")
    if not gate.must_include_rules:
        lines.append("    (void)state;")
    else:
        for rule in gate.must_include_rules:
            lines.append(f"    if ({_c_rule_expr(rule, cat_fields)}) return 1;")
    lines.append("    return 0;")
    lines.append("}")
    lines.append("")

    lines.append("static inline int bg_must_skip(const BinaryGateState *state) {")
    if not gate.must_skip_rules:
        lines.append("    (void)state;")
    else:
        for rule in gate.must_skip_rules:
            lines.append(f"    if ({_c_rule_expr(rule, cat_fields)}) return 1;")
    lines.append("    return 0;")
    lines.append("}")
    lines.append("")

    # Encoder
    lines.append("static inline void bg_encode_state(const BinaryGateState *state, double x[BG_ENC_DIM]) {")
    if not num_specs and not cat_specs:
        lines.append("    (void)state; x[0] = 0.0;")
    else:
        col = 0
        for s in num_specs:
            cf = _c_ident(s["name"])
            if s.get("is_bool", False):
                lines.append(f"    x[{col}] = isnan(state->{cf}) ? NAN : ((state->{cf} != 0.0) ? 1.0 : 0.0);")
            else:
                lines.append(f"    x[{col}] = state->{cf};")
            col += 1
        for s in cat_specs:
            cf = _c_ident(s["name"])
            for cat in s["categories"]:
                lines.append(
                    f"    x[{col}] = (state->{cf} != NULL && strcmp(state->{cf}, {_c_str(cat)}) == 0) ? 1.0 : 0.0;"
                )
                col += 1
    lines.append("}")
    lines.append("")

    n_trees = len(flat["roots"])
    n_nodes = len(flat["nodes"])
    n_leaves = len(flat["leaf_vals"])
    if flat["has_scorer"] and n_trees > 0 and n_nodes > 0 and n_leaves > 0:
        lines.extend([
            f"#define BG_NUM_TREES {n_trees}",
            f"static const int BG_ROOTS[{n_trees}] = {{{','.join(str(r) for r in flat['roots'])}}};",
            f"static const int BG_N_FEAT[{n_nodes}] = {{{','.join(str(n[0]) for n in flat['nodes'])}}};",
            f"static const double BG_N_THR[{n_nodes}] = {{{','.join(_fmt_float(n[1]) for n in flat['nodes'])}}};",
            f"static const int BG_N_MLEFT[{n_nodes}] = {{{','.join(str(n[2]) for n in flat['nodes'])}}};",
            f"static const int BG_N_LEFT[{n_nodes}] = {{{','.join(str(n[3]) for n in flat['nodes'])}}};",
            f"static const int BG_N_RIGHT[{n_nodes}] = {{{','.join(str(n[4]) for n in flat['nodes'])}}};",
            f"static const int BG_N_LEAF[{n_nodes}] = {{{','.join(str(n[5]) for n in flat['nodes'])}}};",
            f"static const double BG_LEAVES[{n_leaves}] = {{{','.join(_fmt_float(v) for v in flat['leaf_vals'])}}};",
        ])

    lines.append("""
static inline double bg_sigmoid(double z) {
    if (z >= 0.0) return 1.0 / (1.0 + exp(-z));
    double ez = exp(z);
    return ez / (1.0 + ez);
}

static inline double bg_predict_p_include(const BinaryGateState *state) {
#if !BG_HAS_SCORER
    (void)state;
    return 0.5;
#else
    double x[BG_ENC_DIM];
    bg_encode_state(state, x);
    double margin = BG_BASE_SCORE;""")
    if flat["has_scorer"] and n_trees > 0 and n_nodes > 0 and n_leaves > 0:
        lines.append("""    for (int t = 0; t < BG_NUM_TREES; t++) {
        int cur = BG_ROOTS[t];
        while (BG_N_LEAF[cur] < 0) {
            int f = BG_N_FEAT[cur];
            double v = x[f];
            int go_left = isnan(v) ? BG_N_MLEFT[cur] : (v <= BG_N_THR[cur]);
            cur = go_left ? BG_N_LEFT[cur] : BG_N_RIGHT[cur];
        }
        margin += BG_LEAVES[BG_N_LEAF[cur]];
    }""")
    else:
        lines.append("    (void)x;")
    lines.append("""    return bg_sigmoid(BG_PLATT_SCALE * margin + BG_PLATT_BIAS);
#endif
}

static inline BinaryGateDecision binary_gate_decide(const BinaryGateState *state, const char *regime_name) {
    const char *rname = (regime_name != NULL) ? regime_name : "fast_internal";
    const BinaryGateRegime *pol = NULL;
    for (int i = 0; i < BG_NUM_REGIMES; i++) {
        if (strcmp(BG_REGIMES[i].name, rname) == 0) {
            pol = &BG_REGIMES[i];
            break;
        }
    }
    BinaryGateDecision dec;
    if (pol == NULL) {
        dec.action = "flagged_review";
        dec.regime = rname;
        dec.p_include = 0.0;
        dec.p_skip = 0.0;
        dec.tier_used = "unknown_regime_guard";
        dec.omission_blocked = 1;
        return dec;
    }
    dec.regime = pol->name;
    dec.omission_blocked = 0;
    if (bg_must_include(state)) {
        dec.action = "auto_include";
        dec.p_include = 1.0;
        dec.p_skip = 0.0;
        dec.tier_used = "must_include_guard";
        return dec;
    }
    if (bg_must_skip(state)) {
        dec.action = "auto_skip";
        dec.p_include = 0.0;
        dec.p_skip = 1.0;
        dec.tier_used = "must_skip_guard";
        return dec;
    }
    double p_inc = bg_predict_p_include(state);
    double p_skp = 1.0 - p_inc;
    dec.p_include = p_inc;
    dec.p_skip = p_skp;
    dec.tier_used = "binary_scorer";
    if (p_inc >= pol->include_threshold) {
        dec.action = "auto_include";
        return dec;
    }
    if (p_skp >= pol->skip_threshold) {
        if (pol->allow_auto_skip) {
            dec.action = "auto_skip";
            return dec;
        }
        dec.action = "flagged_review";
        dec.omission_blocked = 1;
        return dec;
    }
    dec.action = pol->uncertain_action;
    return dec;
}

#endif /* WORKSHOP_BINARY_GATE_H */
""")
    return "\n".join(lines)


def compile_binary_gate_edge(gate: AsymmetricBinaryGateCascade, *, target: str) -> str:
    """Compile AsymmetricBinaryGateCascade to standalone 'json', 'py', 'js'/'mjs', or 'c'/'h'."""
    t = target.lower()
    if t == "json":
        return json.dumps(gate.to_dict(), separators=(",", ":"), allow_nan=False)
    if t == "py":
        return _compile_binary_py(gate)
    if t in ("js", "mjs"):
        return _compile_binary_js(gate)
    if t in ("c", "h"):
        return _compile_binary_c(gate)
    raise ValueError(f"unsupported binary gate edge target: {target!r}")


def verify_binary_gate_parity(
    gate: AsymmetricBinaryGateCascade,
    states_and_regimes: list[Any],
    *,
    max_bytes: int = MAX_BINARY_EDGE_BYTES,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Compile AsymmetricBinaryGateCascade to JSON, Py, JS, C99; assert <50KB and 100% parity."""
    if not states_and_regimes:
        raise ValueError("states_and_regimes must be non-empty")

    cases: list[tuple[dict[str, Any], str]] = []
    for item in states_and_regimes:
        if isinstance(item, dict) and "state" in item:
            cases.append((dict(item["state"]), str(item.get("regime", "fast_internal"))))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            cases.append((dict(item[0]), str(item[1])))
        else:
            raise ValueError("each entry in states_and_regimes must be (state, regime) or {'state': ..., 'regime': ...}")

    num_specs, cat_specs = _collect_binary_schema(gate)

    json_src = compile_binary_gate_edge(gate, target="json")
    py_src = compile_binary_gate_edge(gate, target="py")
    js_src = compile_binary_gate_edge(gate, target="js")
    c_src = compile_binary_gate_edge(gate, target="c")

    sizes = {
        "json_bytes": len(json_src.encode("utf-8")),
        "py_bytes": len(py_src.encode("utf-8")),
        "js_bytes": len(js_src.encode("utf-8")),
        "c_bytes": len(c_src.encode("utf-8")),
    }
    for k, sz in sizes.items():
        if sz >= max_bytes:
            raise AssertionError(f"compiled binary gate {k}={sz} >= {max_bytes}")

    node_bin = shutil.which("node")
    clang_bin = shutil.which("xcrun") or shutil.which("clang")
    if node_bin is None or clang_bin is None:
        raise RuntimeError("node and clang are required for binary gate cross-language parity")

    baseline = [gate.decide(st, regime=reg) for st, reg in cases]
    reloaded = AsymmetricBinaryGateCascade.from_dict(json.loads(json_src))
    json_out = [reloaded.decide(st, regime=reg) for st, reg in cases]

    json_cases = [
        {"state": {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in st.items()}, "regime": reg}
        for st, reg in cases
    ]

    with tempfile.TemporaryDirectory(prefix="binary-gate-parity-") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "gate_edge.py").write_text(py_src, encoding="utf-8")
        (tmp_dir / "gate_edge.mjs").write_text(js_src, encoding="utf-8")
        (tmp_dir / "gate_edge.h").write_text(c_src, encoding="utf-8")
        cases_path = tmp_dir / "cases.json"
        cases_path.write_text(json.dumps(json_cases, allow_nan=False), encoding="utf-8")

        py_runner = tmp_dir / "run_py.py"
        py_runner.write_text(
            "import json, sys\n"
            f"sys.path.insert(0, {repr(str(tmp_dir))})\n"
            "import gate_edge\n"
            "cases = json.loads(open(sys.argv[1]).read())\n"
            "print(json.dumps([gate_edge.decide(c['state'], regime=c['regime']) for c in cases]))\n",
            encoding="utf-8",
        )
        py_out = json.loads(
            subprocess.run([sys.executable, str(py_runner), str(cases_path)], capture_output=True, text=True, check=True).stdout
        )

        js_runner = tmp_dir / "run_js.mjs"
        js_runner.write_text(
            "import fs from 'node:fs';\n"
            "import { decide } from './gate_edge.mjs';\n"
            "const cases = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
            "process.stdout.write(JSON.stringify(cases.map(c => decide(c.state, c.regime))));\n",
            encoding="utf-8",
        )
        js_out = json.loads(
            subprocess.run([node_bin, str(js_runner), str(cases_path)], capture_output=True, text=True, check=True).stdout
        )

        c_driver = tmp_dir / "run_c.c"
        c_bin = tmp_dir / "run_c"
        c_lines = [
            "#include <stdio.h>",
            "#include <math.h>",
            '#include "gate_edge.h"',
            "int main(void) {",
            "    BinaryGateState st;",
        ]
        for st, reg in cases:
            c_lines.append("    {")
            if not num_specs and not cat_specs:
                c_lines.append("        st._unused = 0;")
            for s in num_specs:
                cf = _c_ident(s["name"])
                raw = st.get(s["name"])
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    c_lines.append(f"        st.{cf} = NAN;")
                elif s.get("is_bool", False):
                    c_lines.append(f"        st.{cf} = {1.0 if raw else 0.0};")
                else:
                    c_lines.append(f"        st.{cf} = {_fmt_float(float(raw))};")
            for s in cat_specs:
                cf = _c_ident(s["name"])
                raw = st.get(s["name"])
                c_lines.append(f"        st.{cf} = {'NULL' if raw is None else _c_str(str(raw))};")
            c_lines.append(f"        BinaryGateDecision d = binary_gate_decide(&st, {_c_str(reg)});")
            c_lines.append(
                '        printf("%s|%s|%s|%d|%.17g|%.17g\\n", d.action, d.regime, d.tier_used, d.omission_blocked, d.p_include, d.p_skip);'
            )
            c_lines.append("    }")
        c_lines.extend(["    return 0;", "}"])
        c_driver.write_text("\n".join(c_lines), encoding="utf-8")

        compile_cmd = (
            ["xcrun", "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_driver), "-lm", "-o", str(c_bin)]
            if Path(clang_bin).name == "xcrun"
            else [clang_bin, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_driver), "-lm", "-o", str(c_bin)]
        )
        subprocess.run(compile_cmd, capture_output=True, text=True, check=True)
        c_stdout = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True).stdout.strip().splitlines()
        c_out: list[dict[str, Any]] = []
        for line in c_stdout:
            act_s, reg_s, tier_s, blk_s, pi_s, ps_s = line.split("|", 5)
            c_out.append({
                "action": act_s,
                "regime": reg_s,
                "tier_used": tier_s,
                "omission_blocked": bool(int(blk_s)),
                "p_include": float(pi_s),
                "p_skip": float(ps_s),
            })

    max_diff = 0.0
    for idx, base in enumerate(baseline):
        for target_name, row in (
            ("json", json_out[idx]),
            ("py", py_out[idx]),
            ("js", js_out[idx]),
            ("c", c_out[idx]),
        ):
            if (
                row["action"] != base["action"]
                or row["regime"] != base["regime"]
                or row["tier_used"] != base["tier_used"]
                or bool(row["omission_blocked"]) != bool(base["omission_blocked"])
            ):
                raise AssertionError(
                    f"binary gate parity mismatch at case {idx} target={target_name}: expected {base}, got {row}"
                )
            d_inc = abs(float(row["p_include"]) - float(base["p_include"]))
            d_skp = abs(float(row["p_skip"]) - float(base["p_skip"]))
            max_diff = max(max_diff, d_inc, d_skp)
            if d_inc > tol or d_skp > tol:
                raise AssertionError(
                    f"binary gate probability mismatch at case {idx} target={target_name}: d_inc={d_inc}, d_skp={d_skp}"
                )

    return {
        "cases_tested": len(cases),
        **sizes,
        "max_bytes_limit": max_bytes,
        "max_prob_diff": max_diff,
        "parity_ok": True,
    }
