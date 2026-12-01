"""Off-policy Doubly Robust (DR) evaluation and status-quo anchoring debiasing."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np


_NUMERIC_TYPES = (int, float, np.number)


def _is_number(val: Any) -> bool:
    return isinstance(val, _NUMERIC_TYPES) and not isinstance(val, bool) and math.isfinite(float(val))


def _record_state(rec: dict[str, Any]) -> dict[str, Any]:
    st = rec.get("state")
    if st is None:
        st = rec.get("context")
    return dict(st) if isinstance(st, dict) else {}


def _record_candidates(rec: dict[str, Any]) -> list[str]:
    raw = rec.get("candidates")
    if raw is None:
        raw = rec.get("legal_actions")
    if not raw:
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            cid = item.get("id") if "id" in item else item.get("candidate_id")
            out.append(str(cid if cid is not None else item))
        else:
            out.append(str(item))
    return out


def _record_candidate_features(rec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    raw = rec.get("candidates")
    if raw is None:
        raw = rec.get("legal_actions")
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if not isinstance(item, dict):
                continue
            cid = item.get("id") if "id" in item else item.get("candidate_id")
            if cid is None:
                continue
            key = str(cid)
            feats: dict[str, Any] = {}
            if isinstance(item.get("features"), dict):
                feats.update(item["features"])
            for k, v in item.items():
                if k not in {"id", "candidate_id", "features"}:
                    feats[k] = v
            merged[key] = feats
    cf = rec.get("candidate_features")
    if isinstance(cf, dict):
        for cid, vals in cf.items():
            if isinstance(vals, dict):
                merged[str(cid)] = {**merged.get(str(cid), {}), **vals}
    return merged


def _record_group(rec: dict[str, Any], idx: int) -> str:
    for key in ("group_id", "family_id", "group"):
        val = rec.get(key)
        if val is not None and str(val).strip():
            return str(val)
    return f"group-{idx}"


def _record_logged_action(rec: dict[str, Any], idx: int) -> str:
    for key in ("logged_action", "action", "chosen_action"):
        val = rec.get(key)
        if val is not None and str(val).strip():
            return str(val)
    raise ValueError(f"record[{idx}] is missing logged_action")


def _record_propensity(rec: dict[str, Any], idx: int) -> float:
    raw = rec.get("logged_propensity")
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"record[{idx}] has invalid logged_propensity: {raw!r}")
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0 or val > 1.0:
        raise ValueError(
            f"record[{idx}] logged_propensity must be in (0, 1], got {raw!r}"
        )
    return val


def _record_reward(rec: dict[str, Any], idx: int) -> float:
    raw = rec.get("reward")
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"record[{idx}] is missing finite numeric reward: {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"record[{idx}] has non-finite reward: {raw!r}")
    return val


def _normalize_policy_probs(
    raw_output: Any,
    candidates: list[str],
) -> dict[str, float]:
    """Convert a policy return value (str, dict of probs, or cascade dict) into action probabilities."""
    if not candidates:
        return {}
    cand_set = set(candidates)

    if isinstance(raw_output, str):
        return {c: (1.0 if c == raw_output else 0.0) for c in candidates}

    if isinstance(raw_output, dict):
        if (
            ("action" in raw_output and not isinstance(raw_output["action"], (int, float)))
            or "abstained" in raw_output
            or "probs" in raw_output
        ):
            if raw_output.get("abstained"):
                return {c: 0.0 for c in candidates}
            if isinstance(raw_output.get("probs"), dict):
                raw_map = raw_output["probs"]
            elif raw_output.get("action") is not None:
                act = str(raw_output["action"])
                return {c: (1.0 if c == act else 0.0) for c in candidates}
            else:
                return {c: 0.0 for c in candidates}
        else:
            raw_map = raw_output

        probs = {
            c: max(0.0, float(raw_map.get(c, 0.0)))
            for c in candidates
            if c in cand_set
        }
        total = sum(probs.values())
        if total > 0.0:
            return {c: probs[c] / total for c in candidates}
        return {c: 0.0 for c in candidates}

    raise TypeError(f"unsupported target_policy output type: {type(raw_output).__name__}")


def _resolve_action_probs(
    rec: dict[str, Any],
    idx: int,
    candidates: list[str],
    state: dict[str, Any],
    policy: Any,
) -> dict[str, float]:
    if policy is None:
        if "target_probs" in rec and isinstance(rec["target_probs"], dict):
            return _normalize_policy_probs(rec["target_probs"], candidates)
        if "target_action" in rec and rec["target_action"] is not None:
            return _normalize_policy_probs(str(rec["target_action"]), candidates)
        raise ValueError(
            f"record[{idx}] has neither target_action/target_probs nor an explicit target_policy"
        )

    if isinstance(policy, str):
        return _normalize_policy_probs(policy, candidates)

    if isinstance(policy, dict):
        cid = rec.get("case_id")
        if cid is not None and str(cid) in policy:
            return _normalize_policy_probs(policy[str(cid)], candidates)
        if idx in policy:
            return _normalize_policy_probs(policy[idx], candidates)
        if str(idx) in policy:
            return _normalize_policy_probs(policy[str(idx)], candidates)
        raise KeyError(f"target_policy mapping missing entry for record index {idx} / case_id={cid!r}")

    if hasattr(policy, "predict"):
        return _normalize_policy_probs(policy.predict(state, candidates), candidates)
    if hasattr(policy, "decide"):
        return _normalize_policy_probs(policy.decide(state, candidates), candidates)
    if callable(policy):
        return _normalize_policy_probs(policy(state, candidates), candidates)

    raise TypeError(f"unsupported target_policy type: {type(policy).__name__}")


def _argmax_action(probs: dict[str, float]) -> str | None:
    if not probs:
        return None
    best_action = None
    best_p = -1.0
    for act, p in probs.items():
        if p > best_p:
            best_p = p
            best_action = act
    return best_action if best_p > 0.0 else None


@dataclass
class _FoldRewardEncoder:
    """Group-fold-safe feature encoder + ridge regressor for Q(x, a)."""

    numeric_keys: list[str]
    numeric_means: dict[str, float]
    numeric_stds: dict[str, float]
    bool_keys: list[str]
    cat_values: list[tuple[str, str]]
    cand_num_keys: list[str]
    cand_num_means: dict[str, float]
    cand_num_stds: dict[str, float]
    actions: list[str]
    weights: np.ndarray | None
    fallback_mean: float

    @classmethod
    def fit(
        cls,
        train_rows: list[dict[str, Any]],
        *,
        l2_reg: float = 1.0,
        sample_weights: np.ndarray | None = None,
    ) -> "_FoldRewardEncoder":
        if not train_rows:
            return cls([], {}, {}, [], [], [], {}, {}, [], None, 0.0)

        rewards = np.array([float(r["reward"]) for r in train_rows], dtype=np.float64)
        if sample_weights is not None:
            w = np.asarray(sample_weights, dtype=np.float64)
            w_sum = float(np.sum(w))
            fallback_mean = float(np.sum(w * rewards) / w_sum) if w_sum > 1e-12 else float(np.mean(rewards))
        else:
            w = np.ones(len(train_rows), dtype=np.float64)
            fallback_mean = float(np.mean(rewards))

        all_state_keys = sorted({k for r in train_rows for k in r["state"].keys()})
        numeric_keys: list[str] = []
        bool_keys: list[str] = []
        cat_keys: list[str] = []

        for key in all_state_keys:
            vals = [r["state"][key] for r in train_rows if key in r["state"] and r["state"][key] is not None]
            if not vals:
                continue
            for v in vals:
                if isinstance(v, _NUMERIC_TYPES) and not isinstance(v, bool) and not math.isfinite(float(v)):
                    raise ValueError(f"state feature {key!r} contains non-finite numeric value: {v!r}")
            if all(isinstance(v, bool) for v in vals):
                bool_keys.append(key)
            elif all(_is_number(v) for v in vals):
                numeric_keys.append(key)
            else:
                cat_keys.append(key)

        numeric_means: dict[str, float] = {}
        numeric_stds: dict[str, float] = {}
        for key in numeric_keys:
            fvals = [float(r["state"][key]) for r in train_rows if key in r["state"] and _is_number(r["state"][key])]
            arr = np.asarray(fvals, dtype=np.float64)
            numeric_means[key] = float(np.mean(arr))
            std = float(np.std(arr))
            numeric_stds[key] = std if std > 1e-6 else 1.0

        cat_values: list[tuple[str, str]] = []
        for key in cat_keys:
            counts: dict[str, int] = defaultdict(int)
            for r in train_rows:
                if key in r["state"] and r["state"][key] is not None:
                    counts[str(r["state"][key])] += 1
            # Keep bounded categories that appear at least once
            top_vals = sorted(counts.keys(), key=lambda v: (-counts[v], v))[:24]
            for val in top_vals:
                cat_values.append((key, val))

        cand_num_keys_set: set[str] = set()
        for r in train_rows:
            for feats in r["candidate_features"].values():
                for k, v in feats.items():
                    if _is_number(v):
                        cand_num_keys_set.add(k)
        cand_num_keys = sorted(cand_num_keys_set)
        cand_num_means: dict[str, float] = {}
        cand_num_stds: dict[str, float] = {}
        for key in cand_num_keys:
            fvals = []
            for r in train_rows:
                act = r["logged_action"]
                cf = r["candidate_features"].get(act, {})
                if key in cf and _is_number(cf[key]):
                    fvals.append(float(cf[key]))
            if fvals:
                arr = np.asarray(fvals, dtype=np.float64)
                cand_num_means[key] = float(np.mean(arr))
                std = float(np.std(arr))
                cand_num_stds[key] = std if std > 1e-6 else 1.0
            else:
                cand_num_means[key] = 0.0
                cand_num_stds[key] = 1.0

        actions = sorted({c for r in train_rows for c in (r["candidates"] or [r["logged_action"]])})

        encoder = cls(
            numeric_keys=numeric_keys,
            numeric_means=numeric_means,
            numeric_stds=numeric_stds,
            bool_keys=bool_keys,
            cat_values=cat_values,
            cand_num_keys=cand_num_keys,
            cand_num_means=cand_num_means,
            cand_num_stds=cand_num_stds,
            actions=actions,
            weights=None,
            fallback_mean=fallback_mean,
        )

        x_mat = np.vstack([
            encoder._featurize(r["state"], r["logged_action"], r["candidate_features"].get(r["logged_action"], {}))
            for r in train_rows
        ])
        dim = x_mat.shape[1]
        reg = np.eye(dim, dtype=np.float64) * float(l2_reg)
        reg[0, 0] = 1e-6  # Leave intercept practically unpenalized

        xw = x_mat.T * w
        lhs = xw @ x_mat + reg
        rhs = xw @ rewards
        try:
            encoder.weights = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            encoder.weights = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        return encoder

    def _state_vector(self, state: dict[str, Any]) -> list[float]:
        vec: list[float] = []
        for key in self.numeric_keys:
            raw = state.get(key)
            val = float(raw) if _is_number(raw) else self.numeric_means[key]
            vec.append((val - self.numeric_means[key]) / self.numeric_stds[key])
        for key in self.bool_keys:
            vec.append(1.0 if bool(state.get(key, False)) else 0.0)
        for key, cat_val in self.cat_values:
            raw = state.get(key)
            vec.append(1.0 if (raw is not None and str(raw) == cat_val) else 0.0)
        return vec

    def _featurize(
        self,
        state: dict[str, Any],
        action: str,
        cand_feats: dict[str, Any] | None = None,
    ) -> np.ndarray:
        s_vec = self._state_vector(state)
        a_vec = [1.0 if a == action else 0.0 for a in self.actions]

        # Full state x action interaction terms capture heterogeneous treatment effects
        inter: list[float] = []
        for a in self.actions:
            if a == action:
                inter.extend(s_vec)
            else:
                inter.extend([0.0] * len(s_vec))

        cf_vec: list[float] = []
        cf = cand_feats or {}
        for key in self.cand_num_keys:
            raw = cf.get(key)
            val = float(raw) if _is_number(raw) else self.cand_num_means[key]
            cf_vec.append((val - self.cand_num_means[key]) / self.cand_num_stds[key])

        return np.asarray([1.0] + s_vec + a_vec + inter + cf_vec, dtype=np.float64)

    def predict(
        self,
        state: dict[str, Any],
        action: str,
        cand_feats: dict[str, Any] | None = None,
    ) -> float:
        if self.weights is None:
            return self.fallback_mean
        feat = self._featurize(state, action, cand_feats)
        pred = float(feat @ self.weights)
        if not math.isfinite(pred):
            return self.fallback_mean
        return pred


@dataclass
class OffPolicyEvaluationReport:
    """Structured report returned by DoublyRobustCascadeEvaluator.evaluate_policy."""

    n_records: int
    n_groups: int
    ips_estimate: float
    snips_estimate: float
    dr_estimate: float
    direct_method_estimate: float
    ess: float
    ess_fraction: float
    clipped_fraction: float
    dr_ci_95: tuple[float, float]
    incumbent_dr_estimate: float | None
    dr_lift_vs_incumbent: float | None
    dr_lift_ci_95: tuple[float, float] | None
    anchoring_bias: dict[str, Any]
    naive_comparison: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DoublyRobustCascadeEvaluator:
    """Doubly Robust off-policy evaluator with anchoring-bias diagnostics and group bootstrap CIs."""

    def __init__(
        self,
        *,
        min_propensity: float = 1e-3,
        clip_max: float = 10.0,
        l2_reg: float = 1.0,
        n_bootstrap: int = 1000,
        seed: int = 42,
        fit_reward_on_unanchored: bool = True,
        min_unanchored_train_rows: int = 12,
        reward_model_mode: str = "ridge",
    ) -> None:
        if min_propensity <= 0.0 or min_propensity > 1.0:
            raise ValueError(f"min_propensity must be in (0, 1], got {min_propensity}")
        if clip_max <= 0.0:
            raise ValueError(f"clip_max must be > 0, got {clip_max}")
        if n_bootstrap < 1:
            raise ValueError(f"n_bootstrap must be >= 1, got {n_bootstrap}")
        self.min_propensity = float(min_propensity)
        self.clip_max = float(clip_max)
        self.l2_reg = float(l2_reg)
        self.n_bootstrap = int(n_bootstrap)
        self.seed = int(seed)
        self.fit_reward_on_unanchored = bool(fit_reward_on_unanchored)
        self.min_unanchored_train_rows = int(min_unanchored_train_rows)
        self.reward_model_mode = str(reward_model_mode)

    def _normalize_records(self, records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        if not records:
            raise ValueError("evaluate_policy requires at least 1 logged record")
        normalized: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            state = _record_state(rec)
            cands = _record_candidates(rec)
            logged_action = _record_logged_action(rec, idx)
            if cands and logged_action not in cands:
                cands = [*cands, logged_action]
            elif not cands:
                cands = [logged_action]
            propensity = _record_propensity(rec, idx)
            reward = _record_reward(rec, idx)
            group_id = _record_group(rec, idx)
            arm = str(rec.get("arm", "")).strip()
            incumbent = rec.get("incumbent_action")
            kept = rec.get("operator_kept_action")
            normalized.append(
                {
                    "idx": idx,
                    "raw": rec,
                    "group_id": group_id,
                    "state": state,
                    "candidates": cands,
                    "candidate_features": _record_candidate_features(rec),
                    "logged_action": logged_action,
                    "logged_propensity": propensity,
                    "reward": reward,
                    "arm": arm,
                    "verified_objective": bool(rec.get("verified_objective", False)),
                    "incumbent_action": str(incumbent) if incumbent is not None else None,
                    "operator_kept_action": str(kept) if kept is not None else None,
                }
            )
        return normalized

    def measure_anchoring_bias(
        self,
        records: Sequence[dict[str, Any]],
        target_policy: Any = None,
    ) -> dict[str, Any]:
        """Quantify status-quo rubber-stamping bias across suggested vs unanchored control arms."""
        if not records:
            return {
                "n_records": 0,
                "n_suggested": 0,
                "n_control": 0,
                "control_arm_share": 0.0,
                "incumbent_keep_rate_suggested": 0.0,
                "incumbent_keep_rate_unanchored": None,
                "anchoring_bias_delta": None,
                "override_rescue_rate": 0.0,
                "n_override_rows": 0,
            }

        suggested_rows: list[dict[str, Any]] = []
        control_rows: list[dict[str, Any]] = []

        for idx, rec in enumerate(records):
            arm = str(rec.get("arm", "")).strip()
            if arm == "no_suggestion_control":
                control_rows.append({"idx": idx, "rec": rec})
            elif arm == "suggested_default":
                suggested_rows.append({"idx": idx, "rec": rec})

        def _kept_action(r: dict[str, Any]) -> str | None:
            kept = r.get("operator_kept_action")
            if kept is not None and str(kept).strip():
                return str(kept)
            for k in ("logged_action", "action", "chosen_action"):
                if r.get(k) is not None and str(r.get(k)).strip():
                    return str(r.get(k))
            return None

        def _keep_rate(items: list[dict[str, Any]]) -> float:
            eligible = 0
            kept_incumbent = 0
            for item in items:
                r = item["rec"]
                inc = r.get("incumbent_action")
                kept = _kept_action(r)
                if inc is not None and kept is not None:
                    eligible += 1
                    if kept == str(inc):
                        kept_incumbent += 1
            return (kept_incumbent / eligible) if eligible > 0 else 0.0

        keep_suggested = _keep_rate(suggested_rows)
        keep_unanchored: float | None = _keep_rate(control_rows) if control_rows else None
        bias_delta: float | None = (
            float(keep_suggested - keep_unanchored) if keep_unanchored is not None else None
        )

        override_rows = []
        for item in suggested_rows:
            r = item["rec"]
            inc = r.get("incumbent_action")
            kept = _kept_action(r)
            if inc is not None and kept is not None and kept != str(inc):
                override_rows.append((item["idx"], r, kept))

        rescued = 0
        evaluable_overrides = 0
        for idx, r, kept in override_rows:
            cands = _record_candidates(r) or [kept]
            state = _record_state(r)
            target_act = None
            if target_policy is not None or "target_action" in r or "target_probs" in r:
                probs = _resolve_action_probs(r, idx, cands, state, target_policy)
                target_act = _argmax_action(probs)
            if target_act is not None:
                evaluable_overrides += 1
                if target_act == kept:
                    rescued += 1

        rescue_rate = (rescued / evaluable_overrides) if evaluable_overrides > 0 else 0.0
        control_share = len(control_rows) / len(records)

        return {
            "n_records": len(records),
            "n_suggested": len(suggested_rows),
            "n_control": len(control_rows),
            "control_arm_share": float(control_share),
            "incumbent_keep_rate_suggested": float(keep_suggested),
            "incumbent_keep_rate_unanchored": (
                float(keep_unanchored) if keep_unanchored is not None else None
            ),
            "anchoring_bias_delta": bias_delta,
            "override_rescue_rate": float(rescue_rate),
            "n_override_rows": len(override_rows),
        }

    def _fit_cross_fitted_q_models(
        self,
        rows: list[dict[str, Any]],
        *,
        reward_estimator: Callable[[dict[str, Any], str], float] | None = None,
    ) -> list[Callable[[dict[str, Any], str, dict[str, Any]], float]]:
        """Fit group-disjoint K-fold Q^{(-g)}(x, a) models and return per-row predictors."""
        if reward_estimator is not None:
            return [
                (lambda st, act, _cf, fn=reward_estimator: float(fn(st, act)))
                for _ in rows
            ]

        if self.reward_model_mode == "constant":
            mean_r = float(np.mean([r["reward"] for r in rows]))
            return [(lambda _st, _act, _cf, m=mean_r: m) for _ in rows]

        unique_groups = sorted({r["group_id"] for r in rows})
        n_folds = min(5, len(unique_groups))
        group_to_fold = {gid: i % max(1, n_folds) for i, gid in enumerate(unique_groups)}

        total_control = sum(1 for r in rows if r["arm"] == "no_suggestion_control")
        control_share = max(total_control / len(rows), 0.05) if total_control > 0 else 1.0

        fold_models: dict[int, _FoldRewardEncoder] = {}
        if n_folds <= 1:
            train_subset = self._select_q_train_rows(rows)
            weights = self._q_sample_weights(train_subset, control_share)
            fold_models[0] = _FoldRewardEncoder.fit(
                train_subset, l2_reg=self.l2_reg, sample_weights=weights
            )
            return [fold_models[0].predict for _ in rows]

        for fold_idx in range(n_folds):
            train_fold = [r for r in rows if group_to_fold[r["group_id"]] != fold_idx]
            train_subset = self._select_q_train_rows(train_fold)
            weights = self._q_sample_weights(train_subset, control_share)
            fold_models[fold_idx] = _FoldRewardEncoder.fit(
                train_subset, l2_reg=self.l2_reg, sample_weights=weights
            )

        return [fold_models[group_to_fold[r["group_id"]]].predict for r in rows]

    def _select_q_train_rows(self, train_fold: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.fit_reward_on_unanchored:
            return train_fold
        unanchored = [
            r
            for r in train_fold
            if r["arm"] == "no_suggestion_control" or r["verified_objective"]
        ]
        if len(unanchored) >= self.min_unanchored_train_rows:
            distinct_actions = {r["logged_action"] for r in unanchored}
            all_actions = {r["logged_action"] for r in train_fold}
            if len(distinct_actions) >= min(2, len(all_actions)):
                return unanchored
        return train_fold

    def _q_sample_weights(
        self,
        train_rows: list[dict[str, Any]],
        control_share: float,
    ) -> np.ndarray:
        if not self.fit_reward_on_unanchored:
            return np.ones(len(train_rows), dtype=np.float64)
        inv_control = min(1.0 / max(control_share, 0.05), 20.0)
        weights = [
            inv_control if (r["arm"] == "no_suggestion_control" or r["verified_objective"]) else 1.0
            for r in train_rows
        ]
        return np.asarray(weights, dtype=np.float64)

    def _compute_policy_terms(
        self,
        rows: list[dict[str, Any]],
        q_predictors: list[Callable[[dict[str, Any], str, dict[str, Any]], float]],
        policy: Any,
    ) -> dict[str, Any]:
        n = len(rows)
        ratios = np.zeros(n, dtype=np.float64)
        weights = np.zeros(n, dtype=np.float64)
        rewards = np.zeros(n, dtype=np.float64)
        dm_vals = np.zeros(n, dtype=np.float64)
        dr_vals = np.zeros(n, dtype=np.float64)
        agree_flags = np.zeros(n, dtype=np.float64)

        for i, row in enumerate(rows):
            probs = _resolve_action_probs(
                row["raw"], row["idx"], row["candidates"], row["state"], policy
            )
            q_fn = q_predictors[i]
            logged_act = row["logged_action"]
            p_logged = max(row["logged_propensity"], self.min_propensity)
            p_eval = probs.get(logged_act, 0.0)
            ratio = p_eval / p_logged
            w = min(self.clip_max, ratio)

            q_expected = sum(
                p_a * q_fn(row["state"], cand, row["candidate_features"].get(cand, {}))
                for cand, p_a in probs.items()
                if p_a > 0.0
            )
            q_logged = q_fn(
                row["state"], logged_act, row["candidate_features"].get(logged_act, {})
            )

            r_i = row["reward"]
            ratios[i] = ratio
            weights[i] = w
            rewards[i] = r_i
            dm_vals[i] = q_expected
            dr_vals[i] = q_expected + w * (r_i - q_logged)

            best_act = _argmax_action(probs)
            if best_act is not None and best_act == logged_act:
                agree_flags[i] = 1.0

        sum_w = float(np.sum(weights))
        sum_w_sq = float(np.sum(weights * weights))
        ips = float(np.mean(weights * rewards))
        snips = float(np.sum(weights * rewards) / sum_w) if sum_w > 1e-12 else 0.0
        dm = float(np.mean(dm_vals))
        dr = float(np.mean(dr_vals))
        ess = (sum_w * sum_w) / max(sum_w_sq, 1e-12) if sum_w > 0.0 else 0.0
        clipped_frac = float(np.mean(ratios > self.clip_max))

        agreed_rewards = rewards[agree_flags > 0.5]
        naive_mean_reward = float(np.mean(agreed_rewards)) if len(agreed_rewards) > 0 else 0.0
        naive_agreement_rate = float(np.mean(agree_flags))

        return {
            "ips": ips,
            "snips": snips,
            "dm": dm,
            "dr": dr,
            "dr_vals": dr_vals,
            "ess": float(ess),
            "ess_fraction": float(ess / n),
            "clipped_fraction": clipped_frac,
            "naive_mean_reward": naive_mean_reward,
            "naive_agreement_rate": naive_agreement_rate,
            "naive_agreed_count": int(np.sum(agree_flags)),
        }

    def _group_bootstrap_ci(
        self,
        rows: list[dict[str, Any]],
        values: np.ndarray,
    ) -> tuple[float, float]:
        group_sums: dict[str, float] = defaultdict(float)
        group_counts: dict[str, int] = defaultdict(int)
        for row, val in zip(rows, values):
            gid = row["group_id"]
            group_sums[gid] += float(val)
            group_counts[gid] += 1

        gids = sorted(group_sums.keys())
        n_groups = len(gids)
        if n_groups <= 1:
            mean_val = float(np.mean(values))
            return (mean_val, mean_val)

        sums_arr = np.asarray([group_sums[g] for g in gids], dtype=np.float64)
        counts_arr = np.asarray([group_counts[g] for g in gids], dtype=np.float64)

        rng = np.random.default_rng(self.seed)
        sampled = rng.integers(0, n_groups, size=(self.n_bootstrap, n_groups))
        boot_sums = np.sum(sums_arr[sampled], axis=1)
        boot_counts = np.maximum(np.sum(counts_arr[sampled], axis=1), 1.0)
        boot_means = boot_sums / boot_counts
        low, high = np.percentile(boot_means, [2.5, 97.5])
        return (float(low), float(high))

    def evaluate_policy(
        self,
        records: Sequence[dict[str, Any]],
        target_policy: Any = None,
        *,
        incumbent_policy: Any = None,
        reward_estimator: Callable[[dict[str, Any], str], float] | None = None,
    ) -> dict[str, Any]:
        """Evaluate target_policy off-policy with IPS, SNIPS, Direct Method, and Cross-Fitted DR."""
        rows = self._normalize_records(records)
        q_predictors = self._fit_cross_fitted_q_models(rows, reward_estimator=reward_estimator)

        target_terms = self._compute_policy_terms(rows, q_predictors, target_policy)
        dr_ci_95 = self._group_bootstrap_ci(rows, target_terms["dr_vals"])

        incumbent_actions = [r["incumbent_action"] for r in rows if r["incumbent_action"] is not None]
        inc_policy = incumbent_policy
        if inc_policy is None and incumbent_actions:
            modal_incumbent = max(set(incumbent_actions), key=incumbent_actions.count)
            inc_policy = {
                i: (r["incumbent_action"] if r["incumbent_action"] is not None else modal_incumbent)
                for i, r in enumerate(rows)
            }

        incumbent_dr: float | None = None
        dr_lift: float | None = None
        dr_lift_ci: tuple[float, float] | None = None
        incumbent_naive_reward: float | None = None
        incumbent_naive_agreement: float | None = None

        if inc_policy is not None:
            inc_terms = self._compute_policy_terms(rows, q_predictors, inc_policy)
            incumbent_dr = inc_terms["dr"]
            lift_vals = target_terms["dr_vals"] - inc_terms["dr_vals"]
            dr_lift = float(np.mean(lift_vals))
            dr_lift_ci = self._group_bootstrap_ci(rows, lift_vals)
            incumbent_naive_reward = inc_terms["naive_mean_reward"]
            incumbent_naive_agreement = inc_terms["naive_agreement_rate"]

        anchoring = self.measure_anchoring_bias(records, target_policy=target_policy)
        naive_comparison = {
            "target_raw_agreement_rate": target_terms["naive_agreement_rate"],
            "target_raw_mean_reward": target_terms["naive_mean_reward"],
            "target_agreed_count": target_terms["naive_agreed_count"],
            "incumbent_raw_agreement_rate": incumbent_naive_agreement,
            "incumbent_raw_mean_reward": incumbent_naive_reward,
        }

        report = OffPolicyEvaluationReport(
            n_records=len(rows),
            n_groups=len({r["group_id"] for r in rows}),
            ips_estimate=target_terms["ips"],
            snips_estimate=target_terms["snips"],
            dr_estimate=target_terms["dr"],
            direct_method_estimate=target_terms["dm"],
            ess=target_terms["ess"],
            ess_fraction=target_terms["ess_fraction"],
            clipped_fraction=target_terms["clipped_fraction"],
            dr_ci_95=dr_ci_95,
            incumbent_dr_estimate=incumbent_dr,
            dr_lift_vs_incumbent=dr_lift,
            dr_lift_ci_95=dr_lift_ci,
            anchoring_bias=anchoring,
            naive_comparison=naive_comparison,
        )
        return report.to_dict()
