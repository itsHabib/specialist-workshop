"""Multi-valid listwise Newton gradient-boosted ranker with 2-margin factored Plackett-Luce loss."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from decision_workshop.tree import _midpoint
from workshop.counterfactual import CounterfactualRecord


def _logsumexp_1d(vals: np.ndarray) -> float:
    m = float(np.max(vals))
    return m + float(math.log(float(np.sum(np.exp(vals - m)))))


def _softplus(x: float) -> float:
    if x > 0.0:
        return x + math.log1p(math.exp(-x))
    return math.log1p(math.exp(x))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _infer_tree_features(states: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, list[str]]]:
    if not states:
        return {}, {}
    common = set(states[0].keys())
    for st in states[1:]:
        common &= set(st.keys())

    features: dict[str, str] = {}
    seen_cats: dict[str, list[str]] = {}
    for name in sorted(common):
        vals = [st[name] for st in states]
        if all(isinstance(v, bool) for v in vals):
            features[name] = "boolean"
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            for v in vals:
                if not math.isfinite(float(v)):
                    raise ValueError(f"non-finite numeric value in feature {name!r}")
            features[name] = "number"
        elif all(isinstance(v, str) for v in vals):
            features[name] = "category"
            seen_cats[name] = sorted({str(v) for v in vals})
    return features, seen_cats


def _numeric_feature_value(state: dict[str, Any], feat: str, kind: str) -> float:
    raw = state.get(feat, 0.0)
    if kind == "boolean":
        return 1.0 if raw else 0.0
    if raw is None:
        return 0.0
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"numeric feature {feat!r} expected finite number, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite numeric value in feature {feat!r}: {raw!r}")
    return val


@dataclass
class _LightweightEncoderSchema:
    """Minimal TabularFeatureEncoder-compatible schema view for ThreeTierCascade / edge_export."""

    numeric_specs: list[dict[str, Any]]
    categorical_specs: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric_specs": [dict(s) for s in self.numeric_specs],
            "categorical_specs": [
                {"name": s["name"], "categories": list(s["categories"])}
                for s in self.categorical_specs
            ],
        }


class _ClassOrInstanceMethod:
    """Descriptor allowing MultiValidListwiseBoostedRanker.fit(...) on class OR instance."""

    def __init__(self, func: Any) -> None:
        self._func = func

    def __get__(self, instance: Any, owner: Any) -> Any:
        target = owner if instance is None else instance
        return self._func.__get__(target, owner)


def _normalize_episode(
    ep: dict[str, Any] | CounterfactualRecord,
    default_labels: list[str] | None = None,
) -> dict[str, Any]:
    if isinstance(ep, CounterfactualRecord):
        chosen = [ep.best_action] if ep.best_action is not None else []
        clean = [a for a, o in ep.candidate_outcomes.items() if o.passed]
        illegal = list(ep.masked_actions) + [
            a for a, o in ep.candidate_outcomes.items() if not o.passed
        ]
        ties: list[str] = []
        if ep.best_reward is not None:
            ties = [
                a for a in clean
                if abs(ep.candidate_outcomes[a].reward - ep.best_reward) <= 1e-9
            ]
        cands = list(ep.legal_actions) + [a for a in ep.masked_actions if a not in ep.legal_actions]
        return {
            "state": dict(ep.state),
            "candidates": cands or list(default_labels or []),
            "chosen_actions": chosen,
            "verified_clean_actions": clean or list(chosen),
            "verified_illegal_actions": illegal,
            "objective_tie_actions": ties,
        }

    state = dict(ep.get("state") or ep.get("input") or {})
    cands = ep.get("candidates") or ep.get("labels") or ep.get("legal_actions") or default_labels or []
    if "chosen_actions" in ep and ep["chosen_actions"] is not None:
        chosen = [str(a) for a in ep["chosen_actions"]]
    elif ep.get("target") is not None:
        chosen = [str(ep["target"])]
    else:
        chosen = []

    if "verified_clean_actions" in ep and ep["verified_clean_actions"] is not None:
        clean = [str(a) for a in ep["verified_clean_actions"]]
    else:
        clean = list(chosen)
    for a in chosen:
        if a not in clean:
            clean.append(a)

    if "verified_illegal_actions" in ep and ep["verified_illegal_actions"] is not None:
        illegal = [str(a) for a in ep["verified_illegal_actions"]]
    else:
        illegal = [str(a) for a in ep.get("masked_actions", [])]

    ties_raw = ep.get("objective_tie_actions")
    if ties_raw is None:
        ties_raw = ep.get("valid_targets")
    ties = [str(a) for a in (ties_raw or [])]

    return {
        "state": state,
        "candidates": [str(a) for a in cands],
        "chosen_actions": chosen,
        "verified_clean_actions": clean,
        "verified_illegal_actions": illegal,
        "objective_tie_actions": ties,
    }


def _eval_tree_vector(node: dict[str, Any], state: dict[str, Any], features: dict[str, str]) -> list[float]:
    cur = node
    while "values" not in cur:
        feat = cur["feature"]
        op = cur["op"]
        thr = cur["value"]
        if op == "<=":
            kind = features.get(feat, "number")
            val = _numeric_feature_value(state, feat, kind)
            branch = "left" if val <= float(thr) else "right"
        else:
            branch = "left" if state.get(feat) == thr else "right"
        cur = cur[branch]
    return cur["values"]


def _fit_multi_output_newton_tree(
    states: list[dict[str, Any]],
    grad: np.ndarray,
    hess: np.ndarray,
    features: dict[str, str],
    num_classes: int,
    *,
    max_depth: int,
    min_leaf: int,
    learning_rate: float,
    l2_reg: float,
    min_split_gain: float,
) -> dict[str, Any]:
    ordered_features = sorted(features.items())
    n_rows = len(states)
    all_indices = list(range(n_rows))

    def make_leaf(indices: list[int]) -> dict[str, Any]:
        g_sum = np.sum(grad[indices], axis=0)
        h_sum = np.sum(hess[indices], axis=0)
        vals = [
            round(float(learning_rate * (-g_sum[c] / (h_sum[c] + l2_reg))), 10)
            for c in range(num_classes)
        ]
        return {"values": vals}

    def grow(indices: list[int], depth: int) -> dict[str, Any]:
        if depth >= max_depth or len(indices) < 2 * min_leaf:
            return make_leaf(indices)

        g_tot = np.sum(grad[indices], axis=0)
        h_tot = np.sum(hess[indices], axis=0)
        if float(np.max(np.abs(g_tot))) <= 1e-12 and float(np.max(np.abs(grad[indices]))) <= 1e-12:
            return make_leaf(indices)

        parent_score = float(np.sum((g_tot * g_tot) / (h_tot + l2_reg)))
        best_gain = min_split_gain
        best_split: tuple[str, str, Any] | None = None

        for feat, kind in ordered_features:
            if kind in ("number", "boolean"):
                ordered = sorted(
                    ((_numeric_feature_value(states[i], feat, kind), i) for i in indices),
                    key=lambda item: item[0],
                )
                g_left = np.zeros(num_classes, dtype=np.float64)
                h_left = np.zeros(num_classes, dtype=np.float64)
                n_sub = len(ordered)
                for pos in range(n_sub - min_leaf):
                    val, row_i = ordered[pos]
                    g_left += grad[row_i]
                    h_left += hess[row_i]
                    left_cnt = pos + 1
                    next_val = ordered[left_cnt][0]
                    if left_cnt >= min_leaf and val != next_val:
                        g_right = g_tot - g_left
                        h_right = h_tot - h_left
                        score = float(
                            np.sum((g_left * g_left) / (h_left + l2_reg))
                            + np.sum((g_right * g_right) / (h_right + l2_reg))
                        )
                        gain = score - parent_score
                        if gain > best_gain:
                            best_gain = gain
                            best_split = (feat, "<=", float(_midpoint(val, next_val)))
            elif kind == "category":
                buckets_g: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(num_classes, dtype=np.float64))
                buckets_h: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(num_classes, dtype=np.float64))
                buckets_cnt: dict[str, int] = defaultdict(int)
                for row_i in indices:
                    cval = str(states[row_i].get(feat, ""))
                    buckets_g[cval] += grad[row_i]
                    buckets_h[cval] += hess[row_i]
                    buckets_cnt[cval] += 1
                n_sub = len(indices)
                for cval in sorted(buckets_cnt.keys()):
                    left_cnt = buckets_cnt[cval]
                    right_cnt = n_sub - left_cnt
                    if min(left_cnt, right_cnt) < min_leaf:
                        continue
                    g_left = buckets_g[cval]
                    h_left = buckets_h[cval]
                    g_right = g_tot - g_left
                    h_right = h_tot - h_left
                    score = float(
                        np.sum((g_left * g_left) / (h_left + l2_reg))
                        + np.sum((g_right * g_right) / (h_right + l2_reg))
                    )
                    gain = score - parent_score
                    if gain > best_gain:
                        best_gain = gain
                        best_split = (feat, "==", cval)

        if best_split is None:
            return make_leaf(indices)

        s_feat, s_op, s_val = best_split
        left_idx: list[int] = []
        right_idx: list[int] = []
        if s_op == "<=":
            s_kind = features[s_feat]
            thr = float(s_val)
            for row_i in indices:
                if _numeric_feature_value(states[row_i], s_feat, s_kind) <= thr:
                    left_idx.append(row_i)
                else:
                    right_idx.append(row_i)
        else:
            for row_i in indices:
                if states[row_i].get(s_feat) == s_val:
                    left_idx.append(row_i)
                else:
                    right_idx.append(row_i)

        if len(left_idx) < min_leaf or len(right_idx) < min_leaf:
            return make_leaf(indices)

        return {
            "feature": s_feat,
            "op": s_op,
            "value": s_val,
            "left": grow(left_idx, depth + 1),
            "right": grow(right_idx, depth + 1),
        }

    return grow(all_indices, 0)


class MultiValidListwiseBoostedRanker:
    """Multi-output Newton CART ensemble trained with 2-margin factored Plackett-Luce loss.

    Enforces: chosen_clean > unchosen_verified_clean >> verified_illegal, with zero
    preference penalty across verified objective ties when zero_tie_penalty=True.
    """

    FORMAT = "specialist-workshop/listwise-gbdt-v1"
    MODEL_FAMILY = "listwise_gbdt"

    def __init__(
        self,
        *,
        labels: list[str] | None = None,
        features: dict[str, str] | None = None,
        seen_categories: dict[str, list[str]] | None = None,
        trees: list[dict[str, Any]] | None = None,
        base_scores: list[float] | None = None,
        n_estimators: int = 25,
        max_depth: int = 3,
        min_leaf: int = 2,
        learning_rate: float = 0.2,
        l2_reg: float = 1.0,
        legality_weight: float = 3.0,
        legality_margin: float = 1.5,
        style_weight: float = 1.0,
        zero_tie_penalty: bool = True,
        treat_all_clean_as_ties: bool = False,
        min_split_gain: float = 1e-9,
    ) -> None:
        self.labels: list[str] = list(labels or [])
        self.label_to_idx: dict[str, int] = {lbl: i for i, lbl in enumerate(self.labels)}
        self.features: dict[str, str] = dict(features or {})
        self.seen_categories: dict[str, list[str]] = {
            k: list(v) for k, v in (seen_categories or {}).items()
        }
        self.trees: list[dict[str, Any]] = list(trees or [])
        self.base_scores: list[float] = (
            [float(v) for v in base_scores]
            if base_scores is not None
            else [0.0 for _ in self.labels]
        )
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_leaf)
        self.learning_rate = float(learning_rate)
        self.l2_reg = float(l2_reg)
        self.legality_weight = float(legality_weight)
        self.legality_margin = float(legality_margin)
        self.style_weight = float(style_weight)
        self.zero_tie_penalty = bool(zero_tie_penalty)
        self.treat_all_clean_as_ties = bool(treat_all_clean_as_ties)
        self.min_split_gain = float(min_split_gain)
        self.encoder = self._build_encoder_schema()

    def _build_encoder_schema(self) -> _LightweightEncoderSchema:
        num_specs: list[dict[str, Any]] = []
        cat_specs: list[dict[str, Any]] = []
        for fname in sorted(self.features.keys()):
            kind = self.features[fname]
            if kind in ("number", "boolean"):
                num_specs.append({
                    "name": fname,
                    "mean": 0.0,
                    "std": 1.0,
                    "is_bool": kind == "boolean",
                })
            elif kind == "category":
                cat_specs.append({
                    "name": fname,
                    "categories": list(self.seen_categories.get(fname, [])),
                })
        return _LightweightEncoderSchema(numeric_specs=num_specs, categorical_specs=cat_specs)

    def episode_loss_and_grad(
        self,
        logits: np.ndarray,
        episode: dict[str, Any] | CounterfactualRecord,
    ) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        """Compute exact 2-margin factored Plackett-Luce loss, gradient, and diagonal Hessian."""
        ep = _normalize_episode(episode, self.labels)
        k_dim = len(self.labels)
        grad = np.zeros(k_dim, dtype=np.float64)
        hess = np.zeros(k_dim, dtype=np.float64)

        chosen_idx = [self.label_to_idx[a] for a in ep["chosen_actions"] if a in self.label_to_idx]
        clean_set = {self.label_to_idx[a] for a in ep["verified_clean_actions"] if a in self.label_to_idx}
        for ci in chosen_idx:
            clean_set.add(ci)
        illegal_idx = sorted(
            {
                self.label_to_idx[a]
                for a in ep["verified_illegal_actions"]
                if a in self.label_to_idx and self.label_to_idx[a] not in clean_set
            }
        )
        clean_idx = sorted(clean_set)

        # Term 1: Hard Legality Margin (clean >> illegal)
        legal_loss = 0.0
        if clean_idx and illegal_idx and self.legality_weight > 0.0:
            z_ill = logits[illegal_idx]
            z_cln = logits[clean_idx]
            lse_ill = _logsumexp_1d(z_ill)
            lse_neg_cln = _logsumexp_1d(-z_cln)
            log_s = self.legality_margin + lse_ill + lse_neg_cln
            legal_loss = self.legality_weight * _softplus(log_s)
            p_viol = _sigmoid(log_s)

            q_ill = np.exp(z_ill - lse_ill)
            r_cln = np.exp(-z_cln - lse_neg_cln)

            for pos, b in enumerate(illegal_idx):
                pb = p_viol * float(q_ill[pos])
                grad[b] += self.legality_weight * pb
                hess[b] += self.legality_weight * pb * (1.0 - pb)
            for pos, g in enumerate(clean_idx):
                pg = p_viol * float(r_cln[pos])
                grad[g] -= self.legality_weight * pg
                hess[g] += self.legality_weight * pg * (1.0 - pg)

        # Term 2: Soft Preference / Zero-Tie-Penalty Term
        pref_loss = 0.0
        if self.zero_tie_penalty:
            if self.treat_all_clean_as_ties:
                tie_set = set(clean_idx)
            else:
                tie_set = set(chosen_idx) | {
                    self.label_to_idx[a]
                    for a in ep["objective_tie_actions"]
                    if a in self.label_to_idx and self.label_to_idx[a] in clean_set
                }
        else:
            tie_set = set(chosen_idx)

        tie_idx = sorted(tie_set)
        non_tie_clean = [g for g in clean_idx if g not in tie_set]

        if tie_idx and non_tie_clean and self.style_weight > 0.0:
            z_cln = logits[clean_idx]
            z_tie = logits[tie_idx]
            lse_cln = _logsumexp_1d(z_cln)
            lse_tie = _logsumexp_1d(z_tie)
            pref_loss = self.style_weight * max(0.0, lse_cln - lse_tie)

            p_cln = np.exp(z_cln - lse_cln)
            p_tie = np.exp(z_tie - lse_tie)

            tie_pos_map = {idx_val: pos for pos, idx_val in enumerate(tie_idx)}
            for pos, g in enumerate(clean_idx):
                pg = float(p_cln[pos])
                if g in tie_pos_map:
                    pt = float(p_tie[tie_pos_map[g]])
                    grad[g] += self.style_weight * (pg - pt)
                else:
                    grad[g] += self.style_weight * pg
                hess[g] += self.style_weight * pg * (1.0 - pg)

        total_loss = legal_loss + pref_loss
        return total_loss, legal_loss, pref_loss, grad, hess

    @_ClassOrInstanceMethod
    def fit(
        cls_or_self: Any,
        episodes: list[dict[str, Any] | CounterfactualRecord],
        *,
        labels: list[str] | None = None,
        features: dict[str, str] | None = None,
        n_estimators: int | None = None,
        max_depth: int | None = None,
        min_leaf: int | None = None,
        learning_rate: float | None = None,
        l2_reg: float | None = None,
        legality_weight: float | None = None,
        legality_margin: float | None = None,
        style_weight: float | None = None,
        zero_tie_penalty: bool | None = None,
        treat_all_clean_as_ties: bool | None = None,
        min_split_gain: float | None = None,
    ) -> "MultiValidListwiseBoostedRanker":
        if not episodes:
            raise ValueError("episodes must be non-empty")

        is_instance = isinstance(cls_or_self, MultiValidListwiseBoostedRanker)
        if is_instance:
            ranker = cls_or_self
            if labels is not None:
                ranker.labels = list(labels)
            if features is not None:
                ranker.features = dict(features)
            if n_estimators is not None:
                ranker.n_estimators = int(n_estimators)
            if max_depth is not None:
                ranker.max_depth = int(max_depth)
            if min_leaf is not None:
                ranker.min_leaf = int(min_leaf)
            if learning_rate is not None:
                ranker.learning_rate = float(learning_rate)
            if l2_reg is not None:
                ranker.l2_reg = float(l2_reg)
            if legality_weight is not None:
                ranker.legality_weight = float(legality_weight)
            if legality_margin is not None:
                ranker.legality_margin = float(legality_margin)
            if style_weight is not None:
                ranker.style_weight = float(style_weight)
            if zero_tie_penalty is not None:
                ranker.zero_tie_penalty = bool(zero_tie_penalty)
            if treat_all_clean_as_ties is not None:
                ranker.treat_all_clean_as_ties = bool(treat_all_clean_as_ties)
            if min_split_gain is not None:
                ranker.min_split_gain = float(min_split_gain)
        else:
            ranker = cls_or_self(
                labels=labels,
                features=features,
                n_estimators=25 if n_estimators is None else n_estimators,
                max_depth=3 if max_depth is None else max_depth,
                min_leaf=2 if min_leaf is None else min_leaf,
                learning_rate=0.2 if learning_rate is None else learning_rate,
                l2_reg=1.0 if l2_reg is None else l2_reg,
                legality_weight=3.0 if legality_weight is None else legality_weight,
                legality_margin=1.5 if legality_margin is None else legality_margin,
                style_weight=1.0 if style_weight is None else style_weight,
                zero_tie_penalty=True if zero_tie_penalty is None else zero_tie_penalty,
                treat_all_clean_as_ties=False if treat_all_clean_as_ties is None else treat_all_clean_as_ties,
                min_split_gain=1e-9 if min_split_gain is None else min_split_gain,
            )

        norm_eps = [_normalize_episode(ep, ranker.labels or None) for ep in episodes]
        if not ranker.labels:
            vocab_set: set[str] = set()
            for ep in norm_eps:
                vocab_set.update(ep["candidates"])
                vocab_set.update(ep["chosen_actions"])
                vocab_set.update(ep["verified_clean_actions"])
                vocab_set.update(ep["verified_illegal_actions"])
            ranker.labels = sorted(vocab_set)
        if not ranker.labels:
            raise ValueError("cannot infer empty label vocabulary from episodes")
        ranker.label_to_idx = {lbl: i for i, lbl in enumerate(ranker.labels)}

        states = [ep["state"] for ep in norm_eps]
        inferred_feats, inferred_cats = _infer_tree_features(states)
        if not ranker.features:
            ranker.features = inferred_feats
            ranker.seen_categories = inferred_cats
        else:
            for fname, kind in ranker.features.items():
                if kind == "number":
                    for st in states:
                        _numeric_feature_value(st, fname, "number")
            ranker.seen_categories = {
                f: sorted({str(st.get(f, "")) for st in states})
                for f, kind in ranker.features.items()
                if kind == "category"
            }

        k_dim = len(ranker.labels)
        n_rows = len(norm_eps)
        ranker.base_scores = [0.0] * k_dim
        ranker.trees = []
        logits = np.zeros((n_rows, k_dim), dtype=np.float64)

        for _ in range(ranker.n_estimators):
            grad = np.zeros((n_rows, k_dim), dtype=np.float64)
            hess = np.zeros((n_rows, k_dim), dtype=np.float64)
            for row_i, ep in enumerate(norm_eps):
                _, _, _, g_i, h_i = ranker.episode_loss_and_grad(logits[row_i], ep)
                grad[row_i] = g_i
                hess[row_i] = h_i

            if float(np.max(np.abs(grad))) <= 1e-12:
                break

            tree = _fit_multi_output_newton_tree(
                states,
                grad,
                hess,
                ranker.features,
                k_dim,
                max_depth=ranker.max_depth,
                min_leaf=ranker.min_leaf,
                learning_rate=ranker.learning_rate,
                l2_reg=ranker.l2_reg,
                min_split_gain=ranker.min_split_gain,
            )
            ranker.trees.append(tree)
            for row_i, st in enumerate(states):
                delta = _eval_tree_vector(tree, st, ranker.features)
                logits[row_i] += np.asarray(delta, dtype=np.float64)

        ranker.encoder = ranker._build_encoder_schema()
        return ranker

    def predict_logits(self, state: dict[str, Any]) -> dict[str, float]:
        """Compute raw unnormalized logits for all labels."""
        scores = list(self.base_scores) if len(self.base_scores) == len(self.labels) else [0.0] * len(self.labels)
        for tree in self.trees:
            delta = _eval_tree_vector(tree, state, self.features)
            for idx, v in enumerate(delta):
                scores[idx] += float(v)
        return {lbl: float(scores[i]) for i, lbl in enumerate(self.labels)}

    def predict_proba(
        self,
        state: dict[str, Any],
        legal_actions: list[str] | None = None,
    ) -> dict[str, float]:
        """Compute masked softmax probabilities over legal_actions."""
        logits = self.predict_logits(state)
        pool = list(legal_actions) if legal_actions is not None else list(self.labels)
        allowed = set(pool)
        active = [lbl for lbl in self.labels if lbl in allowed]
        if not active:
            return {lbl: 0.0 for lbl in self.labels}
        max_l = max(logits[lbl] for lbl in active)
        exps = {lbl: (math.exp(logits[lbl] - max_l) if lbl in allowed else 0.0) for lbl in self.labels}
        total = sum(exps.values())
        if total <= 0.0:
            return {lbl: 0.0 for lbl in self.labels}
        return {lbl: float(exps[lbl] / total) for lbl in self.labels}

    def predict(
        self,
        state: dict[str, Any],
        legal_actions: list[str] | None = None,
    ) -> dict[str, Any]:
        """Rank legal actions and return top action, confidence, margin, probs, and logits."""
        logits = self.predict_logits(state)
        pool = list(legal_actions) if legal_actions is not None else list(self.labels)
        if not pool:
            return {
                "action": None,
                "confidence": 0.0,
                "margin": 0.0,
                "probs": {lbl: 0.0 for lbl in self.labels},
                "logits": logits,
            }
        probs = self.predict_proba(state, pool)
        ranked = sorted(
            pool,
            key=lambda a: (-probs.get(a, 0.0), self.label_to_idx.get(a, 999)),
        )
        top1 = ranked[0]
        p1 = float(probs.get(top1, 0.0))
        p2 = float(probs.get(ranked[1], 0.0)) if len(ranked) > 1 else 0.0
        return {
            "action": top1,
            "confidence": p1,
            "margin": max(0.0, p1 - p2),
            "probs": probs,
            "logits": logits,
        }

    def repair_predict(
        self,
        state: dict[str, Any],
        failed_action: str,
        violation_code: str,
        remaining_legal: list[str],
    ) -> dict[str, Any]:
        """Fallback repair prediction excluding failed_action."""
        _ = violation_code
        pool = [a for a in remaining_legal if a != failed_action]
        return self.predict(state, pool)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.FORMAT,
            "model_family": self.MODEL_FAMILY,
            "labels": list(self.labels),
            "features": dict(self.features),
            "seen_categories": {k: list(v) for k, v in self.seen_categories.items()},
            "base_scores": [float(v) for v in self.base_scores],
            "trees": list(self.trees),
            "encoder": self.encoder.to_dict(),
            "config": {
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "min_leaf": self.min_leaf,
                "learning_rate": self.learning_rate,
                "l2_reg": self.l2_reg,
                "legality_weight": self.legality_weight,
                "legality_margin": self.legality_margin,
                "style_weight": self.style_weight,
                "zero_tie_penalty": self.zero_tie_penalty,
                "treat_all_clean_as_ties": self.treat_all_clean_as_ties,
                "min_split_gain": self.min_split_gain,
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MultiValidListwiseBoostedRanker":
        if payload.get("model_family") not in (None, cls.MODEL_FAMILY):
            raise ValueError(f"unsupported model_family: {payload.get('model_family')!r}")
        cfg = payload.get("config", {})
        return cls(
            labels=list(payload["labels"]),
            features=dict(payload.get("features", {})),
            seen_categories=dict(payload.get("seen_categories", {})),
            trees=list(payload.get("trees", [])),
            base_scores=list(payload.get("base_scores", [0.0] * len(payload["labels"]))),
            n_estimators=int(cfg.get("n_estimators", 25)),
            max_depth=int(cfg.get("max_depth", 3)),
            min_leaf=int(cfg.get("min_leaf", 2)),
            learning_rate=float(cfg.get("learning_rate", 0.2)),
            l2_reg=float(cfg.get("l2_reg", 1.0)),
            legality_weight=float(cfg.get("legality_weight", 3.0)),
            legality_margin=float(cfg.get("legality_margin", 1.5)),
            style_weight=float(cfg.get("style_weight", 1.0)),
            zero_tie_penalty=bool(cfg.get("zero_tie_penalty", True)),
            treat_all_clean_as_ties=bool(cfg.get("treat_all_clean_as_ties", False)),
            min_split_gain=float(cfg.get("min_split_gain", 1e-9)),
        )
