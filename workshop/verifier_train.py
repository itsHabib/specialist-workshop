"""Verifier-rewarded specialist training (GRPO/RWR + diagnostic repair) and naive BC baseline."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from workshop.counterfactual import CounterfactualRecord, RepairPair


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    neg_inf = np.where(mask > 0.5, logits, -1e9)
    probs = _softmax(neg_inf)
    probs = np.where(mask > 0.5, probs, 0.0)
    row_sums = np.sum(probs, axis=-1, keepdims=True)
    safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
    return probs / safe_sums


@dataclass
class TabularFeatureEncoder:
    """Deterministic JSON-serializable state encoder for linear/MLP edge models."""

    numeric_specs: list[dict[str, Any]]
    categorical_specs: list[dict[str, Any]]

    @property
    def dim(self) -> int:
        return len(self.numeric_specs) + sum(len(c["categories"]) for c in self.categorical_specs)

    @classmethod
    def fit(cls, states: list[dict[str, Any]], *, feature_names: list[str] | None = None) -> "TabularFeatureEncoder":
        if not states:
            raise ValueError("cannot fit TabularFeatureEncoder on empty states")
        if feature_names is None:
            common_keys = set(states[0].keys())
            for st in states[1:]:
                common_keys &= set(st.keys())
            names = sorted(
                k for k in common_keys
                if isinstance(states[0][k], (int, float, bool, str))
            )
        else:
            names = list(feature_names)

        numeric_specs: list[dict[str, Any]] = []
        categorical_specs: list[dict[str, Any]] = []

        for name in names:
            sample_vals = [st[name] for st in states]
            if all(isinstance(v, bool) for v in sample_vals):
                arr = np.array([1.0 if v else 0.0 for v in sample_vals], dtype=np.float64)
                mean = float(np.mean(arr))
                std = float(np.std(arr))
                numeric_specs.append({
                    "name": name,
                    "mean": mean,
                    "std": std if std >= 1e-8 else 1.0,
                    "is_bool": True,
                })
            elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in sample_vals):
                arr = np.array([float(v) for v in sample_vals], dtype=np.float64)
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"non-finite numeric value in feature {name!r}")
                mean = float(np.mean(arr))
                std = float(np.std(arr))
                numeric_specs.append({
                    "name": name,
                    "mean": mean,
                    "std": std if std >= 1e-8 else 1.0,
                    "is_bool": False,
                })
            elif all(isinstance(v, str) for v in sample_vals):
                cats = sorted({str(v) for v in sample_vals})
                categorical_specs.append({"name": name, "categories": cats})
            else:
                # Skip non-scalar or mixed-type metadata fields unless explicitly requested
                if feature_names is not None:
                    raise ValueError(f"feature {name!r} has mixed or unsupported types")

        return cls(numeric_specs=numeric_specs, categorical_specs=categorical_specs)

    def encode_one(self, state: dict[str, Any]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float64)
        idx = 0
        for spec in self.numeric_specs:
            raw = state.get(spec["name"], 0.0)
            val = (1.0 if raw else 0.0) if spec["is_bool"] else float(raw)
            if not math.isfinite(val):
                raise ValueError(f"non-finite value for {spec['name']!r}: {raw!r}")
            vec[idx] = (val - spec["mean"]) / spec["std"]
            idx += 1
        for spec in self.categorical_specs:
            val = state.get(spec["name"])
            for cat in spec["categories"]:
                vec[idx] = 1.0 if val == cat else 0.0
                idx += 1
        return vec

    def encode_batch(self, states: list[dict[str, Any]]) -> np.ndarray:
        if not states:
            return np.zeros((0, self.dim), dtype=np.float64)
        return np.vstack([self.encode_one(s) for s in states])

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric_specs": [dict(s) for s in self.numeric_specs],
            "categorical_specs": [
                {"name": s["name"], "categories": list(s["categories"])}
                for s in self.categorical_specs
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TabularFeatureEncoder":
        return cls(
            numeric_specs=[dict(s) for s in payload["numeric_specs"]],
            categorical_specs=[
                {"name": s["name"], "categories": list(s["categories"])}
                for s in payload["categorical_specs"]
            ],
        )


class _ParamHead:
    """Pure-NumPy regularized softmax linear or 1-hidden-layer ReLU MLP."""

    def __init__(
        self,
        *,
        input_dim: int,
        num_classes: int,
        model_type: str = "mlp",
        hidden_dim: int = 32,
        seed: int = 29,
    ) -> None:
        if model_type not in ("linear", "mlp"):
            raise ValueError(f"model_type must be 'linear' or 'mlp', got {model_type!r}")
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.model_type = model_type
        self.hidden_dim = int(hidden_dim) if model_type == "mlp" else 0
        rng = np.random.default_rng(seed)

        if model_type == "linear":
            scale = 1.0 / math.sqrt(max(1, self.input_dim))
            self.w1 = rng.normal(0.0, scale, size=(self.input_dim, self.num_classes))
            self.b1 = np.zeros(self.num_classes, dtype=np.float64)
            self.w2 = None
            self.b2 = None
        else:
            s1 = math.sqrt(2.0 / max(1, self.input_dim))
            s2 = math.sqrt(1.0 / max(1, self.hidden_dim))
            self.w1 = rng.normal(0.0, s1, size=(self.input_dim, self.hidden_dim))
            self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
            self.w2 = rng.normal(0.0, s2, size=(self.hidden_dim, self.num_classes))
            self.b2 = np.zeros(self.num_classes, dtype=np.float64)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        if self.model_type == "linear":
            logits = x @ self.w1 + self.b1
            return logits, None, None
        pre_act = x @ self.w1 + self.b1
        hidden = np.maximum(0.0, pre_act)
        logits = hidden @ self.w2 + self.b2
        return logits, pre_act, hidden

    def fit_weighted_targets(
        self,
        x: np.ndarray,
        target_weights: np.ndarray,
        *,
        candidate_masks: np.ndarray | None = None,
        epochs: int = 280,
        lr: float = 0.08,
        l2: float = 1e-3,
    ) -> list[float]:
        """Minimize weighted cross-entropy against target_weights (shape [N, C])."""
        n = x.shape[0]
        if n == 0:
            return []
        losses: list[float] = []

        # Adam optimizer state for fast deterministic convergence
        params = [self.w1, self.b1] if self.model_type == "linear" else [self.w1, self.b1, self.w2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for step in range(1, epochs + 1):
            logits, pre_act, hidden = self.forward(x)
            if candidate_masks is not None:
                probs = _masked_softmax(logits, candidate_masks)
            else:
                probs = _softmax(logits)

            weight_sum = np.sum(target_weights, axis=1, keepdims=True)
            safe_probs = np.clip(probs, 1e-12, 1.0)
            ce = -np.sum(target_weights * np.log(safe_probs)) / max(1.0, float(np.sum(weight_sum)))
            reg = 0.5 * l2 * (float(np.sum(self.w1 * self.w1)) + (float(np.sum(self.w2 * self.w2)) if self.w2 is not None else 0.0))
            losses.append(float(ce + reg))

            # dL/dlogits = (probs * row_weight_sum - target_weights) / N
            dlogits = (probs * weight_sum - target_weights) / n
            if candidate_masks is not None:
                dlogits = np.where(candidate_masks > 0.5, dlogits, 0.0)

            if self.model_type == "linear":
                gw1 = x.T @ dlogits + l2 * self.w1
                gb1 = np.sum(dlogits, axis=0)
                grads = [gw1, gb1]
            else:
                gw2 = hidden.T @ dlogits + l2 * self.w2
                gb2 = np.sum(dlogits, axis=0)
                dhidden = dlogits @ self.w2.T
                dpre = np.where(pre_act > 0.0, dhidden, 0.0)
                gw1 = x.T @ dpre + l2 * self.w1
                gb1 = np.sum(dpre, axis=0)
                grads = [gw1, gb1, gw2, gb2]

            b1_corr = 1.0 - (beta1 ** step)
            b2_corr = 1.0 - (beta2 ** step)
            for idx, (param, grad) in enumerate(zip(params, grads)):
                m[idx] = beta1 * m[idx] + (1.0 - beta1) * grad
                v[idx] = beta2 * v[idx] + (1.0 - beta2) * (grad * grad)
                m_hat = m[idx] / b1_corr
                v_hat = v[idx] / b2_corr
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

        return losses

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "model_type": self.model_type,
            "hidden_dim": self.hidden_dim,
            "w1": self.w1.tolist(),
            "b1": self.b1.tolist(),
        }
        if self.model_type == "mlp" and self.w2 is not None and self.b2 is not None:
            payload["w2"] = self.w2.tolist()
            payload["b2"] = self.b2.tolist()
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "_ParamHead":
        head = cls(
            input_dim=payload["input_dim"],
            num_classes=payload["num_classes"],
            model_type=payload["model_type"],
            hidden_dim=payload.get("hidden_dim", 0),
        )
        head.w1 = np.array(payload["w1"], dtype=np.float64)
        head.b1 = np.array(payload["b1"], dtype=np.float64)
        if head.model_type == "mlp":
            head.w2 = np.array(payload["w2"], dtype=np.float64)
            head.b2 = np.array(payload["b2"], dtype=np.float64)
        return head


class NaiveBehavioralCloner:
    """Single-label cross-entropy behavioral cloning baseline (no counterfactuals or diagnostic repair)."""

    def __init__(
        self,
        *,
        labels: list[str],
        encoder: TabularFeatureEncoder,
        head: _ParamHead,
    ) -> None:
        self.labels = list(labels)
        self.label_to_idx = {label: i for i, label in enumerate(self.labels)}
        self.encoder = encoder
        self.head = head

    @classmethod
    def fit(
        cls,
        states: list[dict[str, Any]],
        targets: list[str],
        *,
        labels: list[str] | None = None,
        feature_names: list[str] | None = None,
        model_type: str = "linear",
        hidden_dim: int = 24,
        epochs: int = 220,
        lr: float = 0.08,
        l2: float = 1e-3,
        seed: int = 29,
    ) -> "NaiveBehavioralCloner":
        if len(states) != len(targets) or not states:
            raise ValueError("states and targets must be non-empty and equal length")
        vocab = list(labels) if labels is not None else sorted(set(targets))
        label_to_idx = {label: i for i, label in enumerate(vocab)}
        encoder = TabularFeatureEncoder.fit(states, feature_names=feature_names)
        x = encoder.encode_batch(states)
        y = np.zeros((len(states), len(vocab)), dtype=np.float64)
        for row_idx, tgt in enumerate(targets):
            if tgt not in label_to_idx:
                raise ValueError(f"unknown target {tgt!r}")
            y[row_idx, label_to_idx[tgt]] = 1.0
        head = _ParamHead(
            input_dim=encoder.dim,
            num_classes=len(vocab),
            model_type=model_type,
            hidden_dim=hidden_dim,
            seed=seed,
        )
        head.fit_weighted_targets(x, y, epochs=epochs, lr=lr, l2=l2)
        return cls(labels=vocab, encoder=encoder, head=head)

    def predict_proba(self, state: dict[str, Any]) -> dict[str, float]:
        x = self.encoder.encode_one(state).reshape(1, -1)
        logits, _, _ = self.head.forward(x)
        probs = _softmax(logits)[0]
        return {label: float(probs[i]) for i, label in enumerate(self.labels)}

    def predict(
        self,
        state: dict[str, Any],
        candidates: list[str] | None = None,
        *,
        exclude_failed: list[str] | None = None,
    ) -> dict[str, Any]:
        probs = self.predict_proba(state)
        pool = list(candidates) if candidates is not None else list(self.labels)
        if exclude_failed:
            filtered = [a for a in pool if a not in exclude_failed]
            if filtered:
                pool = filtered
        if not pool:
            return {"action": None, "confidence": 0.0, "probs": probs}
        ranked = sorted(pool, key=lambda a: (-probs.get(a, 0.0), self.labels.index(a) if a in self.labels else 999))
        best = ranked[0]
        return {"action": best, "confidence": float(probs.get(best, 0.0)), "probs": probs}

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "naive-behavioral-cloner-v1",
            "labels": list(self.labels),
            "encoder": self.encoder.to_dict(),
            "head": self.head.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "NaiveBehavioralCloner":
        return cls(
            labels=list(payload["labels"]),
            encoder=TabularFeatureEncoder.from_dict(payload["encoder"]),
            head=_ParamHead.from_dict(payload["head"]),
        )


class VerifierSpecialist:
    """Dual-head specialist: GRPO/RWR PolicyHead + diagnostic-conditioned RepairHead."""

    def __init__(
        self,
        *,
        labels: list[str],
        encoder: TabularFeatureEncoder,
        policy_head: _ParamHead,
        repair_head: _ParamHead | None = None,
        violation_codes: list[str] | None = None,
        training_stats: dict[str, Any] | None = None,
    ) -> None:
        self.labels = list(labels)
        self.label_to_idx = {label: i for i, label in enumerate(self.labels)}
        self.encoder = encoder
        self.policy_head = policy_head
        self.repair_head = repair_head
        self.violation_codes = list(violation_codes or [])
        self.code_to_idx = {code: i for i, code in enumerate(self.violation_codes)}
        self.training_stats = dict(training_stats or {})

    def _encode_repair_input(
        self,
        state: dict[str, Any],
        failed_action: str,
        violation_code: str,
    ) -> np.ndarray:
        base = self.encoder.encode_one(state)
        n_labels = len(self.labels)
        n_codes = len(self.violation_codes) + 1  # +1 for unknown code slot
        action_oh = np.zeros(n_labels, dtype=np.float64)
        if failed_action in self.label_to_idx:
            action_oh[self.label_to_idx[failed_action]] = 1.0
        code_oh = np.zeros(n_codes, dtype=np.float64)
        if violation_code in self.code_to_idx:
            code_oh[self.code_to_idx[violation_code]] = 1.0
        else:
            code_oh[-1] = 1.0
        return np.concatenate([base, action_oh, code_oh])

    def predict_proba(
        self,
        state: dict[str, Any],
        legal_actions: list[str] | None = None,
    ) -> dict[str, float]:
        x = self.encoder.encode_one(state).reshape(1, -1)
        logits, _, _ = self.policy_head.forward(x)
        allowed = set(legal_actions) if legal_actions is not None else set(self.labels)
        mask = np.array([[1.0 if lbl in allowed else 0.0 for lbl in self.labels]], dtype=np.float64)
        if np.sum(mask) <= 0.0:
            return {lbl: 0.0 for lbl in self.labels}
        probs = _masked_softmax(logits, mask)[0]
        return {lbl: float(probs[i]) for i, lbl in enumerate(self.labels)}

    def predict(
        self,
        state: dict[str, Any],
        legal_actions: list[str] | None = None,
    ) -> dict[str, Any]:
        pool = list(legal_actions) if legal_actions is not None else list(self.labels)
        if not pool:
            return {
                "action": None,
                "confidence": 0.0,
                "margin": 0.0,
                "probs": {lbl: 0.0 for lbl in self.labels},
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
        }

    def repair_predict(
        self,
        state: dict[str, Any],
        failed_action: str,
        violation_code: str,
        remaining_legal: list[str],
    ) -> dict[str, Any]:
        """Conditioned repair prediction given (state, failed_action, violation_code)."""
        pool = [a for a in remaining_legal if a != failed_action]
        if not pool:
            return {"action": None, "confidence": 0.0, "margin": 0.0, "probs": {}}
        if self.repair_head is None:
            return self.predict(state, pool)

        x = self._encode_repair_input(state, failed_action, violation_code).reshape(1, -1)
        logits, _, _ = self.repair_head.forward(x)
        allowed = set(pool)
        mask = np.array([[1.0 if lbl in allowed else 0.0 for lbl in self.labels]], dtype=np.float64)
        probs_arr = _masked_softmax(logits, mask)[0]
        probs = {lbl: float(probs_arr[i]) for i, lbl in enumerate(self.labels)}
        ranked = sorted(pool, key=lambda a: (-probs.get(a, 0.0), self.label_to_idx.get(a, 999)))
        top1 = ranked[0]
        p1 = float(probs.get(top1, 0.0))
        p2 = float(probs.get(ranked[1], 0.0)) if len(ranked) > 1 else 0.0
        return {
            "action": top1,
            "confidence": p1,
            "margin": max(0.0, p1 - p2),
            "probs": probs,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "verifier-specialist-v1",
            "labels": list(self.labels),
            "encoder": self.encoder.to_dict(),
            "policy_head": self.policy_head.to_dict(),
            "repair_head": self.repair_head.to_dict() if self.repair_head is not None else None,
            "violation_codes": list(self.violation_codes),
            "training_stats": dict(self.training_stats),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "VerifierSpecialist":
        repair_payload = payload.get("repair_head")
        return cls(
            labels=list(payload["labels"]),
            encoder=TabularFeatureEncoder.from_dict(payload["encoder"]),
            policy_head=_ParamHead.from_dict(payload["policy_head"]),
            repair_head=_ParamHead.from_dict(repair_payload) if repair_payload is not None else None,
            violation_codes=list(payload.get("violation_codes", [])),
            training_stats=dict(payload.get("training_stats", {})),
        )


class VerifierRewardTrainer:
    """Train PolicyHead via GRPO/RWR advantage weights exp(beta * A(s, a)) + RepairHead."""

    def __init__(
        self,
        *,
        model_type: str = "mlp",
        hidden_dim: int = 32,
        beta: float = 2.0,
        advantage_clip: float = 5.0,
        epochs: int = 280,
        lr: float = 0.07,
        l2: float = 1e-3,
        seed: int = 29,
    ) -> None:
        if model_type not in ("linear", "mlp"):
            raise ValueError("model_type must be 'linear' or 'mlp'")
        self.model_type = model_type
        self.hidden_dim = int(hidden_dim)
        self.beta = float(beta)
        self.advantage_clip = float(advantage_clip)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.l2 = float(l2)
        self.seed = int(seed)

    def fit(
        self,
        records: list[CounterfactualRecord],
        *,
        labels: list[str] | None = None,
        feature_names: list[str] | None = None,
        extra_repair_pairs: list[RepairPair] | None = None,
    ) -> VerifierSpecialist:
        if not records:
            raise ValueError("records must be non-empty")
        vocab = list(labels) if labels is not None else sorted(
            {a for r in records for a in r.legal_actions}
        )
        if not vocab:
            raise ValueError("label vocabulary is empty")
        label_to_idx = {lbl: i for i, lbl in enumerate(vocab)}

        states = [r.state for r in records]
        encoder = TabularFeatureEncoder.fit(states, feature_names=feature_names)
        x_policy = encoder.encode_batch(states)

        n = len(records)
        c = len(vocab)
        masks = np.zeros((n, c), dtype=np.float64)
        target_weights = np.zeros((n, c), dtype=np.float64)

        for row_idx, rec in enumerate(records):
            legal = [a for a in rec.legal_actions if a in label_to_idx]
            if not legal:
                continue
            raw_weights: dict[str, float] = {}
            for action in legal:
                col = label_to_idx[action]
                masks[row_idx, col] = 1.0
                adv = float(rec.group_advantages.get(action, 0.0))
                clipped = max(-self.advantage_clip, min(self.advantage_clip, adv))
                outcome = rec.candidate_outcomes.get(action)
                passed = outcome.passed if outcome is not None else True
                weight = math.exp(self.beta * clipped)
                # Suppress failing legal actions strongly relative to verified winners
                if not passed:
                    weight *= 0.05
                raw_weights[action] = weight

            total_w = sum(raw_weights.values())
            if total_w > 0.0:
                for action, weight in raw_weights.items():
                    target_weights[row_idx, label_to_idx[action]] = weight / total_w

        policy_head = _ParamHead(
            input_dim=encoder.dim,
            num_classes=c,
            model_type=self.model_type,
            hidden_dim=self.hidden_dim,
            seed=self.seed,
        )
        policy_losses = policy_head.fit_weighted_targets(
            x_policy,
            target_weights,
            candidate_masks=masks,
            epochs=self.epochs,
            lr=self.lr,
            l2=self.l2,
        )

        # Collect counterfactual RepairPairs
        all_repairs: list[RepairPair] = []
        for rec in records:
            all_repairs.extend(rec.repair_pairs)
        if extra_repair_pairs:
            all_repairs.extend(extra_repair_pairs)

        violation_codes = sorted({rp.violation_code for rp in all_repairs if rp.violation_code})
        repair_head: _ParamHead | None = None
        repair_losses: list[float] = []

        if all_repairs:
            code_to_idx = {code: i for i, code in enumerate(violation_codes)}
            repair_dim = encoder.dim + c + (len(violation_codes) + 1)
            x_rep = np.zeros((len(all_repairs), repair_dim), dtype=np.float64)
            y_rep = np.zeros((len(all_repairs), c), dtype=np.float64)
            rep_masks = np.ones((len(all_repairs), c), dtype=np.float64)

            for idx, rp in enumerate(all_repairs):
                base = encoder.encode_one(rp.state)
                action_oh = np.zeros(c, dtype=np.float64)
                if rp.failed_action in label_to_idx:
                    f_col = label_to_idx[rp.failed_action]
                    action_oh[f_col] = 1.0
                    rep_masks[idx, f_col] = 0.0
                code_oh = np.zeros(len(violation_codes) + 1, dtype=np.float64)
                if rp.violation_code in code_to_idx:
                    code_oh[code_to_idx[rp.violation_code]] = 1.0
                else:
                    code_oh[-1] = 1.0
                x_rep[idx] = np.concatenate([base, action_oh, code_oh])

                if rp.repair_action in label_to_idx:
                    adv = max(-self.advantage_clip, min(self.advantage_clip, float(rp.advantage)))
                    w = math.exp(0.5 * self.beta * adv)
                    y_rep[idx, label_to_idx[rp.repair_action]] = max(0.25, min(8.0, w))

            repair_head = _ParamHead(
                input_dim=repair_dim,
                num_classes=c,
                model_type=self.model_type,
                hidden_dim=self.hidden_dim,
                seed=self.seed + 7,
            )
            repair_losses = repair_head.fit_weighted_targets(
                x_rep,
                y_rep,
                candidate_masks=rep_masks,
                epochs=self.epochs,
                lr=self.lr,
                l2=self.l2,
            )

        stats = {
            "train_records": len(records),
            "repair_pairs": len(all_repairs),
            "model_type": self.model_type,
            "beta": self.beta,
            "policy_loss_start": policy_losses[0] if policy_losses else None,
            "policy_loss_end": policy_losses[-1] if policy_losses else None,
            "repair_loss_end": repair_losses[-1] if repair_losses else None,
        }
        return VerifierSpecialist(
            labels=vocab,
            encoder=encoder,
            policy_head=policy_head,
            repair_head=repair_head,
            violation_codes=violation_codes,
            training_stats=stats,
        )


def export_mlx_rwr_dataset(
    records: list[CounterfactualRecord],
    out_dir: str | Path,
    *,
    beta: float = 2.0,
) -> dict[str, Any]:
    """Export Apple Silicon MLX LoRA RWR & counterfactual repair JSONL files (safe without weights)."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    rwr_rows: list[dict[str, Any]] = []
    pref_rows: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []

    for rec in records:
        if not rec.legal_actions or rec.best_action is None:
            continue
        prompt_payload = {
            "case_id": rec.case_id,
            "state": rec.state,
            "legal_actions": rec.legal_actions,
        }
        prompt_text = json.dumps(prompt_payload, sort_keys=True, separators=(",", ":"))
        best_adv = float(rec.group_advantages.get(rec.best_action, 0.0))
        rwr_weight = math.exp(beta * max(-5.0, min(5.0, best_adv)))

        rwr_rows.append({
            "case_id": rec.case_id,
            "group_id": rec.group_id,
            "split": rec.split,
            "weight": round(rwr_weight, 6),
            "advantage": round(best_adv, 6),
            "messages": [
                {"role": "system", "content": "Select the highest-reward admissible action."},
                {"role": "user", "content": prompt_text},
                {"role": "assistant", "content": json.dumps({"action": rec.best_action})},
            ],
        })

        worst_action = min(
            rec.legal_actions,
            key=lambda a: rec.candidate_outcomes[a].reward if a in rec.candidate_outcomes else 0.0,
        )
        if worst_action != rec.best_action:
            pref_rows.append({
                "case_id": rec.case_id,
                "group_id": rec.group_id,
                "prompt": prompt_text,
                "chosen": json.dumps({"action": rec.best_action}),
                "rejected": json.dumps({"action": worst_action}),
                "chosen_reward": rec.best_reward,
                "rejected_reward": rec.candidate_outcomes[worst_action].reward,
            })

        for rp in rec.repair_pairs:
            rep_prompt = json.dumps({
                "case_id": rp.case_id,
                "state": rp.state,
                "failed_action": rp.failed_action,
                "violation_code": rp.violation_code,
            }, sort_keys=True, separators=(",", ":"))
            repair_rows.append({
                "case_id": rp.case_id,
                "group_id": rp.group_id,
                "messages": [
                    {"role": "system", "content": "Repair the failed decision using the diagnostic violation code."},
                    {"role": "user", "content": rep_prompt},
                    {"role": "assistant", "content": json.dumps({"action": rp.repair_action})},
                ],
            })

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

    rwr_path = target_dir / "train_rwr.jsonl"
    pref_path = target_dir / "preferences.jsonl"
    repair_path = target_dir / "repair_trajectories.jsonl"
    manifest_path = target_dir / "manifest.json"

    _write_jsonl(rwr_path, rwr_rows)
    _write_jsonl(pref_path, pref_rows)
    _write_jsonl(repair_path, repair_rows)

    manifest = {
        "format": "mlx-rwr-export-v1",
        "rwr_count": len(rwr_rows),
        "preference_count": len(pref_rows),
        "repair_count": len(repair_rows),
        "files": {
            "train_rwr": str(rwr_path),
            "preferences": str(pref_path),
            "repair_trajectories": str(repair_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def benchmark_pcb_counterfactual_vs_naive(*, seed: int = 29) -> dict[str, Any]:
    """Compare Naive Behavioral Cloning vs ConstraintGuard + GRPO/RWR + Diagnostic Repair on held-out PCB boards."""
    from workshop.counterfactual import CounterfactualDatasetBuilder
    from workshop.pcb_routing import (
        PCB_ACTIONS,
        build_pcb_constraint_guard,
        evaluate_pcb_action,
        generate_pcb_splits,
    )

    splits = generate_pcb_splits(seed=seed)
    train_cases = splits["train"]
    final_cases = splits["final"]
    guard = build_pcb_constraint_guard()

    # Check strict group disjointness across train / dev / final
    assert len({c["group_id"] for c in train_cases} & {c["group_id"] for c in final_cases}) == 0

    builder = CounterfactualDatasetBuilder(guard=guard, outcome_fn=evaluate_pcb_action)
    train_records = builder.build(train_cases, candidates=list(PCB_ACTIONS), split="train")

    # 1. Naive Behavioral Cloner trained only on scalar telemetry & single labels (no patch, no guard mask, no repair head)
    scalar_features = [
        "signal_class",
        "clearance_north",
        "clearance_south",
        "clearance_east",
        "clearance_west",
        "via_budget",
        "crosstalk_index",
        "congestion_ratio",
        "thermal_load",
    ]
    naive = NaiveBehavioralCloner.fit(
        [c["state"] for c in train_cases],
        [c["target"] for c in train_cases],
        labels=list(PCB_ACTIONS),
        feature_names=scalar_features,
        model_type="linear",
        seed=seed,
    )

    # 2. VerifierSpecialist trained with GRPO/RWR advantage weights + diagnostic RepairHead + fused patch descriptors
    specialist = VerifierRewardTrainer(model_type="mlp", hidden_dim=32, beta=2.5, seed=seed).fit(
        train_records,
        labels=list(PCB_ACTIONS),
    )

    naive_a1_pass = 0
    naive_a3_pass = 0
    naive_a1_exact = 0
    naive_a3_exact = 0
    naive_violations = 0

    spec_a1_pass = 0
    spec_a2_pass = 0
    spec_a3_pass = 0
    spec_a1_exact = 0
    spec_a3_exact = 0
    spec_violations = 0

    diag_repair_a1_pass = 0
    diag_repair_a3_pass = 0
    diag_repair_violations = 0

    for case in final_cases:
        state = case["state"]
        target = case["target"]
        candidates = list(PCB_ACTIONS)

        # Evaluate Naive BC (no diagnostic feedback: same policy on retries -> stalls at Attempt 1)
        n_pred = naive.predict(state, candidates)["action"]
        n_ver = guard.verify(state, n_pred)
        if not n_ver["passed"]:
            naive_violations += 1
        else:
            naive_a1_pass += 1
            naive_a3_pass += 1
        if n_pred == target:
            naive_a1_exact += 1
            naive_a3_exact += 1

        # Evaluate Diagnostic RepairHead rescuing failed Attempt-1 proposals inside ConstraintGuard
        legal = guard.legal_actions(state, candidates)
        if n_pred in legal and n_ver["passed"]:
            diag_repair_a1_pass += 1
            diag_repair_a3_pass += 1
        else:
            remaining_from_naive = [a for a in legal if a != n_pred]
            rep_action = specialist.repair_predict(
                state, n_pred, n_ver.get("code") or "ERR_VERIFIER", remaining_from_naive
            )["action"]
            if rep_action is not None and rep_action in legal and guard.verify(state, rep_action)["passed"]:
                diag_repair_a3_pass += 1
            else:
                diag_repair_violations += 1

        # Evaluate full VerifierSpecialist + ConstraintGuard + Diagnostic Repair (Attempt 1 -> 2 -> 3)
        s1_action = specialist.predict(state, legal)["action"]
        v1 = guard.verify(state, s1_action)
        if s1_action not in legal:
            spec_violations += 1

        passed_now = bool(v1["passed"])
        final_action = s1_action
        if passed_now:
            spec_a1_pass += 1
            spec_a2_pass += 1
            spec_a3_pass += 1
            if s1_action == target:
                spec_a1_exact += 1
        else:
            remaining = [a for a in legal if a != s1_action]
            s2_action = specialist.repair_predict(
                state, s1_action, v1.get("code") or "ERR_VERIFIER", remaining
            )["action"]
            if s2_action is not None:
                v2 = guard.verify(state, s2_action)
                if v2["passed"]:
                    spec_a2_pass += 1
                    spec_a3_pass += 1
                    final_action = s2_action
                else:
                    rem2 = [a for a in remaining if a != s2_action]
                    s3_action = specialist.repair_predict(
                        state, s2_action, v2.get("code") or "ERR_VERIFIER", rem2
                    )["action"]
                    if s3_action is not None:
                        v3 = guard.verify(state, s3_action)
                        if v3["passed"]:
                            spec_a3_pass += 1
                            final_action = s3_action
                        else:
                            spec_violations += 1
                    else:
                        spec_violations += 1
            else:
                spec_violations += 1

        if final_action == target:
            spec_a3_exact += 1

    total = len(final_cases)
    return {
        "final_count": total,
        "naive_attempt1_pass_rate": naive_a1_pass / total,
        "naive_attempt3_pass_rate": naive_a3_pass / total,
        "naive_attempt1_exact_rate": naive_a1_exact / total,
        "naive_attempt3_exact_rate": naive_a3_exact / total,
        "naive_violations": naive_violations,
        "specialist_attempt1_pass_rate": spec_a1_pass / total,
        "specialist_attempt2_pass_rate": spec_a2_pass / total,
        "specialist_attempt3_pass_rate": spec_a3_pass / total,
        "specialist_attempt1_exact_rate": spec_a1_exact / total,
        "specialist_attempt3_exact_rate": spec_a3_exact / total,
        "specialist_violations": spec_violations,
        "diagnostic_rescue_attempt1_pass_rate": diag_repair_a1_pass / total,
        "diagnostic_rescue_attempt3_pass_rate": diag_repair_a3_pass / total,
        "diagnostic_rescue_lift": (diag_repair_a3_pass - diag_repair_a1_pass) / total,
        "diagnostic_rescue_violations": diag_repair_violations,
    }
