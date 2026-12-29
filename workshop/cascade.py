"""Self-shrinking 3-tier auto-cascade router and deterministic declarative constraint guard."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import time
from typing import TYPE_CHECKING, Any, Callable

from decision_workshop.tree import fit as fit_decision_tree
from decision_workshop.tree import predict_counts as predict_tree_counts
from workshop.counterfactual import (
    CounterfactualDatasetBuilder,
    CounterfactualRecord,
)

if TYPE_CHECKING:
    from workshop.verifier_train import VerifierRewardTrainer, VerifierSpecialist


_VALID_OPS = ("<=", "<", ">=", ">", "==", "!=", "in")


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _eval_clause(state: dict[str, Any], clause: dict[str, Any]) -> bool:
    field_name = clause["field"]
    op = clause["op"]
    target = clause["value"]
    if field_name not in state or state[field_name] is None:
        return False
    val = state[field_name]
    if op == "<=":
        return val <= target
    if op == "<":
        return val < target
    if op == ">=":
        return val >= target
    if op == ">":
        return val > target
    if op == "==":
        return val == target
    if op == "!=":
        return val != target
    if op == "in":
        return val in target
    raise ValueError(f"unsupported declarative operator: {op!r}")


@dataclass
class GuardVerdict:
    """Structured deterministic constraint verification outcome."""

    passed: bool
    code: str | None = None
    message: str | None = None
    repair_hint: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeclarativeRule:
    """JSON-serializable deterministic pre-scoring mask / invariant rule."""

    name: str
    forbid_actions: list[str]
    all_of: list[dict[str, Any]] = field(default_factory=list)
    any_of: list[dict[str, Any]] = field(default_factory=list)
    code: str | None = None
    message: str | None = None

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("DeclarativeRule.name must be a non-empty string")
        if not self.forbid_actions:
            raise ValueError(f"DeclarativeRule {self.name!r} must specify forbid_actions")
        if not self.all_of and not self.any_of:
            raise ValueError(f"DeclarativeRule {self.name!r} must have at least one all_of or any_of clause")
        for clause in list(self.all_of) + list(self.any_of):
            if not isinstance(clause, dict):
                raise ValueError(f"DeclarativeRule {self.name!r} clause must be a dict")
            if "field" not in clause or "op" not in clause or "value" not in clause:
                raise ValueError(f"DeclarativeRule {self.name!r} clause missing field/op/value")
            if clause["op"] not in _VALID_OPS:
                raise ValueError(f"DeclarativeRule {self.name!r} invalid op {clause['op']!r}")
            if clause["op"] == "in" and not isinstance(clause["value"], (list, tuple, set)):
                raise ValueError(f"DeclarativeRule {self.name!r} 'in' clause requires a list value")

    def matches(self, state: dict[str, Any]) -> bool:
        if self.all_of and not all(_eval_clause(state, c) for c in self.all_of):
            return False
        if self.any_of and not any(_eval_clause(state, c) for c in self.any_of):
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "forbid_actions": list(self.forbid_actions),
            "all_of": [
                {
                    "field": c["field"],
                    "op": c["op"],
                    "value": list(c["value"]) if c["op"] == "in" else c["value"],
                }
                for c in self.all_of
            ],
            "any_of": [
                {
                    "field": c["field"],
                    "op": c["op"],
                    "value": list(c["value"]) if c["op"] == "in" else c["value"],
                }
                for c in self.any_of
            ],
            "code": self.code,
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DeclarativeRule":
        return cls(
            name=payload["name"],
            forbid_actions=list(payload["forbid_actions"]),
            all_of=list(payload.get("all_of", [])),
            any_of=list(payload.get("any_of", [])),
            code=payload.get("code"),
            message=payload.get("message"),
        )


class ConstraintGuard:
    """Pre-scoring declarative action admissibility mask + post-output deterministic verifier."""

    def __init__(
        self,
        rules: list[DeclarativeRule] | None = None,
        *,
        post_verifier: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
        post_invariants: list[DeclarativeRule] | None = None,
    ) -> None:
        self.rules: list[DeclarativeRule] = list(rules or [])
        self.post_invariants: list[DeclarativeRule] = list(post_invariants or [])
        self.post_verifier = post_verifier

    def admissibility_mask(self, state: dict[str, Any], candidates: list[str]) -> dict[str, Any]:
        forbidden: set[str] = set()
        triggered: list[str] = []
        for rule in self.rules:
            if rule.matches(state):
                forbidden.update(rule.forbid_actions)
                triggered.append(rule.name)
        legal = [action for action in candidates if action not in forbidden]
        masked = [action for action in candidates if action in forbidden]
        return {
            "legal": legal,
            "masked": masked,
            "triggered_rules": triggered,
            "abstain": len(legal) == 0,
            "status": "abstain_no_legal_action" if len(legal) == 0 else "ok",
        }

    def mask_legal_actions(self, state: dict[str, Any], candidates: list[str]) -> list[str]:
        return self.admissibility_mask(state, candidates)["legal"]

    def legal_actions(self, state: dict[str, Any], candidates: list[str]) -> list[str]:
        return self.admissibility_mask(state, candidates)["legal"]

    def verify(self, state: dict[str, Any], action: str | None) -> dict[str, Any]:
        if not action or action == "abstain_no_legal_action":
            return GuardVerdict(
                passed=False,
                code="ERR_NO_LEGAL_ACTION",
                message="No guard-admissible action available",
                repair_hint=None,
            ).to_dict()

        for rule in self.rules:
            if action in rule.forbid_actions and rule.matches(state):
                return GuardVerdict(
                    passed=False,
                    code=rule.code or f"ERR_RULE_{rule.name.upper()}",
                    message=rule.message or f"Action {action!r} violates pre-mask rule {rule.name!r}",
                    repair_hint={"avoid_action": action, "rule": rule.name},
                ).to_dict()

        for inv in self.post_invariants:
            if action in inv.forbid_actions and inv.matches(state):
                return GuardVerdict(
                    passed=False,
                    code=inv.code or f"ERR_INVARIANT_{inv.name.upper()}",
                    message=inv.message or f"Action {action!r} violates post-invariant {inv.name!r}",
                    repair_hint={"avoid_action": action, "rule": inv.name},
                ).to_dict()

        if self.post_verifier is not None:
            raw = self.post_verifier(state, action)
            return GuardVerdict(
                passed=bool(raw.get("passed", False)),
                code=raw.get("code"),
                message=raw.get("message"),
                repair_hint=raw.get("repair_hint"),
            ).to_dict()

        return GuardVerdict(passed=True).to_dict()

    def to_dict(self) -> dict[str, Any]:
        return {
            "rules": [r.to_dict() for r in self.rules],
            "post_invariants": [r.to_dict() for r in self.post_invariants],
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        post_verifier: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    ) -> "ConstraintGuard":
        return cls(
            rules=[DeclarativeRule.from_dict(r) for r in payload.get("rules", [])],
            post_invariants=[DeclarativeRule.from_dict(r) for r in payload.get("post_invariants", [])],
            post_verifier=post_verifier,
        )


InvariantGuard = ConstraintGuard


def _infer_features(states: list[dict[str, Any]]) -> dict[str, str]:
    if not states:
        return {}
    common = set(states[0].keys())
    for st in states[1:]:
        common &= set(st.keys())
    features: dict[str, str] = {}
    for name in sorted(common):
        vals = [st[name] for st in states]
        if all(isinstance(v, bool) for v in vals):
            features[name] = "boolean"
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            features[name] = "number"
        elif all(isinstance(v, str) for v in vals):
            features[name] = "category"
    return features


def _bucket_key(
    state: dict[str, Any],
    features: dict[str, str],
    quant_steps: dict[str, float],
) -> str:
    parts: list[str] = []
    for name in sorted(features):
        kind = features[name]
        val = state.get(name)
        if kind == "number":
            step = quant_steps.get(name, 0.25)
            q = int(math.floor(float(val) / step + 0.5)) if step > 0 else int(math.floor(float(val) + 0.5))
            parts.append(f"{name}={q}")
        elif kind == "boolean":
            parts.append(f"{name}={1 if val else 0}")
        elif kind == "category":
            parts.append(f"{name}={val}")
    return "|".join(parts)


class Tier0LookupTree:
    """Fast exact/quantized bucket lookup + regularized Gini tree with legal-action masking."""

    def __init__(
        self,
        *,
        features: dict[str, str],
        labels: list[str],
        tree: dict[str, Any] | None = None,
        buckets: dict[str, dict[str, int]] | None = None,
        seen_categories: dict[str, list[str]] | None = None,
        quant_steps: dict[str, float] | None = None,
        min_support: int = 3,
        min_bucket_support: int = 2,
        min_bucket_purity: float = 0.85,
        min_margin: float = 0.25,
        max_entropy: float = 0.55,
        max_depth: int = 5,
        min_leaf: int = 2,
    ) -> None:
        self.features = dict(features)
        self.labels = list(labels)
        self.tree = tree
        self.buckets = {k: dict(v) for k, v in (buckets or {}).items()}
        self.seen_categories = {k: list(v) for k, v in (seen_categories or {}).items()}
        self.quant_steps = dict(quant_steps or {k: 0.25 for k, kind in self.features.items() if kind == "number"})
        self.min_support = int(min_support)
        self.min_bucket_support = int(min_bucket_support)
        self.min_bucket_purity = float(min_bucket_purity)
        self.min_margin = float(min_margin)
        self.max_entropy = float(max_entropy)
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_leaf)

    def fit(self, rows: list[dict[str, Any]]) -> "Tier0LookupTree":
        if not rows:
            self.tree = None
            self.buckets = {}
            return self
        if not self.features:
            self.features = _infer_features([r["state"] for r in rows])
            self.quant_steps = {k: 0.25 for k, kind in self.features.items() if kind == "number"}

        structured = {k: kind for k, kind in self.features.items() if kind != "text"}
        tree_rows = [{"state": r["state"], "target": r["target"]} for r in rows]
        self.tree = fit_decision_tree(
            structured,
            tree_rows,
            self.labels,
            max_depth=self.max_depth,
            min_leaf=self.min_leaf,
            balanced_ties=True,
        )

        seen: dict[str, set[str]] = {k: set() for k, kind in structured.items() if kind == "category"}
        bucket_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for r in tree_rows:
            st = r["state"]
            for cat_feat in seen:
                seen[cat_feat].add(str(st[cat_feat]))
            key = _bucket_key(st, structured, self.quant_steps)
            bucket_counts[key][r["target"]] += 1

        self.seen_categories = {k: sorted(vals) for k, vals in seen.items()}
        self.buckets = {}
        for key, counts in bucket_counts.items():
            total = sum(counts.values())
            if total >= self.min_bucket_support:
                top_count = max(counts.values())
                if (top_count / total) >= self.min_bucket_purity:
                    self.buckets[key] = {lbl: counts[lbl] for lbl in self.labels if counts[lbl] > 0}
        return self

    def _evaluate_counts(
        self,
        raw_counts: dict[str, int],
        legal_actions: list[str],
        *,
        source: str,
        required_support: int,
    ) -> dict[str, Any]:
        legal_counts = {a: int(raw_counts.get(a, 0)) for a in legal_actions}
        support = sum(legal_counts.values())
        if support == 0:
            return {
                "abstained": True,
                "reason": "zero_legal_support",
                "action": None,
                "confidence": 0.0,
                "margin": 0.0,
                "entropy": 1.0,
                "support": 0,
                "source": source,
                "probs": {a: 0.0 for a in legal_actions},
            }

        probs = {a: legal_counts[a] / support for a in legal_actions}
        ranked = sorted(legal_actions, key=lambda a: (-probs[a], legal_actions.index(a)))
        p1 = probs[ranked[0]]
        p2 = probs[ranked[1]] if len(ranked) > 1 else 0.0
        margin = max(0.0, p1 - p2)

        if len(legal_actions) <= 1:
            norm_entropy = 0.0
        else:
            raw_h = -sum(p * math.log(p) for p in probs.values() if p > 0.0)
            norm_entropy = raw_h / math.log(len(legal_actions))

        reasons: list[str] = []
        if support < required_support:
            reasons.append("insufficient_support")
        if margin < self.min_margin:
            reasons.append("low_margin")
        if norm_entropy > self.max_entropy:
            reasons.append("high_entropy")

        return {
            "abstained": bool(reasons),
            "reason": ",".join(reasons) if reasons else None,
            "action": None if reasons else ranked[0],
            "preferred": ranked[0],
            "confidence": p1,
            "margin": margin,
            "entropy": norm_entropy,
            "support": support,
            "source": source,
            "probs": probs,
        }

    def predict(self, state: dict[str, Any], legal_actions: list[str]) -> dict[str, Any]:
        if not legal_actions:
            return {
                "abstained": True,
                "reason": "no_legal_actions",
                "action": None,
                "confidence": 0.0,
                "margin": 0.0,
                "entropy": 1.0,
                "support": 0,
                "source": "none",
                "probs": {},
            }
        if self.tree is None:
            return {
                "abstained": True,
                "reason": "tier0_untrained",
                "action": None,
                "confidence": 0.0,
                "margin": 0.0,
                "entropy": 1.0,
                "support": 0,
                "source": "none",
                "probs": {a: 0.0 for a in legal_actions},
            }

        unseen = [
            feat for feat, allowed in self.seen_categories.items()
            if str(state.get(feat)) not in allowed
        ]
        if unseen:
            return {
                "abstained": True,
                "reason": "unseen_category",
                "unseen_features": unseen,
                "action": None,
                "confidence": 0.0,
                "margin": 0.0,
                "entropy": 1.0,
                "support": 0,
                "source": "category_guard",
                "probs": {a: 0.0 for a in legal_actions},
            }

        key = _bucket_key(state, self.features, self.quant_steps)
        if key in self.buckets:
            bucket_res = self._evaluate_counts(
                self.buckets[key],
                legal_actions,
                source="bucket",
                required_support=self.min_bucket_support,
            )
            if not bucket_res["abstained"]:
                return bucket_res

        leaf_counts = predict_tree_counts(self.tree, state)
        return self._evaluate_counts(
            leaf_counts,
            legal_actions,
            source="tree",
            required_support=self.min_support,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": dict(self.features),
            "labels": list(self.labels),
            "tree": self.tree,
            "buckets": {k: dict(v) for k, v in self.buckets.items()},
            "seen_categories": {k: list(v) for k, v in self.seen_categories.items()},
            "quant_steps": dict(self.quant_steps),
            "min_support": self.min_support,
            "min_bucket_support": self.min_bucket_support,
            "min_bucket_purity": self.min_bucket_purity,
            "min_margin": self.min_margin,
            "max_entropy": self.max_entropy,
            "max_depth": self.max_depth,
            "min_leaf": self.min_leaf,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Tier0LookupTree":
        return cls(
            features=dict(payload["features"]),
            labels=list(payload["labels"]),
            tree=payload.get("tree"),
            buckets=payload.get("buckets"),
            seen_categories=payload.get("seen_categories"),
            quant_steps=payload.get("quant_steps"),
            min_support=payload.get("min_support", 3),
            min_bucket_support=payload.get("min_bucket_support", 2),
            min_bucket_purity=payload.get("min_bucket_purity", 0.85),
            min_margin=payload.get("min_margin", 0.25),
            max_entropy=payload.get("max_entropy", 0.55),
            max_depth=payload.get("max_depth", 5),
            min_leaf=payload.get("min_leaf", 2),
        )


class Tier1LocalSpecialist:
    """Wraps VerifierSpecialist with confidence gating and 1 bounded diagnostic repair."""

    def __init__(
        self,
        specialist: VerifierSpecialist | None = None,
        *,
        min_confidence: float = 0.55,
    ) -> None:
        self.specialist = specialist
        self.min_confidence = float(min_confidence)

    def decide(
        self,
        state: dict[str, Any],
        legal_actions: list[str],
        guard: ConstraintGuard,
    ) -> dict[str, Any]:
        if self.specialist is None or not legal_actions:
            return {
                "abstained": True,
                "reason": "tier1_untrained" if self.specialist is None else "no_legal_actions",
                "action": None,
                "repaired": False,
                "attempt_count": 0,
                "confidence": 0.0,
                "margin": 0.0,
            }

        pred = self.specialist.predict(state, legal_actions)
        action = pred["action"]
        conf = float(pred["confidence"])
        margin = float(pred["margin"])

        ver1 = guard.verify(state, action)
        if ver1["passed"]:
            if conf < self.min_confidence:
                return {
                    "abstained": True,
                    "reason": "low_confidence",
                    "action": None,
                    "preferred": action,
                    "repaired": False,
                    "attempt_count": 1,
                    "confidence": conf,
                    "margin": margin,
                    "probs": pred["probs"],
                }
            return {
                "abstained": False,
                "reason": None,
                "action": action,
                "repaired": False,
                "attempt_count": 1,
                "confidence": conf,
                "margin": margin,
                "probs": pred["probs"],
            }

        # 1 bounded repair conditioned on (state, failed_action, violation_code)
        remaining = [a for a in legal_actions if a != action]
        if not remaining:
            return {
                "abstained": True,
                "reason": "no_remaining_legal_for_repair",
                "action": None,
                "failed_action": action,
                "violation_code": ver1.get("code"),
                "repaired": False,
                "attempt_count": 1,
                "confidence": conf,
                "margin": margin,
            }

        rep = self.specialist.repair_predict(
            state,
            action,
            ver1.get("code") or "ERR_VERIFIER",
            remaining,
        )
        rep_action = rep["action"]
        rep_conf = float(rep["confidence"])
        rep_margin = float(rep["margin"])
        ver2 = guard.verify(state, rep_action)

        if ver2["passed"] and rep_conf >= self.min_confidence * 0.85:
            return {
                "abstained": False,
                "reason": None,
                "action": rep_action,
                "repaired": True,
                "attempt_count": 2,
                "confidence": rep_conf,
                "margin": rep_margin,
                "failed_action": action,
                "violation_code": ver1.get("code"),
                "probs": rep["probs"],
            }

        return {
            "abstained": True,
            "reason": "repair_failed_or_low_confidence" if ver2["passed"] else "repair_failed_verification",
            "action": None,
            "repaired": False,
            "attempt_count": 2,
            "confidence": rep_conf,
            "margin": rep_margin,
            "failed_action": action,
            "violation_code": ver1.get("code"),
            "repair_violation_code": ver2.get("code"),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_confidence": self.min_confidence,
            "specialist": self.specialist.to_dict() if self.specialist is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Tier1LocalSpecialist":
        spec_payload = payload.get("specialist")
        if spec_payload is None:
            spec: Any = None
        elif isinstance(spec_payload, dict) and spec_payload.get("model_family") == "listwise_gbdt":
            from workshop.listwise_gbdt import MultiValidListwiseBoostedRanker

            spec = MultiValidListwiseBoostedRanker.from_dict(spec_payload)
        else:
            from workshop.verifier_train import VerifierSpecialist

            spec = VerifierSpecialist.from_dict(spec_payload)
        return cls(specialist=spec, min_confidence=payload.get("min_confidence", 0.55))


class Tier2TeacherOracle:
    """Exact oracle solver over guard-admissible actions + counterfactual trajectory logger."""

    def __init__(
        self,
        *,
        outcome_fn: Callable[[dict[str, Any], str], dict[str, Any] | float] | None = None,
    ) -> None:
        self.outcome_fn = outcome_fn
        self.trajectory_log: list[CounterfactualRecord] = []

    def solve(
        self,
        state: dict[str, Any],
        legal_actions: list[str],
        guard: ConstraintGuard,
        *,
        case_id: str = "online",
        group_id: str = "online",
        log_trajectory: bool = True,
    ) -> dict[str, Any]:
        if not legal_actions:
            return {
                "action": "abstain_no_legal_action",
                "confidence": 0.0,
                "margin": 0.0,
                "verified": True,
                "record": None,
            }

        if self.outcome_fn is not None:
            builder = CounterfactualDatasetBuilder(guard=guard, outcome_fn=self.outcome_fn)
            record = builder.evaluate_case(
                case_id=case_id,
                group_id=group_id,
                state=state,
                candidates=legal_actions,
                split="distill",
            )
            if log_trajectory:
                self.trajectory_log.append(record)
            best = record.best_action
            verified = guard.verify(state, best)["passed"] if best is not None else False
            rewards = sorted(
                (o.reward for o in record.candidate_outcomes.values()),
                reverse=True,
            )
            margin = (rewards[0] - rewards[1]) if len(rewards) > 1 else 1.0
            return {
                "action": best if best is not None else "abstain_no_legal_action",
                "confidence": 1.0 if verified else 0.5,
                "margin": max(0.0, float(margin)),
                "verified": verified,
                "record": record,
            }

        for action in legal_actions:
            ver = guard.verify(state, action)
            if ver["passed"]:
                return {
                    "action": action,
                    "confidence": 1.0,
                    "margin": 0.0,
                    "verified": True,
                    "record": None,
                }
        return {
            "action": legal_actions[0],
            "confidence": 0.0,
            "margin": 0.0,
            "verified": False,
            "record": None,
        }


class ThreeTierCascade:
    """Self-shrinking 3-tier auto-cascade: ConstraintGuard -> Tier 0 -> Tier 1 -> Tier 2."""

    FORMAT = "specialist-workshop/cascade-v1"

    def __init__(
        self,
        *,
        labels: list[str],
        guard: ConstraintGuard,
        tier0: Tier0LookupTree,
        tier1: Tier1LocalSpecialist,
        tier2: Tier2TeacherOracle | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.labels = list(labels)
        self.guard = guard
        self.tier0 = tier0
        self.tier1 = tier1
        self.tier2 = tier2 if tier2 is not None else Tier2TeacherOracle()
        self.metadata = dict(metadata or {})

    def preflight_audit(
        self,
        records: list[dict[str, Any]],
        *,
        config: dict[str, Any] | None = None,
        bare_pipeline: bool = False,
        bare_program: bool = False,
        predictions: list[dict[str, Any]] | None = None,
        raise_on_refusal: bool = True,
    ) -> dict[str, Any]:
        """Run CascadePreflightAuditor against records and this cascade's ConstraintGuard."""
        from workshop.preflight import CascadePreflightAuditor

        auditor = CascadePreflightAuditor()
        return auditor.audit(
            records,
            config=config,
            guard=self.guard,
            bare_pipeline=(bare_pipeline or bare_program),
            predictions=predictions,
            raise_on_refusal=raise_on_refusal,
        )

    def decide(
        self,
        state: dict[str, Any],
        candidates: list[str] | None = None,
        *,
        case_id: str = "online",
        group_id: str = "online",
        log_tier2: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        pool = list(candidates) if candidates is not None else list(self.labels)
        mask_info = self.guard.admissibility_mask(state, pool)
        legal = mask_info["legal"]
        masked = mask_info["masked"]

        if not legal:
            elapsed = (time.perf_counter() - started) * 1000.0
            return {
                "action": "abstain_no_legal_action",
                "tier_used": "guard",
                "repaired": False,
                "attempt_count": 0,
                "masked_actions": masked,
                "guard_verified": True,
                "confidence": 1.0,
                "margin": 1.0,
                "latency_ms": elapsed,
                "diagnostics": {
                    "reason": "abstain_no_legal_action",
                    "triggered_rules": mask_info["triggered_rules"],
                },
            }

        attempts = 0
        # Tier 0: Fast lookup + decision tree (< 0.1 ms, $0)
        t0 = self.tier0.predict(state, legal)
        if not t0["abstained"]:
            attempts += 1
            ver0 = self.guard.verify(state, t0["action"])
            if ver0["passed"]:
                elapsed = (time.perf_counter() - started) * 1000.0
                return {
                    "action": t0["action"],
                    "tier_used": "tier0",
                    "repaired": False,
                    "attempt_count": attempts,
                    "masked_actions": masked,
                    "guard_verified": True,
                    "confidence": float(t0["confidence"]),
                    "margin": float(t0["margin"]),
                    "latency_ms": elapsed,
                    "diagnostics": {
                        "tier0_source": t0["source"],
                        "tier0_support": t0["support"],
                        "tier0_entropy": t0["entropy"],
                        "triggered_rules": mask_info["triggered_rules"],
                    },
                }
            t0_fail_code = ver0.get("code")
        else:
            t0_fail_code = None

        # Tier 1: Local VerifierSpecialist + 1 bounded diagnostic repair
        t1 = self.tier1.decide(state, legal, self.guard)
        attempts += int(t1.get("attempt_count", 0))
        if not t1["abstained"]:
            elapsed = (time.perf_counter() - started) * 1000.0
            return {
                "action": t1["action"],
                "tier_used": "tier1",
                "repaired": bool(t1.get("repaired", False)),
                "attempt_count": attempts,
                "masked_actions": masked,
                "guard_verified": True,
                "confidence": float(t1["confidence"]),
                "margin": float(t1["margin"]),
                "latency_ms": elapsed,
                "diagnostics": {
                    "tier0_reason": t0.get("reason"),
                    "tier0_violation": t0_fail_code,
                    "failed_action": t1.get("failed_action"),
                    "violation_code": t1.get("violation_code"),
                    "triggered_rules": mask_info["triggered_rules"],
                },
            }

        # Tier 2: Teacher Oracle escalation
        t2 = self.tier2.solve(
            state,
            legal,
            self.guard,
            case_id=case_id,
            group_id=group_id,
            log_trajectory=log_tier2,
        )
        attempts += 1
        elapsed = (time.perf_counter() - started) * 1000.0
        return {
            "action": t2["action"],
            "tier_used": "tier2",
            "repaired": False,
            "attempt_count": attempts,
            "masked_actions": masked,
            "guard_verified": bool(t2["verified"]),
            "confidence": float(t2["confidence"]),
            "margin": float(t2["margin"]),
            "latency_ms": elapsed,
            "diagnostics": {
                "tier0_reason": t0.get("reason"),
                "tier1_reason": t1.get("reason"),
                "tier1_violation": t1.get("violation_code"),
                "triggered_rules": mask_info["triggered_rules"],
            },
        }

    def evaluate(
        self,
        cases: list[dict[str, Any]],
        *,
        candidates: list[str] | None = None,
    ) -> dict[str, Any]:
        total = len(cases)
        if total == 0:
            raise ValueError("eval_cases must be non-empty")
        tier_counts: Counter[str] = Counter()
        repaired_count = 0
        verified_count = 0
        violations = 0
        exact_matches = 0
        latencies: list[float] = []

        for idx, case in enumerate(cases):
            state = case.get("state") or case.get("input") or {}
            case_id = str(case.get("case_id") or case.get("id") or f"eval-{idx}")
            group_id = str(case.get("group_id") or case.get("group") or case.get("family") or case_id)
            row_cands = case.get("candidates") or candidates or self.labels
            res = self.decide(state, row_cands, case_id=case_id, group_id=group_id, log_tier2=False)
            tier_counts[res["tier_used"]] += 1
            if res["repaired"]:
                repaired_count += 1
            if res["guard_verified"]:
                verified_count += 1
            else:
                violations += 1
            if res["action"] != "abstain_no_legal_action":
                ver = self.guard.verify(state, res["action"])
                if not ver["passed"]:
                    violations += 1
            target = case.get("target")
            if target is None and isinstance(case.get("expected"), dict):
                target = case["expected"].get("action")
            if target is not None and res["action"] == target:
                exact_matches += 1
            latencies.append(res["latency_ms"])

        return {
            "total": total,
            "tier0_count": tier_counts["tier0"],
            "tier1_count": tier_counts["tier1"],
            "tier2_count": tier_counts["tier2"],
            "guard_abstain_count": tier_counts["guard"],
            "tier0_rate": tier_counts["tier0"] / total,
            "tier1_rate": tier_counts["tier1"] / total,
            "tier2_rate": tier_counts["tier2"] / total,
            "repaired_count": repaired_count,
            "verified_rate": verified_count / total,
            "violations": violations,
            "accuracy": exact_matches / total,
            "mean_latency_ms": sum(latencies) / total,
        }

    def run_distillation_rounds(
        self,
        round_train_batches: list[list[dict[str, Any]]],
        eval_cases: list[dict[str, Any]],
        *,
        trainer: VerifierRewardTrainer | None = None,
        candidates: list[str] | None = None,
        seed: int = 29,
    ) -> dict[str, Any]:
        """Execute Round 0 -> 1 -> 2 -> 3 distillation and verify monotonic Tier 2 shrinkage."""
        if not round_train_batches:
            raise ValueError("round_train_batches must be non-empty")
        if not eval_cases:
            raise ValueError("eval_cases must be non-empty")
        if self.tier2.outcome_fn is None:
            raise ValueError("Tier2TeacherOracle requires outcome_fn for distillation rounds")

        reward_trainer = trainer
        if reward_trainer is None:
            from workshop.verifier_train import VerifierRewardTrainer

            reward_trainer = VerifierRewardTrainer(
                model_type="mlp", hidden_dim=32, beta=2.5, epochs=260, seed=seed,
            )
        builder = CounterfactualDatasetBuilder(guard=self.guard, outcome_fn=self.tier2.outcome_fn)
        cumulative_records: list[CounterfactualRecord] = []
        cumulative_tier0_rows: list[dict[str, Any]] = []
        rounds_report: list[dict[str, Any]] = []

        if len(round_train_batches) >= 4:
            seed_batch = round_train_batches[0]
            round_batches = round_train_batches[1:]
            for idx, case in enumerate(seed_batch):
                state = case.get("state") or case.get("input") or {}
                case_id = str(case.get("case_id") or case.get("id") or f"r0-{idx}")
                group_id = str(case.get("group_id") or case.get("group") or case.get("family") or case_id)
                row_cands = case.get("candidates") or candidates or self.labels
                rec = builder.evaluate_case(
                    case_id=case_id,
                    group_id=group_id,
                    state=state,
                    candidates=list(row_cands),
                    split="round_0",
                )
                cumulative_records.append(rec)
                if rec.best_action is not None:
                    cumulative_tier0_rows.append({"state": state, "target": rec.best_action})
            if self.tier0.tree is None and cumulative_tier0_rows:
                self.tier0.fit(cumulative_tier0_rows)
            r0_eval = self.evaluate(eval_cases, candidates=candidates)
            rounds_report.append({"round": 0, "distilled_cases": len(seed_batch), **r0_eval})
        else:
            round_batches = list(round_train_batches)
            r0_eval = self.evaluate(eval_cases, candidates=candidates)
            rounds_report.append({"round": 0, "distilled_cases": 0, **r0_eval})

        for round_idx, batch in enumerate(round_batches, start=1):
            escalated_cases = 0
            for idx, case in enumerate(batch):
                state = case.get("state") or case.get("input") or {}
                case_id = str(case.get("case_id") or case.get("id") or f"r{round_idx}-{idx}")
                group_id = str(case.get("group_id") or case.get("group") or case.get("family") or case_id)
                row_cands = case.get("candidates") or candidates or self.labels
                decision = self.decide(state, list(row_cands), case_id=case_id, group_id=group_id, log_tier2=False)
                if decision["tier_used"] == "tier2":
                    escalated_cases += 1

                rec = builder.evaluate_case(
                    case_id=case_id,
                    group_id=group_id,
                    state=state,
                    candidates=list(row_cands),
                    split=f"round_{round_idx}",
                )
                cumulative_records.append(rec)
                if rec.best_action is not None:
                    cumulative_tier0_rows.append({"state": state, "target": rec.best_action})

            self.tier0.fit(cumulative_tier0_rows)
            specialist = reward_trainer.fit(cumulative_records, labels=self.labels)
            self.tier1.specialist = specialist

            eval_metrics = self.evaluate(eval_cases, candidates=candidates)
            rounds_report.append({
                "round": round_idx,
                "batch_size": len(batch),
                "escalated_in_batch": escalated_cases,
                "distilled_cases": len(cumulative_records),
                **eval_metrics,
            })

        rates = [r["tier2_rate"] for r in rounds_report]
        monotonic = all(rates[i] <= rates[i - 1] + 1e-9 for i in range(1, len(rates)))
        total_violations = sum(r["violations"] for r in rounds_report)
        return {
            "rounds": rounds_report,
            "round0_tier2_rate": rates[0],
            "final_tier2_rate": rates[-1],
            "monotonic_tier2_shrinkage": monotonic,
            "total_violations": total_violations,
        }

    def to_dict(self) -> dict[str, Any]:
        body = {
            "format": self.FORMAT,
            "labels": list(self.labels),
            "guard": self.guard.to_dict(),
            "tier0": self.tier0.to_dict(),
            "tier1": self.tier1.to_dict(),
            "metadata": dict(self.metadata),
        }
        return {**body, "sha256": _canonical_digest(body)}

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        post_verifier: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
        oracle_fn: Callable[[dict[str, Any], str], dict[str, Any] | float] | None = None,
    ) -> "ThreeTierCascade":
        if payload.get("format") != cls.FORMAT:
            raise ValueError(f"unsupported cascade format: {payload.get('format')!r}")
        body = {k: v for k, v in payload.items() if k != "sha256"}
        if payload.get("sha256") != _canonical_digest(body):
            raise ValueError("cascade SHA-256 digest mismatch")
        return cls(
            labels=list(payload["labels"]),
            guard=ConstraintGuard.from_dict(payload["guard"], post_verifier=post_verifier),
            tier0=Tier0LookupTree.from_dict(payload["tier0"]),
            tier1=Tier1LocalSpecialist.from_dict(payload["tier1"]),
            tier2=Tier2TeacherOracle(outcome_fn=oracle_fn),
            metadata=dict(payload.get("metadata", {})),
        )
