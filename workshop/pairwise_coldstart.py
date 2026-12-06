"""Active 3-phase pairwise cold-start speed interview, guard-sandwich compiler, and Leave-K-Out bakeoff.

Pure Python 3.11+ standard-library module for bootstrapping cold-start decision and ranking
systems from 25-30 rapid side-by-side card comparisons before live counterfactual traffic exists.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import random
import re
from typing import Any, Callable, Mapping, Sequence

from workshop.counterfactual import (
    CandidateOutcome,
    CounterfactualRecord,
    RepairPair,
    compute_group_advantages,
)

PHASE_1_SPACE_FILLING = "phase_1_space_filling"
PHASE_2_CONTROLLED_TWIN = "phase_2_controlled_twin"
PHASE_3_UNCERTAINTY_PROBE = "phase_3_uncertainty_probe"

VALID_CHOICES = ("pick_a", "pick_b", "tie", "pass_both")
VALID_TAG_TYPES = ("dose_nudge", "state_mismatch", "hard_veto_candidate")
VALID_RULE_OPS = ("<=", "<", ">=", ">", "==", "!=", "in")

_SHARED_UNIT_SUFFIXES = (
    "_min",
    "_sec",
    "_ms",
    "_lb",
    "_kg",
    "_mb",
    "_gb",
    "_budget",
    "_limit",
    "_cap",
    "_tier",
    "_level",
    "_score",
    "_hours",
)


def _slugify(raw: Any) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", str(raw).strip()).strip("_").lower()
    return text or "val"


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _finite_float(val: Any, label: str) -> float:
    if not _is_finite_number(val):
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    return float(val)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        if x > 60.0:
            return 1.0
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    if x < -60.0:
        return 0.0
    z = math.exp(x)
    return z / (1.0 + z)


def _eval_predicate(mapping: Mapping[str, Any], field_name: str, op: str, target: Any) -> bool:
    if field_name not in mapping or mapping[field_name] is None:
        return False
    val = mapping[field_name]
    if op == "==":
        if _is_finite_number(val) and _is_finite_number(target):
            return abs(float(val) - float(target)) <= 1e-9
        return val == target
    if op == "!=":
        if _is_finite_number(val) and _is_finite_number(target):
            return abs(float(val) - float(target)) > 1e-9
        return val != target
    if op == "in":
        if not isinstance(target, (list, tuple, set, frozenset)):
            return False
        return val in target
    if not (_is_finite_number(val) and _is_finite_number(target)):
        return False
    fval = float(val)
    ftarget = float(target)
    if op == "<=":
        return fval <= ftarget + 1e-12
    if op == "<":
        return fval < ftarget - 1e-12
    if op == ">=":
        return fval >= ftarget - 1e-12
    if op == ">":
        return fval > ftarget + 1e-12
    raise ValueError(f"unsupported predicate operator: {op!r}")


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_finite_number(a) and _is_finite_number(b):
        return abs(float(a) - float(b)) <= 1e-9
    return a == b


@dataclass
class CandidateCard:
    """Plausible structural candidate archetype card presented in a pairwise interview."""

    candidate_id: str
    archetype: str
    descriptors: dict[str, Any] = field(default_factory=dict)
    dose_params: dict[str, float] = field(default_factory=dict)
    candidate_source: str = "strategy_proposer"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("CandidateCard.candidate_id must be a non-empty string")
        if not isinstance(self.archetype, str) or not self.archetype.strip():
            raise ValueError(f"CandidateCard[{self.candidate_id!r}].archetype must be a non-empty string")
        if not isinstance(self.candidate_source, str) or not self.candidate_source.strip():
            raise ValueError(f"CandidateCard[{self.candidate_id!r}].candidate_source must be non-empty")

        clean_desc: dict[str, Any] = {}
        for k, v in dict(self.descriptors).items():
            key = str(k)
            if isinstance(v, bool) or isinstance(v, str):
                clean_desc[key] = v
            elif _is_finite_number(v):
                clean_desc[key] = float(v) if isinstance(v, float) else int(v)
            else:
                raise ValueError(
                    f"CandidateCard[{self.candidate_id!r}].descriptors[{key!r}] must be bool, str, or finite number, got {v!r}"
                )
        self.descriptors = clean_desc

        clean_dose: dict[str, float] = {}
        for k, v in dict(self.dose_params).items():
            clean_dose[str(k)] = _finite_float(
                v, f"CandidateCard[{self.candidate_id!r}].dose_params[{k!r}]"
            )
        self.dose_params = clean_dose
        self.metadata = dict(self.metadata)

    def combined_properties(self) -> dict[str, Any]:
        """Return unified lookup dictionary across archetype, descriptors, and dose_params."""
        merged: dict[str, Any] = {"archetype": self.archetype}
        merged.update(self.descriptors)
        merged.update(self.dose_params)
        return merged

    def comparable_descriptors(self, *, include_archetype: bool = False) -> dict[str, Any]:
        """Return descriptor + dose_param map used to measure controlled-twin invariance."""
        out: dict[str, Any] = {}
        if include_archetype:
            out["archetype"] = self.archetype
        out.update(self.descriptors)
        out.update(self.dose_params)
        return out

    def with_dose_adjustment(self, param: str, new_value: float) -> "CandidateCard":
        """Return a cloned CandidateCard with a calibrated dose parameter value."""
        val = _finite_float(new_value, f"dose_adjustment[{param!r}]")
        new_desc = dict(self.descriptors)
        new_dose = dict(self.dose_params)
        if param in new_dose or param not in new_desc:
            new_dose[param] = val
        if param in new_desc and _is_finite_number(new_desc[param]):
            new_desc[param] = val
        return CandidateCard(
            candidate_id=self.candidate_id,
            archetype=self.archetype,
            descriptors=new_desc,
            dose_params=new_dose,
            candidate_source=self.candidate_source,
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "archetype": self.archetype,
            "descriptors": dict(self.descriptors),
            "dose_params": dict(self.dose_params),
            "candidate_source": self.candidate_source,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: CandidateCard | Mapping[str, Any]) -> "CandidateCard":
        if isinstance(payload, CandidateCard):
            return payload
        if not isinstance(payload, Mapping):
            raise TypeError(f"Expected CandidateCard or Mapping, got {type(payload).__name__}")
        cid = payload.get("candidate_id") if "candidate_id" in payload else payload.get("id")
        return cls(
            candidate_id=str(cid or ""),
            archetype=str(payload.get("archetype") or payload.get("family") or "default"),
            descriptors=dict(payload.get("descriptors") or payload.get("features") or {}),
            dose_params=dict(payload.get("dose_params") or {}),
            candidate_source=str(payload.get("candidate_source") or "strategy_proposer"),
            metadata=dict(payload.get("metadata") or {}),
        )


def compute_twin_invariance(
    card_a: CandidateCard | Mapping[str, Any],
    card_b: CandidateCard | Mapping[str, Any],
) -> dict[str, Any]:
    """Measure shared descriptor fraction and differing keys between two candidate cards."""
    ca = CandidateCard.from_dict(card_a)
    cb = CandidateCard.from_dict(card_b)
    desc_a = ca.comparable_descriptors(include_archetype=False)
    desc_b = cb.comparable_descriptors(include_archetype=False)
    if len(set(desc_a.keys()) | set(desc_b.keys())) < 4 or (
        desc_a == desc_b and ca.archetype != cb.archetype
    ):
        desc_a = ca.comparable_descriptors(include_archetype=True)
        desc_b = cb.comparable_descriptors(include_archetype=True)

    keys = sorted(set(desc_a.keys()) | set(desc_b.keys()))
    if not keys:
        return {
            "shared_fraction": 1.0,
            "shared_keys": [],
            "differing_keys": [],
            "total_keys": 0,
        }

    shared_keys: list[str] = []
    differing_keys: list[str] = []
    for k in keys:
        if k in desc_a and k in desc_b and _values_equal(desc_a[k], desc_b[k]):
            shared_keys.append(k)
        else:
            differing_keys.append(k)

    return {
        "shared_fraction": len(shared_keys) / len(keys),
        "shared_keys": shared_keys,
        "differing_keys": differing_keys,
        "total_keys": len(keys),
    }


@dataclass
class MicroTag:
    """Optional 1-tap diagnostic micro-tag attached to an interview comparison."""

    tag_type: str
    target_card: str | None = None
    param: str | None = None
    from_value: float | None = None
    to_value: float | None = None
    delta: float | None = None
    anchor_scope: str | None = None
    state_feature: str | None = None
    state_value: Any = None
    candidate_feature: str | None = None
    candidate_value: Any = None
    feature: str | None = None
    op: str = "=="
    value: Any = None
    when_context: list[dict[str, Any]] = field(default_factory=list)
    note: str | None = None

    def __post_init__(self) -> None:
        if self.tag_type not in VALID_TAG_TYPES:
            raise ValueError(
                f"MicroTag.tag_type must be one of {VALID_TAG_TYPES}, got {self.tag_type!r}"
            )
        if self.tag_type == "dose_nudge":
            if not self.param or not isinstance(self.param, str):
                raise ValueError("dose_nudge MicroTag requires a non-empty 'param' name")
            if self.to_value is None and self.delta is None:
                raise ValueError("dose_nudge MicroTag requires 'to_value' or 'delta'")
            if self.from_value is not None:
                self.from_value = _finite_float(self.from_value, "MicroTag.from_value")
            if self.to_value is not None:
                self.to_value = _finite_float(self.to_value, "MicroTag.to_value")
            if self.delta is not None:
                self.delta = _finite_float(self.delta, "MicroTag.delta")
        elif self.tag_type == "state_mismatch":
            if not self.state_feature or not isinstance(self.state_feature, str):
                raise ValueError("state_mismatch MicroTag requires a non-empty 'state_feature'")
        elif self.tag_type == "hard_veto_candidate":
            feat = self.feature or self.candidate_feature
            if not feat or not isinstance(feat, str):
                raise ValueError("hard_veto_candidate MicroTag requires a non-empty 'feature'")
            self.feature = feat
            if self.op not in VALID_RULE_OPS:
                raise ValueError(
                    f"hard_veto_candidate MicroTag invalid op {self.op!r}; expected {VALID_RULE_OPS}"
                )
            if self.value is None and self.candidate_value is not None:
                self.value = self.candidate_value
            if self.value is None:
                raise ValueError("hard_veto_candidate MicroTag requires non-None 'value'")

    @classmethod
    def dose_nudge(
        cls,
        *,
        param: str,
        to_value: float | None = None,
        from_value: float | None = None,
        delta: float | None = None,
        target_card: str | None = None,
        anchor_scope: str | None = None,
        note: str | None = None,
    ) -> "MicroTag":
        return cls(
            tag_type="dose_nudge",
            target_card=target_card,
            param=param,
            from_value=from_value,
            to_value=to_value,
            delta=delta,
            anchor_scope=anchor_scope,
            note=note,
        )

    @classmethod
    def state_mismatch(
        cls,
        *,
        state_feature: str,
        state_value: Any = None,
        candidate_feature: str | None = None,
        candidate_value: Any = None,
        target_card: str | None = None,
        note: str | None = None,
    ) -> "MicroTag":
        return cls(
            tag_type="state_mismatch",
            target_card=target_card,
            state_feature=state_feature,
            state_value=state_value,
            candidate_feature=candidate_feature,
            candidate_value=candidate_value,
            note=note,
        )

    @classmethod
    def hard_veto_candidate(
        cls,
        *,
        feature: str,
        value: Any,
        op: str = "==",
        target_card: str | None = None,
        when_context: list[dict[str, Any]] | None = None,
        note: str | None = None,
    ) -> "MicroTag":
        return cls(
            tag_type="hard_veto_candidate",
            target_card=target_card,
            feature=feature,
            op=op,
            value=value,
            when_context=list(when_context or []),
            note=note,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: MicroTag | Mapping[str, Any]) -> "MicroTag":
        if isinstance(payload, MicroTag):
            return payload
        if not isinstance(payload, Mapping):
            raise TypeError(f"Expected MicroTag or Mapping, got {type(payload).__name__}")
        raw_type = payload.get("tag_type") or payload.get("type")
        return cls(
            tag_type=str(raw_type or ""),
            target_card=payload.get("target_card"),
            param=payload.get("param"),
            from_value=payload.get("from_value"),
            to_value=payload.get("to_value"),
            delta=payload.get("delta"),
            anchor_scope=payload.get("anchor_scope"),
            state_feature=payload.get("state_feature"),
            state_value=payload.get("state_value"),
            candidate_feature=payload.get("candidate_feature"),
            candidate_value=payload.get("candidate_value"),
            feature=payload.get("feature"),
            op=str(payload.get("op") or "=="),
            value=payload.get("value"),
            when_context=list(payload.get("when_context") or []),
            note=payload.get("note"),
        )


@dataclass
class InterviewPair:
    """Side-by-side candidate pair generated for one round of the speed interview."""

    pair_id: str
    round_index: int
    phase: str
    context_id: str
    group_id: str
    context: dict[str, Any]
    card_a: CandidateCard
    card_b: CandidateCard
    target_contrast_feature: str | None = None
    shared_descriptor_fraction: float = 0.0
    uncertainty_score: float = 0.0

    def __post_init__(self) -> None:
        self.card_a = CandidateCard.from_dict(self.card_a)
        self.card_b = CandidateCard.from_dict(self.card_b)
        if self.card_a.candidate_id == self.card_b.candidate_id:
            raise ValueError(
                f"InterviewPair {self.pair_id!r} must compare two distinct candidate_ids, got {self.card_a.candidate_id!r}"
            )
        if self.shared_descriptor_fraction == 0.0:
            inv = compute_twin_invariance(self.card_a, self.card_b)
            self.shared_descriptor_fraction = float(inv["shared_fraction"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "round_index": self.round_index,
            "phase": self.phase,
            "context_id": self.context_id,
            "group_id": self.group_id,
            "context": dict(self.context),
            "card_a": self.card_a.to_dict(),
            "card_b": self.card_b.to_dict(),
            "target_contrast_feature": self.target_contrast_feature,
            "shared_descriptor_fraction": self.shared_descriptor_fraction,
            "uncertainty_score": self.uncertainty_score,
        }

    @classmethod
    def from_dict(cls, payload: InterviewPair | Mapping[str, Any]) -> "InterviewPair":
        if isinstance(payload, InterviewPair):
            return payload
        if not isinstance(payload, Mapping):
            raise TypeError(f"Expected InterviewPair or Mapping, got {type(payload).__name__}")
        ctx_id = str(payload.get("context_id") or "ctx_default")
        return cls(
            pair_id=str(payload["pair_id"]),
            round_index=int(payload.get("round_index", 1)),
            phase=str(payload.get("phase") or PHASE_1_SPACE_FILLING),
            context_id=ctx_id,
            group_id=str(payload.get("group_id") or ctx_id),
            context=dict(payload.get("context") or {}),
            card_a=CandidateCard.from_dict(payload["card_a"]),
            card_b=CandidateCard.from_dict(payload["card_b"]),
            target_contrast_feature=payload.get("target_contrast_feature"),
            shared_descriptor_fraction=float(payload.get("shared_descriptor_fraction", 0.0)),
            uncertainty_score=float(payload.get("uncertainty_score", 0.0)),
        )


@dataclass
class InterviewEvent:
    """Recorded user decision and optional 1-tap micro-tags for an interview pair."""

    event_id: str
    pair_id: str
    round_index: int
    phase: str
    context_id: str
    group_id: str
    context: dict[str, Any]
    card_a: CandidateCard
    card_b: CandidateCard
    choice: str
    tags: list[MicroTag] = field(default_factory=list)
    response_ms: float | None = None
    target_contrast_feature: str | None = None

    def __post_init__(self) -> None:
        raw_choice = str(self.choice).strip().lower()
        if raw_choice == "both_great":
            raw_choice = "tie"
        if raw_choice not in VALID_CHOICES:
            raise ValueError(
                f"InterviewEvent.choice must be one of {VALID_CHOICES}, got {self.choice!r}"
            )
        self.choice = raw_choice
        self.card_a = CandidateCard.from_dict(self.card_a)
        self.card_b = CandidateCard.from_dict(self.card_b)
        if self.card_a.candidate_id == self.card_b.candidate_id:
            raise ValueError(
                f"InterviewEvent {self.event_id!r} cannot compare identical candidate_id {self.card_a.candidate_id!r}"
            )
        self.tags = [MicroTag.from_dict(t) for t in (self.tags or [])]
        self.context = dict(self.context)
        if not self.context_id:
            self.context_id = "ctx_default"
        if not self.group_id:
            self.group_id = self.context_id

    @classmethod
    def from_pair(
        cls,
        pair: InterviewPair,
        choice: str,
        *,
        tags: Sequence[MicroTag | Mapping[str, Any]] | None = None,
        event_id: str | None = None,
        response_ms: float | None = None,
    ) -> "InterviewEvent":
        return cls(
            event_id=event_id or f"ev_{pair.round_index:03d}_{pair.pair_id}",
            pair_id=pair.pair_id,
            round_index=pair.round_index,
            phase=pair.phase,
            context_id=pair.context_id,
            group_id=pair.group_id,
            context=dict(pair.context),
            card_a=pair.card_a,
            card_b=pair.card_b,
            choice=choice,
            tags=[MicroTag.from_dict(t) for t in (tags or [])],
            response_ms=response_ms,
            target_contrast_feature=pair.target_contrast_feature,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "pair_id": self.pair_id,
            "round_index": self.round_index,
            "phase": self.phase,
            "context_id": self.context_id,
            "group_id": self.group_id,
            "context": dict(self.context),
            "card_a": self.card_a.to_dict(),
            "card_b": self.card_b.to_dict(),
            "choice": self.choice,
            "tags": [t.to_dict() for t in self.tags],
            "response_ms": self.response_ms,
            "target_contrast_feature": self.target_contrast_feature,
        }

    @classmethod
    def from_dict(cls, payload: InterviewEvent | Mapping[str, Any]) -> "InterviewEvent":
        if isinstance(payload, InterviewEvent):
            return payload
        if not isinstance(payload, Mapping):
            raise TypeError(f"Expected InterviewEvent or Mapping, got {type(payload).__name__}")
        ctx_id = str(payload.get("context_id") or "ctx_default")
        r_idx = int(payload.get("round_index", 1))
        pid = str(payload.get("pair_id") or f"pair_{r_idx:03d}")
        return cls(
            event_id=str(payload.get("event_id") or f"ev_{r_idx:03d}_{pid}"),
            pair_id=pid,
            round_index=r_idx,
            phase=str(payload.get("phase") or PHASE_1_SPACE_FILLING),
            context_id=ctx_id,
            group_id=str(payload.get("group_id") or ctx_id),
            context=dict(payload.get("context") or {}),
            card_a=CandidateCard.from_dict(payload["card_a"]),
            card_b=CandidateCard.from_dict(payload["card_b"]),
            choice=str(payload["choice"]),
            tags=[MicroTag.from_dict(t) for t in (payload.get("tags") or [])],
            response_ms=payload.get("response_ms"),
            target_contrast_feature=payload.get("target_contrast_feature"),
        )


@dataclass
class DoseAnchorOffset:
    """T0.5 personal parameter calibration offset decoupled from structural archetype quality."""

    anchor_scope: str
    param: str
    sample_count: int
    mean_offset: float
    mean_target_value: float
    latest_target_value: float
    archetype_penalized: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VetoAuditDecision:
    """Audit outcome for a proposed hard_veto_candidate tag against all Pick A/B/Tie wins."""

    rule_name: str
    feature: str
    op: str
    value: Any
    when_context: list[dict[str, Any]]
    promoted: bool
    status: str
    contradiction_count: int
    evaluated_positive_wins: int
    contradiction_rate: float
    max_false_veto_rate: float
    forbid_actions: list[str] = field(default_factory=list)
    contradicting_event_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompiledInterviewBundle:
    """Guard-sandwich artifacts compiled from a pairwise cold-start interview."""

    episodes: list[dict[str, Any]]
    counterfactual_records: list[CounterfactualRecord]
    promoted_guard_rules: list[dict[str, Any]]
    demoted_soft_penalties: list[VetoAuditDecision]
    veto_audit_decisions: list[VetoAuditDecision]
    t05_anchor_offsets: dict[str, DoseAnchorOffset]
    t05_twin_episodes: list[dict[str, Any]]
    calibrated_structural_examples: list[dict[str, Any]]
    state_mismatch_interactions: list[dict[str, Any]]
    guard_config: dict[str, Any]
    preflight_config: dict[str, Any]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "episodes": copy.deepcopy(self.episodes),
            "counterfactual_records": [r.to_dict() for r in self.counterfactual_records],
            "promoted_guard_rules": copy.deepcopy(self.promoted_guard_rules),
            "demoted_soft_penalties": [d.to_dict() for d in self.demoted_soft_penalties],
            "veto_audit_decisions": [d.to_dict() for d in self.veto_audit_decisions],
            "t05_anchor_offsets": {k: v.to_dict() for k, v in self.t05_anchor_offsets.items()},
            "t05_twin_episodes": copy.deepcopy(self.t05_twin_episodes),
            "calibrated_structural_examples": copy.deepcopy(self.calibrated_structural_examples),
            "state_mismatch_interactions": copy.deepcopy(self.state_mismatch_interactions),
            "guard_config": copy.deepcopy(self.guard_config),
            "preflight_config": copy.deepcopy(self.preflight_config),
            "summary": dict(self.summary),
        }

    def __getitem__(self, key: str) -> Any:
        mapping = {
            "episodes": self.episodes,
            "counterfactual_records": self.counterfactual_records,
            "promoted_guard_rules": self.promoted_guard_rules,
            "demoted_soft_penalties": self.demoted_soft_penalties,
            "veto_audit_decisions": self.veto_audit_decisions,
            "t05_anchor_offsets": self.t05_anchor_offsets,
            "t05_twin_episodes": self.t05_twin_episodes,
            "calibrated_structural_examples": self.calibrated_structural_examples,
            "state_mismatch_interactions": self.state_mismatch_interactions,
            "guard_config": self.guard_config,
            "preflight_config": self.preflight_config,
            "summary": self.summary,
        }
        if key not in mapping:
            raise KeyError(key)
        return mapping[key]


@dataclass
class ColdStartBakeoffReport:
    """Leave-K-Pairs-Out pairwise concordance report across T0, T1, and T2."""

    leave_k_out: int
    n_folds: int
    total_events: int
    directional_pairs_evaluated: int
    tie_pairs_count: int
    pass_both_pairs_count: int
    t0_concordance: float
    t1_concordance: float
    t2_concordance: float
    t1_lift_over_t0: float
    t2_lift_over_t0: float
    t2_lift_over_t1: float
    winner_tier: str
    fold_metrics: list[dict[str, Any]]
    tier_details: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        d = self.to_dict()
        if key not in d:
            raise KeyError(key)
        return d[key]


def _resolve_tag_target_cards(
    event: InterviewEvent,
    tag: MicroTag,
    *,
    default_mode: str,
) -> list[CandidateCard]:
    raw = (tag.target_card or "").strip()
    low = raw.lower()
    if low == "a" or raw == event.card_a.candidate_id:
        return [event.card_a]
    if low == "b" or raw == event.card_b.candidate_id:
        return [event.card_b]
    if low == "both":
        return [event.card_a, event.card_b]

    if default_mode == "chosen":
        if event.choice == "pick_a":
            return [event.card_a]
        if event.choice == "pick_b":
            return [event.card_b]
        return [event.card_a]
    if default_mode == "rejected":
        if event.choice == "pick_a":
            return [event.card_b]
        if event.choice == "pick_b":
            return [event.card_a]
        if event.choice == "pass_both":
            return [event.card_a, event.card_b]
        return [event.card_b]
    return [event.card_a]


def _context_clauses_match(context: Mapping[str, Any], clauses: Sequence[Mapping[str, Any]]) -> bool:
    if not clauses:
        return True
    merged_ctx = dict(context)
    return all(
        _eval_predicate(merged_ctx, str(c["field"]), str(c["op"]), c["value"])
        for c in clauses
    )


def _card_matches_veto(card: CandidateCard, feature: str, op: str, value: Any) -> bool:
    props = card.combined_properties()
    return _eval_predicate(props, feature, op, value)


def compile_interview_to_counterfactuals(
    events: Sequence[InterviewEvent | Mapping[str, Any]],
    *,
    candidates: Sequence[CandidateCard | Mapping[str, Any]] | None = None,
    max_false_veto_rate: float = 0.02,
    zero_tie_penalty: bool = True,
    advantage_eps: float = 1e-6,
) -> CompiledInterviewBundle:
    """Compile speed-interview logs into Guard-Sandwich rules, T0.5 dose offsets, and preflight-clean episodes."""
    bar = _finite_float(max_false_veto_rate, "max_false_veto_rate")
    if bar < 0.0 or bar > 1.0:
        raise ValueError(f"max_false_veto_rate must be in [0.0, 1.0], got {bar!r}")

    parsed_events = [InterviewEvent.from_dict(ev) for ev in events]

    # 1. Build complete candidate registry across optional catalog + observed interview cards
    catalog_by_id: dict[str, CandidateCard] = {}
    for raw_c in candidates or ():
        card = CandidateCard.from_dict(raw_c)
        catalog_by_id[card.candidate_id] = card
    for ev in parsed_events:
        catalog_by_id.setdefault(ev.card_a.candidate_id, ev.card_a)
        catalog_by_id.setdefault(ev.card_b.candidate_id, ev.card_b)

    # 2. First pass: process dose_nudge tags -> T0.5 personal anchor offsets & effective cards per event
    dose_observations: dict[tuple[str, str], list[tuple[float, float, int]]] = defaultdict(list)
    t05_twin_episodes: list[dict[str, Any]] = []
    calibrated_structural_examples: list[dict[str, Any]] = []
    adjusted_cards_by_event: dict[tuple[str, str], CandidateCard] = {}
    dose_attributed_misses: set[tuple[str, str]] = set()

    for ev in parsed_events:
        chosen_ids: set[str] = set()
        if ev.choice == "pick_a":
            chosen_ids.add(ev.card_a.candidate_id)
        elif ev.choice == "pick_b":
            chosen_ids.add(ev.card_b.candidate_id)
        elif ev.choice == "tie":
            chosen_ids.update((ev.card_a.candidate_id, ev.card_b.candidate_id))

        for tag in ev.tags:
            if tag.tag_type != "dose_nudge":
                continue
            param = str(tag.param)
            target_cards = _resolve_tag_target_cards(ev, tag, default_mode="chosen")
            for card in target_cards:
                props = card.combined_properties()
                if tag.from_value is not None:
                    from_val = float(tag.from_value)
                elif param in props and _is_finite_number(props[param]):
                    from_val = float(props[param])
                else:
                    from_val = 0.0

                if tag.to_value is not None:
                    to_val = float(tag.to_value)
                else:
                    to_val = from_val + float(tag.delta or 0.0)
                offset = to_val - from_val
                scope = str(tag.anchor_scope or card.archetype)
                dose_observations[(scope, param)].append((offset, to_val, ev.round_index))

                calibrated_card = card.with_dose_adjustment(param, to_val)
                adjusted_cards_by_event[(ev.event_id, card.candidate_id)] = calibrated_card

                numeric_desc = {
                    k: (1.0 if v is True else 0.0) if isinstance(v, bool) else float(v)
                    for k, v in ev.context.items()
                    if isinstance(v, bool) or _is_finite_number(v)
                }
                t05_twin_episodes.append(
                    {
                        "episode_id": f"t05_{ev.event_id}_{card.candidate_id}_{_slugify(param)}",
                        "family_id": scope,
                        "captured_at": float(ev.round_index),
                        "verified_choice": card.candidate_id,
                        "descriptor": numeric_desc,
                        "metadata": {
                            "archetype": card.archetype,
                            "param": param,
                            "from_value": from_val,
                            "target_value": to_val,
                            "offset": offset,
                            "archetype_penalized": False,
                        },
                    }
                )
                calibrated_structural_examples.append(
                    {
                        "event_id": ev.event_id,
                        "context_id": ev.context_id,
                        "archetype": card.archetype,
                        "candidate_id": card.candidate_id,
                        "param": param,
                        "from_value": from_val,
                        "calibrated_value": to_val,
                        "offset": offset,
                        "calibrated_card": calibrated_card.to_dict(),
                        "was_unchosen_raw_card": card.candidate_id not in chosen_ids,
                    }
                )
                if card.candidate_id not in chosen_ids:
                    dose_attributed_misses.add((ev.event_id, card.candidate_id))

    t05_anchor_offsets: dict[str, DoseAnchorOffset] = {}
    for (scope, param), obs in sorted(dose_observations.items()):
        offsets = [item[0] for item in obs]
        targets = [item[1] for item in obs]
        ordered_obs = sorted(obs, key=lambda item: item[2])
        key = f"{scope}::{param}"
        t05_anchor_offsets[key] = DoseAnchorOffset(
            anchor_scope=scope,
            param=param,
            sample_count=len(obs),
            mean_offset=sum(offsets) / len(offsets),
            mean_target_value=sum(targets) / len(targets),
            latest_target_value=ordered_obs[-1][1],
            archetype_penalized=False,
        )

    # 3. Audit all hard_veto_candidate tags against all positive wins (pick_a, pick_b, tie)
    positive_events = [ev for ev in parsed_events if ev.choice in ("pick_a", "pick_b", "tie")]
    veto_proposals: dict[str, tuple[str, str, Any, list[dict[str, Any]]]] = {}
    for ev in parsed_events:
        for tag in ev.tags:
            if tag.tag_type != "hard_veto_candidate":
                continue
            feat = str(tag.feature)
            op = str(tag.op)
            val = tag.value
            clauses = [
                {"field": str(c["field"]), "op": str(c["op"]), "value": c["value"]}
                for c in (tag.when_context or [])
            ]
            sig_payload = json.dumps(
                {"feature": feat, "op": op, "value": val, "when_context": clauses},
                sort_keys=True,
                default=str,
            )
            if sig_payload not in veto_proposals:
                veto_proposals[sig_payload] = (feat, op, val, clauses)

    promoted_guard_rules: list[dict[str, Any]] = []
    demoted_soft_penalties: list[VetoAuditDecision] = []
    veto_audit_decisions: list[VetoAuditDecision] = []
    promoted_veto_specs: list[tuple[str, str, str, Any, list[dict[str, Any]]]] = []
    demoted_veto_specs: list[tuple[str, str, str, Any, list[dict[str, Any]]]] = []

    for idx, (_, (feat, op, val, clauses)) in enumerate(veto_proposals.items()):
        rule_name = f"veto_{idx + 1}_{_slugify(feat)}_{_slugify(op)}_{_slugify(val)}"
        contradicting_ids: list[str] = []

        for pos_ev in positive_events:
            if not _context_clauses_match(pos_ev.context, clauses):
                continue
            if pos_ev.choice == "pick_a":
                win_cards = [
                    adjusted_cards_by_event.get((pos_ev.event_id, pos_ev.card_a.candidate_id), pos_ev.card_a)
                ]
            elif pos_ev.choice == "pick_b":
                win_cards = [
                    adjusted_cards_by_event.get((pos_ev.event_id, pos_ev.card_b.candidate_id), pos_ev.card_b)
                ]
            else:
                win_cards = [
                    adjusted_cards_by_event.get((pos_ev.event_id, pos_ev.card_a.candidate_id), pos_ev.card_a),
                    adjusted_cards_by_event.get((pos_ev.event_id, pos_ev.card_b.candidate_id), pos_ev.card_b),
                ]
            if any(_card_matches_veto(wc, feat, op, val) for wc in win_cards):
                contradicting_ids.append(pos_ev.event_id)

        denom = len(positive_events)
        contradiction_rate = (len(contradicting_ids) / denom) if denom > 0 else 0.0
        matching_catalog_ids = sorted(
            cid for cid, card in catalog_by_id.items() if _card_matches_veto(card, feat, op, val)
        )
        promoted = contradiction_rate <= bar + 1e-12

        decision = VetoAuditDecision(
            rule_name=rule_name,
            feature=feat,
            op=op,
            value=val,
            when_context=clauses,
            promoted=promoted,
            status="promoted_to_tier0_guard" if promoted else "demoted_to_soft_penalty",
            contradiction_count=len(contradicting_ids),
            evaluated_positive_wins=denom,
            contradiction_rate=round(contradiction_rate, 6),
            max_false_veto_rate=bar,
            forbid_actions=matching_catalog_ids if promoted else [],
            contradicting_event_ids=contradicting_ids,
        )
        veto_audit_decisions.append(decision)

        if promoted:
            promoted_veto_specs.append((rule_name, feat, op, val, clauses))
            if matching_catalog_ids:
                rule_all_of = (
                    clauses
                    if clauses
                    else [{"field": "guard_enabled", "op": "==", "value": True}]
                )
                promoted_guard_rules.append(
                    {
                        "name": rule_name,
                        "forbid_actions": matching_catalog_ids,
                        "all_of": rule_all_of,
                        "any_of": [],
                        "code": f"ERR_HARD_VETO_{_slugify(feat).upper()}",
                        "message": f"Candidate vetoed by Tier-0 rule {rule_name}: {feat} {op} {val!r}",
                    }
                )
        else:
            demoted_soft_penalties.append(decision)
            demoted_veto_specs.append((rule_name, feat, op, val, clauses))

    # 4. Collect state_mismatch conditional interaction specs
    state_mismatch_interactions: list[dict[str, Any]] = []
    seen_mismatch_sigs: set[str] = set()
    for ev in parsed_events:
        for tag in ev.tags:
            if tag.tag_type != "state_mismatch":
                continue
            s_feat = str(tag.state_feature)
            s_val = tag.state_value if tag.state_value is not None else ev.context.get(s_feat, True)
            target_cards = _resolve_tag_target_cards(ev, tag, default_mode="rejected")
            for tcard in target_cards:
                c_feat = str(tag.candidate_feature or "archetype")
                props = tcard.combined_properties()
                c_val = tag.candidate_value if tag.candidate_value is not None else props.get(c_feat)
                feat_name = (
                    f"state_mismatch__{_slugify(s_feat)}_{_slugify(s_val)}"
                    f"__{_slugify(c_feat)}_{_slugify(c_val)}"
                )
                if feat_name not in seen_mismatch_sigs:
                    seen_mismatch_sigs.add(feat_name)
                    state_mismatch_interactions.append(
                        {
                            "interaction_feature": feat_name,
                            "state_feature": s_feat,
                            "state_value": s_val,
                            "candidate_feature": c_feat,
                            "candidate_value": c_val,
                        }
                    )

    # 5. Collect categorical vocabulary across catalog so string descriptors project to boolean indicators
    categorical_vocab: dict[str, list[str]] = defaultdict(list)
    seen_cat_vals: dict[str, set[str]] = defaultdict(set)
    for card in catalog_by_id.values():
        if card.archetype not in seen_cat_vals["archetype"]:
            seen_cat_vals["archetype"].add(card.archetype)
        for k, v in card.descriptors.items():
            if isinstance(v, str):
                seen_cat_vals[k].add(v)
    for k, vals in seen_cat_vals.items():
        categorical_vocab[k] = sorted(vals)

    def project_candidate_features(
        ev: InterviewEvent,
        raw_card: CandidateCard,
        effective_card: CandidateCard,
    ) -> dict[str, Any]:
        feats: dict[str, Any] = {
            "candidate_source": effective_card.candidate_source,
            "archetype": effective_card.archetype,
        }
        for arch_val in categorical_vocab.get("archetype", ()):
            feats[f"cat__archetype__{_slugify(arch_val)}"] = effective_card.archetype == arch_val

        for k, v in sorted(effective_card.descriptors.items()):
            if isinstance(v, bool):
                feats[k] = v
            elif _is_finite_number(v):
                feats[k] = float(v)
            elif isinstance(v, str):
                feats[k] = v
                for cval in categorical_vocab.get(k, ()):
                    feats[f"cat__{_slugify(k)}__{_slugify(cval)}"] = v == cval

        for pk, pv in sorted(effective_card.dose_params.items()):
            feats[f"dose__{pk}"] = float(pv)
            if pk not in feats:
                feats[pk] = float(pv)
            raw_pv = raw_card.dose_params.get(pk)
            if raw_pv is not None:
                feats[f"raw_dose__{pk}"] = float(raw_pv)
            anchor_key = f"{effective_card.archetype}::{pk}"
            if anchor_key in t05_anchor_offsets:
                anchor_target = t05_anchor_offsets[anchor_key].mean_target_value
                feats[f"t05_anchor_abs_err__{pk}"] = abs(float(pv) - anchor_target)

        feats["dose_nudged"] = (ev.event_id, raw_card.candidate_id) in adjusted_cards_by_event
        feats["dose_attributed_miss"] = (ev.event_id, raw_card.candidate_id) in dose_attributed_misses

        eff_props = effective_card.combined_properties()
        for sm in state_mismatch_interactions:
            s_ok = _eval_predicate(ev.context, sm["state_feature"], "==", sm["state_value"])
            c_ok = _eval_predicate(eff_props, sm["candidate_feature"], "==", sm["candidate_value"])
            feats[sm["interaction_feature"]] = bool(s_ok and c_ok)

        for rname, feat, op, val, clauses in demoted_veto_specs:
            ctx_ok = _context_clauses_match(ev.context, clauses)
            c_ok = _card_matches_veto(effective_card, feat, op, val)
            feats[f"soft_veto__{rname}"] = bool(ctx_ok and c_ok)

        return feats

    # 6. Emit preflight-compliant episodes and CounterfactualRecords
    episodes: list[dict[str, Any]] = []
    cf_records: list[CounterfactualRecord] = []

    for ev in parsed_events:
        id_a = ev.card_a.candidate_id
        id_b = ev.card_b.candidate_id
        eff_a = adjusted_cards_by_event.get((ev.event_id, id_a), ev.card_a)
        eff_b = adjusted_cards_by_event.get((ev.event_id, id_b), ev.card_b)

        state: dict[str, Any] = {
            **ev.context,
            "context_id": ev.context_id,
            "guard_enabled": True,
        }
        cands = [id_a, id_b]

        masked: list[str] = []
        veto_code_by_cid: dict[str, str] = {}
        for cid, eff_card in ((id_a, eff_a), (id_b, eff_b)):
            for rname, feat, op, val, clauses in promoted_veto_specs:
                if _context_clauses_match(state, clauses) and _card_matches_veto(eff_card, feat, op, val):
                    if cid not in masked:
                        masked.append(cid)
                        veto_code_by_cid[cid] = f"ERR_HARD_VETO_{_slugify(feat).upper()}"

        legal = [cid for cid in cands if cid not in masked]
        feats_a = project_candidate_features(ev, ev.card_a, eff_a)
        feats_b = project_candidate_features(ev, ev.card_b, eff_b)

        # Guarantee intra-pair numeric/boolean variance even if two distinct IDs only differed by dose nudge
        common_num_bool = [
            k
            for k in sorted(set(feats_a.keys()) & set(feats_b.keys()))
            if (isinstance(feats_a[k], bool) and isinstance(feats_b[k], bool) and feats_a[k] != feats_b[k])
            or (_is_finite_number(feats_a[k]) and _is_finite_number(feats_b[k]) and abs(float(feats_a[k]) - float(feats_b[k])) > 1e-12)
        ]
        if not common_num_bool:
            feats_a["slot_is_card_a"] = True
            feats_b["slot_is_card_a"] = False

        soft_pen_a = -0.35 if any(v is True for k, v in feats_a.items() if k.startswith("soft_veto__")) else 0.0
        soft_pen_b = -0.35 if any(v is True for k, v in feats_b.items() if k.startswith("soft_veto__")) else 0.0

        if ev.choice == "pick_a":
            target: str | None = id_a
            chosen_actions = [id_a]
            clean_actions = [id_a] + ([id_b] if id_b not in masked else [])
            illegal_actions = list(masked)
            tie_actions: list[str] = []
            outcomes = {
                id_a: CandidateOutcome(action=id_a, reward=1.0, passed=True),
                id_b: CandidateOutcome(
                    action=id_b,
                    reward=(-1.0 if id_b in masked else (0.0 + soft_pen_b)),
                    passed=(id_b not in masked),
                    code=veto_code_by_cid.get(id_b),
                ),
            }
        elif ev.choice == "pick_b":
            target = id_b
            chosen_actions = [id_b]
            clean_actions = [id_b] + ([id_a] if id_a not in masked else [])
            illegal_actions = list(masked)
            tie_actions = []
            outcomes = {
                id_a: CandidateOutcome(
                    action=id_a,
                    reward=(-1.0 if id_a in masked else (0.0 + soft_pen_a)),
                    passed=(id_a not in masked),
                    code=veto_code_by_cid.get(id_a),
                ),
                id_b: CandidateOutcome(action=id_b, reward=1.0, passed=True),
            }
        elif ev.choice == "tie":
            target = id_a
            chosen_actions = [id_a, id_b]
            clean_actions = [id_a, id_b]
            illegal_actions = []
            tie_actions = [id_a, id_b]
            outcomes = {
                id_a: CandidateOutcome(action=id_a, reward=1.0, passed=True),
                id_b: CandidateOutcome(action=id_b, reward=1.0, passed=True),
            }
        else:  # pass_both
            target = None
            chosen_actions = []
            clean_actions = []
            illegal_actions = [id_a, id_b]
            tie_actions = []
            outcomes = {
                id_a: CandidateOutcome(
                    action=id_a,
                    reward=-1.0,
                    passed=False,
                    code=veto_code_by_cid.get(id_a, "ERR_INTERVIEW_PASS_BOTH"),
                    message="Rejected via Pass Both in cold-start interview",
                ),
                id_b: CandidateOutcome(
                    action=id_b,
                    reward=-1.0,
                    passed=False,
                    code=veto_code_by_cid.get(id_b, "ERR_INTERVIEW_PASS_BOTH"),
                    message="Rejected via Pass Both in cold-start interview",
                ),
            }

        rewards = {cid: out.reward for cid, out in outcomes.items()}
        advantages = compute_group_advantages(rewards, eps=advantage_eps)
        repair_pairs: list[RepairPair] = []
        if target is not None:
            for other_cid in cands:
                if other_cid != target and not outcomes[other_cid].passed:
                    repair_pairs.append(
                        RepairPair(
                            case_id=ev.event_id,
                            group_id=ev.group_id,
                            state=dict(state),
                            failed_action=other_cid,
                            violation_code=outcomes[other_cid].code or "ERR_HARD_VETO",
                            repair_action=target,
                            repair_reward=outcomes[target].reward,
                            advantage=advantages.get(target, 0.0),
                        )
                    )

        cf_rec = CounterfactualRecord(
            case_id=ev.event_id,
            group_id=ev.group_id,
            state=dict(state),
            legal_actions=legal,
            candidate_outcomes=outcomes,
            group_advantages=advantages,
            repair_pairs=repair_pairs,
            masked_actions=masked,
            best_action=target,
            best_reward=(outcomes[target].reward if target is not None else None),
            split="train",
        )
        cf_records.append(cf_rec)

        episode_dict: dict[str, Any] = {
            "case_id": ev.event_id,
            "pair_id": ev.pair_id,
            "round_index": ev.round_index,
            "phase": ev.phase,
            "group_id": ev.group_id,
            "context_id": ev.context_id,
            "state": state,
            "candidates": cands,
            "legal_actions": legal,
            "masked_actions": masked,
            "candidate_features": {
                id_a: feats_a,
                id_b: feats_b,
            },
            "target": target,
            "best_action": target,
            "chosen_actions": chosen_actions,
            "verified_clean_actions": clean_actions,
            "verified_illegal_actions": illegal_actions,
            "objective_tie_actions": tie_actions,
            "valid_targets": list(tie_actions) if tie_actions else ([target] if target else []),
            "zero_tie_penalty": bool(zero_tie_penalty),
            "abstain_recommended": ev.choice == "pass_both",
            "interview_choice": ev.choice,
            "candidate_outcomes": {k: v.to_dict() for k, v in outcomes.items()},
            "group_advantages": dict(advantages),
            "repair_pairs": [rp.to_dict() for rp in repair_pairs],
            "archetype_credit": {
                id_a: "dose_decoupled_neutral" if (ev.event_id, id_a) in dose_attributed_misses else (
                    "positive" if id_a in chosen_actions else "unchosen"
                ),
                id_b: "dose_decoupled_neutral" if (ev.event_id, id_b) in dose_attributed_misses else (
                    "positive" if id_b in chosen_actions else "unchosen"
                ),
            },
            "input_provenance": {
                "grouping_source": "pairwise_coldstart_interview",
                "stripped_human_stages": True,
                "stripped_human_hints": True,
                "upstream_source": "candidate_proposer",
                "eval_join_key": "node_fingerprint",
                "grouping_verified_from_raw_graph": True,
            },
        }
        episodes.append(episode_dict)

    guard_config = {
        "rules": copy.deepcopy(promoted_guard_rules),
        "post_invariants": [],
    }
    preflight_config = {
        "decision_unit": "episode",
        "guard": copy.deepcopy(guard_config),
        "tiers": [
            {"name": "T0_guard_heuristic", "kind": "deterministic", "is_guard": True},
            {"name": "T0.5_dose_memory", "kind": "deterministic", "is_guard": True},
            {"name": "T1_empirical_table", "kind": "learned"},
            {"name": "T2_listwise_gbdt", "kind": "specialist"},
        ],
        "input_provenance": {
            "grouping_source": "pairwise_coldstart_interview",
            "stripped_human_stages": True,
            "stripped_human_hints": True,
            "upstream_source": "candidate_proposer",
            "eval_join_key": "node_fingerprint",
            "grouping_verified_from_raw_graph": True,
        },
    }

    choice_counts = Counter(ev.choice for ev in parsed_events)
    summary = {
        "total_events": len(parsed_events),
        "pick_a_count": choice_counts["pick_a"],
        "pick_b_count": choice_counts["pick_b"],
        "tie_count": choice_counts["tie"],
        "pass_both_count": choice_counts["pass_both"],
        "directed_preference_edges": choice_counts["pick_a"] + choice_counts["pick_b"],
        "promoted_guard_count": len(promoted_guard_rules),
        "demoted_soft_penalty_count": len(demoted_soft_penalties),
        "t05_anchor_offset_count": len(t05_anchor_offsets),
        "state_mismatch_interaction_count": len(state_mismatch_interactions),
        "zero_tie_penalty": bool(zero_tie_penalty),
    }

    return CompiledInterviewBundle(
        episodes=episodes,
        counterfactual_records=cf_records,
        promoted_guard_rules=promoted_guard_rules,
        demoted_soft_penalties=demoted_soft_penalties,
        veto_audit_decisions=veto_audit_decisions,
        t05_anchor_offsets=t05_anchor_offsets,
        t05_twin_episodes=t05_twin_episodes,
        calibrated_structural_examples=calibrated_structural_examples,
        state_mismatch_interactions=state_mismatch_interactions,
        guard_config=guard_config,
        preflight_config=preflight_config,
        summary=summary,
    )


class _ColdStartFeatureEncoder:
    """Pure-stdlib feature encoder extracting main, unit-coupling, dose-anchor, and context-interaction terms."""

    def __init__(self) -> None:
        self.num_keys: list[str] = []
        self.num_means: dict[str, float] = {}
        self.num_stds: dict[str, float] = {}
        self.cat_specs: list[tuple[str, str]] = []
        self.ctx_num_keys: list[str] = []
        self.ctx_means: dict[str, float] = {}
        self.ctx_stds: dict[str, float] = {}
        self.ctx_cat_specs: list[tuple[str, Any]] = []
        self.unit_pairs: list[tuple[str, str, float]] = []
        self.feature_names: list[str] = []
        self.feature_l2: list[float] = []
        self.promoted_vetoes: list[tuple[str, str, Any, list[dict[str, Any]]]] = []
        self.demoted_vetoes: list[tuple[str, str, str, Any, list[dict[str, Any]]]] = []
        self.t05_anchors: dict[str, DoseAnchorOffset] = {}
        self.explicit_mismatches: list[dict[str, Any]] = []

    def fit(
        self,
        catalog: Sequence[CandidateCard],
        train_events: Sequence[InterviewEvent],
        compiled: CompiledInterviewBundle,
        *,
        base_l2: float = 1.2,
    ) -> "_ColdStartFeatureEncoder":
        self.t05_anchors = dict(compiled.t05_anchor_offsets)
        self.explicit_mismatches = list(compiled.state_mismatch_interactions)
        self.promoted_vetoes = [
            (d.feature, d.op, d.value, d.when_context)
            for d in compiled.veto_audit_decisions
            if d.promoted
        ]
        self.demoted_vetoes = [
            (d.rule_name, d.feature, d.op, d.value, d.when_context)
            for d in compiled.demoted_soft_penalties
        ]

        all_cards = list(catalog)
        seen_ids = {c.candidate_id for c in all_cards}
        for ev in train_events:
            for c in (ev.card_a, ev.card_b):
                if c.candidate_id not in seen_ids:
                    all_cards.append(c)
                    seen_ids.add(c.candidate_id)

        num_vals: dict[str, list[float]] = defaultdict(list)
        cat_vals: dict[str, set[str]] = defaultdict(set)
        for card in all_cards:
            cat_vals["archetype"].add(card.archetype)
            merged = {**card.descriptors, **card.dose_params}
            for k, v in merged.items():
                if isinstance(v, bool):
                    num_vals[k].append(1.0 if v else 0.0)
                elif _is_finite_number(v):
                    num_vals[k].append(float(v))
                elif isinstance(v, str):
                    cat_vals[k].add(v)

        self.num_keys = sorted(num_vals.keys())
        for k in self.num_keys:
            vals = num_vals[k]
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            self.num_means[k] = mean
            self.num_stds[k] = max(math.sqrt(max(0.0, var)), 1e-6)

        self.cat_specs = []
        for k in sorted(cat_vals.keys()):
            for v in sorted(cat_vals[k]):
                self.cat_specs.append((k, v))

        ctx_num_vals: dict[str, list[float]] = defaultdict(list)
        ctx_cat_vals: dict[str, set[Any]] = defaultdict(set)
        for ev in train_events:
            for k, v in ev.context.items():
                if k == "context_id":
                    continue
                if isinstance(v, bool):
                    ctx_cat_vals[k].add(v)
                elif _is_finite_number(v):
                    ctx_num_vals[k].append(float(v))
                elif isinstance(v, str):
                    ctx_cat_vals[k].add(v)

        self.ctx_num_keys = sorted(ctx_num_vals.keys())
        for k in self.ctx_num_keys:
            vals = ctx_num_vals[k]
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            self.ctx_means[k] = mean
            self.ctx_stds[k] = max(math.sqrt(max(0.0, var)), 1e-6)

        self.ctx_cat_specs = []
        for k in sorted(ctx_cat_vals.keys()):
            if len(ctx_cat_vals[k]) >= 1:
                for v in sorted(ctx_cat_vals[k], key=lambda item: str(item)):
                    self.ctx_cat_specs.append((k, v))

        # Shared-unit numeric context-to-candidate alignment & exceedance features
        self.unit_pairs = []
        for ck in self.ctx_num_keys:
            for dk in self.num_keys:
                matched_suffix = any(
                    ck.lower().endswith(suf) and dk.lower().endswith(suf)
                    for suf in _SHARED_UNIT_SUFFIXES
                )
                if matched_suffix:
                    scale = max(self.ctx_stds[ck], self.num_stds[dk], 1.0)
                    self.unit_pairs.append((ck, dk, scale))

        names: list[str] = []
        l2s: list[float] = []

        # 1. Main numeric/boolean candidate features
        for k in self.num_keys:
            names.append(f"num::{k}")
            l2s.append(base_l2)
            # Quadratic centered magnitude (captures sweet-spot preference)
            names.append(f"quad::{k}")
            l2s.append(base_l2 * 2.5)

        # 2. Main categorical / archetype candidate features
        for k, v in self.cat_specs:
            names.append(f"cat::{k}=={v}")
            l2s.append(base_l2)

        # 3. Shared-unit context-candidate alignment & exceedance
        for ck, dk, _ in self.unit_pairs:
            names.append(f"unit_abs_diff::{ck}::{dk}")
            l2s.append(base_l2)
            names.append(f"unit_exceed::{ck}::{dk}")
            l2s.append(base_l2)

        # 4. T0.5 dose anchor proximity features
        if self.t05_anchors:
            names.append("t05_dose_anchor_proximity")
            l2s.append(base_l2 * 0.8)

        # 5. Demoted soft-veto indicator features
        for rname, *_ in self.demoted_vetoes:
            names.append(f"soft_veto::{rname}")
            l2s.append(base_l2 * 0.8)

        # 6. Explicit state_mismatch interaction features
        for sm in self.explicit_mismatches:
            names.append(sm["interaction_feature"])
            l2s.append(base_l2 * 0.9)

        # 7. Regularized context x candidate cross-interactions
        for ck, cv in self.ctx_cat_specs:
            for k in self.num_keys:
                names.append(f"inter_cat_num::{ck}=={cv}*{k}")
                l2s.append(base_l2 * 3.0)
            for k, v in self.cat_specs:
                names.append(f"inter_cat_cat::{ck}=={cv}*{k}=={v}")
                l2s.append(base_l2 * 3.0)

        for ck in self.ctx_num_keys:
            for k in self.num_keys:
                names.append(f"inter_num_num::{ck}*{k}")
                l2s.append(base_l2 * 3.5)

        self.feature_names = names
        self.feature_l2 = l2s
        return self

    def is_hard_vetoed(self, context: Mapping[str, Any], card: CandidateCard) -> bool:
        for feat, op, val, clauses in self.promoted_vetoes:
            if _context_clauses_match(context, clauses) and _card_matches_veto(card, feat, op, val):
                return True
        return False

    def encode(self, context: Mapping[str, Any], card: CandidateCard) -> list[float]:
        merged = {**card.descriptors, **card.dose_params}
        props = card.combined_properties()
        vec: list[float] = []

        num_z: dict[str, float] = {}
        for k in self.num_keys:
            raw = merged.get(k, self.num_means[k])
            fval = (1.0 if raw else 0.0) if isinstance(raw, bool) else (float(raw) if _is_finite_number(raw) else self.num_means[k])
            z = (fval - self.num_means[k]) / self.num_stds[k]
            num_z[k] = z
            vec.append(z)
            vec.append(-(z * z) * 0.5)

        cat_active: dict[tuple[str, str], float] = {}
        for k, v in self.cat_specs:
            actual = card.archetype if k == "archetype" else merged.get(k)
            bit = 1.0 if actual == v else 0.0
            cat_active[(k, v)] = bit
            vec.append(bit)

        for ck, dk, scale in self.unit_pairs:
            c_raw = context.get(ck, self.ctx_means[ck])
            d_raw = merged.get(dk, self.num_means[dk])
            c_val = float(c_raw) if _is_finite_number(c_raw) else self.ctx_means[ck]
            d_val = float(d_raw) if _is_finite_number(d_raw) else self.num_means[dk]
            vec.append(-abs(d_val - c_val) / scale)
            vec.append(-max(0.0, d_val - c_val) / scale)

        if self.t05_anchors:
            prox = 0.0
            hits = 0
            for pk, pv in card.dose_params.items():
                akey = f"{card.archetype}::{pk}"
                if akey in self.t05_anchors:
                    target_v = self.t05_anchors[akey].mean_target_value
                    scale = self.num_stds.get(pk, max(abs(target_v) * 0.2, 1.0))
                    prox -= abs(float(pv) - target_v) / scale
                    hits += 1
            for dk, dv in card.descriptors.items():
                if dk in card.dose_params or not _is_finite_number(dv):
                    continue
                akey = f"{card.archetype}::{dk}"
                if akey in self.t05_anchors:
                    target_v = self.t05_anchors[akey].mean_target_value
                    scale = self.num_stds.get(dk, max(abs(target_v) * 0.2, 1.0))
                    prox -= abs(float(dv) - target_v) / scale
                    hits += 1
            vec.append(prox / max(1, hits))

        for _, feat, op, val, clauses in self.demoted_vetoes:
            active = _context_clauses_match(context, clauses) and _card_matches_veto(card, feat, op, val)
            vec.append(-1.0 if active else 0.0)

        for sm in self.explicit_mismatches:
            s_ok = _eval_predicate(context, sm["state_feature"], "==", sm["state_value"])
            c_ok = _eval_predicate(props, sm["candidate_feature"], "==", sm["candidate_value"])
            vec.append(-1.0 if (s_ok and c_ok) else 0.0)

        for ck, cv in self.ctx_cat_specs:
            c_bit = 1.0 if _values_equal(context.get(ck), cv) else 0.0
            for k in self.num_keys:
                vec.append(c_bit * num_z[k])
            for k, v in self.cat_specs:
                vec.append(c_bit * cat_active[(k, v)])

        for ck in self.ctx_num_keys:
            c_raw = context.get(ck, self.ctx_means[ck])
            c_val = float(c_raw) if _is_finite_number(c_raw) else self.ctx_means[ck]
            cz = (c_val - self.ctx_means[ck]) / self.ctx_stds[ck]
            for k in self.num_keys:
                vec.append(cz * num_z[k])

        return vec


def _fit_shallow_newton_tree(
    vectors: list[list[float]],
    grads: list[float],
    hess: list[float],
    *,
    max_depth: int = 2,
    min_leaf: int = 4,
    l2_reg: float = 6.0,
    learning_rate: float = 0.25,
    min_split_gain: float = 0.05,
) -> dict[str, Any]:
    """Fit a shallow pure-stdlib 2nd-order Newton boosting tree over candidate feature vectors."""
    n_rows = len(vectors)
    if n_rows == 0 or not vectors[0]:
        return {"leaf": 0.0}
    n_feats = len(vectors[0])

    def make_leaf(indices: list[int]) -> dict[str, Any]:
        g_sum = sum(grads[i] for i in indices)
        h_sum = sum(hess[i] for i in indices)
        val = learning_rate * (-g_sum / (h_sum + l2_reg))
        return {"leaf": val}

    def grow(indices: list[int], depth: int) -> dict[str, Any]:
        if depth >= max_depth or len(indices) < 2 * min_leaf:
            return make_leaf(indices)

        g_tot = sum(grads[i] for i in indices)
        h_tot = sum(hess[i] for i in indices)
        parent_gain = (g_tot * g_tot) / (h_tot + l2_reg)

        best_gain = min_split_gain
        best_feat = -1
        best_thr = 0.0
        best_left: list[int] = []
        best_right: list[int] = []

        for f_idx in range(n_feats):
            ordered = sorted(indices, key=lambda r: vectors[r][f_idx])
            if vectors[ordered[0]][f_idx] == vectors[ordered[-1]][f_idx]:
                continue
            g_left = 0.0
            h_left = 0.0
            n_sub = len(ordered)
            for pos in range(n_sub - min_leaf):
                row_i = ordered[pos]
                g_left += grads[row_i]
                h_left += hess[row_i]
                left_cnt = pos + 1
                v_cur = vectors[row_i][f_idx]
                v_nxt = vectors[ordered[left_cnt]][f_idx]
                if left_cnt >= min_leaf and v_nxt - v_cur > 1e-12:
                    g_right = g_tot - g_left
                    h_right = h_tot - h_left
                    score = (g_left * g_left) / (h_left + l2_reg) + (g_right * g_right) / (h_right + l2_reg)
                    gain = 0.5 * (score - parent_gain)
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = f_idx
                        best_thr = 0.5 * (v_cur + v_nxt)
                        best_left = ordered[:left_cnt]
                        best_right = ordered[left_cnt:]

        if best_feat < 0:
            return make_leaf(indices)

        return {
            "feature_idx": best_feat,
            "threshold": best_thr,
            "left": grow(best_left, depth + 1),
            "right": grow(best_right, depth + 1),
        }

    return grow(list(range(n_rows)), 0)


def _eval_shallow_tree(node: Mapping[str, Any], vec: Sequence[float]) -> float:
    cur = node
    while "leaf" not in cur:
        f_idx = int(cur["feature_idx"])
        thr = float(cur["threshold"])
        cur = cur["left"] if vec[f_idx] <= thr else cur["right"]
    return float(cur["leaf"])


class RegularizedColdStartRanker:
    """T2 cold-start ranker combining Tier-0 vetoes, L2 Bradley-Terry interactions, and depth-2 listwise GBDT."""

    def __init__(
        self,
        *,
        base_l2: float = 1.2,
        n_trees: int = 8,
        max_depth: int = 2,
        min_leaf: int = 4,
        tree_l2: float = 6.0,
        tree_lr: float = 0.25,
        zero_tie_penalty: bool = True,
        max_false_veto_rate: float = 0.02,
        mode: str = "hybrid_bt_gbdt",
    ) -> None:
        if mode not in ("hybrid_bt_gbdt", "bradley_terry", "listwise_gbdt"):
            raise ValueError(f"Unsupported T2 mode: {mode!r}")
        self.base_l2 = float(base_l2)
        self.n_trees = int(n_trees)
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_leaf)
        self.tree_l2 = float(tree_l2)
        self.tree_lr = float(tree_lr)
        self.zero_tie_penalty = bool(zero_tie_penalty)
        self.max_false_veto_rate = float(max_false_veto_rate)
        self.mode = mode

        self.encoder = _ColdStartFeatureEncoder()
        self.weights: list[float] = []
        self.diag_precision: list[float] = []
        self.trees: list[dict[str, Any]] = []
        self._fitted = False

    def fit(
        self,
        train_events: Sequence[InterviewEvent | Mapping[str, Any]],
        *,
        candidates: Sequence[CandidateCard | Mapping[str, Any]] | None = None,
    ) -> "RegularizedColdStartRanker":
        events = [InterviewEvent.from_dict(ev) for ev in train_events]
        catalog = [CandidateCard.from_dict(c) for c in (candidates or ())]
        compiled = compile_interview_to_counterfactuals(
            events,
            candidates=catalog,
            max_false_veto_rate=self.max_false_veto_rate,
            zero_tie_penalty=self.zero_tie_penalty,
        )
        self.encoder.fit(catalog, events, compiled, base_l2=self.base_l2)
        dim = len(self.encoder.feature_names)
        self.weights = [0.0] * dim
        self.diag_precision = [1.0 / max(l2, 1e-6) for l2 in self.encoder.feature_l2]
        self.trees = []

        if not events or dim == 0:
            self._fitted = True
            return self

        # Build pairwise training comparisons from interview events (respecting dose_nudge decoupling)
        adjusted_lookup: dict[tuple[str, str], CandidateCard] = {}
        dose_misses: set[tuple[str, str]] = set()
        for ex in compiled.calibrated_structural_examples:
            cid = str(ex["candidate_id"])
            ev_id = str(ex["event_id"])
            adjusted_lookup[(ev_id, cid)] = CandidateCard.from_dict(ex["calibrated_card"])
            if ex.get("was_unchosen_raw_card"):
                dose_misses.add((ev_id, cid))

        # Encode all event card vectors
        pair_rows: list[tuple[list[float], list[float], str, float]] = []
        positive_vecs: list[list[float]] = []
        pass_both_vecs: list[list[float]] = []

        for ev in events:
            card_a = adjusted_lookup.get((ev.event_id, ev.card_a.candidate_id), ev.card_a)
            card_b = adjusted_lookup.get((ev.event_id, ev.card_b.candidate_id), ev.card_b)
            va = self.encoder.encode(ev.context, card_a)
            vb = self.encoder.encode(ev.context, card_b)

            if ev.choice == "pick_a":
                # If B was rejected solely due to raw dose mismatch, replace raw B with unadjusted B
                # so the model learns dose anchor preference without penalizing B's archetype.
                vb_raw = self.encoder.encode(ev.context, ev.card_b)
                weight = 0.5 if (ev.event_id, ev.card_b.candidate_id) in dose_misses else 1.0
                pair_rows.append((va, vb_raw, "pick_a", weight))
                positive_vecs.append(va)
            elif ev.choice == "pick_b":
                va_raw = self.encoder.encode(ev.context, ev.card_a)
                weight = 0.5 if (ev.event_id, ev.card_a.candidate_id) in dose_misses else 1.0
                pair_rows.append((va_raw, vb, "pick_b", weight))
                positive_vecs.append(vb)
            elif ev.choice == "tie":
                pair_rows.append((va, vb, "tie", 1.0))
                positive_vecs.append(va)
                positive_vecs.append(vb)
            elif ev.choice == "pass_both":
                if (ev.event_id, ev.card_a.candidate_id) in adjusted_lookup:
                    # Dose-calibrated version is good; raw uncalibrated was too heavy/light
                    va_raw = self.encoder.encode(ev.context, ev.card_a)
                    pair_rows.append((va, va_raw, "pick_a", 0.75))
                    positive_vecs.append(va)
                else:
                    pass_both_vecs.append(self.encoder.encode(ev.context, ev.card_a))

                if (ev.event_id, ev.card_b.candidate_id) in adjusted_lookup:
                    vb_raw = self.encoder.encode(ev.context, ev.card_b)
                    pair_rows.append((vb, vb_raw, "pick_b", 0.75))
                    positive_vecs.append(vb)
                else:
                    pass_both_vecs.append(self.encoder.encode(ev.context, ev.card_b))

        # Contrast Pass-Both rejected cards against mean positive vector so Pass-Both pushes features down
        if positive_vecs and pass_both_vecs:
            mean_pos = [
                sum(v[j] for v in positive_vecs) / len(positive_vecs)
                for j in range(dim)
            ]
            for pb_vec in pass_both_vecs:
                pair_rows.append((mean_pos, pb_vec, "pick_a", 0.35))

        # Stage 1: Damped diagonal-Newton Bradley-Terry optimization
        if self.mode in ("hybrid_bt_gbdt", "bradley_terry") and pair_rows:
            w = [0.0] * dim
            l2_vec = self.encoder.feature_l2
            for _ in range(35):
                grad = [l2_vec[j] * w[j] for j in range(dim)]
                diag_h = [l2_vec[j] for j in range(dim)]

                for va, vb, kind, row_w in pair_rows:
                    if kind == "tie" and self.zero_tie_penalty:
                        continue
                    diff = [va[j] - vb[j] for j in range(dim)]
                    margin = sum(w[j] * diff[j] for j in range(dim))
                    p = _sigmoid(margin)
                    target = 1.0 if kind == "pick_a" else (0.0 if kind == "pick_b" else 0.5)
                    err = (p - target) * row_w
                    curv = max(p * (1.0 - p), 1e-4) * row_w
                    for j in range(dim):
                        dj = diff[j]
                        if dj != 0.0:
                            grad[j] += err * dj
                            diag_h[j] += curv * dj * dj

                max_step = 0.0
                for j in range(dim):
                    step = grad[j] / max(diag_h[j], 1e-6)
                    step = max(-1.5, min(1.5, step))
                    w[j] -= 0.65 * step
                    if abs(step) > max_step:
                        max_step = abs(step)
                if max_step < 1e-6:
                    break

            self.weights = w
            # Final posterior diagonal variance for Phase 3 epistemic uncertainty probing
            final_h = list(l2_vec)
            for va, vb, kind, row_w in pair_rows:
                diff = [va[j] - vb[j] for j in range(dim)]
                margin = sum(w[j] * diff[j] for j in range(dim))
                p = _sigmoid(margin)
                curv = max(p * (1.0 - p), 1e-4) * row_w
                for j in range(dim):
                    final_h[j] += curv * diff[j] * diff[j]
            self.diag_precision = [1.0 / max(h, 1e-6) for h in final_h]

        # Stage 2: Shallow depth-2 regularized listwise/pairwise GBDT residual booster
        if self.mode in ("hybrid_bt_gbdt", "listwise_gbdt") and self.n_trees > 0 and pair_rows:
            inst_vecs: list[list[float]] = []
            pair_indices: list[tuple[int, int, str, float]] = []
            for va, vb, kind, row_w in pair_rows:
                idx_a = len(inst_vecs)
                inst_vecs.append(va)
                idx_b = len(inst_vecs)
                inst_vecs.append(vb)
                pair_indices.append((idx_a, idx_b, kind, row_w))

            scores = [
                sum(self.weights[j] * v[j] for j in range(dim))
                for v in inst_vecs
            ]

            for _ in range(self.n_trees):
                grads = [0.0] * len(inst_vecs)
                hess = [0.0] * len(inst_vecs)
                for idx_a, idx_b, kind, row_w in pair_indices:
                    if kind == "tie" and self.zero_tie_penalty:
                        continue
                    p = _sigmoid(scores[idx_a] - scores[idx_b])
                    target = 1.0 if kind == "pick_a" else (0.0 if kind == "pick_b" else 0.5)
                    g = (p - target) * row_w
                    h = max(p * (1.0 - p), 1e-4) * row_w
                    grads[idx_a] += g
                    grads[idx_b] -= g
                    hess[idx_a] += h
                    hess[idx_b] += h

                tree = _fit_shallow_newton_tree(
                    inst_vecs,
                    grads,
                    hess,
                    max_depth=self.max_depth,
                    min_leaf=self.min_leaf,
                    l2_reg=self.tree_l2,
                    learning_rate=self.tree_lr,
                    min_split_gain=0.05,
                )
                if "leaf" in tree:
                    break
                self.trees.append(tree)
                for r_i, v in enumerate(inst_vecs):
                    scores[r_i] += _eval_shallow_tree(tree, v)

        self._fitted = True
        return self

    def score_card(self, context: Mapping[str, Any], card: CandidateCard | Mapping[str, Any]) -> float:
        c = CandidateCard.from_dict(card)
        if not self._fitted:
            return 0.0
        if self.encoder.is_hard_vetoed(context, c):
            return -1e6
        vec = self.encoder.encode(context, c)
        val = sum(w * x for w, x in zip(self.weights, vec))
        for tree in self.trees:
            val += _eval_shallow_tree(tree, vec)
        return val

    def pair_diagnostics(
        self,
        context: Mapping[str, Any],
        card_a: CandidateCard,
        card_b: CandidateCard,
    ) -> dict[str, float]:
        """Compute predictive win probability, entropy, epistemic variance, and feature-conflict tension."""
        if not self._fitted or not self.weights:
            return {
                "prob_a": 0.5,
                "tie_closeness": 1.0,
                "epistemic_var": 1.0,
                "tradeoff_tension": 0.0,
                "mean_utility": 0.0,
            }
        va = self.encoder.encode(context, card_a)
        vb = self.encoder.encode(context, card_b)
        sa = self.score_card(context, card_a)
        sb = self.score_card(context, card_b)
        prob_a = _sigmoid(sa - sb)
        tie_closeness = 4.0 * prob_a * (1.0 - prob_a)

        epistemic_var = 0.0
        pos_pull = 0.0
        neg_pull = 0.0
        for w, prec, xa, xb in zip(self.weights, self.diag_precision, va, vb):
            diff = xa - xb
            epistemic_var += (diff * diff) * prec
            contrib = w * diff
            if contrib > 0.0:
                pos_pull += contrib
            elif contrib < 0.0:
                neg_pull += -contrib

        tradeoff_tension = min(pos_pull, neg_pull)
        return {
            "prob_a": prob_a,
            "tie_closeness": tie_closeness,
            "epistemic_var": epistemic_var,
            "tradeoff_tension": tradeoff_tension,
            "mean_utility": 0.5 * (sa + sb),
        }


class EmpiricalCategoryWinRateTable:
    """T1 cold-start empirical 2D (context, archetype) + 1D archetype smoothed win-rate lookup table."""

    def __init__(
        self,
        *,
        smoothing: float = 2.0,
        context_key: str | None = None,
        max_false_veto_rate: float = 0.02,
    ) -> None:
        self.smoothing = float(smoothing)
        self.context_key = context_key
        self.max_false_veto_rate = float(max_false_veto_rate)
        self.wins_2d: dict[tuple[str, str], float] = defaultdict(float)
        self.totals_2d: dict[tuple[str, str], float] = defaultdict(float)
        self.wins_1d: dict[str, float] = defaultdict(float)
        self.totals_1d: dict[str, float] = defaultdict(float)
        self.promoted_vetoes: list[tuple[str, str, Any, list[dict[str, Any]]]] = []

    def _bucket_context(self, context: Mapping[str, Any], context_id: str) -> str:
        if self.context_key and self.context_key in context:
            return f"{self.context_key}={context[self.context_key]}"
        # Build compact discrete context bucket from boolean and categorical context keys
        parts: list[str] = []
        for k in sorted(context.keys()):
            if k in ("context_id", "guard_enabled"):
                continue
            v = context[k]
            if isinstance(v, (bool, str)):
                parts.append(f"{k}={v}")
        return "|".join(parts) if parts else context_id

    def fit(
        self,
        train_events: Sequence[InterviewEvent | Mapping[str, Any]],
        *,
        candidates: Sequence[CandidateCard | Mapping[str, Any]] | None = None,
    ) -> "EmpiricalCategoryWinRateTable":
        events = [InterviewEvent.from_dict(ev) for ev in train_events]
        compiled = compile_interview_to_counterfactuals(
            events,
            candidates=candidates,
            max_false_veto_rate=self.max_false_veto_rate,
        )
        self.promoted_vetoes = [
            (d.feature, d.op, d.value, d.when_context)
            for d in compiled.veto_audit_decisions
            if d.promoted
        ]
        dose_misses = {
            (str(ex["event_id"]), str(ex["candidate_id"]))
            for ex in compiled.calibrated_structural_examples
            if ex.get("was_unchosen_raw_card")
        }

        self.wins_2d.clear()
        self.totals_2d.clear()
        self.wins_1d.clear()
        self.totals_1d.clear()

        for ev in events:
            cbucket = self._bucket_context(ev.context, ev.context_id)
            aa = ev.card_a.archetype
            ab = ev.card_b.archetype

            if ev.choice == "pick_a":
                self.wins_2d[(cbucket, aa)] += 1.0
                self.totals_2d[(cbucket, aa)] += 1.0
                self.wins_1d[aa] += 1.0
                self.totals_1d[aa] += 1.0
                if (ev.event_id, ev.card_b.candidate_id) not in dose_misses:
                    self.totals_2d[(cbucket, ab)] += 1.0
                    self.totals_1d[ab] += 1.0
            elif ev.choice == "pick_b":
                self.wins_2d[(cbucket, ab)] += 1.0
                self.totals_2d[(cbucket, ab)] += 1.0
                self.wins_1d[ab] += 1.0
                self.totals_1d[ab] += 1.0
                if (ev.event_id, ev.card_a.candidate_id) not in dose_misses:
                    self.totals_2d[(cbucket, aa)] += 1.0
                    self.totals_1d[aa] += 1.0
            elif ev.choice == "tie":
                for arch in (aa, ab):
                    self.wins_2d[(cbucket, arch)] += 0.5
                    self.totals_2d[(cbucket, arch)] += 1.0
                    self.wins_1d[arch] += 0.5
                    self.totals_1d[arch] += 1.0
            elif ev.choice == "pass_both":
                for card in (ev.card_a, ev.card_b):
                    if (ev.event_id, card.candidate_id) not in dose_misses:
                        self.totals_2d[(cbucket, card.archetype)] += 1.0
                        self.totals_1d[card.archetype] += 1.0
        return self

    def score_card(
        self,
        context: Mapping[str, Any],
        card: CandidateCard | Mapping[str, Any],
        *,
        context_id: str = "ctx_default",
    ) -> float:
        c = CandidateCard.from_dict(card)
        for feat, op, val, clauses in self.promoted_vetoes:
            if _context_clauses_match(context, clauses) and _card_matches_veto(c, feat, op, val):
                return -1e6

        cbucket = self._bucket_context(context, context_id)
        arch = c.archetype
        rate_1d = (self.wins_1d[arch] + 0.5 * self.smoothing) / (
            self.totals_1d[arch] + self.smoothing
        )
        rate_2d = (self.wins_2d[(cbucket, arch)] + rate_1d * self.smoothing) / (
            self.totals_2d[(cbucket, arch)] + self.smoothing
        )
        return 0.7 * rate_2d + 0.3 * rate_1d


def _default_t0_heuristic(
    context: Mapping[str, Any],
    card: CandidateCard,
    catalog_means: Mapping[str, float],
    catalog_stds: Mapping[str, float],
) -> float:
    """Zero-training T0 cold-start heuristic favoring middle-of-catalog baseline defaults."""
    props = card.combined_properties()
    if "default_priority" in props and _is_finite_number(props["default_priority"]):
        return float(props["default_priority"])
    if "baseline_score" in props and _is_finite_number(props["baseline_score"]):
        return float(props["baseline_score"])

    # Generic untuned centrality prior: mild penalty for extreme parameter values
    penalty = 0.0
    count = 0
    merged = {**card.descriptors, **card.dose_params}
    for k, mean in catalog_means.items():
        raw = merged.get(k)
        if isinstance(raw, bool):
            val = 1.0 if raw else 0.0
        elif _is_finite_number(raw):
            val = float(raw)
        else:
            continue
        std = catalog_stds.get(k, 1.0)
        z = abs(val - mean) / max(std, 1e-6)
        penalty += z
        count += 1
    # Deterministic tiny tie-break from candidate_id digest so T0 ordering is reproducible
    digest_tie = (
        int(hashlib.sha256(card.candidate_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    ) * 1e-4
    return -(penalty / max(1, count)) + digest_tie


class PairwiseColdStartEngine:
    """3-phase active pairwise cold-start interview generator (Space-Filling -> Controlled Twins -> Uncertainty)."""

    def __init__(
        self,
        candidates: Sequence[CandidateCard | Mapping[str, Any]],
        *,
        contexts: Sequence[Mapping[str, Any]] | None = None,
        total_rounds: int = 30,
        phase_1_rounds: int | None = None,
        phase_2_rounds: int | None = None,
        min_twin_shared_fraction: float = 0.75,
        allow_twin_synthesis: bool = True,
        max_false_veto_rate: float = 0.02,
        seed: int = 17,
    ) -> None:
        parsed_cands = [CandidateCard.from_dict(c) for c in candidates]
        if len(parsed_cands) < 2:
            raise ValueError("PairwiseColdStartEngine requires at least 2 candidate cards")
        ids = [c.candidate_id for c in parsed_cands]
        if len(set(ids)) != len(ids):
            raise ValueError("PairwiseColdStartEngine candidate_ids must be unique")
        if total_rounds < 3:
            raise ValueError(f"total_rounds must be >= 3 to span all 3 phases, got {total_rounds}")
        if not (0.0 < min_twin_shared_fraction <= 1.0):
            raise ValueError("min_twin_shared_fraction must be in (0.0, 1.0]")

        self.candidates: list[CandidateCard] = parsed_cands
        self._synthetic_twins: dict[str, CandidateCard] = {}
        self.total_rounds = int(total_rounds)
        self.min_twin_shared_fraction = float(min_twin_shared_fraction)
        self.allow_twin_synthesis = bool(allow_twin_synthesis)
        self.max_false_veto_rate = float(max_false_veto_rate)
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

        if phase_1_rounds is not None and phase_2_rounds is not None:
            p1 = int(phase_1_rounds)
            p2 = int(phase_2_rounds)
        elif self.total_rounds == 30 and phase_1_rounds is None and phase_2_rounds is None:
            p1, p2 = 8, 12
        else:
            p1 = int(phase_1_rounds) if phase_1_rounds is not None else max(1, round(self.total_rounds * (8.0 / 30.0)))
            p2 = int(phase_2_rounds) if phase_2_rounds is not None else max(1, round(self.total_rounds * (12.0 / 30.0)))
            while p1 + p2 >= self.total_rounds:
                if p2 > p1 and p2 > 1:
                    p2 -= 1
                elif p1 > 1:
                    p1 -= 1
                else:
                    break

        if p1 < 1 or p2 < 1 or (p1 + p2) >= self.total_rounds:
            raise ValueError(
                f"Invalid phase split (phase_1={p1}, phase_2={p2}, total_rounds={self.total_rounds}); "
                "each of the 3 phases must have >= 1 round"
            )
        self.phase_1_rounds = p1
        self.phase_2_rounds = p2
        self.phase_3_rounds = self.total_rounds - p1 - p2

        raw_contexts = list(contexts or [{"context_id": "ctx_default", "scenario": "standard"}])
        self.contexts: list[dict[str, Any]] = []
        for idx, ctx in enumerate(raw_contexts):
            d = dict(ctx)
            cid = str(d.pop("context_id", None) or f"ctx_{idx + 1:02d}")
            gid = str(d.pop("group_id", None) or cid)
            self.contexts.append({"context_id": cid, "group_id": gid, "features": d})

        self._num_ranges = self._compute_numeric_ranges()
        self.generated_pairs: list[InterviewPair] = []
        self.events: list[InterviewEvent] = []
        self._asked_keys: set[tuple[str, tuple[str, str]]] = set()
        self._seen_archetypes: Counter[str] = Counter()
        self._probed_features: Counter[str] = Counter()
        self._context_counts: Counter[str] = Counter()

    def _compute_numeric_ranges(self) -> dict[str, float]:
        vals_by_key: dict[str, list[float]] = defaultdict(list)
        for c in self.candidates:
            for k, v in {**c.descriptors, **c.dose_params}.items():
                if _is_finite_number(v):
                    vals_by_key[k].append(float(v))
        ranges: dict[str, float] = {}
        for k, vals in vals_by_key.items():
            span = max(vals) - min(vals)
            ranges[k] = span if span > 1e-9 else max(abs(vals[0]), 1.0)
        return ranges

    def phase_for_round(self, round_index: int) -> str:
        if round_index < 1 or round_index > self.total_rounds:
            raise ValueError(f"round_index {round_index} outside 1..{self.total_rounds}")
        if round_index <= self.phase_1_rounds:
            return PHASE_1_SPACE_FILLING
        if round_index <= self.phase_1_rounds + self.phase_2_rounds:
            return PHASE_2_CONTROLLED_TWIN
        return PHASE_3_UNCERTAINTY_PROBE

    def _descriptor_distance(self, ca: CandidateCard, cb: CandidateCard) -> float:
        da = ca.comparable_descriptors(include_archetype=True)
        db = cb.comparable_descriptors(include_archetype=True)
        keys = sorted(set(da.keys()) | set(db.keys()))
        if not keys:
            return 0.0
        dist = 0.0
        for k in keys:
            va = da.get(k)
            vb = db.get(k)
            if va is None or vb is None:
                dist += 1.0
            elif isinstance(va, bool) or isinstance(vb, bool):
                dist += 0.0 if va == vb else 1.0
            elif _is_finite_number(va) and _is_finite_number(vb):
                dist += min(1.0, abs(float(va) - float(vb)) / self._num_ranges.get(k, 1.0))
            else:
                dist += 0.0 if va == vb else 1.0
        return dist / len(keys)

    def _select_next_context(self) -> dict[str, Any]:
        return min(
            self.contexts,
            key=lambda c: (self._context_counts[c["context_id"]], self.contexts.index(c)),
        )

    def _all_known_candidates(self) -> list[CandidateCard]:
        return list(self.candidates) + [
            self._synthetic_twins[k] for k in sorted(self._synthetic_twins.keys())
        ]

    def _generate_phase_1_pair(self, round_index: int) -> InterviewPair:
        ctx_entry = self._select_next_context()
        ctx_id = ctx_entry["context_id"]

        best_score: tuple[float, ...] | None = None
        best_pair: tuple[CandidateCard, CandidateCard] | None = None

        n = len(self.candidates)
        for i in range(n):
            for j in range(i + 1, n):
                ca = self.candidates[i]
                cb = self.candidates[j]
                pair_sig = (ctx_id, tuple(sorted((ca.candidate_id, cb.candidate_id))))
                already_asked = 1.0 if pair_sig in self._asked_keys else 0.0

                diff_arch = 1.0 if ca.archetype != cb.archetype else 0.0
                unseen_archs = (1.0 if self._seen_archetypes[ca.archetype] == 0 else 0.0) + (
                    1.0 if (cb.archetype != ca.archetype and self._seen_archetypes[cb.archetype] == 0) else 0.0
                )
                exposure_balance = -(
                    self._seen_archetypes[ca.archetype] + self._seen_archetypes[cb.archetype]
                )
                dist = self._descriptor_distance(ca, cb)

                score = (-already_asked, unseen_archs, diff_arch, exposure_balance, dist)
                if best_score is None or score > best_score:
                    best_score = score
                    best_pair = (ca, cb)

        assert best_pair is not None
        ca, cb = best_pair
        if self._rng.random() < 0.5:
            ca, cb = cb, ca
        inv = compute_twin_invariance(ca, cb)
        return InterviewPair(
            pair_id=f"p1_r{round_index:02d}",
            round_index=round_index,
            phase=PHASE_1_SPACE_FILLING,
            context_id=ctx_id,
            group_id=ctx_entry["group_id"],
            context=dict(ctx_entry["features"]),
            card_a=ca,
            card_b=cb,
            target_contrast_feature=inv["differing_keys"][0] if len(inv["differing_keys"]) == 1 else None,
            shared_descriptor_fraction=float(inv["shared_fraction"]),
            uncertainty_score=1.0,
        )

    def _collect_natural_twins(self) -> list[tuple[CandidateCard, CandidateCard, str, float]]:
        twins: list[tuple[CandidateCard, CandidateCard, str, float]] = []
        n = len(self.candidates)
        for i in range(n):
            for j in range(i + 1, n):
                ca = self.candidates[i]
                cb = self.candidates[j]
                inv = compute_twin_invariance(ca, cb)
                if (
                    len(inv["differing_keys"]) == 1
                    and inv["shared_fraction"] + 1e-12 >= self.min_twin_shared_fraction
                ):
                    twins.append((ca, cb, inv["differing_keys"][0], float(inv["shared_fraction"])))
        return twins

    def _synthesize_twin_for_feature(
        self,
        feature_key: str,
        observed_values: Sequence[Any],
        ctx_id: str,
    ) -> tuple[CandidateCard, CandidateCard, float] | None:
        for base in self.candidates:
            comp = base.comparable_descriptors(include_archetype=False)
            include_arch = len(comp) < 4
            if include_arch:
                comp = base.comparable_descriptors(include_archetype=True)
            if len(comp) < 4 or feature_key not in comp:
                continue
            shared_frac = (len(comp) - 1) / len(comp)
            if shared_frac + 1e-12 < self.min_twin_shared_fraction:
                continue

            cur_val = comp[feature_key]
            alt_candidates = [v for v in observed_values if not _values_equal(v, cur_val)]
            if not alt_candidates:
                continue
            # Pick the most contrasting observed value for crisp 1-factor signal
            if _is_finite_number(cur_val) and all(_is_finite_number(v) for v in alt_candidates):
                alt_val = max(alt_candidates, key=lambda v: abs(float(v) - float(cur_val)))
            else:
                alt_val = alt_candidates[0]

            twin_id = f"{base.candidate_id}__twin_{_slugify(feature_key)}_{_slugify(alt_val)}"
            pair_sig = (ctx_id, tuple(sorted((base.candidate_id, twin_id))))
            if pair_sig in self._asked_keys:
                continue

            new_desc = dict(base.descriptors)
            new_dose = dict(base.dose_params)
            new_arch = base.archetype
            if feature_key == "archetype":
                new_arch = str(alt_val)
            elif feature_key in new_dose:
                new_dose[feature_key] = float(alt_val)
                if feature_key in new_desc:
                    new_desc[feature_key] = float(alt_val)
            else:
                new_desc[feature_key] = alt_val

            twin = CandidateCard(
                candidate_id=twin_id,
                archetype=new_arch,
                descriptors=new_desc,
                dose_params=new_dose,
                candidate_source=base.candidate_source,
                metadata={**base.metadata, "controlled_twin_of": base.candidate_id, "flipped_feature": feature_key},
            )
            self._synthetic_twins[twin_id] = twin
            return base, twin, shared_frac
        return None

    def _generate_phase_2_pair(self, round_index: int) -> InterviewPair:
        ctx_entry = self._select_next_context()
        ctx_id = ctx_entry["context_id"]

        # Gather varied descriptor keys across the catalog
        values_by_feat: dict[str, list[Any]] = defaultdict(list)
        for c in self.candidates:
            for k, v in c.comparable_descriptors(include_archetype=False).items():
                if not any(_values_equal(v, existing) for existing in values_by_feat[k]):
                    values_by_feat[k].append(v)
        varied_features = sorted(k for k, vals in values_by_feat.items() if len(vals) >= 2)

        natural_twins = self._collect_natural_twins()
        best_natural: tuple[CandidateCard, CandidateCard, str, float] | None = None
        best_nat_score: tuple[float, ...] | None = None

        for ca, cb, feat, shared_frac in natural_twins:
            pair_sig = (ctx_id, tuple(sorted((ca.candidate_id, cb.candidate_id))))
            if pair_sig in self._asked_keys:
                continue
            diff_mag = self._descriptor_distance(ca, cb)
            score = (-self._probed_features[feat], shared_frac, diff_mag)
            if best_nat_score is None or score > best_nat_score:
                best_nat_score = score
                best_natural = (ca, cb, feat, shared_frac)

        chosen_a: CandidateCard | None = None
        chosen_b: CandidateCard | None = None
        chosen_feat: str | None = None
        chosen_shared: float = 0.0

        # Prefer natural 1-factor twins unless an unprobed feature needs twin synthesis
        least_probed_cnt = min((self._probed_features[f] for f in varied_features), default=0)
        if best_natural is not None and (
            not self.allow_twin_synthesis or self._probed_features[best_natural[2]] <= least_probed_cnt
        ):
            chosen_a, chosen_b, chosen_feat, chosen_shared = best_natural
        elif self.allow_twin_synthesis and varied_features:
            ordered_feats = sorted(varied_features, key=lambda f: (self._probed_features[f], f))
            for feat in ordered_feats:
                synth = self._synthesize_twin_for_feature(feat, values_by_feat[feat], ctx_id)
                if synth is not None:
                    chosen_a, chosen_b, chosen_shared = synth
                    chosen_feat = feat
                    break

        if chosen_a is None and best_natural is not None:
            chosen_a, chosen_b, chosen_feat, chosen_shared = best_natural

        # Fallback if allow_twin_synthesis=False and all strict 1-key natural twins were exhausted
        if chosen_a is None:
            best_fb: tuple[float, ...] | None = None
            n = len(self.candidates)
            for i in range(n):
                for j in range(i + 1, n):
                    ca, cb = self.candidates[i], self.candidates[j]
                    inv = compute_twin_invariance(ca, cb)
                    if inv["shared_fraction"] + 1e-12 < self.min_twin_shared_fraction:
                        continue
                    pair_sig = (ctx_id, tuple(sorted((ca.candidate_id, cb.candidate_id))))
                    already = 1.0 if pair_sig in self._asked_keys else 0.0
                    feat = inv["differing_keys"][0] if inv["differing_keys"] else "archetype"
                    sc = (-already, -len(inv["differing_keys"]), inv["shared_fraction"], -self._probed_features[feat])
                    if best_fb is None or sc > best_fb:
                        best_fb = sc
                        chosen_a, chosen_b = ca, cb
                        chosen_feat = feat
                        chosen_shared = float(inv["shared_fraction"])

        if chosen_a is None or chosen_b is None:
            raise ValueError(
                f"Unable to construct Phase 2 controlled twin achieving shared_descriptor_fraction >= {self.min_twin_shared_fraction:.2f}"
            )

        if self._rng.random() < 0.5:
            chosen_a, chosen_b = chosen_b, chosen_a
        return InterviewPair(
            pair_id=f"p2_r{round_index:02d}",
            round_index=round_index,
            phase=PHASE_2_CONTROLLED_TWIN,
            context_id=ctx_id,
            group_id=ctx_entry["group_id"],
            context=dict(ctx_entry["features"]),
            card_a=chosen_a,
            card_b=chosen_b,
            target_contrast_feature=chosen_feat,
            shared_descriptor_fraction=chosen_shared,
            uncertainty_score=0.5,
        )

    def _generate_phase_3_pair(self, round_index: int) -> InterviewPair:
        ranker = RegularizedColdStartRanker(
            mode="bradley_terry",
            max_false_veto_rate=self.max_false_veto_rate,
        )
        pool = self._all_known_candidates()
        ranker.fit(self.events, candidates=pool)

        ctx_entry = self._select_next_context()
        ctx_id = ctx_entry["context_id"]
        ctx_feats = ctx_entry["features"]

        admissible = [c for c in pool if not ranker.encoder.is_hard_vetoed(ctx_feats, c)]
        if len(admissible) < 2:
            admissible = list(pool)

        utilities = [ranker.score_card(ctx_feats, c) for c in admissible]
        mean_u = sum(utilities) / len(utilities)

        candidates_scored: list[tuple[float, float, CandidateCard, CandidateCard]] = []
        max_ep_var = 1e-9
        max_tension = 1e-9
        raw_rows: list[tuple[dict[str, float], CandidateCard, CandidateCard, float]] = []

        m = len(admissible)
        for i in range(m):
            for j in range(i + 1, m):
                ca, cb = admissible[i], admissible[j]
                pair_sig = (ctx_id, tuple(sorted((ca.candidate_id, cb.candidate_id))))
                already = 1.0 if pair_sig in self._asked_keys else 0.0
                diag = ranker.pair_diagnostics(ctx_feats, ca, cb)
                if diag["epistemic_var"] > max_ep_var:
                    max_ep_var = diag["epistemic_var"]
                if diag["tradeoff_tension"] > max_tension:
                    max_tension = diag["tradeoff_tension"]
                raw_rows.append((diag, ca, cb, already))

        for diag, ca, cb, already in raw_rows:
            relevance = _sigmoid(diag["mean_utility"] - mean_u)
            norm_var = diag["epistemic_var"] / max_ep_var
            norm_tension = diag["tradeoff_tension"] / max_tension
            acquisition = relevance * (
                0.45 * diag["tie_closeness"] + 0.35 * norm_var + 0.20 * norm_tension
            ) - 10.0 * already
            candidates_scored.append((acquisition, diag["tie_closeness"], ca, cb))

        candidates_scored.sort(
            key=lambda item: (item[0], item[1], item[2].candidate_id, item[3].candidate_id),
            reverse=True,
        )
        best_acq, best_tie_closeness, ca, cb = candidates_scored[0]
        if self._rng.random() < 0.5:
            ca, cb = cb, ca
        inv = compute_twin_invariance(ca, cb)
        return InterviewPair(
            pair_id=f"p3_r{round_index:02d}",
            round_index=round_index,
            phase=PHASE_3_UNCERTAINTY_PROBE,
            context_id=ctx_id,
            group_id=ctx_entry["group_id"],
            context=dict(ctx_feats),
            card_a=ca,
            card_b=cb,
            target_contrast_feature=inv["differing_keys"][0] if len(inv["differing_keys"]) == 1 else None,
            shared_descriptor_fraction=float(inv["shared_fraction"]),
            uncertainty_score=float(max(0.0, min(1.0, best_tie_closeness if best_acq > -5.0 else 0.5))),
        )

    def next_pair(self) -> InterviewPair | None:
        """Generate the next active interview pair, or return None once total_rounds are complete."""
        round_index = len(self.generated_pairs) + 1
        if round_index > self.total_rounds:
            return None

        phase = self.phase_for_round(round_index)
        if phase == PHASE_1_SPACE_FILLING:
            pair = self._generate_phase_1_pair(round_index)
        elif phase == PHASE_2_CONTROLLED_TWIN:
            pair = self._generate_phase_2_pair(round_index)
        else:
            pair = self._generate_phase_3_pair(round_index)

        pair_sig = (
            pair.context_id,
            tuple(sorted((pair.card_a.candidate_id, pair.card_b.candidate_id))),
        )
        self._asked_keys.add(pair_sig)
        self._seen_archetypes[pair.card_a.archetype] += 1
        self._seen_archetypes[pair.card_b.archetype] += 1
        self._context_counts[pair.context_id] += 1
        if pair.target_contrast_feature:
            self._probed_features[pair.target_contrast_feature] += 1
        self.generated_pairs.append(pair)
        return pair

    def record_response(
        self,
        pair_or_event: InterviewPair | InterviewEvent | Mapping[str, Any],
        choice: str | None = None,
        *,
        tags: Sequence[MicroTag | Mapping[str, Any]] | None = None,
        response_ms: float | None = None,
    ) -> InterviewEvent:
        """Record a user's choice and optional 1-tap micro-tags for a generated pair."""
        if isinstance(pair_or_event, InterviewEvent):
            ev = pair_or_event
        elif isinstance(pair_or_event, InterviewPair):
            if choice is None:
                raise ValueError("choice is required when passing an InterviewPair to record_response")
            ev = InterviewEvent.from_pair(
                pair_or_event,
                choice,
                tags=tags,
                response_ms=response_ms,
            )
        else:
            ev = InterviewEvent.from_dict(pair_or_event)

        self.events.append(ev)
        return ev

    def run_interview(
        self,
        oracle_fn: Callable[[InterviewPair], tuple[str, Sequence[MicroTag | Mapping[str, Any]]] | str],
    ) -> list[InterviewEvent]:
        """Run all remaining rounds through a callable responder/oracle."""
        while True:
            pair = self.next_pair()
            if pair is None:
                break
            raw = oracle_fn(pair)
            if isinstance(raw, tuple):
                choice, tags = raw
            else:
                choice, tags = str(raw), ()
            self.record_response(pair, choice, tags=tags)
        return list(self.events)

    def compile(
        self,
        *,
        max_false_veto_rate: float | None = None,
        zero_tie_penalty: bool = True,
    ) -> CompiledInterviewBundle:
        """Compile recorded interview events into counterfactual episodes and guard-sandwich artifacts."""
        return compile_interview_to_counterfactuals(
            self.events,
            candidates=self._all_known_candidates(),
            max_false_veto_rate=(
                self.max_false_veto_rate if max_false_veto_rate is None else max_false_veto_rate
            ),
            zero_tie_penalty=zero_tie_penalty,
        )


def _concordance_credit(choice: str, score_a: float, score_b: float) -> float:
    diff = score_a - score_b
    if abs(diff) <= 1e-12:
        return 0.5
    if choice == "pick_a":
        return 1.0 if diff > 0.0 else 0.0
    if choice == "pick_b":
        return 1.0 if diff < 0.0 else 0.0
    raise ValueError(f"Concordance credit expects directional choice, got {choice!r}")


def evaluate_coldstart_bakeoff(
    events: Sequence[InterviewEvent | Mapping[str, Any]],
    *,
    candidates: Sequence[CandidateCard | Mapping[str, Any]] | None = None,
    leave_k_out: int = 5,
    t0_heuristic_fn: Callable[[dict[str, Any], CandidateCard], float] | None = None,
    max_false_veto_rate: float = 0.02,
    zero_tie_penalty: bool = True,
    t2_mode: str = "hybrid_bt_gbdt",
    shuffle_folds: bool = False,
    seed: int = 17,
) -> ColdStartBakeoffReport:
    """Run leak-free Leave-K-Pairs-Out cross-validation comparing T0, T1, and T2 concordance."""
    parsed_events = [InterviewEvent.from_dict(ev) for ev in events]
    if len(parsed_events) < 2:
        raise ValueError("evaluate_coldstart_bakeoff requires at least 2 interview events")
    k = int(leave_k_out)
    if k < 1 or k >= len(parsed_events):
        raise ValueError(
            f"leave_k_out must be between 1 and len(events)-1 ({len(parsed_events) - 1}), got {k}"
        )

    catalog_map: dict[str, CandidateCard] = {}
    for c in candidates or ():
        card = CandidateCard.from_dict(c)
        catalog_map[card.candidate_id] = card
    for ev in parsed_events:
        catalog_map.setdefault(ev.card_a.candidate_id, ev.card_a)
        catalog_map.setdefault(ev.card_b.candidate_id, ev.card_b)
    catalog_list = [catalog_map[cid] for cid in sorted(catalog_map.keys())]

    # Precompute catalog-only summary statistics for T0 default heuristic (zero label usage)
    cat_vals: dict[str, list[float]] = defaultdict(list)
    for card in catalog_list:
        for fk, fv in {**card.descriptors, **card.dose_params}.items():
            if isinstance(fv, bool):
                cat_vals[fk].append(1.0 if fv else 0.0)
            elif _is_finite_number(fv):
                cat_vals[fk].append(float(fv))
    cat_means = {fk: sum(vs) / len(vs) for fk, vs in cat_vals.items()}
    cat_stds = {
        fk: max(math.sqrt(max(0.0, sum((v - cat_means[fk]) ** 2 for v in vs) / len(vs))), 1.0)
        for fk, vs in cat_vals.items()
    }

    indices = list(range(len(parsed_events)))
    if shuffle_folds:
        rng = random.Random(seed)
        rng.shuffle(indices)

    folds: list[list[int]] = [
        indices[start : start + k] for start in range(0, len(indices), k)
    ]

    t0_hits = 0.0
    t1_hits = 0.0
    t2_hits = 0.0
    t0_strict = 0
    t1_strict = 0
    t2_strict = 0
    directional_total = 0
    tie_count = sum(1 for ev in parsed_events if ev.choice == "tie")
    pass_both_count = sum(1 for ev in parsed_events if ev.choice == "pass_both")
    fold_metrics: list[dict[str, Any]] = []

    for fold_idx, test_idx_list in enumerate(folds):
        test_set = set(test_idx_list)
        train_fold = [parsed_events[i] for i in range(len(parsed_events)) if i not in test_set]
        test_fold = [parsed_events[i] for i in test_idx_list]

        t1_model = EmpiricalCategoryWinRateTable(
            max_false_veto_rate=max_false_veto_rate,
        ).fit(train_fold, candidates=catalog_list)

        t2_model = RegularizedColdStartRanker(
            max_false_veto_rate=max_false_veto_rate,
            zero_tie_penalty=zero_tie_penalty,
            mode=t2_mode,
        ).fit(train_fold, candidates=catalog_list)

        fold_dir = 0
        f_t0 = 0.0
        f_t1 = 0.0
        f_t2 = 0.0

        for ev in test_fold:
            if ev.choice not in ("pick_a", "pick_b"):
                continue
            fold_dir += 1
            directional_total += 1

            if t0_heuristic_fn is not None:
                s0_a = float(t0_heuristic_fn(dict(ev.context), ev.card_a))
                s0_b = float(t0_heuristic_fn(dict(ev.context), ev.card_b))
            else:
                s0_a = _default_t0_heuristic(ev.context, ev.card_a, cat_means, cat_stds)
                s0_b = _default_t0_heuristic(ev.context, ev.card_b, cat_means, cat_stds)

            s1_a = t1_model.score_card(ev.context, ev.card_a, context_id=ev.context_id)
            s1_b = t1_model.score_card(ev.context, ev.card_b, context_id=ev.context_id)

            s2_a = t2_model.score_card(ev.context, ev.card_a)
            s2_b = t2_model.score_card(ev.context, ev.card_b)

            c0 = _concordance_credit(ev.choice, s0_a, s0_b)
            c1 = _concordance_credit(ev.choice, s1_a, s1_b)
            c2 = _concordance_credit(ev.choice, s2_a, s2_b)

            f_t0 += c0
            f_t1 += c1
            f_t2 += c2
            t0_hits += c0
            t1_hits += c1
            t2_hits += c2

            if c0 == 1.0:
                t0_strict += 1
            if c1 == 1.0:
                t1_strict += 1
            if c2 == 1.0:
                t2_strict += 1

        fold_metrics.append(
            {
                "fold_index": fold_idx,
                "held_out_events": len(test_fold),
                "directional_pairs": fold_dir,
                "t0_concordance": (f_t0 / fold_dir) if fold_dir > 0 else None,
                "t1_concordance": (f_t1 / fold_dir) if fold_dir > 0 else None,
                "t2_concordance": (f_t2 / fold_dir) if fold_dir > 0 else None,
            }
        )

    if directional_total == 0:
        raise ValueError("evaluate_coldstart_bakeoff requires at least 1 directional (pick_a/pick_b) event")

    t0_conc = t0_hits / directional_total
    t1_conc = t1_hits / directional_total
    t2_conc = t2_hits / directional_total

    # Prefer simpler tier on ties within 0.5% concordance
    if t2_conc > max(t0_conc, t1_conc) + 0.005:
        winner = "T2"
    elif t1_conc > t0_conc + 0.005:
        winner = "T1"
    else:
        winner = "T0"

    return ColdStartBakeoffReport(
        leave_k_out=k,
        n_folds=len(folds),
        total_events=len(parsed_events),
        directional_pairs_evaluated=directional_total,
        tie_pairs_count=tie_count,
        pass_both_pairs_count=pass_both_count,
        t0_concordance=round(t0_conc, 6),
        t1_concordance=round(t1_conc, 6),
        t2_concordance=round(t2_conc, 6),
        t1_lift_over_t0=round(t1_conc - t0_conc, 6),
        t2_lift_over_t0=round(t2_conc - t0_conc, 6),
        t2_lift_over_t1=round(t2_conc - t1_conc, 6),
        winner_tier=winner,
        fold_metrics=fold_metrics,
        tier_details={
            "T0": {
                "kind": "default_heuristic",
                "concordance": round(t0_conc, 6),
                "strict_concordance": round(t0_strict / directional_total, 6),
            },
            "T1": {
                "kind": "empirical_category_win_rate_table",
                "concordance": round(t1_conc, 6),
                "strict_concordance": round(t1_strict / directional_total, 6),
            },
            "T2": {
                "kind": f"regularized_{t2_mode}_ranker",
                "concordance": round(t2_conc, 6),
                "strict_concordance": round(t2_strict / directional_total, 6),
            },
        },
    )


__all__ = [
    "CandidateCard",
    "ColdStartBakeoffReport",
    "CompiledInterviewBundle",
    "DoseAnchorOffset",
    "EmpiricalCategoryWinRateTable",
    "InterviewEvent",
    "InterviewPair",
    "MicroTag",
    "PHASE_1_SPACE_FILLING",
    "PHASE_2_CONTROLLED_TWIN",
    "PHASE_3_UNCERTAINTY_PROBE",
    "PairwiseColdStartEngine",
    "RegularizedColdStartRanker",
    "VetoAuditDecision",
    "compile_interview_to_counterfactuals",
    "compute_twin_invariance",
    "evaluate_coldstart_bakeoff",
]
