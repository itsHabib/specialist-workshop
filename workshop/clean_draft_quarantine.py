"""Primum-non-nocere human draft quarantine filter for multi-step runbooks and cluster plans.

When deploying human-in-the-loop multi-step drafts (database migration scripts, incident
response runbooks, cluster partition rebalance plans), human operators willingly add a small
number of omitted steps (``omission_penalty = 1.0``), yet reject automation that emits
broken, empty-noop, or policy-violating steps directly into their active workspace where each
defective step must be manually audited and deleted (``deletion_penalty = 3.0``).

``PrimumNonNocereDraftFilter`` and ``partition_human_draft`` enforce four deterministic step
gates (``readback_ok``, ``handoff_ok``, ``feasibility_ok``, ``non_empty_dry_run_ok``) prior to
committing any step into the operator draft, routing any failing step into a sidelined
``QuarantinedChoiceCard`` with explicit ``failed_gates``, canonical ``reason_codes``, and up to
``top_k_alternatives`` ranked feasible fallback options.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterator, Mapping, Sequence


STANDARD_STEP_GATES: tuple[str, ...] = (
    "readback_ok",
    "handoff_ok",
    "feasibility_ok",
    "non_empty_dry_run_ok",
)

GATE_REASON_CODES: dict[str, str] = {
    "readback_ok": "READBACK_MISMATCH",
    "handoff_ok": "HANDOFF_INVARIANT_FAILED",
    "feasibility_ok": "INFEASIBLE_STEP",
    "non_empty_dry_run_ok": "EMPTY_NOOP_DRY_RUN",
}


def _non_negative_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return fval


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {value!r}")
    return value


@dataclass(frozen=True)
class DraftStepCandidate:
    """Candidate step for a multi-step migration script or cluster runbook draft."""

    step_id: str
    action_label: str = ""
    score: float = 1.0
    requires_minor_edit: bool = False
    feasible: bool = True
    alternatives: tuple["DraftStepCandidate", ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sid = str(self.step_id).strip() if self.step_id is not None else ""
        if not sid:
            raise ValueError("step_id must be a non-empty string")
        object.__setattr__(self, "step_id", sid)
        label = str(self.action_label).strip() if self.action_label else sid
        object.__setattr__(self, "action_label", label)
        object.__setattr__(self, "score", _finite_float(self.score, f"DraftStepCandidate[{sid!r}].score"))
        object.__setattr__(
            self,
            "requires_minor_edit",
            bool(self.requires_minor_edit),
        )
        object.__setattr__(self, "feasible", bool(self.feasible))
        norm_alts = tuple(
            DraftStepCandidate.from_obj(alt, default_prefix=f"{sid}_alt_{idx}")
            for idx, alt in enumerate(self.alternatives or ())
        )
        object.__setattr__(self, "alternatives", norm_alts)
        if self.metadata is None:
            object.__setattr__(self, "metadata", {})
        elif isinstance(self.metadata, Mapping):
            object.__setattr__(self, "metadata", dict(self.metadata))
        else:
            raise TypeError(f"DraftStepCandidate[{sid!r}].metadata must be a Mapping")

    @classmethod
    def from_obj(
        cls,
        raw: "DraftStepCandidate | Mapping[str, Any]",
        *,
        default_prefix: str = "alt",
    ) -> "DraftStepCandidate":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"step candidate must be DraftStepCandidate or Mapping, got {type(raw).__name__}")
        raw_id = raw.get("step_id") or raw.get("option_id") or raw.get("candidate_id") or default_prefix
        raw_label = raw.get("action_label") or raw.get("operation") or raw.get("label") or str(raw_id)
        feasible_flag = bool(raw.get("feasible", True))
        for gate_name in STANDARD_STEP_GATES:
            if gate_name in raw and not bool(raw[gate_name]):
                feasible_flag = False
        raw_alts = raw.get("alternatives") or raw.get("fallback_candidates") or ()
        raw_meta = raw.get("metadata") or {}
        return cls(
            step_id=str(raw_id),
            action_label=str(raw_label),
            score=float(raw.get("score", 1.0)),
            requires_minor_edit=bool(raw.get("requires_minor_edit", False)),
            feasible=feasible_flag,
            alternatives=tuple(
                cls.from_obj(a, default_prefix=f"{raw_id}_alt_{i}") for i, a in enumerate(raw_alts)
            ),
            metadata=dict(raw_meta),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "action_label": self.action_label,
            "score": self.score,
            "requires_minor_edit": self.requires_minor_edit,
            "feasible": self.feasible,
            "alternatives": [alt.to_dict() for alt in self.alternatives],
            "metadata": dict(self.metadata),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


@dataclass(frozen=True)
class StepGateCheck:
    """Deterministic pre-commit verification outcome attached to a planned draft step."""

    readback_ok: bool = True
    handoff_ok: bool = True
    feasibility_ok: bool = True
    non_empty_dry_run_ok: bool = True
    step_id: str | None = None
    extra_gates: Mapping[str, bool] = field(default_factory=dict)
    alternatives: tuple[DraftStepCandidate, ...] = ()

    def __post_init__(self) -> None:
        _strict_bool(self.readback_ok, "readback_ok")
        _strict_bool(self.handoff_ok, "handoff_ok")
        _strict_bool(self.feasibility_ok, "feasibility_ok")
        _strict_bool(self.non_empty_dry_run_ok, "non_empty_dry_run_ok")
        if self.step_id is not None:
            sid = str(self.step_id).strip()
            if not sid:
                raise ValueError("StepGateCheck.step_id cannot be blank when provided")
            object.__setattr__(self, "step_id", sid)
        if self.extra_gates is None:
            object.__setattr__(self, "extra_gates", {})
        elif isinstance(self.extra_gates, Mapping):
            cleaned_extra: dict[str, bool] = {}
            for k, v in self.extra_gates.items():
                k_str = str(k).strip()
                if not k_str:
                    raise ValueError("extra_gates keys must be non-empty strings")
                cleaned_extra[k_str] = _strict_bool(v, f"extra_gates[{k_str!r}]")
            object.__setattr__(self, "extra_gates", cleaned_extra)
        else:
            raise TypeError("extra_gates must be a Mapping[str, bool]")
        prefix = self.step_id or "gate_alt"
        norm_alts = tuple(
            DraftStepCandidate.from_obj(alt, default_prefix=f"{prefix}_{idx}")
            for idx, alt in enumerate(self.alternatives or ())
        )
        object.__setattr__(self, "alternatives", norm_alts)

    @property
    def failed_gates(self) -> tuple[str, ...]:
        failed: list[str] = []
        if not self.readback_ok:
            failed.append("readback_ok")
        if not self.handoff_ok:
            failed.append("handoff_ok")
        if not self.feasibility_ok:
            failed.append("feasibility_ok")
        if not self.non_empty_dry_run_ok:
            failed.append("non_empty_dry_run_ok")
        for k in sorted(self.extra_gates.keys()):
            if not self.extra_gates[k]:
                failed.append(k)
        return tuple(failed)

    @property
    def reason_codes(self) -> tuple[str, ...]:
        codes: list[str] = []
        for gate_name in self.failed_gates:
            if gate_name in GATE_REASON_CODES:
                codes.append(GATE_REASON_CODES[gate_name])
            else:
                codes.append(f"EXTRA_GATE_FAILED:{gate_name.upper()}")
        return tuple(codes)

    @property
    def passed(self) -> bool:
        return len(self.failed_gates) == 0

    @classmethod
    def from_obj(
        cls,
        raw: "StepGateCheck | Mapping[str, Any]",
        *,
        default_step_id: str | None = None,
    ) -> "StepGateCheck":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"gate check must be StepGateCheck or Mapping, got {type(raw).__name__}")
        sid = raw.get("step_id", default_step_id)
        raw_extra = dict(raw.get("extra_gates") or {})
        raw_alts = raw.get("alternatives") or raw.get("feasible_alternatives") or ()
        return cls(
            readback_ok=bool(raw.get("readback_ok", True)),
            handoff_ok=bool(raw.get("handoff_ok", True)),
            feasibility_ok=bool(raw.get("feasibility_ok", True)),
            non_empty_dry_run_ok=bool(raw.get("non_empty_dry_run_ok", True)),
            step_id=str(sid) if sid is not None else None,
            extra_gates={str(k): bool(v) for k, v in raw_extra.items()},
            alternatives=tuple(
                DraftStepCandidate.from_obj(a, default_prefix=f"{sid or 'alt'}_{i}")
                for i, a in enumerate(raw_alts)
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "readback_ok": self.readback_ok,
            "handoff_ok": self.handoff_ok,
            "feasibility_ok": self.feasibility_ok,
            "non_empty_dry_run_ok": self.non_empty_dry_run_ok,
            "extra_gates": dict(self.extra_gates),
            "passed": self.passed,
            "failed_gates": list(self.failed_gates),
            "reason_codes": list(self.reason_codes),
            "alternatives": [alt.to_dict() for alt in self.alternatives],
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


@dataclass(frozen=True)
class QuarantinedChoiceCard:
    """Sidelined review card emitted when a planned step fails one or more deterministic gates."""

    step_id: str
    original_action_label: str
    failed_gates: tuple[str, ...]
    reason_codes: tuple[str, ...]
    ranked_alternatives: tuple[DraftStepCandidate, ...]
    needs_operator_input: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "original_action_label": self.original_action_label,
            "failed_gates": list(self.failed_gates),
            "reason_codes": list(self.reason_codes),
            "ranked_alternatives": [alt.to_dict() for alt in self.ranked_alternatives],
            "needs_operator_input": self.needs_operator_input,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


@dataclass(frozen=True)
class DraftPartitionReport:
    """Outcome of partitioning a planned draft into committed clean steps and quarantined cards."""

    committed_clean_steps: tuple[DraftStepCandidate, ...]
    quarantined_choice_cards: tuple[QuarantinedChoiceCard, ...]
    total_planned_steps: int
    committed_count: int
    quarantined_count: int
    needs_operator_input_count: int
    omitted_step_count: int
    clean_commit_share: float
    raw_emission_burden: float
    quarantined_draft_burden: float
    silent_drop_burden: float
    burden_reduction: float
    burden_reduction_pct: float
    burden_reduction_ratio: float
    failed_gate_counts: Mapping[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "committed_clean_steps": [s.to_dict() for s in self.committed_clean_steps],
            "quarantined_choice_cards": [c.to_dict() for c in self.quarantined_choice_cards],
            "total_planned_steps": self.total_planned_steps,
            "committed_count": self.committed_count,
            "quarantined_count": self.quarantined_count,
            "needs_operator_input_count": self.needs_operator_input_count,
            "omitted_step_count": self.omitted_step_count,
            "clean_commit_share": self.clean_commit_share,
            "raw_emission_burden": self.raw_emission_burden,
            "quarantined_draft_burden": self.quarantined_draft_burden,
            "silent_drop_burden": self.silent_drop_burden,
            "burden_reduction": self.burden_reduction,
            "burden_reduction_pct": self.burden_reduction_pct,
            "burden_reduction_ratio": self.burden_reduction_ratio,
            "failed_gate_counts": dict(self.failed_gate_counts),
        }

    def __getitem__(self, key: str) -> Any:
        mapping = {
            "committed_clean_steps": self.committed_clean_steps,
            "quarantined_choice_cards": self.quarantined_choice_cards,
            "total_planned_steps": self.total_planned_steps,
            "committed_count": self.committed_count,
            "quarantined_count": self.quarantined_count,
            "needs_operator_input_count": self.needs_operator_input_count,
            "omitted_step_count": self.omitted_step_count,
            "clean_commit_share": self.clean_commit_share,
            "raw_emission_burden": self.raw_emission_burden,
            "quarantined_draft_burden": self.quarantined_draft_burden,
            "silent_drop_burden": self.silent_drop_burden,
            "burden_reduction": self.burden_reduction,
            "burden_reduction_pct": self.burden_reduction_pct,
            "burden_reduction_ratio": self.burden_reduction_ratio,
            "failed_gate_counts": self.failed_gate_counts,
        }
        return mapping[key]

    def keys(self) -> tuple[str, ...]:
        return (
            "committed_clean_steps",
            "quarantined_choice_cards",
            "total_planned_steps",
            "committed_count",
            "quarantined_count",
            "needs_operator_input_count",
            "omitted_step_count",
            "clean_commit_share",
            "raw_emission_burden",
            "quarantined_draft_burden",
            "silent_drop_burden",
            "burden_reduction",
            "burden_reduction_pct",
            "burden_reduction_ratio",
            "failed_gate_counts",
        )

    def __contains__(self, key: object) -> bool:
        return key in self.keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())


def _normalize_gate_map(
    gate_checks_by_step: Mapping[str, StepGateCheck | Mapping[str, Any]] | Sequence[StepGateCheck | Mapping[str, Any]],
) -> dict[str, StepGateCheck]:
    out: dict[str, StepGateCheck] = {}
    if isinstance(gate_checks_by_step, Mapping):
        for raw_sid, raw_check in gate_checks_by_step.items():
            sid = str(raw_sid).strip()
            if not sid:
                raise ValueError("gate_checks_by_step contains an empty step_id key")
            chk = StepGateCheck.from_obj(raw_check, default_step_id=sid)
            if chk.step_id is not None and chk.step_id != sid:
                raise ValueError(
                    f"gate_checks_by_step key {sid!r} disagrees with check.step_id {chk.step_id!r}"
                )
            out[sid] = chk
        return out

    if isinstance(gate_checks_by_step, Sequence) and not isinstance(gate_checks_by_step, (str, bytes)):
        for idx, raw_check in enumerate(gate_checks_by_step):
            chk = StepGateCheck.from_obj(raw_check)
            if chk.step_id is None:
                raise ValueError(f"gate_checks_by_step[{idx}] sequence entry must specify step_id")
            if chk.step_id in out:
                raise ValueError(f"duplicate step_id in gate_checks_by_step: {chk.step_id!r}")
            out[chk.step_id] = chk
        return out

    raise TypeError("gate_checks_by_step must be a Mapping or Sequence of StepGateCheck")


def _rank_feasible_alternatives(
    step: DraftStepCandidate,
    gate_check: StepGateCheck | None,
    *,
    top_k: int,
) -> tuple[DraftStepCandidate, ...]:
    if top_k <= 0:
        return ()
    pool: list[DraftStepCandidate] = []
    seen_ids: set[str] = set()
    sources: list[DraftStepCandidate] = list(step.alternatives)
    if gate_check is not None:
        sources.extend(gate_check.alternatives)
    for alt in sources:
        if not alt.feasible:
            continue
        dedup_key = f"{alt.step_id}::{alt.action_label}"
        if dedup_key in seen_ids:
            continue
        seen_ids.add(dedup_key)
        pool.append(alt)
    pool.sort(key=lambda c: (-c.score, c.step_id, c.action_label))
    return tuple(pool[:top_k])


def partition_human_draft(
    planned_steps: Sequence[DraftStepCandidate | Mapping[str, Any]],
    gate_checks_by_step: Mapping[str, StepGateCheck | Mapping[str, Any]] | Sequence[StepGateCheck | Mapping[str, Any]],
    *,
    top_k_alternatives: int = 2,
    deletion_penalty: float = 3.0,
    edit_penalty: float = 1.0,
    omission_penalty: float = 1.0,
    choice_card_penalty: float = 0.75,
    omitted_step_count: int = 0,
) -> DraftPartitionReport:
    """Partition planned steps into verified clean commits vs. sidelined quarantine choice cards.

    Every step must clear all attached deterministic gates (``readback_ok``, ``handoff_ok``,
    ``feasibility_ok``, ``non_empty_dry_run_ok``, plus any ``extra_gates``) to enter
    ``committed_clean_steps``. Any step missing a gate check or failing >= 1 gate is
    automatically quarantined into ``quarantined_choice_cards``.
    """
    if isinstance(top_k_alternatives, bool) or not isinstance(top_k_alternatives, int) or top_k_alternatives < 0:
        raise ValueError(f"top_k_alternatives must be an int >= 0, got {top_k_alternatives!r}")
    if isinstance(omitted_step_count, bool) or not isinstance(omitted_step_count, int) or omitted_step_count < 0:
        raise ValueError(f"omitted_step_count must be an int >= 0, got {omitted_step_count!r}")

    del_pen = _non_negative_finite(deletion_penalty, "deletion_penalty")
    ed_pen = _non_negative_finite(edit_penalty, "edit_penalty")
    om_pen = _non_negative_finite(omission_penalty, "omission_penalty")
    card_pen = _non_negative_finite(choice_card_penalty, "choice_card_penalty")

    normalized_steps = [
        DraftStepCandidate.from_obj(raw, default_prefix=f"step_{idx:03d}")
        for idx, raw in enumerate(planned_steps)
    ]
    seen_step_ids: set[str] = set()
    for step in normalized_steps:
        if step.step_id in seen_step_ids:
            raise ValueError(f"duplicate step_id in planned_steps: {step.step_id!r}")
        seen_step_ids.add(step.step_id)

    gate_map = _normalize_gate_map(gate_checks_by_step)

    committed: list[DraftStepCandidate] = []
    quarantined: list[QuarantinedChoiceCard] = []
    failed_gate_counts: dict[str, int] = {g: 0 for g in STANDARD_STEP_GATES}
    non_noop_quarantined_count = 0

    for step in normalized_steps:
        chk = gate_map.get(step.step_id)
        if chk is None:
            # Fail-closed: unverified steps never enter committed_clean_steps.
            failed_gates: tuple[str, ...] = STANDARD_STEP_GATES
            reason_codes: tuple[str, ...] = ("MISSING_GATE_CHECK",)
            for g in STANDARD_STEP_GATES:
                failed_gate_counts[g] = failed_gate_counts.get(g, 0) + 1
            ranked_alts = _rank_feasible_alternatives(step, None, top_k=top_k_alternatives)
            quarantined.append(
                QuarantinedChoiceCard(
                    step_id=step.step_id,
                    original_action_label=step.action_label,
                    failed_gates=failed_gates,
                    reason_codes=reason_codes,
                    ranked_alternatives=ranked_alts,
                    needs_operator_input=(len(ranked_alts) == 0),
                )
            )
            non_noop_quarantined_count += 1
            continue

        step_failed_gates = list(chk.failed_gates)
        step_reason_codes = list(chk.reason_codes)
        if not step.feasible and "feasibility_ok" not in step_failed_gates:
            step_failed_gates.append("feasibility_ok")
            step_reason_codes.append(GATE_REASON_CODES["feasibility_ok"])

        if not step_failed_gates:
            committed.append(step)
        else:
            for g in step_failed_gates:
                failed_gate_counts[g] = failed_gate_counts.get(g, 0) + 1
            if "non_empty_dry_run_ok" not in step_failed_gates:
                non_noop_quarantined_count += 1
            ranked_alts = _rank_feasible_alternatives(step, chk, top_k=top_k_alternatives)
            quarantined.append(
                QuarantinedChoiceCard(
                    step_id=step.step_id,
                    original_action_label=step.action_label,
                    failed_gates=tuple(step_failed_gates),
                    reason_codes=tuple(step_reason_codes),
                    ranked_alternatives=ranked_alts,
                    needs_operator_input=(len(ranked_alts) == 0),
                )
            )

    n_total = len(normalized_steps)
    n_clean = len(committed)
    n_quarantined = len(quarantined)
    n_needs_input = sum(1 for c in quarantined if c.needs_operator_input)
    n_clean_edits = sum(1 for s in committed if s.requires_minor_edit)

    base_clean_burden = n_clean_edits * ed_pen + omitted_step_count * om_pen
    raw_emission_burden = base_clean_burden + n_quarantined * del_pen
    quarantined_draft_burden = base_clean_burden + n_quarantined * card_pen
    silent_drop_burden = base_clean_burden + non_noop_quarantined_count * om_pen

    burden_reduction = raw_emission_burden - quarantined_draft_burden
    if raw_emission_burden > 0.0:
        burden_reduction_ratio = burden_reduction / raw_emission_burden
    else:
        burden_reduction_ratio = 0.0
    burden_reduction_pct = burden_reduction_ratio * 100.0
    clean_commit_share = (n_clean / n_total) if n_total > 0 else 1.0

    return DraftPartitionReport(
        committed_clean_steps=tuple(committed),
        quarantined_choice_cards=tuple(quarantined),
        total_planned_steps=n_total,
        committed_count=n_clean,
        quarantined_count=n_quarantined,
        needs_operator_input_count=n_needs_input,
        omitted_step_count=omitted_step_count,
        clean_commit_share=clean_commit_share,
        raw_emission_burden=raw_emission_burden,
        quarantined_draft_burden=quarantined_draft_burden,
        silent_drop_burden=silent_drop_burden,
        burden_reduction=burden_reduction,
        burden_reduction_pct=burden_reduction_pct,
        burden_reduction_ratio=burden_reduction_ratio,
        failed_gate_counts=failed_gate_counts,
    )


class PrimumNonNocereDraftFilter:
    """Configurable primum-non-nocere human draft filter with formal burden bounds."""

    FORMAT = "specialist-workshop/clean-draft-quarantine-v1"

    def __init__(
        self,
        *,
        top_k_alternatives: int = 2,
        deletion_penalty: float = 3.0,
        edit_penalty: float = 1.0,
        omission_penalty: float = 1.0,
        choice_card_penalty: float = 0.75,
    ) -> None:
        if isinstance(top_k_alternatives, bool) or not isinstance(top_k_alternatives, int) or top_k_alternatives < 0:
            raise ValueError(f"top_k_alternatives must be an int >= 0, got {top_k_alternatives!r}")
        self.top_k_alternatives = int(top_k_alternatives)
        self.deletion_penalty = _non_negative_finite(deletion_penalty, "deletion_penalty")
        self.edit_penalty = _non_negative_finite(edit_penalty, "edit_penalty")
        self.omission_penalty = _non_negative_finite(omission_penalty, "omission_penalty")
        self.choice_card_penalty = _non_negative_finite(choice_card_penalty, "choice_card_penalty")

    def partition(
        self,
        planned_steps: Sequence[DraftStepCandidate | Mapping[str, Any]],
        gate_checks_by_step: Mapping[str, StepGateCheck | Mapping[str, Any]] | Sequence[StepGateCheck | Mapping[str, Any]],
        *,
        omitted_step_count: int = 0,
    ) -> DraftPartitionReport:
        return partition_human_draft(
            planned_steps,
            gate_checks_by_step,
            top_k_alternatives=self.top_k_alternatives,
            deletion_penalty=self.deletion_penalty,
            edit_penalty=self.edit_penalty,
            omission_penalty=self.omission_penalty,
            choice_card_penalty=self.choice_card_penalty,
            omitted_step_count=omitted_step_count,
        )

    def expected_burden_reduction(self, quarantined_count: int) -> float:
        """Exact closed-form burden savings ``|Q| * (deletion_penalty - choice_card_penalty)``."""
        if isinstance(quarantined_count, bool) or not isinstance(quarantined_count, int) or quarantined_count < 0:
            raise ValueError(f"quarantined_count must be an int >= 0, got {quarantined_count!r}")
        return float(quarantined_count) * (self.deletion_penalty - self.choice_card_penalty)

    def strictly_reduces_burden(self) -> bool:
        """Return True iff quarantining every failing step lowers human burden."""
        return self.deletion_penalty > self.choice_card_penalty

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.FORMAT,
            "top_k_alternatives": self.top_k_alternatives,
            "deletion_penalty": self.deletion_penalty,
            "edit_penalty": self.edit_penalty,
            "omission_penalty": self.omission_penalty,
            "choice_card_penalty": self.choice_card_penalty,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PrimumNonNocereDraftFilter":
        fmt = payload.get("format")
        if fmt is not None and fmt != cls.FORMAT:
            raise ValueError(f"unsupported clean draft quarantine format: {fmt!r}")
        return cls(
            top_k_alternatives=int(payload.get("top_k_alternatives", 2)),
            deletion_penalty=float(payload.get("deletion_penalty", 3.0)),
            edit_penalty=float(payload.get("edit_penalty", 1.0)),
            omission_penalty=float(payload.get("omission_penalty", 1.0)),
            choice_card_penalty=float(payload.get("choice_card_penalty", 0.75)),
        )
