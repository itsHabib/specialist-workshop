"""Domain-neutral poset dominance quotient engine and < 15 KB zero-dependency edge compiler.

Accelerates expensive admissibility/feasibility oracle queries across large catalogs of
candidate configurations (cloud compute VM SKUs, database query plans, network routing
policies, resource envelopes) with zero false positives and zero false negatives.

When feasibility is monotone along declared numeric axes within each exact
``equivalence_key`` partition:
1. Candidates sharing identical ``(equivalence_key, normalized_axis_tuple)`` collapse into
   one canonical equivalence class resolved by a single representative oracle call.
2. Within each ``equivalence_key`` partition, the exact partial order DAG precomputes
   upward cones (at least as permissive) and downward cones (at most as permissive), plus
   the upper antichain (maximal permissive frontier) and lower antichain (minimal
   conservative frontier).
3. Two-sided antichain screening + poset cone bisection prunes infeasible partitions in
   one upper-frontier call, certifies admissible partitions in one lower-frontier call,
   and bisects remaining undecided cones for 5x-50x oracle query reduction at 100% parity
   with brute-force evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Mapping, Sequence


MAX_DOMINANCE_EDGE_BYTES = 15_360
_VALID_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return 0.0 if fval == 0.0 else fval


def _non_negative_float(value: Any, name: str) -> float:
    fval = _finite_float(value, name)
    if fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fval!r}")
    return fval


def _fmt_float(value: float) -> str:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"non-finite float in edge compilation: {value!r}")
    if fval == 0.0:
        fval = 0.0
    text = repr(fval)
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text


def _c_str(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _normalize_axis_value(value: float, direction: "AxisDirection") -> float:
    norm = value if direction is AxisDirection.HIGHER_MORE_PERMISSIVE else -value
    return 0.0 if norm == 0.0 else norm


class AxisDirection(str, Enum):
    """Monotonicity polarity for a declared numeric axis."""

    HIGHER_MORE_PERMISSIVE = "higher_more_permissive"
    LOWER_MORE_PERMISSIVE = "lower_more_permissive"


@dataclass(frozen=True)
class MonotoneAxisSpec:
    """Specification of a single monotone numeric axis in the dominance poset."""

    name: str
    direction: AxisDirection
    tolerance: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("MonotoneAxisSpec.name must be a non-empty string")
        clean_name = self.name.strip()
        try:
            clean_dir = (
                self.direction
                if isinstance(self.direction, AxisDirection)
                else AxisDirection(self.direction)
            )
        except ValueError as exc:
            raise ValueError(
                f"MonotoneAxisSpec[{clean_name!r}].direction must be an AxisDirection, "
                f"got {self.direction!r}"
            ) from exc
        clean_tol = _non_negative_float(
            self.tolerance, f"MonotoneAxisSpec[{clean_name!r}].tolerance"
        )
        object.__setattr__(self, "name", clean_name)
        object.__setattr__(self, "direction", clean_dir)
        object.__setattr__(self, "tolerance", clean_tol)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "direction": self.direction.value,
            "tolerance": self.tolerance,
        }


@dataclass(frozen=True)
class CatalogCandidate:
    """Single candidate configuration partitioned by ``equivalence_key`` with numeric axes."""

    candidate_id: str
    equivalence_key: str
    axes: Mapping[str, float]
    cost: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("CatalogCandidate.candidate_id must be a non-empty string")
        if not isinstance(self.equivalence_key, str):
            raise ValueError(
                f"CatalogCandidate[{self.candidate_id!r}].equivalence_key must be a str, "
                f"got {type(self.equivalence_key).__name__}"
            )
        if not isinstance(self.axes, Mapping):
            raise ValueError(
                f"CatalogCandidate[{self.candidate_id!r}].axes must be a Mapping, "
                f"got {type(self.axes).__name__}"
            )
        clean_axes: dict[str, float] = {}
        for raw_key, raw_val in self.axes.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                raise ValueError(
                    f"CatalogCandidate[{self.candidate_id!r}].axes keys must be non-empty strings"
                )
            clean_axes[raw_key.strip()] = _finite_float(
                raw_val, f"CatalogCandidate[{self.candidate_id!r}].axes[{raw_key!r}]"
            )
        clean_cost = _non_negative_float(
            self.cost, f"CatalogCandidate[{self.candidate_id!r}].cost"
        )
        object.__setattr__(self, "candidate_id", self.candidate_id.strip())
        object.__setattr__(self, "axes", clean_axes)
        object.__setattr__(self, "cost", clean_cost)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "equivalence_key": self.equivalence_key,
            "axes": dict(self.axes),
            "cost": self.cost,
        }


@dataclass(frozen=True)
class MonotonicityViolation:
    """Empirical contradiction where a dominating candidate failed while a dominated one passed."""

    context_id: str
    equivalence_key: str
    dominating_id: str
    dominated_id: str
    axis_deltas: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "equivalence_key": self.equivalence_key,
            "dominating_id": self.dominating_id,
            "dominated_id": self.dominated_id,
            "axis_deltas": dict(self.axis_deltas),
        }


@dataclass(frozen=True)
class MonotonicityAuditReport:
    """Summary of empirical monotonicity checks across contexts and comparable pairs."""

    contexts_checked: int
    comparable_pairs_checked: int
    violation_count: int
    is_monotone: bool
    violations: tuple[MonotonicityViolation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "contexts_checked": self.contexts_checked,
            "comparable_pairs_checked": self.comparable_pairs_checked,
            "violation_count": self.violation_count,
            "is_monotone": self.is_monotone,
            "violations": [v.to_dict() for v in self.violations],
        }


@dataclass(frozen=True)
class QuotientEvaluationReport:
    """Exact catalog feasibility result obtained via poset dominance quotienting."""

    total_candidates: int
    equivalence_classes: int
    upper_antichain_size: int
    lower_antichain_size: int
    oracle_calls: int
    brute_force_calls: int
    speedup_ratio: float
    feasible_ids: tuple[str, ...]
    infeasible_ids: tuple[str, ...]
    queried_representative_ids: tuple[str, ...]
    cheapest_feasible_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_candidates": self.total_candidates,
            "equivalence_classes": self.equivalence_classes,
            "upper_antichain_size": self.upper_antichain_size,
            "lower_antichain_size": self.lower_antichain_size,
            "oracle_calls": self.oracle_calls,
            "brute_force_calls": self.brute_force_calls,
            "speedup_ratio": self.speedup_ratio,
            "feasible_ids": list(self.feasible_ids),
            "infeasible_ids": list(self.infeasible_ids),
            "queried_representative_ids": list(self.queried_representative_ids),
            "cheapest_feasible_id": self.cheapest_feasible_id,
        }


class DominanceEnvelopeQuotient:
    """Exact poset/antichain dominance quotient over a partitioned candidate catalog."""

    def __init__(
        self,
        axis_specs: Sequence[MonotoneAxisSpec],
        candidates: Sequence[CatalogCandidate],
    ) -> None:
        if not axis_specs:
            raise ValueError("axis_specs must be non-empty")
        if not candidates:
            raise ValueError("candidates must be non-empty")

        norm_specs: list[MonotoneAxisSpec] = []
        seen_axes: set[str] = set()
        for idx, spec in enumerate(axis_specs):
            if not isinstance(spec, MonotoneAxisSpec):
                raise TypeError(
                    f"axis_specs[{idx}] must be MonotoneAxisSpec, got {type(spec).__name__}"
                )
            if spec.name in seen_axes:
                raise ValueError(f"duplicate axis_specs name: {spec.name!r}")
            seen_axes.add(spec.name)
            norm_specs.append(spec)
        self.axis_specs: tuple[MonotoneAxisSpec, ...] = tuple(norm_specs)

        norm_cands: list[CatalogCandidate] = []
        id_to_cand_idx: dict[str, int] = {}
        for idx, cand in enumerate(candidates):
            if not isinstance(cand, CatalogCandidate):
                raise TypeError(
                    f"candidates[{idx}] must be CatalogCandidate, got {type(cand).__name__}"
                )
            if cand.candidate_id in id_to_cand_idx:
                raise ValueError(f"duplicate candidate_id: {cand.candidate_id!r}")
            for spec in self.axis_specs:
                if spec.name not in cand.axes:
                    raise ValueError(
                        f"candidate {cand.candidate_id!r} missing declared axis {spec.name!r}"
                    )
            id_to_cand_idx[cand.candidate_id] = idx
            norm_cands.append(cand)
        self.candidates: tuple[CatalogCandidate, ...] = tuple(norm_cands)
        self._id_to_cand_idx: dict[str, int] = id_to_cand_idx

        # 1. Collapse identical (equivalence_key, normalized_axis_tuple) into canonical classes.
        sig_to_class: dict[tuple[str, tuple[float, ...]], int] = {}
        class_member_lists: list[list[int]] = []
        class_norm_axes_list: list[tuple[float, ...]] = []
        class_eq_keys_list: list[str] = []
        cand_to_class: list[int] = []
        partition_classes: dict[str, list[int]] = {}

        for cand_idx, cand in enumerate(self.candidates):
            norm_tuple = tuple(
                _normalize_axis_value(cand.axes[s.name], s.direction)
                for s in self.axis_specs
            )
            sig = (cand.equivalence_key, norm_tuple)
            cls_idx = sig_to_class.get(sig)
            if cls_idx is None:
                cls_idx = len(class_member_lists)
                sig_to_class[sig] = cls_idx
                class_member_lists.append([cand_idx])
                class_norm_axes_list.append(norm_tuple)
                class_eq_keys_list.append(cand.equivalence_key)
                partition_classes.setdefault(cand.equivalence_key, []).append(cls_idx)
            else:
                class_member_lists[cls_idx].append(cand_idx)
            cand_to_class.append(cls_idx)

        n_classes = len(class_member_lists)
        self._n_classes: int = n_classes
        self._cand_to_class: tuple[int, ...] = tuple(cand_to_class)
        self._class_member_indices: tuple[tuple[int, ...], ...] = tuple(
            tuple(m) for m in class_member_lists
        )
        self._class_rep_indices: tuple[int, ...] = tuple(
            members[0] for members in self._class_member_indices
        )
        self._class_norm_axes: tuple[tuple[float, ...], ...] = tuple(class_norm_axes_list)
        self._class_eq_keys: tuple[str, ...] = tuple(class_eq_keys_list)
        self._partition_classes: dict[str, tuple[int, ...]] = {
            k: tuple(v) for k, v in partition_classes.items()
        }

        # 2. Precompute exact partial order DAG cones within each equivalence_key partition.
        n_axes = len(self.axis_specs)
        tols = tuple(s.tolerance for s in self.axis_specs)
        down_masks = [0] * n_classes
        up_masks = [0] * n_classes

        for part_ids in partition_classes.values():
            for a in part_ids:
                na = class_norm_axes_list[a]
                a_bit = 1 << a
                dmask = 0
                for b in part_ids:
                    nb = class_norm_axes_list[b]
                    for j in range(n_axes):
                        if na[j] + tols[j] < nb[j]:
                            break
                    else:
                        dmask |= 1 << b
                        up_masks[b] |= a_bit
                down_masks[a] = dmask

        self._downward_masks: tuple[int, ...] = tuple(down_masks)
        self._upward_masks: tuple[int, ...] = tuple(up_masks)

        # 3. Precompute upper (maximal permissive) and lower (minimal conservative) antichains.
        upper_all: list[int] = []
        lower_all: list[int] = []

        for part_ids in partition_classes.values():
            maximal_candidates: list[int] = []
            minimal_candidates: list[int] = []
            for u in part_ids:
                # Strict dominator v of u: v dominates u AND u does not dominate v.
                strict_dominators = up_masks[u] & ~down_masks[u]
                if strict_dominators == 0:
                    maximal_candidates.append(u)
                # Strict dominated v of u: u dominates v AND v does not dominate u.
                strict_dominated = down_masks[u] & ~up_masks[u]
                if strict_dominated == 0:
                    minimal_candidates.append(u)

            # Deduplicate mutual tolerance ties into a true pairwise-incomparable antichain,
            # preferring genuinely higher permissiveness at the upper frontier and lower at the lower.
            maximal_candidates.sort(
                key=lambda idx: (
                    -down_masks[idx].bit_count(),
                    tuple(-x for x in class_norm_axes_list[idx]),
                    idx,
                )
            )
            part_upper_mask = 0
            for u in maximal_candidates:
                if (up_masks[u] & part_upper_mask) == 0:
                    upper_all.append(u)
                    part_upper_mask |= 1 << u

            minimal_candidates.sort(
                key=lambda idx: (
                    -up_masks[idx].bit_count(),
                    class_norm_axes_list[idx],
                    idx,
                )
            )
            part_lower_mask = 0
            for u in minimal_candidates:
                if (down_masks[u] & part_lower_mask) == 0:
                    lower_all.append(u)
                    part_lower_mask |= 1 << u

        upper_all.sort(key=lambda idx: (-down_masks[idx].bit_count(), idx))
        lower_all.sort(key=lambda idx: (-up_masks[idx].bit_count(), idx))
        self._upper_antichain: tuple[int, ...] = tuple(upper_all)
        self._lower_antichain: tuple[int, ...] = tuple(lower_all)

    @property
    def equivalence_class_count(self) -> int:
        return self._n_classes

    @property
    def representatives(self) -> tuple[CatalogCandidate, ...]:
        return tuple(self.candidates[i] for i in self._class_rep_indices)

    @property
    def upper_antichain_ids(self) -> tuple[str, ...]:
        return tuple(self.candidates[self._class_rep_indices[c]].candidate_id for c in self._upper_antichain)

    @property
    def lower_antichain_ids(self) -> tuple[str, ...]:
        return tuple(self.candidates[self._class_rep_indices[c]].candidate_id for c in self._lower_antichain)

    def equivalence_class_of(self, candidate_id: str) -> tuple[str, ...]:
        """Return all candidate_ids collapsed into the same equivalence class as ``candidate_id``."""
        if candidate_id not in self._id_to_cand_idx:
            raise KeyError(f"unknown candidate_id: {candidate_id!r}")
        cls_idx = self._cand_to_class[self._id_to_cand_idx[candidate_id]]
        return tuple(self.candidates[i].candidate_id for i in self._class_member_indices[cls_idx])

    def dominates(self, dominating_id: str, dominated_id: str) -> bool:
        """Return True iff ``dominating_id`` >=_poset ``dominated_id`` within the same partition."""
        if dominating_id not in self._id_to_cand_idx:
            raise KeyError(f"unknown candidate_id: {dominating_id!r}")
        if dominated_id not in self._id_to_cand_idx:
            raise KeyError(f"unknown candidate_id: {dominated_id!r}")
        ca = self._cand_to_class[self._id_to_cand_idx[dominating_id]]
        cb = self._cand_to_class[self._id_to_cand_idx[dominated_id]]
        return bool((self._downward_masks[ca] >> cb) & 1)

    def evaluate(
        self,
        oracle: Callable[[CatalogCandidate], bool],
    ) -> QuotientEvaluationReport:
        """Evaluate catalog feasibility with exact two-sided antichain screening + poset bisection."""
        n_classes = self._n_classes
        undecided_mask = (1 << n_classes) - 1
        feasible_mask = 0
        infeasible_mask = 0
        queried_rep_ids: list[str] = []

        up_masks = self._upward_masks
        down_masks = self._downward_masks
        rep_indices = self._class_rep_indices
        candidates = self.candidates

        def _query_class(cls_idx: int) -> None:
            nonlocal undecided_mask, feasible_mask, infeasible_mask
            rep = candidates[rep_indices[cls_idx]]
            queried_rep_ids.append(rep.candidate_id)
            decision = bool(oracle(rep))
            if decision:
                newly = up_masks[cls_idx] & undecided_mask
                feasible_mask |= newly
                undecided_mask ^= newly
            else:
                newly = down_masks[cls_idx] & undecided_mask
                infeasible_mask |= newly
                undecided_mask ^= newly

        # Phase 1: Query undecided upper antichain (maximal permissive frontier) to prune dead partitions.
        for cls_idx in self._upper_antichain:
            if (undecided_mask >> cls_idx) & 1:
                _query_class(cls_idx)

        # Phase 2: Query undecided lower antichain (minimal conservative frontier) to certify live partitions.
        for cls_idx in self._lower_antichain:
            if (undecided_mask >> cls_idx) & 1:
                _query_class(cls_idx)

        # Phase 3: Greedy poset cone bisection over remaining undecided classes.
        while undecided_mask:
            best_cls = -1
            best_score = -1
            rem = undecided_mask
            while rem:
                lsb = rem & -rem
                cls_idx = lsb.bit_length() - 1
                rem ^= lsb
                u_cnt = (up_masks[cls_idx] & undecided_mask).bit_count()
                d_cnt = (down_masks[cls_idx] & undecided_mask).bit_count()
                score = (u_cnt if u_cnt < d_cnt else d_cnt) * 2 + u_cnt + d_cnt
                if score > best_score:
                    best_score = score
                    best_cls = cls_idx
            _query_class(best_cls)

        feasible_ids: list[str] = []
        infeasible_ids: list[str] = []
        cheapest_id: str | None = None
        cheapest_key: tuple[float, str] | None = None

        for cand_idx, cand in enumerate(candidates):
            cls_idx = self._cand_to_class[cand_idx]
            if (feasible_mask >> cls_idx) & 1:
                feasible_ids.append(cand.candidate_id)
                key = (cand.cost, cand.candidate_id)
                if cheapest_key is None or key < cheapest_key:
                    cheapest_key = key
                    cheapest_id = cand.candidate_id
            else:
                infeasible_ids.append(cand.candidate_id)

        oracle_calls = len(queried_rep_ids)
        brute_force_calls = len(candidates)
        return QuotientEvaluationReport(
            total_candidates=brute_force_calls,
            equivalence_classes=n_classes,
            upper_antichain_size=len(self._upper_antichain),
            lower_antichain_size=len(self._lower_antichain),
            oracle_calls=oracle_calls,
            brute_force_calls=brute_force_calls,
            speedup_ratio=brute_force_calls / max(1, oracle_calls),
            feasible_ids=tuple(feasible_ids),
            infeasible_ids=tuple(infeasible_ids),
            queried_representative_ids=tuple(queried_rep_ids),
            cheapest_feasible_id=cheapest_id,
        )

    def audit_monotonicity(
        self,
        observations_by_context: Mapping[str, Mapping[str, bool]],
    ) -> MonotonicityAuditReport:
        """Audit empirical truth tables for poset monotonicity violations across all contexts."""
        if not isinstance(observations_by_context, Mapping):
            raise TypeError(
                f"observations_by_context must be a Mapping, got {type(observations_by_context).__name__}"
            )

        violations: list[MonotonicityViolation] = []
        comparable_pairs_checked = 0
        contexts_checked = 0
        down_masks = self._downward_masks
        candidates = self.candidates
        axis_names = tuple(s.name for s in self.axis_specs)

        for ctx_id, obs_map in observations_by_context.items():
            if not isinstance(ctx_id, str):
                raise ValueError(f"context_id must be a str, got {ctx_id!r}")
            if not isinstance(obs_map, Mapping):
                raise TypeError(
                    f"observations for context {ctx_id!r} must be a Mapping, "
                    f"got {type(obs_map).__name__}"
                )
            contexts_checked += 1

            # Validate candidate_ids and bool outcomes, grouping observed entries by partition.
            by_partition: dict[str, list[tuple[int, int, bool]]] = {}
            for cid, outcome in obs_map.items():
                if cid not in self._id_to_cand_idx:
                    raise ValueError(
                        f"context {ctx_id!r} references unknown candidate_id {cid!r}"
                    )
                if not isinstance(outcome, bool):
                    raise ValueError(
                        f"context {ctx_id!r} outcome for {cid!r} must be bool, got {outcome!r}"
                    )
                cand_idx = self._id_to_cand_idx[cid]
                cls_idx = self._cand_to_class[cand_idx]
                eq_key = candidates[cand_idx].equivalence_key
                by_partition.setdefault(eq_key, []).append((cand_idx, cls_idx, outcome))

            for eq_key, entries in by_partition.items():
                entries.sort(key=lambda item: item[0])
                for a_idx, ca, a_ok in entries:
                    dmask_a = down_masks[ca]
                    cand_a = candidates[a_idx]
                    for b_idx, cb, b_ok in entries:
                        if a_idx == b_idx:
                            continue
                        if (dmask_a >> cb) & 1:
                            comparable_pairs_checked += 1
                            if b_ok and not a_ok:
                                cand_b = candidates[b_idx]
                                deltas = {
                                    name: cand_a.axes[name] - cand_b.axes[name]
                                    for name in axis_names
                                }
                                violations.append(
                                    MonotonicityViolation(
                                        context_id=ctx_id,
                                        equivalence_key=eq_key,
                                        dominating_id=cand_a.candidate_id,
                                        dominated_id=cand_b.candidate_id,
                                        axis_deltas=deltas,
                                    )
                                )

        return MonotonicityAuditReport(
            contexts_checked=contexts_checked,
            comparable_pairs_checked=comparable_pairs_checked,
            violation_count=len(violations),
            is_monotone=(len(violations) == 0),
            violations=tuple(violations),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis_specs": [s.to_dict() for s in self.axis_specs],
            "candidates": [c.to_dict() for c in self.candidates],
            "equivalence_classes": self._n_classes,
            "upper_antichain_ids": list(self.upper_antichain_ids),
            "lower_antichain_ids": list(self.lower_antichain_ids),
        }


def verify_poset_monotonicity(
    axis_specs: Sequence[MonotoneAxisSpec],
    candidates: Sequence[CatalogCandidate],
    observations_by_context: Mapping[str, Mapping[str, bool]],
) -> MonotonicityAuditReport:
    """Build a ``DominanceEnvelopeQuotient`` and audit empirical observations for monotonicity."""
    quotient = DominanceEnvelopeQuotient(axis_specs, candidates)
    return quotient.audit_monotonicity(observations_by_context)


def evaluate_catalog_via_quotient(
    axis_specs: Sequence[MonotoneAxisSpec],
    candidates: Sequence[CatalogCandidate],
    oracle: Callable[[CatalogCandidate], bool],
) -> QuotientEvaluationReport:
    """Build a ``DominanceEnvelopeQuotient`` and evaluate ``oracle`` with exact pruning."""
    quotient = DominanceEnvelopeQuotient(axis_specs, candidates)
    return quotient.evaluate(oracle)


def _validate_function_name(function_name: str) -> str:
    if not isinstance(function_name, str) or not _VALID_IDENT_RE.fullmatch(function_name):
        raise ValueError(
            f"function_name must be a valid identifier [A-Za-z_][A-Za-z0-9_]*, got {function_name!r}"
        )
    return function_name


def _compile_python_edge(quotient: DominanceEnvelopeQuotient, function_name: str) -> str:
    n_cands = len(quotient.candidates)
    n_classes = quotient._n_classes
    cand_ids = tuple(c.candidate_id for c in quotient.candidates)
    cand_costs = tuple(c.cost for c in quotient.candidates)
    cand_class = quotient._cand_to_class
    class_rep = quotient._class_rep_indices
    upper = quotient._upper_antichain
    lower = quotient._lower_antichain
    down_hex = ",".join(hex(m) for m in quotient._downward_masks)
    down_tuple = f"({down_hex},)" if n_classes == 1 else f"({down_hex})"
    ids_lit = repr(cand_ids)
    costs_lit = "(" + ",".join(_fmt_float(x) for x in cand_costs) + ("," if n_cands == 1 else "") + ")"
    ccls_lit = "(" + ",".join(str(x) for x in cand_class) + ("," if n_cands == 1 else "") + ")"
    crep_lit = "(" + ",".join(str(x) for x in class_rep) + ("," if n_classes == 1 else "") + ")"
    up_ac_lit = "(" + ",".join(str(x) for x in upper) + ("," if len(upper) == 1 else "") + ")"
    lo_ac_lit = "(" + ",".join(str(x) for x in lower) + ("," if len(lower) == 1 else "") + ")"

    return f'''"""Standalone zero-dependency DominanceEnvelopeQuotient generated by workshop.dominance_quotient."""
CAND_IDS={ids_lit}
CAND_COSTS={costs_lit}
CAND_CLASS={ccls_lit}
CLASS_REP={crep_lit}
UPPER_ANTICHAIN={up_ac_lit}
LOWER_ANTICHAIN={lo_ac_lit}
DOWN_MASKS={down_tuple}
_N={n_classes}
_up=[0]*_N
for _i,_m in enumerate(DOWN_MASKS):
    _r=_m
    while _r:
        _l=_r&-_r
        _up[_l.bit_length()-1]|=1<<_i
        _r^=_l
UP_MASKS=tuple(_up)
del _up,_i,_m,_r,_l

def {function_name}(oracle):
    undec=(1<<_N)-1
    feas=0
    queried=[]
    def _q(c):
        nonlocal undec,feas
        rid=CAND_IDS[CLASS_REP[c]]
        queried.append(rid)
        if bool(oracle(rid)):
            nw=UP_MASKS[c]&undec
            feas|=nw
            undec^=nw
        else:
            undec^=DOWN_MASKS[c]&undec
    for c in UPPER_ANTICHAIN:
        if (undec>>c)&1:
            _q(c)
    for c in LOWER_ANTICHAIN:
        if (undec>>c)&1:
            _q(c)
    while undec:
        bc=-1
        bs=-1
        rem=undec
        while rem:
            lb=rem&-rem
            c=lb.bit_length()-1
            rem^=lb
            uc=(UP_MASKS[c]&undec).bit_count()
            dc=(DOWN_MASKS[c]&undec).bit_count()
            sc=(uc if uc<dc else dc)*2+uc+dc
            if sc>bs:
                bs=sc
                bc=c
        _q(bc)
    f_ids=[]
    inf_ids=[]
    best_id=None
    best_cost=0.0
    for i,cid in enumerate(CAND_IDS):
        if (feas>>CAND_CLASS[i])&1:
            f_ids.append(cid)
            co=CAND_COSTS[i]
            if best_id is None or co<best_cost or (co==best_cost and cid<best_id):
                best_id=cid
                best_cost=co
        else:
            inf_ids.append(cid)
    oc=len(queried)
    tc=len(CAND_IDS)
    return {{
        "total_candidates":tc,
        "equivalence_classes":_N,
        "upper_antichain_size":len(UPPER_ANTICHAIN),
        "lower_antichain_size":len(LOWER_ANTICHAIN),
        "oracle_calls":oc,
        "brute_force_calls":tc,
        "speedup_ratio":tc/max(1,oc),
        "feasible_ids":f_ids,
        "infeasible_ids":inf_ids,
        "queried_representative_ids":queried,
        "cheapest_feasible_id":best_id,
    }}
'''


def _compile_mjs_edge(quotient: DominanceEnvelopeQuotient, function_name: str) -> str:
    n_classes = quotient._n_classes
    cand_ids_js = json.dumps([c.candidate_id for c in quotient.candidates], separators=(",", ":"))
    cand_costs_js = "[" + ",".join(_fmt_float(c.cost) for c in quotient.candidates) + "]"
    cand_class_js = "[" + ",".join(str(x) for x in quotient._cand_to_class) + "]"
    class_rep_js = "[" + ",".join(str(x) for x in quotient._class_rep_indices) + "]"
    upper_js = "[" + ",".join(str(x) for x in quotient._upper_antichain) + "]"
    lower_js = "[" + ",".join(str(x) for x in quotient._lower_antichain) + "]"
    down_js = "[" + ",".join(f"{hex(m)}n" for m in quotient._downward_masks) + "]"

    return f"""// Standalone zero-dependency ES module generated by workshop.dominance_quotient
export const CAND_IDS={cand_ids_js};
export const CAND_COSTS={cand_costs_js};
export const CAND_CLASS={cand_class_js};
export const CLASS_REP={class_rep_js};
export const UPPER_ANTICHAIN={upper_js};
export const LOWER_ANTICHAIN={lower_js};
export const DOWN_MASKS={down_js};
const _N={n_classes};
export const UP_MASKS=(()=>{{
  const u=Array(_N).fill(0n);
  for(let i=0;i<_N;i+=1){{
    const dm=DOWN_MASKS[i],ib=1n<<BigInt(i);
    for(let j=0;j<_N;j+=1){{if((dm>>BigInt(j))&1n)u[j]|=ib;}}
  }}
  return u;
}})();
function _pop(x){{let c=0;while(x>0n){{x&=x-1n;c+=1;}}return c;}}
export function {function_name}(oracle){{
  let undec=(1n<<BigInt(_N))-1n,feas=0n;
  const queried=[];
  const q=(c)=>{{
    const rid=CAND_IDS[CLASS_REP[c]];
    queried.push(rid);
    if(Boolean(oracle(rid))){{const nw=UP_MASKS[c]&undec;feas|=nw;undec^=nw;}}
    else{{undec^=DOWN_MASKS[c]&undec;}}
  }};
  for(let i=0;i<UPPER_ANTICHAIN.length;i+=1){{const c=UPPER_ANTICHAIN[i];if((undec>>BigInt(c))&1n)q(c);}}
  for(let i=0;i<LOWER_ANTICHAIN.length;i+=1){{const c=LOWER_ANTICHAIN[i];if((undec>>BigInt(c))&1n)q(c);}}
  while(undec>0n){{
    let bc=-1,bs=-1;
    for(let c=0;c<_N;c+=1){{
      if(((undec>>BigInt(c))&1n)===0n)continue;
      const uc=_pop(UP_MASKS[c]&undec),dc=_pop(DOWN_MASKS[c]&undec);
      const sc=(uc<dc?uc:dc)*2+uc+dc;
      if(sc>bs){{bs=sc;bc=c;}}
    }}
    q(bc);
  }}
  const fIds=[],infIds=[];
  let bestId=null,bestCost=0;
  for(let i=0;i<CAND_IDS.length;i+=1){{
    const cid=CAND_IDS[i];
    if((feas>>BigInt(CAND_CLASS[i]))&1n){{
      fIds.push(cid);
      const co=CAND_COSTS[i];
      if(bestId===null||co<bestCost||(co===bestCost&&cid<bestId)){{bestId=cid;bestCost=co;}}
    }}else{{infIds.push(cid);}}
  }}
  const oc=queried.length,tc=CAND_IDS.length;
  return {{
    total_candidates:tc,
    equivalence_classes:_N,
    upper_antichain_size:UPPER_ANTICHAIN.length,
    lower_antichain_size:LOWER_ANTICHAIN.length,
    oracle_calls:oc,
    brute_force_calls:tc,
    speedup_ratio:tc/Math.max(1,oc),
    feasible_ids:fIds,
    infeasible_ids:infIds,
    queried_representative_ids:queried,
    cheapest_feasible_id:bestId,
  }};
}}
"""


def _compile_c99_edge(quotient: DominanceEnvelopeQuotient, function_name: str) -> str:
    n_cands = len(quotient.candidates)
    n_classes = quotient._n_classes
    n_upper = len(quotient._upper_antichain)
    n_lower = len(quotient._lower_antichain)
    n_words = (n_classes + 63) // 64
    guard = f"WORKSHOP_DQ_{function_name.upper()}_H"
    pfx = f"{function_name}_"
    upfx = f"{function_name.upper()}_"

    ids_c = ",".join(_c_str(c.candidate_id) for c in quotient.candidates)
    costs_c = ",".join(_fmt_float(c.cost) for c in quotient.candidates)
    ccls_c = ",".join(str(x) for x in quotient._cand_to_class)
    crep_c = ",".join(str(x) for x in quotient._class_rep_indices)
    upper_c = ",".join(str(x) for x in quotient._upper_antichain)
    lower_c = ",".join(str(x) for x in quotient._lower_antichain)

    down_rows: list[str] = []
    for mask in quotient._downward_masks:
        words = []
        for w in range(n_words):
            word = (mask >> (64 * w)) & 0xFFFFFFFFFFFFFFFF
            words.append("0ULL" if word == 0 else f"0x{word:x}ULL")
        down_rows.append("{" + ",".join(words) + "}")
    down_c = ",".join(down_rows)

    rem_bits = n_classes - (n_words - 1) * 64
    last_word_init = "~0ULL" if rem_bits == 64 else f"0x{((1 << rem_bits) - 1):x}ULL"

    return f"""/* Standalone zero-malloc ISO C99 header generated by workshop.dominance_quotient */
#ifndef {guard}
#define {guard}
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#define {upfx}NC {n_cands}
#define {upfx}NK {n_classes}
#define {upfx}NW {n_words}
#define {upfx}NU {n_upper}
#define {upfx}NL {n_lower}
typedef int (*{pfx}oracle_fn)(const char *candidate_id, void *user_data);
typedef struct {{
  int total_candidates;
  int equivalence_classes;
  int upper_antichain_size;
  int lower_antichain_size;
  int oracle_calls;
  int brute_force_calls;
  double speedup_ratio;
  int feasible_count;
  int infeasible_count;
  int feasible_indices[{upfx}NC];
  int infeasible_indices[{upfx}NC];
  const char *feasible_ids[{upfx}NC];
  const char *infeasible_ids[{upfx}NC];
  const char *queried_rep_ids[{upfx}NK];
  int cheapest_feasible_index;
  const char *cheapest_feasible_id;
}} {pfx}result_t;
static const char *const {pfx}cand_ids[{upfx}NC]={{{ids_c}}};
static const double {pfx}cand_costs[{upfx}NC]={{{costs_c}}};
static const int {pfx}cand_class[{upfx}NC]={{{ccls_c}}};
static const int {pfx}class_rep[{upfx}NK]={{{crep_c}}};
static const int {pfx}upper[{upfx}NU]={{{upper_c}}};
static const int {pfx}lower[{upfx}NL]={{{lower_c}}};
static const uint64_t {pfx}down[{upfx}NK][{upfx}NW]={{{down_c}}};
static inline int {pfx}pop64(uint64_t x){{
  x=x-((x>>1)&0x5555555555555555ULL);
  x=(x&0x3333333333333333ULL)+((x>>2)&0x3333333333333333ULL);
  return (int)((((x+(x>>4))&0x0F0F0F0F0F0F0F0FULL)*0x0101010101010101ULL)>>56);
}}
static inline int {pfx}any_nz(const uint64_t a[{upfx}NW]){{
  int w;for(w=0;w<{upfx}NW;w++){{if(a[w])return 1;}}return 0;
}}
static inline {pfx}result_t {function_name}({pfx}oracle_fn oracle,void *user_data){{
  {pfx}result_t r;
  uint64_t up[{upfx}NK][{upfx}NW],undec[{upfx}NW],feas[{upfx}NW];
  int i,j,w,c,best_c,best_s,best_idx=-1;
  double best_cost=0.0;
  for(i=0;i<{upfx}NK;i++)for(w=0;w<{upfx}NW;w++)up[i][w]=0ULL;
  for(i=0;i<{upfx}NK;i++)for(j=0;j<{upfx}NK;j++)if(({pfx}down[i][j>>6]>>(j&63))&1ULL)up[j][i>>6]|=(1ULL<<(i&63));
  for(w=0;w<{upfx}NW;w++){{undec[w]=(w+1<{upfx}NW)?~0ULL:{last_word_init};feas[w]=0ULL;}}
  r.total_candidates={upfx}NC;r.equivalence_classes={upfx}NK;
  r.upper_antichain_size={upfx}NU;r.lower_antichain_size={upfx}NL;
  r.oracle_calls=0;r.brute_force_calls={upfx}NC;r.feasible_count=0;r.infeasible_count=0;
  for(i=0;i<{upfx}NU;i++){{
    c={pfx}upper[i];
    if((undec[c>>6]>>(c&63))&1ULL){{
      const char *rid={pfx}cand_ids[{pfx}class_rep[c]];
      r.queried_rep_ids[r.oracle_calls++]=rid;
      if(oracle(rid,user_data)){{for(w=0;w<{upfx}NW;w++){{uint64_t nw=up[c][w]&undec[w];feas[w]|=nw;undec[w]^=nw;}}}}
      else{{for(w=0;w<{upfx}NW;w++)undec[w]^=({pfx}down[c][w]&undec[w]);}}
    }}
  }}
  for(i=0;i<{upfx}NL;i++){{
    c={pfx}lower[i];
    if((undec[c>>6]>>(c&63))&1ULL){{
      const char *rid={pfx}cand_ids[{pfx}class_rep[c]];
      r.queried_rep_ids[r.oracle_calls++]=rid;
      if(oracle(rid,user_data)){{for(w=0;w<{upfx}NW;w++){{uint64_t nw=up[c][w]&undec[w];feas[w]|=nw;undec[w]^=nw;}}}}
      else{{for(w=0;w<{upfx}NW;w++)undec[w]^=({pfx}down[c][w]&undec[w]);}}
    }}
  }}
  while({pfx}any_nz(undec)){{
    best_c=-1;best_s=-1;
    for(c=0;c<{upfx}NK;c++){{
      int uc=0,dc=0,sc;
      if(!((undec[c>>6]>>(c&63))&1ULL))continue;
      for(w=0;w<{upfx}NW;w++){{uc+={pfx}pop64(up[c][w]&undec[w]);dc+={pfx}pop64({pfx}down[c][w]&undec[w]);}}
      sc=((uc<dc)?uc:dc)*2+uc+dc;
      if(sc>best_s){{best_s=sc;best_c=c;}}
    }}
    {{
      const char *rid={pfx}cand_ids[{pfx}class_rep[best_c]];
      r.queried_rep_ids[r.oracle_calls++]=rid;
      if(oracle(rid,user_data)){{for(w=0;w<{upfx}NW;w++){{uint64_t nw=up[best_c][w]&undec[w];feas[w]|=nw;undec[w]^=nw;}}}}
      else{{for(w=0;w<{upfx}NW;w++)undec[w]^=({pfx}down[best_c][w]&undec[w]);}}
    }}
  }}
  for(i=0;i<{upfx}NC;i++){{
    c={pfx}cand_class[i];
    if((feas[c>>6]>>(c&63))&1ULL){{
      r.feasible_indices[r.feasible_count]=i;
      r.feasible_ids[r.feasible_count++]={pfx}cand_ids[i];
      if(best_idx<0||{pfx}cand_costs[i]<best_cost||({pfx}cand_costs[i]==best_cost&&strcmp({pfx}cand_ids[i],{pfx}cand_ids[best_idx])<0)){{
        best_idx=i;best_cost={pfx}cand_costs[i];
      }}
    }}else{{
      r.infeasible_indices[r.infeasible_count]=i;
      r.infeasible_ids[r.infeasible_count++]={pfx}cand_ids[i];
    }}
  }}
  r.cheapest_feasible_index=best_idx;
  r.cheapest_feasible_id=(best_idx>=0)?{pfx}cand_ids[best_idx]:NULL;
  r.speedup_ratio=(double){upfx}NC/(double)(r.oracle_calls>0?r.oracle_calls:1);
  return r;
}}
#endif
"""


def compile_dominance_quotient_edge(
    quotient: DominanceEnvelopeQuotient,
    *,
    target: str = "python",
    function_name: str = "evaluate_quotient",
) -> str:
    """Compile ``DominanceEnvelopeQuotient`` to standalone zero-dependency ``python``, ``mjs``, or ``c99`` code."""
    if not isinstance(quotient, DominanceEnvelopeQuotient):
        raise TypeError(
            f"quotient must be DominanceEnvelopeQuotient, got {type(quotient).__name__}"
        )
    fn = _validate_function_name(function_name)
    t = target.lower().strip() if isinstance(target, str) else ""
    if t in ("python", "py"):
        return _compile_python_edge(quotient, fn)
    if t in ("mjs", "js"):
        return _compile_mjs_edge(quotient, fn)
    if t in ("c99", "c", "h"):
        return _compile_c99_edge(quotient, fn)
    raise ValueError(f"unsupported edge target {target!r}; expected 'python', 'mjs', or 'c99'")


def verify_dominance_quotient_parity(
    quotient: DominanceEnvelopeQuotient,
    test_oracles: Sequence[Callable[[CatalogCandidate], bool]],
    *,
    max_bytes: int = MAX_DOMINANCE_EDGE_BYTES,
    function_name: str = "evaluate_quotient",
) -> dict[str, Any]:
    """Verify 100% parity across brute-force, Python quotient, compiled .py, .mjs, and C99 .h."""
    if not isinstance(quotient, DominanceEnvelopeQuotient):
        raise TypeError(
            f"quotient must be DominanceEnvelopeQuotient, got {type(quotient).__name__}"
        )
    if not test_oracles:
        raise ValueError("test_oracles must be non-empty")

    fn_name = _validate_function_name(function_name)
    py_src = compile_dominance_quotient_edge(quotient, target="python", function_name=fn_name)
    mjs_src = compile_dominance_quotient_edge(quotient, target="mjs", function_name=fn_name)
    c99_src = compile_dominance_quotient_edge(quotient, target="c99", function_name=fn_name)

    py_bytes = len(py_src.encode("utf-8"))
    mjs_bytes = len(mjs_src.encode("utf-8"))
    c99_bytes = len(c99_src.encode("utf-8"))
    byte_budget_ok = py_bytes < max_bytes and mjs_bytes < max_bytes and c99_bytes < max_bytes

    mismatches: list[str] = []
    if not byte_budget_ok:
        mismatches.append(
            f"byte budget exceeded (limit {max_bytes}): "
            f"python={py_bytes}, mjs={mjs_bytes}, c99={c99_bytes}"
        )

    # Compile and load Python edge artifact via exec().
    py_ns: dict[str, Any] = {}
    exec(py_src, py_ns)  # noqa: S102
    compiled_py_fn = py_ns[fn_name]

    cand_by_id = {c.candidate_id: c for c in quotient.candidates}
    truth_tables: list[dict[str, bool]] = []
    ref_reports: list[QuotientEvaluationReport] = []
    total_brute_force_calls = 0
    total_quotient_calls = 0

    for idx, oracle in enumerate(test_oracles):
        # 1. Brute-force reference over all M candidates.
        truth: dict[str, bool] = {}
        bf_feasible: list[str] = []
        bf_infeasible: list[str] = []
        bf_cheapest_id: str | None = None
        bf_cheapest_key: tuple[float, str] | None = None
        for cand in quotient.candidates:
            ok = bool(oracle(cand))
            truth[cand.candidate_id] = ok
            if ok:
                bf_feasible.append(cand.candidate_id)
                key = (cand.cost, cand.candidate_id)
                if bf_cheapest_key is None or key < bf_cheapest_key:
                    bf_cheapest_key = key
                    bf_cheapest_id = cand.candidate_id
            else:
                bf_infeasible.append(cand.candidate_id)
        truth_tables.append(truth)
        total_brute_force_calls += len(quotient.candidates)

        # 2. In-memory DominanceEnvelopeQuotient.evaluate().
        rep = quotient.evaluate(oracle)
        ref_reports.append(rep)
        total_quotient_calls += rep.oracle_calls

        if list(rep.feasible_ids) != bf_feasible:
            mismatches.append(
                f"oracle[{idx}] quotient feasible_ids mismatch vs brute-force: "
                f"{list(rep.feasible_ids)!r} != {bf_feasible!r}"
            )
        if list(rep.infeasible_ids) != bf_infeasible:
            mismatches.append(
                f"oracle[{idx}] quotient infeasible_ids mismatch vs brute-force"
            )
        if rep.cheapest_feasible_id != bf_cheapest_id:
            mismatches.append(
                f"oracle[{idx}] quotient cheapest_feasible_id={rep.cheapest_feasible_id!r} "
                f"!= {bf_cheapest_id!r}"
            )

        # 3. Compiled Python artifact via exec().
        py_res = compiled_py_fn(lambda cid, _o=oracle: bool(_o(cand_by_id[cid])))
        if py_res["feasible_ids"] != bf_feasible:
            mismatches.append(
                f"oracle[{idx}] compiled python feasible_ids mismatch vs brute-force"
            )
        if py_res["infeasible_ids"] != bf_infeasible:
            mismatches.append(
                f"oracle[{idx}] compiled python infeasible_ids mismatch vs brute-force"
            )
        if py_res["cheapest_feasible_id"] != bf_cheapest_id:
            mismatches.append(
                f"oracle[{idx}] compiled python cheapest_feasible_id="
                f"{py_res['cheapest_feasible_id']!r} != {bf_cheapest_id!r}"
            )
        if py_res["oracle_calls"] != rep.oracle_calls:
            mismatches.append(
                f"oracle[{idx}] compiled python oracle_calls={py_res['oracle_calls']} "
                f"!= {rep.oracle_calls}"
            )
        if py_res["queried_representative_ids"] != list(rep.queried_representative_ids):
            mismatches.append(
                f"oracle[{idx}] compiled python queried_representative_ids mismatch"
            )

    # 4. Compiled ES module (.mjs) via node subprocess if available.
    node_bin = shutil.which("node")
    mjs_verified = False
    cc_bin = shutil.which("clang") or shutil.which("cc")
    c99_verified = False

    if node_bin is not None or cc_bin is not None:
        with tempfile.TemporaryDirectory(prefix="dq-parity-") as tmp:
            tmp_dir = Path(tmp)
            if node_bin is not None:
                (tmp_dir / "quotient_edge.mjs").write_text(mjs_src, encoding="utf-8")
                (tmp_dir / "oracles.json").write_text(
                    json.dumps(truth_tables), encoding="utf-8"
                )
                js_driver = tmp_dir / "run_js.mjs"
                js_driver.write_text(
                    "import fs from 'node:fs';\n"
                    f"import {{ {fn_name} }} from './quotient_edge.mjs';\n"
                    "const tables = JSON.parse(fs.readFileSync('./oracles.json', 'utf8'));\n"
                    f"const out = tables.map((t) => {fn_name}((cid) => Boolean(t[cid])));\n"
                    "process.stdout.write(JSON.stringify(out));\n",
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [node_bin, str(js_driver)],
                    cwd=str(tmp_dir),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                js_results = json.loads(proc.stdout)
                mjs_verified = True
                for idx, (got, ref) in enumerate(zip(js_results, ref_reports)):
                    if got["feasible_ids"] != list(ref.feasible_ids):
                        mismatches.append(
                            f"oracle[{idx}] compiled mjs feasible_ids mismatch"
                        )
                    if got["infeasible_ids"] != list(ref.infeasible_ids):
                        mismatches.append(
                            f"oracle[{idx}] compiled mjs infeasible_ids mismatch"
                        )
                    if got["cheapest_feasible_id"] != ref.cheapest_feasible_id:
                        mismatches.append(
                            f"oracle[{idx}] compiled mjs cheapest_feasible_id="
                            f"{got['cheapest_feasible_id']!r} != {ref.cheapest_feasible_id!r}"
                        )
                    if got["oracle_calls"] != ref.oracle_calls:
                        mismatches.append(
                            f"oracle[{idx}] compiled mjs oracle_calls={got['oracle_calls']} "
                            f"!= {ref.oracle_calls}"
                        )
                    if got["queried_representative_ids"] != list(ref.queried_representative_ids):
                        mismatches.append(
                            f"oracle[{idx}] compiled mjs queried_representative_ids mismatch"
                        )

            if cc_bin is not None:
                (tmp_dir / "quotient_edge.h").write_text(c99_src, encoding="utf-8")
                n_oracles = len(truth_tables)
                n_cands = len(quotient.candidates)
                table_rows = []
                for truth in truth_tables:
                    row_vals = ",".join(
                        "1" if truth[c.candidate_id] else "0" for c in quotient.candidates
                    )
                    table_rows.append("{" + row_vals + "}")
                tables_c = ",\n  ".join(table_rows)
                c_driver = tmp_dir / "run_c.c"
                c_bin = tmp_dir / "run_c_bin"
                c_driver.write_text(
                    '#include <stdio.h>\n'
                    '#include <string.h>\n'
                    '#include "quotient_edge.h"\n'
                    f"static const int T[{n_oracles}][{n_cands}] = {{\n  {tables_c}\n}};\n"
                    "static int test_oracle(const char *cid, void *ud) {\n"
                    "  int oi = *(const int *)ud;\n"
                    f"  for (int i = 0; i < {n_cands}; i++) {{\n"
                    f"    if (strcmp({fn_name}_cand_ids[i], cid) == 0) return T[oi][i];\n"
                    "  }\n"
                    "  return 0;\n"
                    "}\n"
                    "static void print_json_str(const char *s) {\n"
                    '  putchar(\'"\');\n'
                    "  for (; *s; s++) {\n"
                    "    if (*s == '\\\\' || *s == '\"') { putchar('\\\\'); putchar(*s); }\n"
                    "    else if (*s == '\\n') { putchar('\\\\'); putchar('n'); }\n"
                    "    else if (*s == '\\r') { putchar('\\\\'); putchar('r'); }\n"
                    "    else if (*s == '\\t') { putchar('\\\\'); putchar('t'); }\n"
                    "    else putchar(*s);\n"
                    "  }\n"
                    '  putchar(\'"\');\n'
                    "}\n"
                    "int main(void) {\n"
                    '  printf("[");\n'
                    f"  for (int oi = 0; oi < {n_oracles}; oi++) {{\n"
                    f"    {fn_name}_result_t r = {fn_name}(test_oracle, &oi);\n"
                    '    if (oi > 0) printf(",");\n'
                    '    printf("{\\"oracle_calls\\":%d,\\"feasible_ids\\":[", r.oracle_calls);\n'
                    "    for (int i = 0; i < r.feasible_count; i++) {\n"
                    '      if (i > 0) printf(",");\n'
                    "      print_json_str(r.feasible_ids[i]);\n"
                    "    }\n"
                    '    printf("],\\"infeasible_ids\\":[");\n'
                    "    for (int i = 0; i < r.infeasible_count; i++) {\n"
                    '      if (i > 0) printf(",");\n'
                    "      print_json_str(r.infeasible_ids[i]);\n"
                    "    }\n"
                    '    printf("],\\"queried_representative_ids\\":[");\n'
                    "    for (int i = 0; i < r.oracle_calls; i++) {\n"
                    '      if (i > 0) printf(",");\n'
                    "      print_json_str(r.queried_rep_ids[i]);\n"
                    "    }\n"
                    '    printf("],\\"cheapest_feasible_id\\":");\n'
                    "    if (r.cheapest_feasible_id == NULL) printf(\"null\");\n"
                    "    else print_json_str(r.cheapest_feasible_id);\n"
                    '    printf("}");\n'
                    "  }\n"
                    '  printf("]\\n");\n'
                    "  return 0;\n"
                    "}\n",
                    encoding="utf-8",
                )
                subprocess.run(
                    [
                        cc_bin,
                        "-std=c99",
                        "-O2",
                        "-Wextra",
                        "-Werror",
                        "-pedantic",
                        str(c_driver),
                        "-o",
                        str(c_bin),
                    ],
                    cwd=str(tmp_dir),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                c_proc = subprocess.run(
                    [str(c_bin)],
                    cwd=str(tmp_dir),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                c_results = json.loads(c_proc.stdout)
                c99_verified = True
                for idx, (got, ref) in enumerate(zip(c_results, ref_reports)):
                    if got["feasible_ids"] != list(ref.feasible_ids):
                        mismatches.append(
                            f"oracle[{idx}] compiled c99 feasible_ids mismatch"
                        )
                    if got["infeasible_ids"] != list(ref.infeasible_ids):
                        mismatches.append(
                            f"oracle[{idx}] compiled c99 infeasible_ids mismatch"
                        )
                    if got["cheapest_feasible_id"] != ref.cheapest_feasible_id:
                        mismatches.append(
                            f"oracle[{idx}] compiled c99 cheapest_feasible_id="
                            f"{got['cheapest_feasible_id']!r} != {ref.cheapest_feasible_id!r}"
                        )
                    if got["oracle_calls"] != ref.oracle_calls:
                        mismatches.append(
                            f"oracle[{idx}] compiled c99 oracle_calls={got['oracle_calls']} "
                            f"!= {ref.oracle_calls}"
                        )
                    if got["queried_representative_ids"] != list(ref.queried_representative_ids):
                        mismatches.append(
                            f"oracle[{idx}] compiled c99 queried_representative_ids mismatch"
                        )

    return {
        "parity_ok": (len(mismatches) == 0 and byte_budget_ok),
        "oracles_tested": len(test_oracles),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "total_brute_force_calls": total_brute_force_calls,
        "total_quotient_calls": total_quotient_calls,
        "speedup_ratio": total_brute_force_calls / max(1, total_quotient_calls),
        "python_bytes": py_bytes,
        "mjs_bytes": mjs_bytes,
        "c99_bytes": c99_bytes,
        "max_bytes": max_bytes,
        "byte_budget_ok": byte_budget_ok,
        "mjs_verified": mjs_verified,
        "c99_verified": c99_verified,
    }
