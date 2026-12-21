"""Self-evaporating oracle wrapper with Occam distillation rungs and drift auto-revert.

``OracleEvaporator`` and ``@evaporate`` wrap an expensive teacher callable,
partitioning incoming ``(state, group_id)`` episodes into open training groups
vs cryptographically sealed holdout groups via ``CryptographicModuloGroupSealer``.
Once open and holdout group counts reach configured minimums:
1. Fits three Occam complexity rungs on **open records only**:
   - ``rung_0_lookup``: direct cell plurality table + ``cegis_repair_policy``
   - ``rung_1_depth3_tree``: axis-aligned Gini tree (depth 3) + ``cegis_repair_policy``
   - ``rung_2_repaired_ensemble``: boosted depth-4 tree committee + ``cegis_repair_policy``
2. Selects the simplest rung clearing open precision, coverage, and raw-state
   ``tier0_invariant`` safety, then spends one pre-registered holdout read via
   ``AdaptiveHoldoutWearTracker`` and ``CryptographicModuloGroupSealer.unseal_once``
   to verify zero raw-state violations, group-level macro precision, minimum
   covered holdout sample count, and ``wear_receipt.passed_bar``.
3. Serves covered in-domain cells locally without calling ``teacher_fn``,
   abstains to ``teacher_fn`` on uncovered or out-of-domain queries, and
   monitors post-promotion anomaly windows against the empirical warmup baseline
   via ``TemporalStepChangeDetector`` for sub-millisecond automatic fallback to
   ``teacher_fn`` under genuine regime shift.
"""

from __future__ import annotations

from collections import Counter, deque
import copy
from dataclasses import asdict, dataclass
from fractions import Fraction
import functools
import hashlib
import itertools
import json
import math
import random
import sys
import types
from typing import Any, Callable, Mapping, Sequence

from .blind_consensus_arbiter import (
    TemporalStepChangeDetector,
    TimeWindowObservation,
    _fisher_exact_p_value,
)
from .cegis_repair import Invariant, Policy, VerifiedEdgePolicy, cegis_repair_policy
from .holdout_wear_budget import AdaptiveHoldoutWearTracker, HoldoutReadRequest
from .proof_carrying_edge import (
    ProofCarryingBundleReport,
    classify_cell_state,
    compile_proof_carrying_bundle,
)
from .rule_prover import CellSpace, MonotoneSpec, normalize_invariant_result
from .sealed_hash_ledger import CryptographicModuloGroupSealer


RUNG_0_LOOKUP = "rung_0_lookup"
RUNG_1_DEPTH3_TREE = "rung_1_depth3_tree"
RUNG_2_REPAIRED_ENSEMBLE = "rung_2_repaired_ensemble"


def _pos_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
    return int(value)


def _prob(value: Any, name: str, *, open_upper: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if open_upper:
        if not (0.0 < fval < 1.0):
            raise ValueError(f"{name} must be in (0, 1), got {value!r}")
    else:
        if not (0.0 < fval <= 1.0):
            raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    return fval


def _canonical_sha256(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _canonical_state_group_id(state: Any) -> str:
    def _norm(val: Any) -> Any:
        if val is None or isinstance(val, (bool, int, str)):
            return val
        if isinstance(val, float):
            if math.isnan(val):
                return {"__float__": "nan"}
            if val == math.inf:
                return {"__float__": "+inf"}
            if val == -math.inf:
                return {"__float__": "-inf"}
            return 0.0 if val == 0.0 else val
        if isinstance(val, Mapping):
            return {str(k): _norm(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
        if isinstance(val, (list, tuple)):
            return [_norm(v) for v in val]
        return {"__type__": type(val).__name__, "repr": repr(val)}

    digest = _canonical_sha256(_norm(state))
    return f"state-grp-{digest[:16]}"


@dataclass(frozen=True)
class EvaporationConfig:
    """Configuration governing group sealing, Occam distillation, and drift fallback."""

    min_open_groups: int = 20
    min_holdout_groups: int = 6
    holdout_modulo: int = 4
    holdout_salt: str = "workshop-evaporate-v1"
    min_cell_support: int = 1
    target_precision: float = 0.95
    min_local_coverage: float = 0.50
    total_holdout_alpha: float = 0.05
    drift_window_size: int = 16
    drift_p_threshold: float = 0.01
    min_covered_holdout_records: int | None = None
    max_warmup_records: int = 10_000

    def __post_init__(self) -> None:
        _pos_int(self.min_open_groups, "min_open_groups", minimum=1)
        _pos_int(self.min_holdout_groups, "min_holdout_groups", minimum=1)
        _pos_int(self.holdout_modulo, "holdout_modulo", minimum=2)
        if not isinstance(self.holdout_salt, str) or not self.holdout_salt.strip():
            raise ValueError("holdout_salt must be a non-empty string")
        _pos_int(self.min_cell_support, "min_cell_support", minimum=1)
        _prob(self.target_precision, "target_precision", open_upper=False)
        _prob(self.min_local_coverage, "min_local_coverage", open_upper=False)
        _prob(self.total_holdout_alpha, "total_holdout_alpha", open_upper=True)
        _pos_int(self.drift_window_size, "drift_window_size", minimum=4)
        _prob(self.drift_p_threshold, "drift_p_threshold", open_upper=True)
        if self.min_covered_holdout_records is None:
            object.__setattr__(
                self,
                "min_covered_holdout_records",
                max(4, int(self.min_holdout_groups)),
            )
        else:
            _pos_int(self.min_covered_holdout_records, "min_covered_holdout_records", minimum=1)
        _pos_int(self.max_warmup_records, "max_warmup_records", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaporationDecision:
    """Per-request routing and decision telemetry from ``OracleEvaporator.decide``."""

    action: str
    source: str
    teacher_called: bool
    active_rung: str | None
    ood_alert: bool
    drift_reverted: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DistillationReceipt:
    """Auditable promotion receipt from Occam rung distillation and holdout check."""

    promoted: bool
    winning_rung: str | None
    rung_evaluations: tuple[dict[str, Any], ...]
    holdout_precision: float
    holdout_coverage: float
    holdout_violations: int
    holdout_alpha_spent: float
    holdout_alpha_remaining: float
    certificate_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "winning_rung": self.winning_rung,
            "rung_evaluations": [dict(item) for item in self.rung_evaluations],
            "holdout_precision": self.holdout_precision,
            "holdout_coverage": self.holdout_coverage,
            "holdout_violations": self.holdout_violations,
            "holdout_alpha_spent": self.holdout_alpha_spent,
            "holdout_alpha_remaining": self.holdout_alpha_remaining,
            "certificate_sha256": self.certificate_sha256,
        }


@dataclass(frozen=True)
class _TreeNode:
    is_leaf: bool
    pred_rank: int
    support: int
    class_probs: tuple[float, ...]
    axis_idx: int = -1
    is_categorical: bool = False
    split_val: int = 0
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None

    def route(self, coords: Sequence[int]) -> "_TreeNode":
        node = self
        while not node.is_leaf:
            c = coords[node.axis_idx]
            go_left = (c == node.split_val) if node.is_categorical else (c <= node.split_val)
            nxt = node.left if go_left else node.right
            if nxt is None:
                break
            node = nxt
        return node


def _weighted_gini(class_weights: Sequence[float], total_weight: float) -> float:
    if total_weight <= 0.0:
        return 0.0
    inv = 1.0 / total_weight
    return 1.0 - sum((w * inv) ** 2 for w in class_weights)


def _fit_gini_tree(
    coords_list: Sequence[tuple[int, ...]],
    labels: Sequence[int],
    weights: Sequence[float],
    *,
    cell_space: CellSpace,
    n_classes: int,
    max_depth: int,
    allowed_axes: Sequence[int] | None = None,
) -> _TreeNode:
    axes_indices = (
        tuple(range(len(cell_space.axes))) if allowed_axes is None else tuple(allowed_axes)
    )

    def build(indices: list[int], depth: int) -> _TreeNode:
        support = len(indices)
        w_totals = [0.0] * n_classes
        raw_counts = [0] * n_classes
        for idx in indices:
            y = labels[idx]
            w_totals[y] += weights[idx]
            raw_counts[y] += 1
        w_sum = sum(w_totals)
        best_rank = max(range(n_classes), key=lambda r: (w_totals[r], raw_counts[r], -r))
        if support > 0:
            probs = tuple(c / support for c in raw_counts)
        else:
            probs = tuple(1.0 if r == 0 else 0.0 for r in range(n_classes))

        parent_gini = _weighted_gini(w_totals, w_sum)
        if depth >= max_depth or support < 2 or parent_gini <= 1e-12:
            return _TreeNode(
                is_leaf=True,
                pred_rank=best_rank,
                support=support,
                class_probs=probs,
            )

        best_gain = 1e-12
        best_split: tuple[int, bool, int, list[int], list[int]] | None = None

        for ax_idx in axes_indices:
            axis = cell_space.axes[ax_idx]
            n_vals = len(axis.values)
            if n_vals < 2:
                continue
            is_cat = axis.kind == "categorical"
            split_candidates = range(n_vals) if is_cat else range(n_vals - 1)
            for s_val in split_candidates:
                left_idx: list[int] = []
                right_idx: list[int] = []
                lw = [0.0] * n_classes
                rw = [0.0] * n_classes
                for idx in indices:
                    c = coords_list[idx][ax_idx]
                    cond = (c == s_val) if is_cat else (c <= s_val)
                    if cond:
                        left_idx.append(idx)
                        lw[labels[idx]] += weights[idx]
                    else:
                        right_idx.append(idx)
                        rw[labels[idx]] += weights[idx]
                if not left_idx or not right_idx:
                    continue
                if support >= 6 and (len(left_idx) < 2 or len(right_idx) < 2):
                    continue
                lw_sum = sum(lw)
                rw_sum = sum(rw)
                child_gini = (
                    (lw_sum / w_sum) * _weighted_gini(lw, lw_sum)
                    + (rw_sum / w_sum) * _weighted_gini(rw, rw_sum)
                )
                gain = parent_gini - child_gini
                if gain > best_gain:
                    best_gain = gain
                    best_split = (ax_idx, is_cat, s_val, left_idx, right_idx)

        if best_split is None:
            return _TreeNode(
                is_leaf=True,
                pred_rank=best_rank,
                support=support,
                class_probs=probs,
            )

        ax_idx, is_cat, s_val, left_idx, right_idx = best_split
        return _TreeNode(
            is_leaf=False,
            pred_rank=best_rank,
            support=support,
            class_probs=probs,
            axis_idx=ax_idx,
            is_categorical=is_cat,
            split_val=s_val,
            left=build(left_idx, depth + 1),
            right=build(right_idx, depth + 1),
        )

    return build(list(range(len(coords_list))), 0)


def _cell_coords_table(cell_space: CellSpace) -> tuple[tuple[int, ...], ...]:
    sizes = [len(ax.values) for ax in cell_space.axes]
    table: list[tuple[int, ...]] = []
    for idx in range(cell_space.cell_count):
        rem = idx
        rev_coords: list[int] = []
        for sz in reversed(sizes):
            rem, pos = divmod(rem, sz)
            rev_coords.append(pos)
        table.append(tuple(reversed(rev_coords)))
    return tuple(table)


@dataclass(frozen=True)
class _FittedRungCandidate:
    rung_name: str
    policy: VerifiedEdgePolicy | None
    covered_cells: frozenset[int]
    open_precision: float
    open_coverage: float
    effective_open_coverage: float
    cv_precision: float
    cv_coverage: float
    cell_space_coverage: float
    eligible: bool

    def summary_dict(self) -> dict[str, Any]:
        return {
            "rung": self.rung_name,
            "verified": self.policy is not None,
            "covered_cell_count": len(self.covered_cells),
            "cell_space_coverage": self.cell_space_coverage,
            "open_precision": self.open_precision,
            "open_coverage": self.open_coverage,
            "cv_precision": self.cv_precision,
            "cv_coverage": self.cv_coverage,
            "effective_open_coverage": self.effective_open_coverage,
            "eligible": self.eligible,
            "certificate_sha256": (
                self.policy.certificate.certificate_sha256 if self.policy is not None else None
            ),
        }


class OracleEvaporator:
    """Self-evaporating teacher wrapper with sealed holdout promotion and drift fallback."""

    def __init__(
        self,
        teacher_fn: Callable[[Mapping[str, Any]], str],
        cell_space: CellSpace,
        action_order: Sequence[str],
        monotone_specs: Sequence[MonotoneSpec] = (),
        tier0_invariant: Invariant | None = None,
        tier0_safe_fallback: Policy | None = None,
        config: EvaporationConfig = EvaporationConfig(),
    ) -> None:
        if not callable(teacher_fn):
            raise TypeError("teacher_fn must be callable")
        if not isinstance(cell_space, CellSpace):
            raise TypeError(f"cell_space must be CellSpace, got {type(cell_space).__name__}")
        if isinstance(action_order, (str, bytes)) or not action_order:
            raise ValueError("action_order must be a non-empty sequence of strings")
        cleaned_actions = tuple(str(a).strip() for a in action_order)
        if any(not a for a in cleaned_actions) or len(set(cleaned_actions)) != len(cleaned_actions):
            raise ValueError("action_order must contain distinct non-empty action names")
        if not isinstance(config, EvaporationConfig):
            raise TypeError(f"config must be EvaporationConfig, got {type(config).__name__}")

        self.teacher_fn = teacher_fn
        self.cell_space = cell_space
        self.action_order = cleaned_actions
        self._action_to_rank = {act: idx for idx, act in enumerate(cleaned_actions)}
        self.monotone_specs = tuple(monotone_specs)
        self.tier0_invariant = tier0_invariant
        self.tier0_safe_fallback = tier0_safe_fallback
        self.config = config

        self._coords_by_cell = _cell_coords_table(cell_space)
        self._sealer = CryptographicModuloGroupSealer(
            salt=config.holdout_salt,
            modulo=config.holdout_modulo,
            sealed_residue=0,
            max_unseals=5,
        )
        self._wear_tracker = AdaptiveHoldoutWearTracker(
            "oracle-evaporator-cohort",
            total_alpha=config.total_holdout_alpha,
            max_reads=5,
            bootstrap_resamples=400,
        )
        self._step_detector = TemporalStepChangeDetector(
            alpha=config.drift_p_threshold,
            two_sided=False,
        )

        self._open_records: list[dict[str, Any]] = []
        self._sealed_records: list[dict[str, Any]] = []
        self._open_groups: set[str] = set()
        self._sealed_groups: set[str] = set()
        self._open_group_counts: Counter[str] = Counter()
        self._sealed_group_counts: Counter[str] = Counter()
        self._warmup_observations: deque[tuple[int, bool]] = deque(
            maxlen=config.max_warmup_records
        )

        self._promoted = False
        self._active_rung: str | None = None
        self._verified_policy: VerifiedEdgePolicy | None = None
        self._covered_cells: frozenset[int] = frozenset()
        self._receipts: list[DistillationReceipt] = []
        self._auto_holdout_spent = False
        self._next_auto_attempt_open_groups = config.min_open_groups
        self._auto_open_attempts = 0

        self._drift_reverted = False
        self._baseline_total = 0
        self._baseline_hard_ood = 0
        self._baseline_abstain_or_ood = 0
        self._drift_obs_count = 0
        self._drift_check_count = 0
        self._anomaly_history: list[int] = []
        self._hard_ood_history: list[int] = []
        self._post_inv_history: list[int] = []

        self._total_calls = 0
        self._teacher_calls = 0
        self._local_edge_calls = 0
        self._post_promo_calls = 0
        self._post_promo_teacher_calls = 0

    @property
    def sealer(self) -> CryptographicModuloGroupSealer:
        return self._sealer

    @property
    def wear_tracker(self) -> AdaptiveHoldoutWearTracker:
        return self._wear_tracker

    @property
    def verified_policy(self) -> VerifiedEdgePolicy | None:
        return self._verified_policy

    @property
    def active_rung(self) -> str | None:
        return None if self._drift_reverted else self._active_rung

    @property
    def drift_reverted(self) -> bool:
        return self._drift_reverted

    @property
    def covered_cells(self) -> frozenset[int]:
        return self._covered_cells

    @property
    def receipts(self) -> tuple[DistillationReceipt, ...]:
        return tuple(self._receipts)

    @property
    def last_receipt(self) -> DistillationReceipt | None:
        return self._receipts[-1] if self._receipts else None

    def _check_tier0_safe(self, raw_state: Any, action: Any) -> tuple[bool, str]:
        """Evaluate ``tier0_invariant`` on ``raw_state``, catching any exception fail-closed."""
        if type(action) is not str or action not in self._action_to_rank:
            return (False, "undeclared_action")
        if self.tier0_invariant is None:
            return (True, "ok")
        try:
            state_copy = dict(raw_state) if isinstance(raw_state, Mapping) else {}
            verdict = self.tier0_invariant(state_copy, action)
            return normalize_invariant_result(verdict)
        except Exception:
            return (False, "tier0_invariant_exception")

    def _is_safe_declared_action(self, state_copy: dict[str, Any], candidate_act: Any) -> bool:
        ok, _ = self._check_tier0_safe(state_copy, candidate_act)
        return ok

    def _call_teacher_safe(self, state: Mapping[str, Any], cell_index: int, ood_alert: bool) -> str:
        _ = (cell_index, ood_alert)
        state_copy = dict(state) if isinstance(state, Mapping) else {}
        action = self.teacher_fn(dict(state_copy))
        if self._is_safe_declared_action(state_copy, action):
            return action

        if self.tier0_safe_fallback is not None:
            fb_action = self.tier0_safe_fallback(dict(state_copy))
            if type(fb_action) is not str or fb_action not in self._action_to_rank:
                raise ValueError(
                    f"tier0_safe_fallback returned undeclared action {fb_action!r}"
                )
            if not self._is_safe_declared_action(state_copy, fb_action):
                raise ValueError(
                    f"tier0_safe_fallback action {fb_action!r} violated tier0_invariant"
                )
            return fb_action

        for candidate_act in self.action_order:
            if self._is_safe_declared_action(state_copy, candidate_act):
                return candidate_act
        raise ValueError(
            "teacher_fn returned an unsafe or undeclared action and zero actions in action_order satisfy tier0_invariant"
        )

    def _append_bounded_record(
        self,
        records_buf: list[dict[str, Any]],
        groups_set: set[str],
        group_counts: Counter[str],
        record: dict[str, Any],
    ) -> None:
        cap = self.config.max_warmup_records
        if len(records_buf) >= cap:
            evicted = records_buf.pop(0)
            old_gid = str(evicted["group_id"])
            group_counts[old_gid] -= 1
            if group_counts[old_gid] <= 0:
                del group_counts[old_gid]
                groups_set.discard(old_gid)
        gid = str(record["group_id"])
        records_buf.append(record)
        group_counts[gid] += 1
        groups_set.add(gid)

    def _prune_raw_state_violating_cells(
        self,
        policy: VerifiedEdgePolicy,
        covered: set[int],
        records: Sequence[Mapping[str, Any]],
    ) -> frozenset[int]:
        if not covered:
            return frozenset()
        unsafe_cells: set[int] = set()
        for rec in records:
            c_idx = int(rec["cell_index"])
            if c_idx not in covered or c_idx in unsafe_cells:
                continue
            pred = policy.evaluate(self.cell_space.cell_at(c_idx))
            raw_st = rec["raw_state"] if "raw_state" in rec else rec["features"]
            ok, _ = self._check_tier0_safe(raw_st, pred)
            if not ok:
                unsafe_cells.add(c_idx)
        return frozenset(covered - unsafe_cells)

    def _fit_rung0_lookup(
        self,
        records: Sequence[Mapping[str, Any]],
        labels: Sequence[int],
        cegis_train: Sequence[dict[str, Any]],
    ) -> tuple[VerifiedEdgePolicy | None, frozenset[int]]:
        n_cells = self.cell_space.cell_count
        n_classes = len(self.action_order)
        by_cell: dict[int, Counter[int]] = {}
        for rec, y in zip(records, labels):
            c_idx = int(rec["cell_index"])
            by_cell.setdefault(c_idx, Counter())[y] += 1

        global_default = Counter(labels).most_common(1)[0][0]
        supported_cells = [
            c_idx
            for c_idx, cnt in sorted(by_cell.items())
            if sum(cnt.values()) >= self.config.min_cell_support
        ]
        reference_cells = supported_cells if supported_cells else sorted(by_cell.keys())
        cell_raw_ranks = [global_default] * n_cells
        for c_idx in range(n_cells):
            if c_idx in by_cell and sum(by_cell[c_idx].values()) >= self.config.min_cell_support:
                counts = by_cell[c_idx]
                cell_raw_ranks[c_idx] = max(
                    range(n_classes),
                    key=lambda r: (counts[r], -r),
                )
            elif reference_cells:
                c_coords = self._coords_by_cell[c_idx]
                nearest = min(
                    reference_cells,
                    key=lambda obs: (
                        sum(abs(a - b) for a, b in zip(c_coords, self._coords_by_cell[obs])),
                        obs,
                    ),
                )
                counts = by_cell[nearest]
                cell_raw_ranks[c_idx] = max(
                    range(n_classes),
                    key=lambda r: (counts[r], -r),
                )

        def raw_lookup(cell: dict[str, Any]) -> str:
            return self.action_order[cell_raw_ranks[self.cell_space.index_of(cell)]]

        safe_inv = (
            (lambda cell, act: self._check_tier0_safe(cell, act))
            if self.tier0_invariant is not None
            else None
        )
        repaired = cegis_repair_policy(
            raw_lookup,
            cegis_train,
            self.cell_space,
            action_order=self.action_order,
            monotone_specs=self.monotone_specs,
            tier0_invariant=safe_inv,
            tier0_safe_fallback=self.tier0_safe_fallback,
        )
        if not repaired.verified or repaired.policy is None:
            return None, frozenset()

        covered: set[int] = set()
        for c_idx, counts in by_cell.items():
            cell_total = sum(counts.values())
            if cell_total < self.config.min_cell_support:
                continue
            rep_action = repaired.policy.evaluate(self.cell_space.cell_at(c_idx))
            rep_rank = self._action_to_rank[rep_action]
            if counts[rep_rank] == cell_total:
                covered.add(c_idx)
        return repaired.policy, self._prune_raw_state_violating_cells(
            repaired.policy, covered, records
        )

    def _fit_single_rung_raw(
        self,
        rung_name: str,
        records: Sequence[Mapping[str, Any]],
    ) -> tuple[VerifiedEdgePolicy | None, frozenset[int]]:
        if not records:
            return None, frozenset()

        n_cells = self.cell_space.cell_count
        n_classes = len(self.action_order)
        coords_list = [self._coords_by_cell[int(r["cell_index"])] for r in records]
        labels = [self._action_to_rank[str(r["action"])] for r in records]
        cegis_train = [
            {"features": dict(r["features"]), "action": str(r["action"])}
            for r in records
        ]
        safe_inv = (
            (lambda cell, act: self._check_tier0_safe(cell, act))
            if self.tier0_invariant is not None
            else None
        )

        if rung_name == RUNG_0_LOOKUP:
            return self._fit_rung0_lookup(records, labels, cegis_train)

        if rung_name == RUNG_1_DEPTH3_TREE:
            uniform_w = [1.0] * len(records)
            tree = _fit_gini_tree(
                coords_list,
                labels,
                uniform_w,
                cell_space=self.cell_space,
                n_classes=n_classes,
                max_depth=3,
            )
            leaves = [tree.route(self._coords_by_cell[c]) for c in range(n_cells)]

            def raw_tree(cell: dict[str, Any]) -> str:
                c_idx = self.cell_space.index_of(cell)
                return self.action_order[leaves[c_idx].pred_rank]

            repaired = cegis_repair_policy(
                raw_tree,
                cegis_train,
                self.cell_space,
                action_order=self.action_order,
                monotone_specs=self.monotone_specs,
                tier0_invariant=safe_inv,
                tier0_safe_fallback=self.tier0_safe_fallback,
            )
            if not repaired.verified or repaired.policy is None:
                return None, frozenset()

            min_leaf_sup = max(2, self.config.min_cell_support)
            covered_tree: set[int] = set()
            for c_idx, leaf in enumerate(leaves):
                if leaf.support < min_leaf_sup:
                    continue
                rep_action = repaired.policy.evaluate(self.cell_space.cell_at(c_idx))
                rep_rank = self._action_to_rank[rep_action]
                if leaf.class_probs[rep_rank] + 1e-12 >= self.config.target_precision:
                    covered_tree.add(c_idx)
            return repaired.policy, self._prune_raw_state_violating_cells(
                repaired.policy, covered_tree, records
            )

        if rung_name == RUNG_2_REPAIRED_ENSEMBLE:
            n_rec = len(records)
            n_axes = len(self.cell_space.axes)
            n_members = 5
            sample_weights = [1.0] * n_rec
            committee: list[_TreeNode] = []

            for m_idx in range(n_members):
                if m_idx == 0:
                    sub_coords = coords_list
                    sub_labels = labels
                    sub_weights = list(sample_weights)
                    allowed_axes = tuple(range(n_axes))
                else:
                    seed_bytes = hashlib.sha256(
                        f"{self.config.holdout_salt}:ens:{m_idx}:{n_rec}".encode("utf-8")
                    ).digest()
                    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))
                    picked = [rng.randrange(n_rec) for _ in range(n_rec)]
                    merged_indices = list(dict.fromkeys([*picked, *range(n_rec)]))
                    sub_coords = [coords_list[i] for i in merged_indices]
                    sub_labels = [labels[i] for i in merged_indices]
                    freq = Counter(picked)
                    sub_weights = [
                        sample_weights[i] * (0.5 + float(freq[i])) for i in merged_indices
                    ]
                    allowed_axes = tuple(range(n_axes))

                member = _fit_gini_tree(
                    sub_coords,
                    sub_labels,
                    sub_weights,
                    cell_space=self.cell_space,
                    n_classes=n_classes,
                    max_depth=4,
                    allowed_axes=allowed_axes,
                )
                committee.append(member)
                for i in range(n_rec):
                    leaf = member.route(coords_list[i])
                    if leaf.pred_rank != labels[i]:
                        sample_weights[i] *= 2.0

            avg_probs_by_cell: list[tuple[float, ...]] = []
            pred_rank_by_cell: list[int] = []
            min_sup_by_cell: list[int] = []
            for c_idx in range(n_cells):
                coords = self._coords_by_cell[c_idx]
                routed = [m.route(coords) for m in committee]
                member_concs = [max(1e-6, sum(p * p for p in lf.class_probs)) for lf in routed]
                conc_total = sum(member_concs)
                probs = tuple(
                    sum(w * lf.class_probs[r] for w, lf in zip(member_concs, routed)) / conc_total
                    for r in range(n_classes)
                )
                avg_probs_by_cell.append(probs)
                best_r = max(range(n_classes), key=lambda r: (probs[r], -r))
                pred_rank_by_cell.append(best_r)
                min_sup_by_cell.append(min(leaf.support for leaf in routed))

            def raw_ensemble(cell: dict[str, Any]) -> str:
                return self.action_order[pred_rank_by_cell[self.cell_space.index_of(cell)]]

            repaired = cegis_repair_policy(
                raw_ensemble,
                cegis_train,
                self.cell_space,
                action_order=self.action_order,
                monotone_specs=self.monotone_specs,
                tier0_invariant=safe_inv,
                tier0_safe_fallback=self.tier0_safe_fallback,
            )
            if not repaired.verified or repaired.policy is None:
                return None, frozenset()

            covered_ens: set[int] = set()
            for c_idx in range(n_cells):
                if min_sup_by_cell[c_idx] < self.config.min_cell_support:
                    continue
                rep_action = repaired.policy.evaluate(self.cell_space.cell_at(c_idx))
                rep_rank = self._action_to_rank[rep_action]
                if avg_probs_by_cell[c_idx][rep_rank] + 1e-12 >= self.config.target_precision:
                    covered_ens.add(c_idx)
            return repaired.policy, self._prune_raw_state_violating_cells(
                repaired.policy, covered_ens, records
            )

        raise ValueError(f"unknown rung {rung_name!r}")

    def _evaluate_rung_on_open(self, rung_name: str) -> _FittedRungCandidate:
        self._sealer.assert_open_only(self._open_records, group_key="group_id")
        policy, raw_covered = self._fit_single_rung_raw(rung_name, self._open_records)
        if policy is None or not self._open_records:
            return _FittedRungCandidate(
                rung_name=rung_name,
                policy=None,
                covered_cells=frozenset(),
                open_precision=0.0,
                open_coverage=0.0,
                effective_open_coverage=0.0,
                cv_precision=0.0,
                cv_coverage=0.0,
                cell_space_coverage=0.0,
                eligible=False,
            )

        covered = self._prune_raw_state_violating_cells(
            policy, set(raw_covered), self._open_records
        )

        cov_count = 0
        ok_count = 0
        for rec in self._open_records:
            c_idx = int(rec["cell_index"])
            if c_idx in covered:
                cov_count += 1
                pred = policy.evaluate(rec["features"])
                raw_st = rec["raw_state"] if "raw_state" in rec else rec["features"]
                inv_ok, _ = self._check_tier0_safe(raw_st, pred)
                if inv_ok and pred == rec["action"]:
                    ok_count += 1
        open_cov = cov_count / len(self._open_records)
        open_prec = (ok_count / cov_count) if cov_count > 0 else 0.0
        cell_space_cov = len(covered) / self.cell_space.cell_count

        # Deterministic open-only group cross-validation to prevent sparse lookup overclaiming
        distinct_groups = sorted({str(r["group_id"]) for r in self._open_records})
        n_folds = min(5, len(distinct_groups))
        cv_raw_violations = 0
        if n_folds >= 3:
            group_to_fold = {g: (idx % n_folds) for idx, g in enumerate(distinct_groups)}
            cv_cov_n = 0
            cv_ok_n = 0
            for fold in range(n_folds):
                train_fold = [
                    r for r in self._open_records if group_to_fold[str(r["group_id"])] != fold
                ]
                val_fold = [
                    r for r in self._open_records if group_to_fold[str(r["group_id"])] == fold
                ]
                if not train_fold or not val_fold:
                    continue
                fold_pol, fold_cov = self._fit_single_rung_raw(rung_name, train_fold)
                if fold_pol is None:
                    continue
                for rec in val_fold:
                    c_idx = int(rec["cell_index"])
                    if c_idx in fold_cov:
                        cv_cov_n += 1
                        pred = fold_pol.evaluate(rec["features"])
                        raw_st = rec["raw_state"] if "raw_state" in rec else rec["features"]
                        inv_ok, _ = self._check_tier0_safe(raw_st, pred)
                        if not inv_ok:
                            cv_raw_violations += 1
                        elif pred == rec["action"]:
                            cv_ok_n += 1
            cv_cov = cv_cov_n / len(self._open_records)
            cv_prec = (cv_ok_n / cv_cov_n) if cv_cov_n > 0 else 0.0
        else:
            cv_cov = open_cov
            cv_prec = open_prec

        full_clean_space = (len(covered) == self.cell_space.cell_count) and (cv_raw_violations == 0)
        effective_cov = 1.0 if full_clean_space else cv_cov
        cv_prec_ok = (cv_prec + 1e-12 >= self.config.target_precision) or full_clean_space
        eligible = (
            cv_raw_violations == 0
            and open_cov + 1e-12 >= self.config.min_local_coverage
            and effective_cov + 1e-12 >= self.config.min_local_coverage
            and open_prec + 1e-12 >= self.config.target_precision
            and cv_prec_ok
        )
        return _FittedRungCandidate(
            rung_name=rung_name,
            policy=policy,
            covered_cells=covered,
            open_precision=open_prec,
            open_coverage=open_cov,
            effective_open_coverage=effective_cov,
            cv_precision=cv_prec,
            cv_coverage=cv_cov,
            cell_space_coverage=cell_space_cov,
            eligible=eligible,
        )

    def distill(self) -> DistillationReceipt | None:
        """Fit Occam rungs on open records and run a single-shot sealed holdout promotion check."""
        if (
            len(self._open_groups) < self.config.min_open_groups
            or len(self._sealed_groups) < self.config.min_holdout_groups
        ):
            return None

        self._sealer.assert_open_only(self._open_records, group_key="group_id")
        self._sealer.assert_sealed_only(self._sealed_records, group_key="group_id")

        rungs = (RUNG_0_LOOKUP, RUNG_1_DEPTH3_TREE, RUNG_2_REPAIRED_ENSEMBLE)
        candidates = [self._evaluate_rung_on_open(r) for r in rungs]
        rung_summaries = tuple(c.summary_dict() for c in candidates)

        winner: _FittedRungCandidate | None = None
        for cand in candidates:
            if cand.eligible and cand.policy is not None:
                winner = cand
                break

        if (
            winner is None
            or winner.policy is None
            or self._wear_tracker.remaining_alpha <= 1e-12
            or self._wear_tracker.reads_used >= self._wear_tracker.max_reads
        ):
            return DistillationReceipt(
                promoted=False,
                winning_rung=None,
                rung_evaluations=rung_summaries,
                holdout_precision=0.0,
                holdout_coverage=0.0,
                holdout_violations=0,
                holdout_alpha_spent=self._wear_tracker.cumulative_alpha_spent,
                holdout_alpha_remaining=self._wear_tracker.remaining_alpha,
                certificate_sha256=None,
            )

        read_seq = self._wear_tracker.reads_used + 1
        prereg_sha256 = _canonical_sha256({
            "read_seq": read_seq,
            "rung": winner.rung_name,
            "certificate_sha256": winner.policy.certificate.certificate_sha256,
            "covered_cells": sorted(winner.covered_cells),
            "target_precision": self.config.target_precision,
            "min_local_coverage": self.config.min_local_coverage,
        })
        arm_id = f"{winner.rung_name}-read-{read_seq}"
        candidate_pol = winner.policy
        candidate_cov = winner.covered_cells

        def _holdout_eval(sealed_batch: list[dict[str, Any]]) -> Mapping[str, Any]:
            covered_n = 0
            correct_n = 0
            violations_n = 0
            group_cov: Counter[str] = Counter()
            group_ok: Counter[str] = Counter()
            for rec in sealed_batch:
                feats = rec["features"]
                raw_st = rec["raw_state"] if "raw_state" in rec else feats
                gid = str(rec["group_id"])
                c_idx = int(rec["cell_index"])
                if c_idx not in candidate_cov:
                    continue
                covered_n += 1
                group_cov[gid] += 1
                pred = candidate_pol.evaluate(feats)
                inv_ok, _ = self._check_tier0_safe(raw_st, pred)
                if not inv_ok:
                    violations_n += 1
                if inv_ok and pred == rec["action"]:
                    correct_n += 1
                    group_ok[gid] += 1
            h_cov = covered_n / len(sealed_batch)
            h_prec = (correct_n / covered_n) if covered_n > 0 else 0.0
            covered_group_precs = [
                group_ok[g] / cov_cnt for g, cov_cnt in sorted(group_cov.items()) if cov_cnt > 0
            ]
            macro_group_prec = (
                sum(covered_group_precs) / len(covered_group_precs)
                if covered_group_precs
                else 0.0
            )
            return {
                "holdout_coverage": h_cov,
                "holdout_precision": h_prec,
                "holdout_macro_group_precision": macro_group_prec,
                "holdout_violations": violations_n,
                "covered_records": covered_n,
                "covered_groups": len(covered_group_precs),
                "total_records": len(sealed_batch),
            }

        unseal_receipt = self._sealer.unseal_once(
            arm_id=arm_id,
            prereg_sha256=prereg_sha256,
            sealed_records=self._sealed_records,
            evaluator_fn=_holdout_eval,
            group_key="group_id",
        )
        self._auto_holdout_spent = True

        # Per-group covered deltas for AdaptiveHoldoutWearTracker sequential alpha-spending receipt
        def _covered_group_deltas(batch: Sequence[Mapping[str, Any]]) -> dict[str, float]:
            grouped: dict[str, list[float]] = {}
            all_gids: set[str] = set()
            for rec in batch:
                gid = str(rec["group_id"])
                all_gids.add(gid)
                c_idx = int(rec["cell_index"])
                if c_idx not in candidate_cov:
                    continue
                pred = candidate_pol.evaluate(rec["features"])
                raw_st = rec["raw_state"] if "raw_state" in rec else rec["features"]
                inv_ok, _ = self._check_tier0_safe(raw_st, pred)
                score = 1.0 if (inv_ok and pred == rec["action"]) else -1.0
                grouped.setdefault(gid, []).append(score)
            if not grouped:
                return {gid: 0.0 for gid in sorted(all_gids)}
            return {g: (sum(vals) / len(vals)) for g, vals in grouped.items()}

        wear_receipt = self._wear_tracker.record_read(
            HoldoutReadRequest(
                read_id=arm_id,
                rule_ids=(winner.rung_name,),
                prereg_sha256=prereg_sha256,
                dev_group_deltas=_covered_group_deltas(self._open_records),
                holdout_group_deltas=_covered_group_deltas(self._sealed_records),
                min_expected_lift=0.0,
            )
        )

        h_prec = float(unseal_receipt.metrics["holdout_precision"])
        h_macro_prec = float(unseal_receipt.metrics["holdout_macro_group_precision"])
        h_cov = float(unseal_receipt.metrics["holdout_coverage"])
        h_viol = int(unseal_receipt.metrics["holdout_violations"])
        covered_records = int(unseal_receipt.metrics["covered_records"])
        covered_groups = int(unseal_receipt.metrics["covered_groups"])

        req_covered_records = max(
            self.config.min_holdout_groups,
            int(self.config.min_covered_holdout_records or self.config.min_holdout_groups),
        )
        req_covered_groups = max(2, (self.config.min_holdout_groups + 1) // 2)

        promoted = (
            h_viol == 0
            and h_cov + 1e-12 >= self.config.min_local_coverage
            and h_prec + 1e-12 >= self.config.target_precision
            and h_macro_prec + 1e-12 >= self.config.target_precision
            and covered_records >= req_covered_records
            and covered_groups >= req_covered_groups
            and wear_receipt.passed_bar is True
        )

        if promoted:
            self._promoted = True
            self._active_rung = winner.rung_name
            self._verified_policy = candidate_pol
            self._covered_cells = candidate_cov
            self._initialize_empirical_drift_baseline(candidate_cov)

        receipt = DistillationReceipt(
            promoted=promoted,
            winning_rung=winner.rung_name if promoted else None,
            rung_evaluations=rung_summaries,
            holdout_precision=h_prec,
            holdout_coverage=h_cov,
            holdout_violations=h_viol,
            holdout_alpha_spent=self._wear_tracker.cumulative_alpha_spent,
            holdout_alpha_remaining=self._wear_tracker.remaining_alpha,
            certificate_sha256=(
                candidate_pol.certificate.certificate_sha256 if promoted else None
            ),
        )
        self._receipts.append(receipt)
        return receipt

    def _initialize_empirical_drift_baseline(self, candidate_cov: frozenset[int]) -> None:
        w_sz = self.config.drift_window_size
        if self._warmup_observations:
            self._baseline_total = len(self._warmup_observations)
            self._baseline_hard_ood = sum(
                1 for _, is_ood in self._warmup_observations if is_ood
            )
            self._baseline_abstain_or_ood = sum(
                1
                for c_idx, is_ood in self._warmup_observations
                if is_ood or (c_idx not in candidate_cov)
            )
        else:
            fallback_recs = (*self._open_records, *self._sealed_records)
            self._baseline_total = max(w_sz, len(fallback_recs))
            self._baseline_hard_ood = 0
            self._baseline_abstain_or_ood = sum(
                1 for r in fallback_recs if int(r["cell_index"]) not in candidate_cov
            )
        self._drift_obs_count = 0
        self._drift_check_count = 0
        self._anomaly_history = []
        self._hard_ood_history = []
        self._post_inv_history = []

    def _confirm_step_change(
        self,
        base_label: str,
        b_tot: int,
        b_anom: int,
        recent_label: str,
        r_tot: int,
        r_anom: int,
        eff_alpha: float,
    ) -> bool:
        if b_tot <= 0 or r_tot <= 0 or r_anom * b_tot <= b_anom * r_tot:
            return False
        p_val = _fisher_exact_p_value(b_tot, b_anom, r_tot, r_anom, two_sided=False)
        if p_val > eff_alpha:
            return False
        report = self._step_detector.detect([
            TimeWindowObservation(base_label, 0, b_tot, b_anom),
            TimeWindowObservation(recent_label, 1, r_tot, r_anom),
        ])
        return report.rate_jump > 0.0 and report.fisher_exact_p_value <= eff_alpha

    def _observe_anomaly_and_check_drift(
        self,
        is_anomaly: bool,
        *,
        hard_ood: bool = False,
        post_inv_failed: bool = False,
    ) -> bool:
        w_sz = self.config.drift_window_size
        min_recent = max(4, w_sz >> 1)

        self._drift_obs_count += 1
        self._anomaly_history.append(1 if is_anomaly else 0)
        self._hard_ood_history.append(1 if hard_ood else 0)
        self._post_inv_history.append(1 if post_inv_failed else 0)

        if len(self._anomaly_history) > w_sz:
            self._anomaly_history = self._anomaly_history[-w_sz:]
        if len(self._hard_ood_history) > w_sz:
            self._hard_ood_history = self._hard_ood_history[-w_sz:]
        if len(self._post_inv_history) > min_recent:
            self._post_inv_history = self._post_inv_history[-min_recent:]

        b_tot = max(1, self._baseline_total)
        b_ood = self._baseline_hard_ood
        b_abs = self._baseline_abstain_or_ood

        # 1. Post-promotion raw-state invariant failure on an allegedly covered cell (baseline = 0)
        if post_inv_failed:
            self._drift_check_count += 1
            eff_alpha = self.config.drift_p_threshold / self._drift_check_count
            if self._confirm_step_change(
                "warmup_inv_baseline",
                max(w_sz, b_tot),
                0,
                "post_promo_inv",
                len(self._post_inv_history),
                sum(self._post_inv_history),
                eff_alpha,
            ):
                self._drift_reverted = True
                return True

        # 2. Immediate consecutive-OOD burst check when warmup had zero OODs
        if (
            b_ood == 0
            and len(self._hard_ood_history) >= min_recent
            and sum(self._hard_ood_history[-min_recent:]) == min_recent
        ):
            self._drift_check_count += 1
            eff_alpha = self.config.drift_p_threshold / self._drift_check_count
            if self._confirm_step_change(
                "warmup_ood_baseline",
                max(w_sz, b_tot),
                0,
                "post_promo_ood_burst",
                min_recent,
                min_recent,
                eff_alpha,
            ):
                self._drift_reverted = True
                return True

        # 3. Initial early half-window check at min_recent against empirical hard-OOD baseline
        if self._drift_obs_count == min_recent:
            a_hard = sum(self._hard_ood_history)
            if a_hard * b_tot > b_ood * min_recent:
                self._drift_check_count += 1
                eff_alpha = self.config.drift_p_threshold / self._drift_check_count
                if self._confirm_step_change(
                    "warmup_ood_baseline",
                    b_tot,
                    b_ood,
                    "post_promo_early_ood",
                    min_recent,
                    a_hard,
                    eff_alpha,
                ):
                    self._drift_reverted = True
                    return True

        # 4. Non-overlapping full-window cadence against empirical warmup baseline
        if self._drift_obs_count % w_sz == 0 and len(self._anomaly_history) == w_sz:
            self._drift_check_count += 1
            eff_alpha = self.config.drift_p_threshold / self._drift_check_count
            a_hard = sum(self._hard_ood_history)
            if self._confirm_step_change(
                "warmup_ood_baseline",
                b_tot,
                b_ood,
                "recent_ood_window",
                w_sz,
                a_hard,
                eff_alpha,
            ):
                self._drift_reverted = True
                return True

            a_abs = sum(self._anomaly_history)
            if self._confirm_step_change(
                "warmup_abstain_baseline",
                b_tot,
                b_abs,
                "recent_abstain_window",
                w_sz,
                a_abs,
                eff_alpha,
            ):
                self._drift_reverted = True
                return True

        return False

    def decide(self, state: Mapping[str, Any], *, group_id: str) -> EvaporationDecision:
        """Serve ``state`` via warmup teacher, evaporated local edge, abstention, or drift fallback."""
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError("group_id must be a non-empty string")
        gid = group_id.strip()
        cell_index, ood_alert = classify_cell_state(self.cell_space, state)

        # Case 1: Drift fallback already latched (< 1 ms direct teacher routing)
        if self._drift_reverted:
            action = self._call_teacher_safe(state, cell_index, ood_alert)
            self._total_calls += 1
            self._teacher_calls += 1
            self._post_promo_calls += 1
            self._post_promo_teacher_calls += 1
            return EvaporationDecision(
                action=action,
                source="teacher_drift_fallback",
                teacher_called=True,
                active_rung=None,
                ood_alert=ood_alert,
                drift_reverted=True,
            )

        # Case 2: Promoted evaporated edge policy active
        if self._promoted and self._verified_policy is not None:
            abstained = ood_alert or (cell_index not in self._covered_cells)
            post_inv_failed = False
            local_action = ""
            if not abstained:
                rep_cell = self.cell_space.cell_at(cell_index)
                local_action = self._verified_policy.evaluate(rep_cell)
                ok, _ = self._check_tier0_safe(state, local_action)
                if not ok:
                    post_inv_failed = True

            anomaly = bool(ood_alert or abstained or post_inv_failed)
            triggered_drift = self._observe_anomaly_and_check_drift(
                anomaly,
                hard_ood=bool(ood_alert),
                post_inv_failed=post_inv_failed,
            )
            self._total_calls += 1
            self._post_promo_calls += 1

            if triggered_drift:
                action = self._call_teacher_safe(state, cell_index, ood_alert)
                self._teacher_calls += 1
                self._post_promo_teacher_calls += 1
                return EvaporationDecision(
                    action=action,
                    source="teacher_drift_fallback",
                    teacher_called=True,
                    active_rung=None,
                    ood_alert=ood_alert,
                    drift_reverted=True,
                )

            if abstained or post_inv_failed:
                action = self._call_teacher_safe(state, cell_index, ood_alert)
                self._teacher_calls += 1
                self._post_promo_teacher_calls += 1
                return EvaporationDecision(
                    action=action,
                    source="teacher_abstain",
                    teacher_called=True,
                    active_rung=self._active_rung,
                    ood_alert=ood_alert,
                    drift_reverted=False,
                )

            self._local_edge_calls += 1
            return EvaporationDecision(
                action=local_action,
                source="evaporated_edge",
                teacher_called=False,
                active_rung=self._active_rung,
                ood_alert=False,
                drift_reverted=False,
            )

        # Case 3: Warmup on teacher calls + strict open vs sealed modulo episode routing
        action = self._call_teacher_safe(state, cell_index, ood_alert)
        self._total_calls += 1
        self._teacher_calls += 1

        if not self._auto_holdout_spent:
            self._warmup_observations.append((cell_index, bool(ood_alert)))

            if not ood_alert:
                canonical_features = self.cell_space.cell_at(cell_index)
                if isinstance(state, Mapping):
                    try:
                        raw_copy = copy.deepcopy(dict(state))
                    except Exception:
                        raw_copy = dict(state)
                else:
                    raw_copy = {}
                record = {
                    "group_id": gid,
                    "features": canonical_features,
                    "raw_state": raw_copy,
                    "cell_index": cell_index,
                    "action": action,
                }
                if self._sealer.is_sealed(gid):
                    self._append_bounded_record(
                        self._sealed_records,
                        self._sealed_groups,
                        self._sealed_group_counts,
                        record,
                    )
                else:
                    self._append_bounded_record(
                        self._open_records,
                        self._open_groups,
                        self._open_group_counts,
                        record,
                    )

                if (
                    not self._auto_holdout_spent
                    and self._auto_open_attempts < 8
                    and len(self._open_groups) >= self._next_auto_attempt_open_groups
                    and len(self._sealed_groups) >= self.config.min_holdout_groups
                ):
                    cur_open = len(self._open_groups)
                    self._auto_open_attempts += 1
                    step_inc = max(4, self.config.min_open_groups // 2, cur_open // 2)
                    self._next_auto_attempt_open_groups = cur_open + step_inc
                    self.distill()

        return EvaporationDecision(
            action=action,
            source="teacher_warmup",
            teacher_called=True,
            active_rung=self.active_rung,
            ood_alert=ood_alert,
            drift_reverted=False,
        )

    def metrics(self) -> dict[str, Any]:
        """Return live teacher call evaporation, active rung, drift, and holdout alpha metrics."""
        total = self._total_calls
        post_total = self._post_promo_calls
        return {
            "total_calls": total,
            "teacher_calls": self._teacher_calls,
            "local_edge_calls": self._local_edge_calls,
            "teacher_call_rate": (self._teacher_calls / total) if total > 0 else 0.0,
            "evaporated_share": (self._local_edge_calls / total) if total > 0 else 0.0,
            "post_promotion_calls": post_total,
            "post_promotion_teacher_calls": self._post_promo_teacher_calls,
            "post_promotion_teacher_call_rate": (
                (self._post_promo_teacher_calls / post_total) if post_total > 0 else 0.0
            ),
            "active_rung": self.active_rung,
            "promoted": self._promoted,
            "drift_reverted": self._drift_reverted,
            "holdout_alpha_spent": self._wear_tracker.cumulative_alpha_spent,
            "holdout_alpha_remaining": self._wear_tracker.remaining_alpha,
            "open_groups": len(self._open_groups),
            "holdout_groups": len(self._sealed_groups),
            "certificate_sha256": (
                self._verified_policy.certificate.certificate_sha256
                if self._verified_policy is not None
                else None
            ),
        }

    def _verify_bundle_cell_completeness(self) -> None:
        """Ensure ``tier0_invariant`` has no sub-cell splits undeclared in ``cell_space`` before static export."""
        assert self._verified_policy is not None
        if self.tier0_invariant is None:
            return

        from workshop.ast_xray import _PythonFeatureHarvester, _locate_callable_context

        try:
            inv_node, inv_consts, inv_helpers, inv_rt_helpers, inv_ns, inv_path = _locate_callable_context(
                self.tier0_invariant,
                None,
            )
            inv_harvester = _PythonFeatureHarvester(inv_helpers, inv_rt_helpers, inv_path, inv_ns)
            inv_harvester.harvest_root(inv_node, inv_consts, only_first_param_container=True)
        except (OSError, TypeError, ValueError, SyntaxError) as exc:
            raise ValueError(
                "cannot export standalone bundle: tier0_invariant source cannot be statically verified for sub-cell splits"
            ) from exc

        if inv_harvester.unharvested_conditions:
            raise ValueError(
                "cannot export standalone bundle: tier0_invariant contains unharvested conditions "
                f"{tuple(inv_harvester.unharvested_conditions)!r}"
            )

        axis_by_name = {ax.name: ax for ax in self.cell_space.axes}
        for feat_name, acc in inv_harvester.accumulators.items():
            if feat_name not in axis_by_name:
                raise ValueError(
                    f"cannot export standalone bundle: tier0_invariant references unmodeled feature {feat_name!r}"
                )
            ax = axis_by_name[feat_name]
            if ax.kind == "numeric":
                assert ax.lo is not None and ax.hi is not None
                lo_exact = Fraction(ax.lo)
                hi_exact = Fraction(ax.hi)
                declared_exact = {Fraction(v) for v in (ax.lo, *ax.thresholds, ax.hi)}
                raw_num_checks: list[Any] = list(acc.numeric_thresholds)
                if acc.boolean_seen:
                    raw_num_checks.append(0)
                for num_t in raw_num_checks:
                    nt_exact = Fraction(num_t)
                    if lo_exact < nt_exact < hi_exact and nt_exact not in declared_exact:
                        raise ValueError(
                            f"cannot export standalone bundle: tier0_invariant uses sub-cell threshold "
                            f"{num_t!r} on axis {feat_name!r} not declared in cell_space"
                        )
                # Static int-vs-float comparison equivalence across all integer coordinates on this axis
                sorted_decl = sorted(declared_exact)
                int_candidates: list[int] = [int(f_v) for f_v in sorted_decl if f_v.denominator == 1]
                for idx_b in range(len(sorted_decl) - 1):
                    f_l, f_r = sorted_decl[idx_b], sorted_decl[idx_b + 1]
                    i_l = (f_l.numerator // f_l.denominator) + 1
                    i_r = -((-f_r.numerator) // f_r.denominator) - 1
                    if f_l < i_l < f_r:
                        int_candidates.append(i_l)
                    if f_l < i_r < f_r:
                        int_candidates.append(i_r)
                for i_cand in int_candidates:
                    f_cand = float(i_cand)
                    if Fraction(f_cand) != Fraction(i_cand):
                        continue
                    for probe_fn, probe_target in getattr(acc, "affine_probes", ()):
                        try:
                            v_int = probe_fn(i_cand)
                            v_flt = probe_fn(f_cand)
                            c_int = -1 if v_int < probe_target else (0 if v_int == probe_target else 1)
                            c_flt = -1 if v_flt < probe_target else (0 if v_flt == probe_target else 1)
                        except Exception as exc:
                            raise ValueError(
                                f"cannot export standalone bundle: tier0_invariant probe raised on axis {feat_name!r}"
                            ) from exc
                        if c_int != c_flt:
                            raise ValueError(
                                f"cannot export standalone bundle: tier0_invariant distinguishes int({i_cand}) "
                                f"from float({f_cand}) on axis {feat_name!r}"
                            )
            elif ax.kind == "categorical":
                cat_checks = set(acc.string_values)
                if acc.boolean_seen:
                    cat_checks.add("")
                for s_val in sorted(cat_checks):
                    if s_val not in ax.values:
                        raise ValueError(
                            f"cannot export standalone bundle: tier0_invariant checks category {s_val!r} "
                            f"on axis {feat_name!r} not declared in cell_space"
                        )

        # Dynamic sub-cell interior and exact-integer boundary probe across all cells as defense-in-depth
        sorted_bounds_by_axis: dict[str, list[Any]] = {}
        bound_fracs_by_axis: dict[str, set[Fraction]] = {}
        for ax in self.cell_space.axes:
            if ax.kind == "numeric":
                assert ax.lo is not None and ax.hi is not None
                uniq_b = sorted({ax.lo, *ax.thresholds, ax.hi}, key=Fraction)
                sorted_bounds_by_axis[ax.name] = uniq_b
                bound_fracs_by_axis[ax.name] = {Fraction(v) for v in uniq_b}

        for c_idx in range(self.cell_space.cell_count):
            rep_cell = self.cell_space.cell_at(c_idx)
            chosen = self._verified_policy.evaluate(rep_cell)
            joint_lo_int_state = dict(rep_cell)
            joint_hi_int_state = dict(rep_cell)
            joint_lo_flt_state = dict(rep_cell)
            joint_hi_flt_state = dict(rep_cell)
            has_joint_lo_int = False
            has_joint_hi_int = False
            has_joint_flt = False
            corner_axes: list[tuple[str, tuple[Any, ...]]] = []

            for ax in self.cell_space.axes:
                if ax.kind != "numeric":
                    continue
                rep_val = rep_cell[ax.name]
                f_rep = Fraction(rep_val)
                if f_rep in bound_fracs_by_axis[ax.name]:
                    if f_rep.denominator == 1:
                        int_b = int(f_rep)
                        flt_b = float(f_rep)
                        joint_lo_int_state[ax.name] = int_b
                        joint_hi_int_state[ax.name] = int_b
                        joint_lo_flt_state[ax.name] = flt_b
                        joint_hi_flt_state[ax.name] = flt_b
                        has_joint_lo_int = True
                        has_joint_hi_int = True
                        has_joint_flt = True
                        if ax.name in inv_harvester.accumulators:
                            corner_axes.append((ax.name, (flt_b, int_b)))
                        for alt_b in (int_b, flt_b):
                            probe_state = dict(rep_cell)
                            probe_state[ax.name] = alt_b
                            ok, reason = self._check_tier0_safe(probe_state, chosen)
                            if not ok:
                                raise ValueError(
                                    f"cannot export standalone bundle: boundary representation state {probe_state!r} "
                                    f"violates tier0_invariant ({reason})"
                                )
                else:
                    uniq_b = sorted_bounds_by_axis[ax.name]
                    left_b = uniq_b[0]
                    right_b = uniq_b[-1]
                    for b_i in range(len(uniq_b) - 1):
                        if Fraction(uniq_b[b_i]) < f_rep < Fraction(uniq_b[b_i + 1]):
                            left_b = uniq_b[b_i]
                            right_b = uniq_b[b_i + 1]
                            break
                    f_lo = Fraction(left_b)
                    f_hi = Fraction(right_b)
                    lo_int_inside = (f_lo.numerator // f_lo.denominator) + 1
                    hi_int_inside = -((-f_hi.numerator) // f_hi.denominator) - 1
                    lo_flt_inside = math.nextafter(float(left_b), float(right_b))
                    hi_flt_inside = math.nextafter(float(right_b), float(left_b))
                    axis_extremes: list[Any] = []
                    if left_b < lo_int_inside < right_b:
                        joint_lo_int_state[ax.name] = lo_int_inside
                        has_joint_lo_int = True
                        axis_extremes.append(lo_int_inside)
                    elif left_b < lo_flt_inside < right_b:
                        axis_extremes.append(lo_flt_inside)
                    if left_b < hi_int_inside < right_b:
                        joint_hi_int_state[ax.name] = hi_int_inside
                        has_joint_hi_int = True
                        if hi_int_inside not in axis_extremes:
                            axis_extremes.append(hi_int_inside)
                    elif left_b < hi_flt_inside < right_b:
                        if hi_flt_inside not in axis_extremes:
                            axis_extremes.append(hi_flt_inside)
                    if axis_extremes and ax.name in inv_harvester.accumulators:
                        corner_axes.append((ax.name, tuple(axis_extremes)))
                    if left_b < lo_flt_inside < right_b and left_b < hi_flt_inside < right_b:
                        joint_lo_flt_state[ax.name] = lo_flt_inside
                        joint_hi_flt_state[ax.name] = hi_flt_inside
                        has_joint_flt = True
                    probes: list[Any] = [
                        left_b + (right_b - left_b) * 0.25,
                        left_b + (right_b - left_b) * 0.75,
                        lo_flt_inside,
                        hi_flt_inside,
                        lo_int_inside,
                        hi_int_inside,
                    ]
                    for p_val in probes:
                        if left_b < p_val < right_b:
                            probe_state = dict(rep_cell)
                            probe_state[ax.name] = p_val
                            ok, reason = self._check_tier0_safe(probe_state, chosen)
                            if not ok:
                                raise ValueError(
                                    f"cannot export standalone bundle: sub-cell state {probe_state!r} "
                                    f"violates tier0_invariant ({reason})"
                                )

            for active_flag, joint_state in (
                (has_joint_lo_int, joint_lo_int_state),
                (has_joint_hi_int, joint_hi_int_state),
                (has_joint_flt, joint_lo_flt_state),
                (has_joint_flt, joint_hi_flt_state),
            ):
                if active_flag:
                    ok, reason = self._check_tier0_safe(joint_state, chosen)
                    if not ok:
                        raise ValueError(
                            f"cannot export standalone bundle: joint sub-cell state {joint_state!r} "
                            f"violates tier0_invariant ({reason})"
                        )
            if 2 <= len(corner_axes) <= 6:
                axis_names = [item[0] for item in corner_axes]
                for combo in itertools.product(*(item[1] for item in corner_axes)):
                    corner_state = dict(rep_cell)
                    for a_name, c_val in zip(axis_names, combo):
                        corner_state[a_name] = c_val
                    ok, reason = self._check_tier0_safe(corner_state, chosen)
                    if not ok:
                        raise ValueError(
                            f"cannot export standalone bundle: joint corner state {corner_state!r} "
                            f"violates tier0_invariant ({reason})"
                        )

    def export_bundle(
        self,
        out_dir: Any,
        *,
        targets: Sequence[str] = ("py", "mjs", "go", "c"),
        stem: str = "edge_policy",
        go_module: str = "example.com/edgepolicy",
        package_name: str = "edgepolicy",
    ) -> ProofCarryingBundleReport:
        """Export the promoted ``VerifiedEdgePolicy`` into a 4-target proof-carrying bundle."""
        if self._verified_policy is None:
            raise RuntimeError("cannot export proof-carrying bundle before promotion")
        self._verify_bundle_cell_completeness()
        return compile_proof_carrying_bundle(
            self._verified_policy,
            out_dir,
            targets=targets,
            stem=stem,
            go_module=go_module,
            package_name=package_name,
            drift_p_threshold=self.config.drift_p_threshold,
        )


class _EvaporatedCallable:
    """Callable teacher wrapper created by ``@evaporate``."""

    def __init__(self, evaporator: OracleEvaporator, teacher_fn: Callable[[Mapping[str, Any]], str]) -> None:
        self.evaporator = evaporator
        functools.update_wrapper(self, teacher_fn)

    def _resolve_group_id(self, state: Mapping[str, Any], group_id: str | None) -> str:
        if group_id is not None:
            return group_id
        if isinstance(state, Mapping) and "group_id" in state and state["group_id"] is not None:
            return str(state["group_id"])
        return _canonical_state_group_id(state)

    def decide(
        self,
        state: Mapping[str, Any],
        *,
        group_id: str | None = None,
    ) -> EvaporationDecision:
        gid = self._resolve_group_id(state, group_id)
        return self.evaporator.decide(state, group_id=gid)

    def __call__(self, state: Mapping[str, Any], *, group_id: str | None = None) -> str:
        return self.decide(state, group_id=group_id).action

    def metrics(self) -> dict[str, Any]:
        return self.evaporator.metrics()

    def export_bundle(
        self,
        out_dir: Any,
        *,
        targets: Sequence[str] = ("py", "mjs", "go", "c"),
        stem: str = "edge_policy",
        go_module: str = "example.com/edgepolicy",
        package_name: str = "edgepolicy",
    ) -> ProofCarryingBundleReport:
        return self.evaporator.export_bundle(
            out_dir,
            targets=targets,
            stem=stem,
            go_module=go_module,
            package_name=package_name,
        )


def evaporate(
    teacher_fn: Callable[[Mapping[str, Any]], str] | None = None,
    *,
    cell_space: CellSpace,
    action_order: Sequence[str],
    monotone_specs: Sequence[MonotoneSpec] = (),
    tier0_invariant: Invariant | None = None,
    tier0_safe_fallback: Policy | None = None,
    config: EvaporationConfig = EvaporationConfig(),
) -> Any:
    """Decorate or wrap ``teacher_fn(state)`` into a self-evaporating edge policy callable."""

    def _decorate(fn: Callable[[Mapping[str, Any]], str]) -> _EvaporatedCallable:
        engine = OracleEvaporator(
            fn,
            cell_space=cell_space,
            action_order=action_order,
            monotone_specs=monotone_specs,
            tier0_invariant=tier0_invariant,
            tier0_safe_fallback=tier0_safe_fallback,
            config=config,
        )
        return _EvaporatedCallable(engine, fn)

    if teacher_fn is not None:
        return _decorate(teacher_fn)
    return _decorate


class _CallableEvaporateModule(types.ModuleType):
    """Keep ``from workshop import evaporate`` callable after submodule loading."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return evaporate(*args, **kwargs)


sys.modules[__name__].__class__ = _CallableEvaporateModule

