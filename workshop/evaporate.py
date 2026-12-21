"""Self-evaporating oracle wrapper with Occam distillation rungs and drift auto-revert.

``OracleEvaporator`` and ``@evaporate`` wrap an expensive teacher callable,
partitioning incoming ``(state, group_id)`` episodes into open training groups
vs cryptographically sealed holdout groups via ``CryptographicModuloGroupSealer``.
Once open and holdout group counts reach configured minimums:
1. Fits three Occam complexity rungs on **open records only**:
   - ``rung_0_lookup``: direct cell plurality table + ``cegis_repair_policy``
   - ``rung_1_depth3_tree``: axis-aligned Gini tree (depth 3) + ``cegis_repair_policy``
   - ``rung_2_repaired_ensemble``: boosted depth-4 tree committee + ``cegis_repair_policy``
2. Selects the simplest rung clearing open precision and coverage, then spends
   one pre-registered holdout read via ``AdaptiveHoldoutWearTracker`` and
   ``CryptographicModuloGroupSealer.unseal_once`` to verify zero violations plus
   target holdout precision and coverage.
3. Serves covered in-domain cells locally without calling ``teacher_fn``,
   abstains to ``teacher_fn`` on uncovered or out-of-domain queries, and
   monitors rolling anomaly windows via ``TemporalStepChangeDetector`` for
   sub-millisecond automatic fallback to ``teacher_fn`` under regime shift.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import functools
import hashlib
import json
import math
import random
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

        self._promoted = False
        self._active_rung: str | None = None
        self._verified_policy: VerifiedEdgePolicy | None = None
        self._covered_cells: frozenset[int] = frozenset()
        self._receipts: list[DistillationReceipt] = []
        self._auto_holdout_spent = False
        self._last_open_attempt_groups = 0

        self._drift_reverted = False
        self._anomaly_history: list[int] = []
        self._hard_ood_history: list[int] = []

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

    def _is_safe_declared_action(self, state_copy: dict[str, Any], candidate_act: Any) -> bool:
        if type(candidate_act) is not str or candidate_act not in self._action_to_rank:
            return False
        if self.tier0_invariant is None:
            return True
        try:
            verdict = self.tier0_invariant(dict(state_copy), candidate_act)
        except Exception:
            return False
        ok, _ = normalize_invariant_result(verdict)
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

        if rung_name == RUNG_0_LOOKUP:
            by_cell: dict[int, Counter[int]] = {}
            for rec, y in zip(records, labels):
                c_idx = int(rec["cell_index"])
                by_cell.setdefault(c_idx, Counter())[y] += 1

            global_default = Counter(labels).most_common(1)[0][0]
            observed_cells = sorted(by_cell.keys())
            cell_raw_ranks = [global_default] * n_cells
            for c_idx in range(n_cells):
                if c_idx in by_cell:
                    counts = by_cell[c_idx]
                    cell_raw_ranks[c_idx] = max(
                        range(n_classes),
                        key=lambda r: (counts[r], -r),
                    )
                elif observed_cells:
                    c_coords = self._coords_by_cell[c_idx]
                    nearest = min(
                        observed_cells,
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

            repaired = cegis_repair_policy(
                raw_lookup,
                cegis_train,
                self.cell_space,
                action_order=self.action_order,
                monotone_specs=self.monotone_specs,
                tier0_invariant=self.tier0_invariant,
                tier0_safe_fallback=self.tier0_safe_fallback,
            )
            if not repaired.verified or repaired.policy is None:
                return None, frozenset()

            covered: set[int] = set()
            for c_idx, counts in by_cell.items():
                total = sum(counts.values())
                if total < self.config.min_cell_support:
                    continue
                rep_action = repaired.policy.evaluate(self.cell_space.cell_at(c_idx))
                rep_rank = self._action_to_rank[rep_action]
                if counts[rep_rank] == total:
                    covered.add(c_idx)
            return repaired.policy, frozenset(covered)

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
                tier0_invariant=self.tier0_invariant,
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
            return repaired.policy, frozenset(covered_tree)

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
                    # Ensure every record appears with boosted fallback so sparse interactions stay visible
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
                # Weight each tree's leaf distribution by its empirical concentration (sum p^2)
                member_concs = [max(1e-6, sum(p * p for p in lf.class_probs)) for lf in routed]
                conc_total = sum(member_concs)
                probs = tuple(
                    sum(w * lf.class_probs[r] for w, lf in zip(member_concs, routed)) / conc_total
                    for r in range(n_classes)
                )
                avg_probs_by_cell.append(probs)
                best_r = max(range(n_classes), key=lambda r: (probs[r], -r))
                pred_rank_by_cell.append(best_r)
                min_sup_by_cell.append(max(leaf.support for leaf in routed))

            def raw_ensemble(cell: dict[str, Any]) -> str:
                return self.action_order[pred_rank_by_cell[self.cell_space.index_of(cell)]]

            repaired = cegis_repair_policy(
                raw_ensemble,
                cegis_train,
                self.cell_space,
                action_order=self.action_order,
                monotone_specs=self.monotone_specs,
                tier0_invariant=self.tier0_invariant,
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
            return repaired.policy, frozenset(covered_ens)

        raise ValueError(f"unknown rung {rung_name!r}")

    def _evaluate_rung_on_open(self, rung_name: str) -> _FittedRungCandidate:
        self._sealer.assert_open_only(self._open_records, group_key="group_id")
        policy, covered = self._fit_single_rung_raw(rung_name, self._open_records)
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

        cov_count = 0
        ok_count = 0
        for rec in self._open_records:
            c_idx = int(rec["cell_index"])
            if c_idx in covered:
                cov_count += 1
                if policy.evaluate(rec["features"]) == rec["action"]:
                    ok_count += 1
        open_cov = cov_count / len(self._open_records)
        open_prec = (ok_count / cov_count) if cov_count > 0 else 0.0
        cell_space_cov = len(covered) / self.cell_space.cell_count

        # Deterministic open-only group cross-validation to prevent sparse lookup overclaiming
        distinct_groups = sorted({str(r["group_id"]) for r in self._open_records})
        n_folds = min(5, len(distinct_groups))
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
                        if fold_pol.evaluate(rec["features"]) == rec["action"]:
                            cv_ok_n += 1
            cv_cov = cv_cov_n / len(self._open_records)
            cv_prec = (cv_ok_n / cv_cov_n) if cv_cov_n > 0 else 0.0
        else:
            cv_cov = open_cov
            cv_prec = open_prec

        effective_cov = 1.0 if len(covered) == self.cell_space.cell_count else cv_cov
        cv_prec_ok = (cv_prec + 1e-12 >= self.config.target_precision) or (
            len(covered) == self.cell_space.cell_count
        )
        eligible = (
            open_cov + 1e-12 >= self.config.min_local_coverage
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

        if winner is None or winner.policy is None:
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
            for rec in sealed_batch:
                feats = rec["features"]
                c_idx = int(rec["cell_index"])
                if c_idx not in candidate_cov:
                    continue
                covered_n += 1
                pred = candidate_pol.evaluate(feats)
                if pred not in self._action_to_rank:
                    violations_n += 1
                elif self.tier0_invariant is not None:
                    ok, _ = normalize_invariant_result(self.tier0_invariant(dict(feats), pred))
                    if not ok:
                        violations_n += 1
                if pred == rec["action"]:
                    correct_n += 1
            h_cov = covered_n / len(sealed_batch)
            h_prec = (correct_n / covered_n) if covered_n > 0 else 0.0
            return {
                "holdout_coverage": h_cov,
                "holdout_precision": h_prec,
                "holdout_violations": violations_n,
                "covered_records": covered_n,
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

        # Per-group scores for AdaptiveHoldoutWearTracker sequential alpha-spending receipt
        def _group_deltas(batch: Sequence[Mapping[str, Any]]) -> dict[str, float]:
            grouped: dict[str, list[float]] = {}
            for rec in batch:
                gid = str(rec["group_id"])
                c_idx = int(rec["cell_index"])
                if c_idx not in candidate_cov:
                    score = 0.0
                else:
                    pred = candidate_pol.evaluate(rec["features"])
                    score = 1.0 if pred == rec["action"] else -1.0
                grouped.setdefault(gid, []).append(score)
            return {g: (sum(vals) / len(vals)) for g, vals in grouped.items()}

        self._wear_tracker.record_read(
            HoldoutReadRequest(
                read_id=arm_id,
                rule_ids=(winner.rung_name,),
                prereg_sha256=prereg_sha256,
                dev_group_deltas=_group_deltas(self._open_records),
                holdout_group_deltas=_group_deltas(self._sealed_records),
                min_expected_lift=0.0,
            )
        )

        h_prec = float(unseal_receipt.metrics["holdout_precision"])
        h_cov = float(unseal_receipt.metrics["holdout_coverage"])
        h_viol = int(unseal_receipt.metrics["holdout_violations"])

        promoted = (
            h_viol == 0
            and h_cov + 1e-12 >= self.config.min_local_coverage
            and h_prec + 1e-12 >= self.config.target_precision
        )

        if promoted:
            self._promoted = True
            self._active_rung = winner.rung_name
            self._verified_policy = candidate_pol
            self._covered_cells = candidate_cov
            self._anomaly_history = []
            self._hard_ood_history = []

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

    def _observe_anomaly_and_check_drift(self, is_anomaly: bool, *, hard_ood: bool = False) -> bool:
        self._anomaly_history.append(1 if is_anomaly else 0)
        self._hard_ood_history.append(1 if hard_ood else 0)
        w_sz = self.config.drift_window_size
        cap = w_sz * 2
        if len(self._anomaly_history) > cap:
            self._anomaly_history = self._anomaly_history[-cap:]
        if len(self._hard_ood_history) > w_sz:
            self._hard_ood_history = self._hard_ood_history[-w_sz:]

        min_recent = max(4, w_sz >> 1)
        if len(self._anomaly_history) < w_sz + min_recent:
            n_hard = len(self._hard_ood_history)
            a_hard = sum(self._hard_ood_history)
            if n_hard >= min_recent and a_hard > 0:
                p_early = _fisher_exact_p_value(w_sz, 0, n_hard, a_hard, two_sided=False)
                if p_early <= self.config.drift_p_threshold:
                    early_report = self._step_detector.detect([
                        TimeWindowObservation("warmup_baseline", 0, w_sz, 0),
                        TimeWindowObservation("post_promo_ood", 1, n_hard, a_hard),
                    ])
                    if early_report.fisher_exact_p_value <= self.config.drift_p_threshold:
                        self._drift_reverted = True
                        return True
            return False

        b_tot = w_sz
        b_anom = sum(self._anomaly_history[:w_sz])
        r_tot = len(self._anomaly_history) - w_sz
        r_anom = sum(self._anomaly_history[w_sz:])
        if r_anom * b_tot <= b_anom * r_tot:
            return False
        p_fast = _fisher_exact_p_value(b_tot, b_anom, r_tot, r_anom, two_sided=False)
        if p_fast > self.config.drift_p_threshold:
            return False
        report = self._step_detector.detect([
            TimeWindowObservation("baseline", 0, b_tot, b_anom),
            TimeWindowObservation("recent", 1, r_tot, r_anom),
        ])
        if report.rate_jump > 0.0 and report.fisher_exact_p_value <= self.config.drift_p_threshold:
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
                if self.tier0_invariant is not None:
                    ok, _ = normalize_invariant_result(
                        self.tier0_invariant(dict(state), local_action)
                    )
                    if not ok:
                        post_inv_failed = True

            anomaly = bool(ood_alert or abstained or post_inv_failed)
            triggered_drift = self._observe_anomaly_and_check_drift(
                anomaly,
                hard_ood=bool(ood_alert or post_inv_failed),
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

        if not ood_alert:
            canonical_features = self.cell_space.cell_at(cell_index)
            record = {
                "group_id": gid,
                "features": canonical_features,
                "cell_index": cell_index,
                "action": action,
            }
            if self._sealer.is_sealed(gid):
                self._sealed_records.append(record)
                self._sealed_groups.add(gid)
            else:
                self._open_records.append(record)
                self._open_groups.add(gid)

            if (
                not self._auto_holdout_spent
                and len(self._open_groups) >= self.config.min_open_groups
                and len(self._sealed_groups) >= self.config.min_holdout_groups
                and len(self._open_groups) > self._last_open_attempt_groups
            ):
                self._last_open_attempt_groups = len(self._open_groups)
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
