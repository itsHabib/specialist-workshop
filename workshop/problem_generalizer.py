"""Deterministic problem generalizer and schema normalizer for lower-capacity models.

Maps messy domain problem descriptions and raw tabular/JSON rows into one of
7 canonical Specialist Workshop decision archetypes, audits group-split leakage
risks, flags missing baselines or unstated asymmetric mistake costs, normalizes
records into canonical Workshop schemas, and emits a runnable zero-dependency
Python adapter snippet.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
import math
import re
import shlex
from typing import Any

from workshop.posttrain_foundry import verify_zero_group_leakage

ARCHETYPE_ASYMMETRIC_BINARY_DECISION = "ASYMMETRIC_BINARY_DECISION"
ARCHETYPE_K_ROLLOUT_POSTTRAINING = "K_ROLLOUT_POSTTRAINING"
ARCHETYPE_CORRELATED_VERIFIER_CASCADE = "CORRELATED_VERIFIER_CASCADE"
ARCHETYPE_DELAYED_OBSERVATION_FORECAST = "DELAYED_OBSERVATION_FORECAST"
ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT = "NOISY_COORDINATE_DISPLACEMENT"
ARCHETYPE_REGIME_SHIFT_RETENTION = "REGIME_SHIFT_RETENTION"
ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL = "SUB_MILLISECOND_EDGE_KERNEL"

ALL_DECISION_ARCHETYPES: tuple[str, ...] = (
    ARCHETYPE_ASYMMETRIC_BINARY_DECISION,
    ARCHETYPE_K_ROLLOUT_POSTTRAINING,
    ARCHETYPE_CORRELATED_VERIFIER_CASCADE,
    ARCHETYPE_DELAYED_OBSERVATION_FORECAST,
    ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT,
    ARCHETYPE_REGIME_SHIFT_RETENTION,
    ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL,
)

_TRIVIAL_ROW_KEYS: frozenset[str] = frozenset(
    {
        "row_id",
        "rowid",
        "index",
        "idx",
        "line_number",
        "lineno",
        "random",
        "random_split",
        "sample_index",
        "row_num",
        "row_number",
        "seq_no",
    }
)

_ID_CANDIDATES: tuple[str, ...] = (
    "case_id",
    "id",
    "item_id",
    "record_id",
    "request_id",
    "ticket_id",
    "example_id",
    "sample_id",
    "event_id",
    "row_id",
    "idx",
)

_GROUP_EXACT_CANDIDATES: tuple[str, ...] = (
    "group_id",
    "group",
    "game_id",
    "match_id",
    "contest_id",
    "trial_id",
    "round_id",
    "drive_id",
    "scene_id",
    "session_id",
    "user_id",
    "customer_id",
    "account_id",
    "family_id",
    "formation_family_id",
    "entity_id",
    "episode_id",
    "batch_id",
    "cluster_id",
    "thread_id",
    "document_id",
    "device_id",
    "cohort_id",
    "source_id",
    "run_id",
)

_GROUP_STEM_RE = re.compile(
    r"(?:^|_)(?:group|game|match|contest|trial|round|drive|scene|session|user|customer|account|family|entity|episode|batch|cluster|thread|doc|document|device|org|tenant)(?:_id|s)?$",
    re.IGNORECASE,
)

_SPLIT_CANDIDATES: tuple[str, ...] = (
    "split",
    "dataset_split",
    "partition",
    "cohort_split",
    "fold_role",
)

_SLICE_CANDIDATES: tuple[str, ...] = (
    "slices",
    "slice",
    "regime",
    "condition",
    "segment",
    "domain_slice",
    "environment",
    "difficulty",
    "lighting",
)

_OUTCOME_CANDIDATES: tuple[str, ...] = (
    "y",
    "y_true",
    "actual",
    "outcome",
    "label",
    "target",
    "approved",
    "is_positive",
    "ground_truth",
    "solved",
)

_ROLLOUT_CANDIDATES: tuple[str, ...] = (
    "candidate_losses",
    "rollout_losses",
    "losses_k",
    "candidate_rewards",
    "rollout_rewards",
    "rollout_scores",
    "candidate_scores",
)

_MENU_KEYS = ("candidates", "candidate_menu", "menu")
_SELECTION_KEYS = ("selected_id", "selected_candidate_id", "picked_id", "chosen_id")
_DISCRETE_BASELINE_KEYS = (
    "baseline_pick", "baseline_pred", "baseline_decision", "baseline_action",
    "rule_pick", "rule_decision", "tier0_pick", "tier0_decision",
    "baseline_candidate_id", "tier0_candidate_id", "baseline_approved", "rule_approved",
)


_CHECK_PAIR_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("c1", "c2"),
    ("check1", "check2"),
    ("check_1", "check_2"),
    ("primary_check", "second_check"),
    ("primary_check", "secondary_check"),
    ("judge1", "judge2"),
    ("judge_1", "judge_2"),
    ("primary_judge", "second_judge"),
    ("primary_judge", "secondary_judge"),
    ("verifier1", "verifier2"),
    ("verifier_1", "verifier_2"),
    ("verifier_a", "verifier_b"),
    ("gate_1", "gate_2"),
)

_RETENTION_PAIR_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("before_loss", "after_loss"),
    ("before_loss", "after_probe_loss"),
    ("baseline_loss", "probe_loss"),
    ("baseline_loss", "after_loss"),
    ("old_loss", "new_loss"),
    ("before_error", "after_error"),
    ("before_solved", "after_solved"),
)

_PROB_CANDIDATE_KEYS: tuple[str, ...] = (
    "candidate_prob",
    "p_candidate",
    "new_prob",
    "p_new",
    "prob",
    "probability",
    "p_hat",
    "pred_prob",
    "predicted_prob",
    "candidate_score",
    "score",
)

_PROB_BASELINE_KEYS: tuple[str, ...] = (
    "baseline_prob",
    "p_baseline",
    "old_prob",
    "p_old",
    "prior_prob",
    "rule_prob",
    "base_prob",
)

_POINT_PAIR_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("earlier", "later"),
    ("pos_t0", "pos_t1"),
    ("start_xy", "end_xy"),
    ("point_a", "point_b"),
    ("p0", "p1"),
    ("xy_t0", "xy_t1"),
    ("start_point", "end_point"),
)

_SCALAR_COORD_QUADS: tuple[tuple[str, str, str, str], ...] = (
    ("x0", "y0", "x1", "y1"),
    ("start_x", "start_y", "end_x", "end_y"),
    ("earlier_x", "earlier_y", "later_x", "later_y"),
)

TRAIN_SPLIT_LABELS: frozenset[str] = frozenset({"train", "training", "fit"})
VAL_SPLIT_LABELS: frozenset[str] = frozenset({"val", "valid", "validation", "dev", "cal", "calibration"})
HOLDOUT_SPLIT_LABELS: frozenset[str] = frozenset({"test", "holdout", "heldout", "holdout_eval", "eval", "sealed"})


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _coerce_finite_float(val: Any, label: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{label} must be a finite number, not bool")
    if isinstance(val, (int, float)):
        try:
            fval = float(val)
        except OverflowError as exc:
            raise ValueError(f"{label} overflows IEEE-754 float") from exc
    elif isinstance(val, str) and val.strip():
        try:
            fval = float(val.strip())
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{label} must be numeric, got {val!r}") from exc
    else:
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    if not math.isfinite(fval):
        raise ValueError(f"{label} must be finite, got {val!r}")
    return fval


def _coerce_optional_str(val: Any, label: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"{label} must be a string when provided, got {type(val).__name__}")
    stripped = val.strip()
    return stripped if stripped else None


def _coerce_optional_bool(val: Any, label: str) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok in ("true", "1", "yes"):
            return True
        if tok in ("false", "0", "no", ""):
            return False
    raise ValueError(f"{label} must be a boolean, got {val!r}")


def _try_binary_int(val: Any) -> int | None:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int) and val in (0, 1):
        return int(val)
    if isinstance(val, float) and val in (0.0, 1.0):
        return int(val)
    if isinstance(val, str):
        tok = val.strip().lower()
        if tok in ("0", "false", "no", "neg", "negative", "reject"):
            return 0
        if tok in ("1", "true", "yes", "pos", "positive", "approve"):
            return 1
    return None


def _try_unit_interval_float(val: Any, *, allow_bool: bool = False) -> float | None:
    if isinstance(val, bool):
        return (1.0 if val else 0.0) if allow_bool else None
    if isinstance(val, (int, float)):
        try:
            fval = float(val)
        except OverflowError:
            return None
    elif isinstance(val, str) and val.strip():
        try:
            fval = float(val.strip())
        except (ValueError, OverflowError):
            return None
    else:
        return None
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        return None
    return fval


def _try_numeric_sequence(val: Any) -> list[float] | None:
    raw_seq: Any = val
    if isinstance(val, str):
        stripped = val.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                raw_seq = json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                return None
        else:
            return None
    if isinstance(raw_seq, (str, bytes, Mapping)) or not isinstance(raw_seq, Sequence):
        return None
    if not raw_seq:
        return None
    out: list[float] = []
    for item in raw_seq:
        if isinstance(item, bool):
            return None
        if isinstance(item, (int, float)):
            try:
                fval = float(item)
            except OverflowError:
                return None
        elif isinstance(item, str) and item.strip():
            try:
                fval = float(item.strip())
            except (ValueError, OverflowError):
                return None
        else:
            return None
        if not math.isfinite(fval):
            return None
        out.append(fval)
    return out


def _is_2d_point(val: Any) -> bool:
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return _is_finite_number(val[0]) and _is_finite_number(val[1])
    return False


def normalize_slice_tags(raw_val: Any) -> list[str]:
    """Normalize string, CSV string, or sequence slice annotations into clean tags."""
    if raw_val is None:
        return []
    if isinstance(raw_val, str):
        return [p.strip() for p in raw_val.split(",") if p.strip()]
    if isinstance(raw_val, Iterable) and not isinstance(raw_val, (bytes, Mapping)):
        return [str(x).strip() for x in raw_val if str(x).strip()]
    text = str(raw_val).strip()
    return [text] if text else []


@dataclass(frozen=True)
class InferredSchemaMapping:
    """Inferred field roles linking raw messy records to canonical Workshop schemas."""

    id_field: str | None
    group_field: str | None
    rejected_trivial_group_fields: tuple[str, ...]
    outcome_field: str | None
    candidate_field: str | None
    baseline_field: str | None
    secondary_check_field: str | None
    slice_field: str | None
    split_field: str | None
    coordinate_fields: dict[str, str]
    timing_fields: dict[str, str]
    synthesized_deterministic_baseline: bool = False
    baseline_indicator_field: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id_field": self.id_field,
            "group_field": self.group_field,
            "rejected_trivial_group_fields": list(self.rejected_trivial_group_fields),
            "outcome_field": self.outcome_field,
            "candidate_field": self.candidate_field,
            "baseline_field": self.baseline_field,
            "secondary_check_field": self.secondary_check_field,
            "slice_field": self.slice_field,
            "split_field": self.split_field,
            "coordinate_fields": dict(self.coordinate_fields),
            "timing_fields": dict(self.timing_fields),
            "synthesized_deterministic_baseline": self.synthesized_deterministic_baseline,
            "baseline_indicator_field": self.baseline_indicator_field,
        }


@dataclass(frozen=True)
class GroupLeakageRiskReport:
    """Audit of repeated entity/group structure and cross-split leakage hazards."""

    status: str
    group_field: str | None
    total_rows: int
    unique_groups: int
    max_rows_per_group: int
    repeated_group_fraction: float
    active_split_leakage: bool
    leaking_group_ids: tuple[str, ...]
    warning: str
    sample_too_small_for_group_audit: bool = False
    flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "group_field": self.group_field,
            "total_rows": self.total_rows,
            "unique_groups": self.unique_groups,
            "max_rows_per_group": self.max_rows_per_group,
            "repeated_group_fraction": round(self.repeated_group_fraction, 6),
            "active_split_leakage": self.active_split_leakage,
            "leaking_group_ids": list(self.leaking_group_ids),
            "warning": self.warning,
            "sample_too_small_for_group_audit": self.sample_too_small_for_group_audit,
            "flags": list(self.flags),
        }


@dataclass(frozen=True)
class GeneralizedProblemReport:
    """Canonical problem classification, leakage report, adapter code, and normalized rows."""

    archetype: str
    goal_summary: str
    row_count: int
    fp_cost: float
    fn_cost: float
    fp_fn_ratio: float
    bayes_operating_threshold: float
    latency_budget_ms: float | None
    current_latency_ms: float | None
    classification_reasons: tuple[str, ...]
    schema_mapping: InferredSchemaMapping
    group_leakage: GroupLeakageRiskReport
    missing_baselines: tuple[str, ...]
    recommended_workshop_engine: str
    recommended_next_tool: str
    adapter_python_snippet: str
    normalized_records: tuple[dict[str, Any], ...]
    companion_cli_command: str | None = None

    def to_dict(self, *, include_records: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "archetype": self.archetype,
            "goal_summary": self.goal_summary,
            "row_count": self.row_count,
            "fp_cost": round(self.fp_cost, 6),
            "fn_cost": round(self.fn_cost, 6),
            "fp_fn_ratio": round(self.fp_fn_ratio, 6),
            "bayes_operating_threshold": round(self.bayes_operating_threshold, 6),
            "latency_budget_ms": self.latency_budget_ms,
            "current_latency_ms": self.current_latency_ms,
            "classification_reasons": list(self.classification_reasons),
            "schema_mapping": self.schema_mapping.to_dict(),
            "group_leakage": self.group_leakage.to_dict(),
            "missing_baselines": list(self.missing_baselines),
            "recommended_workshop_engine": self.recommended_workshop_engine,
            "recommended_next_tool": self.recommended_next_tool,
            "companion_cli_command": self.companion_cli_command,
            "adapter_python_snippet": self.adapter_python_snippet,
        }
        if include_records:
            payload["normalized_records"] = [dict(r) for r in self.normalized_records]
        else:
            payload["normalized_preview"] = [dict(r) for r in self.normalized_records[:3]]
            payload["normalized_record_count"] = len(self.normalized_records)
        return payload

    def compact_dict(self) -> dict[str, Any]:
        """Return a compact, small-model-friendly summary keeping 2 preview rows."""
        return {
            "archetype": self.archetype,
            "row_count": self.row_count,
            "fp_fn_ratio": round(self.fp_fn_ratio, 4),
            "bayes_operating_threshold": round(self.bayes_operating_threshold, 4),
            "latency_budget_ms": self.latency_budget_ms,
            "classification_reasons": list(self.classification_reasons[:3]),
            "schema_mapping": {
                k: v
                for k, v in self.schema_mapping.to_dict().items()
                if v not in (None, [], {})
            },
            "group_leakage": {
                "status": self.group_leakage.status,
                "group_field": self.group_leakage.group_field,
                "unique_groups": self.group_leakage.unique_groups,
                "max_rows_per_group": self.group_leakage.max_rows_per_group,
                "active_split_leakage": self.group_leakage.active_split_leakage,
                "leaking_group_ids": list(self.group_leakage.leaking_group_ids[:5]),
                "warning": self.group_leakage.warning,
                "sample_too_small_for_group_audit": self.group_leakage.sample_too_small_for_group_audit,
                "flags": list(self.group_leakage.flags),
            },
            "missing_baselines": list(self.missing_baselines),
            "recommended_workshop_engine": self.recommended_workshop_engine,
            "recommended_next_tool": self.recommended_next_tool,
            "companion_cli_command": self.companion_cli_command,
            "adapter_python_snippet": self.adapter_python_snippet,
            "normalized_preview": [dict(r) for r in self.normalized_records[:2]],
        }


def _collect_columns(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    seen: dict[str, None] = {}
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"sample_records[{idx}] must be a dict/mapping")
        for key in row.keys():
            seen.setdefault(str(key), None)
    return list(seen.keys())


def _parse_mistake_costs(
    mistake_costs: Mapping[str, Any] | None,
) -> tuple[float, float, bool]:
    if mistake_costs is None:
        return 1.0, 1.0, False
    if not isinstance(mistake_costs, Mapping):
        raise ValueError("mistake_costs must be a mapping with fp_cost and fn_cost")
    has_explicit = False
    if "fp_fn_ratio" in mistake_costs and mistake_costs["fp_fn_ratio"] is not None:
        ratio = _coerce_finite_float(mistake_costs["fp_fn_ratio"], "fp_fn_ratio")
        if ratio <= 0.0 or not math.isfinite(1.0 + ratio):
            raise ValueError("fp_fn_ratio must be > 0 and finite")
        return ratio, 1.0, True
    fp_raw = mistake_costs.get("fp_cost", 1.0)
    fn_raw = mistake_costs.get("fn_cost", 1.0)
    if "fp_cost" in mistake_costs or "fn_cost" in mistake_costs:
        has_explicit = True
    fp_cost = _coerce_finite_float(fp_raw, "fp_cost")
    fn_cost = _coerce_finite_float(fn_raw, "fn_cost")
    if fp_cost <= 0.0 or fn_cost <= 0.0 or not math.isfinite(fp_cost + fn_cost):
        raise ValueError("fp_cost and fn_cost must both be > 0 with finite sum")
    return fp_cost, fn_cost, has_explicit


def _audit_candidate_group_column(
    rows: Sequence[Mapping[str, Any]],
    col: str,
    split_field: str | None,
) -> tuple[Counter[str], tuple[str, ...], bool]:
    counts: Counter[str] = Counter()
    split_buckets: dict[str, list[str]] = {"train": [], "val": [], "holdout": []}
    for row in rows:
        raw_g = row.get(col)
        if raw_g is None or not str(raw_g).strip():
            continue  # A missing ID cannot contribute an observed independent group.
        gid = str(raw_g).strip()
        counts[gid] += 1
        if split_field is not None and row.get(split_field) is not None:
            sp = str(row[split_field]).strip().lower()
            if sp in TRAIN_SPLIT_LABELS:
                split_buckets["train"].append(gid)
            elif sp in VAL_SPLIT_LABELS:
                split_buckets["val"].append(gid)
            elif sp in HOLDOUT_SPLIT_LABELS:
                split_buckets["holdout"].append(gid)

    populated_splits = [k for k, v in split_buckets.items() if v]
    leaking_ids: tuple[str, ...] = ()
    active_leak = False
    if len(populated_splits) >= 2:
        train_set = set(split_buckets["train"])
        val_set = set(split_buckets["val"])
        hold_set = set(split_buckets["holdout"])
        if train_set and val_set and hold_set:
            audit = verify_zero_group_leakage(train_set, val_set, hold_set)
            leaking_ids = audit.leaking_group_ids
            active_leak = not audit.passed and len(leaking_ids) > 0
        else:
            overlap = (train_set & val_set) | (train_set & hold_set) | (val_set & hold_set)
            leaking_ids = tuple(sorted(overlap))
            active_leak = len(leaking_ids) > 0
    return counts, leaking_ids, active_leak


def _infer_group_and_leakage(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    *,
    group_hint: str | None,
    id_field: str | None,
    split_field: str | None,
) -> tuple[str | None, tuple[str, ...], GroupLeakageRiskReport]:
    col_map_lower = {c.lower(): c for c in columns}
    rejected: list[str] = []

    chosen_group: str | None = None
    if group_hint is not None and group_hint.strip():
        hint_clean = group_hint.strip()
        if hint_clean.lower() in _TRIVIAL_ROW_KEYS:
            rejected.append(hint_clean)
        elif hint_clean in columns:
            chosen_group = hint_clean
        elif hint_clean.lower() in col_map_lower:
            chosen_group = col_map_lower[hint_clean.lower()]

    if chosen_group is None:
        candidates: list[str] = []
        for exact in _GROUP_EXACT_CANDIDATES:
            if exact in col_map_lower:
                col = col_map_lower[exact]
                if col not in candidates:
                    candidates.append(col)
        for col in columns:
            low = col.lower()
            if low in _TRIVIAL_ROW_KEYS:
                if col not in rejected:
                    rejected.append(col)
                continue
            if _GROUP_STEM_RE.search(low) and col not in candidates:
                candidates.append(col)

        # Always prioritize any candidate exhibiting active cross-split leakage
        # so split-pure higher-repeat columns never mask a leaking entity key!
        best_cand: str | None = None
        best_rank: tuple[int, int, int] = (-1, -1, -1)
        for cand in candidates:
            if cand == id_field and len(candidates) > 1:
                continue
            present_vals = [
                str(r[cand]).strip()
                for r in rows
                if cand in r and r[cand] is not None and str(r[cand]).strip()
            ]
            if not present_vals:
                continue
            counts_c, leak_c, is_leak = _audit_candidate_group_column(rows, cand, split_field)
            repeats = len(present_vals) - len(set(present_vals))
            rank_key = (1 if is_leak else 0, len(leak_c), repeats)
            if rank_key > best_rank:
                best_rank = rank_key
                best_cand = cand
        chosen_group = best_cand

    total_rows = len(rows)
    if total_rows == 0 or chosen_group is None:
        status = "TRIVIAL_ROW_KEY_REJECTED" if rejected else "MISSING_GROUP_IDENTIFIER"
        warn = (
            f"Rejected trivial row index key(s) {rejected!r}; assign a true entity/session/scene group_id before splitting."
            if rejected
            else "No group_id column detected; verify rows are truly independent before random splitting."
        )
        counts, leaking_ids, active_leak = {}, (), False
        max_per_group, repeated_frac = 0, 0.0
    else:
        counts, leaking_ids, active_leak = _audit_candidate_group_column(rows, chosen_group, split_field)
        max_per_group = max(counts.values()) if counts else 0
        rows_in_repeated = sum(v for v in counts.values() if v > 1)
        repeated_frac = rows_in_repeated / max(1, total_rows)

        if active_leak:
            status = "ACTIVE_CROSS_SPLIT_LEAKAGE"
            preview = ", ".join(s[:32] for s in leaking_ids[:5])
            warn = (
                f"CRITICAL LEAKAGE: {len(leaking_ids)} {chosen_group!r} group(s) ({preview}) cross split boundaries. "
                "Invalidate current validation metrics and re-split strictly by group_id."
            )
        elif sum(counts.values()) < total_rows:
            status = "MISSING_GROUP_IDENTIFIER"
            warn = f"Column {chosen_group!r} is missing on {total_rows - sum(counts.values())} rows. Repair IDs before splitting."
        elif max_per_group > 1:
            status = "HIGH_REPEAT_GROUP_RISK"
            warn = (
                f"Column {chosen_group!r} repeats across rows ({total_rows} rows across {len(counts)} groups, "
                f"up to {max_per_group} rows/group). NEVER use random row-level train/val splits."
            )
        else:
            status = "CLEAN_GROUP_DISJOINT"
            warn = f"Group column {chosen_group!r} is disjoint across current sample rows ({len(counts)} unique groups)."

    unique_groups = len(counts)
    small_sample = total_rows > 0 and unique_groups < 30
    if small_sample:
        warn += (
            " SAMPLE_TOO_SMALL_FOR_GROUP_AUDIT. Leakage and split checks require the full group pool "
            f"(G >= 30, observed G = {unique_groups})."
        )

    return (
        chosen_group,
        tuple(rejected),
        GroupLeakageRiskReport(
            status=status,
            group_field=chosen_group,
            total_rows=total_rows,
            unique_groups=unique_groups,
            max_rows_per_group=max_per_group,
            repeated_group_fraction=repeated_frac,
            active_split_leakage=active_leak,
            leaking_group_ids=leaking_ids,
            warning=warn,
            sample_too_small_for_group_audit=small_sample,
            flags=("SAMPLE_TOO_SMALL_FOR_GROUP_AUDIT",) if small_sample else (),
        ),
    )


def _detect_coordinate_fields(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
) -> dict[str, str]:
    if not rows:
        return {}
    col_lower = {c.lower(): c for c in columns}
    out: dict[str, str] = {}
    for left_k, right_k in _POINT_PAIR_CANDIDATES:
        if left_k in col_lower and right_k in col_lower:
            c_left, c_right = col_lower[left_k], col_lower[right_k]
            if all(_is_2d_point(r.get(c_left)) and _is_2d_point(r.get(c_right)) for r in rows[:5]):
                out["earlier"] = c_left
                out["later"] = c_right
                break
    if not out:
        for x0, y0, x1, y1 in _SCALAR_COORD_QUADS:
            if all(k in col_lower for k in (x0, y0, x1, y1)):
                cx0, cy0, cx1, cy1 = (col_lower[k] for k in (x0, y0, x1, y1))
                if all(
                    all(_is_finite_number(r.get(c)) for c in (cx0, cy0, cx1, cy1))
                    for r in rows[:5]
                ):
                    out["x0"], out["y0"], out["x1"], out["y1"] = cx0, cy0, cx1, cy1
                    break
    if not out:
        return {}

    for err_cand in ("earlier_error", "coord_error", "position_error", "sensor_error", "error_bound", "jitter_bound"):
        if err_cand in col_lower:
            out["earlier_error"] = col_lower[err_cand]
            break
    for err2_cand in ("later_error", "coord_error", "position_error", "sensor_error", "error_bound", "jitter_bound"):
        if err2_cand in col_lower:
            out["later_error"] = col_lower[err2_cand]
            break
    for dt_cand in ("elapsed", "dt", "delta_t", "elapsed_s", "duration_s"):
        if dt_cand in col_lower:
            out["elapsed"] = col_lower[dt_cand]
            break
    for th_cand in ("threshold", "speed_threshold", "drift_threshold", "cutoff"):
        if th_cand in col_lower:
            out["threshold"] = col_lower[th_cand]
            break
    return out


def _detect_timing_fields(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
) -> dict[str, str]:
    if not rows:
        return {}
    col_lower = {c.lower(): c for c in columns}
    out: dict[str, str] = {}
    if all(k in col_lower for k in ("early", "simple", "learned")):
        out["early"] = col_lower["early"]
        out["simple"] = col_lower["simple"]
        out["learned"] = col_lower["learned"]
    elif "early_loss" in col_lower and ("late_loss" in col_lower or "learned_loss" in col_lower):
        out["early_loss"] = col_lower["early_loss"]
        if "simple_loss" in col_lower:
            out["simple_loss"] = col_lower["simple_loss"]
        out["learned_loss"] = col_lower.get("learned_loss") or col_lower["late_loss"]
    elif "early_point" in col_lower and ("late_point" in col_lower or "learned_point" in col_lower):
        out["early_point"] = col_lower["early_point"]
        if "simple_point" in col_lower:
            out["simple_point"] = col_lower["simple_point"]
        out["learned_point"] = col_lower.get("learned_point") or col_lower["late_point"]

    if not out:
        return {}
    for opt in ("available", "deadline", "target", "outcome", "protected"):
        if opt in col_lower:
            out[opt] = col_lower[opt]
    return out


def _infer_common_schema(
    rows: Sequence[Mapping[str, Any]], columns: Sequence[str],
    id_field: str | None, group_hint: str | None, slice_field: str | None,
) -> tuple[InferredSchemaMapping, GroupLeakageRiskReport]:
    """Infer row identity and split metadata independently of the decision task."""
    col_lower = {c.lower(): c for c in columns}

    def match(hint: str | None, names: Sequence[str]) -> str | None:
        if hint and hint.lower() in col_lower:
            return col_lower[hint.lower()]
        return next((col_lower[k] for k in names if k in col_lower), None)

    inferred_id = match(id_field, _ID_CANDIDATES)
    split = match(None, _SPLIT_CANDIDATES)
    group, rejected, leakage = _infer_group_and_leakage(
        rows, columns, group_hint=group_hint, id_field=inferred_id, split_field=split,
    )
    return InferredSchemaMapping(
        id_field=inferred_id,
        group_field=group,
        rejected_trivial_group_fields=rejected,
        outcome_field=None,
        candidate_field=None,
        baseline_field=None,
        secondary_check_field=None,
        slice_field=match(slice_field, _SLICE_CANDIDATES),
        split_field=split,
        coordinate_fields={},
        timing_fields={},
    ), leakage


def _rollout_baseline(col_lower: Mapping[str, str], hint: str | None) -> str | None:
    if hint and hint.lower() in col_lower:
        return col_lower[hint.lower()]
    keys = ("baseline_loss", *_DISCRETE_BASELINE_KEYS)
    return next((col_lower[k] for k in keys if k in col_lower), None)


def _detect_rollout_field(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    candidate_field: str | None,
) -> tuple[str | None, bool]:
    """Return (rollout_column, is_higher_better_reward_or_score)."""
    if not rows:
        return None, False
    col_lower = {c.lower(): c for c in columns}
    search_order: list[str] = []
    if candidate_field:
        if candidate_field in columns:
            search_order.append(candidate_field)
        elif candidate_field.lower() in col_lower:
            search_order.append(col_lower[candidate_field.lower()])
    for cand in (*_ROLLOUT_CANDIDATES, *_MENU_KEYS):
        if cand in col_lower and col_lower[cand] not in search_order:
            search_order.append(col_lower[cand])
    for col in columns:
        if col not in search_order:
            search_order.append(col)

    coord_names = {
        "earlier",
        "later",
        "pos_t0",
        "pos_t1",
        "start_xy",
        "end_xy",
        "point_a",
        "point_b",
        "p0",
        "p1",
        "outcome",
        "early_point",
        "late_point",
        "simple_point",
        "learned_point",
    }
    for col in search_order:
        low = col.lower()
        if low in coord_names or low in _SLICE_CANDIDATES or low in (
            "candidate_ids", "candidate_outcomes", "candidate_validity", "candidate_valid",
        ):
            continue
        if low == "candidate_losses":
            return col, False  # Validate every row, including a malformed first row.
        if low in _MENU_KEYS or col == candidate_field:
            menu = rows[0].get(col)
            if isinstance(menu, (list, tuple)) and menu and isinstance(menu[0], Mapping):
                return col, False
        parsed = [_try_numeric_sequence(r.get(col)) for r in rows[:8] if r.get(col) is not None]
        if not parsed or any(p is None for p in parsed):
            continue
        lengths = {len(p) for p in parsed if p is not None}
        if 1 in lengths and low not in _ROLLOUT_CANDIDATES and col != candidate_field:
            continue
        is_named_rollout = any(tok in low for tok in ("cand", "rollout", "loss", "reward", "score", "pass"))
        if lengths == {2} and not is_named_rollout and col != candidate_field:
            continue
        higher_better = any(tok in low for tok in ("reward", "score", "acc", "prob", "pass")) and not any(
            tok in low for tok in ("loss", "err", "cost", "regret")
        )
        return col, higher_better
    return None, False


def _detect_check_pair(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    candidate_field: str | None,
    secondary_check_field: str | None,
    has_second_check: bool | None,
) -> tuple[str | None, str | None]:
    if not rows:
        return None, None
    col_lower = {c.lower(): c for c in columns}
    if candidate_field and secondary_check_field:
        c1 = candidate_field if candidate_field in columns else col_lower.get(candidate_field.lower())
        c2 = (
            secondary_check_field
            if secondary_check_field in columns
            else col_lower.get(secondary_check_field.lower())
        )
        if c1 and c2:
            return c1, c2

    for left, right in _CHECK_PAIR_CANDIDATES:
        if left in col_lower and right in col_lower:
            c1, c2 = col_lower[left], col_lower[right]
            if all(
                _try_unit_interval_float(r.get(c1), allow_bool=True) is not None
                and _try_unit_interval_float(r.get(c2), allow_bool=True) is not None
                for r in rows[:8]
            ):
                return c1, c2

    if has_second_check:
        unit_cols = [
            col
            for col in columns
            if col.lower() not in _OUTCOME_CANDIDATES
            and col.lower() not in _TRIVIAL_ROW_KEYS
            and all(_try_unit_interval_float(r.get(col), allow_bool=True) is not None for r in rows[:8])
        ]
        if len(unit_cols) >= 2:
            return unit_cols[0], unit_cols[1]
    return None, None


def _detect_retention_pair(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
) -> tuple[str | None, str | None, tuple[str, str, str] | None]:
    if not rows:
        return None, None, None
    col_lower = {c.lower(): c for c in columns}
    if "losses" in col_lower:
        lcol = col_lower["losses"]
        first = rows[0].get(lcol)
        if isinstance(first, Mapping) and len(first) >= 2:
            keys = [str(k) for k in first.keys()]
            k0, k1 = keys[0], keys[-1]
            return f"{lcol}[{k0!r}]", f"{lcol}[{k1!r}]", (lcol, k0, k1)
    for b_key, a_key in _RETENTION_PAIR_CANDIDATES:
        if b_key in col_lower and a_key in col_lower:
            return col_lower[b_key], col_lower[a_key], None
    return None, None, None


def _detect_binary_and_probs(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    outcome_field: str | None,
    candidate_field: str | None,
    baseline_field: str | None,
    *,
    excluded_fields: frozenset[str] = frozenset(),
) -> tuple[str | None, str | None, str | None]:
    if not rows:
        return outcome_field, candidate_field, baseline_field
    col_lower = {c.lower(): c for c in columns}
    skip_lower = _TRIVIAL_ROW_KEYS.union(
        _ID_CANDIDATES, _SELECTION_KEYS, ("candidate_id", "selected_index"),
        (k.lower() for k in excluded_fields),
    )

    y_col: str | None = None
    if outcome_field:
        y_col = outcome_field if outcome_field in columns else col_lower.get(outcome_field.lower())
    if y_col is None:
        for cand in _OUTCOME_CANDIDATES:
            if cand in col_lower and col_lower[cand].lower() not in skip_lower:
                col = col_lower[cand]
                if all(_try_binary_int(r.get(col)) is not None for r in rows[:10]):
                    y_col = col
                    break
    if y_col is None:
        for col in columns:
            if col.lower() in skip_lower or col.lower() in _DISCRETE_BASELINE_KEYS:
                continue
            vals = [_try_binary_int(r.get(col)) for r in rows[:10]]
            if all(v is not None for v in vals) and any(
                isinstance(r.get(col), (int, bool, str)) and r.get(col) in (0, 1, True, False, "0", "1")
                for r in rows[:10]
            ):
                y_col = col
                break

    cand_col: str | None = None
    if candidate_field:
        cand_col = candidate_field if candidate_field in columns else col_lower.get(candidate_field.lower())
    base_col: str | None = None
    if baseline_field:
        base_col = baseline_field if baseline_field in columns else col_lower.get(baseline_field.lower())

    if base_col is None:
        for cand in _PROB_BASELINE_KEYS:
            if cand in col_lower and col_lower[cand] != y_col and col_lower[cand].lower() not in skip_lower:
                col = col_lower[cand]
                present = [r.get(col) for r in rows[:10] if r.get(col) is not None]
                if present and all(_try_unit_interval_float(v, allow_bool=False) is not None for v in present):
                    base_col = col
                    break

    if base_col is None:
        base_col = next(
            (
                col_lower[k] for k in _DISCRETE_BASELINE_KEYS
                if k in col_lower and col_lower[k] != y_col and k not in skip_lower
                and any(r.get(col_lower[k]) is not None for r in rows)
            ),
            None,
        )

    if cand_col is None:
        for cand in _PROB_CANDIDATE_KEYS:
            if cand in col_lower and col_lower[cand] not in (y_col, base_col) and col_lower[cand].lower() not in skip_lower:
                col = col_lower[cand]
                if all(_try_unit_interval_float(r.get(col), allow_bool=False) is not None for r in rows[:10]):
                    cand_col = col
                    break

    if cand_col is None:
        for col in columns:
            if col in (y_col, base_col) or col.lower() in skip_lower or col.lower() in _DISCRETE_BASELINE_KEYS:
                continue
            if all(_try_unit_interval_float(r.get(col), allow_bool=False) is not None for r in rows[:10]):
                cand_col = col
                break

    return y_col, cand_col, base_col


_ADAPTER_BIN_HELPER = (
    "def _to_bin(v):\n"
    "    if isinstance(v, bool):\n"
    "        return 1 if v else 0\n"
    "    if isinstance(v, (int, float)) and v in (0, 1, 0.0, 1.0):\n"
    "        return int(v)\n"
    "    s = str(v).strip().lower()\n"
    "    if s in ('1', 'true', 'yes', 'pos', 'positive', 'approve'):\n"
    "        return 1\n"
    "    if s in ('0', 'false', 'no', 'neg', 'negative', 'reject'):\n"
    "        return 0\n"
    "    raise ValueError(f'non-binary outcome: {v!r}')\n\n"
)


def _build_adapter_snippet(
    archetype: str,
    mapping: InferredSchemaMapping,
    *,
    fp_cost: float,
    fn_cost: float,
    ret_nested_spec: tuple[str, str, str] | None,
    coord_error_default: float,
) -> str:
    id_expr = (
        f"(str(r[{mapping.id_field!r}]).strip() if r.get({mapping.id_field!r}) is not None and str(r[{mapping.id_field!r}]).strip() else f'case_{{i}}')"
        if mapping.id_field
        else "f'case_{i}'"
    )
    grp_expr = (
        f"(str(r[{mapping.group_field!r}]).strip() if r.get({mapping.group_field!r}) is not None and str(r[{mapping.group_field!r}]).strip() else f'group_{{i}}')"
        if mapping.group_field
        else "f'group_{i}'"
    )

    if archetype == ARCHETYPE_ASYMMETRIC_BINARY_DECISION:
        y_k = mapping.outcome_field or "y"
        c_k = mapping.candidate_field or "candidate_prob"
        b_expr = (
            f"(float(r[{mapping.baseline_field!r}]) if r.get({mapping.baseline_field!r}) is not None else 0.5)"
            if mapping.baseline_field
            else "0.5"
        )
        if mapping.baseline_indicator_field:
            b_expr = (
                f"float(str(r[{mapping.baseline_field!r}]).strip() == "
                f"str(r[{mapping.baseline_indicator_field!r}]).strip())"
            )
        elif mapping.synthesized_deterministic_baseline:
            b_expr = f"float(_to_bin(r[{mapping.baseline_field!r}]))"
        threshold = round(fp_cost / (fp_cost + fn_cost), 6)
        code = (
            "from workshop import decision_cost\n\n"
            + _ADAPTER_BIN_HELPER
            + "def adapt_records(raw_rows):\n"
            + f"    return [[_to_bin(r[{y_k!r}]), {b_expr}, float(r[{c_k!r}])] for r in raw_rows]\n\n"
            + f"# Operating Bayes cutoff t* = fp_cost / (fp_cost + fn_cost) = {threshold}\n"
            + f"# decision_cost.compare(adapt_records(raw_rows), thresholds=({threshold},))\n"
        )
    elif archetype == ARCHETYPE_CORRELATED_VERIFIER_CASCADE:
        y_k = mapping.outcome_field or "y"
        c1_k = mapping.candidate_field or "c1"
        c2_k = mapping.secondary_check_field or "c2"
        ratio = round(fp_cost / fn_cost, 6)
        code = (
            "from workshop.verifier_diversity import evaluate_second_check\n\n"
            + _ADAPTER_BIN_HELPER
            + "def _to_chk(v):\n"
            + "    return (1.0 if v else 0.0) if isinstance(v, bool) else float(v)\n\n"
            + "def adapt_records(raw_rows):\n"
            + "    return [\n"
            + f"        {{'y': _to_bin(r[{y_k!r}]), 'c1': _to_chk(r[{c1_k!r}]), 'c2': _to_chk(r[{c2_k!r}])}}\n"
            + "        for r in raw_rows\n"
            + "    ]\n\n"
            + f"# evaluate_second_check(adapt_records(raw_rows), fp_fn_ratio={ratio})\n"
        )
    elif archetype == ARCHETYPE_K_ROLLOUT_POSTTRAINING:
        code = (
            "from workshop.problem_generalizer import project_rollout_records\n"
            "from workshop.posttrain_foundry import diagnose_posttrain_bottleneck\n\n"
            "def adapt_records(raw_rows):\n"
            "    return project_rollout_records(\n"
            f"        raw_rows, candidate_field={mapping.candidate_field!r}, baseline_field={mapping.baseline_field!r},\n"
            f"        id_field={mapping.id_field!r}, group_hint={mapping.group_field!r}, slice_field={mapping.slice_field!r},\n"
            "    )\n\n"
            "# diagnose_posttrain_bottleneck(adapt_records(raw_rows))\n"
        )
    elif archetype == ARCHETYPE_REGIME_SHIFT_RETENTION:
        if ret_nested_spec is not None:
            lcol, k0, k1 = ret_nested_spec
            b_val = f"_to_loss(r[{lcol!r}][{k0!r}])"
            a_val = f"_to_loss(r[{lcol!r}][{k1!r}])"
        else:
            b_k = mapping.baseline_field or "before_loss"
            a_k = mapping.candidate_field or "after_loss"
            b_val = f"_to_loss(r[{b_k!r}])"
            a_val = f"_to_loss(r[{a_k!r}])"
        code = (
            "from workshop.posttrain_foundry import solve_zero_forgetting_replay_mix\n\n"
            "def _to_loss(v):\n"
            "    return (0.0 if v else 2.0) if isinstance(v, bool) else float(v)\n\n"
            "def adapt_records(raw_rows):\n"
            f"    before = [{{'case_id': {id_expr}, 'selected_loss': {b_val}}} for i, r in enumerate(raw_rows)]\n"
            f"    after = [{{'case_id': {id_expr}, 'selected_loss': {a_val}}} for i, r in enumerate(raw_rows)]\n"
            "    return before, after\n\n"
            "# solve_zero_forgetting_replay_mix(*adapt_records(raw_rows), retention_floor=0.98)\n"
        )
    elif archetype == ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT:
        cf = mapping.coordinate_fields
        if "earlier" in cf and "later" in cf:
            e_pt = f"[float(r[{cf['earlier']!r}][0]), float(r[{cf['earlier']!r}][1])]"
            l_pt = f"[float(r[{cf['later']!r}][0]), float(r[{cf['later']!r}][1])]"
        else:
            e_pt = f"[float(r[{cf.get('x0', 'x0')!r}]), float(r[{cf.get('y0', 'y0')!r}])]"
            l_pt = f"[float(r[{cf.get('x1', 'x1')!r}]), float(r[{cf.get('y1', 'y1')!r}])]"
        e1_expr = (
            f"(float(r[{cf['earlier_error']!r}]) if r.get({cf['earlier_error']!r}) is not None else {coord_error_default!r})"
            if "earlier_error" in cf
            else repr(coord_error_default)
        )
        e2_expr = (
            f"(float(r[{cf['later_error']!r}]) if r.get({cf['later_error']!r}) is not None else {e1_expr})"
            if "later_error" in cf
            else e1_expr
        )
        dt_expr = (
            f"(float(r[{cf['elapsed']!r}]) if r.get({cf['elapsed']!r}) is not None else 1.0)"
            if "elapsed" in cf
            else "1.0"
        )
        th_expr = (
            f"(float(r[{cf['threshold']!r}]) if r.get({cf['threshold']!r}) is not None else 0.5)"
            if "threshold" in cf
            else "0.5"
        )
        code = (
            "from workshop.displacement import bounds\n\n"
            "def adapt_records(raw_rows):\n"
            "    return [\n"
            f"        bounds({e_pt}, {l_pt}, earlier_error={e1_expr}, later_error={e2_expr}, elapsed={dt_expr}, threshold={th_expr})\n"
            "        for r in raw_rows\n"
            "    ]\n"
        )
    elif archetype == ARCHETYPE_DELAYED_OBSERVATION_FORECAST:
        code = (
            "from workshop import observation_value\n\n"
            "def adapt_records(panel):\n"
            "    return panel['inventory'], panel['forecasts'], panel['answers']\n\n"
            "# observation_value.compare(*adapt_records(panel), radius=1.0)\n"
        )
    else:
        code = (
            "from workshop.native_kernel_foundry import compile_native_kernel, verify_native_parity\n\n"
            "def adapt_records(weights_spec, out_dir='compiled_kernel'):\n"
            "    kernel = compile_native_kernel(weights_spec, out_dir)\n"
            "    parity = verify_native_parity(weights_spec, kernel, atol=1e-12)\n"
            "    return kernel, parity\n"
        )
    ast.parse(code)
    return code


def generalize_problem(
    intake: Mapping[str, Any] | None = None,
    *,
    goal_summary: str = "",
    input_path: str | None = None,
    sample_records: Sequence[Mapping[str, Any]] = (),
    outcome_field: str | None = None,
    candidate_field: str | None = None,
    baseline_field: str | None = None,
    secondary_check_field: str | None = None,
    group_hint: str | None = None,
    slice_field: str | None = None,
    id_field: str | None = None,
    mistake_costs: Mapping[str, float] | None = None,
    latency_budget_ms: float | None = None,
    current_latency_ms: float | None = None,
    has_second_check: bool | None = None,
    has_delayed_signal: bool | None = None,
    coordinate_error_bound: float | None = None,
    weights_spec: Mapping[str, Any] | None = None,
) -> GeneralizedProblemReport:
    """Classify a messy real-world problem into one of 7 canonical Workshop archetypes."""
    explicit_group_hint = group_hint
    if intake is not None:
        if not isinstance(intake, Mapping):
            raise ValueError("intake must be a dict/mapping when provided")
        if not goal_summary and intake.get("goal_summary") is not None:
            goal_summary = _coerce_optional_str(intake.get("goal_summary"), "goal_summary") or ""
        if not sample_records and intake.get("sample_records") is not None:
            raw_sr = intake["sample_records"]
            if isinstance(raw_sr, (str, bytes, Mapping)) or not isinstance(raw_sr, Sequence):
                raise ValueError("sample_records must be a sequence of record dicts")
            sample_records = raw_sr
        if outcome_field is None and "outcome_field" in intake:
            outcome_field = _coerce_optional_str(intake.get("outcome_field"), "outcome_field")
        if candidate_field is None and "candidate_field" in intake:
            candidate_field = _coerce_optional_str(intake.get("candidate_field"), "candidate_field")
        if baseline_field is None and "baseline_field" in intake:
            baseline_field = _coerce_optional_str(intake.get("baseline_field"), "baseline_field")
        if secondary_check_field is None and "secondary_check_field" in intake:
            secondary_check_field = _coerce_optional_str(
                intake.get("secondary_check_field"), "secondary_check_field"
            )
        if group_hint is None and "group_hint" in intake:
            group_hint = _coerce_optional_str(intake.get("group_hint"), "group_hint")
        if slice_field is None and "slice_field" in intake:
            slice_field = _coerce_optional_str(intake.get("slice_field"), "slice_field")
        if id_field is None and "id_field" in intake:
            id_field = _coerce_optional_str(intake.get("id_field"), "id_field")
        mistake_costs = mistake_costs if mistake_costs is not None else intake.get("mistake_costs")
        if latency_budget_ms is None and intake.get("latency_budget_ms") is not None:
            latency_budget_ms = _coerce_finite_float(intake["latency_budget_ms"], "latency_budget_ms")
        if current_latency_ms is None and intake.get("current_latency_ms") is not None:
            current_latency_ms = _coerce_finite_float(intake["current_latency_ms"], "current_latency_ms")
        if has_second_check is None and intake.get("has_second_check") is not None:
            has_second_check = _coerce_optional_bool(intake["has_second_check"], "has_second_check")
        if has_delayed_signal is None and intake.get("has_delayed_signal") is not None:
            has_delayed_signal = _coerce_optional_bool(intake["has_delayed_signal"], "has_delayed_signal")
        if coordinate_error_bound is None and intake.get("coordinate_error_bound") is not None:
            coordinate_error_bound = _coerce_finite_float(
                intake["coordinate_error_bound"], "coordinate_error_bound"
            )
        if weights_spec is None and isinstance(intake.get("weights_spec"), Mapping):
            weights_spec = intake["weights_spec"]

    outcome_field = _coerce_optional_str(outcome_field, "outcome_field")
    candidate_field = _coerce_optional_str(candidate_field, "candidate_field")
    baseline_field = _coerce_optional_str(baseline_field, "baseline_field")
    secondary_check_field = _coerce_optional_str(secondary_check_field, "secondary_check_field")
    group_hint = _coerce_optional_str(group_hint, "group_hint")
    slice_field = _coerce_optional_str(slice_field, "slice_field")
    id_field = _coerce_optional_str(id_field, "id_field")
    has_second_check = _coerce_optional_bool(has_second_check, "has_second_check")
    has_delayed_signal = _coerce_optional_bool(has_delayed_signal, "has_delayed_signal")

    if latency_budget_ms is not None:
        latency_budget_ms = _coerce_finite_float(latency_budget_ms, "latency_budget_ms")
        if latency_budget_ms <= 0.0:
            raise ValueError("latency_budget_ms must be > 0")
    if current_latency_ms is not None:
        current_latency_ms = _coerce_finite_float(current_latency_ms, "current_latency_ms")
        if current_latency_ms <= 0.0:
            raise ValueError("current_latency_ms must be > 0")
    if coordinate_error_bound is not None:
        coordinate_error_bound = _coerce_finite_float(
            coordinate_error_bound, "coordinate_error_bound"
        )
        if coordinate_error_bound < 0.0:
            raise ValueError("coordinate_error_bound must be >= 0")

    rows = list(sample_records)
    if not rows and weights_spec is None and not (latency_budget_ms is not None and latency_budget_ms <= 1.0):
        raise ValueError(
            "provide non-empty sample_records or a sub-millisecond latency_budget_ms / weights_spec"
        )

    fp_cost, fn_cost, explicit_costs = _parse_mistake_costs(mistake_costs)
    fp_fn_ratio = fp_cost / fn_cost
    bayes_threshold = fp_cost / (fp_cost + fn_cost)

    columns = _collect_columns(rows)
    col_lower = {c.lower(): c for c in columns}

    common, leakage_report = _infer_common_schema(rows, columns, id_field, group_hint, slice_field)
    coord_fields = _detect_coordinate_fields(rows, columns)
    timing_fields = _detect_timing_fields(rows, columns)
    rollout_col, rollout_higher_better = _detect_rollout_field(rows, columns, candidate_field)
    check_c1, check_c2 = _detect_check_pair(
        rows, columns, candidate_field, secondary_check_field, has_second_check
    )
    ret_before, ret_after, ret_nested_spec = _detect_retention_pair(rows, columns)
    non_target_fields = frozenset(
        f for f in (common.id_field, common.group_field, common.split_field, common.slice_field) if f is not None
    )
    bin_y, bin_cand, bin_base = _detect_binary_and_probs(
        rows,
        columns,
        outcome_field,
        candidate_field,
        baseline_field,
        excluded_fields=non_target_fields,
    )

    goal_low = goal_summary.lower()
    sub_ms_cue = (
        weights_spec is not None
        or (
            latency_budget_ms is not None
            and latency_budget_ms <= 1.0
            and (
                not rows
                or (current_latency_ms is not None and current_latency_ms > latency_budget_ms)
                or any(
                    tok in goal_low
                    for tok in ("c11", "c99", "native", "kernel", "dylib", "microsecond", "us", "µs", "simd", "compile")
                )
            )
            and rollout_col is None
            and check_c2 is None
            and not coord_fields
        )
    )

    reasons: list[str] = []
    missing_baselines: list[str] = []
    companion_cli_command = None

    if sub_ms_cue:
        archetype = ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL
        reasons.append(
            f"Sub-millisecond latency budget ({latency_budget_ms} ms) or native specialist weights spec requires compiled C11/C99 inference kernel."
        )
        if current_latency_ms is not None and latency_budget_ms is not None:
            reasons.append(
                f"Current runtime ({current_latency_ms:.3f} ms) exceeds budget ({latency_budget_ms:.3f} ms) by {current_latency_ms / latency_budget_ms:.1f}x."
            )
        engine = "workshop.native_kernel_foundry"
        next_tool = "workshop_compile_edge_bundle"
        final_y, final_cand, final_base, final_c2 = None, None, None, None
    elif coord_fields and (
        coordinate_error_bound is not None
        or "earlier_error" in coord_fields
        or any(tok in goal_low for tok in ("jitter", "coord", "displace", "position", "speed", "drift", "sensor"))
    ):
        archetype = ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT
        reasons.append(
            f"Detected 2-D endpoint coordinates ({list(coord_fields.values())}) with bounded position uncertainty."
        )
        engine = "workshop.displacement"
        next_tool = "workshop_diagnose_and_next_step"
        final_y, final_cand, final_base, final_c2 = bin_y, None, None, None
    elif has_delayed_signal or timing_fields:
        archetype = ARCHETYPE_DELAYED_OBSERVATION_FORECAST
        reasons.append(
            "Detected early vs delayed time-stamped forecast arms; must separate waiting value from learned model lift."
        )
        engine = "workshop.observation_value"
        next_tool = "workshop_diagnose_and_next_step"
        final_y, final_cand, final_base, final_c2 = bin_y, None, None, None
    elif (has_second_check or (check_c1 is not None and check_c2 is not None)) and (
        bin_y is not None and check_c1 is not None and check_c2 is not None
    ):
        archetype = ARCHETYPE_CORRELATED_VERIFIER_CASCADE
        reasons.append(
            f"Detected paired checks ({check_c1!r}, {check_c2!r}) against binary ground truth {bin_y!r}."
        )
        engine = "workshop.verifier_diversity"
        next_tool = "workshop_check_second_verifier"
        final_y, final_cand, final_base, final_c2 = bin_y, check_c1, None, check_c2
    elif rollout_col is not None:
        archetype = ARCHETYPE_K_ROLLOUT_POSTTRAINING
        if rollout_col.lower() in _MENU_KEYS:
            reasons.append(
                f"Detected candidate menu {rollout_col!r}. Loss or cost is used directly, scores become losses. "
                "Check validity separately from cost."
            )
        else:
            reasons.append(
                f"Detected multi-candidate K-rollout sequence column {rollout_col!r} "
                f"({'higher-is-better score converted to loss' if rollout_higher_better else 'loss ordered'})."
            )
        final_base = _rollout_baseline(col_lower, baseline_field)
        if final_base is None:
            missing_baselines.append("MISSING_EXPLICIT_BASELINE_LOSS_USING_GENERATOR_TOP1")
        engine = "workshop.posttrain_foundry"
        next_tool = "workshop_diagnose_and_next_step"
        final_y, final_cand, final_c2 = outcome_field, rollout_col, None
        path = shlex.quote(str(input_path)) if input_path else "<records.jsonl>"
        if path.startswith("-"):
            path = "-- " + path
        command = "python3 -m workshop posttrain diagnose"
        if input_path and explicit_group_hint:
            command += f" --group-hint={shlex.quote(explicit_group_hint)}"
        companion_cli_command = f"{command} {path}"
    elif ret_before is not None and ret_after is not None:
        archetype = ARCHETYPE_REGIME_SHIFT_RETENTION
        reasons.append(
            f"Detected paired before/after checkpoint outcomes ({ret_before!r} -> {ret_after!r})"
            + (f" across slice column {common.slice_field!r}." if common.slice_field else ".")
        )
        engine = "workshop.posttrain_foundry"
        next_tool = "workshop_diagnose_and_next_step"
        final_y, final_cand, final_base, final_c2 = None, ret_after, ret_before, None
    elif bin_y is not None and bin_cand is not None:
        archetype = ARCHETYPE_ASYMMETRIC_BINARY_DECISION
        reasons.append(
            f"Detected binary outcome {bin_y!r} and probability forecast {bin_cand!r} "
            f"(Bayes cutoff t* = {bayes_threshold:.4f} at FP/FN ratio {fp_fn_ratio:.3g})."
        )
        if bin_base is None:
            missing_baselines.append("MISSING_BASELINE_PROBABILITY_COLUMN")
        if not explicit_costs:
            missing_baselines.append("UNSTATED_MISTAKE_COSTS_DEFAULTED_TO_1_TO_1")
        engine = "workshop.decision_cost"
        next_tool = "workshop_diagnose_and_next_step"
        final_y, final_cand, final_base, final_c2 = bin_y, bin_cand, bin_base, None
    else:
        raise ValueError(
            "Unable to map sample_records into a canonical Workshop archetype; provide outcome_field/candidate_field, "
            "K-rollout candidate_losses, paired checks (c1, c2), 2-D coordinates, or sub-ms latency_budget_ms."
        )

    if leakage_report.group_field is None and rows:
        missing_baselines.append("MISSING_GROUP_SPLIT_IDENTIFIER")

    synthesized = final_base is not None and final_base.lower() in _DISCRETE_BASELINE_KEYS
    indicator_field = None
    if synthesized:
        if archetype == ARCHETYPE_ASYMMETRIC_BINARY_DECISION and (
            final_base.lower().endswith("_id") or any(_try_binary_int(r.get(final_base)) is None for r in rows)
        ):
            # Compare the rule pick with the candidate being scored, never with its binary label.
            indicator_field = next(
                (col_lower[k] for k in ("candidate_id", "target") if k in col_lower and col_lower[k] != final_y),
                None,
            )
        source = f"{final_base!r} == {indicator_field!r}" if indicator_field else repr(final_base)
        reasons.append(f"Synthesized deterministic baseline from {source}.")

    schema = replace(
        common,
        outcome_field=final_y,
        candidate_field=final_cand,
        baseline_field=final_base,
        secondary_check_field=final_c2,
        coordinate_fields=coord_fields,
        timing_fields=timing_fields,
        synthesized_deterministic_baseline=synthesized,
        baseline_indicator_field=indicator_field,
    )

    err_default = coordinate_error_bound if coordinate_error_bound is not None else 0.25
    snippet = _build_adapter_snippet(
        archetype,
        schema,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
        ret_nested_spec=ret_nested_spec,
        coord_error_default=err_default,
    )

    normalized = _normalize_records(
        rows,
        archetype=archetype,
        schema=schema,
        rollout_higher_better=rollout_higher_better,
        ret_nested_spec=ret_nested_spec,
        coord_error_default=err_default,
    )

    return GeneralizedProblemReport(
        archetype=archetype,
        goal_summary=goal_summary,
        row_count=len(rows),
        fp_cost=fp_cost,
        fn_cost=fn_cost,
        fp_fn_ratio=fp_fn_ratio,
        bayes_operating_threshold=bayes_threshold,
        latency_budget_ms=latency_budget_ms,
        current_latency_ms=current_latency_ms,
        classification_reasons=tuple(reasons),
        schema_mapping=schema,
        group_leakage=leakage_report,
        missing_baselines=tuple(missing_baselines),
        recommended_workshop_engine=engine,
        recommended_next_tool=next_tool,
        adapter_python_snippet=snippet,
        normalized_records=tuple(normalized),
        companion_cli_command=companion_cli_command,
    )


def _possible_entity_key(name: str) -> bool:
    key = name.lower()
    if key in _TRIVIAL_ROW_KEYS or key in (*_DISCRETE_BASELINE_KEYS, *_SELECTION_KEYS, "candidate_id"):
        return False
    return key == "id" or key.endswith(("_id", "_key")) or bool(_GROUP_STEM_RE.search(key))


def open_split_rows(
    rows: Sequence[Mapping[str, Any]], *, training_only: bool, group_hint: str | None = None,
) -> list[Mapping[str, Any]]:
    """Exclude reserved rows before inspecting any outcome or candidate list."""
    columns = _collect_columns(rows)
    splits = [key for key in columns if key.lower() in _SPLIT_CANDIDATES]
    if not splits:
        return list(rows)
    if len(splits) != 1:
        raise ValueError("Provide a single split column")
    split = splits[0]
    roles = [str(row.get(split, "")).lower().strip() for row in rows]
    if set(roles) - (TRAIN_SPLIT_LABELS | VAL_SPLIT_LABELS | HOLDOUT_SPLIT_LABELS):
        raise ValueError("Unknown or missing split. Use train, dev or holdout.")
    allowed = TRAIN_SPLIT_LABELS if training_only else TRAIN_SPLIT_LABELS | VAL_SPLIT_LABELS
    visible = [row for role, row in zip(roles, rows) if role in allowed]
    if not visible:
        return []
    columns = _collect_columns(visible)
    common, audit = _infer_common_schema(rows, columns, None, group_hint, None)
    if audit.active_split_leakage:
        raise ValueError(f"Group split leakage in {common.group_field}")
    if common.group_field and audit.status == "MISSING_GROUP_IDENTIFIER":
        raise ValueError("A group identifier is missing on some rows")
    for key in columns:
        if key != common.group_field and _possible_entity_key(key) and _audit_candidate_group_column(rows, key, split)[2]:
            raise ValueError(f"Group split leakage in {key}")
    return visible


def project_rollout_dataset(
    rows: Sequence[Mapping[str, Any]], hints: Mapping[str, Any], group_hint: str | None = None,
    *, training_only: bool = False, solve_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Apply the same aliases and group boundaries in the guide and its follow-up."""
    names = ("candidate_field", "baseline_field", "id_field", "group_hint", "slice_field")
    options = {key: hints[key] for key in names if hints.get(key) is not None}
    if group_hint:
        options["group_hint"] = group_hint
    if any(not isinstance(value, str) or not value.strip() for value in options.values()):
        raise ValueError("Column hints must be nonempty strings")
    if training_only:
        common, _ = _infer_common_schema(rows, _collect_columns(rows), None, options.get("group_hint"), None)
        if common.split_field and not common.group_field:
            raise ValueError("Supply --group-hint for split training rows")
    rows = open_split_rows(rows, group_hint=options.get("group_hint"), training_only=training_only)
    if not rows:
        raise ValueError("No eligible rollout records outside reserved groups")
    columns = _collect_columns(rows)
    hinted = options.get("candidate_field")
    field = hinted if hinted in columns else next(
        (name for name in ("candidate_losses", "rollouts", *_ROLLOUT_CANDIDATES, *_MENU_KEYS) if name in columns),
        None,
    )
    if field in ("candidate_losses", "rollouts") and "candidate_field" not in options:
        options["candidate_field"] = field
    if field in ("candidate_losses", "rollouts"):
        for row in rows:
            menu = row.get(field)
            if not (_try_numeric_sequence(menu) or (isinstance(menu, list) and menu and isinstance(menu[0], Mapping))):
                raise ValueError(f"Each row needs a nonempty {field} list")
    projected = project_rollout_records(rows, **options)
    for raw, row in zip(rows, projected):
        if "candidate_rewards" in raw:
            row["candidate_rewards"] = raw["candidate_rewards"]
        if isinstance(raw.get("rollouts"), list) and raw["rollouts"] and isinstance(raw["rollouts"][0], dict):
            row.setdefault("candidates", raw["rollouts"])
        if solve_threshold is not None or training_only:
            _check_rollout_outcomes(raw, row["candidate_losses"], solve_threshold, field)
    return projected


def _check_rollout_outcomes(
    raw: Mapping[str, Any], losses: list[float], threshold: float | None, field: str | None,
) -> None:
    """A cheap but explicitly invalid rollout must never become a solved anchor."""
    checks = [raw[key] for key in ("candidate_outcomes", "candidate_validity", "candidate_valid") if key in raw]
    # Numeric losses may accompany a separate menu used as the exported training payload.
    for name in dict.fromkeys(("candidate_losses", "rollouts", *_MENU_KEYS, *([field] if field else ()))):
        menu = raw.get(name)
        if not isinstance(menu, list) or not any(isinstance(item, Mapping) for item in menu):
            continue
        if len(menu) != len(losses) or not all(isinstance(item, Mapping) for item in menu):
            raise ValueError("Candidate objects must align with the loss list")
        if name == field and not any(all(key in item for item in menu) for key in ("loss", "cost")):
            for key in ("score", "reward"):
                if all(key in item for item in menu) and any(_try_unit_interval_float(item[key]) is None for item in menu):
                    raise ValueError("Supply candidate_losses for scores outside [0, 1]")
        if name != field and any(item.get("loss") is not None and _coerce_finite_float(item["loss"], "loss") != loss
                                 for item, loss in zip(menu, losses)):
            raise ValueError("Candidate objects contradict their supplied losses")
        outcomes = [_menu_outcome(item) for item in menu]
        if any(value is not None for value in outcomes):
            checks.append(outcomes)
    for outcomes in checks:
        if threshold is None:
            raise ValueError("Provide --solve-threshold to check the candidate outcomes before mining")
        if not isinstance(outcomes, list) or len(outcomes) != len(losses):
            raise ValueError("Candidate outcomes must align with the loss list")
        for outcome, loss in zip(outcomes, losses):
            if _try_binary_int(outcome) != int(loss <= threshold):
                raise ValueError("Candidate outcomes conflict with the solve threshold. Supply verified losses.")


def project_rollout_records(
    records: Sequence[Mapping[str, Any]],
    *,
    candidate_field: str | None = None,
    baseline_field: str | None = None,
    id_field: str | None = None,
    group_hint: str | None = None,
    slice_field: str | None = None,
) -> list[dict[str, Any]]:
    """Project menus for posttrain diagnosis, preserving additional input fields."""
    rows = list(records)
    columns = _collect_columns(rows)
    field, higher = _detect_rollout_field(rows, columns, candidate_field)
    if field is None:
        raise ValueError("provide candidate_losses or a candidate menu for posttrain diagnosis")
    common, _ = _infer_common_schema(rows, columns, id_field, group_hint, slice_field)
    base = _rollout_baseline({c.lower(): c for c in columns}, baseline_field)
    schema = replace(
        common,
        candidate_field=field,
        baseline_field=base,
        synthesized_deterministic_baseline=base is not None and base.lower() in _DISCRETE_BASELINE_KEYS,
    )
    projected = _normalize_records(
        rows, archetype=ARCHETYPE_K_ROLLOUT_POSTTRAINING, schema=schema, rollout_higher_better=higher,
    )
    return [{**row, **projection} for row, projection in zip(rows, projected)]


def _menu_outcome(candidate: Mapping[str, Any]) -> Any:
    for name in ("valid", "is_valid", "outcome", "passed", "solved", "success", "label"):
        if candidate.get(name) is not None:
            return candidate[name]
    return None


def _menu_values(
    menu: Sequence[Mapping[str, Any]], idx: int, target: Any,
) -> tuple[list[float], bool]:
    """Use one metric across the menu. Cost and feasibility remain distinct."""
    for key in ("loss", "cost", "score", "reward"):
        if all(item.get(key) is not None for item in menu):
            values = [_coerce_finite_float(item[key], f"row {idx} candidate {key}") for item in menu]
            return values, key in ("score", "reward")
    outcomes = [_try_binary_int(_menu_outcome(item)) for item in menu]
    if None not in outcomes:
        return [0.0 if outcome else 1.0 for outcome in outcomes], False
    ids = [item.get("id", item.get("candidate_id")) for item in menu]
    if target is not None and None not in ids:
        matches = [str(value).strip() == str(target).strip() for value in ids]
        if any(matches):
            return [0.0 if match else 1.0 for match in matches], False
    raise ValueError(f"row {idx} needs one common candidate metric (loss, cost, score, reward or binary outcome)")


def _selected_outcome(
    row: Mapping[str, Any], idx: int, candidate: Mapping[str, Any],
    selected: int, count: int, by_id: Mapping[str, int],
) -> Any:
    outcome = _menu_outcome(candidate)
    if outcome is not None:
        return outcome
    for key in ("candidate_outcomes", "candidate_validity", "candidate_valid"):
        values = row.get(key)
        if isinstance(values, (list, tuple)):
            if len(values) != count:
                raise ValueError(f"row {idx} {key} must match candidate_losses length")
            return values[selected]
    for key in ("projected_selected_outcome", "selected_outcome", "selected_valid", "outcome", "valid"):
        if row.get(key) is not None:
            return row[key]
    if row.get("target") is not None:
        target = str(row["target"]).strip()
        if target in by_id:
            return by_id[target] == selected
    return None


def _project_rollout(
    row: Mapping[str, Any], idx: int, schema: InferredSchemaMapping, higher_better: bool,
) -> dict[str, Any]:
    field = schema.candidate_field or "candidate_losses"
    raw = row.get(field)
    menu = next((row[k] for k in _MENU_KEYS if row.get(k) is not None), None)
    if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], Mapping):
        menu = raw
    if menu is not None and (not isinstance(menu, (list, tuple)) or not menu):
        raise ValueError(f"row {idx} needs a non-empty candidate menu")
    items = menu if menu and isinstance(menu[0], Mapping) else []
    if any(not isinstance(item, Mapping) for item in items):
        raise ValueError(f"row {idx} mixes candidate objects and scalar IDs")
    if items and (raw is menu or raw is None):
        seq, higher_better = _menu_values(items, idx, row.get("target"))
    else:
        seq = _try_numeric_sequence(raw)
        if seq is None:
            raise ValueError(f"row {idx} missing numeric K-rollout sequence in {field!r}")
    if menu and len(menu) != len(seq):
        raise ValueError(f"row {idx} candidate menu and losses have different lengths")

    if higher_better:
        ceiling = 1.0 if all(0.0 <= v <= 1.0 for v in seq) else max(seq)
        losses = [round(ceiling - v, 8) for v in seq]
        if any(not math.isfinite(v) for v in losses):
            raise ValueError(f"row {idx} score range overflows finite losses")
        rewards = seq
    else:
        losses = seq
        rewards = [-v for v in seq]

    ids = row.get("candidate_ids", [None] * len(losses))
    if not isinstance(ids, (tuple, list)) or len(ids) != len(losses):
        raise ValueError(f"row {idx} candidate_ids must match candidate_losses length")
    ids = list(ids)
    # Never join a cost or validity bit to an ID from another menu position.
    if menu and (items or menu is not raw):
        for j, item in enumerate(menu):
            labels = (item.get("id"), item.get("candidate_id")) if items else (item,)
            for label in labels:
                if label is None:
                    continue
                if ids[j] is not None and str(ids[j]).strip() != str(label).strip():
                    raise ValueError(f"row {idx} conflicting candidate IDs at position {j}")
                ids[j] = label
    by_id: dict[str, int] = {}
    for j, value in enumerate(ids):
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError(f"row {idx} candidate IDs must be strings or integers")
        key = str(value).strip()
        if not key or key in by_id:
            raise ValueError(f"row {idx} blank or duplicate candidate ID {key!r}")
        by_id[key] = j

    def resolve_pick(name: str) -> int:
        value = row.get(name)
        key = str(value).strip()
        if name != "selected_index" and key in by_id:
            return by_id[key]
        if name == "selected_index":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"row {idx} selected_index must be an int, got {value!r}")
        elif by_id and name.lower().endswith("_id"):
            raise ValueError(f"row {idx} unknown {name} {value!r}")
        elif isinstance(value, bool) and name.lower() in _DISCRETE_BASELINE_KEYS:
            value = int(value)
        elif key.isdecimal():
            value = int(key)
        else:
            raise ValueError(f"row {idx} cannot resolve {name} {value!r}. Supply matching candidate_ids.")
        if not (0 <= value < len(losses)):
            raise ValueError(f"row {idx} {name} {value} out of range [0, {len(losses)})")
        return value

    picks = {resolve_pick(k) for k in ("selected_index", *_SELECTION_KEYS) if row.get(k) is not None}
    if len(picks) > 1:
        raise ValueError(f"row {idx} selected_index and candidate ID disagree")
    selected = next(iter(picks), 0)
    selected_loss = losses[selected]
    if row.get("selected_loss") is not None:
        selected_loss = _coerce_finite_float(row["selected_loss"], "selected_loss")
        if picks and not math.isclose(selected_loss, losses[selected], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"row {idx} selected_loss disagrees with the explicit pick")
        if not picks:
            matches = [j for j, loss in enumerate(losses) if math.isclose(loss, selected_loss, rel_tol=1e-12, abs_tol=1e-12)]
            selected = matches[0] if len(matches) == 1 else None
    base = schema.baseline_field
    baseline_loss = losses[0]
    if base and schema.synthesized_deterministic_baseline:
        baseline_loss = losses[resolve_pick(base)]
    elif base and row.get(base) is not None:
        baseline_loss = _coerce_finite_float(row[base], "baseline_loss")

    result = {
        "candidate_losses": losses,
        "candidate_rewards": rewards,
        "selected_loss": selected_loss,
        "baseline_loss": baseline_loss,
    }
    if by_id:
        result["candidate_ids"] = list(ids)
    if selected is None:
        return result  # A reported loss alone need not identify a particular candidate.
    result["selected_index"] = selected
    selected_id = ids[selected] if by_id else next(
        (row[k] for k in _SELECTION_KEYS if row.get(k) is not None), None
    )
    if selected_id is not None:
        result["selected_candidate_id"] = selected_id
    candidate = items[selected] if items else {}
    outcome = _selected_outcome(row, idx, candidate, selected, len(losses), by_id)
    if outcome is not None:
        result["projected_selected_outcome"] = outcome
    return result


def _normalize_records(
    rows: Sequence[Mapping[str, Any]],
    *,
    archetype: str,
    schema: InferredSchemaMapping,
    rollout_higher_better: bool,
    ret_nested_spec: tuple[str, str, str] | None = None,
    coord_error_default: float = 0.25,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        raw_id = row.get(schema.id_field) if schema.id_field else None
        cid = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else f"case_{idx}"
        raw_gid = row.get(schema.group_field) if schema.group_field else None
        gid = str(raw_gid).strip() if raw_gid is not None and str(raw_gid).strip() else f"group_{idx}"
        slices = (
            normalize_slice_tags(row.get(schema.slice_field))
            if schema.slice_field
            else normalize_slice_tags(row.get("slices"))
        )
        split_val = (
            str(row[schema.split_field]).strip().lower()
            if schema.split_field and row.get(schema.split_field) is not None and str(row[schema.split_field]).strip()
            else None
        )

        if archetype == ARCHETYPE_ASYMMETRIC_BINARY_DECISION:
            y_val = _try_binary_int(row.get(schema.outcome_field or "y"))
            if y_val is None:
                raise ValueError(f"row {idx} has non-binary outcome in {schema.outcome_field!r}")
            c_prob = _try_unit_interval_float(row.get(schema.candidate_field or "prob"), allow_bool=False)
            if c_prob is None:
                raise ValueError(f"row {idx} has invalid probability in {schema.candidate_field!r}")
            b_prob = 0.5
            if schema.baseline_field:
                raw_base = row.get(schema.baseline_field)
                if schema.baseline_indicator_field:
                    target = row.get(schema.baseline_indicator_field)
                    if any(isinstance(v, bool) or not isinstance(v, (str, int)) or not str(v).strip()
                           for v in (raw_base, target)):
                        raise ValueError(f"row {idx} requires candidate IDs for {schema.baseline_field!r}")
                    b_prob = float(str(raw_base).strip() == str(target).strip())
                elif schema.synthesized_deterministic_baseline:
                    pick = _try_binary_int(raw_base)
                    if pick is None:
                        raise ValueError(f"row {idx} has invalid binary decision in {schema.baseline_field!r}")
                    b_prob = float(pick)
                elif raw_base is not None:
                    b_prob = _try_unit_interval_float(raw_base)
            if b_prob is None:
                raise ValueError(f"row {idx} has invalid baseline probability in {schema.baseline_field!r}")
            rec: dict[str, Any] = {
                "case_id": cid,
                "group_id": gid,
                "y": y_val,
                "baseline_prob": b_prob,
                "candidate_prob": c_prob,
                "slices": slices,
            }
        elif archetype == ARCHETYPE_CORRELATED_VERIFIER_CASCADE:
            y_val = _try_binary_int(row.get(schema.outcome_field or "y"))
            c1_val = _try_unit_interval_float(row.get(schema.candidate_field or "c1"), allow_bool=True)
            c2_val = _try_unit_interval_float(row.get(schema.secondary_check_field or "c2"), allow_bool=True)
            if y_val is None or c1_val is None or c2_val is None:
                raise ValueError(f"row {idx} must provide binary y and [0, 1] check scores (c1, c2)")
            rec = {
                "case_id": cid,
                "group_id": gid,
                "y": y_val,
                "c1": c1_val,
                "c2": c2_val,
                "slices": slices,
            }
        elif archetype == ARCHETYPE_K_ROLLOUT_POSTTRAINING:
            rec = {
                "case_id": cid,
                "group_id": gid,
                "slices": slices,
                **_project_rollout(row, idx, schema, rollout_higher_better),
            }
            if "in_conformal_set" in row and row["in_conformal_set"] is not None:
                flag = _try_binary_int(row["in_conformal_set"])
                if flag is None:
                    raise ValueError("in_conformal_set must be a binary flag")
                rec["in_conformal_set"] = bool(flag)
        elif archetype == ARCHETYPE_REGIME_SHIFT_RETENTION:
            if ret_nested_spec is not None:
                lcol, k0, k1 = ret_nested_spec
                losses_map = row.get(lcol)
                if not isinstance(losses_map, Mapping) or k0 not in losses_map or k1 not in losses_map:
                    raise ValueError(f"row {idx} {lcol!r} must be a mapping containing {k0!r} and {k1!r}")
                b_raw = losses_map[k0]
                a_raw = losses_map[k1]
            else:
                b_raw = row.get(schema.baseline_field or "before_loss")
                a_raw = row.get(schema.candidate_field or "after_loss")
            b_loss = (0.0 if b_raw else 2.0) if isinstance(b_raw, bool) else _coerce_finite_float(b_raw, "before_loss")
            a_loss = (0.0 if a_raw else 2.0) if isinstance(a_raw, bool) else _coerce_finite_float(a_raw, "after_loss")
            rec = {
                "case_id": cid,
                "group_id": gid,
                "before_loss": b_loss,
                "after_loss": a_loss,
                "slices": slices,
            }
        elif archetype == ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT:
            cf = schema.coordinate_fields
            if "earlier" in cf and "later" in cf:
                raw_e = row.get(cf["earlier"])
                raw_l = row.get(cf["later"])
                if not (_is_2d_point(raw_e) and _is_2d_point(raw_l)):
                    raise ValueError(f"row {idx} must provide finite 2-D points in {cf['earlier']!r} and {cf['later']!r}")
                pt0 = [float(raw_e[0]), float(raw_e[1])]
                pt1 = [float(raw_l[0]), float(raw_l[1])]
            else:
                pt0 = [
                    _coerce_finite_float(row.get(cf["x0"]), "x0"),
                    _coerce_finite_float(row.get(cf["y0"]), "y0"),
                ]
                pt1 = [
                    _coerce_finite_float(row.get(cf["x1"]), "x1"),
                    _coerce_finite_float(row.get(cf["y1"]), "y1"),
                ]
            e1 = (
                _coerce_finite_float(row[cf["earlier_error"]], "earlier_error")
                if "earlier_error" in cf and row.get(cf["earlier_error"]) is not None
                else coord_error_bound_or_default(coord_error_default)
            )
            e2 = (
                _coerce_finite_float(row[cf["later_error"]], "later_error")
                if "later_error" in cf and row.get(cf["later_error"]) is not None
                else e1
            )
            dt = (
                _coerce_finite_float(row[cf["elapsed"]], "elapsed")
                if "elapsed" in cf and row.get(cf["elapsed"]) is not None
                else 1.0
            )
            cutoff = (
                _coerce_finite_float(row[cf["threshold"]], "threshold")
                if "threshold" in cf and row.get(cf["threshold"]) is not None
                else 0.5
            )
            if e1 < 0.0 or e2 < 0.0 or dt <= 0.0 or cutoff <= 0.0:
                raise ValueError(
                    f"row {idx} requires non-negative coordinate errors and strictly positive elapsed ({dt}) and threshold ({cutoff})"
                )
            rec = {
                "case_id": cid,
                "group_id": gid,
                "earlier": pt0,
                "later": pt1,
                "earlier_error": e1,
                "later_error": e2,
                "elapsed": dt,
                "threshold": cutoff,
            }
            if schema.outcome_field and row.get(schema.outcome_field) is not None:
                y_opt = _try_binary_int(row.get(schema.outcome_field))
                if y_opt is not None:
                    rec["y"] = y_opt
        elif archetype == ARCHETYPE_DELAYED_OBSERVATION_FORECAST:
            rec = {"case_id": cid, "group_id": gid, **dict(row)}
        else:
            rec = {"case_id": cid, "group_id": gid, **dict(row)}

        if split_val is not None:
            rec["split"] = split_val
        normalized.append(rec)
    return normalized


def coord_error_bound_or_default(val: float) -> float:
    return float(val) if math.isfinite(val) and val >= 0.0 else 0.25


def build_demo_problem_intake() -> dict[str, Any]:
    """Return a domain-neutral messy problem intake illustrating Brier-vs-cost mismatch."""
    return {
        "goal_summary": "Approve automated service credits where false approvals cost 4x missed approvals",
        "mistake_costs": {"fp_cost": 4.0, "fn_cost": 1.0},
        "group_hint": "row_id",
        "sample_records": [
            {"row_id": 1, "account_id": "acct_10", "approved": 0, "p_old": 0.76, "p_new": 0.84, "regime": "nominal"},
            {"row_id": 2, "account_id": "acct_10", "approved": 0, "p_old": 0.35, "p_new": 0.05, "regime": "nominal"},
            {"row_id": 3, "account_id": "acct_11", "approved": 1, "p_old": 0.72, "p_new": 0.92, "regime": "nominal"},
            {"row_id": 4, "account_id": "acct_11", "approved": 0, "p_old": 0.76, "p_new": 0.84, "regime": "shifted"},
            {"row_id": 5, "account_id": "acct_12", "approved": 1, "p_old": 0.88, "p_new": 0.95, "regime": "shifted"},
            {"row_id": 6, "account_id": "acct_12", "approved": 0, "p_old": 0.35, "p_new": 0.05, "regime": "nominal"},
            {"row_id": 7, "account_id": "acct_13", "approved": 0, "p_old": 0.35, "p_new": 0.05, "regime": "nominal"},
            {"row_id": 8, "account_id": "acct_13", "approved": 0, "p_old": 0.35, "p_new": 0.05, "regime": "shifted"},
            {"row_id": 9, "account_id": "acct_14", "approved": 0, "p_old": 0.35, "p_new": 0.05, "regime": "nominal"},
            {"row_id": 10, "account_id": "acct_14", "approved": 0, "p_old": 0.35, "p_new": 0.05, "regime": "shifted"},
        ],
    }


__all__ = [
    "ALL_DECISION_ARCHETYPES",
    "ARCHETYPE_ASYMMETRIC_BINARY_DECISION",
    "ARCHETYPE_CORRELATED_VERIFIER_CASCADE",
    "ARCHETYPE_DELAYED_OBSERVATION_FORECAST",
    "ARCHETYPE_K_ROLLOUT_POSTTRAINING",
    "ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT",
    "ARCHETYPE_REGIME_SHIFT_RETENTION",
    "ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL",
    "GeneralizedProblemReport",
    "GroupLeakageRiskReport",
    "HOLDOUT_SPLIT_LABELS",
    "InferredSchemaMapping",
    "TRAIN_SPLIT_LABELS",
    "VAL_SPLIT_LABELS",
    "build_demo_problem_intake",
    "generalize_problem",
    "normalize_slice_tags",
    "project_rollout_records",
]
