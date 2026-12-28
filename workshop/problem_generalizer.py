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
from dataclasses import dataclass
import json
import math
import re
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
    r"(?:^|_)(?:group|scene|session|user|customer|account|family|entity|episode|batch|cluster|thread|doc|document|device|org|tenant)(?:_id|s)?$",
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
HOLDOUT_SPLIT_LABELS: frozenset[str] = frozenset({"test", "holdout", "heldout", "eval", "sealed"})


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
    if len(raw_seq) < 2:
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
            },
            "missing_baselines": list(self.missing_baselines),
            "recommended_workshop_engine": self.recommended_workshop_engine,
            "recommended_next_tool": self.recommended_next_tool,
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
    for idx, row in enumerate(rows):
        raw_g = row.get(col)
        gid = str(raw_g).strip() if raw_g is not None and str(raw_g).strip() else f"missing_group_{idx}"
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
        return (
            None,
            tuple(rejected),
            GroupLeakageRiskReport(
                status=status,
                group_field=None,
                total_rows=total_rows,
                unique_groups=0,
                max_rows_per_group=0,
                repeated_group_fraction=0.0,
                active_split_leakage=False,
                leaking_group_ids=(),
                warning=warn,
            ),
        )

    counts, leaking_ids, active_leak = _audit_candidate_group_column(rows, chosen_group, split_field)
    unique_groups = len(counts)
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
    elif max_per_group > 1:
        status = "HIGH_REPEAT_GROUP_RISK"
        warn = (
            f"Column {chosen_group!r} repeats across rows ({total_rows} rows across {unique_groups} groups, "
            f"up to {max_per_group} rows/group). NEVER use random row-level train/val splits."
        )
    else:
        status = "CLEAN_GROUP_DISJOINT"
        warn = f"Group column {chosen_group!r} is disjoint across current sample rows ({unique_groups} unique groups)."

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
    for cand in _ROLLOUT_CANDIDATES:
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
        if col.lower() in coord_names or col.lower() in _SLICE_CANDIDATES:
            continue
        parsed = [_try_numeric_sequence(r.get(col)) for r in rows[:8] if r.get(col) is not None]
        if not parsed or any(p is None for p in parsed):
            continue
        lengths = {len(p) for p in parsed if p is not None}
        low = col.lower()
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
    skip_lower = _TRIVIAL_ROW_KEYS | frozenset(k.lower() for k in _ID_CANDIDATES) | frozenset(
        k.lower() for k in excluded_fields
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
            if col.lower() in skip_lower:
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

    if cand_col is None:
        for cand in _PROB_CANDIDATE_KEYS:
            if cand in col_lower and col_lower[cand] not in (y_col, base_col) and col_lower[cand].lower() not in skip_lower:
                col = col_lower[cand]
                if all(_try_unit_interval_float(r.get(col), allow_bool=False) is not None for r in rows[:10]):
                    cand_col = col
                    break

    if cand_col is None:
        for col in columns:
            if col in (y_col, base_col) or col.lower() in skip_lower:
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
    rollout_higher_better: bool,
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
        rk = mapping.candidate_field or "candidate_losses"
        slice_expr = f"_to_slices(r.get({mapping.slice_field!r}))" if mapping.slice_field else "[]"
        seq_fn = (
            "import json\n"
            "from workshop.posttrain_foundry import diagnose_posttrain_bottleneck\n\n"
            "def _to_slices(v):\n"
            "    if v is None:\n"
            "        return []\n"
            "    if isinstance(v, str):\n"
            "        return [p.strip() for p in v.split(',') if p.strip()]\n"
            "    return [str(x).strip() for x in v if str(x).strip()]\n\n"
            "def _to_losses(raw):\n"
            "    seq = json.loads(raw) if isinstance(raw, str) else list(raw)\n"
            "    vals = [float(x) for x in seq]\n"
        )
        if rollout_higher_better:
            seq_fn += (
                "    if all(0.0 <= v <= 1.0 for v in vals):\n"
                "        return [round(1.0 - v, 8) for v in vals]\n"
                "    hi = max(vals)\n"
                "    return [round(hi - v, 8) for v in vals]\n\n"
            )
        else:
            seq_fn += "    return vals\n\n"
        code = (
            seq_fn
            + "def adapt_records(raw_rows):\n"
            + "    return [\n"
            + "        {\n"
            + f"            'case_id': {id_expr},\n"
            + f"            'group_id': {grp_expr},\n"
            + f"            'candidate_losses': _to_losses(r[{rk!r}]),\n"
            + f"            'slices': {slice_expr},\n"
            + "        }\n"
            + "        for i, r in enumerate(raw_rows)\n"
            + "    ]\n\n"
            + "# diagnose_posttrain_bottleneck(adapt_records(raw_rows))\n"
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

    inferred_id = id_field if (id_field and id_field in columns) else None
    if inferred_id is None:
        for cand in _ID_CANDIDATES:
            if cand in col_lower:
                inferred_id = col_lower[cand]
                break

    inferred_split: str | None = None
    for cand in _SPLIT_CANDIDATES:
        if cand in col_lower:
            inferred_split = col_lower[cand]
            break

    inferred_slice = slice_field if (slice_field and slice_field in columns) else None
    if inferred_slice is None:
        for cand in _SLICE_CANDIDATES:
            if cand in col_lower:
                inferred_slice = col_lower[cand]
                break

    inferred_group, rejected_trivial, leakage_report = _infer_group_and_leakage(
        rows,
        columns,
        group_hint=group_hint,
        id_field=inferred_id,
        split_field=inferred_split,
    )

    coord_fields = _detect_coordinate_fields(rows, columns)
    timing_fields = _detect_timing_fields(rows, columns)
    rollout_col, rollout_higher_better = _detect_rollout_field(rows, columns, candidate_field)
    check_c1, check_c2 = _detect_check_pair(
        rows, columns, candidate_field, secondary_check_field, has_second_check
    )
    ret_before, ret_after, ret_nested_spec = _detect_retention_pair(rows, columns)
    non_target_fields = frozenset(
        f for f in (inferred_id, inferred_group, inferred_split, inferred_slice) if f is not None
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
        reasons.append(
            f"Detected multi-candidate K-rollout sequence column {rollout_col!r} "
            f"({'higher-is-better score converted to loss' if rollout_higher_better else 'loss ordered'})."
        )
        if baseline_field is None and "baseline_loss" not in col_lower:
            missing_baselines.append("MISSING_EXPLICIT_BASELINE_LOSS_USING_GENERATOR_TOP1")
        engine = "workshop.posttrain_foundry"
        next_tool = "workshop_diagnose_and_next_step"
        final_y, final_cand, final_base, final_c2 = (
            outcome_field,
            rollout_col,
            col_lower.get("baseline_loss"),
            None,
        )
    elif ret_before is not None and ret_after is not None:
        archetype = ARCHETYPE_REGIME_SHIFT_RETENTION
        reasons.append(
            f"Detected paired before/after checkpoint outcomes ({ret_before!r} -> {ret_after!r})"
            + (f" across slice column {inferred_slice!r}." if inferred_slice else ".")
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

    schema = InferredSchemaMapping(
        id_field=inferred_id,
        group_field=inferred_group,
        rejected_trivial_group_fields=rejected_trivial,
        outcome_field=final_y,
        candidate_field=final_cand,
        baseline_field=final_base,
        secondary_check_field=final_c2,
        slice_field=inferred_slice,
        split_field=inferred_split,
        coordinate_fields=coord_fields,
        timing_fields=timing_fields,
    )

    err_default = coordinate_error_bound if coordinate_error_bound is not None else 0.25
    snippet = _build_adapter_snippet(
        archetype,
        schema,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
        rollout_higher_better=rollout_higher_better,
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
    )


def _normalize_records(
    rows: Sequence[Mapping[str, Any]],
    *,
    archetype: str,
    schema: InferredSchemaMapping,
    rollout_higher_better: bool,
    ret_nested_spec: tuple[str, str, str] | None,
    coord_error_default: float,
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
            b_prob = (
                _try_unit_interval_float(row.get(schema.baseline_field), allow_bool=False)
                if schema.baseline_field and row.get(schema.baseline_field) is not None
                else 0.5
            )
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
            seq = _try_numeric_sequence(row.get(schema.candidate_field or "candidate_losses"))
            if seq is None:
                raise ValueError(f"row {idx} missing numeric K-rollout sequence in {schema.candidate_field!r}")
            if rollout_higher_better:
                if all(0.0 <= v <= 1.0 for v in seq):
                    cands = [round(1.0 - v, 8) for v in seq]
                else:
                    hi = max(seq)
                    cands = [round(hi - v, 8) for v in seq]
                rewards = list(seq)
            else:
                cands = list(seq)
                rewards = [-v for v in seq]
            raw_sel_idx = row.get("selected_index")
            if raw_sel_idx is None:
                sel_idx = 0
            elif isinstance(raw_sel_idx, bool) or not isinstance(raw_sel_idx, int):
                raise ValueError(f"row {idx} selected_index must be an int, got {raw_sel_idx!r}")
            elif not (0 <= raw_sel_idx < len(cands)):
                raise ValueError(f"row {idx} selected_index {raw_sel_idx} out of range [0, {len(cands)})")
            else:
                sel_idx = raw_sel_idx
            sel_loss = (
                _coerce_finite_float(row["selected_loss"], "selected_loss")
                if row.get("selected_loss") is not None
                else cands[sel_idx]
            )
            base_loss = (
                _coerce_finite_float(row[schema.baseline_field], "baseline_loss")
                if schema.baseline_field and row.get(schema.baseline_field) is not None
                else cands[0]
            )
            rec = {
                "case_id": cid,
                "group_id": gid,
                "candidate_losses": cands,
                "candidate_rewards": rewards,
                "selected_loss": sel_loss,
                "baseline_loss": base_loss,
                "slices": slices,
            }
            if "in_conformal_set" in row and row["in_conformal_set"] is not None:
                rec["in_conformal_set"] = bool(row["in_conformal_set"])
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
]
