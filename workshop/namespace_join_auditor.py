"""Foreign-key entity namespace alignment auditing and read-write generation parity checks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
import re
import statistics
from typing import Any


DIAGNOSIS_CLEAN_ALIGNMENT = "CLEAN_ALIGNMENT"
DIAGNOSIS_SPARSE_PARTIAL_DROP = "SPARSE_PARTIAL_DROP"
DIAGNOSIS_CLONED_GENERATION_SHIFT = "CLONED_GENERATION_MONOTONIC_SHIFT"

_INT_TOKEN_RE = re.compile(r"^[+-]?\d+$")
_PREFIXED_INT_RE = re.compile(r"^([A-Za-z0-9_.:/-]*?[^0-9+-])(\d+)$")


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _normalize_entity_id(raw_id: Any, label: str) -> str:
    if raw_id is None or isinstance(raw_id, bool):
        raise ValueError(f"{label} must be an int or non-empty str, got {raw_id!r}")
    if isinstance(raw_id, int):
        return str(raw_id)
    if isinstance(raw_id, str):
        cleaned = raw_id.strip()
        if not cleaned:
            raise ValueError(f"{label} must be a non-empty string")
        return cleaned
    raise TypeError(f"{label} must be an int or str, got {type(raw_id).__name__}")


def _normalize_id_collection(raw_ids: Iterable[Any], label: str, *, allow_empty: bool = False) -> list[str]:
    if isinstance(raw_ids, (str, bytes, Mapping)) or not isinstance(raw_ids, Iterable):
        raise TypeError(f"{label} must be an iterable collection of entity IDs, not {type(raw_ids).__name__}")
    deduped: dict[str, None] = {}
    for idx, item in enumerate(raw_ids):
        norm = _normalize_entity_id(item, f"{label}[{idx}]")
        deduped[norm] = None
    result = list(deduped.keys())
    if not allow_empty and not result:
        raise ValueError(f"{label} must be non-empty")
    return result


def _parse_numeric_token(entity_id: str) -> tuple[str, int] | None:
    m_int = _INT_TOKEN_RE.match(entity_id)
    if m_int is not None:
        return ("", int(entity_id))
    m_pref = _PREFIXED_INT_RE.match(entity_id)
    if m_pref is not None:
        return (m_pref.group(1), int(m_pref.group(2)))
    return None


def _extract_shared_numeric_namespace(
    source_ids: list[str],
    missing_ids: list[str],
) -> tuple[list[int], list[int]] | None:
    if not source_ids or not missing_ids:
        return None
    prefixes: set[str] = set()
    source_nums: list[int] = []
    missing_nums: list[int] = []

    for sid in source_ids:
        parsed = _parse_numeric_token(sid)
        if parsed is None:
            return None
        pref, val = parsed
        prefixes.add(pref)
        if len(prefixes) > 1:
            return None
        source_nums.append(val)

    for mid in missing_ids:
        parsed = _parse_numeric_token(mid)
        if parsed is None:
            return None
        pref, val = parsed
        prefixes.add(pref)
        if len(prefixes) > 1:
            return None
        missing_nums.append(val)

    return source_nums, missing_nums


class NamespaceGenerationMismatchError(ValueError):
    """Raised when live read snapshots and target write batches disagree on generation or entity IDs."""


def audit_entity_namespace_join(
    source_entity_ids: Iterable[int | str],
    target_ids_by_unit: Mapping[str, Iterable[int | str]],
    *,
    min_unit_recall: float = 0.90,
) -> dict[str, Any]:
    """Audit foreign-key join recall between a source feature table and per-unit target entity sets.

    Classifies join outcomes into ``CLEAN_ALIGNMENT``, ``SPARSE_PARTIAL_DROP``, or
    ``CLONED_GENERATION_MONOTONIC_SHIFT`` when missing target entity IDs sit monotonically
    above ``max_source`` (``above_max_share >= 0.80``).
    """
    recall_bar = _finite_float(min_unit_recall, "min_unit_recall")
    if recall_bar < 0.0 or recall_bar > 1.0:
        raise ValueError(f"min_unit_recall must lie in [0.0, 1.0], got {recall_bar!r}")

    source_list = _normalize_id_collection(source_entity_ids, "source_entity_ids", allow_empty=False)
    source_set = set(source_list)

    if not isinstance(target_ids_by_unit, Mapping) or len(target_ids_by_unit) == 0:
        raise ValueError("target_ids_by_unit must be a non-empty Mapping")

    total_units = 0
    full_join_units = 0
    units_with_zero_matches = 0
    total_target_items = 0
    matched_target_items = 0
    missing_seen: dict[str, None] = {}
    per_unit_recall: dict[str, float] = {}

    for raw_uid, raw_targets in target_ids_by_unit.items():
        uid = _normalize_entity_id(raw_uid, "unit_id")
        unit_targets = _normalize_id_collection(
            raw_targets,
            f"target_ids_by_unit[{uid!r}]",
            allow_empty=False,
        )
        total_units += 1
        matched_count = 0
        for tid in unit_targets:
            total_target_items += 1
            if tid in source_set:
                matched_count += 1
                matched_target_items += 1
            else:
                missing_seen[tid] = None

        if matched_count == len(unit_targets):
            full_join_units += 1
        if matched_count == 0:
            units_with_zero_matches += 1
        per_unit_recall[uid] = float(matched_count / len(unit_targets))

    unit_full_join_rate = float(full_join_units / total_units)
    item_join_rate = float(matched_target_items / total_target_items)
    unique_missing_ids = list(missing_seen.keys())

    above_max_share = 0.0
    median_gap_above_max = 0.0
    min_missing_above_max_source = False
    estimated_generation_offset = 0
    max_source_numeric: int | None = None
    min_missing_numeric: int | None = None

    numeric_pair = _extract_shared_numeric_namespace(source_list, unique_missing_ids)
    if numeric_pair is not None:
        source_nums, missing_nums = numeric_pair
        max_source_numeric = max(source_nums)
        min_missing_numeric = min(missing_nums)
        min_missing_above_max_source = min_missing_numeric > max_source_numeric

        above_max_nums = [m for m in missing_nums if m > max_source_numeric]
        above_max_share = float(len(above_max_nums) / len(missing_nums))
        if above_max_nums:
            gaps = [m - max_source_numeric for m in above_max_nums]
            median_gap_above_max = float(statistics.median(gaps))
            raw_offset = int(round(statistics.median(above_max_nums) - statistics.median(source_nums)))
            estimated_generation_offset = max(1, raw_offset)

    passed = unit_full_join_rate >= recall_bar - 1e-12
    if passed:
        diagnosis = DIAGNOSIS_CLEAN_ALIGNMENT
    elif above_max_share >= 0.80 - 1e-12 and len(unique_missing_ids) > 0 and numeric_pair is not None:
        diagnosis = DIAGNOSIS_CLONED_GENERATION_SHIFT
    else:
        diagnosis = DIAGNOSIS_SPARSE_PARTIAL_DROP

    return {
        "passed": passed,
        "diagnosis": diagnosis,
        "unit_full_join_rate": unit_full_join_rate,
        "item_join_rate": item_join_rate,
        "total_units": total_units,
        "full_join_units": full_join_units,
        "units_with_zero_matches": units_with_zero_matches,
        "above_max_share": above_max_share,
        "median_gap_above_max": median_gap_above_max,
        "min_missing_above_max_source": min_missing_above_max_source,
        "estimated_generation_offset": estimated_generation_offset,
        "max_source_numeric_id": max_source_numeric,
        "min_missing_numeric_id": min_missing_numeric,
        "missing_entity_ids": tuple(unique_missing_ids),
        "per_unit_recall": per_unit_recall,
    }


def verify_read_write_namespace_parity(
    read_generation_id: int | str,
    read_entity_ids: Iterable[int | str],
    write_generation_id: int | str,
    target_entity_ids: Iterable[int | str],
) -> dict[str, Any]:
    """Fail-closed pre-apply check preventing writes across cloned generations or unmapped IDs."""
    norm_read_gen = _normalize_entity_id(read_generation_id, "read_generation_id")
    norm_write_gen = _normalize_entity_id(write_generation_id, "write_generation_id")

    read_list = _normalize_id_collection(read_entity_ids, "read_entity_ids", allow_empty=True)
    target_list = _normalize_id_collection(target_entity_ids, "target_entity_ids", allow_empty=False)

    if norm_read_gen != norm_write_gen:
        raise NamespaceGenerationMismatchError(
            f"Read/write namespace generation mismatch: read_generation_id={norm_read_gen!r} "
            f"!= write_generation_id={norm_write_gen!r}"
        )

    read_set = set(read_list)
    unmapped = tuple(tid for tid in target_list if tid not in read_set)
    if unmapped:
        preview = ", ".join(repr(x) for x in unmapped[:10])
        raise NamespaceGenerationMismatchError(
            f"Target write batch in generation {norm_write_gen!r} references {len(unmapped)} "
            f"unmapped entity ID(s) absent from read snapshot: [{preview}]"
        )

    return {
        "passed": True,
        "generation_id": norm_read_gen,
        "read_entity_count": len(read_set),
        "verified_target_count": len(target_list),
        "unmapped_target_ids": (),
    }


class ShiftedNamespaceJoinAuditor:
    """Auditor detecting cloned-generation monotonic entity ID shifts and read/write drift."""

    CLEAN_ALIGNMENT = DIAGNOSIS_CLEAN_ALIGNMENT
    SPARSE_PARTIAL_DROP = DIAGNOSIS_SPARSE_PARTIAL_DROP
    CLONED_GENERATION_MONOTONIC_SHIFT = DIAGNOSIS_CLONED_GENERATION_SHIFT

    audit_entity_namespace_join = staticmethod(audit_entity_namespace_join)
    verify_read_write_namespace_parity = staticmethod(verify_read_write_namespace_parity)


__all__ = [
    "DIAGNOSIS_CLEAN_ALIGNMENT",
    "DIAGNOSIS_CLONED_GENERATION_SHIFT",
    "DIAGNOSIS_SPARSE_PARTIAL_DROP",
    "NamespaceGenerationMismatchError",
    "ShiftedNamespaceJoinAuditor",
    "audit_entity_namespace_join",
    "verify_read_write_namespace_parity",
]
