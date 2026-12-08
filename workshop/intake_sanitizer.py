"""Deterministic intake guards for zero-pinned intervals, ray-escape orientation, and catalog handles."""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _non_negative_float(value: Any, name: str) -> float:
    fval = _finite_float(value, name)
    if fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fval!r}")
    return fval


def _parse_float_vector(raw: Any, name: str, expected_dim: int | None = None) -> tuple[float, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"{name} must be a sequence of finite numbers")
    if len(raw) == 0:
        raise ValueError(f"{name} must be non-empty")
    if expected_dim is not None and len(raw) != expected_dim:
        raise ValueError(f"{name} must have length {expected_dim}, got {len(raw)}")
    return tuple(_finite_float(v, f"{name}[{idx}]") for idx, v in enumerate(raw))


def _negate_vector(vec: Sequence[float]) -> tuple[float, ...]:
    return tuple(0.0 if float(v) == 0.0 else -float(v) for v in vec)


class IntervalSanityError(ValueError):
    """Raised when fail-closed interval auditing detects inverted or zero-pinned negative bounds."""


class MissingAssetBindingError(ValueError):
    """Raised when a chosen execution step references an unbound or quarantined catalog asset."""


def audit_zero_clamped_intervals(
    records: Sequence[Mapping[str, Any]],
    *,
    lower_key: str = "lower_bound",
    upper_key: str = "upper_bound",
    min_negative_support: int = 5,
    max_zero_clamp_share: float = 0.10,
    fail_closed: bool = False,
) -> dict[str, Any]:
    """Detect serializer bugs that initialize upper_bound accumulators to 0.0 instead of -inf.

    Audits negative-domain intervals (``lower < -1e-9`` with non-positive ``upper <= 1e-12``)
    for suspicious zero-pinned upper bounds (``abs(upper) <= 1e-12``), as well as inverted
    intervals (``upper < lower``).
    """
    if not isinstance(lower_key, str) or not lower_key.strip():
        raise ValueError("lower_key must be a non-empty string")
    if not isinstance(upper_key, str) or not upper_key.strip():
        raise ValueError("upper_key must be a non-empty string")
    if isinstance(min_negative_support, bool) or not isinstance(min_negative_support, int) or min_negative_support < 1:
        raise ValueError(f"min_negative_support must be an int >= 1, got {min_negative_support!r}")
    max_share = _non_negative_float(max_zero_clamp_share, "max_zero_clamp_share")
    if max_share > 1.0:
        raise ValueError(f"max_zero_clamp_share must be <= 1.0, got {max_share!r}")
    if not isinstance(fail_closed, bool):
        raise ValueError("fail_closed must be a bool")

    flagged_ids: list[str] = []
    inverted_ids: list[str] = []
    negative_support = 0

    for idx, rec in enumerate(records):
        if not isinstance(rec, Mapping):
            raise TypeError(f"records[{idx}] must be a Mapping")
        if lower_key not in rec:
            raise ValueError(f"records[{idx}] missing required key {lower_key!r}")
        if upper_key not in rec:
            raise ValueError(f"records[{idx}] missing required key {upper_key!r}")

        rid = str(rec.get("record_id") or rec.get("id") or f"record-{idx}")
        lower = _finite_float(rec[lower_key], f"records[{idx}].{lower_key}")
        upper = _finite_float(rec[upper_key], f"records[{idx}].{upper_key}")

        if upper < lower:
            inverted_ids.append(rid)
            continue

        if lower < -1e-9 and upper <= 1e-12:
            negative_support += 1
            if abs(upper) <= 1e-12:
                flagged_ids.append(rid)

    zero_clamp_share = float(len(flagged_ids) / negative_support) if negative_support > 0 else 0.0
    zero_clamp_triggered = (
        negative_support >= min_negative_support
        and zero_clamp_share > max_share + 1e-12
    )
    has_inversions = len(inverted_ids) > 0
    passed = (not zero_clamp_triggered) and (not has_inversions)

    codes: list[str] = []
    if zero_clamp_triggered:
        codes.append("ZERO_CLAMPED_UPPER_BOUND")
    if has_inversions:
        codes.append("INVERTED_INTERVAL")

    if fail_closed and not passed:
        raise IntervalSanityError(
            f"Interval sanity check failed ({', '.join(codes)}): "
            f"zero_clamp_share={zero_clamp_share:.4f} over negative_support={negative_support}, "
            f"flagged={len(flagged_ids)}, inverted={len(inverted_ids)}"
        )

    return {
        "passed": passed,
        "zero_clamp_share": zero_clamp_share,
        "flagged_record_ids": tuple(flagged_ids),
        "inverted_record_ids": tuple(inverted_ids),
        "negative_support": negative_support,
        "total_records": len(records),
        "zero_clamp_triggered": zero_clamp_triggered,
        "diagnostic_codes": tuple(codes),
    }


def _ray_hits_peer_aabb(
    origin: tuple[float, ...],
    unit_dir: tuple[float, ...],
    peer_lower: tuple[float, ...],
    peer_upper: tuple[float, ...],
    dim: int,
    slab_tol: float,
    ray_eps: float,
) -> bool:
    t_enter = -math.inf
    t_exit = math.inf
    for axis in range(dim):
        d_val = unit_dir[axis]
        o_val = origin[axis]
        lo = peer_lower[axis]
        hi = peer_upper[axis]
        if abs(d_val) <= 1e-12:
            if o_val < lo - slab_tol or o_val > hi + slab_tol:
                return False
        else:
            inv_d = 1.0 / d_val
            t1 = (lo - o_val) * inv_d
            t2 = (hi - o_val) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            t_enter = max(t_enter, t1 - slab_tol)
            t_exit = min(t_exit, t2 + slab_tol)
            if t_enter > t_exit:
                return False
    return (t_enter > ray_eps) or (t_exit > 2.0 * ray_eps)


def orient_vectors_by_enclosure(
    elements: Sequence[Mapping[str, Any]],
    *,
    normal_key: str = "direction",
    center_key: str = "center",
    lower_key: str = "lower_bounds",
    upper_key: str = "upper_bounds",
) -> dict[str, Any]:
    """Determine global direction inversion via axis-aligned bounding-interval ray-escape parity.

    For every oriented boundary element, casts opposing rays along ``+direction`` and
    ``-direction`` against the bounding intervals of all peer elements (including unoriented
    curved, non-planar, or container peer elements lacking a direction vector). Elements
    blocked in both directions (such as inner cavity boundaries in hollow annular topologies)
    are skipped as ``interior_enclosed_skipped`` so high inner-cavity weight never corrupts
    exterior outward orientation voting.
    """
    for key_name, key_val in (
        ("normal_key", normal_key),
        ("center_key", center_key),
        ("lower_key", lower_key),
        ("upper_key", upper_key),
    ):
        if not isinstance(key_val, str) or not key_val.strip():
            raise ValueError(f"{key_name} must be a non-empty string")

    if not elements:
        return {
            "flip_required": False,
            "exterior_outward_votes": 0,
            "exterior_inward_votes": 0,
            "interior_enclosed_skipped": 0,
            "unbounded_ambiguous_skipped": 0,
            "naive_centroid_flip_would_trigger": False,
            "oriented_elements": [],
        }

    parsed_lowers: list[tuple[float, ...]] = []
    parsed_uppers: list[tuple[float, ...]] = []
    parsed_centers: list[tuple[float, ...]] = []
    parsed_raw_dirs: list[tuple[float, ...] | None] = []
    parsed_unit_dirs: list[tuple[float, ...] | None] = []
    parsed_weights: list[float] = []
    has_custom_weights = False
    dim: int | None = None

    for idx, elem in enumerate(elements):
        if not isinstance(elem, Mapping):
            raise TypeError(f"elements[{idx}] must be a Mapping")
        if lower_key not in elem or upper_key not in elem:
            raise ValueError(f"elements[{idx}] must define {lower_key!r} and {upper_key!r}")

        lo = _parse_float_vector(elem[lower_key], f"elements[{idx}].{lower_key}", expected_dim=dim)
        if dim is None:
            dim = len(lo)
        hi_raw = _parse_float_vector(elem[upper_key], f"elements[{idx}].{upper_key}", expected_dim=dim)

        clean_hi: list[float] = []
        for axis in range(dim):
            if lo[axis] > hi_raw[axis] + 1e-12:
                raise ValueError(
                    f"elements[{idx}] has inverted bounds on axis {axis}: "
                    f"{lo[axis]} > {hi_raw[axis]}"
                )
            clean_hi.append(max(lo[axis], hi_raw[axis]))
        hi = tuple(clean_hi)

        raw_center = elem.get(center_key)
        if raw_center is None:
            center = tuple(0.5 * (lo[axis] + hi[axis]) for axis in range(dim))
        else:
            center = _parse_float_vector(raw_center, f"elements[{idx}].{center_key}", expected_dim=dim)

        raw_dir = elem.get(normal_key)
        if raw_dir is None:
            vec_dir = None
            unit_dir = None
        else:
            vec_dir = _parse_float_vector(raw_dir, f"elements[{idx}].{normal_key}", expected_dim=dim)
            norm = math.sqrt(sum(v * v for v in vec_dir))
            if norm <= 1e-12:
                raise ValueError(f"elements[{idx}].{normal_key} must have non-zero magnitude")
            unit_dir = tuple(v / norm for v in vec_dir)

        if "weight" in elem and elem["weight"] is not None:
            w = _non_negative_float(elem["weight"], f"elements[{idx}].weight")
            has_custom_weights = True
        else:
            w = 1.0

        parsed_lowers.append(lo)
        parsed_uppers.append(hi)
        parsed_centers.append(center)
        parsed_raw_dirs.append(vec_dir)
        parsed_unit_dirs.append(unit_dir)
        parsed_weights.append(w)

    assert dim is not None
    axis_spans = [
        max(hi[axis] for hi in parsed_uppers) - min(lo[axis] for lo in parsed_lowers)
        for axis in range(dim)
    ]
    scale = max(1.0, max(axis_spans, default=1.0))
    slab_tol = 1e-9 * scale
    ray_eps = 1e-6 * scale

    outward_count = 0
    inward_count = 0
    outward_weight = 0.0
    inward_weight = 0.0
    interior_enclosed_skipped = 0
    unbounded_ambiguous_skipped = 0

    n_elements = len(elements)
    for idx in range(n_elements):
        u_dir = parsed_unit_dirs[idx]
        if u_dir is None:
            continue

        origin = parsed_centers[idx]
        neg_u_dir = _negate_vector(u_dir)

        plus_blocked = False
        minus_blocked = False
        for peer_idx in range(n_elements):
            if peer_idx == idx:
                continue
            p_lo = parsed_lowers[peer_idx]
            p_hi = parsed_uppers[peer_idx]
            if not plus_blocked and _ray_hits_peer_aabb(
                origin, u_dir, p_lo, p_hi, dim, slab_tol, ray_eps
            ):
                plus_blocked = True
            if not minus_blocked and _ray_hits_peer_aabb(
                origin, neg_u_dir, p_lo, p_hi, dim, slab_tol, ray_eps
            ):
                minus_blocked = True
            if plus_blocked and minus_blocked:
                break

        plus_escapes = not plus_blocked
        minus_escapes = not minus_blocked

        if plus_escapes and not minus_escapes:
            outward_count += 1
            outward_weight += parsed_weights[idx]
        elif minus_escapes and not plus_escapes:
            inward_count += 1
            inward_weight += parsed_weights[idx]
        elif not plus_escapes and not minus_escapes:
            interior_enclosed_skipped += 1
        else:
            unbounded_ambiguous_skipped += 1

    flip_required = inward_weight > outward_weight + 1e-12

    # Compute naive weighted centroid dot-product decision for diagnostic comparison.
    oriented_indices = [i for i, u in enumerate(parsed_unit_dirs) if u is not None]
    naive_centroid_flip = False
    if oriented_indices:
        total_w = sum(parsed_weights[i] for i in oriented_indices)
        if total_w > 0.0:
            centroid = tuple(
                sum(parsed_weights[i] * parsed_centers[i][axis] for i in oriented_indices) / total_w
                for axis in range(dim)
            )
            naive_score = 0.0
            for i in oriented_indices:
                u_vec = parsed_unit_dirs[i]
                assert u_vec is not None
                dot_val = sum(
                    u_vec[axis] * (parsed_centers[i][axis] - centroid[axis])
                    for axis in range(dim)
                )
                naive_score += parsed_weights[i] * dot_val
            naive_centroid_flip = naive_score < -1e-12

    oriented_elements: list[dict[str, Any]] = []
    for idx, raw_elem in enumerate(elements):
        copied = copy.deepcopy(dict(raw_elem))
        raw_vec = parsed_raw_dirs[idx]
        if raw_vec is not None:
            copied[normal_key] = _negate_vector(raw_vec) if flip_required else tuple(raw_vec)
        oriented_elements.append(copied)

    outward_votes_out: int | float = outward_weight if has_custom_weights else outward_count
    inward_votes_out: int | float = inward_weight if has_custom_weights else inward_count

    return {
        "flip_required": flip_required,
        "exterior_outward_votes": outward_votes_out,
        "exterior_inward_votes": inward_votes_out,
        "exterior_outward_count": outward_count,
        "exterior_inward_count": inward_count,
        "interior_enclosed_skipped": interior_enclosed_skipped,
        "unbounded_ambiguous_skipped": unbounded_ambiguous_skipped,
        "naive_centroid_flip_would_trigger": naive_centroid_flip,
        "oriented_elements": oriented_elements,
    }


def _is_valid_binding_handle(raw_handle: Any) -> bool:
    if raw_handle is None or isinstance(raw_handle, bool):
        return False
    if isinstance(raw_handle, str):
        return len(raw_handle.strip()) > 0
    if isinstance(raw_handle, int):
        return True
    return False


def quarantine_unbindable_catalog_assets(
    catalog_assets: Sequence[Mapping[str, Any]],
    *,
    handle_key: str = "binding_handle",
) -> dict[str, Any]:
    """Strip catalog entries with missing or blank binding handles at intake without aborting."""
    if not isinstance(handle_key, str) or not handle_key.strip():
        raise ValueError("handle_key must be a non-empty string")

    valid_assets: list[dict[str, Any]] = []
    valid_assets_by_id: dict[str, dict[str, Any]] = {}
    quarantined_assets: list[dict[str, Any]] = []
    quarantined_ids: list[str] = []
    seen_ids: set[str] = set()

    for idx, raw in enumerate(catalog_assets):
        if not isinstance(raw, Mapping):
            raise TypeError(f"catalog_assets[{idx}] must be a Mapping")
        raw_aid = raw.get("asset_id")
        aid = "" if raw_aid is None else str(raw_aid).strip()
        if not aid:
            raise ValueError(f"catalog_assets[{idx}].asset_id must be a non-empty string")
        if aid in seen_ids:
            raise ValueError(f"duplicate asset_id in catalog_assets: {aid!r}")
        seen_ids.add(aid)

        entry = copy.deepcopy(dict(raw))
        entry["asset_id"] = aid
        handle = entry.get(handle_key)

        if _is_valid_binding_handle(handle):
            if isinstance(handle, str):
                entry[handle_key] = handle.strip()
            valid_assets.append(entry)
            valid_assets_by_id[aid] = entry
        else:
            quarantined_ids.append(aid)
            quarantined_assets.append(
                {
                    "asset_id": aid,
                    "reason": "MISSING_OR_BLANK_BINDING_HANDLE",
                    "raw_handle": handle,
                }
            )

    return {
        "total_catalog_assets": len(catalog_assets),
        "valid_asset_count": len(valid_assets),
        "quarantined_count": len(quarantined_ids),
        "quarantined_asset_ids": tuple(quarantined_ids),
        "quarantined_assets": quarantined_assets,
        "valid_assets": valid_assets,
        "valid_assets_by_id": valid_assets_by_id,
    }


def verify_selected_asset_bindings(
    selected_steps: Sequence[Mapping[str, Any]],
    valid_assets_by_id: Mapping[str, Mapping[str, Any]],
    *,
    handle_key: str = "binding_handle",
) -> dict[str, Any]:
    """Fail-closed pre-emission check verifying every selected step resolves to a valid handle."""
    if not isinstance(handle_key, str) or not handle_key.strip():
        raise ValueError("handle_key must be a non-empty string")
    if not isinstance(valid_assets_by_id, Mapping):
        raise TypeError("valid_assets_by_id must be a Mapping")

    # Allow callers to pass either valid_assets_by_id directly or the quarantine report dict.
    if (
        "valid_assets_by_id" in valid_assets_by_id
        and "quarantined_asset_ids" in valid_assets_by_id
        and isinstance(valid_assets_by_id["valid_assets_by_id"], Mapping)
    ):
        asset_lookup: Mapping[str, Mapping[str, Any]] = valid_assets_by_id["valid_assets_by_id"]  # type: ignore[assignment]
    else:
        asset_lookup = valid_assets_by_id

    bound_handles_by_step: dict[str, str | int] = {}
    bound_steps: list[dict[str, Any]] = []

    for idx, step in enumerate(selected_steps):
        if not isinstance(step, Mapping):
            raise TypeError(f"selected_steps[{idx}] must be a Mapping")
        step_id = str(step.get("step_id") or step.get("op_id") or step.get("node_id") or f"step-{idx}")
        raw_aid = step.get("asset_id")
        aid = "" if raw_aid is None else str(raw_aid).strip()
        if not aid:
            raise MissingAssetBindingError(
                f"Selected step {step_id!r} (index {idx}) is missing a non-empty 'asset_id'"
            )
        if aid not in asset_lookup:
            raise MissingAssetBindingError(
                f"Selected step {step_id!r} references missing or quarantined asset_id {aid!r}"
            )

        asset_entry = asset_lookup[aid]
        if not isinstance(asset_entry, Mapping):
            raise TypeError(f"valid_assets_by_id[{aid!r}] must be a Mapping")
        asset_handle = asset_entry.get(handle_key)
        if not _is_valid_binding_handle(asset_handle):
            raise MissingAssetBindingError(
                f"Selected step {step_id!r} references asset_id {aid!r} with invalid {handle_key!r}: {asset_handle!r}"
            )

        resolved_handle: str | int = (
            asset_handle.strip() if isinstance(asset_handle, str) else int(asset_handle)
        )

        if handle_key in step and step[handle_key] is not None:
            step_handle = step[handle_key]
            if not _is_valid_binding_handle(step_handle):
                raise MissingAssetBindingError(
                    f"Selected step {step_id!r} carries blank override {handle_key!r}"
                )
            norm_step_handle: str | int = (
                step_handle.strip() if isinstance(step_handle, str) else int(step_handle)
            )
            if norm_step_handle != resolved_handle:
                raise MissingAssetBindingError(
                    f"Selected step {step_id!r} handle {norm_step_handle!r} mismatches "
                    f"catalog asset {aid!r} handle {resolved_handle!r}"
                )

        bound_handles_by_step[step_id] = resolved_handle
        copied_step = dict(step)
        copied_step["step_id"] = step_id
        copied_step["asset_id"] = aid
        copied_step[handle_key] = resolved_handle
        bound_steps.append(copied_step)

    return {
        "passed": True,
        "verified_step_count": len(bound_steps),
        "bound_handles_by_step": bound_handles_by_step,
        "bound_steps": bound_steps,
    }


class ExtentSignAndCatalogSanitizer:
    """Unified intake sanitizer for interval bounds, ray-escape orientation, and catalog bindings."""

    audit_zero_clamped_intervals = staticmethod(audit_zero_clamped_intervals)
    orient_vectors_by_enclosure = staticmethod(orient_vectors_by_enclosure)
    quarantine_unbindable_catalog_assets = staticmethod(quarantine_unbindable_catalog_assets)
    verify_selected_asset_bindings = staticmethod(verify_selected_asset_bindings)


__all__ = [
    "ExtentSignAndCatalogSanitizer",
    "IntervalSanityError",
    "MissingAssetBindingError",
    "audit_zero_clamped_intervals",
    "orient_vectors_by_enclosure",
    "quarantine_unbindable_catalog_assets",
    "verify_selected_asset_bindings",
]
