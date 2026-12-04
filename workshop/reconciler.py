"""Idempotent state-graph reconciler, group parity invariants, and mutant read-back verifier."""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Mapping, Sequence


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


def _validate_tags(raw_tags: Any) -> tuple[str, ...]:
    if raw_tags is None:
        return ()
    if isinstance(raw_tags, (str, bytes)):
        raise ValueError("STRING_DELIMITER_FILTER_FORBIDDEN")
    return tuple(sorted({str(t) for t in raw_tags}))


def _normalize_node(raw: Mapping[str, Any], index: int, side: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{side}[{index}] must be a Mapping, got {type(raw).__name__}")
    raw_id = raw.get("instance_id")
    instance_id = None if raw_id is None else str(raw_id)
    if instance_id == "":
        raise ValueError(f"{side}[{index}].instance_id must be None or non-empty string")
    kind = raw.get("kind")
    if not isinstance(kind, str) or not kind:
        raise ValueError(f"{side}[{index}].kind must be a non-empty string, got {kind!r}")
    raw_parent = raw.get("parent_id")
    parent_id = None if raw_parent is None else str(raw_parent)
    raw_slot = raw.get("slot_key")
    slot_key = None if raw_slot is None else str(raw_slot)
    raw_attrs = raw.get("attributes")
    if raw_attrs is None:
        attrs: dict[str, Any] = {}
    elif isinstance(raw_attrs, Mapping):
        attrs = copy.deepcopy(dict(raw_attrs))
    else:
        raise ValueError(f"{side}[{index}].attributes must be a Mapping")
    tags = _validate_tags(raw.get("tags"))
    return {
        "instance_id": instance_id,
        "kind": kind,
        "parent_id": parent_id,
        "slot_key": slot_key,
        "attributes": attrs,
        "tags": tags,
    }


class StateReconciler:
    """Idempotent state-graph reconciler with safe tag filtering and parity invariants."""

    def diff_and_reconcile(
        self,
        desired_nodes: Sequence[Mapping[str, Any]],
        actual_nodes: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Pair desired and actual state nodes by instance_id then (kind, parent_id, slot_key)."""
        desired = [_normalize_node(n, idx, "desired_nodes") for idx, n in enumerate(desired_nodes)]
        actual = [_normalize_node(n, idx, "actual_nodes") for idx, n in enumerate(actual_nodes)]

        desired_seen_ids: set[str] = set()
        for idx, d in enumerate(desired):
            did = d["instance_id"]
            if did is not None:
                if did in desired_seen_ids:
                    raise ValueError(f"duplicate instance_id in desired_nodes: {did!r}")
                desired_seen_ids.add(did)

        actual_by_id: dict[str, int] = {}
        for idx, a in enumerate(actual):
            aid = a["instance_id"]
            if aid is not None:
                if aid in actual_by_id:
                    raise ValueError(f"duplicate instance_id in actual_nodes: {aid!r}")
                actual_by_id[aid] = idx

        matched_desired_to_actual: dict[int, int] = {}
        matched_actual: set[int] = set()
        heuristic_pairings = 0

        # Pass 1: exact instance_id matching
        for d_idx, d in enumerate(desired):
            did = d["instance_id"]
            if did is not None and did in actual_by_id:
                a_idx = actual_by_id[did]
                matched_desired_to_actual[d_idx] = a_idx
                matched_actual.add(a_idx)

        # Pass 2: deterministic fallback on (kind, parent_id, slot_key)
        unmatched_by_slot: dict[tuple[str, str | None, str | None], list[int]] = {}
        for a_idx, a in enumerate(actual):
            if a_idx in matched_actual:
                continue
            slot = (a["kind"], a["parent_id"], a["slot_key"])
            unmatched_by_slot.setdefault(slot, []).append(a_idx)

        for d_idx, d in enumerate(desired):
            if d_idx in matched_desired_to_actual:
                continue
            slot = (d["kind"], d["parent_id"], d["slot_key"])
            candidates = unmatched_by_slot.get(slot)
            if candidates:
                a_idx = candidates.pop(0)
                matched_desired_to_actual[d_idx] = a_idx
                matched_actual.add(a_idx)
                heuristic_pairings += 1

        actions: list[dict[str, Any]] = []
        reconciled_snapshot: list[dict[str, Any]] = []
        counts = {"create": 0, "update": 0, "noop": 0, "delete": 0}

        for d_idx, d in enumerate(desired):
            a_idx = matched_desired_to_actual.get(d_idx)
            if a_idx is None:
                resolved_id = d["instance_id"]
                counts["create"] += 1
                actions.append(
                    {
                        "op": "create",
                        "instance_id": resolved_id,
                        "kind": d["kind"],
                        "parent_id": d["parent_id"],
                        "slot_key": d["slot_key"],
                        "changed_fields": ["__created__"],
                    }
                )
            else:
                a = actual[a_idx]
                resolved_id = d["instance_id"] if d["instance_id"] is not None else a["instance_id"]
                changed_fields: list[str] = []
                if d["instance_id"] is not None and d["instance_id"] != a["instance_id"]:
                    changed_fields.append("instance_id")
                for field_name in ("kind", "parent_id", "slot_key", "attributes", "tags"):
                    if d[field_name] != a[field_name]:
                        changed_fields.append(field_name)
                op = "update" if changed_fields else "noop"
                counts[op] += 1
                actions.append(
                    {
                        "op": op,
                        "instance_id": resolved_id,
                        "kind": d["kind"],
                        "parent_id": d["parent_id"],
                        "slot_key": d["slot_key"],
                        "changed_fields": changed_fields,
                    }
                )

            reconciled_snapshot.append(
                {
                    "instance_id": resolved_id,
                    "kind": d["kind"],
                    "parent_id": d["parent_id"],
                    "slot_key": d["slot_key"],
                    "attributes": copy.deepcopy(d["attributes"]),
                    "tags": list(d["tags"]),
                }
            )

        delete_candidates = [
            actual[a_idx] for a_idx in range(len(actual)) if a_idx not in matched_actual
        ]
        delete_candidates.sort(
            key=lambda a: (
                a["instance_id"] or "",
                a["kind"],
                a["parent_id"] or "",
                a["slot_key"] or "",
            )
        )
        for a in delete_candidates:
            counts["delete"] += 1
            actions.append(
                {
                    "op": "delete",
                    "instance_id": a["instance_id"],
                    "kind": a["kind"],
                    "parent_id": a["parent_id"],
                    "slot_key": a["slot_key"],
                    "changed_fields": ["__deleted__"],
                }
            )

        return {
            "actions": actions,
            "reconciled_snapshot": reconciled_snapshot,
            "idempotent": counts["create"] == 0 and counts["update"] == 0 and counts["delete"] == 0,
            "heuristic_pairings": heuristic_pairings,
            "counts": counts,
        }

    @staticmethod
    def select_group_members(
        nodes: Sequence[Mapping[str, Any]],
        include_tags: Sequence[str] | frozenset[str],
    ) -> list[str]:
        """Select node IDs whose structured tags intersect include_tags using exact equality."""
        if isinstance(include_tags, (str, bytes)):
            raise ValueError("STRING_DELIMITER_FILTER_FORBIDDEN")
        wanted = frozenset(str(t) for t in include_tags)
        selected: list[str] = []
        seen_ids: set[str] = set()
        for idx, node in enumerate(nodes):
            if not isinstance(node, Mapping):
                raise TypeError(f"nodes[{idx}] must be a Mapping, got {type(node).__name__}")
            node_tags = frozenset(_validate_tags(node.get("tags")))
            raw_id = node.get("instance_id")
            if raw_id is None:
                raw_id = node.get("node_id")
            if raw_id is None:
                raw_id = node.get("id")
            if raw_id is None or str(raw_id) == "":
                raise ValueError(f"nodes[{idx}] must have a non-empty instance_id, node_id, or id")
            nid = str(raw_id)
            if wanted and (node_tags & wanted) and nid not in seen_ids:
                seen_ids.add(nid)
                selected.append(nid)
        return selected

    @staticmethod
    def assert_cross_group_parity(
        group_memberships: Mapping[str, Sequence[str]],
        required_equal_pairs: Sequence[tuple[str, str]],
    ) -> dict[str, Any]:
        """Assert that paired governance/execution groups contain identical member ID sets."""
        mismatches: list[dict[str, Any]] = []
        for pair in required_equal_pairs:
            if len(pair) != 2:
                raise ValueError(f"required_equal_pairs entry must be 2-tuple, got {pair!r}")
            g1, g2 = str(pair[0]), str(pair[1])
            raw_a = group_memberships.get(g1, ())
            raw_b = group_memberships.get(g2, ())
            if isinstance(raw_a, (str, bytes)) or isinstance(raw_b, (str, bytes)):
                raise ValueError("STRING_DELIMITER_FILTER_FORBIDDEN")
            set_a = {str(x) for x in raw_a}
            set_b = {str(x) for x in raw_b}
            if set_a != set_b:
                mismatches.append(
                    {
                        "pair": (g1, g2),
                        "first_group": g1,
                        "second_group": g2,
                        "missing_in_first": sorted(set_b - set_a),
                        "missing_in_second": sorted(set_a - set_b),
                    }
                )
        return {
            "passed": len(mismatches) == 0,
            "code": None if not mismatches else "CROSS_GROUP_DESYNC",
            "mismatches": mismatches,
        }

    @staticmethod
    def resolve_resident_resource(
        planned_resource: Mapping[str, Any],
        resident_resources: Sequence[Mapping[str, Any]],
        *,
        max_size_delta: float = 1.0,
        coupled_formulas: Mapping[str, Callable[[Mapping[str, Any], Mapping[str, Any]], Any]] | None = None,
        planned_params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Bind a compatible resident resource on name collision and recompute coupled parameters."""
        tol = _non_negative_float(max_size_delta, "max_size_delta")
        planned = dict(planned_resource)
        planned_name = planned.get("name")
        planned_class = planned.get("resource_class")
        planned_size = (
            _finite_float(planned["nominal_size"], "planned_resource.nominal_size")
            if planned.get("nominal_size") is not None
            else None
        )
        base_params = copy.deepcopy(dict(planned_params or {}))

        def _is_compatible(res: Mapping[str, Any]) -> tuple[bool, float]:
            res_class = res.get("resource_class")
            if planned_class is not None and res_class is not None and str(res_class) != str(planned_class):
                return False, float("inf")
            res_size_raw = res.get("nominal_size")
            if planned_size is not None and res_size_raw is not None:
                res_size = _finite_float(res_size_raw, "resident_resource.nominal_size")
                delta = abs(res_size - planned_size)
                if delta > tol + 1e-12:
                    return False, delta
                return True, delta
            return True, 0.0

        same_name_residents = [
            dict(r)
            for r in resident_resources
            if planned_name is not None and r.get("name") == planned_name
        ]

        bound_resource: dict[str, Any] | None = None
        binding_mode: str

        if same_name_residents:
            compatible_matches: list[tuple[float, dict[str, Any]]] = []
            for r in same_name_residents:
                ok, delta = _is_compatible(r)
                if ok:
                    compatible_matches.append((delta, r))
            if not compatible_matches:
                return {
                    "passed": False,
                    "code": "NAME_COLLISION_INCOMPATIBLE",
                    "binding_mode": "name_collision_incompatible",
                    "bound_resource": None,
                    "recomputed_params": base_params,
                    "changed_params": [],
                }
            compatible_matches.sort(key=lambda item: item[0])
            bound_resource = compatible_matches[0][1]
            binding_mode = "reused_resident"
        elif planned_name is None:
            compatible_matches = []
            for r in resident_resources:
                ok, delta = _is_compatible(r)
                if ok:
                    compatible_matches.append((delta, dict(r)))
            if compatible_matches:
                compatible_matches.sort(key=lambda item: item[0])
                bound_resource = compatible_matches[0][1]
                binding_mode = "reused_resident"
            else:
                bound_resource = planned
                binding_mode = "insert_planned"
        else:
            bound_resource = planned
            binding_mode = "insert_planned"

        recomputed_params = copy.deepcopy(base_params)
        for param_name, formula in (coupled_formulas or {}).items():
            recomputed_params[str(param_name)] = formula(bound_resource, base_params)

        changed_params = sorted(
            k
            for k, v in recomputed_params.items()
            if k not in base_params or base_params[k] != v
        )
        return {
            "passed": True,
            "code": None,
            "binding_mode": binding_mode,
            "bound_resource": bound_resource,
            "recomputed_params": recomputed_params,
            "changed_params": changed_params,
        }

    @staticmethod
    def compute_selective_invalidation(
        before_digests: Mapping[str, str],
        after_digests: Mapping[str, str],
        operations: Sequence[Mapping[str, Any]],
        *,
        global_barrier_nodes: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Invalidate only operations referencing changed nodes or affected by global barriers."""
        all_nodes = set(before_digests.keys()) | set(after_digests.keys())
        changed_nodes = {
            str(node)
            for node in all_nodes
            if before_digests.get(node) != after_digests.get(node)
        }
        barrier_set = {str(n) for n in global_barrier_nodes}
        barrier_changed = bool(changed_nodes & barrier_set)

        invalidated_op_ids: list[str] = []
        preserved_op_ids: list[str] = []
        for idx, op in enumerate(operations):
            op_id = str(op.get("op_id") or f"op-{idx}")
            raw_refs = op.get("referenced_nodes", ())
            if isinstance(raw_refs, (str, bytes)):
                raise ValueError("STRING_DELIMITER_FILTER_FORBIDDEN")
            refs = {str(r) for r in raw_refs}
            uses_barrier = bool(op.get("uses_global_barrier", False))
            if (uses_barrier and barrier_changed) or bool(refs & changed_nodes):
                invalidated_op_ids.append(op_id)
            else:
                preserved_op_ids.append(op_id)

        return {
            "changed_nodes": sorted(changed_nodes),
            "barrier_changed": barrier_changed,
            "invalidated_op_ids": invalidated_op_ids,
            "preserved_op_ids": preserved_op_ids,
        }


def default_readback_gate(
    planned: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    float_tol: float = 1e-6,
) -> dict[str, Any]:
    """Strict structural and numerical read-back parity gate for verifying applied state."""
    tol = _non_negative_float(float_tol, "float_tol")
    diffs: list[dict[str, Any]] = []
    codes: list[str] = []

    def _walk(exp: Any, obs: Any, path: str) -> None:
        if isinstance(exp, bool) or isinstance(obs, bool):
            if type(exp) is not type(obs) or exp != obs:
                codes.append("STATE_TOGGLE_MISMATCH")
                diffs.append({"path": path, "expected": exp, "observed": obs})
            return
        if isinstance(exp, (int, float)) and isinstance(obs, (int, float)):
            f_exp = float(exp)
            f_obs = float(obs)
            if not (math.isfinite(f_exp) and math.isfinite(f_obs)) or abs(f_exp - f_obs) > tol:
                codes.append("NUMERIC_DRIFT_MISMATCH")
                diffs.append({"path": path, "expected": exp, "observed": obs})
            return
        if isinstance(exp, Mapping) and isinstance(obs, Mapping):
            exp_keys = set(exp.keys())
            obs_keys = set(obs.keys())
            if exp_keys != obs_keys:
                codes.append("SCHEMA_KEY_MISMATCH")
                diffs.append(
                    {
                        "path": path,
                        "missing": sorted(str(k) for k in exp_keys - obs_keys),
                        "extra": sorted(str(k) for k in obs_keys - exp_keys),
                    }
                )
            for key in sorted(exp_keys & obs_keys, key=str):
                _walk(exp[key], obs[key], f"{path}.{key}")
            return
        if isinstance(exp, (list, tuple)) and isinstance(obs, (list, tuple)):
            if len(exp) != len(obs):
                codes.append("SCOPE_CARDINALITY_MISMATCH")
                diffs.append({"path": path, "expected_len": len(exp), "observed_len": len(obs)})
            for i in range(min(len(exp), len(obs))):
                _walk(exp[i], obs[i], f"{path}[{i}]")
            return
        if isinstance(exp, (set, frozenset)) and isinstance(obs, (set, frozenset)):
            if exp != obs:
                codes.append("SCOPE_SET_MISMATCH")
                diffs.append({"path": path, "expected": sorted(map(str, exp)), "observed": sorted(map(str, obs))})
            return
        if type(exp) is not type(obs) or exp != obs:
            code = "IDENTIFIER_MISMATCH" if isinstance(exp, str) else "READBACK_VALUE_MISMATCH"
            codes.append(code)
            diffs.append({"path": path, "expected": exp, "observed": obs})

    _walk(planned, actual, "$")
    return {
        "passed": len(diffs) == 0,
        "code": None if not codes else codes[0],
        "diffs": diffs,
    }


def _mutate_first_matching_field(
    obj: Any,
    preferred_keys: tuple[str, ...],
    predicate: Callable[[str, Any], bool],
    mutator: Callable[[Any], Any],
) -> bool:
    """Walk dict/list structure preferring named keys, falling back to first predicate match."""
    def _visit(node: Any, key_filter: set[str] | None) -> bool:
        if isinstance(node, dict):
            for k in list(node.keys()):
                v = node[k]
                if (key_filter is None or k in key_filter) and predicate(k, v):
                    node[k] = mutator(v)
                    return True
            for v in node.values():
                if _visit(v, key_filter):
                    return True
        elif isinstance(node, list):
            for item in node:
                if _visit(item, key_filter):
                    return True
        return False

    if _visit(obj, set(preferred_keys)):
        return True
    return _visit(obj, None)


def _default_mutants_for_spec(planned_spec: Mapping[str, Any]) -> list[tuple[str, Callable[[dict[str, Any]], None]]]:
    def _mutate_axis(doc: dict[str, Any]) -> None:
        def _pred(_k: str, v: Any) -> bool:
            if isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                return True
            return isinstance(v, (int, float)) and not isinstance(v, bool)

        def _mut(v: Any) -> Any:
            if isinstance(v, list):
                out = list(v)
                out[0] = float(out[0]) + 0.5
                return out
            return float(v) + 0.5

        _mutate_first_matching_field(
            doc, ("axis", "axes", "origin", "direction", "offset", "vector"), _pred, _mut
        )

    def _mutate_resource_id(doc: dict[str, Any]) -> None:
        _mutate_first_matching_field(
            doc,
            ("resource_id", "unit_id", "asset_id", "config_id", "id"),
            lambda _k, v: isinstance(v, str),
            lambda v: f"{v}__swapped",
        )

    def _mutate_state_toggle(doc: dict[str, Any]) -> None:
        _mutate_first_matching_field(
            doc,
            ("enabled", "active", "armed", "verified", "locked"),
            lambda _k, v: isinstance(v, bool),
            lambda v: not v,
        )

    def _mutate_dependent_param(doc: dict[str, Any]) -> None:
        def _pred(k: str, v: Any) -> bool:
            if k in ("axis", "axes", "origin", "direction"):
                return False
            return isinstance(v, (int, float)) and not isinstance(v, bool)

        _mutate_first_matching_field(
            doc,
            ("dependent_param", "step_limit", "span_limit", "margin", "clearance", "depth_limit", "value"),
            _pred,
            lambda v: float(v) * 1.5 + 1.0,
        )

    def _mutate_scope_ids(doc: dict[str, Any]) -> None:
        def _pred(_k: str, v: Any) -> bool:
            return isinstance(v, list) and len(v) >= 1 and all(isinstance(x, str) for x in v)

        def _mut(v: list[str]) -> list[str]:
            return list(v[:-1]) if len(v) > 1 else []

        _mutate_first_matching_field(
            doc,
            ("scope_ids", "member_ids", "node_ids", "target_ids", "elements"),
            _pred,
            _mut,
        )

    candidates = [
        ("axis_drift", _mutate_axis),
        ("resource_id_swap", _mutate_resource_id),
        ("state_toggle_flip", _mutate_state_toggle),
        ("dependent_param_stale", _mutate_dependent_param),
        ("scope_ids_drop", _mutate_scope_ids),
    ]
    applicable: list[tuple[str, Callable[[dict[str, Any]], None]]] = []
    for name, fn in candidates:
        probe = copy.deepcopy(dict(planned_spec))
        fn(probe)
        if probe != dict(planned_spec):
            applicable.append((name, fn))
    return applicable


def verify_readback_gate_with_mutants(
    gate_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]],
    planned_spec: Mapping[str, Any],
    *,
    mutants: Sequence[tuple[str, Callable[[dict[str, Any]], None]]] | None = None,
) -> dict[str, Any]:
    """Verify a read-back gate passes clean specs and kills all planted single-field mutants."""
    clean_actual = copy.deepcopy(dict(planned_spec))
    clean_result = gate_fn(planned_spec, clean_actual)
    if clean_result.get("passed") is not True:
        return {
            "all_killed": False,
            "clean_passed": False,
            "code": "CLEAN_READBACK_REJECTED",
            "mutants_tested": 0,
            "killed": [],
            "survivors": [],
        }

    mutant_suite = list(mutants) if mutants is not None else _default_mutants_for_spec(planned_spec)
    if not mutant_suite:
        raise ValueError("No applicable mutants could be constructed for planned_spec")

    killed: list[dict[str, Any]] = []
    survivors: list[dict[str, Any]] = []
    for mutant_name, mutate_fn in mutant_suite:
        mutated = copy.deepcopy(dict(planned_spec))
        mutate_fn(mutated)
        res = gate_fn(planned_spec, mutated)
        passed = res.get("passed")
        code = res.get("code")
        if passed is False and isinstance(code, str) and code.strip() != "":
            killed.append({"mutant": mutant_name, "code": code})
        else:
            reason = "ACCEPTED_MUTANT" if passed is not False else "MISSING_ERROR_CODE"
            survivors.append({"mutant": mutant_name, "reason": reason, "gate_result": dict(res)})

    return {
        "all_killed": len(survivors) == 0,
        "clean_passed": True,
        "code": None if not survivors else "MUTANT_SURVIVED",
        "mutants_tested": len(mutant_suite),
        "killed": killed,
        "survivors": survivors,
    }
