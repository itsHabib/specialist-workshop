"""Role-separated option permissions with explicit veto overrides and cross-stage obligation conservation audits."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations, product
from types import MappingProxyType
from typing import Any


def _validate_nonempty_str(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _validate_pos_int(value: object, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be an integer >= 1")
    return value


def _unique_nonempty_strings(values: object, label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{label} must be an iterable of unique nonempty strings")
    raw_items = sorted(values, key=str) if isinstance(values, (set, frozenset)) else list(values)
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in raw_items:
        clean = _validate_nonempty_str(raw, label)
        if clean in seen:
            raise ValueError(f"duplicate {label}: {clean!r}")
        seen.add(clean)
        ordered.append(clean)
    return tuple(ordered)


def _dedup_nonempty_strings(values: object, label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{label} must be an iterable of nonempty strings")
    raw_items = sorted(values, key=str) if isinstance(values, (set, frozenset)) else list(values)
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in raw_items:
        clean = _validate_nonempty_str(raw, label)
        if clean not in seen:
            seen.add(clean)
            ordered.append(clean)
    return tuple(ordered)


@dataclass(frozen=True)
class RolePermissionState:
    """Role-separated option grants with explicit vetoes, acyclic inheritance, and creation gates."""

    candidate_options: tuple[str, ...]
    created_options: tuple[str, ...]
    role_grants: Mapping[str, Mapping[str, bool | None]]
    inherit_from: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    roles_requiring_created: frozenset[str] = frozenset()
    inherit_requires_confirmation: bool = False

    def __post_init__(self) -> None:
        cand_tuple = _unique_nonempty_strings(self.candidate_options, "candidate_options entry")
        cand_set = frozenset(cand_tuple)

        created_tuple = _unique_nonempty_strings(self.created_options, "created_options entry")
        if not (frozenset(created_tuple) <= cand_set):
            raise ValueError("created_options must be a subset of candidate_options")

        if not isinstance(self.role_grants, Mapping) or not self.role_grants:
            raise ValueError("role_grants must be a nonempty mapping of role names to option grants")

        clean_grants: dict[str, Mapping[str, bool | None]] = {}
        for raw_role, grants_map in self.role_grants.items():
            role = _validate_nonempty_str(raw_role, "role_grants role name")
            if not isinstance(grants_map, Mapping):
                raise ValueError(f"role_grants[{role!r}] must be a mapping")
            role_dict: dict[str, bool | None] = {}
            for raw_opt, grant_val in grants_map.items():
                opt = _validate_nonempty_str(raw_opt, f"role_grants[{role!r}] option")
                if opt not in cand_set:
                    raise ValueError(
                        f"role_grants[{role!r}] references unknown option {opt!r} outside candidate_options"
                    )
                if grant_val is not None and type(grant_val) is not bool:
                    raise ValueError(
                        f"role_grants[{role!r}][{opt!r}] must be True, False, or None"
                    )
                role_dict[opt] = grant_val
            clean_grants[role] = MappingProxyType(role_dict)

        known_roles = frozenset(clean_grants.keys())

        if not isinstance(self.inherit_from, Mapping):
            raise ValueError("inherit_from must be a mapping")
        clean_inherit: dict[str, tuple[str, ...]] = {}
        for raw_child, raw_parents in self.inherit_from.items():
            child = _validate_nonempty_str(raw_child, "inherit_from key")
            if child not in known_roles:
                raise ValueError(f"inherit_from references unknown role {child!r}")
            parents = _unique_nonempty_strings(raw_parents, f"inherit_from[{child!r}] entry")
            for parent in parents:
                if parent not in known_roles:
                    raise ValueError(
                        f"inherit_from[{child!r}] references unknown parent role {parent!r}"
                    )
            if parents:
                clean_inherit[child] = parents

        # Verify inherit_from forms a strict DAG (0=unvisited, 1=visiting, 2=visited).
        visit_state: dict[str, int] = {}

        def _check_acyclic(role_name: str) -> None:
            st = visit_state.get(role_name, 0)
            if st == 1:
                raise ValueError(f"inherit_from contains a cycle involving role {role_name!r}")
            if st == 2:
                return
            visit_state[role_name] = 1
            for parent_role in clean_inherit.get(role_name, ()):
                _check_acyclic(parent_role)
            visit_state[role_name] = 2

        for role_name in clean_grants:
            _check_acyclic(role_name)

        req_created_tuple = _dedup_nonempty_strings(
            self.roles_requiring_created, "roles_requiring_created entry"
        )
        for req_role in req_created_tuple:
            if req_role not in known_roles:
                raise ValueError(f"roles_requiring_created references unknown role {req_role!r}")

        if type(self.inherit_requires_confirmation) is not bool:
            raise ValueError("inherit_requires_confirmation must be a bool")

        object.__setattr__(self, "candidate_options", cand_tuple)
        object.__setattr__(self, "created_options", created_tuple)
        object.__setattr__(self, "role_grants", MappingProxyType(clean_grants))
        object.__setattr__(self, "inherit_from", MappingProxyType(clean_inherit))
        object.__setattr__(self, "roles_requiring_created", frozenset(req_created_tuple))


def resolve_effective_role_options(
    state: RolePermissionState,
) -> dict[str, dict[str, tuple[str, ...]]]:
    """Compute authorized, vetoed, possible, and blocked_uncreated options per role."""
    if not isinstance(state, RolePermissionState):
        raise ValueError("state must be a RolePermissionState")

    topo_roles: list[str] = []
    seen_roles: set[str] = set()

    def _visit_topo(role_name: str) -> None:
        if role_name in seen_roles:
            return
        seen_roles.add(role_name)
        for parent_role in state.inherit_from.get(role_name, ()):
            _visit_topo(parent_role)
        topo_roles.append(role_name)

    for role_name in state.role_grants:
        _visit_topo(role_name)

    effective_grants: dict[str, dict[str, bool | None]] = {}
    for role_name in topo_roles:
        explicit_map = state.role_grants[role_name]
        parents = state.inherit_from.get(role_name, ())
        role_eff: dict[str, bool | None] = {}
        for opt in state.candidate_options:
            explicit = explicit_map.get(opt, None)
            if explicit is True:
                role_eff[opt] = True
            elif explicit is False:
                role_eff[opt] = False
            elif not state.inherit_requires_confirmation and any(
                effective_grants[parent][opt] is True for parent in parents
            ):
                role_eff[opt] = True
            else:
                role_eff[opt] = None
        effective_grants[role_name] = role_eff

    created_set = frozenset(state.created_options)
    resolved: dict[str, dict[str, tuple[str, ...]]] = {}
    for role_name in state.role_grants:
        explicit_map = state.role_grants[role_name]
        role_eff = effective_grants[role_name]
        needs_created = role_name in state.roles_requiring_created

        authorized = tuple(
            opt
            for opt in state.candidate_options
            if role_eff[opt] is True and (not needs_created or opt in created_set)
        )
        vetoed = tuple(
            opt
            for opt in state.candidate_options
            if explicit_map.get(opt, None) is False
        )
        possible = tuple(
            opt
            for opt in state.candidate_options
            if explicit_map.get(opt, None) is not False
        )
        blocked_uncreated = tuple(
            opt
            for opt in state.candidate_options
            if needs_created and role_eff[opt] is True and opt not in created_set
        )
        resolved[role_name] = {
            "authorized": authorized,
            "vetoed": vetoed,
            "possible": possible,
            "blocked_uncreated": blocked_uncreated,
        }
    return resolved


evaluate_role_permissions = resolve_effective_role_options


def _validate_role_decision(
    decision: object,
    known_roles: frozenset[str],
) -> tuple[str, str] | None:
    if decision is None:
        return None
    if not isinstance(decision, tuple) or len(decision) != 2:
        raise ValueError("decide_item must return (role_name, action_label) or None")
    raw_role, raw_action = decision
    role_name = _validate_nonempty_str(raw_role, "decide_item role_name")
    action_label = _validate_nonempty_str(raw_action, "decide_item action_label")
    if role_name not in known_roles:
        raise ValueError(f"decide_item returned unknown role {role_name!r}")
    return role_name, action_label


def partition_role_conditioned_items(
    items: Iterable[str],
    state: RolePermissionState,
    decide_item: Callable[[str, Mapping[str, frozenset[str]]], tuple[str, str] | None],
    *,
    max_combinations: int = 4096,
) -> dict[str, Any]:
    """Authorize item assignments only when invariant across all unconfirmed role/creation supersets."""
    if not isinstance(state, RolePermissionState):
        raise ValueError("state must be a RolePermissionState")
    if not callable(decide_item):
        raise ValueError("decide_item must be callable")
    _validate_pos_int(max_combinations, "max_combinations")

    if isinstance(items, (str, bytes, bytearray, Mapping)) or not isinstance(items, Iterable):
        raise ValueError("items must be an iterable of unique nonempty strings")
    item_list = list(_unique_nonempty_strings(items, "item"))
    if not item_list:
        raise ValueError("items must not be empty")

    resolved = resolve_effective_role_options(state)
    roles = tuple(resolved.keys())
    known_roles = frozenset(roles)

    role_supersets: dict[str, list[frozenset[str]]] = {}
    total_unconfirmed_bits = 0
    for role_name in roles:
        auth_set = frozenset(resolved[role_name]["authorized"])
        poss_tuple = resolved[role_name]["possible"]
        rem = [opt for opt in poss_tuple if opt not in auth_set]
        total_unconfirmed_bits += len(rem)

    if total_unconfirmed_bits >= max_combinations.bit_length():
        raise ValueError(
            f"2 ** {total_unconfirmed_bits} role-option combinations exceed "
            f"max_combinations ({max_combinations})"
        )

    for role_name in roles:
        auth_set = frozenset(resolved[role_name]["authorized"])
        poss_tuple = resolved[role_name]["possible"]
        rem = [opt for opt in poss_tuple if opt not in auth_set]
        role_supersets[role_name] = [
            auth_set | frozenset(sub)
            for size in range(len(rem) + 1)
            for sub in combinations(rem, size)
        ]

    combo_tuples = list(product(*(role_supersets[role_name] for role_name in roles)))
    combo_maps: list[Mapping[str, frozenset[str]]] = [
        MappingProxyType(dict(zip(roles, combo))) for combo in combo_tuples
    ]
    created_target_tuple = tuple(
        frozenset(resolved[role_name]["authorized"])
        | frozenset(resolved[role_name]["blocked_uncreated"])
        for role_name in roles
    )
    created_combo_idx = combo_tuples.index(created_target_tuple)

    authorized_actions: dict[str, dict[str, str]] = {}
    pending_items: list[str] = []
    pending_missing_creation: list[str] = []
    unclaimed_items: list[str] = []

    for item in item_list:
        decisions = [
            _validate_role_decision(decide_item(item, cmap), known_roles)
            for cmap in combo_maps
        ]
        base_decision = decisions[0]
        if all(d is None for d in decisions):
            unclaimed_items.append(item)
        elif base_decision is not None and all(d == base_decision for d in decisions):
            authorized_actions[item] = {
                "role": base_decision[0],
                "action": base_decision[1],
            }
        else:
            pending_items.append(item)
            if decisions[created_combo_idx] != base_decision:
                pending_missing_creation.append(item)

    return {
        "total_items": len(item_list),
        "authorized_count": len(authorized_actions),
        "pending_count": len(pending_items),
        "pending_missing_creation_count": len(pending_missing_creation),
        "unclaimed_count": len(unclaimed_items),
        "authorized_actions": authorized_actions,
        "pending_items": pending_items,
        "pending_missing_creation": pending_missing_creation,
        "unclaimed_items": unclaimed_items,
        "combinations_checked": len(combo_maps),
    }


@dataclass(frozen=True)
class DeferralRecord:
    """Explicit obligation handoff deferral from one pipeline stage to another."""

    obligation_id: str
    from_stage: str
    to_stage: str
    reason: str = ""

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.obligation_id, "obligation_id")
        _validate_nonempty_str(self.from_stage, "from_stage")
        _validate_nonempty_str(self.to_stage, "to_stage")
        if self.from_stage == self.to_stage:
            raise ValueError("from_stage and to_stage must differ")
        if type(self.reason) is not str:
            raise ValueError("reason must be a string")


def audit_obligation_ownership(
    expected_obligations: Iterable[str],
    stage_claims: Mapping[str, Iterable[str]],
    *,
    deferrals: Iterable[DeferralRecord] = (),
    allowed_unclaimed: Iterable[str] = (),
) -> dict[str, Any]:
    """Audit exact cross-stage obligation conservation, dropped deferrals, and duplicate claims."""
    expected_tuple = _unique_nonempty_strings(expected_obligations, "expected_obligations entry")
    if not expected_tuple:
        raise ValueError("expected_obligations must not be empty")
    expected_set = frozenset(expected_tuple)

    if not isinstance(stage_claims, Mapping):
        raise ValueError("stage_claims must be a mapping")
    claims_by_ob: dict[str, set[str]] = defaultdict(set)
    for raw_stage, raw_claims in stage_claims.items():
        stage_name = _validate_nonempty_str(raw_stage, "stage_claims stage name")
        stage_obs = _dedup_nonempty_strings(raw_claims, f"stage_claims[{stage_name!r}] entry")
        for ob_id in stage_obs:
            claims_by_ob[ob_id].add(stage_name)

    allowed_tuple = _dedup_nonempty_strings(allowed_unclaimed, "allowed_unclaimed entry")
    allowed_set = frozenset(allowed_tuple)
    if not (allowed_set <= expected_set):
        raise ValueError("allowed_unclaimed must be a subset of expected_obligations")

    if isinstance(deferrals, (str, bytes, bytearray, Mapping)) or not isinstance(deferrals, Iterable):
        raise ValueError("deferrals must be an iterable of DeferralRecord")
    deferral_list: list[DeferralRecord] = []
    deferrals_by_ob: dict[str, list[DeferralRecord]] = defaultdict(list)
    seen_deferral_edges: set[tuple[str, str, str]] = set()
    for rec in deferrals:
        if not isinstance(rec, DeferralRecord):
            raise ValueError("each deferral must be a DeferralRecord")
        if rec.from_stage == rec.to_stage:
            raise ValueError("deferral from_stage and to_stage must differ")
        if rec.obligation_id not in expected_set:
            raise ValueError(
                f"deferral obligation_id {rec.obligation_id!r} must be in expected_obligations"
            )
        edge_key = (rec.obligation_id, rec.from_stage, rec.to_stage)
        if edge_key in seen_deferral_edges:
            raise ValueError(
                f"duplicate deferral for obligation {rec.obligation_id!r} "
                f"from {rec.from_stage!r} to {rec.to_stage!r}"
            )
        seen_deferral_edges.add(edge_key)
        deferral_list.append(rec)
        deferrals_by_ob[rec.obligation_id].append(rec)

    def _stage_resolves_obligation(ob_id: str, stage: str, visiting: frozenset[str] = frozenset()) -> bool:
        if stage in visiting:
            return False
        owners_set = claims_by_ob.get(ob_id, set())
        outgoing = [d for d in deferrals_by_ob.get(ob_id, []) if d.from_stage == stage]
        if stage in owners_set:
            return len(outgoing) == 0
        if not outgoing:
            return False
        next_visiting = visiting | {stage}
        return all(_stage_resolves_obligation(ob_id, nxt.to_stage, next_visiting) for nxt in outgoing)

    dropped_deferrals: list[dict[str, str]] = []
    for rec in deferral_list:
        if not _stage_resolves_obligation(rec.obligation_id, rec.to_stage):
            dropped_deferrals.append(
                {
                    "obligation_id": rec.obligation_id,
                    "from_stage": rec.from_stage,
                    "to_stage": rec.to_stage,
                    "reason": rec.reason,
                }
            )

    single_owner_covered: list[str] = []
    orphaned_unclaimed: list[str] = []
    intentionally_unclaimed: list[str] = []
    duplicate_owners: dict[str, list[str]] = {}
    contradicted_single_owner: list[str] = []

    for ob_id in sorted(expected_set):
        owners_set = claims_by_ob.get(ob_id, set())
        owners = sorted(owners_set)
        ob_deferrals = deferrals_by_ob.get(ob_id, [])
        deferral_contradicted = any(
            d.from_stage in owners_set or not _stage_resolves_obligation(ob_id, d.to_stage)
            for d in ob_deferrals
        )
        if len(owners) == 0:
            if ob_id in allowed_set and not ob_deferrals:
                intentionally_unclaimed.append(ob_id)
            else:
                orphaned_unclaimed.append(ob_id)
        elif len(owners) == 1:
            if not deferral_contradicted:
                single_owner_covered.append(ob_id)
            else:
                contradicted_single_owner.append(ob_id)
        else:
            duplicate_owners[ob_id] = owners

    unexpected_claims: dict[str, list[str]] = {
        ob_id: sorted(claims_by_ob[ob_id])
        for ob_id in sorted(claims_by_ob)
        if ob_id not in expected_set
    }

    manual_review_required = sorted(
        set(orphaned_unclaimed) | set(duplicate_owners) | set(contradicted_single_owner)
    )
    conserved = (
        len(manual_review_required) == 0
        and len(unexpected_claims) == 0
        and len(dropped_deferrals) == 0
    )

    return {
        "total_expected": len(expected_set),
        "single_owner_covered": single_owner_covered,
        "orphaned_unclaimed": orphaned_unclaimed,
        "dropped_deferrals": dropped_deferrals,
        "duplicate_owners": duplicate_owners,
        "unexpected_claims": unexpected_claims,
        "intentionally_unclaimed": intentionally_unclaimed,
        "manual_review_required": manual_review_required,
        "conserved": conserved,
    }
