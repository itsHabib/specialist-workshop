"""Four-state declarative ownership reconciler with human-override freeze and dirty-scope readback."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any, Callable, Mapping, Sequence


class OwnershipState(str, Enum):
    """Disjoint ownership classifications for every managed or observed entity."""

    MISSING_CREATE = "missing_create"
    OWNED_CLEAN = "owned_clean"
    HUMAN_TAKEN_OVER_FREEZE = "human_taken_over_freeze"
    FOREIGN_LINEAGE_ABORT = "foreign_lineage_abort"
    UNMANAGED_IGNORE = "unmanaged_ignore"


def canonical_payload_hash(payload: Any) -> str:
    """Return a deterministic SHA-256 digest of a JSON-serializable payload."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class DesiredEntity:
    """Target declarative specification for one managed entity."""

    entity_key: str
    payload: Any
    prefer_in_place: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.entity_key, str) or not self.entity_key:
            raise ValueError("entity_key must be a non-empty string")

    @property
    def payload_hash(self) -> str:
        return canonical_payload_hash(self.payload)


@dataclass(frozen=True)
class LiveEntity:
    """Observed live entity in the target document or state store."""

    entity_key: str
    live_uuid: str
    payload: Any
    owner_lineage_id: str | None = None
    last_applied_hash: str | None = None
    supports_in_place_update: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.entity_key, str) or not self.entity_key:
            raise ValueError("entity_key must be a non-empty string")
        if not isinstance(self.live_uuid, str) or not self.live_uuid:
            raise ValueError("live_uuid must be a non-empty string")

    @property
    def live_hash(self) -> str:
        return canonical_payload_hash(self.payload)


@dataclass(frozen=True)
class ReconcileAction:
    """Planned or executed declarative reconciliation step for one entity."""

    action_kind: str  # create | update_in_place | recreate_rotate_id | noop | freeze_human_override | ignore_unmanaged | abort_foreign_lineage
    ownership_state: OwnershipState
    entity_key: str
    reason: str
    live_uuid: str | None = None
    desired_hash: str | None = None
    live_hash: str | None = None

    @property
    def is_write(self) -> bool:
        return self.action_kind in {"create", "update_in_place", "recreate_rotate_id"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_kind": self.action_kind,
            "ownership_state": self.ownership_state.value,
            "entity_key": self.entity_key,
            "reason": self.reason,
            "live_uuid": self.live_uuid,
            "desired_hash": self.desired_hash,
            "live_hash": self.live_hash,
        }


@dataclass(frozen=True)
class ReconcilePlan:
    """Pure diff plan produced before issuing any mutating writes."""

    lineage_id: str
    actions: tuple[ReconcileAction, ...]
    write_count: int
    frozen_human_keys: tuple[str, ...]
    foreign_conflict_keys: tuple[str, ...]
    unmanaged_keys: tuple[str, ...]
    aborted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "lineage_id": self.lineage_id,
            "actions": [a.to_dict() for a in self.actions],
            "write_count": self.write_count,
            "frozen_human_keys": list(self.frozen_human_keys),
            "foreign_conflict_keys": list(self.foreign_conflict_keys),
            "unmanaged_keys": list(self.unmanaged_keys),
            "aborted": self.aborted,
        }


@dataclass(frozen=True)
class ReconcileRunResult:
    """End-to-end Pass-1 apply + dirty-scope Pass-2 convergence receipt."""

    pass1_plan: ReconcilePlan
    pass2_plan: ReconcilePlan | None
    pass1_writes: int
    pass2_writes: int
    converged: bool
    dirty_keys_verified: tuple[str, ...]
    untouched_reads_avoided: int
    aborted: bool
    errors: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass1_plan": self.pass1_plan.to_dict(),
            "pass2_plan": None if self.pass2_plan is None else self.pass2_plan.to_dict(),
            "pass1_writes": self.pass1_writes,
            "pass2_writes": self.pass2_writes,
            "converged": self.converged,
            "dirty_keys_verified": list(self.dirty_keys_verified),
            "untouched_reads_avoided": self.untouched_reads_avoided,
            "aborted": self.aborted,
            "errors": list(self.errors),
        }


class FourStateOwnershipReconciler:
    """Declarative reconciler with all-or-abort foreign checks and human-takeover freeze.

    Invariants enforced on every plan:
      1. Foreign lineage conflict aborts the entire merge with 0 writes when
         strict_all_or_abort=True (never partial-adopt and duplicate entities).
      2. Owned entities whose live hash drifted from last_applied_hash are
         frozen as HUMAN_TAKEN_OVER_FREEZE unless explicitly listed in force_reset_keys.
      3. Extra live entities with owner_lineage_id=None are strictly ignored.
      4. Pass-2 settle verification re-reads only the K mutated keys (O(K)),
         confirming idempotence (0 writes on Pass 2) without re-scanning N untouched items.
    """

    def __init__(
        self,
        lineage_id: str,
        *,
        strict_all_or_abort: bool = True,
    ) -> None:
        if not isinstance(lineage_id, str) or not lineage_id:
            raise ValueError("lineage_id must be a non-empty string")
        self.lineage_id = lineage_id
        self.strict_all_or_abort = strict_all_or_abort

    def classify_entity(
        self,
        desired: DesiredEntity | None,
        live: LiveEntity | None,
        *,
        force_reset: bool = False,
    ) -> OwnershipState:
        if live is None:
            return OwnershipState.MISSING_CREATE
        if live.owner_lineage_id is not None and live.owner_lineage_id != self.lineage_id:
            return OwnershipState.FOREIGN_LINEAGE_ABORT
        if desired is None:
            if live.owner_lineage_id is None:
                return OwnershipState.UNMANAGED_IGNORE
            # Owned previously but no longer desired: treat conservatively as unmanaged/freeze.
            return OwnershipState.UNMANAGED_IGNORE
        if (
            not force_reset
            and live.owner_lineage_id == self.lineage_id
            and live.last_applied_hash is not None
            and live.live_hash != live.last_applied_hash
        ):
            return OwnershipState.HUMAN_TAKEN_OVER_FREEZE
        return OwnershipState.OWNED_CLEAN

    def plan(
        self,
        desired_entities: Sequence[DesiredEntity],
        live_entities: Sequence[LiveEntity],
        *,
        force_reset_keys: Sequence[str] = (),
    ) -> ReconcilePlan:
        desired_by_key: dict[str, DesiredEntity] = {}
        for d in desired_entities:
            if d.entity_key in desired_by_key:
                raise ValueError(f"Duplicate desired entity_key: {d.entity_key!r}")
            desired_by_key[d.entity_key] = d

        live_by_key: dict[str, LiveEntity] = {}
        for item in live_entities:
            if item.entity_key in live_by_key:
                raise ValueError(f"Duplicate live entity_key: {item.entity_key!r}")
            live_by_key[item.entity_key] = item

        force_set = frozenset(force_reset_keys)
        all_keys = sorted(set(desired_by_key.keys()) | set(live_by_key.keys()))

        foreign_conflicts: list[str] = []
        for key in all_keys:
            live = live_by_key.get(key)
            if (
                live is not None
                and live.owner_lineage_id is not None
                and live.owner_lineage_id != self.lineage_id
            ):
                foreign_conflicts.append(key)

        if foreign_conflicts and self.strict_all_or_abort:
            abort_actions = tuple(
                ReconcileAction(
                    action_kind="abort_foreign_lineage",
                    ownership_state=OwnershipState.FOREIGN_LINEAGE_ABORT,
                    entity_key=k,
                    reason=(
                        f"owned by foreign lineage {live_by_key[k].owner_lineage_id!r}; "
                        "all-or-abort guard blocked all writes"
                    ),
                    live_uuid=live_by_key[k].live_uuid,
                    live_hash=live_by_key[k].live_hash,
                )
                for k in foreign_conflicts
            )
            return ReconcilePlan(
                lineage_id=self.lineage_id,
                actions=abort_actions,
                write_count=0,
                frozen_human_keys=(),
                foreign_conflict_keys=tuple(foreign_conflicts),
                unmanaged_keys=(),
                aborted=True,
            )

        actions: list[ReconcileAction] = []
        frozen_human: list[str] = []
        unmanaged: list[str] = []

        for key in all_keys:
            des = desired_by_key.get(key)
            live = live_by_key.get(key)
            state = self.classify_entity(des, live, force_reset=(key in force_set))

            if state == OwnershipState.FOREIGN_LINEAGE_ABORT and live is not None:
                actions.append(
                    ReconcileAction(
                        action_kind="abort_foreign_lineage",
                        ownership_state=state,
                        entity_key=key,
                        reason=f"skipped foreign-owned entity ({live.owner_lineage_id!r})",
                        live_uuid=live.live_uuid,
                        live_hash=live.live_hash,
                    )
                )
            elif state == OwnershipState.UNMANAGED_IGNORE and live is not None:
                unmanaged.append(key)
                actions.append(
                    ReconcileAction(
                        action_kind="ignore_unmanaged",
                        ownership_state=state,
                        entity_key=key,
                        reason="unmanaged user entity preserved untouched",
                        live_uuid=live.live_uuid,
                        live_hash=live.live_hash,
                    )
                )
            elif state == OwnershipState.HUMAN_TAKEN_OVER_FREEZE and live is not None and des is not None:
                frozen_human.append(key)
                actions.append(
                    ReconcileAction(
                        action_kind="freeze_human_override",
                        ownership_state=state,
                        entity_key=key,
                        reason="live payload diverged from last_applied_hash; human override preserved",
                        live_uuid=live.live_uuid,
                        desired_hash=des.payload_hash,
                        live_hash=live.live_hash,
                    )
                )
            elif state == OwnershipState.MISSING_CREATE and des is not None:
                actions.append(
                    ReconcileAction(
                        action_kind="create",
                        ownership_state=state,
                        entity_key=key,
                        reason="desired entity absent from live document",
                        desired_hash=des.payload_hash,
                    )
                )
            elif state == OwnershipState.OWNED_CLEAN and live is not None and des is not None:
                if live.live_hash == des.payload_hash:
                    actions.append(
                        ReconcileAction(
                            action_kind="noop",
                            ownership_state=state,
                            entity_key=key,
                            reason="in sync",
                            live_uuid=live.live_uuid,
                            desired_hash=des.payload_hash,
                            live_hash=live.live_hash,
                        )
                    )
                elif des.prefer_in_place and live.supports_in_place_update:
                    actions.append(
                        ReconcileAction(
                            action_kind="update_in_place",
                            ownership_state=state,
                            entity_key=key,
                            reason="payload drift resolved in place (UUID preserved)",
                            live_uuid=live.live_uuid,
                            desired_hash=des.payload_hash,
                            live_hash=live.live_hash,
                        )
                    )
                else:
                    actions.append(
                        ReconcileAction(
                            action_kind="recreate_rotate_id",
                            ownership_state=state,
                            entity_key=key,
                            reason="in-place update unsupported; entity must be recreated with new UUID",
                            live_uuid=live.live_uuid,
                            desired_hash=des.payload_hash,
                            live_hash=live.live_hash,
                        )
                    )

        write_count = sum(1 for a in actions if a.is_write)
        return ReconcilePlan(
            lineage_id=self.lineage_id,
            actions=tuple(actions),
            write_count=write_count,
            frozen_human_keys=tuple(frozen_human),
            foreign_conflict_keys=tuple(foreign_conflicts),
            unmanaged_keys=tuple(unmanaged),
            aborted=False,
        )

    def reconcile(
        self,
        desired_entities: Sequence[DesiredEntity],
        *,
        read_all: Callable[[], Sequence[LiveEntity]],
        read_dirty: Callable[[Sequence[str]], Sequence[LiveEntity]],
        apply_action: Callable[[ReconcileAction, DesiredEntity], None],
        force_reset_keys: Sequence[str] = (),
    ) -> ReconcileRunResult:
        """Execute Pass 1 on full census and verify Pass 2 using O(K) dirty-scope readback."""
        desired_by_key = {d.entity_key: d for d in desired_entities}
        initial_live = list(read_all())
        pass1_plan = self.plan(
            desired_entities,
            initial_live,
            force_reset_keys=force_reset_keys,
        )

        if pass1_plan.aborted:
            return ReconcileRunResult(
                pass1_plan=pass1_plan,
                pass2_plan=None,
                pass1_writes=0,
                pass2_writes=0,
                converged=False,
                dirty_keys_verified=(),
                untouched_reads_avoided=0,
                aborted=True,
                errors=("aborted_due_to_foreign_lineage_conflict",),
            )

        write_actions = [a for a in pass1_plan.actions if a.is_write]
        if not write_actions:
            return ReconcileRunResult(
                pass1_plan=pass1_plan,
                pass2_plan=pass1_plan,
                pass1_writes=0,
                pass2_writes=0,
                converged=True,
                dirty_keys_verified=(),
                untouched_reads_avoided=len(initial_live),
                aborted=False,
            )

        errors: list[str] = []
        mutated_keys: list[str] = []
        for act in write_actions:
            try:
                apply_action(act, desired_by_key[act.entity_key])
                mutated_keys.append(act.entity_key)
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                errors.append(f"{act.entity_key}: {exc}")

        # Dirty-scope Pass-2 readback: only re-read the K mutated entities.
        dirty_desired = [desired_by_key[k] for k in mutated_keys]
        dirty_live = list(read_dirty(mutated_keys))
        pass2_plan = self.plan(
            dirty_desired,
            dirty_live,
            force_reset_keys=force_reset_keys,
        )
        untouched_avoided = max(0, len(initial_live) - len(mutated_keys))
        converged = (not errors) and (not pass2_plan.aborted) and (pass2_plan.write_count == 0)
        if pass2_plan.write_count > 0:
            errors.append(
                f"non_idempotent_reconcile: {pass2_plan.write_count} writes remained on pass 2"
            )

        return ReconcileRunResult(
            pass1_plan=pass1_plan,
            pass2_plan=pass2_plan,
            pass1_writes=len(write_actions),
            pass2_writes=pass2_plan.write_count,
            converged=converged,
            dirty_keys_verified=tuple(mutated_keys),
            untouched_reads_avoided=untouched_avoided,
            aborted=False,
            errors=tuple(errors),
        )
