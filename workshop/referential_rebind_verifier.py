"""Composite-key referential integrity & artifact survival guard across ID-rotating updates."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True, order=True)
class CompositeChildKey:
    """Scoped child identity preventing collisions when item_id restarts per scope."""

    scope_id: str
    item_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.scope_id, str) or not self.scope_id:
            raise ValueError("scope_id must be a non-empty string")
        if not isinstance(self.item_id, str) or not self.item_id:
            raise ValueError("item_id must be a non-empty string")

    @property
    def label(self) -> str:
        return f"{self.scope_id}::{self.item_id}"


@dataclass(frozen=True)
class ChildReference:
    """Child record pointing to a parent entity UUID plus computed artifact state."""

    key: CompositeChildKey
    parent_uuid: str | None
    artifact_ready: bool = True
    artifact_digest: str | None = None
    allow_unbound: bool = False


@dataclass(frozen=True)
class ParentMutation:
    """Recorded parent entity update, either in-place (UUID kept) or rotated (new UUID)."""

    entity_key: str
    old_uuid: str
    new_uuid: str
    in_place: bool

    def __post_init__(self) -> None:
        if not isinstance(self.entity_key, str) or not self.entity_key:
            raise ValueError("entity_key must be a non-empty string")
        if not isinstance(self.old_uuid, str) or not self.old_uuid:
            raise ValueError("old_uuid must be a non-empty string")
        if not isinstance(self.new_uuid, str) or not self.new_uuid:
            raise ValueError("new_uuid must be a non-empty string")
        if self.in_place and self.old_uuid != self.new_uuid:
            raise ValueError("in_place=True requires old_uuid == new_uuid")


@dataclass(frozen=True)
class RebindVerificationReport:
    """Post-mutation referential integrity and artifact-survival audit receipt."""

    total_children: int
    preserved_in_place_count: int
    rebound_rotated_count: int
    allowed_unbound_count: int
    missing_after_keys: tuple[str, ...]
    newly_orphaned_keys: tuple[str, ...]
    wrong_target_keys: tuple[str, ...]
    invalidated_artifact_keys: tuple[str, ...]
    naive_item_id_collision_count: int
    rotated_parent_tested_with_children: bool
    passed: bool
    failure_reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_children": self.total_children,
            "preserved_in_place_count": self.preserved_in_place_count,
            "rebound_rotated_count": self.rebound_rotated_count,
            "allowed_unbound_count": self.allowed_unbound_count,
            "missing_after_keys": list(self.missing_after_keys),
            "newly_orphaned_keys": list(self.newly_orphaned_keys),
            "wrong_target_keys": list(self.wrong_target_keys),
            "invalidated_artifact_keys": list(self.invalidated_artifact_keys),
            "naive_item_id_collision_count": self.naive_item_id_collision_count,
            "rotated_parent_tested_with_children": self.rotated_parent_tested_with_children,
            "passed": self.passed,
            "failure_reasons": list(self.failure_reasons),
        }


class ReferentialRebindGuard:
    """Verifies zero orphaned children and zero silent artifact invalidation across mutations."""

    def __init__(
        self,
        *,
        allow_artifact_invalidation: bool = False,
        require_rotated_coverage: bool = False,
    ) -> None:
        self.allow_artifact_invalidation = allow_artifact_invalidation
        self.require_rotated_coverage = require_rotated_coverage

    @staticmethod
    def count_naive_item_id_collisions(children: Sequence[ChildReference]) -> int:
        """Count how many child records would collide if keyed by item_id alone."""
        seen: set[str] = set()
        collisions = 0
        for child in children:
            if child.key.item_id in seen:
                collisions += 1
            else:
                seen.add(child.key.item_id)
        return collisions

    def verify(
        self,
        before_children: Sequence[ChildReference],
        after_children: Sequence[ChildReference],
        mutations: Sequence[ParentMutation],
    ) -> RebindVerificationReport:
        before_map: dict[CompositeChildKey, ChildReference] = {}
        for child in before_children:
            if child.key in before_map:
                raise ValueError(f"Duplicate composite child key in before: {child.key.label}")
            before_map[child.key] = child

        after_map: dict[CompositeChildKey, ChildReference] = {}
        for child in after_children:
            if child.key in after_map:
                raise ValueError(f"Duplicate composite child key in after: {child.key.label}")
            after_map[child.key] = child

        uuid_redirect: dict[str, ParentMutation] = {}
        for mut in mutations:
            if mut.old_uuid in uuid_redirect:
                raise ValueError(f"Duplicate mutation for old_uuid={mut.old_uuid!r}")
            uuid_redirect[mut.old_uuid] = mut

        preserved_in_place = 0
        rebound_rotated = 0
        allowed_unbound = 0
        missing_after: list[str] = []
        newly_orphaned: list[str] = []
        wrong_target: list[str] = []
        invalidated_artifacts: list[str] = []
        rotated_with_children = False

        for key in sorted(before_map.keys()):
            pre = before_map[key]
            post = after_map.get(key)
            if post is None:
                missing_after.append(key.label)
                continue

            if pre.parent_uuid is None:
                if post.parent_uuid is None:
                    allowed_unbound += 1
                else:
                    wrong_target.append(key.label)
                continue

            mut = uuid_redirect.get(pre.parent_uuid)
            expected_uuid = mut.new_uuid if mut is not None else pre.parent_uuid
            if mut is not None and not mut.in_place:
                rotated_with_children = True

            if post.parent_uuid is None:
                newly_orphaned.append(key.label)
            elif post.parent_uuid != expected_uuid:
                wrong_target.append(key.label)
            else:
                if mut is not None and not mut.in_place:
                    rebound_rotated += 1
                else:
                    preserved_in_place += 1

            if (
                pre.artifact_ready
                and not post.artifact_ready
                and not self.allow_artifact_invalidation
            ):
                invalidated_artifacts.append(key.label)
            elif (
                pre.artifact_digest is not None
                and post.artifact_digest is not None
                and pre.artifact_digest != post.artifact_digest
                and not self.allow_artifact_invalidation
            ):
                invalidated_artifacts.append(key.label)

        reasons: list[str] = []
        if missing_after:
            reasons.append(f"missing_children_after_mutation ({len(missing_after)})")
        if newly_orphaned:
            reasons.append(f"newly_orphaned_children ({len(newly_orphaned)})")
        if wrong_target:
            reasons.append(f"wrong_parent_rebind ({len(wrong_target)})")
        if invalidated_artifacts:
            reasons.append(f"silent_artifact_invalidation ({len(invalidated_artifacts)})")
        has_rotated_mutation = any(not m.in_place for m in mutations)
        if self.require_rotated_coverage and has_rotated_mutation and not rotated_with_children:
            reasons.append("rotated_uuid_path_untested_on_nonempty_children")

        return RebindVerificationReport(
            total_children=len(before_map),
            preserved_in_place_count=preserved_in_place,
            rebound_rotated_count=rebound_rotated,
            allowed_unbound_count=allowed_unbound,
            missing_after_keys=tuple(missing_after),
            newly_orphaned_keys=tuple(newly_orphaned),
            wrong_target_keys=tuple(wrong_target),
            invalidated_artifact_keys=tuple(invalidated_artifacts),
            naive_item_id_collision_count=self.count_naive_item_id_collisions(before_children),
            rotated_parent_tested_with_children=rotated_with_children,
            passed=len(reasons) == 0,
            failure_reasons=tuple(reasons),
        )


def verify_referential_rebind(
    before_children: Sequence[ChildReference],
    after_children: Sequence[ChildReference],
    mutations: Sequence[ParentMutation],
    *,
    allow_artifact_invalidation: bool = False,
    require_rotated_coverage: bool = False,
) -> RebindVerificationReport:
    """Convenience entry point for ReferentialRebindGuard.verify."""
    guard = ReferentialRebindGuard(
        allow_artifact_invalidation=allow_artifact_invalidation,
        require_rotated_coverage=require_rotated_coverage,
    )
    return guard.verify(before_children, after_children, mutations)
