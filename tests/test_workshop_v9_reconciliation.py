"""Unit tests for Specialist Workshop 9.0 reconciler, referential rebind, and cache guard modules."""

from __future__ import annotations

import pytest

from workshop import (
    ArtifactManifestEntry,
    BidirectionalCacheGuard,
    ChildReference,
    CompositeChildKey,
    DesiredEntity,
    FourStateOwnershipReconciler,
    LiveEntity,
    OwnershipState,
    ParentMutation,
    PayloadPresenceSanitizer,
    ReconcileAction,
    ReferentialRebindGuard,
    canonical_payload_hash,
    filter_actionable_artifacts,
    verify_bidirectional_cache,
    verify_referential_rebind,
)


def test_four_state_reconciler_freezes_human_override_and_ignores_unmanaged() -> None:
    reconciler = FourStateOwnershipReconciler("lineage-A")
    v1_payload = {"items": [1, 2, 3]}
    v1_hash = canonical_payload_hash(v1_payload)
    v2_payload = {"items": [1, 2, 3, 4]}

    desired = [
        DesiredEntity("clean_group", v2_payload, prefer_in_place=True),
        DesiredEntity("human_edited_group", v2_payload, prefer_in_place=True),
        DesiredEntity("missing_group", {"items": [9]}),
    ]
    live = [
        LiveEntity(
            entity_key="clean_group",
            live_uuid="uuid-1",
            payload=v1_payload,
            owner_lineage_id="lineage-A",
            last_applied_hash=v1_hash,
        ),
        LiveEntity(
            entity_key="human_edited_group",
            live_uuid="uuid-2",
            payload={"items": [1, 2, 3, 99]},  # human added 99 after v1
            owner_lineage_id="lineage-A",
            last_applied_hash=v1_hash,
        ),
        LiveEntity(
            entity_key="user_manual_note",
            live_uuid="uuid-user",
            payload={"items": [42]},
            owner_lineage_id=None,
        ),
    ]

    plan = reconciler.plan(desired, live)
    assert plan.aborted is False
    assert plan.write_count == 2
    assert plan.frozen_human_keys == ("human_edited_group",)
    assert plan.unmanaged_keys == ("user_manual_note",)

    by_key = {a.entity_key: a for a in plan.actions}
    assert by_key["clean_group"].action_kind == "update_in_place"
    assert by_key["missing_group"].action_kind == "create"
    assert by_key["human_edited_group"].ownership_state == OwnershipState.HUMAN_TAKEN_OVER_FREEZE
    assert by_key["user_manual_note"].ownership_state == OwnershipState.UNMANAGED_IGNORE

    # Explicit force_reset_keys unfreezes the human-edited group on request.
    reset_plan = reconciler.plan(desired, live, force_reset_keys=["human_edited_group"])
    assert reset_plan.write_count == 3
    assert reset_plan.frozen_human_keys == ()


def test_four_state_reconciler_aborts_all_writes_on_foreign_lineage_conflict() -> None:
    reconciler = FourStateOwnershipReconciler("lineage-B", strict_all_or_abort=True)
    desired = [
        DesiredEntity("obj_1", {"v": 1}),
        DesiredEntity("obj_2", {"v": 2}),
    ]
    live = [
        LiveEntity(
            entity_key="obj_1",
            live_uuid="u1",
            payload={"v": 1},
            owner_lineage_id="lineage-A",
        ),
    ]
    plan = reconciler.plan(desired, live)
    assert plan.aborted is True
    assert plan.write_count == 0
    assert plan.foreign_conflict_keys == ("obj_1",)


def test_four_state_reconciler_dirty_scope_pass2_avoids_full_reread() -> None:
    reconciler = FourStateOwnershipReconciler("lineage-A")
    store: dict[str, LiveEntity] = {}
    desired: list[DesiredEntity] = []
    for i in range(64):
        key = f"layer_{i:02d}"
        payload = {"count": i}
        h = canonical_payload_hash(payload)
        store[key] = LiveEntity(
            entity_key=key,
            live_uuid=f"uuid-{i}",
            payload=payload,
            owner_lineage_id="lineage-A",
            last_applied_hash=h,
        )
        desired.append(DesiredEntity(key, payload if i != 30 else {"count": 424}))

    read_all_calls = 0
    dirty_read_keys: list[list[str]] = []

    def read_all():
        nonlocal read_all_calls
        read_all_calls += 1
        return list(store.values())

    def read_dirty(keys):
        dirty_read_keys.append(list(keys))
        return [store[k] for k in keys if k in store]

    def apply_action(action: ReconcileAction, target: DesiredEntity) -> None:
        prev = store.get(action.entity_key)
        store[action.entity_key] = LiveEntity(
            entity_key=action.entity_key,
            live_uuid=prev.live_uuid if prev else f"new-{action.entity_key}",
            payload=target.payload,
            owner_lineage_id="lineage-A",
            last_applied_hash=target.payload_hash,
        )

    result = reconciler.reconcile(
        desired,
        read_all=read_all,
        read_dirty=read_dirty,
        apply_action=apply_action,
    )
    assert result.converged is True
    assert result.pass1_writes == 1
    assert result.pass2_writes == 0
    assert read_all_calls == 1
    assert dirty_read_keys == [["layer_30"]]
    assert result.untouched_reads_avoided == 63


def test_referential_rebind_guard_composite_keys_rotation_and_artifact_survival() -> None:
    # Two scopes both start item_id at "1" -> naive keying would collide.
    before = [
        ChildReference(CompositeChildKey("op_10", "1"), parent_uuid="area-a", artifact_ready=True),
        ChildReference(CompositeChildKey("op_20", "1"), parent_uuid="area-b", artifact_ready=True),
        ChildReference(CompositeChildKey("op_20", "2"), parent_uuid="area-b", artifact_ready=True),
        ChildReference(
            CompositeChildKey("op_20", "ev1"),
            parent_uuid=None,
            artifact_ready=True,
            allow_unbound=True,
        ),
    ]
    mutations = [
        ParentMutation("area_a_key", old_uuid="area-a", new_uuid="area-a", in_place=True),
        ParentMutation("area_b_key", old_uuid="area-b", new_uuid="area-b-v2", in_place=False),
    ]

    # Clean rebind + preserved artifacts passes even with require_rotated_coverage=True.
    after_clean = [
        ChildReference(CompositeChildKey("op_10", "1"), parent_uuid="area-a", artifact_ready=True),
        ChildReference(CompositeChildKey("op_20", "1"), parent_uuid="area-b-v2", artifact_ready=True),
        ChildReference(CompositeChildKey("op_20", "2"), parent_uuid="area-b-v2", artifact_ready=True),
        ChildReference(
            CompositeChildKey("op_20", "ev1"),
            parent_uuid=None,
            artifact_ready=True,
            allow_unbound=True,
        ),
    ]
    ok = verify_referential_rebind(
        before, after_clean, mutations, require_rotated_coverage=True
    )
    assert ok.passed is True
    assert ok.naive_item_id_collision_count == 1
    assert ok.preserved_in_place_count == 1
    assert ok.rebound_rotated_count == 2
    assert ok.allowed_unbound_count == 1
    assert ok.rotated_parent_tested_with_children is True

    # Failing case: one child orphaned, one child's precomputed artifact silently invalidated.
    after_broken = [
        ChildReference(CompositeChildKey("op_10", "1"), parent_uuid="area-a", artifact_ready=True),
        ChildReference(CompositeChildKey("op_20", "1"), parent_uuid=None, artifact_ready=True),
        ChildReference(CompositeChildKey("op_20", "2"), parent_uuid="area-b-v2", artifact_ready=False),
        ChildReference(
            CompositeChildKey("op_20", "ev1"),
            parent_uuid=None,
            artifact_ready=True,
            allow_unbound=True,
        ),
    ]
    bad = ReferentialRebindGuard(allow_artifact_invalidation=False).verify(
        before, after_broken, mutations
    )
    assert bad.passed is False
    assert bad.newly_orphaned_keys == ("op_20::1",)
    assert bad.invalidated_artifact_keys == ("op_20::2",)


def test_bidirectional_cache_guard_catches_additive_drift_and_generation_shifts() -> None:
    guard = BidirectionalCacheGuard()

    exact = guard.verify([10, 20, 30], [30, 10, 20])
    assert exact.in_sync is True
    assert exact.stale_reason is None
    assert exact.live_fingerprint.id_set_sha256 == exact.cached_fingerprint.id_set_sha256

    # Additive edit: all cached IDs still exist, so a one-way deleted-ID check misses it!
    additive = verify_bidirectional_cache([10, 20, 30, 40, 41], [10, 20, 30])
    assert additive.in_sync is False
    assert additive.deleted_ids == ()
    assert additive.added_ids == (40, 41)
    assert additive.one_way_subset_check_would_miss is True
    assert additive.stale_reason == "additive_drift_missing_from_cache"

    # Disjoint monotonic counter jump (e.g., rebuilt model generation).
    shifted = verify_bidirectional_cache([3001, 3002, 3003], [1, 2, 3])
    assert shifted.in_sync is False
    assert shifted.disjoint_generation_shift is True
    assert shifted.stale_reason == "disjoint_monotonic_generation_shift"


def test_payload_presence_sanitizer_separates_empty_envelopes_from_large_anomalies() -> None:
    entries = [
        ArtifactManifestEntry("real_part", "abc123", actionable_entity_count=128, raw_byte_size=45000),
        ArtifactManifestEntry("blank_ref", "", actionable_entity_count=0, raw_byte_size=0),
        ArtifactManifestEntry("header_envelope", "def456", actionable_entity_count=0, raw_byte_size=9100),
        ArtifactManifestEntry("mystery_blob", "ghi789", actionable_entity_count=0, raw_byte_size=397000),
    ]
    report = filter_actionable_artifacts(entries, large_zero_entity_bytes=65536)
    assert report.actionable_keys == ("real_part",)
    assert report.skipped_empty_hash_keys == ("blank_ref",)
    assert report.skipped_zero_entity_keys == ("header_envelope", "mystery_blob")
    assert report.large_zero_entity_anomalies == ("mystery_blob",)

    sanitizer = PayloadPresenceSanitizer(large_zero_entity_bytes=500000)
    assert sanitizer.sanitize(entries).large_zero_entity_anomalies == ()
