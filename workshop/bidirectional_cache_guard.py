"""Bidirectional ID-set cache staleness guard and non-empty artifact payload intake filter."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Sequence


@dataclass(frozen=True)
class CacheFingerprint:
    """Compact deterministic summary of an integer or string entity-ID set."""

    entity_count: int
    min_id: int | None
    max_id: int | None
    id_set_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_count": self.entity_count,
            "min_id": self.min_id,
            "max_id": self.max_id,
            "id_set_sha256": self.id_set_sha256,
        }


@dataclass(frozen=True)
class CacheSyncReport:
    """Exact bidirectional comparison between live entity IDs and a cached index table."""

    in_sync: bool
    deleted_ids: tuple[int, ...]
    added_ids: tuple[int, ...]
    live_fingerprint: CacheFingerprint
    cached_fingerprint: CacheFingerprint
    stale_reason: str | None
    disjoint_generation_shift: bool
    one_way_subset_check_would_miss: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_sync": self.in_sync,
            "deleted_ids": list(self.deleted_ids),
            "added_ids": list(self.added_ids),
            "live_fingerprint": self.live_fingerprint.to_dict(),
            "cached_fingerprint": self.cached_fingerprint.to_dict(),
            "stale_reason": self.stale_reason,
            "disjoint_generation_shift": self.disjoint_generation_shift,
            "one_way_subset_check_would_miss": self.one_way_subset_check_would_miss,
        }


class BidirectionalCacheGuard:
    """Detects deleted IDs, additive drift, and monotonic generation shifts in cached tables.

    A one-way deleted-ID check (cached <= live) silently passes on additive updates
    where old IDs remain valid while newly created entities are missing from the cache.
    This guard enforces exact set equality via canonical sorted SHA-256 digests.
    """

    @staticmethod
    def fingerprint(entity_ids: Sequence[int]) -> CacheFingerprint:
        normalized: list[int] = []
        for raw in entity_ids:
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"entity_ids must contain integers, got {raw!r}")
            normalized.append(raw)
        unique_sorted = sorted(set(normalized))
        payload = ",".join(str(x) for x in unique_sorted).encode("ascii")
        digest = hashlib.sha256(payload).hexdigest()
        return CacheFingerprint(
            entity_count=len(unique_sorted),
            min_id=unique_sorted[0] if unique_sorted else None,
            max_id=unique_sorted[-1] if unique_sorted else None,
            id_set_sha256=digest,
        )

    def verify(
        self,
        live_ids: Sequence[int],
        cached_ids: Sequence[int],
    ) -> CacheSyncReport:
        live_fp = self.fingerprint(live_ids)
        cached_fp = self.fingerprint(cached_ids)

        live_set = set(live_ids)
        cached_set = set(cached_ids)
        deleted = tuple(sorted(cached_set - live_set))
        added = tuple(sorted(live_set - cached_set))

        disjoint_shift = (
            bool(live_set)
            and bool(cached_set)
            and live_set.isdisjoint(cached_set)
            and live_fp.min_id is not None
            and cached_fp.max_id is not None
            and live_fp.min_id > cached_fp.max_id
        )
        one_way_missed = (len(deleted) == 0) and (len(added) > 0)

        if not deleted and not added:
            reason: str | None = None
        elif disjoint_shift:
            reason = "disjoint_monotonic_generation_shift"
        elif deleted and added:
            reason = "deleted_and_added_ids"
        elif deleted:
            reason = "deleted_ids_in_cache"
        else:
            reason = "additive_drift_missing_from_cache"

        return CacheSyncReport(
            in_sync=(reason is None),
            deleted_ids=deleted,
            added_ids=added,
            live_fingerprint=live_fp,
            cached_fingerprint=cached_fp,
            stale_reason=reason,
            disjoint_generation_shift=disjoint_shift,
            one_way_subset_check_would_miss=one_way_missed,
        )


@dataclass(frozen=True)
class ArtifactManifestEntry:
    """Compile-time descriptor for an external payload artifact."""

    artifact_key: str
    content_hash: str | None
    actionable_entity_count: int
    raw_byte_size: int = 0
    format_tag: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_key, str) or not self.artifact_key:
            raise ValueError("artifact_key must be a non-empty string")
        if self.actionable_entity_count < 0:
            raise ValueError("actionable_entity_count must be >= 0")
        if self.raw_byte_size < 0:
            raise ValueError("raw_byte_size must be >= 0")


@dataclass(frozen=True)
class PayloadPresenceReport:
    """Partition of manifest artifacts into actionable items, empty envelopes, and anomalies."""

    total_entries: int
    actionable_keys: tuple[str, ...]
    skipped_empty_hash_keys: tuple[str, ...]
    skipped_zero_entity_keys: tuple[str, ...]
    large_zero_entity_anomalies: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_entries": self.total_entries,
            "actionable_keys": list(self.actionable_keys),
            "skipped_empty_hash_keys": list(self.skipped_empty_hash_keys),
            "skipped_zero_entity_keys": list(self.skipped_zero_entity_keys),
            "large_zero_entity_anomalies": list(self.large_zero_entity_anomalies),
        }


class PayloadPresenceSanitizer:
    """Separates non-empty content hashes from payloads holding > 0 actionable entities.

    Prevents header-only container envelopes (valid hash, 0 actionable entities)
    from generating phantom missing-item drift while flagging unexpectedly large
    zero-entity artifacts for importer triage.
    """

    def __init__(self, *, large_zero_entity_bytes: int = 65536) -> None:
        if large_zero_entity_bytes <= 0:
            raise ValueError("large_zero_entity_bytes must be > 0")
        self.large_zero_entity_bytes = large_zero_entity_bytes

    def sanitize(
        self,
        entries: Sequence[ArtifactManifestEntry],
    ) -> PayloadPresenceReport:
        actionable: list[str] = []
        empty_hash: list[str] = []
        zero_entity: list[str] = []
        anomalies: list[str] = []

        seen: set[str] = set()
        for entry in entries:
            if entry.artifact_key in seen:
                raise ValueError(f"Duplicate artifact_key: {entry.artifact_key!r}")
            seen.add(entry.artifact_key)

            if entry.content_hash is None or not entry.content_hash.strip():
                empty_hash.append(entry.artifact_key)
                continue
            if entry.actionable_entity_count == 0:
                zero_entity.append(entry.artifact_key)
                if entry.raw_byte_size >= self.large_zero_entity_bytes:
                    anomalies.append(entry.artifact_key)
                continue
            actionable.append(entry.artifact_key)

        return PayloadPresenceReport(
            total_entries=len(entries),
            actionable_keys=tuple(actionable),
            skipped_empty_hash_keys=tuple(empty_hash),
            skipped_zero_entity_keys=tuple(zero_entity),
            large_zero_entity_anomalies=tuple(anomalies),
        )


def verify_bidirectional_cache(
    live_ids: Sequence[int],
    cached_ids: Sequence[int],
) -> CacheSyncReport:
    """Convenience entry point for BidirectionalCacheGuard.verify."""
    return BidirectionalCacheGuard().verify(live_ids, cached_ids)


def filter_actionable_artifacts(
    entries: Sequence[ArtifactManifestEntry],
    *,
    large_zero_entity_bytes: int = 65536,
) -> PayloadPresenceReport:
    """Convenience entry point for PayloadPresenceSanitizer.sanitize."""
    return PayloadPresenceSanitizer(
        large_zero_entity_bytes=large_zero_entity_bytes
    ).sanitize(entries)
