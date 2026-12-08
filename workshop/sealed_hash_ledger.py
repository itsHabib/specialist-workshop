"""Cryptographic modulo group sealer, pre-seal disclosure ledger, and single-shot unseal receipts.

Static train/holdout group lists decay when new tenant or cluster groups arrive in live
streams, and ad-hoc exploratory censuses risk touching held-out groups or re-evaluating
multiple tuned variants against the sealed partition.

``CryptographicModuloGroupSealer`` binds every present and future ``group_id`` to a
deterministic SHA-256 modulo bucket, enforces ``assert_open_only`` inside fitting and sizing
routines, chains immutable ``PreSealDisclosure`` records, and restricts holdout evaluation via
``unseal_once`` with tamper-evident SHA-256-chained ``UnsealReceipt`` entries.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Callable, Mapping, Sequence


GENESIS_CHAIN_SHA256 = "0" * 64


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_group_id(raw_group_id: Any, label: str = "group_id") -> str:
    if raw_group_id is None or isinstance(raw_group_id, bool):
        raise ValueError(f"{label} must be a non-empty string or integer identifier, got {raw_group_id!r}")
    gid = str(raw_group_id).strip()
    if not gid:
        raise ValueError(f"{label} must be non-empty after stripping whitespace")
    return gid


def _sanitize_metrics_mapping(raw_metrics: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw_metrics, Mapping):
        raise TypeError(f"evaluator_fn must return a Mapping, got {type(raw_metrics).__name__}")

    def _clean(val: Any, path: str) -> Any:
        if val is None or isinstance(val, (bool, str, int)):
            return val
        if isinstance(val, float):
            if not math.isfinite(val):
                raise ValueError(f"non-finite metric value at {path}: {val!r}")
            return val
        if isinstance(val, Mapping):
            return {str(k): _clean(v, f"{path}.{k}") for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [_clean(v, f"{path}[{i}]") for i, v in enumerate(val)]
        raise TypeError(f"unsupported non-JSON metric type at {path}: {type(val).__name__}")

    return {str(k): _clean(v, f"metrics.{k}") for k, v in raw_metrics.items()}


class SealedGroupAccessError(RuntimeError):
    """Raised when sealed holdout groups leak into open-only development or vice versa."""

    def __init__(self, message: str, offending_groups: Sequence[str] = ()) -> None:
        self.offending_groups: tuple[str, ...] = tuple(sorted({str(g) for g in offending_groups}))
        detail = f"{message}: offending_groups={list(self.offending_groups)}" if self.offending_groups else message
        super().__init__(detail)


class DuplicateUnsealError(RuntimeError):
    """Raised when attempting a duplicate arm unseal, exceeding max_unseals, or mutating post-unseal disclosures."""

    def __init__(self, message: str, *, arm_id: str = "", unseal_count: int = 0) -> None:
        self.arm_id = arm_id
        self.unseal_count = int(unseal_count)
        super().__init__(message)


@dataclass(frozen=True)
class PreSealDisclosure:
    """Immutable SHA-256-chained audit entry recording any pre-seal exploratory census."""

    sequence_index: int
    description: str
    scope: str
    prev_sha256: str
    disclosure_sha256: str

    @classmethod
    def create(
        cls,
        *,
        sequence_index: int,
        description: str,
        scope: str,
        prev_sha256: str,
    ) -> "PreSealDisclosure":
        desc = str(description).strip() if description is not None else ""
        scp = str(scope).strip() if scope is not None else ""
        if not desc:
            raise ValueError("PreSealDisclosure.description must be a non-empty string")
        if not scp:
            raise ValueError("PreSealDisclosure.scope must be a non-empty string")
        body = {
            "sequence_index": int(sequence_index),
            "description": desc,
            "scope": scp,
            "prev_sha256": str(prev_sha256),
        }
        digest = _canonical_json_sha256(body)
        return cls(
            sequence_index=int(sequence_index),
            description=desc,
            scope=scp,
            prev_sha256=str(prev_sha256),
            disclosure_sha256=digest,
        )

    def verify_integrity(self, expected_prev_sha256: str | None = None) -> bool:
        if expected_prev_sha256 is not None and self.prev_sha256 != expected_prev_sha256:
            return False
        body = {
            "sequence_index": self.sequence_index,
            "description": self.description,
            "scope": self.scope,
            "prev_sha256": self.prev_sha256,
        }
        return self.disclosure_sha256 == _canonical_json_sha256(body)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_index": self.sequence_index,
            "description": self.description,
            "scope": self.scope,
            "prev_sha256": self.prev_sha256,
            "disclosure_sha256": self.disclosure_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PreSealDisclosure":
        entry = cls(
            sequence_index=int(payload["sequence_index"]),
            description=str(payload["description"]),
            scope=str(payload["scope"]),
            prev_sha256=str(payload["prev_sha256"]),
            disclosure_sha256=str(payload["disclosure_sha256"]),
        )
        if not entry.verify_integrity():
            raise ValueError("PreSealDisclosure SHA-256 integrity check failed")
        return entry

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


@dataclass(frozen=True)
class UnsealReceipt:
    """Tamper-evident SHA-256-chained receipt emitted by ``CryptographicModuloGroupSealer.unseal_once``."""

    receipt_index: int
    arm_id: str
    salt_fingerprint: str
    modulo: int
    sealed_residue: int
    prereg_sha256: str
    n_groups: int
    n_records: int
    sealed_groups_sha256: str
    metrics: Mapping[str, Any]
    disclosures: tuple[PreSealDisclosure, ...]
    prev_receipt_sha256: str
    receipt_sha256: str

    def _canonical_body(self) -> dict[str, Any]:
        return {
            "receipt_index": self.receipt_index,
            "arm_id": self.arm_id,
            "salt_fingerprint": self.salt_fingerprint,
            "modulo": self.modulo,
            "sealed_residue": self.sealed_residue,
            "prereg_sha256": self.prereg_sha256,
            "n_groups": self.n_groups,
            "n_records": self.n_records,
            "sealed_groups_sha256": self.sealed_groups_sha256,
            "metrics": _sanitize_metrics_mapping(self.metrics),
            "disclosures": [d.to_dict() for d in self.disclosures],
            "prev_receipt_sha256": self.prev_receipt_sha256,
        }

    def verify_integrity(self, expected_prev_receipt_sha256: str | None = None) -> bool:
        if expected_prev_receipt_sha256 is not None and self.prev_receipt_sha256 != expected_prev_receipt_sha256:
            return False
        prev_disc = GENESIS_CHAIN_SHA256
        for disc in self.disclosures:
            if not disc.verify_integrity(expected_prev_sha256=prev_disc):
                return False
            prev_disc = disc.disclosure_sha256
        return self.receipt_sha256 == _canonical_json_sha256(self._canonical_body())

    def to_dict(self) -> dict[str, Any]:
        body = self._canonical_body()
        body["receipt_sha256"] = self.receipt_sha256
        return body

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "UnsealReceipt":
        disclosures = tuple(PreSealDisclosure.from_dict(d) for d in payload.get("disclosures", ()))
        receipt = cls(
            receipt_index=int(payload["receipt_index"]),
            arm_id=str(payload["arm_id"]),
            salt_fingerprint=str(payload["salt_fingerprint"]),
            modulo=int(payload["modulo"]),
            sealed_residue=int(payload["sealed_residue"]),
            prereg_sha256=str(payload["prereg_sha256"]),
            n_groups=int(payload["n_groups"]),
            n_records=int(payload["n_records"]),
            sealed_groups_sha256=str(payload["sealed_groups_sha256"]),
            metrics=_sanitize_metrics_mapping(payload["metrics"]),
            disclosures=disclosures,
            prev_receipt_sha256=str(payload["prev_receipt_sha256"]),
            receipt_sha256=str(payload["receipt_sha256"]),
        )
        if not receipt.verify_integrity():
            raise ValueError("UnsealReceipt SHA-256 integrity check failed")
        return receipt

    def __getitem__(self, key: str) -> Any:
        mapping = {
            "receipt_index": self.receipt_index,
            "arm_id": self.arm_id,
            "salt_fingerprint": self.salt_fingerprint,
            "modulo": self.modulo,
            "sealed_residue": self.sealed_residue,
            "prereg_sha256": self.prereg_sha256,
            "n_groups": self.n_groups,
            "n_records": self.n_records,
            "sealed_groups_sha256": self.sealed_groups_sha256,
            "metrics": self.metrics,
            "disclosures": self.disclosures,
            "prev_receipt_sha256": self.prev_receipt_sha256,
            "receipt_sha256": self.receipt_sha256,
        }
        return mapping[key]


class CryptographicModuloGroupSealer:
    """Deterministic SHA-256 modulo group sealer with single-shot holdout receipt chaining."""

    FORMAT = "specialist-workshop/sealed-hash-ledger-v1"

    def __init__(
        self,
        salt: str,
        modulo: int = 5,
        sealed_residue: int = 0,
        *,
        max_unseals: int = 1,
    ) -> None:
        if not isinstance(salt, str) or not salt.strip():
            raise ValueError("salt must be a non-empty string")
        if isinstance(modulo, bool) or not isinstance(modulo, int) or modulo < 2:
            raise ValueError(f"modulo must be an int >= 2, got {modulo!r}")
        if (
            isinstance(sealed_residue, bool)
            or not isinstance(sealed_residue, int)
            or not (0 <= sealed_residue < modulo)
        ):
            raise ValueError(
                f"sealed_residue must satisfy 0 <= sealed_residue < modulo ({modulo}), got {sealed_residue!r}"
            )
        if isinstance(max_unseals, bool) or not isinstance(max_unseals, int) or max_unseals < 1:
            raise ValueError(f"max_unseals must be an int >= 1, got {max_unseals!r}")

        self._salt = salt
        self.modulo = int(modulo)
        self.sealed_residue = int(sealed_residue)
        self.max_unseals = int(max_unseals)
        self._salt_fingerprint = hashlib.sha256(
            f"workshop-sealer-v8:{self._salt}:{self.modulo}:{self.sealed_residue}".encode("utf-8")
        ).hexdigest()[:16]

        self._disclosures: list[PreSealDisclosure] = []
        self._receipts: list[UnsealReceipt] = []
        self._unsealed_arms: set[str] = set()

    @property
    def salt_fingerprint(self) -> str:
        """Public 16-hex-char non-invertible fingerprint of (salt, modulo, sealed_residue)."""
        return self._salt_fingerprint

    @property
    def disclosures(self) -> tuple[PreSealDisclosure, ...]:
        return tuple(self._disclosures)

    @property
    def receipts(self) -> tuple[UnsealReceipt, ...]:
        return tuple(self._receipts)

    @property
    def unseal_count(self) -> int:
        return len(self._receipts)

    def bucket_of(self, group_id: str | int) -> int:
        """Deterministic big-endian SHA-256[:8] modulo bucket for historical or future group IDs."""
        gid = _normalize_group_id(group_id, "group_id")
        digest = hashlib.sha256(f"{self._salt}:{gid}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % self.modulo

    def is_sealed(self, group_id: str | int) -> bool:
        """Return True iff ``group_id`` hashes into ``sealed_residue``."""
        return self.bucket_of(group_id) == self.sealed_residue

    def partition_records(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        group_key: str = "group_id",
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Split ``records`` into ``(open_records, sealed_records)`` preserving relative order."""
        if not isinstance(group_key, str) or not group_key.strip():
            raise ValueError("group_key must be a non-empty string")
        open_records: list[dict[str, Any]] = []
        sealed_records: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            if not isinstance(rec, Mapping):
                raise TypeError(f"records[{idx}] must be a Mapping, got {type(rec).__name__}")
            if group_key not in rec:
                raise ValueError(f"records[{idx}] is missing required group_key {group_key!r}")
            gid = _normalize_group_id(rec[group_key], f"records[{idx}][{group_key!r}]")
            copied = copy.deepcopy(dict(rec))
            if self.is_sealed(gid):
                sealed_records.append(copied)
            else:
                open_records.append(copied)
        return open_records, sealed_records

    def assert_open_only(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        group_key: str = "group_id",
    ) -> None:
        """Verify zero sealed holdout groups appear in ``records``; raise ``SealedGroupAccessError`` otherwise."""
        if not isinstance(group_key, str) or not group_key.strip():
            raise ValueError("group_key must be a non-empty string")
        offending: set[str] = set()
        for idx, rec in enumerate(records):
            if not isinstance(rec, Mapping):
                raise TypeError(f"records[{idx}] must be a Mapping, got {type(rec).__name__}")
            if group_key not in rec:
                raise ValueError(f"records[{idx}] is missing required group_key {group_key!r}")
            gid = _normalize_group_id(rec[group_key], f"records[{idx}][{group_key!r}]")
            if self.is_sealed(gid):
                offending.add(gid)
        if offending:
            raise SealedGroupAccessError(
                f"sealed holdout groups detected inside open-only workload ({len(offending)} offending group(s))",
                offending_groups=sorted(offending),
            )

    def assert_sealed_only(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        group_key: str = "group_id",
    ) -> None:
        """Verify every record in ``records`` belongs to the sealed holdout residue."""
        if not isinstance(group_key, str) or not group_key.strip():
            raise ValueError("group_key must be a non-empty string")
        offending_open: set[str] = set()
        for idx, rec in enumerate(records):
            if not isinstance(rec, Mapping):
                raise TypeError(f"records[{idx}] must be a Mapping, got {type(rec).__name__}")
            if group_key not in rec:
                raise ValueError(f"records[{idx}] is missing required group_key {group_key!r}")
            gid = _normalize_group_id(rec[group_key], f"records[{idx}][{group_key!r}]")
            if not self.is_sealed(gid):
                offending_open.add(gid)
        if offending_open:
            raise SealedGroupAccessError(
                f"open non-sealed groups mixed into sealed holdout batch ({len(offending_open)} offending group(s))",
                offending_groups=sorted(offending_open),
            )

    def record_pre_seal_disclosure(self, description: str, scope: str) -> PreSealDisclosure:
        """Append an immutable SHA-256-chained disclosure entry prior to holdout unsealing."""
        if self._receipts:
            raise DuplicateUnsealError(
                "cannot record a pre-seal disclosure after holdout unseal has already occurred",
                unseal_count=len(self._receipts),
            )
        prev_sha = (
            self._disclosures[-1].disclosure_sha256
            if self._disclosures
            else GENESIS_CHAIN_SHA256
        )
        entry = PreSealDisclosure.create(
            sequence_index=len(self._disclosures),
            description=description,
            scope=scope,
            prev_sha256=prev_sha,
        )
        self._disclosures.append(entry)
        return entry

    def unseal_once(
        self,
        arm_id: str,
        prereg_sha256: str,
        sealed_records: Sequence[Mapping[str, Any]],
        evaluator_fn: Callable[[list[dict[str, Any]]], Mapping[str, Any]],
        *,
        group_key: str = "group_id",
    ) -> UnsealReceipt:
        """Evaluate ``evaluator_fn`` once on verified ``sealed_records`` and emit a chained ``UnsealReceipt``."""
        aid = str(arm_id).strip() if arm_id is not None else ""
        if not aid:
            raise ValueError("arm_id must be a non-empty string")
        prereg = str(prereg_sha256).strip() if prereg_sha256 is not None else ""
        if not prereg:
            raise ValueError("prereg_sha256 must be a non-empty digest string")
        if not callable(evaluator_fn):
            raise TypeError("evaluator_fn must be callable")

        if aid in self._unsealed_arms:
            raise DuplicateUnsealError(
                f"duplicate unseal refused: arm_id {aid!r} has already been evaluated on the sealed holdout",
                arm_id=aid,
                unseal_count=len(self._receipts),
            )
        if len(self._receipts) >= self.max_unseals:
            raise DuplicateUnsealError(
                f"holdout unseal budget exhausted: max_unseals={self.max_unseals} already reached",
                arm_id=aid,
                unseal_count=len(self._receipts),
            )
        if not sealed_records:
            raise ValueError("sealed_records must be non-empty for holdout evaluation")

        self.assert_sealed_only(sealed_records, group_key=group_key)

        sealed_copy = [copy.deepcopy(dict(rec)) for rec in sealed_records]
        distinct_groups = sorted({_normalize_group_id(rec[group_key], group_key) for rec in sealed_copy})
        sealed_groups_sha256 = _canonical_json_sha256({"sealed_groups": distinct_groups})

        raw_metrics = evaluator_fn(sealed_copy)
        clean_metrics = _sanitize_metrics_mapping(raw_metrics)

        if self._receipts:
            prev_receipt_sha = self._receipts[-1].receipt_sha256
        elif self._disclosures:
            prev_receipt_sha = self._disclosures[-1].disclosure_sha256
        else:
            prev_receipt_sha = GENESIS_CHAIN_SHA256

        frozen_disclosures = tuple(self._disclosures)
        receipt_index = len(self._receipts) + 1
        draft_receipt = UnsealReceipt(
            receipt_index=receipt_index,
            arm_id=aid,
            salt_fingerprint=self.salt_fingerprint,
            modulo=self.modulo,
            sealed_residue=self.sealed_residue,
            prereg_sha256=prereg,
            n_groups=len(distinct_groups),
            n_records=len(sealed_copy),
            sealed_groups_sha256=sealed_groups_sha256,
            metrics=clean_metrics,
            disclosures=frozen_disclosures,
            prev_receipt_sha256=prev_receipt_sha,
            receipt_sha256="",
        )
        final_digest = _canonical_json_sha256(draft_receipt._canonical_body())
        receipt = UnsealReceipt(
            receipt_index=draft_receipt.receipt_index,
            arm_id=draft_receipt.arm_id,
            salt_fingerprint=draft_receipt.salt_fingerprint,
            modulo=draft_receipt.modulo,
            sealed_residue=draft_receipt.sealed_residue,
            prereg_sha256=draft_receipt.prereg_sha256,
            n_groups=draft_receipt.n_groups,
            n_records=draft_receipt.n_records,
            sealed_groups_sha256=draft_receipt.sealed_groups_sha256,
            metrics=draft_receipt.metrics,
            disclosures=draft_receipt.disclosures,
            prev_receipt_sha256=draft_receipt.prev_receipt_sha256,
            receipt_sha256=final_digest,
        )
        self._unsealed_arms.add(aid)
        self._receipts.append(receipt)
        return receipt

    def verify_ledger_chain(self) -> bool:
        """Verify cryptographic SHA-256 chain continuity across all disclosures and unseal receipts."""
        prev_disc = GENESIS_CHAIN_SHA256
        for idx, disc in enumerate(self._disclosures):
            if disc.sequence_index != idx:
                return False
            if not disc.verify_integrity(expected_prev_sha256=prev_disc):
                return False
            prev_disc = disc.disclosure_sha256

        expected_prev_receipt = prev_disc if self._disclosures else GENESIS_CHAIN_SHA256
        for r_idx, receipt in enumerate(self._receipts, start=1):
            if receipt.receipt_index != r_idx:
                return False
            if receipt.salt_fingerprint != self.salt_fingerprint:
                return False
            if not receipt.verify_integrity(expected_prev_receipt_sha256=expected_prev_receipt):
                return False
            expected_prev_receipt = receipt.receipt_sha256
        return True

    def export_audit_ledger(self) -> dict[str, Any]:
        """Export salt-free public audit ledger containing disclosures and unseal receipts."""
        return {
            "format": self.FORMAT,
            "salt_fingerprint": self.salt_fingerprint,
            "modulo": self.modulo,
            "sealed_residue": self.sealed_residue,
            "max_unseals": self.max_unseals,
            "disclosures": [d.to_dict() for d in self._disclosures],
            "receipts": [r.to_dict() for r in self._receipts],
        }
