"""Read one dataset snapshot and keep its scope separate from its byte identity."""

from __future__ import annotations

from collections.abc import Mapping
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Any

UNMEASURED = "unmeasured"
UNSPECIFIED = "unspecified"
SCOPES = ("synthetic_lab", "product_replay", "holdout_eval", "live_shadow")


class ScopeMismatchError(ValueError):
    """An observation cannot be used as evidence about the requested population."""

    def to_dict(self) -> dict[str, Any]:
        return {"verdict": "SCOPE_MISMATCH_UNMEASURED", "error": type(self).__name__,
                "measurement_status": "UNMEASURED_ON_THIS_SCOPE", "message": str(self)}


@dataclass(frozen=True)
class DatasetScope:
    scope: str = UNSPECIFIED
    dataset_sha256: str = UNMEASURED

    def __post_init__(self) -> None:
        if self.scope not in (*SCOPES, UNSPECIFIED):
            raise ValueError("Expected scope " + ", ".join(SCOPES) + " or unspecified")
        if self.dataset_sha256 != UNMEASURED and (
            not isinstance(self.dataset_sha256, str) or not re.fullmatch("[0-9a-f]{64}", self.dataset_sha256)
        ):
            raise ValueError("dataset_sha256 must be a SHA-256 hex digest or unmeasured")

    @classmethod
    def from_path(cls, scope: str | None, path: str | Path | None) -> DatasetScope:
        digest = UNMEASURED
        if path is not None:
            if Path(path).suffix.lower() in {".jsonl", ".json", ".csv"}:
                return read_dataset(path, scope)[0]
            with Path(path).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return cls(scope if scope is not None else UNSPECIFIED, digest)

    @classmethod
    def from_receipt(cls, data: Mapping[str, Any]) -> DatasetScope:
        if not isinstance(data, Mapping):
            raise ValueError("Expected a receipt object")
        return cls(data.get("scope", UNSPECIFIED), data.get("dataset_sha256", UNMEASURED))

    def to_dict(self) -> dict[str, str]:
        return {"scope": self.scope, "dataset_sha256": self.dataset_sha256}

    def require_same(self, target: DatasetScope, *, measured: bool = False) -> None:
        if self != target or (measured and self.dataset_sha256 == UNMEASURED):
            raise ScopeMismatchError(
                f"Evidence for {self.scope} ({self.dataset_sha256}) does not match "
                f"{target.scope} ({target.dataset_sha256}). Measure on the target dataset."
            )

    def check_metadata(self, data: Mapping[str, Any]) -> None:
        """Do not discard a conflicting scope or fingerprint embedded in a panel."""
        if "scope" in data or "dataset_sha256" in data:
            declared = DatasetScope(data.get("scope", self.scope), data.get("dataset_sha256", self.dataset_sha256))
            declared.require_same(self)


def _reject_non_finite_json(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {constant!r} is forbidden")


def _parse_json_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        _reject_non_finite_json(token)
    return value


def parse_records(path: Path, raw: bytes) -> Any:
    """Parse the very bytes that were fingerprinted, including Windows BOM input."""
    text = raw.decode("utf-8-sig")
    if not text.strip():
        raise ValueError(f"Input file is empty: {path}")
    if path.suffix.lower() == ".csv":
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        try:
            keys = reader.fieldnames or []
            if not keys or len(set(keys)) != len(keys) or any(not key.strip() for key in keys):
                raise ValueError("CSV needs unique, nonempty column names")
            rows = list(reader)
        except csv.Error as exc:
            raise ValueError(f"Invalid CSV near line {reader.line_num}: {exc}") from exc
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("CSV row length does not match the header")
        return rows

    def decode(value: str) -> Any:
        return json.loads(value, parse_constant=_reject_non_finite_json, parse_float=_parse_json_float)

    lines = [line for line in text.splitlines() if line.strip()]
    if path.suffix.lower() != ".jsonl":
        try:
            return decode(text)
        except json.JSONDecodeError as exc:
            if len(lines) <= 1 or not all(line.lstrip().startswith("{") for line in lines):
                raise exc
    return [decode(line) for line in lines]


def load_records_or_json_path(path_str: str) -> Any:
    path = Path(path_str).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    return parse_records(path, path.read_bytes())


def _record_rows(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, Mapping):
        data = data.get("records", data.get("sample_records", [data]))
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        raise ValueError("Expected a JSON array or JSONL rows of objects")
    return data


def read_dataset(path: str | Path, scope: str | None = None) -> tuple[DatasetScope, list[dict], dict]:
    """Bind the scope and rows to one local file. A file cannot silently change scope."""
    path = Path(path)
    raw = path.read_bytes()
    data = parse_records(path, raw)
    rows = _record_rows(data)
    if not rows:
        raise ValueError("Expected at least one observation")
    meta = data if isinstance(data, dict) and ("records" in data or "sample_records" in data) else {}
    if scope is None:
        scope = meta.get("scope", next((r["scope"] for r in rows if "scope" in r), UNSPECIFIED))
    source = DatasetScope(scope, hashlib.sha256(raw).hexdigest())
    source.check_metadata(meta)
    for row in rows:
        source.check_metadata(row)
    return source, rows, meta
