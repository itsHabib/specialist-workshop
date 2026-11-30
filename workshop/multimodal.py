"""Multimodal (numeric state + 2D patch) feature fusion and walk-forward splitting."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

PATCH_DESCRIPTOR_NAMES: tuple[str, ...] = (
    "patch_mean",
    "patch_std",
    "patch_max",
    "quad_nw",
    "quad_ne",
    "quad_sw",
    "quad_se",
    "corridor_north",
    "corridor_south",
    "corridor_east",
    "corridor_west",
    "corridor_center",
    "grad_x_mean",
    "grad_y_mean",
    "com_x",
    "com_y",
    "peak_row_norm",
    "peak_col_norm",
)


def validate_patch(patch: Any, *, allowed_sizes: tuple[int, ...] = (16, 32)) -> list[list[float]]:
    """Validate a square 2D numeric patch (16x16 or 32x32) with all finite entries."""
    if isinstance(patch, np.ndarray):
        if patch.ndim != 2:
            raise ValueError(f"patch must be 2D, got {patch.ndim}D")
        if patch.dtype == np.bool_:
            raise ValueError("patch entries must be numeric, not boolean")
        rows_list = patch.tolist()
    elif isinstance(patch, (list, tuple)):
        rows_list = list(patch)
    else:
        raise ValueError("patch must be a 2D list or numpy array")

    height = len(rows_list)
    if height not in allowed_sizes:
        raise ValueError(f"patch height must be one of {allowed_sizes}, got {height}")

    cleaned: list[list[float]] = []
    for r_idx, row in enumerate(rows_list):
        if not isinstance(row, (list, tuple)):
            raise ValueError(f"patch row {r_idx} must be a sequence")
        if len(row) != height:
            raise ValueError(f"patch must be square {height}x{height}, row {r_idx} has length {len(row)}")
        cleaned_row: list[float] = []
        for c_idx, val in enumerate(row):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"patch[{r_idx}][{c_idx}] must be a finite real number")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"patch[{r_idx}][{c_idx}] is non-finite ({val!r})")
            cleaned_row.append(fval)
        cleaned.append(cleaned_row)
    return cleaned


def extract_patch_descriptors(patch: Any) -> dict[str, float]:
    """Extract 18 deterministic spatial descriptors from a 16x16 or 32x32 patch."""
    grid = validate_patch(patch)
    n = len(grid)
    half = n // 2
    band = n // 4

    total = 0.0
    total_sq = 0.0
    count = n * n
    max_val = grid[0][0]
    peak_r = 0
    peak_c = 0

    nw = ne = sw = se = 0.0
    q_count = half * half

    north = south = west = east = center = 0.0
    band_count = band * n
    center_count = (2 * band) * (2 * band)

    mass_sum = 0.0
    mass_r = 0.0
    mass_c = 0.0

    grad_x_sum = 0.0
    grad_y_sum = 0.0

    for r in range(n):
        row = grid[r]
        for c in range(n):
            v = row[c]
            total += v
            total_sq += v * v
            if v > max_val:
                max_val = v
                peak_r = r
                peak_c = c
            if r < half:
                if c < half:
                    nw += v
                else:
                    ne += v
            else:
                if c < half:
                    sw += v
                else:
                    se += v

            if r < band:
                north += v
            if r >= n - band:
                south += v
            if c < band:
                west += v
            if c >= n - band:
                east += v
            if band <= r < n - band and band <= c < n - band:
                center += v

            w = v if v > 0.0 else 0.0
            if w > 0.0:
                mass_sum += w
                mass_r += w * r
                mass_c += w * c

            if c + 1 < n:
                grad_x_sum += abs(row[c + 1] - v)
            if r + 1 < n:
                grad_y_sum += abs(grid[r + 1][c] - v)

    mean_val = total / count
    var_val = max(0.0, (total_sq / count) - (mean_val * mean_val))
    std_val = math.sqrt(var_val)
    denom = float(n - 1)

    if mass_sum > 0.0:
        com_y = (mass_r / mass_sum) / denom
        com_x = (mass_c / mass_sum) / denom
    else:
        com_y = 0.5
        com_x = 0.5

    return {
        "patch_mean": mean_val,
        "patch_std": std_val,
        "patch_max": max_val,
        "quad_nw": nw / q_count,
        "quad_ne": ne / q_count,
        "quad_sw": sw / q_count,
        "quad_se": se / q_count,
        "corridor_north": north / band_count,
        "corridor_south": south / band_count,
        "corridor_east": east / band_count,
        "corridor_west": west / band_count,
        "corridor_center": center / center_count,
        "grad_x_mean": grad_x_sum / (n * (n - 1)),
        "grad_y_mean": grad_y_sum / ((n - 1) * n),
        "com_x": com_x,
        "com_y": com_y,
        "peak_row_norm": peak_r / denom,
        "peak_col_norm": peak_c / denom,
    }


def pooled_patch_4x4(patch: Any) -> dict[str, float]:
    """Downsample a 16x16 or 32x32 patch into a deterministic 4x4 average-pooled bank."""
    grid = validate_patch(patch)
    n = len(grid)
    stride = n // 4
    block_area = float(stride * stride)
    out: dict[str, float] = {}
    for br in range(4):
        r0 = br * stride
        for bc in range(4):
            c0 = bc * stride
            s = 0.0
            for r in range(r0, r0 + stride):
                row = grid[r]
                for c in range(c0, c0 + stride):
                    s += row[c]
            out[f"pool_{br}_{bc}"] = s / block_area
    return out


class PatchDescriptorExtractor:
    """Stateless wrapper exposing descriptor and optional 4x4 pooled patch extraction."""

    def __init__(self, *, include_pooled_4x4: bool = False, prefix: str = "") -> None:
        self.include_pooled_4x4 = bool(include_pooled_4x4)
        self.prefix = str(prefix)

    def extract(self, patch: Any) -> dict[str, float]:
        features = extract_patch_descriptors(patch)
        if self.include_pooled_4x4:
            features.update(pooled_patch_4x4(patch))
        if not self.prefix:
            return features
        return {f"{self.prefix}{k}": v for k, v in features.items()}


class MultimodalFeatureFuser:
    """Fuse scalar state fields and 2D patch descriptors into a flat state dict."""

    def __init__(
        self,
        *,
        patch_key: str = "patch",
        include_pooled_4x4: bool = False,
        drop_patch_key: bool = True,
        prefix: str = "",
    ) -> None:
        self.patch_key = patch_key
        self.include_pooled_4x4 = bool(include_pooled_4x4)
        self.drop_patch_key = bool(drop_patch_key)
        self.prefix = str(prefix)
        self._extractor = PatchDescriptorExtractor(
            include_pooled_4x4=self.include_pooled_4x4,
            prefix=self.prefix,
        )

    def transform_state(self, state: dict[str, Any], patch: Any = None) -> dict[str, Any]:
        """Validate scalar state + 2D patch and emit a flat fused feature dict."""
        if not isinstance(state, dict):
            raise ValueError("state must be a dict")
        raw_patch = patch if patch is not None else state.get(self.patch_key)
        if raw_patch is None:
            raise ValueError(f"missing 2D patch (patch argument or state[{self.patch_key!r}])")

        fused: dict[str, Any] = {}
        for key, value in state.items():
            if key == self.patch_key and self.drop_patch_key:
                continue
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"state.{key} must be finite, got {value!r}")
            fused[key] = value

        patch_feats = self._extractor.extract(raw_patch)
        for key, value in patch_feats.items():
            fused[key] = value
        return fused

    def transform_records(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Transform a sequence of records containing 'state' (and optional 'patch')."""
        transformed: list[dict[str, Any]] = []
        for row in records:
            state = row.get("state", {})
            patch = row.get("patch")
            new_row = dict(row)
            new_row["state"] = self.transform_state(state, patch=patch)
            transformed.append(new_row)
        return transformed

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_key": self.patch_key,
            "include_pooled_4x4": self.include_pooled_4x4,
            "drop_patch_key": self.drop_patch_key,
            "prefix": self.prefix,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MultimodalFeatureFuser":
        return cls(
            patch_key=payload.get("patch_key", "patch"),
            include_pooled_4x4=bool(payload.get("include_pooled_4x4", False)),
            drop_patch_key=bool(payload.get("drop_patch_key", True)),
            prefix=payload.get("prefix", ""),
        )


def _finite_timestamp(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite numeric timestamp, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return fval


class GroupWalkForwardSplit:
    """Chronological walk-forward splitter with horizon purging, embargo, and group isolation."""

    def __init__(
        self,
        *,
        timestamp_key: str = "timestamp",
        group_key: str = "group",
        horizon_end_key: str | None = "horizon_end_ts",
        embargo: float = 0.0,
    ) -> None:
        if isinstance(embargo, bool) or not isinstance(embargo, (int, float)) or not math.isfinite(embargo) or embargo < 0:
            raise ValueError("embargo must be a finite non-negative number")
        self.timestamp_key = timestamp_key
        self.group_key = group_key
        self.horizon_end_key = horizon_end_key
        self.embargo = float(embargo)
        self.last_audit: dict[str, Any] = {}

    def split(
        self,
        records: list[dict[str, Any]],
        *,
        cutoff_ts: float,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Split records at cutoff_ts: train strictly before cutoff_ts, test at/after cutoff_ts.

        Raises ValueError immediately if any group spans both sides of cutoff_ts, if any
        timestamp/horizon_end_ts is invalid/non-finite, or if train/test ends up empty.
        """
        cutoff = _finite_timestamp(cutoff_ts, "cutoff_ts")
        if not records:
            raise ValueError("records must be non-empty")

        raw_train: list[dict[str, Any]] = []
        test_rows: list[dict[str, Any]] = []
        train_groups: set[str] = set()
        test_groups: set[str] = set()

        for idx, row in enumerate(records):
            ts = _finite_timestamp(row.get(self.timestamp_key), f"record[{idx}].{self.timestamp_key}")
            group = row.get(self.group_key)
            if not isinstance(group, str) or not group.strip():
                raise ValueError(f"record[{idx}].{self.group_key} must be a non-empty string")
            if self.horizon_end_key and self.horizon_end_key in row and row[self.horizon_end_key] is not None:
                h_end = _finite_timestamp(row[self.horizon_end_key], f"record[{idx}].{self.horizon_end_key}")
                if h_end < ts:
                    raise ValueError(f"record[{idx}].{self.horizon_end_key} ({h_end}) < {self.timestamp_key} ({ts})")

            if ts < cutoff:
                raw_train.append(row)
                train_groups.add(group)
            else:
                test_rows.append(row)
                test_groups.add(group)

        overlap = sorted(train_groups & test_groups)
        if overlap:
            raise ValueError(f"group leakage across walk-forward boundary: {overlap[:5]}")

        if not raw_train:
            raise ValueError("no training records strictly before cutoff_ts")
        if not test_rows:
            raise ValueError("no test records at or after cutoff_ts")

        min_test_ts = min(float(r[self.timestamp_key]) for r in test_rows)
        kept_train: list[dict[str, Any]] = []
        purged_count = 0
        embargoed_count = 0

        for row in raw_train:
            ts = float(row[self.timestamp_key])
            if self.horizon_end_key and self.horizon_end_key in row and row[self.horizon_end_key] is not None:
                h_end = float(row[self.horizon_end_key])
                if h_end >= min_test_ts or h_end > cutoff:
                    purged_count += 1
                    continue
            if self.embargo > 0.0 and ts > cutoff - self.embargo:
                embargoed_count += 1
                continue
            kept_train.append(row)

        if not kept_train:
            raise ValueError("all training records were purged or embargoed")

        kept_train.sort(key=lambda r: (float(r[self.timestamp_key]), str(r.get("id", ""))))
        test_rows.sort(key=lambda r: (float(r[self.timestamp_key]), str(r.get("id", ""))))

        self.validate_split(kept_train, test_rows, cutoff_ts=cutoff)
        self.last_audit = {
            "cutoff_ts": cutoff,
            "embargo": self.embargo,
            "raw_train_count": len(raw_train),
            "kept_train_count": len(kept_train),
            "test_count": len(test_rows),
            "purged_count": purged_count,
            "embargoed_count": embargoed_count,
            "train_max_ts": max(float(r[self.timestamp_key]) for r in kept_train),
            "test_min_ts": min_test_ts,
        }
        return kept_train, test_rows

    def validate_split(
        self,
        train_rows: list[dict[str, Any]],
        test_rows: list[dict[str, Any]],
        *,
        cutoff_ts: float | None = None,
    ) -> None:
        """Verify zero future leakage, zero horizon overlap, zero embargo breach, and zero group overlap."""
        if not train_rows or not test_rows:
            raise ValueError("train_rows and test_rows must both be non-empty")

        train_ts = [_finite_timestamp(r.get(self.timestamp_key), f"train.{self.timestamp_key}") for r in train_rows]
        test_ts = [_finite_timestamp(r.get(self.timestamp_key), f"test.{self.timestamp_key}") for r in test_rows]
        max_train_ts = max(train_ts)
        min_test_ts = min(test_ts)

        if max_train_ts >= min_test_ts:
            raise ValueError(
                f"chronological leakage: max(train.timestamp)={max_train_ts} >= min(test.timestamp)={min_test_ts}"
            )
        if cutoff_ts is not None:
            cutoff = _finite_timestamp(cutoff_ts, "cutoff_ts")
            if max_train_ts >= cutoff:
                raise ValueError(f"train timestamp {max_train_ts} >= cutoff_ts {cutoff}")
            if min_test_ts < cutoff:
                raise ValueError(f"test timestamp {min_test_ts} < cutoff_ts {cutoff}")

        if self.embargo > 0.0:
            boundary = float(cutoff_ts) if cutoff_ts is not None else min_test_ts
            if max_train_ts > boundary - self.embargo:
                raise ValueError(
                    f"embargo violation: max(train.timestamp)={max_train_ts} > boundary - embargo ({boundary - self.embargo})"
                )

        if self.horizon_end_key:
            for idx, row in enumerate(train_rows):
                if self.horizon_end_key in row and row[self.horizon_end_key] is not None:
                    h_end = _finite_timestamp(row[self.horizon_end_key], f"train[{idx}].{self.horizon_end_key}")
                    if h_end >= min_test_ts or (cutoff_ts is not None and h_end > float(cutoff_ts)):
                        raise ValueError(
                            f"horizon leakage in train[{idx}]: {self.horizon_end_key}={h_end} overlaps test start {min_test_ts}"
                        )

        train_groups = {str(r[self.group_key]) for r in train_rows}
        test_groups = {str(r[self.group_key]) for r in test_rows}
        overlap = sorted(train_groups & test_groups)
        if overlap:
            raise ValueError(f"group overlap between train and test: {overlap[:5]}")
