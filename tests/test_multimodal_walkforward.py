"""Tests for multimodal patch descriptor extraction and GroupWalkForwardSplit leakage guards."""

import math

import numpy as np
import pytest

from workshop.multimodal import (
    PATCH_DESCRIPTOR_NAMES,
    GroupWalkForwardSplit,
    MultimodalFeatureFuser,
    extract_patch_descriptors,
    pooled_patch_4x4,
    validate_patch,
)


def _synthetic_patch(size: int) -> list[list[float]]:
    patch = []
    for r in range(size):
        row = []
        for c in range(size):
            # Peak near (row=1, col=size-2) so NE quadrant & east/north are identifiable
            val = 0.1 + (0.7 if (r < size // 4 and c >= size // 2) else 0.0)
            if r == 1 and c == size - 2:
                val = 1.0
            row.append(val)
        patch.append(row)
    return patch


def test_patch_validation_and_descriptors_16_and_32():
    for size in (16, 32):
        p = _synthetic_patch(size)
        desc = extract_patch_descriptors(p)
        assert tuple(desc.keys()) == PATCH_DESCRIPTOR_NAMES
        assert all(math.isfinite(v) for v in desc.values())
        assert desc["quad_ne"] > desc["quad_sw"]
        assert desc["corridor_north"] > desc["corridor_south"]
        assert desc["patch_max"] == pytest.approx(1.0)
        assert desc["peak_row_norm"] == pytest.approx(1.0 / (size - 1))
        assert desc["peak_col_norm"] == pytest.approx((size - 2) / (size - 1))

        pooled = pooled_patch_4x4(np.array(p))
        assert len(pooled) == 16
        assert pooled["pool_0_3"] > pooled["pool_3_0"]

    # Invalid dimensions
    with pytest.raises(ValueError):
        validate_patch([[0.1] * 8 for _ in range(8)])
    with pytest.raises(ValueError):
        validate_patch([[0.1] * 15 for _ in range(16)])

    # Reject NaN / Inf
    bad_nan = _synthetic_patch(16)
    bad_nan[3][4] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        extract_patch_descriptors(bad_nan)

    bad_inf = _synthetic_patch(16)
    bad_inf[0][0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        extract_patch_descriptors(bad_inf)


def test_multimodal_feature_fuser():
    fuser = MultimodalFeatureFuser(include_pooled_4x4=True)
    state = {"signal_class": "clock_diff", "thermal_load": 0.42, "patch": _synthetic_patch(16)}
    fused = fuser.transform_state(state)
    assert "patch" not in fused
    assert fused["signal_class"] == "clock_diff"
    assert fused["thermal_load"] == 0.42
    for name in PATCH_DESCRIPTOR_NAMES:
        assert name in fused
    assert "pool_0_0" in fused
    assert MultimodalFeatureFuser.from_dict(fuser.to_dict()).to_dict() == fuser.to_dict()


def test_group_walk_forward_split_purging_embargo_and_leakage_guards():
    records = [
        {"id": "r1", "group": "g1", "timestamp": 10.0, "horizon_end_ts": 12.0},
        {"id": "r2", "group": "g2", "timestamp": 15.0, "horizon_end_ts": 18.0},
        # Overlaps cutoff=20.0 via horizon_end_ts=22.0 -> must be purged
        {"id": "r3", "group": "g3", "timestamp": 17.0, "horizon_end_ts": 22.0},
        # Within embargo=3.0 of cutoff=20.0 -> must be embargoed
        {"id": "r4", "group": "g4", "timestamp": 18.5, "horizon_end_ts": 19.5},
        {"id": "r5", "group": "g5", "timestamp": 20.0, "horizon_end_ts": 24.0},
        {"id": "r6", "group": "g6", "timestamp": 25.0, "horizon_end_ts": 28.0},
    ]

    splitter = GroupWalkForwardSplit(embargo=3.0)
    train, test = splitter.split(records, cutoff_ts=20.0)
    assert [r["id"] for r in train] == ["r1", "r2"]
    assert [r["id"] for r in test] == ["r5", "r6"]
    assert splitter.last_audit["purged_count"] == 1
    assert splitter.last_audit["embargoed_count"] == 1

    # Group spanning train & test -> raises ValueError immediately
    leaky_group = list(records) + [{"id": "r7", "group": "g1", "timestamp": 26.0, "horizon_end_ts": 27.0}]
    with pytest.raises(ValueError, match="group leakage"):
        splitter.split(leaky_group, cutoff_ts=20.0)

    # Chronological violation -> raises ValueError
    with pytest.raises(ValueError, match="chronological leakage"):
        splitter.validate_split(
            [{"id": "a", "group": "ga", "timestamp": 21.0, "horizon_end_ts": 22.0}],
            [{"id": "b", "group": "gb", "timestamp": 20.0, "horizon_end_ts": 21.0}],
        )

    # Horizon overlap in manual validate_split -> raises ValueError
    with pytest.raises(ValueError, match="horizon leakage"):
        splitter.validate_split(
            [{"id": "a", "group": "ga", "timestamp": 15.0, "horizon_end_ts": 21.0}],
            [{"id": "b", "group": "gb", "timestamp": 20.0, "horizon_end_ts": 22.0}],
        )
