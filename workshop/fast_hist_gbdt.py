"""Deterministic SHA-256 group folds and column-major uint8 Histogram GBDT with O(bins) sibling subtraction."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterable

import numpy as np


MAX_HIST_EDGE_BYTES = 50_000
_VALID_LOSSES = ("binary_logloss", "mse", "multiclass_logloss")


def _sigmoid_scalar(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


_C99_KEYWORDS = frozenset({
    "auto", "break", "case", "char", "const", "continue", "default", "do",
    "double", "else", "enum", "extern", "float", "for", "goto", "if",
    "inline", "int", "long", "register", "restrict", "return", "short",
    "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
    "unsigned", "void", "volatile", "while", "_Bool", "_Complex", "_Imaginary",
})


def _c_ident(name: str) -> str:
    chars = [c if (c.isalnum() or c == "_") else "_" for c in str(name)]
    cleaned = "".join(chars)
    if not cleaned or cleaned[0].isdigit() or cleaned in _C99_KEYWORDS:
        cleaned = f"f_{cleaned}"
    return cleaned


def _c_str(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _fmt_float(val: float) -> str:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"non-finite float in edge export: {val!r}")
    s = repr(fval)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def deterministic_group_folds(
    group_ids: Iterable[Any],
    n_folds: int = 5,
    *,
    salt: str = "workshop-v5",
) -> list[int]:
    """Map group identifiers to deterministic cross-validation folds via canonical UTF-8 SHA-256.

    Independent of PYTHONHASHSEED and directly portable across Python, JS, C99, Go, and Rust.
    """
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise ValueError(f"n_folds must be an integer >= 2, got {n_folds!r}")
    if not isinstance(salt, str):
        raise ValueError(f"salt must be a string, got {type(salt).__name__}")

    folds: list[int] = []
    for idx, gid in enumerate(group_ids):
        if gid is None or isinstance(gid, bool):
            raise ValueError(f"group_ids[{idx}] must be a non-empty identifier, got {gid!r}")
        gid_str = str(gid)
        if not gid_str.strip():
            raise ValueError(f"group_ids[{idx}] must not be empty or whitespace-only")
        digest = hashlib.sha256(f"{salt}:{gid_str}".encode("utf-8")).digest()
        u64 = int.from_bytes(digest[:8], byteorder="big", signed=False)
        folds.append(int(u64 % n_folds))
    return folds


def _sha256_fold_detail(gid: Any, n_folds: int, salt: str) -> tuple[str, int]:
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise ValueError(f"n_folds must be an integer >= 2, got {n_folds!r}")
    if gid is None or isinstance(gid, bool):
        raise ValueError(f"invalid group_id {gid!r}")
    gid_str = str(gid)
    if not gid_str.strip():
        raise ValueError("group_id must not be empty or whitespace-only")
    digest = hashlib.sha256(f"{salt}:{gid_str}".encode("utf-8")).digest()
    u64 = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return f"0x{u64:016x}", int(u64 % n_folds)


def _py_scalar(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    return v


def _coerce_cell(val: Any, allow_missing: bool) -> float:
    if val is None:
        if allow_missing:
            return float("nan")
        raise ValueError("missing/None feature value not allowed when allow_missing=False")
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        if math.isnan(fval):
            if allow_missing:
                return fval
            raise ValueError("NaN feature value not allowed when allow_missing=False")
        if not math.isfinite(fval):
            raise ValueError(f"non-finite feature value: {val!r}")
        return fval
    raise ValueError(f"expected numeric/boolean feature value, got {val!r}")


def _to_float_matrix(
    X: Any,
    *,
    feature_names: list[str] | None,
    allow_missing: bool,
) -> tuple[np.ndarray, list[str]]:
    if isinstance(X, np.ndarray):
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"X must be a non-empty 2D matrix, got shape {arr.shape}")
        if np.any(np.isinf(arr)):
            raise ValueError("X contains +/-inf values")
        if not allow_missing and np.any(np.isnan(arr)):
            raise ValueError("X contains NaN values while allow_missing=False")
        n_feats = arr.shape[1]
        names = list(feature_names) if feature_names is not None else [f"f_{i}" for i in range(n_feats)]
        if len(names) != n_feats:
            raise ValueError(f"feature_names length {len(names)} != {n_feats}")
        return np.ascontiguousarray(arr, dtype=np.float64), names

    rows = list(X)
    if not rows:
        raise ValueError("X must be non-empty")

    if isinstance(rows[0], dict):
        if feature_names is None:
            common = set(rows[0].keys())
            for r in rows[1:]:
                common &= set(r.keys())
            names = sorted(str(k) for k in common)
            if not names:
                raise ValueError("dict records share no common feature keys")
        else:
            names = list(feature_names)
        mat = np.empty((len(rows), len(names)), dtype=np.float64)
        for i, row in enumerate(rows):
            for j, fname in enumerate(names):
                raw = row.get(fname, None if allow_missing else 0.0)
                mat[i, j] = _coerce_cell(raw, allow_missing)
        return mat, names

    first = rows[0]
    if not isinstance(first, (list, tuple, np.ndarray)):
        raise ValueError("X must be a 2D array-like or sequence of dicts")
    n_feats = len(first)
    if n_feats == 0:
        raise ValueError("X rows must have at least 1 feature")
    names = list(feature_names) if feature_names is not None else [f"f_{i}" for i in range(n_feats)]
    if len(names) != n_feats:
        raise ValueError(f"feature_names length {len(names)} != {n_feats}")
    mat = np.empty((len(rows), n_feats), dtype=np.float64)
    for i, row in enumerate(rows):
        if len(row) != n_feats:
            raise ValueError(f"inconsistent row length at index {i}: expected {n_feats}, got {len(row)}")
        for j in range(n_feats):
            mat[i, j] = _coerce_cell(row[j], allow_missing)
    return mat, names


def _compute_bin_edges(col: np.ndarray, max_bins: int, *, allow_missing: bool = False) -> list[float]:
    is_finite = np.isfinite(col)
    finite = col[is_finite]
    if finite.size == 0:
        return []
    uniq = np.unique(finite)
    if uniq.size <= 1:
        if uniq.size == 1 and allow_missing and np.any(np.isnan(col)):
            return [float(uniq[0])]
        return []
    if uniq.size <= max_bins:
        edges = [(float(uniq[i]) / 2.0 + float(uniq[i + 1]) / 2.0) for i in range(uniq.size - 1)]
        return [e for i, e in enumerate(edges) if i == 0 or e > edges[i - 1]]
    probs = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]
    q_vals = np.quantile(finite, probs)
    uniq_q = np.unique(q_vals)
    # Keep strictly increasing thresholds within finite range
    edges_out: list[float] = []
    min_v = float(uniq[0])
    max_v = float(uniq[-1])
    for q in uniq_q:
        fq = float(q)
        if min_v <= fq < max_v and (not edges_out or fq > edges_out[-1]):
            edges_out.append(fq)
    return edges_out


def build_col_major_histograms(
    X_col_major: np.ndarray,
    grad: np.ndarray,
    hess: np.ndarray,
    indices: np.ndarray,
    hist_width: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (G, H, C) histograms of shape (n_features, hist_width) over column-major uint8 data."""
    n_features = X_col_major.shape[0]
    idx = np.asarray(indices, dtype=np.intp)
    g_sub = grad[idx]
    h_sub = hess[idx]

    G = np.zeros((n_features, hist_width), dtype=np.float64)
    H = np.zeros((n_features, hist_width), dtype=np.float64)
    C = np.zeros((n_features, hist_width), dtype=np.int64)

    for f in range(n_features):
        bins = X_col_major[f, idx]
        G[f] = np.bincount(bins, weights=g_sub, minlength=hist_width)[:hist_width]
        H[f] = np.bincount(bins, weights=h_sub, minlength=hist_width)[:hist_width]
        C[f] = np.bincount(bins, minlength=hist_width)[:hist_width]
    return G, H, C


def _unpack_hist(hist: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(hist, dict):
        return (
            np.asarray(hist["G"], dtype=np.float64),
            np.asarray(hist["H"], dtype=np.float64),
            np.asarray(hist["C"], dtype=np.int64),
        )
    return (
        np.asarray(hist[0], dtype=np.float64),
        np.asarray(hist[1], dtype=np.float64),
        np.asarray(hist[2], dtype=np.int64),
    )


def verify_subtraction_exactness(
    X_col_major: np.ndarray,
    grad: np.ndarray,
    hess: np.ndarray,
    parent_hist: Any,
    left_idx: np.ndarray,
    right_idx: np.ndarray,
    *,
    tol: float = 1e-11,
) -> dict[str, Any]:
    """Verify O(bins) sibling histogram subtraction matches brute-force accumulation within tol."""
    G_p, H_p, C_p = _unpack_hist(parent_hist)
    width = G_p.shape[1]
    l_idx = np.asarray(left_idx, dtype=np.intp)
    r_idx = np.asarray(right_idx, dtype=np.intp)
    small_is_left = len(l_idx) <= len(r_idx)
    small_idx = l_idx if small_is_left else r_idx
    large_idx = r_idx if small_is_left else l_idx

    G_s, H_s, C_s = build_col_major_histograms(X_col_major, grad, hess, small_idx, width)
    G_sub = G_p - G_s
    H_sub = H_p - H_s
    C_sub = C_p - C_s

    G_brute, H_brute, C_brute = build_col_major_histograms(X_col_major, grad, hess, large_idx, width)

    max_g_diff = float(np.max(np.abs(G_sub - G_brute)))
    max_h_diff = float(np.max(np.abs(H_sub - H_brute)))
    max_c_diff = int(np.max(np.abs(C_sub - C_brute)))

    if max_g_diff >= tol or max_h_diff >= tol or max_c_diff != 0:
        raise AssertionError(
            f"sibling subtraction drift: max_g_diff={max_g_diff}, max_h_diff={max_h_diff}, max_c_diff={max_c_diff}"
        )

    return {
        "exact": True,
        "max_g_diff": max_g_diff,
        "max_h_diff": max_h_diff,
        "max_c_diff": max_c_diff,
        "small_side": "left" if small_is_left else "right",
        "small_rows": int(len(small_idx)),
        "large_rows": int(len(large_idx)),
    }


class ColumnMajorHistGBDT:
    """Histogram Gradient Boosted Decision Trees with contiguous column-major uint8 layout and O(bins) sibling subtraction."""

    FORMAT = "specialist-workshop/hist-gbdt-v1"

    def __init__(
        self,
        *,
        loss: str = "binary_logloss",
        n_estimators: int = 32,
        max_depth: int = 4,
        min_leaf: int = 4,
        max_bins: int = 64,
        learning_rate: float = 0.1,
        l2_reg: float = 1.0,
        min_split_gain: float = 1e-6,
        allow_missing: bool = True,
        feature_names: list[str] | None = None,
        classes: list[Any] | None = None,
    ) -> None:
        if loss not in _VALID_LOSSES:
            raise ValueError(f"unsupported loss {loss!r}; expected one of {_VALID_LOSSES}")
        if not (2 <= int(max_bins) <= 255):
            raise ValueError(f"max_bins must be in [2, 255], got {max_bins!r}")
        if int(n_estimators) < 1:
            raise ValueError(f"n_estimators must be >= 1, got {n_estimators!r}")
        if int(max_depth) < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth!r}")
        if int(min_leaf) < 1:
            raise ValueError(f"min_leaf must be >= 1, got {min_leaf!r}")
        if float(learning_rate) <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate!r}")
        if float(l2_reg) < 0.0:
            raise ValueError(f"l2_reg must be >= 0, got {l2_reg!r}")

        self.loss = str(loss)
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.min_leaf = int(min_leaf)
        self.max_bins = int(max_bins)
        self.learning_rate = float(learning_rate)
        self.l2_reg = float(l2_reg)
        self.min_split_gain = float(min_split_gain)
        self.allow_missing = bool(allow_missing)
        self.feature_names_ = list(feature_names) if feature_names is not None else []
        self.classes_: list[Any] = list(classes) if classes is not None else []

        self.n_features_: int = len(self.feature_names_)
        self.bin_edges: list[list[float]] = []
        self.n_bins_per_feature_: list[int] = []
        self.hist_width_: int = 2
        self.base_scores: list[float] = []
        self.trees: list[dict[str, Any]] = []
        self.X_col_major_: np.ndarray | None = None
        self.stats_: dict[str, int] = self._empty_stats()

    @staticmethod
    def verify_subtraction_exactness(
        X_col_major: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        parent_hist: Any,
        left_idx: np.ndarray,
        right_idx: np.ndarray,
        *,
        tol: float = 1e-11,
    ) -> dict[str, Any]:
        """Verify O(bins) sibling histogram subtraction matches brute-force accumulation within tol."""
        return verify_subtraction_exactness(
            X_col_major, grad, hess, parent_hist, left_idx, right_idx, tol=tol
        )

    @staticmethod
    def _empty_stats() -> dict[str, int]:
        return {
            "rows_accumulated": 0,
            "rows_accumulated_at_root": 0,
            "rows_accumulated_after_root": 0,
            "rows_saved_by_subtraction": 0,
            "subtraction_nodes": 0,
            "root_nodes": 0,
        }

    def quantize_matrix(self, X: Any) -> np.ndarray:
        """Quantize input samples into contiguous column-major (n_features, n_samples) uint8 layout."""
        if not self.bin_edges and self.n_features_ == 0:
            raise RuntimeError("bin_edges must be initialized before calling quantize_matrix")
        mat, _ = _to_float_matrix(
            X,
            feature_names=self.feature_names_ or None,
            allow_missing=self.allow_missing,
        )
        if mat.shape[1] != self.n_features_:
            raise ValueError(f"expected {self.n_features_} features, got {mat.shape[1]}")
        n_samples = mat.shape[0]
        X_cm = np.empty((self.n_features_, n_samples), dtype=np.uint8, order="C")
        for f in range(self.n_features_):
            col = mat[:, f]
            edges = np.asarray(self.bin_edges[f], dtype=np.float64)
            n_bins_f = len(edges) + 1
            if self.allow_missing:
                isnan = np.isnan(col)
                binned = np.empty(n_samples, dtype=np.uint8)
                non_nan = ~isnan
                if edges.size > 0:
                    binned[non_nan] = np.searchsorted(edges, col[non_nan], side="left").astype(np.uint8)
                else:
                    binned[non_nan] = 0
                binned[isnan] = n_bins_f
            else:
                if edges.size > 0:
                    binned = np.searchsorted(edges, col, side="left").astype(np.uint8)
                else:
                    binned = np.zeros(n_samples, dtype=np.uint8)
            X_cm[f, :] = binned
        return X_cm

    def compute_split_histograms_pair(
        self,
        X_col_major: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        parent_hist: Any,
        left_idx: np.ndarray,
        right_idx: np.ndarray,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Build ONLY the smaller sibling's histogram and derive the larger sibling in O(bins)."""
        G_p, H_p, C_p = _unpack_hist(parent_hist)
        width = G_p.shape[1]
        l_idx = np.asarray(left_idx, dtype=np.intp)
        r_idx = np.asarray(right_idx, dtype=np.intp)

        small_is_left = len(l_idx) <= len(r_idx)
        small_idx = l_idx if small_is_left else r_idx
        large_idx = r_idx if small_is_left else l_idx

        small_hist = build_col_major_histograms(X_col_major, grad, hess, small_idx, width)
        G_s, H_s, C_s = small_hist
        large_hist = (G_p - G_s, H_p - H_s, C_p - C_s)

        self.stats_["rows_accumulated"] += int(len(small_idx))
        self.stats_["rows_accumulated_after_root"] += int(len(small_idx))
        self.stats_["rows_saved_by_subtraction"] += int(len(large_idx))
        self.stats_["subtraction_nodes"] += 1

        if small_is_left:
            return small_hist, large_hist
        return large_hist, small_hist

    def _find_best_split_from_hist(
        self,
        hist: tuple[np.ndarray, np.ndarray, np.ndarray],
        g_tot: float,
        h_tot: float,
        n_tot: int,
    ) -> dict[str, Any] | None:
        G, H, C = hist
        parent_score = (g_tot * g_tot) / (h_tot + self.l2_reg) if (h_tot + self.l2_reg) > 0.0 else 0.0
        best_gain = self.min_split_gain
        best: dict[str, Any] | None = None

        for f in range(self.n_features_):
            edges = self.bin_edges[f]
            n_bins_f = len(edges) + 1
            if n_bins_f < 2:
                continue

            g_cum = np.cumsum(G[f, : n_bins_f - 1])
            h_cum = np.cumsum(H[f, : n_bins_f - 1])
            c_cum = np.cumsum(C[f, : n_bins_f - 1])

            if self.allow_missing:
                m_bin = n_bins_f
                g_miss = float(G[f, m_bin])
                h_miss = float(H[f, m_bin])
                c_miss = int(C[f, m_bin])
                directions = (True, False) if c_miss > 0 else (True,)
            else:
                g_miss = 0.0
                h_miss = 0.0
                c_miss = 0
                directions = (True,)

            for miss_left in directions:
                if miss_left:
                    g_left = g_cum + g_miss
                    h_left = h_cum + h_miss
                    c_left = c_cum + c_miss
                else:
                    g_left = g_cum
                    h_left = h_cum
                    c_left = c_cum

                g_right = g_tot - g_left
                h_right = h_tot - h_left
                c_right = n_tot - c_left

                valid = (
                    (c_left >= self.min_leaf)
                    & (c_right >= self.min_leaf)
                    & ((h_left + self.l2_reg) > 0.0)
                    & ((h_right + self.l2_reg) > 0.0)
                )
                if not np.any(valid):
                    continue

                scores = np.full(n_bins_f - 1, -np.inf, dtype=np.float64)
                scores[valid] = (
                    (g_left[valid] * g_left[valid]) / (h_left[valid] + self.l2_reg)
                    + (g_right[valid] * g_right[valid]) / (h_right[valid] + self.l2_reg)
                )
                gains = scores - parent_score
                cand_bin = int(np.argmax(gains))
                cand_gain = float(gains[cand_bin])
                if cand_gain > best_gain:
                    best_gain = cand_gain
                    best = {
                        "feature_idx": f,
                        "feature_name": self.feature_names_[f],
                        "bin_idx": cand_bin,
                        "threshold": float(edges[cand_bin]),
                        "missing_goes_left": bool(miss_left),
                        "gain": cand_gain,
                    }
        return best

    def _fit_single_tree(
        self,
        X_cm: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        class_idx: int,
    ) -> tuple[dict[str, Any], np.ndarray]:
        n_samples = X_cm.shape[1]
        root_indices = np.arange(n_samples, dtype=np.intp)
        root_hist = build_col_major_histograms(X_cm, grad, hess, root_indices, self.hist_width_)
        self.stats_["rows_accumulated"] += n_samples
        self.stats_["rows_accumulated_at_root"] += n_samples
        self.stats_["root_nodes"] += 1

        leaf_preds = np.zeros(n_samples, dtype=np.float64)

        def make_leaf(indices: np.ndarray, g_sum: float, h_sum: float) -> dict[str, Any]:
            denom = h_sum + self.l2_reg
            val = round(float(self.learning_rate * (-g_sum / denom)), 12) if denom > 0.0 else 0.0
            leaf_preds[indices] = val
            return {"value": val}

        def grow(
            indices: np.ndarray,
            hist: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
            depth: int,
            g_sum: float,
            h_sum: float,
        ) -> dict[str, Any]:
            n_sub = len(indices)
            if depth >= self.max_depth or n_sub < 2 * self.min_leaf or hist is None:
                return make_leaf(indices, g_sum, h_sum)

            split = self._find_best_split_from_hist(hist, g_sum, h_sum, n_sub)
            if split is None:
                return make_leaf(indices, g_sum, h_sum)

            f = split["feature_idx"]
            b_idx = split["bin_idx"]
            miss_left = split["missing_goes_left"]
            bins = X_cm[f, indices]
            if self.allow_missing and miss_left:
                m_bin = len(self.bin_edges[f]) + 1
                go_left = (bins <= b_idx) | (bins == m_bin)
            else:
                go_left = bins <= b_idx

            left_idx = indices[go_left]
            right_idx = indices[~go_left]

            g_left = float(np.sum(grad[left_idx]))
            h_left = float(np.sum(hess[left_idx]))
            g_right = g_sum - g_left
            h_right = h_sum - h_left

            need_children_hist = (depth + 1 < self.max_depth) and (
                len(left_idx) >= 2 * self.min_leaf or len(right_idx) >= 2 * self.min_leaf
            )
            if need_children_hist:
                left_hist, right_hist = self.compute_split_histograms_pair(
                    X_cm, grad, hess, hist, left_idx, right_idx
                )
            else:
                left_hist, right_hist = None, None

            return {
                "feature_idx": f,
                "feature": split["feature_name"],
                "threshold": split["threshold"],
                "bin_idx": b_idx,
                "missing_goes_left": miss_left,
                "left": grow(left_idx, left_hist, depth + 1, g_left, h_left),
                "right": grow(right_idx, right_hist, depth + 1, g_right, h_right),
            }

        g_total = float(np.sum(grad))
        h_total = float(np.sum(hess))
        root_node = grow(root_indices, root_hist, 0, g_total, h_total)
        return {"class_idx": int(class_idx), "root": root_node}, leaf_preds

    def fit(self, X: Any, y: Iterable[Any]) -> "ColumnMajorHistGBDT":
        mat, names = _to_float_matrix(
            X,
            feature_names=self.feature_names_ or None,
            allow_missing=self.allow_missing,
        )
        y_list = list(y)
        n_samples, n_features = mat.shape
        if len(y_list) != n_samples:
            raise ValueError(f"X rows ({n_samples}) != y length ({len(y_list)})")

        self.feature_names_ = names
        self.n_features_ = n_features
        self.bin_edges = [
            _compute_bin_edges(mat[:, f], self.max_bins, allow_missing=self.allow_missing)
            for f in range(n_features)
        ]
        self.n_bins_per_feature_ = [len(edges) + 1 for edges in self.bin_edges]
        self.hist_width_ = max(self.n_bins_per_feature_) + (1 if self.allow_missing else 0)
        self.hist_width_ = max(2, self.hist_width_)

        X_cm = self.quantize_matrix(mat)
        self.X_col_major_ = X_cm
        self.stats_ = self._empty_stats()
        self.trees = []

        if self.loss == "mse":
            y_arr = np.asarray([float(v) for v in y_list], dtype=np.float64)
            if not np.all(np.isfinite(y_arr)):
                raise ValueError("y contains non-finite values for mse loss")
            self.classes_ = []
            b0 = float(np.mean(y_arr))
            self.base_scores = [b0]
            F = np.full(n_samples, b0, dtype=np.float64)
            hess = np.ones(n_samples, dtype=np.float64)
            for _ in range(self.n_estimators):
                grad = F - y_arr
                tree_obj, delta = self._fit_single_tree(X_cm, grad, hess, 0)
                self.trees.append(tree_obj)
                F += delta
            return self

        if self.loss == "binary_logloss":
            if self.classes_:
                classes = [_py_scalar(c) for c in self.classes_]
            else:
                uniq = sorted({_py_scalar(v) for v in y_list}, key=lambda v: str(v))
                if set(uniq) <= {0, 1} or set(uniq) <= {False, True}:
                    classes = [0, 1]
                else:
                    classes = uniq
            if len(classes) == 1:
                classes = [classes[0], 1 if classes[0] == 0 else f"not_{classes[0]}"]
            if len(classes) != 2:
                raise ValueError(f"binary_logloss requires exactly 2 classes, got {classes!r}")
            self.classes_ = classes
            pos_label = classes[1]
            y_bin = np.asarray([1.0 if _py_scalar(v) == pos_label else 0.0 for v in y_list], dtype=np.float64)
            p0 = float(np.clip(np.mean(y_bin), 1e-6, 1.0 - 1e-6))
            b0 = float(math.log(p0 / (1.0 - p0)))
            self.base_scores = [b0]
            F = np.full(n_samples, b0, dtype=np.float64)
            for _ in range(self.n_estimators):
                clipped = np.clip(F, -30.0, 30.0)
                p = 1.0 / (1.0 + np.exp(-clipped))
                grad = p - y_bin
                hess = np.maximum(p * (1.0 - p), 1e-6)
                tree_obj, delta = self._fit_single_tree(X_cm, grad, hess, 0)
                self.trees.append(tree_obj)
                F += delta
            return self

        # multiclass_logloss
        classes = [_py_scalar(c) for c in self.classes_] if self.classes_ else sorted({_py_scalar(v) for v in y_list}, key=lambda v: str(v))
        if len(classes) < 2:
            raise ValueError(f"multiclass_logloss requires >= 2 classes, got {classes!r}")
        self.classes_ = classes
        n_classes = len(classes)
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.asarray([cls_to_idx[_py_scalar(v)] for v in y_list], dtype=np.int64)
        counts = np.bincount(y_idx, minlength=n_classes)
        priors = np.clip(counts / float(n_samples), 1e-6, 1.0)
        self.base_scores = [float(math.log(p)) for p in priors]
        F = np.tile(np.asarray(self.base_scores, dtype=np.float64), (n_samples, 1))
        for _ in range(self.n_estimators):
            max_f = np.max(F, axis=1, keepdims=True)
            exps = np.exp(F - max_f)
            probs = exps / np.sum(exps, axis=1, keepdims=True)
            for c in range(n_classes):
                grad = probs[:, c] - (y_idx == c).astype(np.float64)
                hess = np.maximum(2.0 * probs[:, c] * (1.0 - probs[:, c]), 1e-6)
                tree_obj, delta = self._fit_single_tree(X_cm, grad, hess, c)
                self.trees.append(tree_obj)
                F[:, c] += delta
        return self

    def _eval_tree_row(self, node: dict[str, Any], row: np.ndarray) -> float:
        cur = node
        while "value" not in cur:
            v = float(row[cur["feature_idx"]])
            if math.isnan(v):
                go_left = bool(cur.get("missing_goes_left", True))
            else:
                go_left = v <= float(cur["threshold"])
            cur = cur["left"] if go_left else cur["right"]
        return float(cur["value"])

    def predict_logits(self, X: Any) -> np.ndarray:
        """Predict raw boosting margins: shape (M,) for binary/mse or (M, K) for multiclass."""
        if not self.base_scores:
            raise RuntimeError("ColumnMajorHistGBDT is not fitted")
        mat, _ = _to_float_matrix(
            X,
            feature_names=self.feature_names_ or None,
            allow_missing=self.allow_missing,
        )
        if mat.shape[1] != self.n_features_:
            raise ValueError(f"expected {self.n_features_} features, got {mat.shape[1]}")
        n_rows = mat.shape[0]
        if self.loss in ("binary_logloss", "mse"):
            out = np.full(n_rows, float(self.base_scores[0]), dtype=np.float64)
            for i in range(n_rows):
                row = mat[i]
                acc = 0.0
                for t in self.trees:
                    acc += self._eval_tree_row(t["root"], row)
                out[i] += acc
            return out

        n_classes = len(self.base_scores)
        out = np.tile(np.asarray(self.base_scores, dtype=np.float64), (n_rows, 1))
        for i in range(n_rows):
            row = mat[i]
            for t in self.trees:
                c = int(t["class_idx"])
                out[i, c] += self._eval_tree_row(t["root"], row)
        return out

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.loss == "mse":
            raise ValueError("predict_proba is not defined for loss='mse'")
        logits = self.predict_logits(X)
        if self.loss == "binary_logloss":
            n_rows = logits.shape[0]
            probs = np.empty((n_rows, 2), dtype=np.float64)
            for i in range(n_rows):
                p1 = _sigmoid_scalar(float(logits[i]))
                probs[i, 0] = 1.0 - p1
                probs[i, 1] = p1
            return probs
        max_l = np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits - max_l)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        if self.loss == "mse":
            return self.predict_logits(X)
        probs = self.predict_proba(X)
        idx = np.argmax(probs, axis=1)
        return np.asarray([self.classes_[int(i)] for i in idx])

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.FORMAT,
            "loss": self.loss,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_leaf": self.min_leaf,
            "max_bins": self.max_bins,
            "learning_rate": self.learning_rate,
            "l2_reg": self.l2_reg,
            "min_split_gain": self.min_split_gain,
            "allow_missing": self.allow_missing,
            "n_features": self.n_features_,
            "feature_names": list(self.feature_names_),
            "classes": list(self.classes_),
            "bin_edges": [[float(x) for x in edges] for edges in self.bin_edges],
            "base_scores": [float(x) for x in self.base_scores],
            "trees": self.trees,
            "stats": dict(self.stats_),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ColumnMajorHistGBDT":
        if payload.get("format") != cls.FORMAT:
            raise ValueError(f"unsupported hist gbdt format: {payload.get('format')!r}")
        model = cls(
            loss=payload["loss"],
            n_estimators=int(payload["n_estimators"]),
            max_depth=int(payload["max_depth"]),
            min_leaf=int(payload["min_leaf"]),
            max_bins=int(payload["max_bins"]),
            learning_rate=float(payload["learning_rate"]),
            l2_reg=float(payload["l2_reg"]),
            min_split_gain=float(payload["min_split_gain"]),
            allow_missing=bool(payload["allow_missing"]),
            feature_names=list(payload["feature_names"]),
            classes=list(payload.get("classes", [])),
        )
        model.n_features_ = int(payload["n_features"])
        model.bin_edges = [[float(x) for x in edges] for edges in payload["bin_edges"]]
        model.n_bins_per_feature_ = [len(edges) + 1 for edges in model.bin_edges]
        model.hist_width_ = max(model.n_bins_per_feature_, default=1) + (1 if model.allow_missing else 0)
        model.hist_width_ = max(2, model.hist_width_)
        model.base_scores = [float(x) for x in payload["base_scores"]]
        model.trees = list(payload["trees"])
        model.stats_ = dict(payload.get("stats", cls._empty_stats()))
        return model


# ---------------------------------------------------------------------------
# < 50 KB Zero-Dependency Edge Export & Parity Verification
# ---------------------------------------------------------------------------

def _flatten_hist_trees(model: ColumnMajorHistGBDT) -> dict[str, Any]:
    nodes: list[tuple[int, float, int, int, int, int]] = []
    leaf_vals: list[float] = []
    roots: list[tuple[int, int]] = []

    def visit(node: dict[str, Any]) -> int:
        if "value" in node:
            lf = len(leaf_vals)
            leaf_vals.append(float(node["value"]))
            idx = len(nodes)
            nodes.append((-1, 0.0, 1, -1, -1, lf))
            return idx
        left_i = visit(node["left"])
        right_i = visit(node["right"])
        idx = len(nodes)
        nodes.append((
            int(node["feature_idx"]),
            float(node["threshold"]),
            1 if node.get("missing_goes_left", True) else 0,
            left_i,
            right_i,
            -1,
        ))
        return idx

    for t in model.trees:
        roots.append((int(t["class_idx"]), visit(t["root"])))

    return {
        "loss": model.loss,
        "n_features": model.n_features_,
        "feature_names": list(model.feature_names_),
        "classes": list(model.classes_),
        "base_scores": [float(v) for v in model.base_scores],
        "roots": roots,
        "nodes": nodes,
        "leaf_vals": leaf_vals,
    }


def _compile_hist_py(model: ColumnMajorHistGBDT) -> str:
    flat = _flatten_hist_trees(model)
    nodes_src = ", ".join(
        f"({f}, {_fmt_float(thr)}, {ml}, {l}, {r}, {lf})"
        for f, thr, ml, l, r, lf in flat["nodes"]
    )
    if len(flat["nodes"]) == 1:
        nodes_src += ","
    roots_src = ", ".join(f"({c}, {r})" for c, r in flat["roots"])
    if len(flat["roots"]) == 1:
        roots_src += ","
    leaves_src = ", ".join(_fmt_float(v) for v in flat["leaf_vals"])
    if len(flat["leaf_vals"]) == 1:
        leaves_src += ","
    base_src = ", ".join(_fmt_float(v) for v in flat["base_scores"])
    if len(flat["base_scores"]) == 1:
        base_src += ","

    return "\n".join([
        '"""Generated by workshop.fast_hist_gbdt — standalone pure-stdlib HistGBDT."""',
        "import math",
        "",
        f"LOSS = {repr(flat['loss'])}",
        f"FEATURE_NAMES = {repr(tuple(flat['feature_names']))}",
        f"CLASSES = {repr(tuple(flat['classes']))}",
        f"BASE_SCORES = ({base_src})",
        f"ROOTS = ({roots_src})",
        f"NODES = ({nodes_src})",
        f"LEAVES = ({leaves_src})",
        "",
        """def _extract_vec(row):
    if isinstance(row, dict):
        out = []
        for fn in FEATURE_NAMES:
            v = row.get(fn)
            out.append(float("nan") if v is None else (1.0 if isinstance(v, bool) and v else (0.0 if isinstance(v, bool) else float(v))))
        return out
    return [float("nan") if v is None else (1.0 if isinstance(v, bool) and v else (0.0 if isinstance(v, bool) else float(v))) for v in row]

def predict_logits(row):
    x = _extract_vec(row)
    logits = list(BASE_SCORES)
    for cls_idx, root in ROOTS:
        cur = root
        while NODES[cur][5] < 0:
            f_idx, thr, miss_left, left_i, right_i, _ = NODES[cur]
            v = x[f_idx]
            go_left = bool(miss_left) if math.isnan(v) else (v <= thr)
            cur = left_i if go_left else right_i
        logits[cls_idx] += LEAVES[NODES[cur][5]]
    return logits

def predict(row):
    logits = predict_logits(row)
    if LOSS == "mse":
        return {"value": logits[0], "logits": logits}
    if LOSS == "binary_logloss":
        z = logits[0]
        p1 = (1.0 / (1.0 + math.exp(-z))) if z >= 0.0 else (math.exp(z) / (1.0 + math.exp(z)))
        probs = [1.0 - p1, p1]
        pred = CLASSES[1] if p1 >= 0.5 else CLASSES[0]
        return {"prediction": pred, "probs": probs, "logits": logits}
    max_l = max(logits)
    exps = [math.exp(v - max_l) for v in logits]
    s = sum(exps)
    probs = [e / s for e in exps]
    best = max(range(len(probs)), key=lambda i: probs[i])
    return {"prediction": CLASSES[best], "probs": probs, "logits": logits}
""",
    ])


def _compile_hist_js(model: ColumnMajorHistGBDT) -> str:
    flat = _flatten_hist_trees(model)
    nodes_src = ",".join(
        f"[{f},{_fmt_float(thr)},{ml},{l},{r},{lf}]"
        for f, thr, ml, l, r, lf in flat["nodes"]
    )
    roots_src = ",".join(f"[{c},{r}]" for c, r in flat["roots"])
    leaves_src = ",".join(_fmt_float(v) for v in flat["leaf_vals"])
    base_src = ",".join(_fmt_float(v) for v in flat["base_scores"])

    return "\n".join([
        "// Generated by workshop.fast_hist_gbdt — standalone zero-dependency ES module",
        f"export const LOSS = {json.dumps(flat['loss'])};",
        f"export const FEATURE_NAMES = {json.dumps(flat['feature_names'], separators=(',', ':'))};",
        f"export const CLASSES = {json.dumps(flat['classes'], separators=(',', ':'))};",
        f"const BASE_SCORES = [{base_src}];",
        f"const ROOTS = [{roots_src}];",
        f"const NODES = [{nodes_src}];",
        f"const LEAVES = [{leaves_src}];",
        """
function extractVec(row) {
  if (Array.isArray(row)) {
    return row.map(v => (v === null || v === undefined) ? NaN : (typeof v === "boolean" ? (v ? 1.0 : 0.0) : Number(v)));
  }
  return FEATURE_NAMES.map(fn => {
    const v = row[fn];
    return (v === null || v === undefined) ? NaN : (typeof v === "boolean" ? (v ? 1.0 : 0.0) : Number(v));
  });
}

export function predictLogits(row) {
  const x = extractVec(row);
  const logits = BASE_SCORES.slice();
  for (const [clsIdx, root] of ROOTS) {
    let cur = root;
    while (NODES[cur][5] < 0) {
      const nd = NODES[cur];
      const v = x[nd[0]];
      const goLeft = Number.isNaN(v) ? (nd[2] === 1) : (v <= nd[1]);
      cur = goLeft ? nd[3] : nd[4];
    }
    logits[clsIdx] += LEAVES[NODES[cur][5]];
  }
  return logits;
}

export function predict(row) {
  const logits = predictLogits(row);
  if (LOSS === "mse") {
    return { value: logits[0], logits };
  }
  if (LOSS === "binary_logloss") {
    const z = logits[0];
    const p1 = z >= 0.0 ? (1.0 / (1.0 + Math.exp(-z))) : (Math.exp(z) / (1.0 + Math.exp(z)));
    const probs = [1.0 - p1, p1];
    const prediction = p1 >= 0.5 ? CLASSES[1] : CLASSES[0];
    return { prediction, probs, logits };
  }
  const maxL = Math.max(...logits);
  const exps = logits.map(v => Math.exp(v - maxL));
  const s = exps.reduce((a, b) => a + b, 0.0);
  const probs = exps.map(e => e / s);
  let best = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[best]) best = i;
  }
  return { prediction: CLASSES[best], probs, logits };
}
""",
    ])


def _compile_hist_c(model: ColumnMajorHistGBDT) -> str:
    flat = _flatten_hist_trees(model)
    n_feats = max(1, flat["n_features"])
    n_logits = max(1, len(flat["base_scores"]))
    n_probs = 2 if flat["loss"] == "binary_logloss" else n_logits
    n_trees = len(flat["roots"])
    n_nodes = len(flat["nodes"])
    n_leaves = len(flat["leaf_vals"])

    lines: list[str] = [
        "/* Generated by workshop.fast_hist_gbdt — standalone zero-malloc C99 header */",
        "#ifndef WORKSHOP_FAST_HIST_GBDT_H",
        "#define WORKSHOP_FAST_HIST_GBDT_H",
        "",
        "#include <math.h>",
        "#include <stddef.h>",
        "",
        f"#define HIST_GBDT_NUM_FEATURES {n_feats}",
        f"#define HIST_GBDT_NUM_LOGITS {n_logits}",
        f"#define HIST_GBDT_NUM_PROBS {n_probs}",
        f"#define HIST_GBDT_NUM_TREES {n_trees}",
        "",
        "typedef struct {",
    ]
    for fn in flat["feature_names"]:
        lines.append(f"    double {_c_ident(fn)};")
    if not flat["feature_names"]:
        lines.append("    int _unused;")
    lines.extend([
        "} HistGbdtState;",
        "",
        "typedef struct {",
        "    int pred_class;",
        "    double value;",
        f"    double logits[{n_logits}];",
        f"    double probs[{n_probs}];",
        "} HistGbdtPrediction;",
        "",
        f"static const double HIST_BASE[{n_logits}] = {{{','.join(_fmt_float(v) for v in flat['base_scores'])}}};",
    ])

    if n_trees > 0 and n_nodes > 0 and n_leaves > 0:
        lines.extend([
            f"static const int HIST_ROOT_CLS[{n_trees}] = {{{','.join(str(c) for c, _ in flat['roots'])}}};",
            f"static const int HIST_ROOT_NODE[{n_trees}] = {{{','.join(str(r) for _, r in flat['roots'])}}};",
            f"static const int HIST_N_FEAT[{n_nodes}] = {{{','.join(str(n[0]) for n in flat['nodes'])}}};",
            f"static const double HIST_N_THR[{n_nodes}] = {{{','.join(_fmt_float(n[1]) for n in flat['nodes'])}}};",
            f"static const int HIST_N_MLEFT[{n_nodes}] = {{{','.join(str(n[2]) for n in flat['nodes'])}}};",
            f"static const int HIST_N_LEFT[{n_nodes}] = {{{','.join(str(n[3]) for n in flat['nodes'])}}};",
            f"static const int HIST_N_RIGHT[{n_nodes}] = {{{','.join(str(n[4]) for n in flat['nodes'])}}};",
            f"static const int HIST_N_LEAF[{n_nodes}] = {{{','.join(str(n[5]) for n in flat['nodes'])}}};",
            f"static const double HIST_LEAVES[{n_leaves}] = {{{','.join(_fmt_float(v) for v in flat['leaf_vals'])}}};",
        ])

    lines.append("")
    lines.append(f"static inline void hist_gbdt_predict_vec(const double x[{n_feats}], HistGbdtPrediction *out) {{")
    lines.append(f"    for (int c = 0; c < {n_logits}; c++) out->logits[c] = HIST_BASE[c];")
    if n_trees > 0 and n_nodes > 0 and n_leaves > 0:
        lines.append("""    for (int t = 0; t < HIST_GBDT_NUM_TREES; t++) {
        int cur = HIST_ROOT_NODE[t];
        while (HIST_N_LEAF[cur] < 0) {
            int f = HIST_N_FEAT[cur];
            double v = x[f];
            int go_left = isnan(v) ? HIST_N_MLEFT[cur] : (v <= HIST_N_THR[cur]);
            cur = go_left ? HIST_N_LEFT[cur] : HIST_N_RIGHT[cur];
        }
        out->logits[HIST_ROOT_CLS[t]] += HIST_LEAVES[HIST_N_LEAF[cur]];
    }""")
    else:
        lines.append("    (void)x;")

    if flat["loss"] == "mse":
        lines.extend([
            "    out->value = out->logits[0];",
            "    out->pred_class = 0;",
            "    out->probs[0] = 0.0;",
        ])
    elif flat["loss"] == "binary_logloss":
        lines.extend([
            "    double z = out->logits[0];",
            "    double p1 = (z >= 0.0) ? (1.0 / (1.0 + exp(-z))) : (exp(z) / (1.0 + exp(z)));",
            "    out->probs[0] = 1.0 - p1;",
            "    out->probs[1] = p1;",
            "    out->pred_class = (p1 >= 0.5) ? 1 : 0;",
            "    out->value = p1;",
        ])
    else:
        lines.extend([
            "    double max_l = out->logits[0];",
            f"    for (int c = 1; c < {n_logits}; c++) if (out->logits[c] > max_l) max_l = out->logits[c];",
            "    double s = 0.0;",
            f"    for (int c = 0; c < {n_logits}; c++) {{ out->probs[c] = exp(out->logits[c] - max_l); s += out->probs[c]; }}",
            "    int best = 0;",
            f"    for (int c = 0; c < {n_logits}; c++) {{ out->probs[c] /= s; if (out->probs[c] > out->probs[best]) best = c; }}",
            "    out->pred_class = best;",
            "    out->value = out->probs[best];",
        ])
    lines.append("}")
    lines.append("")
    lines.append("static inline HistGbdtPrediction hist_gbdt_predict_state(const HistGbdtState *state) {")
    lines.append(f"    double x[{n_feats}];")
    for idx, fn in enumerate(flat["feature_names"]):
        lines.append(f"    x[{idx}] = state->{_c_ident(fn)};")
    if not flat["feature_names"]:
        lines.append("    (void)state; x[0] = 0.0;")
    lines.extend([
        "    HistGbdtPrediction out;",
        "    hist_gbdt_predict_vec(x, &out);",
        "    return out;",
        "}",
        "",
        "#endif /* WORKSHOP_FAST_HIST_GBDT_H */",
        "",
    ])
    return "\n".join(lines)


def compile_hist_gbdt_edge(model: ColumnMajorHistGBDT, *, target: str) -> str:
    """Compile a ColumnMajorHistGBDT to standalone 'json', 'py', 'js'/'mjs', or 'c'/'h'."""
    t = target.lower()
    if t == "json":
        return json.dumps(model.to_dict(), separators=(",", ":"), allow_nan=False)
    if t == "py":
        return _compile_hist_py(model)
    if t in ("js", "mjs"):
        return _compile_hist_js(model)
    if t in ("c", "h"):
        return _compile_hist_c(model)
    raise ValueError(f"unsupported HistGBDT edge target: {target!r}")


def verify_hist_gbdt_parity(
    model: ColumnMajorHistGBDT,
    inputs: Any,
    *,
    max_bytes: int = MAX_HIST_EDGE_BYTES,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Compile ColumnMajorHistGBDT to JSON, Py, JS, and C99; verify < max_bytes and 100% parity."""
    mat, _ = _to_float_matrix(
        inputs,
        feature_names=model.feature_names_ or None,
        allow_missing=model.allow_missing,
    )
    json_src = compile_hist_gbdt_edge(model, target="json")
    py_src = compile_hist_gbdt_edge(model, target="py")
    js_src = compile_hist_gbdt_edge(model, target="js")
    c_src = compile_hist_gbdt_edge(model, target="c")

    sizes = {
        "json_bytes": len(json_src.encode("utf-8")),
        "py_bytes": len(py_src.encode("utf-8")),
        "js_bytes": len(js_src.encode("utf-8")),
        "c_bytes": len(c_src.encode("utf-8")),
    }
    for k, sz in sizes.items():
        if sz >= max_bytes:
            raise AssertionError(f"compiled HistGBDT {k}={sz} >= {max_bytes}")

    node_bin = shutil.which("node")
    clang_bin = shutil.which("xcrun") or shutil.which("clang")
    if node_bin is None or clang_bin is None:
        raise RuntimeError("node and clang are required for HistGBDT cross-language parity")

    base_logits = model.predict_logits(mat)
    if base_logits.ndim == 1:
        base_logits = base_logits.reshape(-1, 1)
    base_probs = model.predict_proba(mat) if model.loss != "mse" else np.zeros((mat.shape[0], 1), dtype=np.float64)
    base_preds = model.predict(mat).tolist()

    # JSON-safe row representation (None for NaN)
    json_rows = [
        [None if math.isnan(float(v)) else float(v) for v in mat[i]]
        for i in range(mat.shape[0])
    ]

    with tempfile.TemporaryDirectory(prefix="hist-gbdt-parity-") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "hist_edge.py").write_text(py_src, encoding="utf-8")
        (tmp_dir / "hist_edge.mjs").write_text(js_src, encoding="utf-8")
        (tmp_dir / "hist_edge.h").write_text(c_src, encoding="utf-8")
        rows_path = tmp_dir / "rows.json"
        rows_path.write_text(json.dumps(json_rows, allow_nan=False), encoding="utf-8")

        py_runner = tmp_dir / "run_py.py"
        py_runner.write_text(
            "import json, sys\n"
            f"sys.path.insert(0, {repr(str(tmp_dir))})\n"
            "import hist_edge\n"
            "rows = json.loads(open(sys.argv[1]).read())\n"
            "print(json.dumps([hist_edge.predict(r) for r in rows]))\n",
            encoding="utf-8",
        )
        py_out = json.loads(
            subprocess.run([sys.executable, str(py_runner), str(rows_path)], capture_output=True, text=True, check=True).stdout
        )

        js_runner = tmp_dir / "run_js.mjs"
        js_runner.write_text(
            "import fs from 'node:fs';\n"
            "import { predict } from './hist_edge.mjs';\n"
            "const rows = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
            "process.stdout.write(JSON.stringify(rows.map(r => predict(r))));\n",
            encoding="utf-8",
        )
        js_out = json.loads(
            subprocess.run([node_bin, str(js_runner), str(rows_path)], capture_output=True, text=True, check=True).stdout
        )

        c_driver = tmp_dir / "run_c.c"
        c_bin = tmp_dir / "run_c"
        c_lines = [
            "#include <stdio.h>",
            "#include <math.h>",
            '#include "hist_edge.h"',
            "int main(void) {",
            "    HistGbdtState st;",
        ]
        for i in range(mat.shape[0]):
            c_lines.append("    {")
            for j, fn in enumerate(model.feature_names_):
                val = float(mat[i, j])
                lit = "NAN" if math.isnan(val) else _fmt_float(val)
                c_lines.append(f"        st.{_c_ident(fn)} = {lit};")
            c_lines.append("        HistGbdtPrediction p = hist_gbdt_predict_state(&st);")
            c_lines.append('        printf("%d|%.17g|", p.pred_class, p.value);')
            c_lines.append('        for (int k = 0; k < HIST_GBDT_NUM_LOGITS; k++) printf("%s%.17g", k ? "," : "", p.logits[k]);')
            c_lines.append('        printf("|");')
            c_lines.append('        for (int k = 0; k < HIST_GBDT_NUM_PROBS; k++) printf("%s%.17g", k ? "," : "", p.probs[k]);')
            c_lines.append('        printf("\\n");')
            c_lines.append("    }")
        c_lines.extend(["    return 0;", "}"])
        c_driver.write_text("\n".join(c_lines), encoding="utf-8")

        compile_cmd = (
            ["xcrun", "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_driver), "-lm", "-o", str(c_bin)]
            if Path(clang_bin).name == "xcrun"
            else [clang_bin, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_driver), "-lm", "-o", str(c_bin)]
        )
        subprocess.run(compile_cmd, capture_output=True, text=True, check=True)
        c_stdout = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True).stdout.strip().splitlines()
        c_out: list[dict[str, Any]] = []
        for line in c_stdout:
            cls_s, val_s, log_s, prob_s = line.split("|", 3)
            c_out.append({
                "pred_class": int(cls_s),
                "value": float(val_s),
                "logits": [float(x) for x in log_s.split(",")],
                "probs": [float(x) for x in prob_s.split(",")],
            })

    reloaded = ColumnMajorHistGBDT.from_dict(json.loads(json_src))
    re_logits = reloaded.predict_logits(mat)
    if re_logits.ndim == 1:
        re_logits = re_logits.reshape(-1, 1)

    max_diff = 0.0
    for i in range(mat.shape[0]):
        for j in range(base_logits.shape[1]):
            d_re = abs(float(re_logits[i, j]) - float(base_logits[i, j]))
            d_py = abs(float(py_out[i]["logits"][j]) - float(base_logits[i, j]))
            d_js = abs(float(js_out[i]["logits"][j]) - float(base_logits[i, j]))
            d_c = abs(float(c_out[i]["logits"][j]) - float(base_logits[i, j]))
            max_diff = max(max_diff, d_re, d_py, d_js, d_c)
            if max(d_re, d_py, d_js, d_c) > tol:
                raise AssertionError(f"HistGBDT logit parity mismatch at row {i}: diffs={(d_re, d_py, d_js, d_c)}")
        if model.loss != "mse":
            for j in range(base_probs.shape[1]):
                dp_py = abs(float(py_out[i]["probs"][j]) - float(base_probs[i, j]))
                dp_js = abs(float(js_out[i]["probs"][j]) - float(base_probs[i, j]))
                dp_c = abs(float(c_out[i]["probs"][j]) - float(base_probs[i, j]))
                max_diff = max(max_diff, dp_py, dp_js, dp_c)
                if max(dp_py, dp_js, dp_c) > tol:
                    raise AssertionError(f"HistGBDT prob parity mismatch at row {i}: diffs={(dp_py, dp_js, dp_c)}")
            if py_out[i]["prediction"] != base_preds[i] or js_out[i]["prediction"] != base_preds[i]:
                raise AssertionError(f"HistGBDT prediction mismatch at row {i}")
            if model.classes_[c_out[i]["pred_class"]] != base_preds[i]:
                raise AssertionError(f"HistGBDT C99 prediction mismatch at row {i}")

    return {
        "rows_tested": int(mat.shape[0]),
        **sizes,
        "max_bytes_limit": max_bytes,
        "max_diff": max_diff,
        "parity_ok": True,
    }


def generate_golden_vectors(*, output_path: str | Path | None = None) -> dict[str, Any]:
    """Generate deterministic cross-language conformance vectors (< 25 KB JSON)."""
    # 1. SHA-256 deterministic group folds (12 vectors)
    fold_cases = [
        ("cluster-alpha", "workshop-v5", 5),
        ("cluster-beta", "workshop-v5", 5),
        ("0", "workshop-v5", 5),
        (0, "workshop-v5", 5),
        (42, "workshop-v5", 5),
        ("tenant-a/shard-09", "workshop-v5", 5),
        ("tenant-b/shard-09", "workshop-v5", 4),
        ("node-π-east", "workshop-v5", 7),
        ("job_0001", "ci-salt-2", 3),
        ("job_0002", "ci-salt-2", 3),
        ("999999", "custom-salt", 10),
        ("canary-group-x", "custom-salt", 8),
    ]
    sha256_group_folds = []
    for gid, salt, n_folds in fold_cases:
        u64_hex, fold = _sha256_fold_detail(gid, n_folds, salt)
        sha256_group_folds.append({
            "group_id": gid,
            "salt": salt,
            "n_folds": n_folds,
            "expected_u64_hex": u64_hex,
            "expected_fold": fold,
        })

    # 2. uint8 binning (12 x 4 matrix, including missing value None -> NaN)
    bin_rows: list[list[float | None]] = [
        [0.10, 1.0, 10.0, 0.0],
        [0.25, 2.0, 12.0, 1.0],
        [0.40, 2.0, 15.0, 0.0],
        [0.55, 3.0, 18.0, 1.0],
        [0.70, 4.0, 20.0, 0.0],
        [0.85, 4.0, 24.0, 1.0],
        [1.00, 5.0, 28.0, 0.0],
        [1.15, 6.0, 30.0, 1.0],
        [1.30, 6.0, 34.0, 0.0],
        [1.45, 7.0, 38.0, 1.0],
        [1.60, 8.0, 42.0, 0.0],
        [None, 8.0, 46.0, 1.0],
    ]
    bin_model = ColumnMajorHistGBDT(
        loss="binary_logloss",
        n_estimators=2,
        max_depth=3,
        min_leaf=2,
        max_bins=4,
        allow_missing=True,
        feature_names=["latency_ms", "retry_tier", "queue_depth", "cache_warm"],
    )
    bin_mat, _ = _to_float_matrix(bin_rows, feature_names=bin_model.feature_names_, allow_missing=True)
    bin_model.n_features_ = 4
    bin_model.bin_edges = [_compute_bin_edges(bin_mat[:, f], 4) for f in range(4)]
    bin_model.n_bins_per_feature_ = [len(e) + 1 for e in bin_model.bin_edges]
    bin_model.hist_width_ = max(bin_model.n_bins_per_feature_) + 1
    X_cm_bin = bin_model.quantize_matrix(bin_mat)

    # 3. Sibling histogram subtraction vector
    grad = np.array([-0.42, -0.35, -0.28, -0.15, 0.12, 0.22, 0.31, 0.44, -0.18, 0.25, 0.37, -0.30], dtype=np.float64)
    hess = np.array([0.24, 0.23, 0.21, 0.25, 0.24, 0.22, 0.20, 0.23, 0.24, 0.22, 0.21, 0.23], dtype=np.float64)
    all_idx = np.arange(12, dtype=np.intp)
    parent_hist = build_col_major_histograms(X_cm_bin, grad, hess, all_idx, bin_model.hist_width_)
    left_idx = np.array([0, 1, 2, 3, 8], dtype=np.intp)
    right_idx = np.array([4, 5, 6, 7, 9, 10, 11], dtype=np.intp)
    small_hist = build_col_major_histograms(X_cm_bin, grad, hess, left_idx, bin_model.hist_width_)
    sub_large = (parent_hist[0] - small_hist[0], parent_hist[1] - small_hist[1], parent_hist[2] - small_hist[2])
    best_split = bin_model._find_best_split_from_hist(parent_hist, float(np.sum(grad)), float(np.sum(hess)), 12)

    def _hist_json(h: tuple[np.ndarray, np.ndarray, np.ndarray]) -> dict[str, Any]:
        return {
            "G": [[round(float(v), 12) for v in row] for row in h[0]],
            "H": [[round(float(v), 12) for v in row] for row in h[1]],
            "C": [[int(v) for v in row] for row in h[2]],
        }

    # 4. Trained 4-tree ColumnMajorHistGBDT + 8 input vectors
    rng = np.random.default_rng(2026)
    train_n = 48
    X_train = np.column_stack([
        rng.uniform(0.0, 2.0, size=train_n),
        rng.integers(1, 9, size=train_n).astype(np.float64),
        rng.uniform(5.0, 50.0, size=train_n),
        rng.integers(0, 2, size=train_n).astype(np.float64),
    ])
    score = 2.2 * (X_train[:, 0] - 1.0) + 0.35 * (X_train[:, 2] - 25.0) - 0.8 * X_train[:, 3]
    y_train = (score > 0.0).astype(int)
    model_4 = ColumnMajorHistGBDT(
        loss="binary_logloss",
        n_estimators=4,
        max_depth=3,
        min_leaf=3,
        max_bins=16,
        learning_rate=0.25,
        l2_reg=1.0,
        allow_missing=True,
        feature_names=["latency_ms", "retry_tier", "queue_depth", "cache_warm"],
    ).fit(X_train, y_train)

    eval_rows: list[list[float | None]] = [
        [0.20, 2.0, 8.0, 1.0],
        [0.65, 3.0, 14.0, 1.0],
        [0.95, 4.0, 24.0, 0.0],
        [1.15, 5.0, 29.0, 1.0],
        [1.45, 6.0, 36.0, 0.0],
        [1.80, 8.0, 44.0, 0.0],
        [0.40, 1.0, 40.0, 0.0],
        [None, 7.0, 38.0, 0.0],
    ]
    eval_logits = model_4.predict_logits(eval_rows)
    eval_probs = model_4.predict_proba(eval_rows)
    eval_preds = model_4.predict(eval_rows)

    payload: dict[str, Any] = {
        "format": "specialist-workshop/hist-gbdt-golden-v1",
        "sha256_group_folds": sha256_group_folds,
        "uint8_binning": {
            "feature_names": bin_model.feature_names_,
            "max_bins": 4,
            "allow_missing": True,
            "input_matrix": bin_rows,
            "bin_edges": [[float(x) for x in edges] for edges in bin_model.bin_edges],
            "n_bins_per_feature": bin_model.n_bins_per_feature_,
            "hist_width": bin_model.hist_width_,
            "X_col_major": [[int(v) for v in row] for row in X_cm_bin],
        },
        "sibling_histogram_subtraction": {
            "grad": [float(v) for v in grad],
            "hess": [float(v) for v in hess],
            "left_idx": [int(i) for i in left_idx],
            "right_idx": [int(i) for i in right_idx],
            "smaller_side": "left",
            "parent_hist": _hist_json(parent_hist),
            "smaller_child_hist": _hist_json(small_hist),
            "subtracted_larger_child_hist": _hist_json(sub_large),
            "best_split": best_split,
        },
        "trained_model_predictions": {
            "model": model_4.to_dict(),
            "inputs": eval_rows,
            "expected_logits": [float(v) for v in eval_logits],
            "expected_probs": [[float(p[0]), float(p[1])] for p in eval_probs],
            "expected_predictions": [int(v) for v in eval_preds],
        },
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload
