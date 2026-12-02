"""Comprehensive tests for AsymmetricBinaryGateCascade and ColumnMajorHistGBDT."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from workshop.binary_stage import (
    DEFAULT_REGIME_POLICIES,
    MAX_BINARY_EDGE_BYTES,
    AsymmetricBinaryGateCascade,
    RegimePolicy,
    compile_binary_gate_edge,
    verify_binary_gate_parity,
)
from workshop.cascade import DeclarativeRule
from workshop.fast_hist_gbdt import (
    MAX_HIST_EDGE_BYTES,
    ColumnMajorHistGBDT,
    build_col_major_histograms,
    compile_hist_gbdt_edge,
    deterministic_group_folds,
    generate_golden_vectors,
    verify_hist_gbdt_parity,
    verify_subtraction_exactness,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = REPO_ROOT / "examples" / "fast-hist-gbdt-golden-vectors.json"


def _make_ci_sanitizer_dataset(seed: int, n_groups: int = 30, per_group: int = 10):
    rng = np.random.default_rng(seed)
    rows = []
    stages = ["asan", "ubsan", "tsan"]
    for g in range(n_groups):
        gid = f"repo_cluster_{g:02d}"
        stage = stages[g % len(stages)]
        for _ in range(per_group):
            changed_loc = float(rng.uniform(0.0, 200.0))
            pointer_density = float(rng.uniform(0.0, 1.0))
            cache_hit_ratio = float(rng.uniform(0.0, 1.0))
            is_leaf_pkg = bool(rng.integers(0, 2))
            has_asm = bool(rng.random() < 0.12)
            doc_only = bool((not has_asm) and changed_loc < 12.0 and pointer_density < 0.15)

            if has_asm:
                y = True
            elif doc_only:
                y = False
            else:
                logit = (
                    0.045 * (changed_loc - 85.0)
                    + 3.2 * (pointer_density - 0.45)
                    - 2.4 * (cache_hit_ratio - 0.5)
                    - (1.1 if is_leaf_pkg else 0.0)
                    + (0.4 if stage == "tsan" else -0.2 if stage == "ubsan" else 0.1)
                )
                prob = 1.0 / (1.0 + math.exp(-logit))
                y = bool(rng.random() < prob)

            rows.append({
                "group_id": gid,
                "state": {
                    "changed_loc": changed_loc,
                    "pointer_density": pointer_density,
                    "cache_hit_ratio": cache_hit_ratio,
                    "is_leaf_pkg": is_leaf_pkg,
                    "has_asm": has_asm,
                    "doc_only": doc_only,
                    "stage": stage,
                },
                "target": y,
            })
    return rows


def _build_ci_gate():
    must_include = [
        DeclarativeRule(
            name="always_include_inline_asm",
            forbid_actions=["skip"],
            all_of=[{"field": "has_asm", "op": "==", "value": True}],
        )
    ]
    must_skip = [
        DeclarativeRule(
            name="provably_noop_doc_only",
            forbid_actions=["include"],
            all_of=[
                {"field": "doc_only", "op": "==", "value": True},
                {"field": "has_asm", "op": "==", "value": False},
            ],
        )
    ]
    return AsymmetricBinaryGateCascade(
        must_include_rules=must_include,
        must_skip_rules=must_skip,
        n_estimators=15,
        max_depth=3,
        min_leaf=3,
        learning_rate=0.2,
    )


def test_asymmetric_binary_gate_regimes_and_guard_precedence():
    assert "fast_internal" in DEFAULT_REGIME_POLICIES
    assert "high_assurance" in DEFAULT_REGIME_POLICIES
    assert DEFAULT_REGIME_POLICIES["fast_internal"].allow_auto_skip is True
    assert DEFAULT_REGIME_POLICIES["high_assurance"].allow_auto_skip is False

    train_rows = _make_ci_sanitizer_dataset(seed=101, n_groups=24, per_group=10)
    gate = _build_ci_gate().fit(train_rows)

    # 1. Precedence: if both must_include and must_skip match, must_include wins
    overlap_state = {
        "changed_loc": 4.0,
        "pointer_density": 0.05,
        "cache_hit_ratio": 0.9,
        "is_leaf_pkg": True,
        "has_asm": True,
        "doc_only": True,
        "stage": "asan",
    }
    for reg in ("fast_internal", "high_assurance"):
        dec = gate.decide(overlap_state, regime=reg)
        assert dec["action"] == "auto_include"
        assert dec["tier_used"] == "must_include_guard"
        assert dec["p_include"] == 1.0
        assert dec["omission_blocked"] is False

    # 2. Deterministic must_skip_rule is allowed even in high_assurance
    noop_state = dict(overlap_state, has_asm=False, doc_only=True)
    for reg in ("fast_internal", "high_assurance"):
        dec = gate.decide(noop_state, regime=reg)
        assert dec["action"] == "auto_skip"
        assert dec["tier_used"] == "must_skip_guard"
        assert dec["p_include"] == 0.0
        assert dec["p_skip"] == 1.0
        assert dec["omission_blocked"] is False

    # 3. High-precision scorer skip state: fast_internal -> auto_skip, high_assurance -> flagged_review
    easy_skip_state = {
        "changed_loc": 14.0,
        "pointer_density": 0.02,
        "cache_hit_ratio": 0.98,
        "is_leaf_pkg": True,
        "has_asm": False,
        "doc_only": False,
        "stage": "ubsan",
    }
    fast_dec = gate.decide(easy_skip_state, regime="fast_internal")
    ha_dec = gate.decide(easy_skip_state, regime="high_assurance")
    assert fast_dec["tier_used"] == "binary_scorer"
    assert fast_dec["p_skip"] >= gate.regimes["fast_internal"].skip_threshold
    assert fast_dec["action"] == "auto_skip"
    assert fast_dec["omission_blocked"] is False

    assert ha_dec["tier_used"] == "binary_scorer"
    assert ha_dec["p_skip"] >= gate.regimes["high_assurance"].skip_threshold
    assert ha_dec["action"] == "flagged_review"
    assert ha_dec["omission_blocked"] is True
    assert abs(fast_dec["p_include"] - ha_dec["p_include"]) < 1e-12


def test_calibrate_thresholds_for_false_omission_rate():
    train_rows = _make_ci_sanitizer_dataset(seed=202, n_groups=30, per_group=12)
    cal_rows = _make_ci_sanitizer_dataset(seed=303, n_groups=20, per_group=12)
    eval_rows = _make_ci_sanitizer_dataset(seed=404, n_groups=25, per_group=12)

    gate = _build_ci_gate().fit(train_rows)
    cal_summary = gate.calibrate_thresholds_for_for(
        cal_rows,
        max_false_omission_rate=0.02,
        group_key="group_id",
        regime="fast_internal",
    )
    assert cal_summary["empirical_for"] <= 0.02 + 1e-12
    assert cal_summary["group_weighted_for"] <= 0.02 + 1e-12
    assert 0.5 <= cal_summary["skip_threshold"] <= 1.0

    # Verify held-out False Omission Rate on fast_internal
    pred_skips = []
    for row in eval_rows:
        dec = gate.decide(row["state"], regime="fast_internal")
        if dec["action"] == "auto_skip":
            pred_skips.append(1 if row["target"] else 0)
    if pred_skips:
        heldout_for = sum(pred_skips) / len(pred_skips)
        assert heldout_for <= 0.03


def test_binary_gate_edge_parity_120_plus_cases_and_empty_struct():
    train_rows = _make_ci_sanitizer_dataset(seed=505, n_groups=20, per_group=10)
    gate = _build_ci_gate().fit(train_rows)

    # JSON round-trip check
    reloaded = AsymmetricBinaryGateCascade.from_dict(json.loads(json.dumps(gate.to_dict())))
    eval_rows = _make_ci_sanitizer_dataset(seed=606, n_groups=8, per_group=10)

    states_and_regimes = []
    for row in eval_rows[:65]:
        states_and_regimes.append((row["state"], "fast_internal"))
        states_and_regimes.append((row["state"], "high_assurance"))

    # Add unseen category, missing numeric field, and guard boundary states
    states_and_regimes.append((dict(eval_rows[0]["state"], stage="msan_unseen"), "fast_internal"))
    states_and_regimes.append((dict(eval_rows[1]["state"], changed_loc=None), "high_assurance"))
    states_and_regimes.append((dict(eval_rows[2]["state"], has_asm=True, doc_only=True), "high_assurance"))
    assert len(states_and_regimes) >= 120

    report = verify_binary_gate_parity(gate, states_and_regimes, max_bytes=MAX_BINARY_EDGE_BYTES)
    assert report["parity_ok"] is True
    assert report["cases_tested"] >= 120
    assert report["py_bytes"] < MAX_BINARY_EDGE_BYTES
    assert report["js_bytes"] < MAX_BINARY_EDGE_BYTES
    assert report["c_bytes"] < MAX_BINARY_EDGE_BYTES
    assert report["max_prob_diff"] < 1e-9

    # Ensure reloaded model matches original
    for st, reg in states_and_regimes[:20]:
        assert reloaded.decide(st, regime=reg) == gate.decide(st, regime=reg)

    # Ensure empty-state C99 header compiles cleanly under -std=c99 -O2 -Wall -Wextra -Werror
    empty_gate = AsymmetricBinaryGateCascade(
        regimes={
            "fast_internal": RegimePolicy("fast_internal", 0.55, 0.80, True, "flagged_review"),
            "high_assurance": RegimePolicy("high_assurance", 0.35, 0.85, False, "auto_include"),
        }
    )
    c_src = compile_binary_gate_edge(empty_gate, target="c")
    assert "int _unused;" in c_src
    clang_bin = shutil.which("xcrun") or shutil.which("clang")
    assert clang_bin is not None
    with tempfile.TemporaryDirectory(prefix="empty-bg-") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "empty_gate.h").write_text(c_src, encoding="utf-8")
        drv = tmp_dir / "drv.c"
        bin_p = tmp_dir / "drv"
        drv.write_text(
            '#include <stdio.h>\n#include "empty_gate.h"\n'
            "int main(void) {\n"
            "    BinaryGateState st = {0};\n"
            '    BinaryGateDecision d = binary_gate_decide(&st, "high_assurance");\n'
            '    printf("%s\\n", d.action);\n'
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        cmd = (
            ["xcrun", "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(drv), "-lm", "-o", str(bin_p)]
            if Path(clang_bin).name == "xcrun"
            else [clang_bin, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(drv), "-lm", "-o", str(bin_p)]
        )
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        out = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True).stdout.strip()
        assert out == "auto_include"


def test_deterministic_group_folds_cross_process_hashseed_invariance():
    with pytest.raises(ValueError):
        deterministic_group_folds(["a"], n_folds=1)
    with pytest.raises(ValueError):
        deterministic_group_folds([None], n_folds=3)
    with pytest.raises(ValueError):
        deterministic_group_folds(["   "], n_folds=3)

    gids = [0, "0", 1, "group-a", "group-b", "shard/99", "utf8-λ"]
    baseline = deterministic_group_folds(gids, n_folds=5, salt="workshop-v5")
    assert baseline[0] == baseline[1]

    script = (
        "import json; from workshop.fast_hist_gbdt import deterministic_group_folds; "
        "gids = [0, '0', 1, 'group-a', 'group-b', 'shard/99', 'utf8-λ']; "
        "print(json.dumps(deterministic_group_folds(gids, n_folds=5, salt='workshop-v5')))"
    )
    outputs = []
    for seed_val in ("7", "424242"):
        env = dict(os.environ, PYTHONHASHSEED=seed_val, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(json.loads(proc.stdout))
    assert outputs[0] == baseline
    assert outputs[1] == baseline


def test_golden_conformance_vectors_exact_recomputation():
    assert GOLDEN_PATH.exists(), f"Missing golden vectors at {GOLDEN_PATH}"
    raw_bytes = GOLDEN_PATH.read_bytes()
    assert len(raw_bytes) < 25_000
    golden = json.loads(raw_bytes.decode("utf-8"))

    # Also confirm generate_golden_vectors() reproduces exact same payload
    fresh = generate_golden_vectors()
    assert fresh == golden

    # 1. SHA-256 group folds
    for vec in golden["sha256_group_folds"]:
        got = deterministic_group_folds([vec["group_id"]], n_folds=vec["n_folds"], salt=vec["salt"])[0]
        assert got == vec["expected_fold"]

    # 2. uint8 binning and column-major contiguity
    bvec = golden["uint8_binning"]
    dummy = ColumnMajorHistGBDT(
        max_bins=bvec["max_bins"],
        allow_missing=bvec["allow_missing"],
        feature_names=bvec["feature_names"],
    )
    dummy.n_features_ = len(bvec["feature_names"])
    dummy.bin_edges = bvec["bin_edges"]
    X_cm = dummy.quantize_matrix(bvec["input_matrix"])
    assert X_cm.dtype == np.uint8
    assert X_cm.flags["C_CONTIGUOUS"]
    for f_idx in range(dummy.n_features_):
        assert X_cm[f_idx, :].flags["C_CONTIGUOUS"]
    assert X_cm.tolist() == bvec["X_col_major"]

    # 3. Sibling histogram subtraction exactness
    svec = golden["sibling_histogram_subtraction"]
    grad = np.asarray(svec["grad"], dtype=np.float64)
    hess = np.asarray(svec["hess"], dtype=np.float64)
    left_idx = np.asarray(svec["left_idx"], dtype=np.intp)
    right_idx = np.asarray(svec["right_idx"], dtype=np.intp)
    parent_hist = (
        np.asarray(svec["parent_hist"]["G"], dtype=np.float64),
        np.asarray(svec["parent_hist"]["H"], dtype=np.float64),
        np.asarray(svec["parent_hist"]["C"], dtype=np.int64),
    )
    l_hist, r_hist = dummy.compute_split_histograms_pair(X_cm, grad, hess, parent_hist, left_idx, right_idx)
    assert np.max(np.abs(l_hist[0] - np.asarray(svec["smaller_child_hist"]["G"]))) < 1e-12
    assert np.max(np.abs(r_hist[0] - np.asarray(svec["subtracted_larger_child_hist"]["G"]))) < 1e-12
    assert np.max(np.abs(r_hist[1] - np.asarray(svec["subtracted_larger_child_hist"]["H"]))) < 1e-12
    assert np.array_equal(r_hist[2], np.asarray(svec["subtracted_larger_child_hist"]["C"]))
    ver = verify_subtraction_exactness(X_cm, grad, hess, parent_hist, left_idx, right_idx, tol=1e-12)
    assert ver["exact"] is True

    # 4. Trained 4-tree model predictions + cross-language parity
    tvec = golden["trained_model_predictions"]
    model = ColumnMajorHistGBDT.from_dict(tvec["model"])
    logits = model.predict_logits(tvec["inputs"])
    probs = model.predict_proba(tvec["inputs"])
    preds = model.predict(tvec["inputs"]).tolist()
    assert np.max(np.abs(logits - np.asarray(tvec["expected_logits"]))) < 1e-12
    assert np.max(np.abs(probs - np.asarray(tvec["expected_probs"]))) < 1e-12
    assert preds == tvec["expected_predictions"]

    parity = verify_hist_gbdt_parity(model, tvec["inputs"], max_bytes=MAX_HIST_EDGE_BYTES, tol=1e-9)
    assert parity["parity_ok"] is True


def test_column_major_hist_gbdt_subtraction_savings_and_cloud_scheduler_benchmark():
    rng = np.random.default_rng(777)
    n_train, n_test = 600, 300
    f_names = ["cpu_util", "mem_pressure", "queue_wait_ms", "retry_count", "cache_warm", "shard_skew"]

    def gen_cloud_batch(n: int):
        X = np.column_stack([
            rng.uniform(0.0, 1.0, size=n),
            rng.uniform(0.0, 1.0, size=n),
            rng.uniform(0.0, 120.0, size=n),
            rng.integers(0, 6, size=n).astype(np.float64),
            rng.integers(0, 2, size=n).astype(np.float64),
            rng.uniform(0.0, 2.5, size=n),
        ])
        signal = (
            3.5 * (X[:, 0] - 0.55)
            + 2.8 * (X[:, 1] - 0.50)
            + 0.04 * (X[:, 2] - 55.0)
            + 0.45 * (X[:, 3] - 2.0)
            - 1.6 * X[:, 4]
            + 0.9 * (X[:, 5] - 1.1)
        )
        y = (signal > 0.0).astype(int)
        return X, y

    X_tr, y_tr = gen_cloud_batch(n_train)
    X_te, y_te = gen_cloud_batch(n_test)

    model = ColumnMajorHistGBDT(
        loss="binary_logloss",
        n_estimators=40,
        max_depth=2,
        min_leaf=5,
        max_bins=64,
        learning_rate=0.35,
        l2_reg=1.0,
        feature_names=f_names,
    ).fit(X_tr, y_tr)

    # Column-major uint8 layout check
    assert model.X_col_major_ is not None
    assert model.X_col_major_.shape == (len(f_names), n_train)
    assert model.X_col_major_.dtype == np.uint8
    assert model.X_col_major_.flags["C_CONTIGUOUS"]

    # O(bins) sibling subtraction savings check
    assert model.stats_["subtraction_nodes"] > 0
    assert model.stats_["rows_saved_by_subtraction"] > 0
    assert model.stats_["rows_saved_by_subtraction"] >= model.stats_["rows_accumulated_after_root"]
    post_root_total = model.stats_["rows_saved_by_subtraction"] + model.stats_["rows_accumulated_after_root"]
    assert model.stats_["rows_saved_by_subtraction"] / post_root_total >= 0.50

    # Verify subtraction exactness on a concrete split
    grad_probe = rng.normal(0.0, 0.3, size=n_train)
    hess_probe = rng.uniform(0.1, 0.25, size=n_train)
    all_idx = np.arange(n_train, dtype=np.intp)
    p_hist = build_col_major_histograms(model.X_col_major_, grad_probe, hess_probe, all_idx, model.hist_width_)
    mask_l = model.X_col_major_[0] <= 20
    ver = model.verify_subtraction_exactness(
        model.X_col_major_,
        grad_probe,
        hess_probe,
        p_hist,
        all_idx[mask_l],
        all_idx[~mask_l],
        tol=1e-12,
    )
    assert ver["exact"] is True

    preds = model.predict(X_te)
    acc = float(np.mean(preds == y_te))
    assert acc >= 0.93, f"expected >= 93% held-out accuracy, got {acc:.4f}"

    # Verify <50KB C99/JS/Py edge parity on 25 held-out rows
    parity = verify_hist_gbdt_parity(model, X_te[:25], max_bytes=MAX_HIST_EDGE_BYTES)
    assert parity["parity_ok"] is True
    assert parity["c_bytes"] < MAX_HIST_EDGE_BYTES
    assert parity["js_bytes"] < MAX_HIST_EDGE_BYTES
    assert parity["py_bytes"] < MAX_HIST_EDGE_BYTES


def test_column_major_hist_gbdt_mse_and_multiclass_parity():
    rng = np.random.default_rng(909)
    X = rng.uniform(-2.0, 2.0, size=(120, 4))
    y_reg = 2.5 * X[:, 0] - 1.4 * X[:, 1] + 0.8 * (X[:, 2] > 0.0)
    reg_model = ColumnMajorHistGBDT(
        loss="mse",
        n_estimators=8,
        max_depth=3,
        min_leaf=4,
        max_bins=32,
        learning_rate=0.25,
        feature_names=["a", "b", "c", "d"],
    ).fit(X, y_reg)
    reg_preds = reg_model.predict(X[:15])
    assert np.mean((reg_preds - y_reg[:15]) ** 2) < 0.6
    assert verify_hist_gbdt_parity(reg_model, X[:12], max_bytes=MAX_HIST_EDGE_BYTES)["parity_ok"] is True

    y_cls = np.where(X[:, 0] + X[:, 1] > 0.8, "tier_fast", np.where(X[:, 2] > 0.0, "tier_balanced", "tier_safe"))
    mc_model = ColumnMajorHistGBDT(
        loss="multiclass_logloss",
        n_estimators=6,
        max_depth=3,
        min_leaf=4,
        max_bins=24,
        learning_rate=0.25,
        feature_names=["a", "b", "c", "d"],
    ).fit(X, y_cls)
    mc_probs = mc_model.predict_proba(X[:12])
    assert mc_probs.shape == (12, 3)
    assert np.allclose(np.sum(mc_probs, axis=1), 1.0, atol=1e-12)
    assert verify_hist_gbdt_parity(mc_model, X[:12], max_bytes=MAX_HIST_EDGE_BYTES)["parity_ok"] is True
    assert len(compile_hist_gbdt_edge(mc_model, target="c").encode("utf-8")) < MAX_HIST_EDGE_BYTES


def test_auditor_regression_edge_cases():
    # 1 & 5: Categorical != on NULL/None + C99 reserved keyword feature names + empty in []
    kw_rows = []
    for i in range(24):
        is_inc = i % 2 == 0
        kw_rows.append({
            "group_id": f"g_{i // 4}",
            "state": {
                "const": float(i),
                "default": 1.0 if is_inc else 0.0,
                "return": "asan" if is_inc else "noop",
            },
            "target": is_inc,
        })

    kw_gate = AsymmetricBinaryGateCascade(
        must_include_rules=[
            DeclarativeRule(
                name="non_noop_return",
                forbid_actions=["skip"],
                all_of=[{"field": "return", "op": "!=", "value": "noop"}],
            ),
            DeclarativeRule(
                name="empty_in_guard",
                forbid_actions=["skip"],
                all_of=[{"field": "const", "op": "in", "value": []}],
            ),
        ],
        n_estimators=5,
        max_depth=2,
        min_leaf=2,
    ).fit(kw_rows)

    # Ensure empty 'in' [] did not mark 'const' as categorical
    assert any(s["name"] == "const" for s in kw_gate.numeric_specs)
    assert all(s["name"] != "const" for s in kw_gate.categorical_specs)

    # NULL/None categorical field must evaluate != "noop" as False (matching Python/JS/C99)
    null_cat_case = {"const": 0.0, "default": 0.0, "return": None}
    assert kw_gate.decide(null_cat_case, regime="fast_internal")["tier_used"] == "binary_scorer"

    parity = verify_binary_gate_parity(
        kw_gate,
        [
            (null_cat_case, "fast_internal"),
            ({"const": 2.0, "default": 1.0, "return": "asan"}, "fast_internal"),
            ({"const": 3.0, "default": 0.0, "return": "noop"}, "high_assurance"),
        ],
    )
    assert parity["parity_ok"] is True

    # 2. Empty regimes={} rejected & C99 unknown regime fails closed
    with pytest.raises(ValueError, match="regimes must be non-empty"):
        AsymmetricBinaryGateCascade(regimes={})

    c_hdr = compile_binary_gate_edge(kw_gate, target="c")
    clang_bin = shutil.which("xcrun") or shutil.which("clang")
    assert clang_bin is not None
    with tempfile.TemporaryDirectory(prefix="unknown-regime-") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "kw_gate.h").write_text(c_hdr, encoding="utf-8")
        drv = tmp_dir / "drv.c"
        bin_p = tmp_dir / "drv"
        drv.write_text(
            '#include <stdio.h>\n#include "kw_gate.h"\n'
            "int main(void) {\n"
            '    BinaryGateState st = {0.0, 0.0, "noop"};\n'
            '    BinaryGateDecision d = binary_gate_decide(&st, "nonexistent_regime");\n'
            '    printf("%s|%s|%d\\n", d.action, d.tier_used, d.omission_blocked);\n'
            "    return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        cmd = (
            ["xcrun", "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(drv), "-lm", "-o", str(bin_p)]
            if Path(clang_bin).name == "xcrun"
            else [clang_bin, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(drv), "-lm", "-o", str(bin_p)]
        )
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        out = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True).stdout.strip()
        assert out == "flagged_review|unknown_regime_guard|1"

    # 3. calibrate_thresholds_for_for keeps skip_threshold=1.0 when pred_skip_count == 0
    all_inc_cal = [{"group_id": f"g_{i}", "state": {"const": 2.0, "default": 1.0, "return": "asan"}, "target": True} for i in range(10)]
    cal_res = kw_gate.calibrate_thresholds_for_for(all_inc_cal, max_false_omission_rate=0.02, regime="fast_internal")
    assert cal_res["predicted_skip_count"] == 0
    assert cal_res["skip_threshold"] == 1.0
    assert kw_gate.regimes["fast_internal"].skip_threshold == 1.0

    # 5b. ColumnMajorHistGBDT with C99 reserved keyword features & missingness-only split (1 unique finite + NaNs)
    X_miss = np.array(
        [[1.0, 0.0]] * 12 + [[float("nan"), 1.0]] * 12,
        dtype=np.float64,
    )
    y_miss = np.array([0] * 12 + [1] * 12, dtype=int)
    miss_model = ColumnMajorHistGBDT(
        loss="binary_logloss",
        n_estimators=4,
        max_depth=2,
        min_leaf=2,
        max_bins=8,
        learning_rate=0.4,
        allow_missing=True,
        feature_names=["const", "return"],
    ).fit(X_miss, y_miss)
    assert miss_model.bin_edges[0] == [1.0]
    assert np.array_equal(miss_model.predict(X_miss), y_miss)
    assert verify_hist_gbdt_parity(miss_model, [[1.0, 0.0], [float("nan"), 1.0]], max_bytes=MAX_HIST_EDGE_BYTES)["parity_ok"] is True
