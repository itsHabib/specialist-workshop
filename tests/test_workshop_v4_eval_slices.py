"""Tests for DoublyRobustCascadeEvaluator, ResidualFailureSliceMiner, and preflight --report-slices."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from workshop.off_policy import DoublyRobustCascadeEvaluator, _normalize_policy_probs
from workshop.preflight import CascadePreflightAuditor
from workshop.slice_finder import FailureSlice, ResidualFailureSliceMiner, format_table


def _build_anchored_shadow_dataset(seed: int = 17, n_groups: int = 40, per_group: int = 25) -> tuple[list[dict], float, float]:
    """Build an 85%-anchored shadow dataset where specialist beats incumbent by ~+0.22 true reward."""
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    true_inc_rewards: list[float] = []
    true_spec_rewards: list[float] = []

    for g in range(n_groups):
        gid = f"fam-{g}"
        for j in range(per_group):
            is_hard = bool(rng.random() < 0.25)
            load_factor = float(rng.uniform(0.70, 1.0) if is_hard else rng.uniform(0.0, 0.50))
            skew_score = float(rng.uniform(0.65, 1.0) if is_hard else rng.uniform(0.0, 0.35))

            mu_inc = -0.15 if is_hard else 0.92
            mu_spec = 0.60 if is_hard else 0.96
            true_inc_rewards.append(mu_inc)
            true_spec_rewards.append(mu_spec)

            is_control = bool(rng.random() < 0.10)
            arm = "no_suggestion_control" if is_control else "suggested_default"
            if is_control:
                p_inc = 0.50
                p_spec = 0.50
            else:
                # 85%+ status-quo anchoring: 96% keep on easy, 55% keep on hard -> ~85.7% keep overall
                p_inc = 0.55 if is_hard else 0.96
                p_spec = 1.0 - p_inc

            logged_action = "SPECIALIST_ROUTE" if rng.random() < p_spec else "INCUMBENT_ROUTE"
            logged_propensity = p_spec if logged_action == "SPECIALIST_ROUTE" else p_inc
            mean_r = mu_spec if logged_action == "SPECIALIST_ROUTE" else mu_inc
            reward = float(mean_r + rng.normal(0.0, 0.03))

            records.append(
                {
                    "case_id": f"case-{g}-{j}",
                    "group_id": gid,
                    "state": {
                        "load_factor": load_factor,
                        "skew_score": skew_score,
                        "regime": "congested" if is_hard else "nominal",
                    },
                    "candidates": ["INCUMBENT_ROUTE", "SPECIALIST_ROUTE"],
                    "logged_action": logged_action,
                    "logged_propensity": float(logged_propensity),
                    "reward": reward,
                    "arm": arm,
                    "incumbent_action": "INCUMBENT_ROUTE",
                    "operator_kept_action": logged_action,
                }
            )

    return records, float(np.mean(true_inc_rewards)), float(np.mean(true_spec_rewards))


def test_doubly_robust_debiasing_beats_naive_anchoring_bias():
    records, true_inc, true_spec = _build_anchored_shadow_dataset()
    assert true_spec - true_inc == pytest.approx(0.223, abs=0.02)

    evaluator = DoublyRobustCascadeEvaluator(
        min_propensity=1e-3,
        clip_max=25.0,
        n_bootstrap=600,
        seed=42,
        fit_reward_on_unanchored=True,
    )

    specialist_policy = lambda _st, _cands: "SPECIALIST_ROUTE"
    incumbent_policy = lambda _st, _cands: "INCUMBENT_ROUTE"

    # Naive raw agreement wrongly favors incumbent over specialist
    inc_raw = [r["reward"] for r in records if r["logged_action"] == "INCUMBENT_ROUTE"]
    spec_raw = [r["reward"] for r in records if r["logged_action"] == "SPECIALIST_ROUTE"]
    assert float(np.mean(inc_raw)) > float(np.mean(spec_raw))

    # Anchoring diagnostics confirm strong status-quo rubber-stamping
    anchoring = evaluator.measure_anchoring_bias(records, target_policy=specialist_policy)
    assert anchoring["control_arm_share"] == pytest.approx(0.10, abs=0.04)
    assert anchoring["incumbent_keep_rate_suggested"] >= 0.80
    assert anchoring["incumbent_keep_rate_unanchored"] == pytest.approx(0.50, abs=0.12)
    assert anchoring["anchoring_bias_delta"] >= 0.25
    assert anchoring["override_rescue_rate"] == pytest.approx(1.0)

    res = evaluator.evaluate_policy(
        records,
        target_policy=specialist_policy,
        incumbent_policy=incumbent_policy,
    )

    assert res["dr_estimate"] == pytest.approx(true_spec, abs=0.04)
    assert res["snips_estimate"] == pytest.approx(true_spec, abs=0.05)
    assert res["incumbent_dr_estimate"] == pytest.approx(true_inc, abs=0.04)
    assert res["dr_lift_vs_incumbent"] == pytest.approx(true_spec - true_inc, abs=0.05)

    ci_low, ci_high = res["dr_lift_ci_95"]
    assert ci_low > 0.0
    assert ci_low <= res["dr_lift_vs_incumbent"] <= ci_high
    assert res["ess"] > 10.0
    assert 0.0 < res["ess_fraction"] <= 1.0


def test_doubly_robust_double_protection_and_propensity_validation():
    rng = np.random.default_rng(123)
    records: list[dict] = []
    true_vals: list[float] = []

    for g in range(25):
        for j in range(16):
            x = float(rng.uniform(-1.0, 1.0))
            opt = "ACT_B" if x > 0.0 else "ACT_A"
            # Target policy picks ACT_B when x > 0 else ACT_A
            r_target = 1.0 + 0.5 * abs(x)
            true_vals.append(r_target)

            p_b = 0.80 if x > 0.0 else 0.25
            act = "ACT_B" if rng.random() < p_b else "ACT_A"
            p_log = p_b if act == "ACT_B" else (1.0 - p_b)
            # True reward surface: 1 + 0.5*|x| if optimal, else 0.1 + 0.2*x
            mu = (1.0 + 0.5 * abs(x)) if act == opt else (0.1 + 0.2 * x)
            records.append(
                {
                    "case_id": f"dp-{g}-{j}",
                    "group_id": f"grp-{g}",
                    "state": {"signal": x, "positive_reg": x > 0.0},
                    "candidates": ["ACT_A", "ACT_B"],
                    "logged_action": act,
                    "logged_propensity": p_log,
                    "reward": float(mu + rng.normal(0.0, 0.02)),
                    "arm": "no_suggestion_control",
                    "verified_objective": True,
                }
            )

    true_value = float(np.mean(true_vals))
    target_policy = lambda st, _cands: "ACT_B" if st["signal"] > 0.0 else "ACT_A"

    # (a) Exact propensities + misspecified constant Q -> DR remains unbiased
    ev_const_q = DoublyRobustCascadeEvaluator(reward_model_mode="constant", n_bootstrap=200, seed=7)
    res_a = ev_const_q.evaluate_policy(records, target_policy=target_policy)
    assert res_a["dr_estimate"] == pytest.approx(true_value, abs=0.05)

    res_bad_q = DoublyRobustCascadeEvaluator(n_bootstrap=200, seed=7).evaluate_policy(
        records,
        target_policy=target_policy,
        reward_estimator=lambda _st, _act: -5.0,
    )
    assert res_bad_q["dr_estimate"] == pytest.approx(true_value, abs=0.06)

    # (b) Noisy/misspecified propensities + accurate Q -> DR recovers true value while IPS drifts
    noisy_records = []
    for rec in records:
        copied = dict(rec)
        # Deliberately distort propensities heavily
        copied["logged_propensity"] = 0.15 if rec["logged_action"] == "ACT_B" else 0.85
        noisy_records.append(copied)

    ev_good_q = DoublyRobustCascadeEvaluator(clip_max=20.0, n_bootstrap=200, seed=7)
    res_b = ev_good_q.evaluate_policy(noisy_records, target_policy=target_policy)
    assert abs(res_b["dr_estimate"] - true_value) < 0.05
    assert abs(res_b["ips_estimate"] - true_value) > 0.25

    # (c) Clipping behavior & invalid propensity rejection
    ev_clip = DoublyRobustCascadeEvaluator(clip_max=2.0, n_bootstrap=50)
    res_clip = ev_clip.evaluate_policy(noisy_records, target_policy=target_policy)
    assert res_clip["clipped_fraction"] > 0.0

    for bad_prop in (0.0, -0.2, 1.05, float("nan")):
        bad = [dict(records[0], logged_propensity=bad_prop)]
        with pytest.raises(ValueError, match="logged_propensity"):
            ev_clip.evaluate_policy(bad, target_policy=target_policy)


def _build_slice_mining_dataset() -> list[dict]:
    """Construct records with 2 multi-group failure slices (one aliased) + 1 single-group noise spike."""
    rng = np.random.default_rng(99)
    records: list[dict] = []
    idx = 0

    # 1. Clean baseline across 8 groups (160 rows, ~2.5% error)
    # Include clean eu-west rows (with fanout <= 5) and clean fanout > 8 rows (in us-east/us-west)
    # so only the conjunction (region == 'eu-west' AND fanout > 8) isolates failure regime A.
    for g in range(8):
        for j in range(20):
            target = "HASH_LOCAL" if j % 2 == 0 else "BROADCAST_READ"
            predicted = target if (idx % 40 != 0) else ("BROADCAST_READ" if target == "HASH_LOCAL" else "HASH_LOCAL")
            region = "eu-west" if j % 4 == 0 else ("us-east" if j % 2 == 0 else "us-west")
            fanout = int(rng.integers(9, 14)) if (region != "eu-west" and j % 5 == 0) else int(rng.integers(1, 6))
            records.append(
                {
                    "case_id": f"base-{idx}",
                    "group_id": f"grp-{g}",
                    "job_id": f"job-base-{idx}",
                    "candidates": ["HASH_LOCAL", "BROADCAST_READ"],
                    "target": target,
                    "predicted": predicted,
                    "state": {
                        "region": region,
                        "fanout": fanout,
                        "payload_mb": float(rng.uniform(4.0, 24.0)),
                        "outlier_flag": False,
                    },
                    "candidate_features": {
                        "HASH_LOCAL": {"uncontended_share": 0.9, "skew_score": 1.0},
                        "BROADCAST_READ": {"uncontended_share": 0.2, "skew_score": 45.0},
                    },
                }
            )
            idx += 1

    # 2. Planted failure regime A (multi-group, aliased): region == 'eu-west' AND fanout > 8
    # Inside this slice, identical/near-identical state vectors map to conflicting targets (missing feature!)
    for g in range(4):
        for k in range(5):
            target = "HASH_LOCAL" if k % 2 == 0 else "BROADCAST_READ"
            predicted = "HASH_LOCAL"  # Wrong on half -> 40% error, plus explicit misses -> 90% error
            if k == 0:
                predicted = "BROADCAST_READ"
            records.append(
                {
                    "case_id": f"alias-{idx}",
                    "group_id": f"grp-{g}",
                    "job_id": f"job-alias-{idx}",
                    "candidates": ["HASH_LOCAL", "BROADCAST_READ"],
                    "target": target,
                    "predicted": predicted if k != 4 else target,
                    "state": {
                        "region": "eu-west",
                        "fanout": 10,
                        "payload_mb": 16.0,
                        "outlier_flag": False,
                    },
                    "candidate_features": {
                        "HASH_LOCAL": {"uncontended_share": 0.5, "skew_score": 20.0},
                        "BROADCAST_READ": {"uncontended_share": 0.5, "skew_score": 21.0},
                    },
                }
            )
            idx += 1

    # 3. Planted failure regime B (multi-group, clean feature separation): payload_mb > 64.0
    for g in range(4, 8):
        for k in range(5):
            records.append(
                {
                    "case_id": f"heavy-{idx}",
                    "group_id": f"grp-{g}",
                    "job_id": f"job-heavy-{idx}",
                    "candidates": ["HASH_LOCAL", "BROADCAST_READ"],
                    "target": "BROADCAST_READ",
                    "predicted": "HASH_LOCAL" if k < 4 else "BROADCAST_READ",
                    "state": {
                        "region": "us-east",
                        "fanout": 4,
                        "payload_mb": float(80.0 + k * 10.0),
                        "outlier_flag": False,
                    },
                    "candidate_features": {
                        "HASH_LOCAL": {"uncontended_share": 0.1, "skew_score": 80.0},
                        "BROADCAST_READ": {"uncontended_share": 0.9, "skew_score": 2.0},
                    },
                }
            )
            idx += 1

    # 4. 1-group outlier noise spike (groups_affected == 1): MUST be rejected by min_groups_affected=2
    for k in range(12):
        records.append(
            {
                "case_id": f"outlier-{idx}",
                "group_id": "grp-single-outlier",
                "job_id": f"job-outlier-{idx}",
                "candidates": ["HASH_LOCAL", "BROADCAST_READ"],
                "target": "BROADCAST_READ",
                "predicted": "HASH_LOCAL",
                "state": {
                    "region": "ap-south",
                    "fanout": 3,
                    "payload_mb": 12.0,
                    "outlier_flag": True,
                },
                "candidate_features": {
                    "HASH_LOCAL": {"uncontended_share": 0.2, "skew_score": 50.0},
                    "BROADCAST_READ": {"uncontended_share": 0.8, "skew_score": 5.0},
                },
            }
        )
        idx += 1

    return records


def test_residual_slice_miner_surfaces_true_slices_rejects_single_group_and_detects_aliasing():
    records = _build_slice_mining_dataset()
    miner = ResidualFailureSliceMiner(
        max_depth=3,
        min_support=5,
        min_groups_affected=2,
        min_error_lift=1.25,
    )
    slices = miner.mine(records, top_k=5)
    assert len(slices) >= 2

    # Ensure 1-group outlier slice is completely filtered out
    assert all(sl.groups_affected >= 2 for sl in slices)
    assert all("outlier_flag == True" not in sl.predicate for sl in slices)
    assert all("ap-south" not in sl.predicate for sl in slices)

    # Identify both planted regimes
    eu_slices = [sl for sl in slices if "eu-west" in sl.predicate]
    payload_slices = [sl for sl in slices if "payload_mb >" in sl.predicate]
    assert len(eu_slices) >= 1
    assert len(payload_slices) >= 1

    eu_slice = eu_slices[0]
    assert eu_slice.aliasing_warning is True
    assert eu_slice.target_entropy >= 0.50
    assert eu_slice.recommended_action == "extract_missing_feature"
    assert eu_slice.lift_vs_overall >= 2.0

    payload_slice = payload_slices[0]
    assert payload_slice.lift_vs_overall > 2.5
    assert payload_slice.aliasing_warning is False
    assert payload_slice.recommended_action == "expand_specialist_training_coverage"

    # Roundtrip serialization and table formatting
    rt = FailureSlice.from_dict(eu_slice.to_dict())
    assert rt == eu_slice
    table = format_table(slices)
    assert "extract_missing_feature" in table
    assert "expand_specialist_training_coverage" in table


def test_slice_miner_edge_cases_ties_unlabeled_and_zero_errors():
    miner = ResidualFailureSliceMiner(min_support=4, min_groups_affected=2, min_error_lift=1.25)

    # Empty and zero-error records must return [] cleanly without ZeroDivisionError
    assert miner.mine([]) == []
    assert format_table([])
    zero_err = [
        {
            "case_id": f"z-{i}",
            "group_id": f"g-{i % 3}",
            "target": "A",
            "predicted": "A",
            "state": {"x": float(i)},
        }
        for i in range(10)
    ]
    assert miner.mine(zero_err) == []

    # Verified multi-valid tie dominance triggers calibrate_conformal_multi_choice
    tie_records = []
    for i in range(30):
        in_tie_slice = i < 10
        tie_records.append(
            {
                "case_id": f"t-{i}",
                "group_id": f"g-{i % 4}",
                "candidates": ["A", "B"],
                "target": "A" if i % 2 == 0 else "B",
                "predicted": "B" if (in_tie_slice and i % 2 == 0) else ("A" if i % 2 == 0 else "B"),
                "verified_tie": in_tie_slice,
                "state": {"ambiguous_zone": in_tie_slice, "load": float(i)},
            }
        )
    tie_slices = miner.mine(tie_records, top_k=3)
    assert len(tie_slices) >= 1
    assert tie_slices[0].recommended_action == "calibrate_conformal_multi_choice"

    # Unlabeled raw candidate table triggers high-entropy failure mining
    raw_records = []
    for i in range(30):
        high_ent = i < 10
        raw_records.append(
            {
                "case_id": f"u-{i}",
                "group_id": f"g-{i % 4}",
                "candidates": ["A", "B"],
                "candidate_probs": {"A": 0.51, "B": 0.49} if high_ent else {"A": 0.97, "B": 0.03},
                "state": {"mode": "borderline" if high_ent else "clear", "depth": float((i % 5) + 1)},
            }
        )
    raw_slices = miner.mine(raw_records, top_k=3)
    assert len(raw_slices) >= 1
    assert any("borderline" in sl.predicate for sl in raw_slices)


def test_preflight_cli_report_slices_end_to_end(tmp_path):
    base_rows = _build_slice_mining_dataset()
    # Attach required preflight candidate_source metadata
    for r in base_rows:
        r["candidate_features"]["HASH_LOCAL"]["candidate_source"] = "strategy_proposer"
        r["candidate_features"]["BROADCAST_READ"]["candidate_source"] = "strategy_proposer"

    data_path = tmp_path / "eval_records.jsonl"
    data_path.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")

    # Python API delegation check
    auditor = CascadePreflightAuditor()
    slices = auditor.mine_failure_slices(base_rows, top_k=5)
    assert len(slices) >= 2

    # CLI --report-slices end-to-end check
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "workshop.preflight",
            str(data_path),
            "--report-slices",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PREFLIGHT PASS" in proc.stdout
    assert "RESIDUAL FAILURE & AMBIGUITY SLICES" in proc.stdout
    assert "extract_missing_feature" in proc.stdout
    assert "payload_mb >" in proc.stdout

    # CLI --report-slices --predictions <path> check (strip inline predicted first)
    unlabeled_rows = [{k: v for k, v in r.items() if k != "predicted"} for r in base_rows]
    unlabeled_path = tmp_path / "unlabeled_records.jsonl"
    unlabeled_path.write_text("\n".join(json.dumps(r) for r in unlabeled_rows) + "\n", encoding="utf-8")
    preds_path = tmp_path / "preds.json"
    preds_path.write_text(
        json.dumps([{"case_id": r["case_id"], "action": r["predicted"]} for r in base_rows]),
        encoding="utf-8",
    )
    proc_preds = subprocess.run(
        [
            sys.executable,
            "-m",
            "workshop.preflight",
            str(unlabeled_path),
            "--report-slices",
            "--predictions",
            str(preds_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_preds.returncode == 0, proc_preds.stderr
    assert "RESIDUAL FAILURE & AMBIGUITY SLICES" in proc_preds.stdout
    assert "extract_missing_feature" in proc_preds.stdout


def test_pass2_off_policy_edge_case_regressions():
    # 1. Abstained cascade dict carrying diagnostic probs must normalize to all-zero probabilities
    abstained_probs = _normalize_policy_probs(
        {"abstained": True, "probs": {"A": 0.85, "B": 0.15}},
        ["A", "B"],
    )
    assert abstained_probs == {"A": 0.0, "B": 0.0}

    # 2. Zero control arm rows -> incumbent_keep_rate_unanchored & anchoring_bias_delta are None
    evaluator = DoublyRobustCascadeEvaluator(n_bootstrap=50)
    no_ctrl = [
        {
            "case_id": f"nc-{i}",
            "group_id": f"g-{i % 2}",
            "state": {"x": float(i)},
            "candidates": ["INC", "SPEC"],
            "logged_action": "INC",
            "logged_propensity": 0.9,
            "reward": 0.5,
            "arm": "suggested_default",
            "incumbent_action": "INC",
            "operator_kept_action": "INC",
        }
        for i in range(4)
    ]
    bias = evaluator.measure_anchoring_bias(no_ctrl)
    assert bias["n_control"] == 0
    assert bias["incumbent_keep_rate_unanchored"] is None
    assert bias["anchoring_bias_delta"] is None

    # 3. Non-finite (NaN/inf) numeric state values must raise ValueError in _FoldRewardEncoder.fit
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_rows = [
            {
                "case_id": f"nf-{i}",
                "group_id": f"g-{i % 3}",
                "state": {"x": bad_val if i == 0 else float(i)},
                "candidates": ["A", "B"],
                "logged_action": "A" if i % 2 == 0 else "B",
                "logged_propensity": 0.5,
                "reward": 1.0,
            }
            for i in range(6)
        ]
        with pytest.raises(ValueError, match="non-finite"):
            evaluator.evaluate_policy(bad_rows, target_policy=lambda _s, _c: "A")


def test_pass2_slice_miner_missing_nan_unhashable_small_and_sanitized_cli(tmp_path):
    # 1. Partially missing (None), NaN floats, and unhashable nested lists/dicts in state
    records = []
    for i in range(24):
        in_slice = i < 8
        score_val = float("nan") if i == 12 else (95.0 if in_slice else (None if i % 3 == 0 else 10.0))
        records.append(
            {
                "case_id": f"m-{i}",
                "group_id": f"g-{i % 4}",
                "candidates": ["A", "B"],
                "target": "A" if i % 2 == 0 else "B",
                "predicted": "B" if in_slice else ("A" if i % 2 == 0 else "B"),
                "state": {
                    "latency_ms": score_val,
                    "tags": ["eu", "burst"] if in_slice else ["us", "steady"],
                    "meta": {"tier": 1, "flags": [1, 2]},
                },
            }
        )
    miner = ResidualFailureSliceMiner(max_depth=2, min_support=4, min_groups_affected=2, min_error_lift=1.25)
    slices = miner.mine(records, top_k=3)
    assert len(slices) >= 1
    assert any("latency_ms >" in sl.predicate for sl in slices)

    # 2. min_support=1 works on small lists (len < 4)
    tiny_miner = ResidualFailureSliceMiner(max_depth=2, min_support=1, min_groups_affected=1, min_error_lift=1.0)
    tiny_rows = [
        {"case_id": "t0", "group_id": "g0", "target": "A", "predicted": "B", "state": {"flag": True}},
        {"case_id": "t1", "group_id": "g1", "target": "A", "predicted": "A", "state": {"flag": False}},
        {"case_id": "t2", "group_id": "g1", "target": "A", "predicted": "A", "state": {"flag": False}},
    ]
    tiny_slices = tiny_miner.mine(tiny_rows, top_k=3)
    assert len(tiny_slices) >= 1
    assert tiny_slices[0].support == 1
    assert tiny_slices[0].slice_error_rate == 1.0
    assert tiny_slices[0].predicate == "flag == True"

    # 3. CLI --write-sanitized + --report-slices + positional --predictions keeps alignment
    base_rows = _build_slice_mining_dataset()
    for r in base_rows:
        r["candidate_features"]["HASH_LOCAL"]["candidate_source"] = "strategy_proposer"
        r["candidate_features"]["BROADCAST_READ"]["candidate_source"] = "strategy_proposer"
    # Duplicate one job_id so auto_remediate_records pools rows (len shrinks by 1)
    dup_row = dict(base_rows[0])
    dup_row["case_id"] = "dup-sub-row"
    unpooled = [dup_row] + [{k: v for k, v in r.items() if k != "predicted"} for r in base_rows]
    preds = [{"action": base_rows[0]["predicted"]}] + [{"action": r["predicted"]} for r in base_rows]

    in_path = tmp_path / "unpooled.jsonl"
    in_path.write_text("\n".join(json.dumps(r) for r in unpooled) + "\n", encoding="utf-8")
    preds_path = tmp_path / "pos_preds.json"
    preds_path.write_text(json.dumps(preds), encoding="utf-8")
    san_path = tmp_path / "sanitized.jsonl"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "workshop.preflight",
            str(in_path),
            "--write-sanitized",
            str(san_path),
            "--report-slices",
            "--predictions",
            str(preds_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "SANITIZED WRITTEN" in proc.stdout
    assert "PREFLIGHT PASS" in proc.stdout
    assert "RESIDUAL FAILURE & AMBIGUITY SLICES" in proc.stdout
    assert "extract_missing_feature" in proc.stdout
