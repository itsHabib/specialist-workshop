"""Rigorous test suite for Workshop 14.0 Post-Training Foundry, CLI, and foundry_gate skill."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

import workshop
from workshop.__main__ import main as workshop_cli_main
from workshop.lab_ui import verify_tactile_lab_html
from workshop.posttrain_foundry import (
    ALL_BOTTLENECK_REGIMES,
    DEFAULT_OPEN_BASE_MODEL,
    REGIME_CALIBRATION_DRIFT,
    REGIME_CAPABILITY_DEFICIT,
    REGIME_FRONTIER_READY,
    REGIME_SELECTION_GAP,
    REGIME_SLICE_BLINDSPOT,
    build_demo_foundry_spec,
    build_reference_posttrain_manifest,
    compile_foundry_workbench,
    diagnose_posttrain_bottleneck,
    find_disallowed_model_tokens,
    mine_counterfactual_curriculum,
    solve_zero_forgetting_replay_mix,
    validate_gpu_posttrain_manifest,
    verify_zero_group_leakage,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FOUNDRY_GATE_SCRIPT = REPO_ROOT / "skills" / "posttrain-specialist" / "scripts" / "foundry_gate.py"


# ---------------------------------------------------------------------------
# 1. Bottleneck Diagnosis (5 Regimes & Guardrails)
# ---------------------------------------------------------------------------


def test_diagnose_capability_deficit_with_solve_threshold_blocks_premature_rl():
    records = [
        {
            "case_id": f"c_{i}",
            "group_id": f"g_{i // 2}",
            "baseline_loss": 2.6,
            "candidate_losses": [2.5, 2.3, 1.9, 2.4] if i % 4 != 0 else [1.8, 0.8, 2.1, 2.4],
            "selected_index": 0,
            "slices": ["nominal_formation"],
        }
        for i in range(16)
    ]
    diag = diagnose_posttrain_bottleneck(records, k_values=(1, 2, 4), solve_threshold=1.0)
    assert diag.regime == REGIME_CAPABILITY_DEFICIT
    assert diag.oracle_pass_at_k_solve_rate == pytest.approx(0.25)
    assert "GRPO" in diag.blocked_actions
    assert "DPO" in diag.blocked_actions
    assert "DOMAIN_SFT" in diag.prescribed_stage
    as_dict = diag.to_dict()
    assert as_dict["regime"] == REGIME_CAPABILITY_DEFICIT


def test_diagnose_capability_deficit_without_solve_threshold():
    records = [
        {
            "group_id": f"g_{i}",
            "baseline_loss": 2.0,
            "candidate_losses": [1.95, 1.88, 1.85, 1.92],
            "selected_index": 0,
        }
        for i in range(12)
    ]
    diag = diagnose_posttrain_bottleneck(records, k_values=(1, 2, 4))
    assert diag.regime == REGIME_CAPABILITY_DEFICIT
    assert "GRPO" in diag.blocked_actions


def test_diagnose_selection_gap_when_pass_k_strong_but_top1_lags():
    records = [
        {
            "group_id": f"g_{i // 2}",
            "baseline_loss": 2.4,
            "candidate_losses": [2.1, 1.6, 0.35, 2.5],
            "selected_index": 0,
            "slices": ["nominal_formation"],
        }
        for i in range(16)
    ]
    diag = diagnose_posttrain_bottleneck(records, k_values=(1, 2, 4), solve_threshold=1.0)
    assert diag.regime == REGIME_SELECTION_GAP
    assert diag.oracle_pass_at_k_solve_rate == pytest.approx(1.0)
    assert diag.remaining_selection_gap > 1.5
    assert "VERIFIER" in diag.prescribed_stage


def test_diagnose_selection_gap_when_verifier_recovery_is_incomplete():
    records = [
        {
            "group_id": f"g_{i}",
            "baseline_loss": 2.5,
            "candidate_losses": [2.0, 1.25, 0.30, 2.4],
            "selected_index": 1,  # recovers some gap, but still far from 0.30 oracle
        }
        for i in range(12)
    ]
    diag = diagnose_posttrain_bottleneck(records, k_values=(1, 2, 4), solve_threshold=1.0)
    assert diag.regime == REGIME_SELECTION_GAP
    assert diag.verifier_recovery_ratio < 0.70


def test_diagnose_slice_blindspot_on_disguised_regime_shift():
    records = []
    for i in range(12):
        records.append(
            {
                "group_id": f"nom_{i}",
                "baseline_loss": 2.0,
                "candidate_losses": [0.42, 0.40, 1.2, 1.8],
                "selected_index": 1,
                "slices": ["nominal_formation"],
            }
        )
    for i in range(6):
        records.append(
            {
                "group_id": f"shift_{i}",
                "baseline_loss": 2.1,
                "candidate_losses": [0.78, 0.72, 1.5, 2.0],
                "selected_index": 1,
                "slices": ["disguised_regime_shift"],
            }
        )
    diag = diagnose_posttrain_bottleneck(
        records,
        k_values=(1, 2, 4),
        solve_threshold=1.0,
        hard_slice="disguised_regime_shift",
    )
    assert diag.regime == REGIME_SLICE_BLINDSPOT
    assert diag.hard_slice_degradation_ratio == pytest.approx(0.72 / 0.40)
    assert diag.hard_slice_degradation_ratio >= 1.25
    assert "REPLAY" in diag.prescribed_stage


def test_diagnose_calibration_drift_explicit_and_inferred_from_records():
    records = [
        {
            "group_id": f"g_{i}",
            "baseline_loss": 2.0,
            "candidate_losses": [0.48, 0.44, 1.1, 1.7],
            "selected_index": 1,
            "slices": ["nominal_formation", "disguised_regime_shift"],
            "in_conformal_set": (i < 7),  # 7/10 = 0.70 empirical coverage vs 0.90 target
        }
        for i in range(10)
    ]
    diag_explicit = diagnose_posttrain_bottleneck(
        records,
        k_values=(1, 2, 4),
        solve_threshold=1.0,
        hard_slice="disguised_regime_shift",
        empirical_coverage=0.82,
        target_coverage=0.90,
    )
    assert diag_explicit.regime == REGIME_CALIBRATION_DRIFT
    assert diag_explicit.calibration_gap == pytest.approx(0.08)

    diag_inferred = diagnose_posttrain_bottleneck(
        records,
        k_values=(1, 2, 4),
        solve_threshold=1.0,
        hard_slice="disguised_regime_shift",
        target_coverage=0.90,
    )
    assert diag_inferred.regime == REGIME_CALIBRATION_DRIFT
    assert diag_inferred.empirical_coverage == pytest.approx(0.70)
    assert diag_inferred.calibration_gap == pytest.approx(0.20)


def test_diagnose_frontier_ready_when_all_four_gates_pass():
    spec = build_demo_foundry_spec()
    diag = diagnose_posttrain_bottleneck(
        spec["rollout_records"],
        k_values=(1, 2, 4),
        solve_threshold=1.0,
        hard_slice="disguised_regime_shift",
        empirical_coverage=0.91,
        target_coverage=0.90,
    )
    assert diag.regime == REGIME_FRONTIER_READY
    assert diag.blocked_actions == ()
    assert diag.regime in ALL_BOTTLENECK_REGIMES


def test_diagnose_rejects_unknown_hard_slice_and_invalid_coverage():
    records = [{"group_id": "g0", "baseline_loss": 1.5, "candidate_losses": [0.4, 0.8]}]
    with pytest.raises(ValueError, match="hard_slice"):
        diagnose_posttrain_bottleneck(records, hard_slice="nonexistent_slice")
    with pytest.raises(ValueError, match="empirical_coverage"):
        diagnose_posttrain_bottleneck(records, empirical_coverage=1.2, target_coverage=0.9)
    with pytest.raises(ValueError, match="target_coverage"):
        diagnose_posttrain_bottleneck(records, empirical_coverage=0.9, target_coverage=1.0)


# ---------------------------------------------------------------------------
# 2. Zero Group Leakage Auditor
# ---------------------------------------------------------------------------


def test_verify_zero_group_leakage_passes_disjoint_cohorts_and_computes_ratios():
    audit = verify_zero_group_leakage(
        ["fam_0", "fam_1", "fam_2", "fam_3", "fam_4", "fam_5"],
        ["fam_6", "fam_7"],
        ["fam_8", "fam_9"],
    )
    assert audit.passed is True
    assert audit.leaking_group_ids == ()
    assert audit.total_unique_groups == 10
    assert audit.cardinality_ratios == {"train": 0.6, "val": 0.2, "holdout": 0.2}


def test_verify_zero_group_leakage_detects_all_three_pairwise_overlaps():
    audit = verify_zero_group_leakage(
        ["g_a", "g_b", "g_c"],
        ["g_b", "g_d"],
        ["g_c", "g_d", "g_e"],
    )
    assert audit.passed is False
    assert audit.train_val_overlap == ("g_b",)
    assert audit.train_holdout_overlap == ("g_c",)
    assert audit.val_holdout_overlap == ("g_d",)
    assert audit.leaking_group_ids == ("g_b", "g_c", "g_d")


def test_verify_zero_group_leakage_accepts_mappings_and_rejects_blank_or_bool_ids():
    clean = verify_zero_group_leakage(
        [{"group_id": "g1"}, {"group_id": "g2"}],
        [{"group_id": "g3"}],
        [{"group_id": "g4"}],
    )
    assert clean.passed is True

    bad = verify_zero_group_leakage([{"group_id": "  "}, {"group_id": True}], ["g3"], ["g4"])
    assert bad.passed is False
    assert any(v.startswith("BLANK_GROUP_ID:") for v in bad.violations)


def test_verify_zero_group_leakage_fails_on_empty_split():
    audit = verify_zero_group_leakage(["g1", "g2"], [], ["g3"])
    assert audit.passed is False
    assert audit.empty_splits == ("val",)
    assert "EMPTY_SPLIT_COHORT:val" in audit.violations


# ---------------------------------------------------------------------------
# 3. Counterfactual Curriculum Mining (SFT Anchors, Deceptive DPO, Quarantined GRPO)
# ---------------------------------------------------------------------------


def test_curriculum_sft_anchors_capture_oracle_discoveries_and_hard_slices():
    records = [
        # Oracle at idx 2 beats idx 0 -> oracle_in_k_discovery
        {"case_id": "c_disc", "group_id": "g1", "candidate_losses": [1.8, 1.3, 0.35, 2.2], "slices": ["nominal"]},
        # Already optimal at idx 0 on nominal with zero regret -> not an SFT repair anchor
        {"case_id": "c_easy", "group_id": "g2", "candidate_losses": [0.25, 0.90, 1.40, 2.10], "slices": ["nominal"]},
        # Hard slice state solved at idx 0 -> kept as hard_slice_anchor
        {"case_id": "c_hard", "group_id": "g3", "candidate_losses": [0.40, 1.10, 1.60, 2.00], "slices": ["disguised"]},
        # Unsolved even by oracle (> solve_threshold=1.0) -> excluded from SFT anchors
        {"case_id": "c_fail", "group_id": "g4", "candidate_losses": [2.8, 2.4, 1.9, 3.1], "slices": ["disguised"]},
    ]
    curr = mine_counterfactual_curriculum(
        records,
        hard_slices=("disguised",),
        min_margin=0.05,
        solve_threshold=1.0,
    )
    anchor_ids = {a["case_id"]: a for a in curr.sft_anchors}
    assert "c_disc" in anchor_ids
    assert anchor_ids["c_disc"]["chosen_idx"] == 2
    assert anchor_ids["c_disc"]["reason"] == "oracle_in_k_discovery"
    assert "c_hard" in anchor_ids
    assert "c_fail" not in anchor_ids


def test_curriculum_hard_negatives_pick_deceptive_top1_or_top2_never_trivial_tail():
    records = [
        # Case 1: chosen is idx 2 (0.30); idx 0 (1.50) is Top-1 deceptive miss; idx 3 (9.90) is trivial tail garbage
        {"case_id": "deceptive_top1", "group_id": "g1", "candidate_losses": [1.50, 1.20, 0.30, 9.90]},
        # Case 2: chosen is idx 0 (0.30); idx 1 (0.95) is Top-2 deceptive miss; idx 3 (8.80) is trivial tail garbage
        {"case_id": "deceptive_top2", "group_id": "g2", "candidate_losses": [0.30, 0.95, 4.20, 8.80]},
        # Case 3: chosen is idx 0 (0.30); idx 1 (0.32) is a valid near-tie (< 0.05 margin); idx 2 & 3 are tail garbage!
        # Must NOT penalize idx 1 tie and must NOT fall back to trivial random tail idx 2/3!
        {"case_id": "multi_valid_tie", "group_id": "g3", "candidate_losses": [0.30, 0.32, 5.50, 7.20]},
    ]
    curr = mine_counterfactual_curriculum(records, min_margin=0.05)
    by_id = {p["case_id"]: p for p in curr.hard_negative_pairs}
    assert set(by_id.keys()) == {"deceptive_top1", "deceptive_top2"}
    assert by_id["deceptive_top1"]["chosen_idx"] == 2
    assert by_id["deceptive_top1"]["rejected_idx"] == 0
    assert by_id["deceptive_top2"]["chosen_idx"] == 0
    assert by_id["deceptive_top2"]["rejected_idx"] == 1
    assert curr.skipped_trivial_or_tied_pairs == 1


def test_curriculum_grpo_quarantines_zero_variance_and_singleton_groups():
    records = [
        {"case_id": "flat_tie", "group_id": "g1", "candidate_losses": [1.25, 1.25, 1.25, 1.25]},
        {"case_id": "micro_noise", "group_id": "g2", "candidate_losses": [0.8, 0.8 + 1e-8, 0.8 - 1e-8, 0.8]},
        {"case_id": "singleton", "group_id": "g3", "candidate_losses": [0.5]},
        {"case_id": "healthy", "group_id": "g4", "candidate_losses": [0.4, 0.9, 1.4, 2.1]},
    ]
    curr = mine_counterfactual_curriculum(records)
    assert len(curr.grpo_advantage_groups) == 1
    active = curr.grpo_advantage_groups[0]
    assert active["case_id"] == "healthy"
    advs = active["advantages"]
    assert all(math.isfinite(a) for a in advs)
    assert sum(advs) == pytest.approx(0.0, abs=1e-4)
    assert advs[0] > advs[1] > advs[2] > advs[3]

    q_reasons = {q["case_id"]: q["quarantine_reason"] for q in curr.quarantined_grpo_groups}
    assert q_reasons["flat_tie"] == "zero_variance_degenerate_group"
    assert q_reasons["micro_noise"] == "zero_variance_degenerate_group"
    assert q_reasons["singleton"] == "singleton_rollout_no_contrast"


def test_curriculum_preserves_candidate_payloads_state_and_explicit_rewards():
    records = [
        {
            "case_id": "c0",
            "group_id": "g0",
            "state": {"homography_xy": [[10.0, 20.0], [14.0, 22.0]]},
            "candidate_losses": [1.4, 0.25],
            "candidate_rewards": [-1.4, -0.25],
            "candidates": [{"regime": "wrong_cover"}, {"regime": "split_blitz"}],
        }
    ]
    curr = mine_counterfactual_curriculum(records, min_margin=0.05)
    assert curr.sft_anchors[0]["chosen_candidate"] == {"regime": "split_blitz"}
    assert curr.hard_negative_pairs[0]["chosen_candidate"] == {"regime": "split_blitz"}
    assert curr.hard_negative_pairs[0]["rejected_candidate"] == {"regime": "wrong_cover"}
    assert curr.grpo_advantage_groups[0]["state"]["homography_xy"][0] == [10.0, 20.0]


def test_curriculum_validates_bad_inputs():
    with pytest.raises(ValueError, match="non-empty"):
        mine_counterfactual_curriculum([])
    with pytest.raises(ValueError, match="top_hard_fraction"):
        mine_counterfactual_curriculum([{"candidate_losses": [0.5, 1.0]}], top_hard_fraction=0.0)
    with pytest.raises(ValueError, match="min_margin"):
        mine_counterfactual_curriculum([{"candidate_losses": [0.5, 1.0]}], min_margin=-0.1)
    with pytest.raises(ValueError, match="candidates length"):
        mine_counterfactual_curriculum([{"candidate_losses": [0.5, 1.0], "candidates": [{"a": 1}]}])


# ---------------------------------------------------------------------------
# 4. Zero-Forgetting Replay Mix & Single-Snapshot Modality Dropout
# ---------------------------------------------------------------------------


def test_replay_mix_weights_sum_to_one_and_preserve_modality_dropout():
    before = [{"case_id": f"c_{i}", "selected_loss": 0.6 if i < 8 else 1.8} for i in range(10)]
    after = [{"case_id": f"c_{i}", "selected_loss": 0.55 if i < 9 else 1.5} for i in range(10)]
    plan = solve_zero_forgetting_replay_mix(
        before,
        after,
        retention_floor=0.98,
        modality_dropout_p=0.50,
        solve_threshold=1.0,
    )
    w = plan.sampling_weights
    assert set(w.keys()) == {"clean_replay_weight", "hard_slice_weight", "counterfactual_pair_weight"}
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(0.10 <= val <= 0.70 for val in w.values())
    assert plan.modality_dropout_p == pytest.approx(0.50)
    assert "temporal_velocity" in plan.dropped_modalities
    assert plan.retention_gate_passed is True
    assert plan.forgotten_rate == pytest.approx(0.0)


def test_replay_mix_increases_clean_replay_monotonically_under_forgetting():
    before = [{"case_id": f"c_{i}", "selected_loss": 0.5} for i in range(20)]
    after_no_forget = [{"case_id": f"c_{i}", "selected_loss": 0.48} for i in range(20)]
    after_mild_forget = [{"case_id": f"c_{i}", "selected_loss": 1.6 if i < 1 else 0.48} for i in range(20)]
    after_heavy_forget = [{"case_id": f"c_{i}", "selected_loss": 1.6 if i < 5 else 0.48} for i in range(20)]

    p0 = solve_zero_forgetting_replay_mix(before, after_no_forget, retention_floor=0.98)
    p1 = solve_zero_forgetting_replay_mix(before, after_mild_forget, retention_floor=0.98)
    p2 = solve_zero_forgetting_replay_mix(before, after_heavy_forget, retention_floor=0.98)

    assert p0.clean_replay_weight < p1.clean_replay_weight < p2.clean_replay_weight
    assert p2.retention_gate_passed is False
    assert len(p2.forgotten_case_ids) == 5


def test_replay_mix_pairs_by_case_id_out_of_order_and_rejects_mismatch():
    before = [{"case_id": "a", "loss": 0.4}, {"case_id": "b", "loss": 1.5}]
    after_reversed = [{"case_id": "b", "loss": 0.6}, {"case_id": "a", "loss": 0.45}]
    plan = solve_zero_forgetting_replay_mix(before, after_reversed, solve_threshold=1.0)
    assert plan.newly_solved_case_ids == ("b",)
    assert plan.forgotten_case_ids == ()

    with pytest.raises(ValueError, match="mismatch"):
        solve_zero_forgetting_replay_mix(before, [{"case_id": "a", "loss": 0.4}, {"case_id": "other", "loss": 0.5}])


def test_replay_mix_supports_boolean_solved_and_validates_bounds():
    before = [{"solved": True}, {"solved": False}, {"solved": True}]
    after = [{"solved": True}, {"solved": True}, {"solved": True}]
    plan = solve_zero_forgetting_replay_mix(before, after)
    assert plan.newly_solved_rate == pytest.approx(1.0 / 3.0)
    assert plan.retention_gate_passed is True

    with pytest.raises(ValueError, match="retention_floor"):
        solve_zero_forgetting_replay_mix(before, after, retention_floor=0.30)
    with pytest.raises(ValueError, match="modality_dropout_p"):
        solve_zero_forgetting_replay_mix(before, after, modality_dropout_p=1.0)


# ---------------------------------------------------------------------------
# 5. GPU Post-Training Manifest Builder & Validator
# ---------------------------------------------------------------------------


def test_reference_manifest_defaults_to_ibm_granite_and_passes_audit():
    manifest = build_reference_posttrain_manifest(
        train_groups=["f1", "f2", "f3"],
        val_groups=["f4"],
        holdout_groups=["f5"],
    )
    assert manifest["base_model"] == "ibm-granite/granite-4.2-3b"
    assert DEFAULT_OPEN_BASE_MODEL == "ibm-granite/granite-4.2-3b"
    audit = validate_gpu_posttrain_manifest(manifest)
    assert audit.valid is True
    assert audit.violations == ()
    assert audit.sealed_holdout_locked is True
    assert audit.group_split_audit is not None and audit.group_split_audit.passed is True


def test_manifest_rejects_missing_or_trivial_group_key_and_inline_split_leakage():
    m_trivial = build_reference_posttrain_manifest(group_key="row_id")
    a_trivial = validate_gpu_posttrain_manifest(m_trivial)
    assert a_trivial.valid is False
    assert "MISSING_OR_TRIVIAL_GROUP_KEY" in a_trivial.violations

    m_leak = build_reference_posttrain_manifest(
        train_groups=["fam_1", "fam_2"],
        val_groups=["fam_2"],
        holdout_groups=["fam_3"],
    )
    a_leak = validate_gpu_posttrain_manifest(m_leak)
    assert a_leak.valid is False
    assert "GROUP_SPLIT_LEAKAGE" in a_leak.violations


def test_manifest_rejects_low_replay_on_multistage_specialization():
    m_low_replay = build_reference_posttrain_manifest(
        replay_mix={
            "clean_replay_weight": 0.04,
            "hard_slice_weight": 0.56,
            "counterfactual_pair_weight": 0.40,
        }
    )
    audit = validate_gpu_posttrain_manifest(m_low_replay)
    assert audit.valid is False
    assert any(v.startswith("INSUFFICIENT_REPLAY_WEIGHT") for v in audit.violations)


def test_manifest_rejects_unlocked_holdout_unsafe_grpo_bad_alpha_and_zero_snapshot_dropout():
    manifest = build_reference_posttrain_manifest(modality_dropout_p=0.0, conformal_alpha=0.75)
    manifest["sealed_holdout_locked"] = False
    manifest["stages"][2]["quarantine_zero_variance_groups"] = False
    audit = validate_gpu_posttrain_manifest(manifest)
    assert audit.valid is False
    assert "UNLOCKED_SEALED_HOLDOUT" in audit.violations
    assert any(v.startswith("UNSAFE_GRPO_ZERO_VARIANCE") for v in audit.violations)
    assert "INVALID_CONFORMAL_ALPHA" in audit.violations
    assert "ZERO_MODALITY_DROPOUT_FOR_SNAPSHOT_INFERENCE" in audit.violations


def test_manifest_rejects_unapproved_and_disallowed_base_models():
    m_unapproved = build_reference_posttrain_manifest(base_model="unknown-org/custom-7b")
    a_unapproved = validate_gpu_posttrain_manifest(m_unapproved)
    assert a_unapproved.valid is False
    assert any(v.startswith("UNAPPROVED_BASE_MODEL_NAMESPACE") for v in a_unapproved.violations)

    # Synthetic blocked stem digest verifies hard-blocking even with allow_local_checkpoint=True
    synthetic_tok = " disallowedvendorfamily "
    synthetic_sha16 = hashlib.sha256(b"disallowedvendorfamily").hexdigest()[:16]
    assert find_disallowed_model_tokens(synthetic_tok, extra_blocked_sha16=(synthetic_sha16,)) == (
        "disallowedvendorfamily",
    )
    m_blocked = build_reference_posttrain_manifest(base_model="local/disallowedvendorfamily2-7b")
    m_blocked["allow_local_checkpoint"] = True
    a_blocked = validate_gpu_posttrain_manifest(
        m_blocked,
        extra_blocked_model_sha16=(synthetic_sha16,),
    )
    assert a_blocked.valid is False
    assert "DISALLOWED_BASE_MODEL_FAMILY" in a_blocked.violations


# ---------------------------------------------------------------------------
# 6. End-to-End Foundry Workbench, Tactile HTML, CLI & foundry_gate.py
# ---------------------------------------------------------------------------


def test_compile_foundry_workbench_emits_all_four_verified_artifacts(tmp_path: Path):
    spec = build_demo_foundry_spec()
    out_dir = tmp_path / "workbench"
    bundle = compile_foundry_workbench(spec, out_dir)

    assert bundle["manifest_valid"] is True
    assert bundle["base_model"] == "ibm-granite/granite-4.2-3b"
    assert bundle["lab_verification"]["passed"] is True

    for key in ("diagnosis_json", "curriculum_summary_json", "manifest_json", "lab_html"):
        assert Path(bundle["artifacts"][key]).is_file()

    html_text = Path(bundle["artifacts"]["lab_html"]).read_text(encoding="utf-8")
    assert "#FAF8F4" in html_text
    verdict = verify_tactile_lab_html(html_text)
    assert verdict["passed"] is True


def test_compile_foundry_workbench_refuses_leaking_splits_or_invalid_manifest(tmp_path: Path):
    bad_split_spec = build_demo_foundry_spec()
    bad_split_spec["split_groups"]["holdout"] = [bad_split_spec["split_groups"]["train"][0]]
    with pytest.raises(ValueError, match="leakage"):
        compile_foundry_workbench(bad_split_spec, tmp_path / "leak_out")

    bad_man_spec = build_demo_foundry_spec()
    bad_man = build_reference_posttrain_manifest()
    bad_man["sealed_holdout_locked"] = False
    bad_man_spec["manifest"] = bad_man
    with pytest.raises(ValueError, match="UNLOCKED_SEALED_HOLDOUT"):
        compile_foundry_workbench(bad_man_spec, tmp_path / "unlocked_out")


def test_cli_posttrain_diagnose_and_curriculum_end_to_end(tmp_path: Path):
    spec = build_demo_foundry_spec()
    rollouts_path = tmp_path / "rollouts.jsonl"
    rollouts_path.write_text(
        "\n".join(json.dumps(r) for r in spec["rollout_records"]) + "\n",
        encoding="utf-8",
    )
    diag_out = tmp_path / "diag.json"
    rc_diag = workshop_cli_main(
        [
            "posttrain",
            "diagnose",
            str(rollouts_path),
            "--k-values",
            "1,2,4",
            "--solve-threshold",
            "1.0",
            "--hard-slice",
            "disguised_regime_shift",
            "--empirical-coverage",
            "0.91",
            "--target-coverage",
            "0.90",
            "--out",
            str(diag_out),
        ]
    )
    assert rc_diag == 0
    diag_body = json.loads(diag_out.read_text(encoding="utf-8"))
    assert diag_body["regime"] == REGIME_FRONTIER_READY

    curr_dir = tmp_path / "curr"
    rc_curr = workshop_cli_main(
        [
            "posttrain",
            "curriculum",
            str(rollouts_path),
            "--hard-slice",
            "disguised_regime_shift",
            "--min-margin",
            "0.05",
            "--out-dir",
            str(curr_dir),
        ]
    )
    assert rc_curr == 0
    for fname in (
        "sft_anchors.jsonl",
        "hard_negative_pairs.jsonl",
        "grpo_advantage_groups.jsonl",
        "quarantined_grpo_groups.jsonl",
        "curriculum_summary.json",
    ):
        assert (curr_dir / fname).is_file()


def test_cli_posttrain_replay_mix_manifest_and_demo(tmp_path: Path):
    spec = build_demo_foundry_spec()
    before_p = tmp_path / "before.jsonl"
    after_p = tmp_path / "after.jsonl"
    before_p.write_text("\n".join(json.dumps(r) for r in spec["before_records"]) + "\n", encoding="utf-8")
    after_p.write_text("\n".join(json.dumps(r) for r in spec["after_probe_records"]) + "\n", encoding="utf-8")

    mix_out = tmp_path / "mix.json"
    rc_mix = workshop_cli_main(
        [
            "posttrain",
            "replay-mix",
            str(before_p),
            str(after_p),
            "--retention-floor",
            "0.98",
            "--modality-dropout-p",
            "0.50",
            "--out",
            str(mix_out),
        ]
    )
    assert rc_mix == 0
    mix_body = json.loads(mix_out.read_text(encoding="utf-8"))
    assert sum(mix_body["sampling_weights"].values()) == pytest.approx(1.0)

    man_out = tmp_path / "manifest.json"
    rc_man = workshop_cli_main(["posttrain", "manifest", "--out", str(man_out)])
    assert rc_man == 0
    assert workshop_cli_main(["posttrain", "manifest", "--validate", str(man_out)]) == 0

    broken_man = json.loads(man_out.read_text(encoding="utf-8"))
    broken_man["sealed_holdout_locked"] = False
    broken_p = tmp_path / "broken_manifest.json"
    broken_p.write_text(json.dumps(broken_man), encoding="utf-8")
    assert workshop_cli_main(["posttrain", "manifest", "--validate", str(broken_p)]) == 2

    demo_dir = tmp_path / "demo_wb"
    assert workshop_cli_main(["posttrain", "demo", "--out-dir", str(demo_dir)]) == 0
    assert workshop_cli_main(["lab-ui", "verify", "--input", str(demo_dir / "lab.html")]) == 0


def test_foundry_gate_script_demo_and_clean_pass(tmp_path: Path):
    proc_demo = subprocess.run(
        [sys.executable, str(FOUNDRY_GATE_SCRIPT), "--demo"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_demo.returncode == 0, proc_demo.stderr
    demo_json = json.loads(proc_demo.stdout)
    assert demo_json["clean_demo_passed"] is True
    assert demo_json["trap_demo_blocked"] is True

    spec = build_demo_foundry_spec()
    rollouts_p = tmp_path / "rollouts.jsonl"
    rollouts_p.write_text("\n".join(json.dumps(r) for r in spec["rollout_records"]) + "\n", encoding="utf-8")
    man_p = tmp_path / "manifest.json"
    man_p.write_text(
        json.dumps(
            build_reference_posttrain_manifest(
                train_groups=spec["split_groups"]["train"],
                val_groups=spec["split_groups"]["val"],
                holdout_groups=spec["split_groups"]["holdout"],
            )
        ),
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [
            sys.executable,
            str(FOUNDRY_GATE_SCRIPT),
            "--rollouts",
            str(rollouts_p),
            "--manifest",
            str(man_p),
            "--planned-stage",
            "deploy",
            "--k-values",
            "1,2,4",
            "--solve-threshold",
            "1.0",
            "--hard-slice",
            "disguised_regime_shift",
            "--empirical-coverage",
            "0.91",
            "--target-coverage",
            "0.90",
            "--require-calibrated",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert json.loads(proc_ok.stdout)["passed"] is True


def test_foundry_gate_script_exits_nonzero_on_zero_support_rl_attempt(tmp_path: Path):
    rollouts_p = tmp_path / "zero_support.jsonl"
    rollouts_p.write_text(
        "\n".join(
            json.dumps({"group_id": f"g_{i}", "baseline_loss": 2.5, "candidate_losses": [2.4, 2.2, 2.1, 2.6]})
            for i in range(8)
        )
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(FOUNDRY_GATE_SCRIPT),
            "--rollouts",
            str(rollouts_p),
            "--planned-stage",
            "grpo",
            "--k-values",
            "1,2,4",
            "--solve-threshold",
            "1.0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    body = json.loads(proc.stdout)
    assert body["passed"] is False
    assert "ZERO_SUPPORT_RL_ATTEMPT_BLOCKED" in body["violations"]


def test_foundry_gate_script_exits_nonzero_on_leakage_forgetting_and_calibration_drift(tmp_path: Path):
    # 1. Group split leakage
    tr_p = tmp_path / "tr.jsonl"
    va_p = tmp_path / "va.jsonl"
    ho_p = tmp_path / "ho.jsonl"
    tr_p.write_text('{"group_id":"shared_fam"}\n{"group_id":"fam_1"}\n', encoding="utf-8")
    va_p.write_text('{"group_id":"fam_2"}\n', encoding="utf-8")
    ho_p.write_text('{"group_id":"shared_fam"}\n', encoding="utf-8")
    p_leak = subprocess.run(
        [
            sys.executable,
            str(FOUNDRY_GATE_SCRIPT),
            "--train-groups",
            str(tr_p),
            "--val-groups",
            str(va_p),
            "--holdout-groups",
            str(ho_p),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_leak.returncode == 2
    assert "GROUP_SPLIT_LEAKAGE" in json.loads(p_leak.stdout)["violations"]

    # 2. Catastrophic forgetting risk
    bef_p = tmp_path / "bef.jsonl"
    aft_p = tmp_path / "aft.jsonl"
    bef_p.write_text("\n".join(json.dumps({"case_id": f"c{i}", "loss": 0.4}) for i in range(10)) + "\n", encoding="utf-8")
    aft_p.write_text(
        "\n".join(json.dumps({"case_id": f"c{i}", "loss": 1.8 if i < 3 else 0.4}) for i in range(10)) + "\n",
        encoding="utf-8",
    )
    p_forget = subprocess.run(
        [
            sys.executable,
            str(FOUNDRY_GATE_SCRIPT),
            "--before",
            str(bef_p),
            "--after",
            str(aft_p),
            "--retention-floor",
            "0.98",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_forget.returncode == 2
    assert any(v.startswith("CATASTROPHIC_FORGETTING_RISK") for v in json.loads(p_forget.stdout)["violations"])

    # 3. Uncalibrated intervals on deploy
    spec = build_demo_foundry_spec()
    rol_p = tmp_path / "rol.jsonl"
    rol_p.write_text("\n".join(json.dumps(r) for r in spec["rollout_records"]) + "\n", encoding="utf-8")
    p_cal = subprocess.run(
        [
            sys.executable,
            str(FOUNDRY_GATE_SCRIPT),
            "--rollouts",
            str(rol_p),
            "--planned-stage",
            "deploy",
            "--k-values",
            "1,2,4",
            "--solve-threshold",
            "1.0",
            "--empirical-coverage",
            "0.78",
            "--target-coverage",
            "0.90",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_cal.returncode == 2
    assert "UNCALIBRATED_INTERVAL_DRIFT" in json.loads(p_cal.stdout)["violations"]


def test_lazy_exports_in_workshop_root_package():
    expected_symbols = (
        "DEFAULT_OPEN_BASE_MODEL",
        "BottleneckDiagnosis",
        "CounterfactualCurriculum",
        "GroupSplitAudit",
        "ManifestAudit",
        "ReplayMixPlan",
        "diagnose_posttrain_bottleneck",
        "verify_zero_group_leakage",
        "mine_counterfactual_curriculum",
        "solve_zero_forgetting_replay_mix",
        "validate_gpu_posttrain_manifest",
        "build_reference_posttrain_manifest",
        "compile_foundry_workbench",
    )
    for sym in expected_symbols:
        assert sym in workshop.__all__
        assert getattr(workshop, sym) is not None
