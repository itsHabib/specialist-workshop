"""Tests for domain-neutral post-training X-Ray diagnostics and Tactile Lab UI compiler."""

from __future__ import annotations

import json
from pathlib import Path

from workshop.__main__ import main as workshop_cli_main
from workshop.lab_ui import (
    build_demo_lab_spec,
    compile_tactile_lab,
    export_tactile_lab,
    validate_lab_spec,
    verify_tactile_lab_html,
)
from workshop.posttrain_xray import (
    audit_capability_vs_selection,
    compute_retention_matrix,
    fit_scaling_frontier,
)


def test_capability_vs_selection_identifies_reranker_opportunity_and_verified_win():
    # Case A: Pass@4 is tiny (0.4), but top-1 / selected picks wrong candidate (2.5) -> reranker opportunity
    records_rerank = [
        {
            "group_id": f"grp_{i // 2}",
            "baseline_loss": 2.4,
            "candidate_losses": [2.5, 1.9, 0.4, 2.8],
            "selected_index": 0,
            "slices": ["nominal" if i % 2 == 0 else "shifted"],
        }
        for i in range(16)
    ]
    rep = audit_capability_vs_selection(records_rerank, k_values=(1, 2, 4), solve_threshold=1.0)
    assert rep.prescription == "SELECTION_RERANKER_OPPORTUNITY"
    assert rep.pass_at_k_loss[4] == 0.4
    assert rep.selection_gap > 2.0

    # Case B: Verifier picks the winning candidate (0.45 vs baseline 2.4) across all slices -> VERIFIED_WIN
    records_win = [
        {
            "group_id": f"grp_{i // 2}",
            "baseline_loss": 2.4,
            "candidate_losses": [2.2, 0.45, 1.8, 2.6],
            "selected_index": 1,
            "slices": ["nominal", "shifted"],
        }
        for i in range(20)
    ]
    rep_win = audit_capability_vs_selection(
        records_win,
        k_values=(1, 2, 4),
        solve_threshold=1.0,
        shifted_slice="shifted",
    )
    assert rep_win.prescription == "VERIFIED_WIN"
    assert rep_win.gain_over_baseline_ci95[0] > 1.5
    assert rep_win.verifier_recovery_ratio > 0.95


def test_capability_vs_selection_flags_shortcut_collapse_on_shifted_slice():
    records = []
    for i in range(12):
        records.append({
            "group_id": f"nom_{i}",
            "baseline_loss": 2.5,
            "candidate_losses": [0.6, 1.2, 1.8, 2.0],
            "selected_index": 0,
            "slices": ["nominal"],
        })
    for i in range(8):
        records.append({
            "group_id": f"shf_{i}",
            "baseline_loss": 2.0,
            "candidate_losses": [2.6, 0.7, 2.4, 2.9],
            "selected_index": 0,
            "slices": ["shifted"],
        })
    rep = audit_capability_vs_selection(records, k_values=(1, 2, 4), shifted_slice="shifted")
    assert rep.prescription == "SHORTCUT_TRANSFER_COLLAPSE"
    assert rep.slice_summaries["shifted"]["gain_over_baseline"] < 0


def test_retention_matrix_catches_forgetting_and_oscillation():
    cases = [
        {"case_id": "c1", "losses": {"base": 0.8, "sft": 0.7, "post": 0.6}},  # retained
        {"case_id": "c2", "losses": {"base": 2.5, "sft": 0.9, "post": 0.7}},  # newly_solved
        {"case_id": "c3", "losses": {"base": 2.4, "sft": 2.1, "post": 0.8}},  # newly_solved
        {"case_id": "c4", "losses": {"base": 0.9, "sft": 1.8, "post": 0.7}},  # retained end-to-end, oscillated!
        {"case_id": "c5", "losses": {"base": 0.8, "sft": 0.9, "post": 1.9}},  # forgotten
    ]
    mat = compute_retention_matrix(("base", "sft", "post"), cases, solve_threshold=1.0, max_forgetting_rate=0.40)
    assert mat.end_to_end["retained"] == 2
    assert mat.end_to_end["newly_solved"] == 2
    assert mat.end_to_end["forgotten"] == 1
    assert mat.forgotten_case_ids == ("c5",)
    assert mat.oscillating_count == 1
    assert mat.gate_passed is True

    strict = compute_retention_matrix(("base", "sft", "post"), cases, solve_threshold=1.0, max_forgetting_rate=0.05)
    assert strict.gate_passed is False


def test_scaling_frontier_distinguishes_active_slope_from_saturation():
    active_rungs = [
        {"scale": 4, "loss": 3.40, "shifted_loss": 3.80},
        {"scale": 16, "loss": 2.35, "shifted_loss": 2.60},
        {"scale": 64, "loss": 1.65, "shifted_loss": 1.85},
        {"scale": 128, "loss": 1.44, "shifted_loss": 1.60},
    ]
    rep = fit_scaling_frontier(active_rungs)
    assert rep.regime == "ACTIVE_SCALING"
    assert rep.forecast_2x < rep.current_loss

    flat_rungs = [
        {"scale": 8, "loss": 1.52},
        {"scale": 32, "loss": 1.505},
        {"scale": 128, "loss": 1.501},
        {"scale": 512, "loss": 1.500},
    ]
    rep_flat = fit_scaling_frontier(flat_rungs)
    assert rep_flat.regime == "FEATURE_CEILING_SATURATED"


def test_tactile_lab_ui_compile_verify_and_cli(tmp_path: Path):
    spec = build_demo_lab_spec()
    assert validate_lab_spec(spec) == []

    html = compile_tactile_lab(spec)
    verdict = verify_tactile_lab_html(html)
    assert verdict["passed"] is True
    assert verdict["case_count"] == 4
    assert len(verdict["spec_sha256"]) == 64

    # Tamper check: external script reference must fail contract verification
    tampered = html.replace("</body>", '<script src="https://example.com/leak.js"></script></body>')
    bad_verdict = verify_tactile_lab_html(tampered)
    assert bad_verdict["passed"] is False

    out_html = tmp_path / "demo.html"
    rc = workshop_cli_main(["lab-ui", "demo", "--out", str(out_html)])
    assert rc == 0
    assert out_html.is_file()

    rc_verify = workshop_cli_main(["lab-ui", "verify", "--input", str(out_html)])
    assert rc_verify == 0

    records_path = tmp_path / "records.jsonl"
    records_path.write_text(
        "\n".join(
            json.dumps({
                "group_id": f"g{i}",
                "baseline_loss": 2.1,
                "candidate_losses": [1.8, 0.5, 2.0],
                "selected_index": 1,
                "slices": ["nominal"],
            })
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )
    rc_xray = workshop_cli_main(["posttrain-xray", str(records_path), "--k-values", "1,2,3"])
    assert rc_xray == 0
