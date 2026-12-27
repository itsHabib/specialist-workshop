"""Comprehensive test suite for Workshop 14.1 Physical-Instrument Lab UI & Thin-Client Lockdown."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys

import pytest

import workshop
from workshop.__main__ import main as workshop_cli_main
from workshop.instrument_lab_ui import (
    INSTRUMENT_BG_HEX,
    MAX_THIN_CLIENT_JS_BYTES,
    build_conformal_band_spec,
    build_demo_instrument_spec,
    build_prediction_receipt,
    compile_instrument_lab_html,
    compile_thin_client_bundle,
    compute_pass_delta_attribution,
    export_instrument_lab,
    export_thin_client_bundle,
    get_js_receipt_engine_source,
    quantize_half_up,
    segregate_post_event_reveal,
    validate_instrument_spec,
    verify_instrument_lab_html,
    verify_prediction_receipt,
    verify_thin_client_lockdown,
    verify_zero_post_event_leakage,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTRUMENT_GATE_SCRIPT = REPO_ROOT / "skills" / "instrument-lab-ui" / "scripts" / "instrument_ui_gate.py"


# ---------------------------------------------------------------------------
# 1. Signed Half-Up Quantization & Pre-Commit SHA-256 / HMAC-SHA256 Receipts
# ---------------------------------------------------------------------------


def test_quantize_half_up_signed_rounding_and_type_guards():
    assert quantize_half_up(0.0, 10000) == 0
    assert quantize_half_up(0.12345, 10000) == 1235
    assert quantize_half_up(-0.12345, 10000) == -1234
    assert quantize_half_up(-0.1235, 10000) == -1235
    assert quantize_half_up(1.0, 10000) == 10000

    with pytest.raises(TypeError):
        quantize_half_up(True, 10000)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        quantize_half_up(math.nan, 10000)
    with pytest.raises(ValueError):
        quantize_half_up(0.5, 0)


def test_precommit_receipt_enforces_t_le_zero_and_detects_tampering():
    rec = build_prediction_receipt(
        case_id="case_alpha",
        probabilities=[0.20, 0.65, 0.15],
        commit_time_t=-0.35,
        hypothesis_id="Stage Auxiliary Bypass",
        scalars={"forecast_point": 14.25, "l1_shift": 0.88},
        hmac_key="unit-test-secret",
    )
    assert rec.auth_mode == "hmac-sha256"
    assert rec.commit_t_ms == -350
    assert len(rec.sha256) == 64
    assert rec.hmac_sha256 is not None and len(rec.hmac_sha256) == 64

    clean_ver = verify_prediction_receipt(
        rec,
        probabilities=[0.20, 0.65, 0.15],
        scalars={"forecast_point": 14.25, "l1_shift": 0.88},
        hmac_key="unit-test-secret",
    )
    assert clean_ver.passed is True

    # Reject post-event t > 0 commitment cold
    with pytest.raises(ValueError, match="PRECOMMIT_VIOLATION"):
        build_prediction_receipt(case_id="case_alpha", probabilities=[0.5, 0.5], commit_time_t=0.01)

    # Reject forbidden post-event leak keys in receipt scalars
    with pytest.raises(ValueError, match="PRECOMMIT_LEAK_KEY_FORBIDDEN"):
        build_prediction_receipt(
            case_id="case_alpha",
            probabilities=[0.5, 0.5],
            commit_time_t=0.0,
            scalars={"realized_outcome": 1.0},
        )

    # Tampered probability, wrong HMAC key, and post-event timestamp mutation must fail verification
    bad_prob = verify_prediction_receipt(rec, probabilities=[0.21, 0.64, 0.15], hmac_key="unit-test-secret")
    assert bad_prob.passed is False
    assert "PROBS_BP_TAMPERED" in bad_prob.violations

    bad_hmac = verify_prediction_receipt(rec, hmac_key="wrong-key")
    assert bad_hmac.passed is False
    assert "HMAC_SIGNATURE_MISMATCH" in bad_hmac.violations

    missing_hmac = verify_prediction_receipt(rec)
    assert missing_hmac.passed is False
    assert "HMAC_KEY_REQUIRED_FOR_VERIFICATION" in missing_hmac.violations

    tampered_t = {**rec.to_dict(), "commit_time_t": 0.25, "commit_t_ms": 250}
    bad_t = verify_prediction_receipt(tampered_t, hmac_key="unit-test-secret")
    assert bad_t.passed is False
    assert "PRECOMMIT_TIMESTAMP_AFTER_EVENT" in bad_t.violations


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for JS SHA-256 byte-parity test")
def test_python_and_node_js_receipts_match_byte_for_byte_across_25_seeded_cases():
    rng = random.Random(202612)
    cases_payload = []
    py_expected = []
    for i in range(25):
        raw_p = [rng.random() + 0.01 for _ in range(4)]
        s_p = sum(raw_p)
        probs = [round(v / s_p, 7) for v in raw_p]
        commit_t = -round(rng.uniform(0.0, 2.5), 4)
        scalars = {
            "alpha": round(rng.uniform(-50.0, 50.0), 6),
            "half_tie_pos": 0.1235,
            "half_tie_neg": -0.1235,
            "zero": 0.0,
        }
        key = f"hmac-secret-{i}" if (i % 2 == 0) else None
        rec = build_prediction_receipt(
            case_id=f"parity_case_{i:02d}",
            probabilities=probs,
            commit_time_t=commit_t,
            hypothesis_id=f"H_{i % 4}",
            pass_id="pass2" if i % 3 else "pass1",
            model_revision="ibm-granite-v14.1",
            scalars=scalars,
            hmac_key=key,
        )
        py_expected.append(rec)
        cases_payload.append(
            {
                "caseId": f"parity_case_{i:02d}",
                "probabilities": probs,
                "commitTimeT": commit_t,
                "hypothesisId": f"H_{i % 4}",
                "passId": "pass2" if i % 3 else "pass1",
                "modelRevision": "ibm-granite-v14.1",
                "scalars": scalars,
                "hmacKey": key,
            }
        )

    js_driver = (
        get_js_receipt_engine_source()
        + "\nconst CASES = "
        + json.dumps(cases_payload)
        + ";\nconst out = CASES.map(c => buildPredictionReceiptJs(c));\n"
        + "let postEventRejected = false;\n"
        + "try { buildPredictionReceiptJs({caseId:'x', probabilities:[0.5,0.5], commitTimeT:0.02}); } "
        + "catch (err) { postEventRejected = String(err).includes('PRECOMMIT_VIOLATION'); }\n"
        + "console.log(JSON.stringify({out, postEventRejected}));\n"
    )
    proc = subprocess.run(["node", "-e", js_driver], capture_output=True, text=True, timeout=30, check=True)
    parsed = json.loads(proc.stdout)
    assert parsed["postEventRejected"] is True

    for py_rec, js_rec in zip(py_expected, parsed["out"]):
        assert js_rec["canonical_json"] == py_rec.canonical_json
        assert js_rec["probs_bp"] == list(py_rec.probs_bp)
        assert js_rec["scalars_q"] == py_rec.scalars_q
        assert js_rec["sha256"] == py_rec.sha256
        assert js_rec["hmac_sha256"] == py_rec.hmac_sha256


# ---------------------------------------------------------------------------
# 2. Pass-1 vs Counterfactual Pass-2 Delta Attribution & Conformal Bands
# ---------------------------------------------------------------------------


def test_compute_pass_delta_attribution_metrics_l1_and_entropy_bits():
    # Uniform Pass-1 (entropy = log2(4) = 2.0 bits) -> deterministic-ish Pass-2
    attr = compute_pass_delta_attribution(
        [0.25, 0.25, 0.25, 0.25],
        [0.05, 0.80, 0.10, 0.05],
        labels=["Hold", "Bypass", "Throttle", "Shed"],
        pass1_metrics={"expected_loss": 1.85, "risk_score": 0.62},
        pass2_metrics={"expected_loss": 0.55, "risk_score": 0.21},
    )
    assert attr.pass1_entropy_bits == pytest.approx(2.0, abs=1e-9)
    assert attr.pass2_entropy_bits < 1.1
    assert attr.entropy_reduction_bits > 0.9
    assert attr.l1_shift == pytest.approx(0.20 + 0.55 + 0.15 + 0.20, abs=1e-9)
    assert attr.total_variation == pytest.approx(0.55, abs=1e-9)
    assert attr.top_choice_flipped is True
    assert attr.dominant_driver_label == "Bypass"
    assert attr.per_label_deltas[1]["delta_bp"] == 5500
    assert attr.metric_deltas["expected_loss"]["delta"] == pytest.approx(-1.30)

    with pytest.raises(ValueError, match="negative"):
        compute_pass_delta_attribution([-0.1, 1.1], [0.5, 0.5])
    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_pass_delta_attribution([0.2, 0.2], [0.5, 0.5])


def test_build_conformal_band_spec_calibrated_and_drift_alert_badges():
    cal_res = [0.02 * i for i in range(1, 51)]  # 0.02 .. 1.00 (n=50 -> q90 rank 46 -> 0.92 cov, gap=0.02 <= 0.03)
    eval_good = [0.02 * i for i in range(1, 51)]
    spec_ok = build_conformal_band_spec(
        cal_res,
        point_estimates=[10.0, 20.0],
        eval_residuals=eval_good,
        primary_target=0.90,
        max_calibration_gap=0.03,
        unit="kPa",
    )
    assert spec_ok.q80 <= spec_ok.q90
    assert spec_ok.calibrated is True
    assert spec_ok.badge_status == "CALIBRATED"
    assert spec_ok.calibration_gap <= 0.03
    assert len(spec_ok.intervals) == 2
    assert spec_ok.intervals[0]["band_90"] == pytest.approx([10.0 - spec_ok.q90, 10.0 + spec_ok.q90])

    eval_drifted = [0.1, 0.2, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2]
    spec_drift = build_conformal_band_spec(
        cal_res,
        eval_residuals=eval_drifted,
        primary_target=0.90,
        max_calibration_gap=0.03,
    )
    assert spec_drift.calibrated is False
    assert spec_drift.badge_status == "DRIFT_ALERT"
    assert spec_drift.calibration_gap > 0.03


# ---------------------------------------------------------------------------
# 3. Zero-Leakage `postEventReveal` Segregation & Poisoning Proof
# ---------------------------------------------------------------------------


def test_zero_post_event_leakage_poisoning_and_planted_leak_detection():
    spec = build_demo_instrument_spec()
    assert validate_instrument_spec(spec) == []

    clean_audit = verify_zero_post_event_leakage(spec, hmac_key="leak-check-key")
    assert clean_audit.passed is True
    assert clean_audit.case_count == 4
    assert clean_audit.max_prediction_diff == 0.0
    assert clean_audit.poisoned_hashes_match is True
    assert clean_audit.redacted_hashes_match is True

    # Planted leaky predictor that peeks at postEventReveal must be caught immediately
    def leaky_predictor(case_dict):
        cheat = float((case_dict.get("postEventReveal") or {}).get("realized_endpoint", 0.0))
        return {"probabilities": [0.5, 0.3, 0.2], "scalars": {"leaked_val": cheat}}

    caught = verify_zero_post_event_leakage(spec, predictor_fn=leaky_predictor)
    assert caught.passed is False
    assert caught.max_prediction_diff > 100.0
    assert any(v.startswith("POST_EVENT_LEAKAGE_ON_POISON:") for v in caught.violations)

    # Planted forbidden key inside preCommitInput must be rejected by segregate_post_event_reveal
    contaminated = copy.deepcopy(spec)
    contaminated["cases"][0]["preCommitInput"]["ground_truth"] = "Stage Auxiliary Bypass"
    bad_key_audit = verify_zero_post_event_leakage(contaminated)
    assert bad_key_audit.passed is False
    assert bad_key_audit.precommit_keys_clean is False


# ---------------------------------------------------------------------------
# 4. `#FAF8F4` Standalone Instrument HTML & `<= 4,096 B` Thin-Client Lockdown
# ---------------------------------------------------------------------------


def test_standalone_instrument_html_and_thin_client_bundle_pass_audits(tmp_path: Path):
    spec = build_demo_instrument_spec()
    html = compile_instrument_lab_html(spec)
    assert INSTRUMENT_BG_HEX in html
    rep = verify_instrument_lab_html(html, mode="standalone")
    assert rep.passed is True, rep.violations
    assert rep.case_count == 4

    bundle = compile_thin_client_bundle(spec)
    assert bundle.client_js_bytes <= MAX_THIN_CLIENT_JS_BYTES
    thin_rep = verify_thin_client_lockdown(bundle.html, bundle.client_js)
    assert thin_rep.passed is True, thin_rep.violations

    if shutil.which("node"):
        js_file = tmp_path / "engine-client.js"
        js_file.write_text(bundle.client_js, encoding="utf-8")
        chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, chk.stderr


def test_dom_xss_labels_rendered_strictly_as_text_without_innerhtml():
    spec = copy.deepcopy(build_demo_instrument_spec())
    xss_label = "<img src=data:, onerror=alert(1)>"
    xss_label_2 = "</script><svg onload=alert(2)>'\"&"
    c0 = spec["cases"][0]
    c0["title"] = f"Case {xss_label}"
    c0["summary"] = f"Summary {xss_label_2}"
    c0["preCommitInput"]["labels"][0] = xss_label
    c0["preCommitInput"]["labels"][1] = xss_label_2
    c0["preCommitInput"]["delta_attribution"]["dominant_driver_label"] = xss_label
    c0["preCommitInput"]["delta_attribution"]["per_label_deltas"][0]["label"] = xss_label
    c0["preCommitInput"]["delta_attribution"]["per_label_deltas"][1]["label"] = xss_label_2
    c0["postEventReveal"]["ground_truth_label"] = xss_label

    html = compile_instrument_lab_html(spec)
    assert ".innerHTML" not in html, "compiled instrument JS must use textContent/DOM nodes instead of innerHTML"
    assert "<img src=data:," not in html
    assert "</script><svg" not in html
    rep = verify_instrument_lab_html(html, mode="standalone")
    assert rep.passed is True, rep.violations

    thin = compile_thin_client_bundle(spec)
    assert ".innerHTML" not in thin.client_js
    assert "<img src=data:," not in thin.html
    assert verify_thin_client_lockdown(thin.html, thin.client_js).passed is True


@pytest.mark.parametrize(
    "defect_name,mutate_html,mutate_js,expected_prefix",
    [
        (
            "dark_media_query",
            lambda h: h.replace("</style>", "@media (prefers-color-scheme: dark) { body { color: #fff; } }</style>"),
            lambda j: j,
            "DARK_MEDIA_QUERY",
        ),
        (
            "dark_bg_hex",
            lambda h: h.replace("</style>", ".dark { background-color: #0f172a; }</style>"),
            lambda j: j,
            "DARK_BG_TOKEN",
        ),
        (
            "neon_slop",
            lambda h: h.replace("</style>", ".glow { color: #00ffcc; }</style>"),
            lambda j: j,
            "NEON_CYBER_SLOP",
        ),
        (
            "missing_faf8f4",
            lambda h: h.replace("#FAF8F4", "#F0F0F0"),
            lambda j: j,
            "MISSING_FAF8F4_LIGHT_PAPER_TOKEN",
        ),
        (
            "external_cdn",
            lambda h: h.replace("</body>", '<link rel="stylesheet" href="https://fonts.googleapis.com/css" /></body>'),
            lambda j: j,
            "EXTERNAL_CDN_OR_HTTP_URL",
        ),
        (
            "inline_script_leak",
            lambda h: h.replace("</body>", "<script>window.__secret = 1;</script></body>"),
            lambda j: j,
            "INLINE_SCRIPT_FORBIDDEN_IN_THIN_CLIENT",
        ),
        (
            "empty_catch",
            lambda h: h,
            lambda j: j + "\ntry { fetch('/x'); } catch (err) {" + "}\n",
            "EMPTY_CATCH_BLOCK",
        ),
        (
            "speech_synthesis",
            lambda h: h,
            lambda j: j + "\nwindow.speechSynthesis.cancel();\n",
            "ROBOTIC_SPEECH_SYNTHESIS_FORBIDDEN",
        ),
        (
            "oversized_client_js",
            lambda h: h,
            lambda j: j + ("// padding bytes over 4KB limit\n" * 120),
            "THIN_CLIENT_JS_SIZE_EXCEEDED",
        ),
        (
            "leaked_weight_symbol",
            lambda h: h,
            lambda j: j + "\nconst in_proj_w = [0.1, 0.2];\n",
            "THIN_CLIENT_IP_OR_PAYWALL_LEAK:in_proj_w",
        ),
        (
            "leaked_typed_array_weights",
            lambda h: h,
            lambda j: j + "\nconst buf = new Float64Array(16);\n",
            "THIN_CLIENT_IP_OR_PAYWALL_LEAK:Float64Array",
        ),
        (
            "client_localstorage_paywall",
            lambda h: h,
            lambda j: j + "\nif (localStorage.getItem('paid')) {}\n",
            "THIN_CLIENT_IP_OR_PAYWALL_LEAK:localStorage",
        ),
    ],
)
def test_thin_client_lockdown_fails_closed_on_slop_and_ip_leaks(
    defect_name: str,
    mutate_html,
    mutate_js,
    expected_prefix: str,
):
    bundle = compile_thin_client_bundle()
    bad_html = mutate_html(bundle.html)
    bad_js = mutate_js(bundle.client_js)
    audit = verify_thin_client_lockdown(bad_html, bad_js)
    assert audit.passed is False, f"{defect_name} unexpectedly passed"
    assert any(v.startswith(expected_prefix) for v in audit.violations), (defect_name, audit.violations)


# ---------------------------------------------------------------------------
# 5. CLI (`python3 -m workshop instrument-ui`), Skill Gate Script & Exports
# ---------------------------------------------------------------------------


def test_workshop_cli_instrument_ui_and_skill_gate_script(tmp_path: Path):
    assert workshop.build_prediction_receipt is build_prediction_receipt
    assert workshop.compile_instrument_lab_html is compile_instrument_lab_html
    assert workshop.compile_thin_client_bundle is compile_thin_client_bundle
    assert workshop.verify_thin_client_lockdown is verify_thin_client_lockdown

    spec = build_demo_instrument_spec()
    spec_path = tmp_path / "inst_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    html_out = tmp_path / "inst.html"
    thin_dir = tmp_path / "thin_dist"
    rec_out = tmp_path / "receipt.json"

    assert workshop_cli_main(["instrument-ui", "demo", "--out", str(html_out)]) == 0
    assert workshop_cli_main(["instrument-ui", "verify", "--html", str(html_out)]) == 0
    assert workshop_cli_main(["instrument-ui", "render", str(spec_path), "--out", str(tmp_path / "ren.html")]) == 0
    assert workshop_cli_main(["instrument-ui", "thin-client", "--out-dir", str(thin_dir)]) == 0
    assert workshop_cli_main(["instrument-ui", "verify", "--thin-dir", str(thin_dir)]) == 0
    assert workshop_cli_main(["instrument-ui", "verify", "--spec", str(spec_path)]) == 0
    assert (
        workshop_cli_main(
            [
                "instrument-ui",
                "receipt",
                "--case-id",
                "inst_01",
                "--probs",
                "0.14,0.74,0.12",
                "--commit-t",
                "-0.25",
                "--hmac-key",
                "cli-key",
                "--out",
                str(rec_out),
            ]
        )
        == 0
    )
    assert workshop_cli_main(["instrument-ui", "receipt", "--verify-receipt", str(rec_out), "--hmac-key", "cli-key"]) == 0

    # Export helpers direct check
    exp_h = export_instrument_lab(spec, tmp_path / "direct.html")
    assert exp_h["passed"] is True
    exp_t = export_thin_client_bundle(tmp_path / "direct_thin", spec=spec)
    assert exp_t["audit"]["passed"] is True

    # Standalone skill gate CLI check
    gate_out = tmp_path / "ui_gate.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(INSTRUMENT_GATE_SCRIPT),
            "--html",
            str(html_out),
            "--thin-dir",
            str(thin_dir),
            "--spec",
            str(spec_path),
            "--receipt",
            str(rec_out),
            "--hmac-key",
            "cli-key",
            "--out",
            str(gate_out),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(gate_out.read_text(encoding="utf-8"))["passed"] is True


@pytest.mark.parametrize(
    "tamper_fn,want_violation",
    [
        (lambda h: h.replace("connect-src 'none'", "connect-src *"), "MISSING_OFFLINE_CSP_CONNECT_NONE"),
        (lambda h: h.replace("<noscript>", "<div>").replace("</noscript>", "</div>"), "MISSING_NOSCRIPT_FALLBACK"),
        (lambda h: h.replace("min-height: 44px", "min-height: 28px"), "MISSING_44PX_TOUCH_TARGET_RULE"),
        (lambda h: h.replace('id="instrument-lab-spec"', 'id="broken-id"'), "MISSING_EMBEDDED_INSTRUMENT_SPEC"),
    ],
)
def test_standalone_instrument_html_rejects_csp_accessibility_and_spec_tampering(
    tamper_fn,
    want_violation: str,
):
    html = compile_instrument_lab_html(build_demo_instrument_spec())
    rep = verify_instrument_lab_html(tamper_fn(html), mode="standalone")
    assert rep.passed is False
    assert want_violation in rep.violations


def test_instrument_ui_gate_demo_and_self_test_modes():
    for flag in ("--demo", "--self-test"):
        proc = subprocess.run(
            [sys.executable, "-B", str(INSTRUMENT_GATE_SCRIPT), flag],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        data = json.loads(proc.stdout)
        assert data["passed"] is True
        assert data["traps_blocked"] is True
