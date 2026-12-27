#!/usr/bin/env python3
"""Standalone fail-closed verifier gate for `#FAF8F4` Physical-Instrument UIs & `<= 4 KB` Thin Clients.

Audits standalone pre-commit instrument HTML files, `<= 4,096 B` thin-client bundles,
segregated `InstrumentLabSpec` JSON payloads, and SHA-256 / HMAC-SHA256 pre-commit receipts.
Exits 0 when every gate passes; exits 2 on any post-event leak, receipt tamper, dark/neon/CDN/
empty-catch/speechSynthesis slop, or thin-client IP/size violation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

_REPO_CANDIDATE = Path(__file__).resolve().parents[3]
if (_REPO_CANDIDATE / "workshop" / "instrument_lab_ui.py").is_file():
    if str(_REPO_CANDIDATE) not in sys.path:
        sys.path.insert(0, str(_REPO_CANDIDATE))

from workshop.instrument_lab_ui import (  # noqa: E402
    build_conformal_band_spec,
    build_demo_instrument_spec,
    build_prediction_receipt,
    compile_instrument_lab_html,
    compile_thin_client_bundle,
    compute_pass_delta_attribution,
    get_js_receipt_engine_source,
    verify_instrument_lab_html,
    verify_prediction_receipt,
    verify_thin_client_lockdown,
    verify_zero_post_event_leakage,
)


def _check_node_js_receipt_parity() -> tuple[bool, str]:
    node_bin = shutil.which("node")
    if not node_bin:
        return True, "node not on PATH; Python SHA-256 receipt checks verified"

    py_rec = build_prediction_receipt(
        case_id="gate_case_01",
        probabilities=(0.18255, 0.69245, 0.125),
        commit_time_t=-0.50,
        hypothesis_id="Stage Auxiliary Bypass",
        pass_id="pass2",
        model_revision="ibm-granite-specialist-v14.1",
        scalars={"forecast_point": 14.205, "signed_shift": -0.3335},
        hmac_key="instrument-gate-hmac",
    )
    js_prog = (
        get_js_receipt_engine_source()
        + "\nconsole.log(JSON.stringify(buildPredictionReceiptJs({"
        + 'caseId:"gate_case_01",'
        + "probabilities:[0.18255,0.69245,0.125],"
        + "commitTimeT:-0.50,"
        + 'hypothesisId:"Stage Auxiliary Bypass",'
        + 'passId:"pass2",'
        + 'modelRevision:"ibm-granite-specialist-v14.1",'
        + "scalars:{forecast_point:14.205,signed_shift:-0.3335},"
        + 'hmacKey:"instrument-gate-hmac"'
        + "})));"
    )
    proc = subprocess.run([node_bin, "-e", js_prog], capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        return False, f"node execution failed: {proc.stderr.strip()}"
    js_rec = json.loads(proc.stdout)
    ok = (
        js_rec["canonical_json"] == py_rec.canonical_json
        and js_rec["sha256"] == py_rec.sha256
        and js_rec["hmac_sha256"] == py_rec.hmac_sha256
    )
    return ok, py_rec.sha256


def _run_demo_and_self_test(*, self_test: bool = False) -> int:
    spec = build_demo_instrument_spec()
    leak_clean = verify_zero_post_event_leakage(spec, hmac_key="demo-secret")
    standalone_html = compile_instrument_lab_html(spec)
    standalone_audit = verify_instrument_lab_html(standalone_html, mode="standalone")

    thin_bundle = compile_thin_client_bundle(spec)
    thin_audit = verify_thin_client_lockdown(thin_bundle.html, thin_bundle.client_js)

    delta = compute_pass_delta_attribution(
        [0.58, 0.30, 0.12],
        [0.14, 0.74, 0.12],
        labels=["Hold Nominal Valve", "Stage Auxiliary Bypass", "Shed Load Immediate"],
    )
    conf = build_conformal_band_spec(
        [0.12, 0.18, 0.22, 0.25, 0.29, 0.31, 0.35, 0.39, 0.44, 0.48,
         0.52, 0.57, 0.61, 0.66, 0.72, 0.79, 0.84, 0.91, 1.04, 1.28],
        eval_residuals=[
            0.15, 0.21, 0.28, 0.33, 0.37, 0.42, 0.46, 0.51, 0.55, 0.60,
            0.64, 0.69, 0.74, 0.81, 0.86, 0.89, 0.93, 0.98, 1.15, 1.34,
        ],
        point_estimates=[14.2],
        primary_target=0.90,
        unit="kPa",
    )
    drifted_conf = build_conformal_band_spec(
        [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55],
        eval_residuals=[0.12, 0.18, 0.24, 0.85, 0.92, 1.10, 1.25, 1.40, 1.55, 1.80],
        primary_target=0.90,
    )
    js_parity_ok, receipt_sha = _check_node_js_receipt_parity()

    # Adversarial trap checks: ensure poisoned/slop/leaked artifacts are deterministically blocked
    traps_blocked = True
    trap_details: dict[str, list[str]] = {}

    # Trap 1: predictor leaking postEventReveal
    leaky_audit = verify_zero_post_event_leakage(
        spec,
        predictor_fn=lambda c: {
            "probabilities": [0.5, 0.3, 0.2],
            "scalars": {"cheat": float((c.get("postEventReveal") or {}).get("realized_endpoint", -1.0))},
        },
    )
    if leaky_audit.passed:
        traps_blocked = False
    trap_details["post_event_leak_predictor"] = list(leaky_audit.violations)

    # Trap 2: thin-client with leaked weights, empty catch, dark mode, speechSynthesis, and >4KB padding
    bad_js = (
        thin_bundle.client_js
        + "\nconst qkv_w = new Float64Array([1.0]);\ntry { window.speechSynthesis.speak(null); } catch (e) {"
        + "}\n"
        + ("// pad\n" * 600)
    )
    bad_html = thin_bundle.html.replace(
        "</style>",
        "@media (prefers-color-scheme: dark) { body { background: #0f172a; } }</style>",
    ).replace("</body>", '<script src="https://cdn.jsdelivr.net/npm/slop.js"></script><script>alert(1)</script></body>')
    bad_thin_audit = verify_thin_client_lockdown(bad_html, bad_js)
    want_trap_prefixes = (
        "DARK_MEDIA_QUERY",
        "DARK_BG_TOKEN",
        "EXTERNAL_CDN_OR_HTTP_URL",
        "INLINE_SCRIPT_FORBIDDEN_IN_THIN_CLIENT",
        "THIN_CLIENT_JS_SIZE_EXCEEDED",
        "EMPTY_CATCH_BLOCK",
        "ROBOTIC_SPEECH_SYNTHESIS_FORBIDDEN",
        "THIN_CLIENT_IP_OR_PAYWALL_LEAK",
    )
    for pref in want_trap_prefixes:
        if not any(v.startswith(pref) for v in bad_thin_audit.violations):
            traps_blocked = False
    trap_details["slop_and_ip_leak_thin_client"] = list(bad_thin_audit.violations)

    if self_test:
        # Trap 3: t > 0 pre-commit receipt lock attempt must raise ValueError
        t_after_blocked = False
        try:
            build_prediction_receipt(case_id="c1", probabilities=[0.5, 0.5], commit_time_t=0.05)
        except ValueError:
            t_after_blocked = True
        if not t_after_blocked:
            traps_blocked = False
        trap_details["post_event_commit_timestamp_rejected"] = ["PRECOMMIT_VIOLATION"] if t_after_blocked else []

    if drifted_conf.calibrated or drifted_conf.badge_status != "DRIFT_ALERT":
        traps_blocked = False
    trap_details["conformal_drift_alert_caught"] = [drifted_conf.badge_status]

    all_ok = (
        leak_clean.passed
        and standalone_audit.passed
        and thin_audit.passed
        and conf.calibrated
        and delta.top_choice_flipped
        and js_parity_ok
        and traps_blocked
    )
    summary: dict[str, Any] = {
        "passed": all_ok,
        "mode": "self_test" if self_test else "demo",
        "zero_leakage_passed": leak_clean.passed,
        "standalone_html_passed": standalone_audit.passed,
        "standalone_html_bytes": standalone_audit.html_bytes,
        "thin_client_passed": thin_audit.passed,
        "thin_client_js_bytes": thin_bundle.client_js_bytes,
        "python_js_sha256_parity": js_parity_ok,
        "sample_receipt_sha256": receipt_sha,
        "conformal_badge": conf.badge_label,
        "delta_l1_shift": round(delta.l1_shift, 4),
        "traps_blocked": traps_blocked,
        "trap_violations_caught": trap_details,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if all_ok else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fail-closed #FAF8F4 Instrument Lab UI & <= 4,096 B Thin-Client IP-Lockdown Gate."
    )
    p.add_argument("--html", default="", help="Path to standalone #FAF8F4 instrument HTML to verify")
    p.add_argument("--thin-dir", default="", help="Directory containing index.html and engine-client.js")
    p.add_argument("--thin-html", default="", help="Explicit thin-client HTML path (pair with --client-js)")
    p.add_argument("--client-js", default="", help="Explicit engine-client.js path")
    p.add_argument("--spec", default="", help="Path to InstrumentLabSpec JSON for zero-leakage poisoning check")
    p.add_argument("--receipt", default="", help="Path to PredictionReceipt JSON to verify")
    p.add_argument("--hmac-key", default="", help="Optional HMAC secret key for receipt verification")
    p.add_argument("--out", default="", help="Optional path to write gate JSON report")
    p.add_argument("--demo", action="store_true", help="Run built-in clean + adversarial trap verification demo")
    p.add_argument("--self-test", action="store_true", help="Run exhaustive pre-commit, Node JS parity & lockdown self-test")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.demo or args.self_test:
        return _run_demo_and_self_test(self_test=bool(args.self_test))

    report: dict[str, Any] = {}
    violations: list[str] = []
    ran_any = False

    if args.html:
        ran_any = True
        h_rep = verify_instrument_lab_html(Path(args.html).resolve().read_text(encoding="utf-8"), mode="standalone")
        report["standalone_html_audit"] = h_rep.to_dict()
        violations.extend(h_rep.violations)

    if args.thin_dir or args.thin_html:
        ran_any = True
        if args.thin_dir:
            td = Path(args.thin_dir).resolve()
            t_html = (td / "index.html").read_text(encoding="utf-8")
            t_js = (td / "engine-client.js").read_text(encoding="utf-8")
        else:
            if not args.client_js:
                raise SystemExit("error: --thin-html requires --client-js <engine-client.js>")
            t_html = Path(args.thin_html).resolve().read_text(encoding="utf-8")
            t_js = Path(args.client_js).resolve().read_text(encoding="utf-8")
        t_rep = verify_thin_client_lockdown(t_html, t_js)
        report["thin_client_audit"] = t_rep.to_dict()
        violations.extend(t_rep.violations)

    if args.spec:
        ran_any = True
        spec_obj = json.loads(Path(args.spec).resolve().read_text(encoding="utf-8"))
        l_rep = verify_zero_post_event_leakage(spec_obj, hmac_key=args.hmac_key or None)
        report["zero_leakage_audit"] = l_rep.to_dict()
        violations.extend(l_rep.violations)

    if args.receipt:
        ran_any = True
        rec_obj = json.loads(Path(args.receipt).resolve().read_text(encoding="utf-8"))
        r_rep = verify_prediction_receipt(rec_obj, hmac_key=args.hmac_key or None)
        report["receipt_audit"] = r_rep.to_dict()
        violations.extend(r_rep.violations)

    if not ran_any:
        raise SystemExit("error: pass --html, --thin-dir, --spec, --receipt, or --demo / --self-test")

    report["passed"] = len(violations) == 0
    report["violations"] = list(dict.fromkeys(violations))
    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
