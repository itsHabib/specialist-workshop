"""End-to-end integration tests for the Workshop 12.0 flagship CLI, lazy exports, and offline Studio."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import workshop

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli(*args: str) -> tuple[int, str, dict | None]:
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "GOCACHE": "/tmp/agy-workshop-v12-gocache",
    }
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "workshop", *args],
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
    )
    out = proc.stdout.strip()
    parsed = None
    if out.startswith("{"):
        parsed = json.loads(out)
    return proc.returncode, out, parsed


def test_workshop_v12_lazy_exports_load_cleanly() -> None:
    expected = (
        "DistillationReceipt",
        "EvaporationConfig",
        "EvaporationDecision",
        "FieldRescueCandidate",
        "HarvestedAxis",
        "MAX_PROOF_EDGE_BYTES",
        "OracleEvaporator",
        "PipelineCeilingReport",
        "PolicyXRayReport",
        "ProofCarryingBundleReport",
        "StageCeilingRow",
        "compile_proof_carrying_bundle",
        "compile_verified_policy_target",
        "diagnose_pipeline_ceiling",
        "evaporate",
        "export_standalone_studio",
        "harvest_polyglot_thresholds",
        "harvest_python_cell_space",
        "render_standalone_studio",
        "verify_four_target_parity",
        "xray_policy_function",
    )
    for symbol in expected:
        assert symbol in workshop.__all__
        assert getattr(workshop, symbol) is not None


def test_cli_xray_into_four_target_compile_closed_loop() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        legacy_py = base / "legacy_router.py"
        legacy_py.write_text(
            "def choose(urgency: int, tier: str, paused: bool) -> str:\n"
            "    if paused:\n"
            "        return 'DEFER'\n"
            "    # Non-monotone cliff: urgency == 80 accidentally drops to DEFER before >= 50 rule!\n"
            "    if urgency == 80 and tier == 'standard':\n"
            "        return 'DEFER'\n"
            "    if urgency >= 50:\n"
            "        return 'EXPEDITE'\n"
            "    if urgency < 0 and urgency > 100:\n"
            "        return 'DEFER'\n"
            "    return 'QUEUE'\n",
            encoding="utf-8",
        )
        repaired_json = base / "repaired_policy.json"
        code, _, xray_body = _run_cli(
            "xray",
            f"{legacy_py}:choose",
            "--actions",
            "DEFER,QUEUE,EXPEDITE",
            "--monotone",
            "urgency:non_decreasing",
            "--out-policy",
            str(repaired_json),
        )
        assert code == 0
        assert xray_body is not None
        assert len(xray_body["non_monotone_cliffs"]) >= 1
        assert len(xray_body["dead_branch_lines"]) >= 1
        assert repaired_json.is_file()

        bundle_dir = base / "compiled_bundle"
        code, _, comp_body = _run_cli(
            "compile",
            str(repaired_json),
            "--out-dir",
            str(bundle_dir),
            "--targets",
            "py,mjs,go,c",
            "--verify-parity",
        )
        assert code == 0
        assert comp_body is not None
        assert set(comp_body["targets_emitted"].keys()) == {"py", "mjs", "go", "c"}
        assert comp_body["parity"]["parity_ok"] is True


def test_cli_ceiling_json_and_text_modes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        traces = Path(tmp) / "traces.jsonl"
        rows = []
        for idx in range(24):
            reason = "transient" if idx % 2 == 0 else "fatal_schema"
            target = "RETRY" if reason == "transient" else "REJECT"
            rows.append(
                {
                    "stage_states": {
                        "intake": {"queue": "main", "reason": reason},
                        "sanitizer": {"queue": "main"},
                        "router": {"queue": "main"},
                    },
                    "target_action": target,
                }
            )
        traces.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        code, _, body = _run_cli("ceiling", str(traces), "--target-accuracy", "0.95", "--format", "json")
        assert code == 0
        assert body is not None
        assert body["target_mathematically_impossible"] is True
        assert body["bottleneck_stage"] == "sanitizer"
        assert body["top_field_rescues"][0]["fields"] == ["reason"]
        assert body["top_field_rescues"][0]["restored_accuracy"] == 1.0

        code_txt, txt_out, _ = _run_cli("ceiling", str(traces), "--target-accuracy", "0.95", "--format", "text")
        assert code_txt == 0
        assert "sanitizer" in txt_out
        assert "reason" in txt_out


def test_cli_evaporate_demo_and_drift_revert() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bundle_dir = Path(tmp) / "evap_out"
        code, _, body = _run_cli(
            "evaporate-demo",
            "--warmup-calls",
            "144",
            "--live-calls",
            "72",
            "--inject-drift",
            "--out-dir",
            str(bundle_dir),
        )
        assert code == 0
        assert body is not None
        assert body["distillation"]["promoted"] is True
        assert body["distillation"]["holdout_violations"] == 0
        assert body["live_evaporated_fraction"] >= 0.75
        assert body["drift_injection"]["drift_reverted"] is True
        assert (bundle_dir / "edge_policy.go").is_file()
        assert (bundle_dir / "edge_policy.py").is_file()


def test_cli_standalone_offline_studio_export_and_js_syntax() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out_html = Path(tmp) / "offline-studio.html"
        code, _, body = _run_cli("studio", "--out", str(out_html))
        assert code == 0
        assert body is not None
        assert body["offline_ready"] is True
        html = out_html.read_text(encoding="utf-8")
        assert "/static/studio.css" not in html
        assert "/static/studio.js" not in html
        assert "<style>" in html
        assert "PROOF &amp; EVAPORATION STUDIO" in html

        node_bin = shutil.which("node")
        if node_bin:
            scripts = re.findall(r"<script>\n(.*?)\n</script>", html, flags=re.S)
            assert len(scripts) == 1
            extracted_js = Path(tmp) / "extracted.js"
            extracted_js.write_text(scripts[0], encoding="utf-8")
            subprocess.run([node_bin, "--check", str(extracted_js)], check=True)


def test_studio_js_core_sha256_cegis_and_four_target_codegen_hardening() -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        return
    import hashlib

    studio_js = REPO_ROOT / "static" / "studio.js"
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        driver = base / "verify_studio_core.mjs"
        driver.write_text(
            f"import {json.dumps(str(studio_js))};\n"
            "import fs from 'node:fs';\n"
            "const core = globalThis.__WORKSHOP_STUDIO_CORE__;\n"
            "const outDir = process.argv[2];\n"
            "const shaAbc = core.sha256Hex('abc');\n"
            "// 1. Stage-0 noisy custom episodes must have drop === 0 at stage 0\n"
            "const noisy = [\n"
            "  { stage_states: { s0: { k: 1 }, s1: { k: 1 } }, target_action: 'A' },\n"
            "  { stage_states: { s0: { k: 1 }, s1: { k: 1 } }, target_action: 'B' }\n"
            "];\n"
            "const ceil = core.diagnoseCeiling(noisy, 0.95, false);\n"
            "if (ceil.rows[0].drop !== 0 || ceil.bottleneck !== null) throw new Error('stage 0 false bottleneck');\n"
            "// 2. Adversarial CEGIS witness: x=1 forbids MID, x=2 forbids HIGH -> must pick LOW, LOW (0 faults)\n"
            "const advScenario = {\n"
            "  packageName: 'advpkg',\n"
            "  targetAccuracy: 0.95,\n"
            "  axes: [\n"
            "    { name: 'NULL', kind: 'numeric', values: [1, 2] },\n"
            "    { name: 'tag\"key', kind: 'categorical', values: ['ok??/', 'go_🚀'] },\n"
            "    { name: 'flag', kind: 'boolean', values: [false, true] }\n"
            "  ],\n"
            "  actions: ['LOW??/', 'MID_🚀', 'HIGH'],\n"
            "  monotone: [{ feature: 'NULL', direction: 'non_decreasing' }],\n"
            "  invariant: (cell, act) => {\n"
            "    if (cell.NULL === 1 && act === 'MID_🚀') return [false, 'forbid mid at 1'];\n"
            "    if (cell.NULL === 2 && act === 'HIGH') return [false, 'forbid high at 2'];\n"
            "    return [true, ''];\n"
            "  },\n"
            "  legacyPolicy: (cell) => (cell.NULL === 1 ? 'MID_🚀' : 'HIGH'),\n"
            "  oraclePolicy: () => 'LOW??/',\n"
            "  episodes: noisy\n"
            "};\n"
            "const proof = core.proveAndRepair(advScenario, 0);\n"
            "if (!proof.verified || proof.repairedViolations.length !== 0 || proof.repairedCliffs.length !== 0) {\n"
            "  throw new Error('adversarial CEGIS failed: ' + JSON.stringify(proof));\n"
            "}\n"
            "for (const t of ['py', 'mjs', 'go', 'c']) {\n"
            "  fs.writeFileSync(`${outDir}/gen.${t === 'c' ? 'h' : t}`, core.compileTargetSource(advScenario, proof, t));\n"
            "}\n"
            "process.stdout.write(JSON.stringify({ shaAbc, cert: proof.certHash }));\n",
            encoding="utf-8",
        )
        proc = subprocess.run([node_bin, str(driver), str(base)], text=True, capture_output=True, check=True)
        info = json.loads(proc.stdout)
        assert info["shaAbc"] == hashlib.sha256(b"abc").hexdigest()
        assert len(info["cert"]) == 64

        # Verify Python generated target rejects bool and NaN on numeric axis 'NULL'
        py_chk = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                f"import sys; sys.path.insert(0, {str(base)!r}); import gen; "
                "r_bool = gen.decide({'NULL': True, 'tag\"key': 'ok??/', 'flag': False}); "
                "r_nan = gen.decide({'NULL': float('nan'), 'tag\"key': 'ok??/', 'flag': False}); "
                "r_ok = gen.decide({'NULL': 1, 'tag\"key': 'go_🚀', 'flag': True}); "
                "assert r_bool['ood_alert'] is True and r_nan['ood_alert'] is True and r_ok['ood_alert'] is False",
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        assert py_chk.returncode == 0

        # Verify ES Module generated target rejects null and NaN on numeric axis
        mjs_chk = base / "chk.mjs"
        mjs_chk.write_text(
            "import { decide } from './gen.mjs';\n"
            "if (!decide({ 'NULL': null, 'tag\"key': 'ok??/', flag: false }).ood_alert) throw new Error('null ood');\n"
            "if (!decide({ 'NULL': NaN, 'tag\"key': 'ok??/', flag: false }).ood_alert) throw new Error('nan ood');\n"
            "if (decide({ 'NULL': 2, 'tag\"key': 'go_🚀', flag: true }).ood_alert) throw new Error('valid flagged');\n",
            encoding="utf-8",
        )
        subprocess.run([node_bin, str(mjs_chk)], cwd=str(base), check=True)

        # Verify C99 generated header compiles with -std=c99 -O2 -Wextra -Werror (NULL macro + ??/ trigraph safe!)
        clang_bin = shutil.which("clang")
        if clang_bin:
            c_main = base / "main.c"
            c_main.write_text(
                '#include <assert.h>\n#include <math.h>\n#include "gen.h"\n'
                "int main(void) {\n"
                "    WorkshopDecision d0 = workshop_decide(NULL);\n"
                "    assert(d0.ood_alert == 1);\n"
                '    WorkshopState s1 = { NAN, "ok\\?\\?/", 0 };\n'
                "    assert(workshop_decide(&s1).ood_alert == 1);\n"
                '    WorkshopState s2 = { 1.0, "ok\\?\\?/", 1 };\n'
                "    assert(workshop_decide(&s2).ood_alert == 0);\n"
                "    return 0;\n}\n",
                encoding="utf-8",
            )
            c_exe = base / "c_exe"
            subprocess.run([clang_bin, "-std=c99", "-O2", "-Wextra", "-Werror", str(c_main), "-lm", "-o", str(c_exe)], check=True)
            subprocess.run([str(c_exe)], check=True)

        # Verify Go generated target passes gofmt without surrogate errors
        gofmt_bin = shutil.which("gofmt")
        if gofmt_bin:
            fmt_out = subprocess.run([gofmt_bin, "-e", str(base / "gen.go")], text=True, capture_output=True, check=True)
            assert "package advpkg" in fmt_out.stdout

