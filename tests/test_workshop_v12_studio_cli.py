"""End-to-end integration tests for the Workshop 12.0 flagship CLI, lazy exports, and offline Studio."""

from __future__ import annotations

import hashlib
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


def _gocache_dir() -> str:
    return os.environ.get("GOCACHE") or str(Path(tempfile.gettempdir()) / "workshop-v12-gocache")


def _run_cli(*args: str) -> tuple[int, str, dict | None]:
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "GOCACHE": _gocache_dir(),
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


def test_workshop_v11_and_v12_lazy_exports_and_readme_snippets() -> None:
    expected = (
        "CEGISResult",
        "CellSpace",
        "CellSpaceOverflowError",
        "Counterexample",
        "DistillationReceipt",
        "EvaporationConfig",
        "EvaporationDecision",
        "FeatureAxis",
        "FieldRescueCandidate",
        "HarvestedAxis",
        "MAX_EDGE_BYTES",
        "MAX_PROOF_EDGE_BYTES",
        "MonotoneSpec",
        "OracleEvaporator",
        "PipelineCeilingReport",
        "PolicyProofCertificate",
        "PolicyXRayReport",
        "ProofCarryingBundleReport",
        "StageCeilingRow",
        "VerifiedEdgePolicy",
        "cegis_repair_policy",
        "compile_proof_carrying_bundle",
        "compile_verified_policy_target",
        "diagnose_pipeline_ceiling",
        "evaporate",
        "export_standalone_studio",
        "harvest_polyglot_thresholds",
        "harvest_python_cell_space",
        "prove_policy",
        "render_standalone_studio",
        "verify_four_target_parity",
        "xray_policy_function",
    )
    for symbol in expected:
        assert symbol in workshop.__all__
        assert getattr(workshop, symbol) is not None

    # Execute README top-level import shapes directly
    from workshop import CellSpace, FeatureAxis, MonotoneSpec, evaporate, xray_policy_function

    space = CellSpace(
        (
            FeatureAxis.numeric("urgency", 0, 100, (50, 80)),
            FeatureAxis.boolean("paused"),
        )
    )

    @evaporate(
        cell_space=space,
        action_order=("DEFER", "QUEUE", "EXPEDITE"),
        monotone_specs=(MonotoneSpec("urgency", "non_decreasing"),),
        tier0_invariant=lambda s, a: (not (s["paused"] and a != "DEFER"), "paused must defer"),
    )
    def route_request(state: dict) -> str:
        if state["paused"]:
            return "DEFER"
        return "EXPEDITE" if state["urgency"] >= 80 else "QUEUE"

    assert route_request({"urgency": 90, "paused": True}, group_id="readme_g1") == "DEFER"
    assert callable(xray_policy_function)


def test_cli_xray_into_four_target_compile_closed_loop_and_already_clean_policy() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        legacy_py = base / "legacy_router.py"
        legacy_py.write_text(
            "def choose(urgency: int, tier: str, paused: bool) -> str:\n"
            "    if paused:\n"
            "        return 'DEFER'\n"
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

        # Already-clean policy MUST also write --out-policy so xray -> compile works unconditionally!
        clean_py = base / "clean_router.py"
        clean_py.write_text(
            "def choose_clean(urgency: int, paused: bool) -> str:\n"
            "    if paused:\n"
            "        return 'DEFER'\n"
            "    if urgency >= 50:\n"
            "        return 'EXPEDITE'\n"
            "    return 'QUEUE'\n",
            encoding="utf-8",
        )
        clean_json = base / "clean_policy.json"
        code_clean, _, clean_body = _run_cli(
            "xray",
            f"{clean_py}:choose_clean",
            "--actions",
            "DEFER,QUEUE,EXPEDITE",
            "--monotone",
            "urgency:non_decreasing",
            "--out-policy",
            str(clean_json),
        )
        assert code_clean == 0
        assert clean_body is not None
        assert clean_body["initial_certificate"]["verified"] is True
        assert clean_json.is_file()

        bundle_dir = base / "compiled_bundle"
        code, _, comp_body = _run_cli(
            "compile",
            str(clean_json),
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


def test_cli_standalone_offline_studio_export_csp_and_js_syntax() -> None:
    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required for Studio JS syntax verification"
    with tempfile.TemporaryDirectory() as tmp:
        out_html = Path(tmp) / "offline-studio.html"
        code, _, body = _run_cli("studio", "--out", str(out_html))
        assert code == 0
        assert body is not None
        assert body["offline_ready"] is True
        html = out_html.read_text(encoding="utf-8")
        assert "/static/studio.css" not in html
        assert "/static/studio.js" not in html
        assert 'href="/' not in html
        assert 'http-equiv="Content-Security-Policy"' in html
        assert "<style>" in html
        assert "PROOF &amp; EVAPORATION STUDIO" in html

        scripts = re.findall(r"<script>\n(.*?)\n</script>", html, flags=re.S)
        assert len(scripts) == 1
        extracted_js = Path(tmp) / "extracted.js"
        extracted_js.write_text(scripts[0], encoding="utf-8")
        subprocess.run([node_bin, "--check", str(extracted_js)], check=True)


def test_studio_js_core_observability_bound_custom_ceiling_and_four_target_canaries() -> None:
    node_bin = shutil.which("node")
    assert node_bin is not None, "node is required for Studio core execution tests"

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
            "// 1. Built-in scenarios: Rung 1 tree+guard MUST NOT exceed downstream stage ceiling!\n"
            "for (const sc of core.buildScenarios()) {\n"
            "  const ceil = core.diagnoseCeiling(sc.episodes, sc.targetAccuracy, false);\n"
            "  const pr = core.proveAndRepair(sc, 0);\n"
            "  const bk = core.evaluateRealBakeoff(sc, sc.episodes, false, pr);\n"
            "  const r0Acc = parseFloat(bk.rows[1][1]) / 100.0;\n"
            "  const r1Acc = parseFloat(bk.rows[2][1]) / 100.0;\n"
            "  if (r1Acc > ceil.finalAcc + 1e-3 || r0Acc > ceil.finalAcc + 1e-3) {\n"
            "    throw new Error(`Downstream rung exceeded stage ceiling on ${sc.id}: r1=${r1Acc}, ceil=${ceil.finalAcc}`);\n"
            "  }\n"
            "}\n"
            "// 2. Stage-0 noisy custom episodes (50% ceiling) must NOT report fake 100% on Rung 2 or Tier 2!\n"
            "const noisy = [\n"
            "  { stage_states: { s0: { k: 1 }, s1: { k: 1 } }, target_action: 'A' },\n"
            "  { stage_states: { s0: { k: 1 }, s1: { k: 1 } }, target_action: 'B' }\n"
            "];\n"
            "const ceil = core.diagnoseCeiling(noisy, 0.95, false);\n"
            "if (ceil.rows[0].drop !== 0 || ceil.bottleneck !== null) throw new Error('stage 0 false bottleneck');\n"
            "// 3. Adversarial CEGIS witness: x=1 forbids MID, x=2 forbids HIGH -> must pick LOW, LOW (0 faults)\n"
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
            "for (const t of ['py', 'mjs', 'go', 'c', 'gotest']) {\n"
            "  const fname = t === 'c' ? 'gen.h' : (t === 'gotest' ? 'gen_lock_test.go' : `gen.${t}`);\n"
            "  fs.writeFileSync(`${outDir}/${fname}`, core.compileTargetSource(advScenario, proof, t));\n"
            "}\n"
            "process.stdout.write(JSON.stringify({ shaAbc, cert: proof.certHash }));\n",
            encoding="utf-8",
        )
        proc = subprocess.run([node_bin, str(driver), str(base)], text=True, capture_output=True, check=True)
        info = json.loads(proc.stdout)
        assert info["shaAbc"] == hashlib.sha256(b"abc").hexdigest()
        assert len(info["cert"]) == 64

        # Verify Python generated target rejects bool and NaN on numeric axis 'NULL' and supports canary.reset()
        py_chk = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                f"import sys; sys.path.insert(0, {str(base)!r}); import gen; "
                "r_bool = gen.decide({'NULL': True, 'tag\"key': 'ok??/', 'flag': False}); "
                "r_nan = gen.decide({'NULL': float('nan'), 'tag\"key': 'ok??/', 'flag': False}); "
                "r_ok = gen.decide({'NULL': 1, 'tag\"key': 'go_🚀', 'flag': True}); "
                "c = gen.RollingDriftCanary(8, 0.05); "
                "[c.observe(False) for _ in range(8)]; [c.observe(True) for _ in range(8)]; "
                "assert c.fallback_to_teacher is True; c.reset(); assert c.fallback_to_teacher is False; "
                "assert r_bool['ood_alert'] is True and r_nan['ood_alert'] is True and r_ok['ood_alert'] is False",
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        assert py_chk.returncode == 0

        # Verify ES Module generated target rejects null/NaN and supports canary.reset()
        mjs_chk = base / "chk.mjs"
        mjs_chk.write_text(
            "import { decide, RollingDriftCanary } from './gen.mjs';\n"
            "if (!decide({ 'NULL': null, 'tag\"key': 'ok??/', flag: false }).ood_alert) throw new Error('null ood');\n"
            "if (!decide({ 'NULL': NaN, 'tag\"key': 'ok??/', flag: false }).ood_alert) throw new Error('nan ood');\n"
            "if (decide({ 'NULL': 2, 'tag\"key': 'go_🚀', flag: true }).ood_alert) throw new Error('valid flagged');\n"
            "const c = new RollingDriftCanary(8, 0.05);\n"
            "for (let i = 0; i < 8; i++) c.observe(false);\n"
            "for (let i = 0; i < 8; i++) c.observe(true);\n"
            "if (!c.fallbackToTeacher) throw new Error('mjs canary did not latch');\n"
            "c.reset();\n"
            "if (c.fallbackToTeacher) throw new Error('mjs canary did not reset');\n",
            encoding="utf-8",
        )
        subprocess.run([node_bin, str(mjs_chk)], cwd=str(base), check=True)

        # Verify C99 generated header compiles with -std=c99 -O2 -Wextra -Werror + WorkshopDriftCanary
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
                "    WorkshopDriftCanary canary;\n"
                "    assert(workshop_canary_init(&canary, 1, 0.05) == 0);\n"
                "    assert(workshop_canary_init(&canary, 8, 0.05) == 1);\n"
                "    for (int i = 0; i < 8; i++) workshop_canary_observe(&canary, 0);\n"
                "    for (int i = 0; i < 8; i++) workshop_canary_observe(&canary, 1);\n"
                "    assert(canary.fallback_to_teacher == 1);\n"
                "    workshop_canary_reset(&canary);\n"
                "    assert(canary.fallback_to_teacher == 0);\n"
                "    return 0;\n}\n",
                encoding="utf-8",
            )
            c_exe = base / "c_exe"
            subprocess.run([clang_bin, "-std=c99", "-O2", "-Wextra", "-Werror", str(c_main), "-lm", "-o", str(c_exe)], check=True)
            subprocess.run([str(c_exe)], check=True)

        # Verify Go generated target + Go Lock Test pass gofmt AND go test!
        go_bin = shutil.which("go")
        gofmt_bin = shutil.which("gofmt")
        if gofmt_bin:
            fmt_out = subprocess.run([gofmt_bin, "-e", str(base / "gen.go")], text=True, capture_output=True, check=True)
            assert "package advpkg" in fmt_out.stdout
        if go_bin:
            go_dir = base / "gomod"
            go_dir.mkdir()
            (go_dir / "go.mod").write_text("module example.com/advpkg\n\ngo 1.21\n", encoding="utf-8")
            shutil.copy2(base / "gen.go", go_dir / "gen.go")
            shutil.copy2(base / "gen_lock_test.go", go_dir / "gen_lock_test.go")
            go_env = {**os.environ, "GOCACHE": _gocache_dir()}
            subprocess.run([go_bin, "test", "-count=1", "./..."], cwd=str(go_dir), env=go_env, check=True)
