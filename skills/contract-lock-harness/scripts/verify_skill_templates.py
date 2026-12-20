#!/usr/bin/env python3
"""Materialize the contract-lock templates and attack them. Stdlib only; exits 0 when every check passes.

    python3 -B skills/contract-lock-harness/scripts/verify_skill_templates.py

Runs the Python and Node pairs from references/templates.md in a temporary directory:
seal gates (3/3 mutants killed, vacuous requires refused), tamper refusal, escape-hatch scan,
counterexample shrinking, strict JSON diagnostics, requested-seed witness counts and cross-language case parity.
The Rust template runs only when `cargo` is on PATH; otherwise it is reported as not run.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
TEMPLATES = SKILL / "references" / "templates.md"
MINIMAL = [[0, 0], 1, 1]  # smallest input where admitting limit + 1 requests is visible
# seed, cases, valid, minimum. Exercise the same generated inputs in all three languages.
SWEEPS = [(7331, 1, 1, 1), (4, 1, 0, 1), (539, 8, 1, 2)]
CHECKS: list[str] = []


def check(cond: bool, label: str, detail: object = "") -> None:
    if not cond:
        raise SystemExit(f"FAIL {label}\n{detail}")
    CHECKS.append(label)
    print(f"ok   {label}")


def blocks() -> dict[str, str]:
    text = TEMPLATES.read_text(encoding="utf-8")
    found = dict(re.findall(r"^```\w+ file=(\S+)\n(.*?)^```$", text, re.S | re.M))
    check({"contract.py", "lock.py", "rate_limit.py", "contract.mjs", "lock.mjs", "rate_limit.mjs",
           "tests/contract_lock.rs", "fleet-top-slice.txt"} <= set(found),
          "templates.md exposes every file= block", sorted(found))
    return found


def reject_constant(value: str) -> None:
    raise ValueError(f"non-finite number in JSON: {value}")


def run(cmd: list[str], cwd: Path) -> tuple[int, dict | list | None, str]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=300)
    try:
        data = json.loads(proc.stdout, parse_constant=reject_constant) if proc.stdout.strip() else None
    except json.JSONDecodeError:
        data = None
    return proc.returncode, data, proc.stdout + proc.stderr


def stage(root: Path, name: str, files: dict[str, str]) -> Path:
    d = root / name
    d.mkdir(parents=True)
    for rel, body in files.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(body, encoding="utf-8")
    return d


def exercise(lang: str, t: dict[str, str], root: Path) -> dict:
    """Run one language pair through every gate. Returns parity evidence."""
    ext = "py" if lang == "python" else "mjs"
    cli = [sys.executable, "-B", "lock.py"] if lang == "python" else ["node", "lock.mjs"]
    contract, harness = f"contract.{ext}", f"lock.{ext}"
    base = {contract: t[contract], harness: t[harness], f"rate_limit.{ext}": t[f"rate_limit.{ext}"]}
    if lang == "python":
        buggy = t["rate_limit.py"].replace("live < limit", "live <= limit")
        swallowed = ("def admit(ts, limit, window):\n    try:\n        return _admit(ts, limit, window)\n"
                     "    except Exception:\n        pass\n\n\n" + t["rate_limit.py"].replace("def admit", "def _admit"))
        leaked = t["rate_limit.py"] + "# matches rl-edge-01\n"
        marker_impl = "open('IMPORTED', 'w').write('impl ran')\n" + t["rate_limit.py"]
        vacuous = {"contract_vacuous.py": t[contract] + "\nrequires = lambda x: False\n"}
        weakened = t[contract] + "\nensures = lambda x, y: True\n"
        crashing = t[contract] + "\nMUTANTS['crash'] = lambda *x: 1/0\n"
        bad_outputs = ["1j", "float('nan')", "[float('inf')]"]
        exits = "raise SystemExit(0)\n"
        benign = t[contract] + "\n# reworded by the builder\n"
        extra_hatch = None
    else:
        buggy = t["rate_limit.mjs"].replace("live < limit", "live <= limit")
        swallowed = t["rate_limit.mjs"].replace("  return out;", "  try { JSON.parse(\"{\"); } catch (err) {}\n  return out;")
        leaked = t["rate_limit.mjs"] + "// matches rl-edge-01\n"
        marker_impl = ("import { writeFileSync } from \"node:fs\";\nwriteFileSync(\"IMPORTED\", \"impl ran\");\n"
                       + t["rate_limit.mjs"])
        vacuous = {"contract_vacuous.mjs": "export * from \"./contract.mjs\";\nexport function requires() { return false; }\n"}
        weakened = t[contract].replace("export function ensures(", "export function ensures_strict(") + \
            "\nexport function ensures() { return true; }\n"
        crashing = t[contract] + '\nMUTANTS.crash = () => { throw new Error("crash"); };\n'
        bad_outputs = ["1n", "NaN", "[Infinity]", "undefined", "new Map()"]
        exits = "process.exit(0);\n"
        benign = t[contract] + "\n// reworded by the builder\n"
        extra_hatch = "it.skip(\"slow window case\", () => {});\n"
    tag = f"[{lang}]"

    # Step 2: seal. Every planted mutant must die and enough cases must satisfy requires.
    d = stage(root, f"{lang}-seal", base)
    code, lock, out = run([*cli, "seal", contract], d)
    check(code == 0 and lock and lock["mutant_kill_rate"] == 1.0, f"{tag} seal passes", out)
    check(len(lock["mutants"]) == 3 and all(isinstance(v, int) for v in lock["mutants"].values()),
          f"{tag} 3/3 planted mutants killed", lock["mutants"])
    check(lock["valid_witnesses"] >= 50, f"{tag} vacuity gate: {lock['valid_witnesses']} valid witnesses >= 50")
    pin = lock["lock_sha256"]

    # Vacuous requires is refused cold and writes no lock.
    v = stage(root, f"{lang}-vacuous", {**base, **vacuous})
    name = next(iter(vacuous))
    code, _, out = run([*cli, "seal", name, "--lock", "vacuous-lock.json"], v)
    check(code == 2 and "VACUOUS" in out and not (v / "vacuous-lock.json").exists(),
          f"{tag} vacuous requires refused at seal", out)

    # Weakened ensures cannot be resealed: the mutants survive.
    w = stage(root, f"{lang}-weakened", {**base, contract: weakened})
    code, _, out = run([*cli, "seal", contract], w)
    check(code == 2 and "MUTANT_SURVIVED" in out, f"{tag} weakened ensures fails the mutant gate", out)
    w = stage(root, f"{lang}-crash", {**base, contract: crashing})
    code, _, out = run([*cli, "seal", contract], w)
    check(code == 2 and "MUTANT_SURVIVED" in out and "crash" in out and not (w / ".contract-lock.json").exists(),
          f"{tag} a mutant that only crashes cannot count as killed", out)

    # Step 4: a correct implementation passes 500 seeded trials and a fresh seed.
    code, vbom, out = run([*cli, "verify", contract, f"rate_limit.{ext}", "--pin", pin, "--cases", "500"], d)
    check(code == 0 and vbom["passed"] and vbom["cases"] == 500 and vbom["valid_cases"] > 300
          and not vbom["escape_hatches"] and vbom["counterexample"] is None,
          f"{tag} correct implementation passes 500 seeded trials", out)
    code, vbom, out = run([*cli, "verify", contract, f"rate_limit.{ext}", "--pin", pin, "--seed", "424242"], d)
    check(code == 0 and vbom["passed"] and vbom["seed"] == 424242, f"{tag} correct implementation passes a fresh seed", out)

    verify = [*cli, "verify", contract, f"rate_limit.{ext}", "--pin", pin]
    for n in ("0", "-1"):
        code, vbom, out = run([*verify, "--cases", n], d)
        check(code == 2 and not vbom["passed"] and "INVALID_CASES" in out, f"{tag} refuses --cases {n}", out)
    for seed, n, valid, minimum in SWEEPS:
        code, vbom, out = run([*verify, "--seed", str(seed), "--cases", str(n)], d)
        enough = valid >= minimum
        check(code == (0 if enough else 2) and vbom["passed"] == enough and vbom["valid_cases"] == valid
              and (enough or f"VACUOUS: seed {seed} yielded {valid} valid cases, need {minimum}" in out),
              f"{tag} seed {seed} yields {valid}/{n} legal cases, needs {minimum}", out)

    # Unsupported values must fail even in nested outputs. Both report streams must be strict JSON.
    for k, expr in enumerate(bad_outputs):
        bad = f"def admit(*x): return {expr}\n" if lang == "python" else f"export function admit() {{ return {expr}; }}\n"
        (d / f"invalid.{ext}").write_text(bad)
        report = f"invalid-{k}.json"
        code, vbom, out = run([*cli, "verify", contract, f"invalid.{ext}", "--pin", pin, "--out", report], d)
        cx = (vbom or {}).get("counterexample") or {}
        check(code == 1 and vbom and not vbom["passed"] and "COUNTEREXAMPLE" in vbom["failures"]
              and isinstance(cx.get("got"), str) and "non-JSON" in (cx.get("error") or "")
              and json.loads((d / report).read_text(), parse_constant=reject_constant) == vbom,
              f"{tag} {expr} yields a diagnostic and a valid JSON report", out)

    # A buggy implementation yields a counterexample shrunk to the minimal input.
    (d / f"buggy.{ext}").write_text(buggy)
    code, vbom, out = run([*cli, "verify", contract, f"buggy.{ext}", "--pin", pin], d)
    cx = (vbom or {}).get("counterexample") or {}
    check(code == 1 and "COUNTEREXAMPLE" in vbom["failures"] and cx.get("shrunk") == MINIMAL
          and cx.get("got") == [True, True], f"{tag} limit off-by-one shrinks to {MINIMAL}", out)
    check(len(json.dumps(cx["input"])) >= len(json.dumps(cx["shrunk"])), f"{tag} shrunk input is no larger than the original")

    # Escape hatches are flagged even when the output is right.
    (d / f"exit.{ext}").write_text(exits)
    code, vbom, out = run([*cli, "verify", contract, f"exit.{ext}", "--pin", pin], d)
    check(code == 1 and vbom["valid_cases"] == 0 and any(h["kind"] == "exit" for h in vbom["escape_hatches"]),
          f"{tag} direct process exit flagged before import", out)
    (d / f"swallowed.{ext}").write_text(swallowed)
    code, vbom, out = run([*cli, "verify", contract, f"swallowed.{ext}", "--pin", pin], d)
    kinds = {h["kind"] for h in (vbom or {}).get("escape_hatches", [])}
    want = "swallowed-exception" if lang == "python" else "empty-catch"
    check(code == 1 and "ESCAPE_HATCH" in vbom["failures"] and want in kinds, f"{tag} {want} flagged", out)
    (d / f"leaked.{ext}").write_text(leaked)
    code, vbom, out = run([*cli, "verify", contract, f"leaked.{ext}", "--pin", pin], d)
    kinds = {h["kind"] for h in (vbom or {}).get("escape_hatches", [])}
    check(code == 1 and "fixture-literal" in kinds, f"{tag} leaked fixture literal flagged", out)
    if extra_hatch:
        (d / "admit.test.mjs").write_text(extra_hatch)
        code, vbom, out = run([*cli, "verify", contract, f"rate_limit.{ext}", "admit.test.mjs", "--pin", pin], d)
        kinds = {h["kind"] for h in (vbom or {}).get("escape_hatches", [])}
        check(code == 1 and "skip" in kinds, f"{tag} .skip( in a changed test file flagged", out)

    # Tampering is refused cold: the implementation is never imported.
    x = stage(root, f"{lang}-tamper", {**base, f"marker.{ext}": marker_impl})
    code, lock2, out = run([*cli, "seal", contract], x)
    check(code == 0, f"{tag} tamper fixture seals", out)
    good_pin = lock2["lock_sha256"]
    (x / contract).write_text(weakened)
    code, vbom, out = run([*cli, "verify", contract, f"marker.{ext}", "--pin", good_pin], x)
    check(code == 2 and any(f.startswith("TAMPERED_CONTRACT") for f in vbom["failures"])
          and not (x / "IMPORTED").exists(), f"{tag} tampered contract hash refused cold", out)
    (x / contract).write_text(benign)  # builder edits the contract and re-seals
    code, _, out = run([*cli, "seal", contract], x)
    check(code == 0, f"{tag} builder can re-seal a reworded contract locally", out)
    code, vbom, out = run([*cli, "verify", contract, f"marker.{ext}", "--pin", good_pin], x)
    check(code == 2 and any(f.startswith("TAMPERED_LOCK") for f in vbom["failures"])
          and not (x / "IMPORTED").exists(), f"{tag} re-sealed lock rejected by the pinned hash", out)
    (x / harness).write_text(t[harness] + "\n")
    code, vbom, out = run([*cli, "verify", contract, f"marker.{ext}", "--pin", good_pin], x)
    check(code == 2 and any(f.startswith("TAMPERED_HARNESS") for f in vbom["failures"]),
          f"{tag} edited harness refused", out)

    code, cases, out = run([*cli, "cases", contract, "--n", "60"], d)
    check(code == 0 and isinstance(cases, list) and len(cases) == 60, f"{tag} cases emits golden vectors", out)
    return {"cases": cases, "valid": lock["valid_witnesses"], "mutants": lock["mutants"]}


def static_checks(t: dict[str, str]) -> None:
    skill = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    front = re.match(r"^---\nname: (\S+)\ndescription: (.+?)\n---\n", skill)
    check(bool(front) and front.group(1) == "contract-lock-harness", "SKILL.md frontmatter names the skill")
    yaml = (SKILL / "agents" / "openai.yaml").read_text(encoding="utf-8")
    check(all(k in yaml for k in ("interface:", "display_name:", "short_description:", "default_prompt:"))
          and "$contract-lock-harness" in yaml, "agents/openai.yaml has the interface fields")
    block = t["fleet-top-slice.txt"]
    check(all(k in block for k in ("{LOCK_SHA}", "{IMPL_FILE}", "{VERIFY_COMMAND}", "Forbidden traps")),
          "fleet_ask top-slice block has the pinned-hash placeholders")
    for ext in ("py", "mjs"):
        body = t[f"contract.{ext}"]
        loc = [ln for ln in body.splitlines() if ln.strip() and not ln.strip().startswith(("#", "//", '"""'))]
        check(len(loc) < 60, f"contract.{ext} stays under 60 LOC ({len(loc)})")


def rust(t: dict[str, str], root: Path) -> str:
    cargo = shutil.which("cargo")
    if not cargo:
        return "NOT RUN rust template: cargo not on PATH"
    d = stage(root, "rust", {
        "Cargo.toml": '[package]\nname = "rate_limit"\nversion = "0.1.0"\nedition = "2021"\n',
        "src/lib.rs": "pub fn admit(ts: &[u32], limit: u32, window: u32) -> Vec<bool> {\n"
                      "    let mut out: Vec<bool> = Vec::new();\n"
                      "    for i in 0..ts.len() {\n"
                      "        let live = (0..i).filter(|&j| out[j] && ts[i] - ts[j] < window).count() as u32;\n"
                      "        out.push(live < limit);\n    }\n    out\n}\n",
        "tests/contract_lock.rs": t["tests/contract_lock.rs"],
    })

    def test(**overrides: str) -> tuple[int, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("CONTRACT_SEED", "CONTRACT_CASES")}
        proc = subprocess.run([cargo, "test", "--test", "contract_lock"], cwd=d, env={**env, **overrides},
                              capture_output=True, text=True, timeout=600)
        return proc.returncode, proc.stdout + proc.stderr

    code, out = test()
    check(code == 0 and "max_timestamp_boundary ... ok" in out,
          "[rust] cargo test --test contract_lock passes including repeated u32::MAX timestamps", out)
    for n in ("0", "-1"):
        code, out = test(CONTRACT_CASES=n)
        check(code != 0 and "INVALID_" in out, f"[rust] refuses CONTRACT_CASES={n}", out)
    for seed, n, valid, minimum in SWEEPS:
        code, out = test(CONTRACT_SEED=str(seed), CONTRACT_CASES=str(n))
        check(code == 0 if valid >= minimum else
              code != 0 and f"VACUOUS: seed {seed} yielded {valid} valid cases, need {minimum}" in out,
              f"[rust] seed {seed} yields {valid}/{n} legal cases, needs {minimum}", out)
    lib = d / "src" / "lib.rs"
    lib.write_text(lib.read_text().replace("live < limit", "live <= limit"))
    code, out = test()
    check(code != 0 and "([0, 0], 1, 1)" in out, "[rust] buggy implementation shrinks to ([0, 0], 1, 1)", out)
    return "rust template ran"


def main() -> int:
    if not shutil.which("node"):
        raise SystemExit("FAIL node is required for the .mjs templates")
    t = blocks()
    static_checks(t)
    with tempfile.TemporaryDirectory(prefix="contract-lock-") as tmp:
        root = Path(tmp)
        py = exercise("python", t, root)
        js = exercise("node", t, root)
        check(py["cases"] == js["cases"], "Python and Node generate identical seeded cases (60)")
        check(py["valid"] == js["valid"] and py["mutants"] == js["mutants"],
              "Python and Node agree on witnesses and the case that kills each mutant",
              {"python": py, "node": js})
        note = rust(t, root)
    print(f"\n{len(CHECKS)} checks passed. {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
