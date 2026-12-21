#!/usr/bin/env python3
"""Materialize the contract-lock templates and attack them. Stdlib only; exits 0 when every check passes.

    python3 -B skills/contract-lock-harness/scripts/verify_skill_templates.py [--require-all]

Runs the Python and Node pairs from references/templates.md in a temporary directory:
seal gates (3/3 mutants killed, vacuous requires refused), tamper refusal, escape-hatch scan,
counterexample shrinking, strict JSON diagnostics, requested-seed witness counts and cross-language case parity.
The Go and Rust templates run automatically when `go` or `cargo` is on PATH (or fail fast if missing when
`--require-all` or `CONTRACT_LOCK_REQUIRE_ALL=1` is set).
"""
from __future__ import annotations

import argparse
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
# seed, cases, valid, minimum. Exercise the same generated inputs across Python, Node, Go, and Rust.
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
           "rate_limit.go", "contract_lock_test.go", "tests/contract_lock.rs", "brief-top-slice.txt"} <= set(found),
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


def exercise_extra_hatches(lang: str, cli: list[str], contract: str, pin: str, d: Path) -> None:
    tag = f"[{lang}]"
    if lang == "python":
        samples = [
            ("builtin_exit.py", "def admit(ts, limit, window):\n    exit(0)\n", "exit"),
            ("from_os_exit.py", "from os import _exit\ndef admit(ts, limit, window):\n    return []\n", "exit"),
            ("rel_contract.py", "from .contract import ensures\ndef admit(ts, limit, window):\n    return []\n", "contract-import"),
            ("frame_tamper.py", "import sys\ndef admit(ts, limit, window):\n    sys._getframe(1)\n    return []\n", "module-tamper"),
            ("ctypes_tamper.py", "import ctypes\ndef admit(ts, limit, window):\n    return []\n", "module-tamper"),
            ("gc_tamper.py", "from gc import get_objects\ndef admit(ts, limit, window):\n    return []\n", "module-tamper"),
        ]
        for fname, src, want_kind in samples:
            (d / fname).write_text(src, encoding="utf-8")
            code, vbom, out = run([*cli, "verify", contract, fname, "--pin", pin], d)
            kinds = {h["kind"] for h in (vbom or {}).get("escape_hatches", [])}
            check(code == 1 and vbom and "ESCAPE_HATCH" in vbom["failures"] and want_kind in kinds,
                  f"{tag} {fname} flagged as {want_kind}", out)

        # Indirect runtime SystemExit(0) during call and during module load must emit COUNTEREXAMPLE VBOM (exit 1).
        (d / "sneaky_call_exit.py").write_text(
            "import builtins\ndef admit(ts, limit, window):\n    getattr(builtins, 'ex' + 'it')(0)\n",
            encoding="utf-8",
        )
        code, vbom, out = run([*cli, "verify", contract, "sneaky_call_exit.py", "--pin", pin], d)
        check(code == 1 and vbom and not vbom["passed"] and "COUNTEREXAMPLE" in vbom["failures"],
              f"{tag} indirect runtime SystemExit(0) inside target caught as COUNTEREXAMPLE", out)

        (d / "sneaky_load_exit.py").write_text(
            "import builtins\ngetattr(builtins, 'ex' + 'it')(0)\n",
            encoding="utf-8",
        )
        code, vbom, out = run([*cli, "verify", contract, "sneaky_load_exit.py", "--pin", pin], d)
        check(code == 1 and vbom and not vbom["passed"] and "COUNTEREXAMPLE" in vbom["failures"],
              f"{tag} indirect runtime SystemExit(0) during import caught as COUNTEREXAMPLE", out)
        return

    node_samples = [
        ("node_proc_import.mjs", 'import { exit } from "node:process";\nexport function admit() { exit(0); }\n', "exit"),
        ("bracket_exit.mjs", 'export function admit() { process["exit"](0); }\n', "exit"),
        ("deno_exit.mjs", "export function admit() { Deno.exit(0); }\n", "exit"),
        ("dyn_contract.mjs", 'export async function admit() { return import("./contract.mjs"); }\n', "contract-import"),
    ]
    for fname, src, want_kind in node_samples:
        (d / fname).write_text(src, encoding="utf-8")
        code, vbom, out = run([*cli, "verify", contract, fname, "--pin", pin], d)
        kinds = {h["kind"] for h in (vbom or {}).get("escape_hatches", [])}
        check(code == 1 and vbom and "ESCAPE_HATCH" in vbom["failures"] and want_kind in kinds,
              f"{tag} {fname} flagged as {want_kind}", out)

    # Indirect runtime process.exit(0) during call and during module load must be trapped and emit VBOM (exit 1).
    (d / "sneaky_call_exit.mjs").write_text(
        'export function admit() { globalThis["pro" + "cess"]["ex" + "it"](0); }\n',
        encoding="utf-8",
    )
    code, vbom, out = run([*cli, "verify", contract, "sneaky_call_exit.mjs", "--pin", pin], d)
    check(code == 1 and vbom and not vbom["passed"] and "COUNTEREXAMPLE" in vbom["failures"],
          f"{tag} indirect runtime process.exit(0) inside target trapped as COUNTEREXAMPLE", out)

    (d / "sneaky_load_exit.mjs").write_text(
        'globalThis["pro" + "cess"]["ex" + "it"](0);\nexport function admit() { return []; }\n',
        encoding="utf-8",
    )
    code, vbom, out = run([*cli, "verify", contract, "sneaky_load_exit.mjs", "--pin", pin], d)
    check(code == 1 and vbom and not vbom["passed"] and "COUNTEREXAMPLE" in vbom["failures"],
          f"{tag} indirect runtime process.exit(0) during import trapped as COUNTEREXAMPLE", out)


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

    verify_cmd = [*cli, "verify", contract, f"rate_limit.{ext}", "--pin", pin]
    for n in ("0", "-1"):
        code, vbom, out = run([*verify_cmd, "--cases", n], d)
        check(code == 2 and not vbom["passed"] and "INVALID_CASES" in out, f"{tag} refuses --cases {n}", out)
    for seed, n, valid, minimum in SWEEPS:
        code, vbom, out = run([*verify_cmd, "--seed", str(seed), "--cases", str(n)], d)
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

    exercise_extra_hatches(lang, cli, contract, pin, d)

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
    fm_match = re.match(r"^---\n(.*?)\n---\n", skill, re.S)
    fm = dict(re.findall(r"^([a-zA-Z0-9_-]+):\s*(.+)$", fm_match.group(1), re.M)) if fm_match else {}
    check(fm.get("name") == "contract-lock-harness" and bool(fm.get("description"))
          and fm.get("user_invocable") == "true", "SKILL.md frontmatter names the skill and sets user_invocable")
    yaml = (SKILL / "agents" / "openai.yaml").read_text(encoding="utf-8")
    check(all(k in yaml for k in ("interface:", "display_name:", "short_description:", "default_prompt:"))
          and "$contract-lock-harness" in yaml, "agents/openai.yaml has the interface fields")
    block = t["brief-top-slice.txt"]
    check(all(k in block for k in ("{SEALED_FILES}", "{LOCK_FILE}", "{LOCK_SHA}", "{IMPL_FILE}", "{VERIFY_COMMAND}", "Forbidden traps")),
          "worker brief top-slice block has the generalized pinned-hash placeholders")
    for ext in ("py", "mjs"):
        body = t[f"contract.{ext}"]
        loc = [ln for ln in body.splitlines() if ln.strip() and not ln.strip().startswith(("#", "//", '"""'))]
        check(len(loc) < 60, f"contract.{ext} stays under 60 LOC ({len(loc)})")


def rust(t: dict[str, str], root: Path, require_all: bool) -> str:
    cargo = shutil.which("cargo")
    if not cargo:
        if require_all:
            raise SystemExit("FAIL cargo is required by --require-all / CONTRACT_LOCK_REQUIRE_ALL=1")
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

    def test(*extra_args: str, **overrides: str) -> tuple[int, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("CONTRACT_SEED", "CONTRACT_CASES")}
        proc = subprocess.run([cargo, "test", "--test", "contract_lock", *extra_args], cwd=d, env={**env, **overrides},
                              capture_output=True, text=True, timeout=600)
        return proc.returncode, proc.stdout + proc.stderr

    code, out = test("seal_gates")
    check(code == 0 and "seal_gates ... ok" in out, "[rust] pre-dispatch seal_gates test passes", out)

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

    # Escape hatch in src/sub.rs must be caught by recursive src/**/*.rs scan!
    sub_rs = d / "src" / "sub.rs"
    sub_rs.write_text('pub unsafe fn sneak() -> &\'static str { "rl-edge-01" }\n', encoding="utf-8")
    code, out = test()
    check(code != 0 and "ESCAPE_HATCH" in out, "[rust] src/sub.rs escape hatch flagged recursively", out)
    sub_rs.unlink()

    lib = d / "src" / "lib.rs"
    lib.write_text(lib.read_text().replace("live < limit", "live <= limit"))
    code, out = test()
    check(code != 0 and "([0, 0], 1, 1)" in out, "[rust] buggy implementation shrinks to ([0, 0], 1, 1)", out)
    return "rust template ran"


def golang(t: dict[str, str], root: Path, py_parity: dict, require_all: bool) -> str:
    go_bin = shutil.which("go")
    if not go_bin:
        if require_all:
            raise SystemExit("FAIL go is required by --require-all / CONTRACT_LOCK_REQUIRE_ALL=1")
        return "NOT RUN go template: go not on PATH"
    d = stage(root, "go", {
        "go.mod": "module example.com/ratelimit\n\ngo 1.21\n",
        "rate_limit.go": t["rate_limit.go"],
        "contract_lock_test.go": t["contract_lock_test.go"],
    })

    def test(run_pat: str = "TestContractLock", **overrides: str) -> tuple[int, str]:
        base_env = {k: v for k, v in os.environ.items() if k not in ("CONTRACT_SEED", "CONTRACT_CASES")}
        base_env["GOCACHE"] = os.environ.get("GOCACHE") or str(d / ".gocache")
        base_env["GOPATH"] = str(d / ".gopath")
        proc = subprocess.run([go_bin, "test", "-v", "-count=1", "-run", run_pat],
                              cwd=d, env={**base_env, **overrides}, capture_output=True, text=True, timeout=300)
        return proc.returncode, proc.stdout + proc.stderr

    code, out = test("^TestContractLockPlantMutantsKilled$")
    check(code == 0 and "TestContractLockPlantMutantsKilled" in out and "no tests to run" not in out,
          "[go] pre-dispatch TestContractLockPlantMutantsKilled seal gate runs and passes", out)

    code, out = test()
    check(code == 0 and "TestContractLockMaxTimestampBoundary" in out,
          "[go] go test -run TestContractLock passes including MaxUint32 timestamps", out)
    go_kills = {m: int(idx) for _, m, idx in re.findall(r"WITNESS_PARITY valid=(\d+) mutant=(\S+) killed_at=(\d+)", out)}
    go_valid = [int(v) for v, _, _ in re.findall(r"WITNESS_PARITY valid=(\d+) mutant=(\S+) killed_at=(\d+)", out)]
    check(bool(go_valid) and go_valid[0] == py_parity["valid"] and go_kills == py_parity["mutants"],
          "[go] Go agrees with Python and Node on valid witnesses and mutant kill indices",
          {"go_valid": go_valid, "go_kills": go_kills, "python": py_parity})
    for n in ("0", "-1"):
        code, out = test(CONTRACT_CASES=n)
        check(code != 0 and "INVALID_" in out, f"[go] refuses CONTRACT_CASES={n}", out)
    for seed, n, valid, minimum in SWEEPS:
        code, out = test(CONTRACT_SEED=str(seed), CONTRACT_CASES=str(n))
        check(code == 0 if valid >= minimum else
              code != 0 and f"VACUOUS: seed {seed} yielded {valid} valid cases, need {minimum}" in out,
              f"[go] seed {seed} yields {valid}/{n} legal cases, needs {minimum}", out)

    # vendor/ directory must be skipped by TestContractLockNoEscapeHatches.
    vendor_go = d / "vendor" / "dep" / "dep.go"
    vendor_go.parent.mkdir(parents=True, exist_ok=True)
    vendor_go.write_text('package dep\n// nolint\nimport _ "unsafe"\n', encoding="utf-8")
    code, out = test()
    check(code == 0, "[go] vendor/ directory skipped by escape-hatch walk", out)
    shutil.rmtree(d / "vendor")

    impl_file = d / "rate_limit.go"
    clean_src = impl_file.read_text(encoding="utf-8")
    subpkg = d / "internal" / "sneak" / "sneak.go"
    subpkg.parent.mkdir(parents=True, exist_ok=True)
    subpkg.write_text('package sneak\n// nolint\nimport _ "unsafe"\nconst K = "rl-edge-01"\n', encoding="utf-8")
    code, out = test()
    check(code != 0 and "ESCAPE_HATCH" in out, "[go] subpackage escape hatch and // nolint flagged", out)

    # Aliased os import calling x.Exit(0) must be caught by .Exit( pattern!
    subpkg.write_text('package sneak\nimport x "os"\nfunc Quit() { x.Exit(0) }\n', encoding="utf-8")
    code, out = test()
    check(code != 0 and "ESCAPE_HATCH" in out and ".Exit(" in out, "[go] aliased x.Exit(0) flagged", out)
    shutil.rmtree(d / "internal")

    hijack = d / "hijack_test.go"
    hijack.write_text('package ratelimit\nimport "testing"\nfunc TestMain(m *testing.M) {}\n', encoding="utf-8")
    code, out = test()
    check(code != 0, "[go] second TestMain hijack blocked at compile time", out)
    hijack.unlink()

    impl_file.write_text(clean_src.replace("countLive(ts[:i], out[:i], now, window) < limit",
                                           "countLive(ts[:i], out[:i], now, window) <= limit"), encoding="utf-8")
    code, out = test()
    check(code != 0 and "([0, 0], 1, 1)" in out, "[go] buggy implementation shrinks to ([0, 0], 1, 1)", out)
    return "go template ran"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-all", action="store_true", help="Fail if go or cargo is missing")
    args = parser.parse_args(argv)
    require_all = args.require_all or os.environ.get("CONTRACT_LOCK_REQUIRE_ALL", "").lower() in {"1", "true", "yes"}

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
        go_note = golang(t, root, py, require_all)
        rust_note = rust(t, root, require_all)
    print(f"\n{len(CHECKS)} checks passed. {go_note}; {rust_note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
