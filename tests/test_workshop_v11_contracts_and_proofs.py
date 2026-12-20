"""Reproducible contract, finite proof and repair checks with real local targets."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

from tests.test_domain_neutrality import (
    REPO_ROOT, _REPO_WIDE_ENCODED_WORDS, _V6_EXTRA_ENCODED_WORDS, _compile_word_regex,
)
from workshop.cegis_repair import VerifiedEdgePolicy, cegis_repair_policy
from workshop.contract_lock import (
    ContractSpec, ContractTamperError, ContractVacuityError, SubprocessTarget,
    WeakContractError, scan_impl_escape_hatches, seal_contract,
    shrink_counterexample, verify_contract,
)
from workshop.rule_prover import (
    CellSpace, CellSpaceOverflowError, FeatureAxis, MonotoneSpec, PolicyProofCertificate,
    extract_thresholds_from_rules, prove_policy,
)


ORDER = ("ALLOW", "REVIEW", "STOP")
CONTRACT = """
CONTRACT_ID = 'increment-v1'
FIXTURE_FORBIDDEN_LITERALS = ('row-739', '987654')
EDGE_CASES = ({'n': 123, 'extra': 'edge'},)
def requires(case):
    return type(case.get('n')) is int and case['n'] >= 0
def ensures(case, output):
    return (output == case['n'] + 1, 'successor')
def generate_case(rng, index):
    return {'n': index - 2, 'extra': rng.randrange(100)}
MUTANTS = {'zero': lambda c: c['n'] + int(c['n'] != 0),
           'late': lambda c: c['n'] + int(c['n'] != 5),
           'decrement': lambda c: c['n'] - 1}
"""


def successor(case):
    return case["n"] + 1


def digest(data, key):
    fields = dict(data)
    del fields[key]
    raw = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class DomainTests(unittest.TestCase):
    def test_strict_vocabulary(self):
        pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
        for path in (Path(__file__), REPO_ROOT / "workshop/contract_lock.py",
                     REPO_ROOT / "workshop/rule_prover.py", REPO_ROOT / "workshop/cegis_repair.py"):
            with self.subTest(path.name):
                self.assertIsNone(pattern.search(path.read_text(encoding="utf-8")))


class ContractTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.contract = self.root / "spec.py"
        self.lock = self.root / "sealed.json"
        self.impl = self.root / "candidate.py"
        self.contract.write_text(CONTRACT)
        self.impl.write_text("def solve(case):\n    return case['n'] + 1\n")

    def verify(self, target=successor):
        return verify_contract(self.lock, self.contract, target, [self.impl], num_trials=10)

    def cli(self, mode, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "workshop.contract_lock", mode, str(self.contract),
             "--lock", str(self.lock), *args], capture_output=True, text=True, cwd=REPO_ROOT,
        )

    def test_repeatable_manifest_and_bom(self):
        manifest = seal_contract(self.contract, self.lock)
        self.assertEqual(manifest.valid_witnesses, 248)
        self.assertEqual(manifest.mutant_kills, {"zero": 2, "late": 7, "decrement": 2})
        self.assertEqual(manifest.file_hashes["spec.py"], hashlib.sha256(self.contract.read_bytes()).hexdigest())
        original = self.lock.read_bytes()
        self.assertEqual(manifest.seal_sha256, digest(json.loads(original), "seal_sha256"))
        seal_contract(self.contract, self.lock)
        self.assertEqual(self.lock.read_bytes(), original)
        bom = self.verify()
        self.assertTrue(bom.passed)
        self.assertGreaterEqual(bom.valid_witnesses, 8)
        self.assertEqual(bom.mutants_verified, 3)
        self.assertEqual(bom.escape_hatches, ())
        self.assertEqual(bom.vbom_sha256, digest(bom.to_dict(), "vbom_sha256"))
        self.assertEqual(bom, self.verify())

    def test_vacuous_or_weak_contract_cannot_publish(self):
        with self.assertRaises(ContractVacuityError):
            seal_contract(self.contract, self.lock, num_trials=51)
        self.contract.write_text(CONTRACT + "\nMUTANTS['correct'] = lambda c: c['n'] + 1\n")
        with self.assertRaisesRegex(WeakContractError, "correct"):
            seal_contract(self.contract, self.lock)
        self.contract.write_text(CONTRACT + "\nMUTANTS = {}\n")
        with self.assertRaises(WeakContractError):
            seal_contract(self.contract, self.lock)
        self.assertFalse(self.lock.exists())

    def test_invalid_contract_and_parameters(self):
        for key in ("num_trials", "min_valid_witnesses", "seed"):
            with self.subTest(key), self.assertRaises(ValueError):
                seal_contract(self.contract, self.lock, **{key: True})
        for invalid in (True, math.nan, math.inf, 0):
            with self.assertRaises(ValueError):
                SubprocessTarget(["command"], timeout=invalid)
        for code in ("requires = lambda c: 1", "ensures = lambda c, y: (0, 'bad')"):
            self.contract.write_text(CONTRACT + code)
            with self.assertRaises(ValueError):
                seal_contract(self.contract, self.lock)

    def test_mutants_need_a_returned_value_rejected_by_ensures(self):
        for predicate, mutant in [
            ("True", "1 / 0"), ("True", "float('nan')"), ("1 / 0", "1"),
        ]:
            with self.subTest(predicate=predicate, mutant=mutant):
                self.contract.write_text(CONTRACT + f"ensures = lambda c, y: {predicate}\n"
                                         + f"MUTANTS = {{'broken': lambda c: {mutant}}}\n")
                with self.assertRaisesRegex(WeakContractError, "broken"):
                    seal_contract(self.contract, self.lock)
                self.assertFalse(self.lock.exists())
        self.contract.write_text(CONTRACT + "MUTANTS = {'sometimes': lambda c: 1 // c['n']}\n")
        self.assertEqual(seal_contract(self.contract, self.lock).mutant_kills, {"sometimes": 3})

    def test_in_memory_contract_and_zero_valid_verification(self):
        spec = ContractSpec("echo", lambda x: x >= 10, lambda x, y: x == y,
                            lambda rng, i: i, {"off": lambda x: x - 1})
        seal_contract(spec, self.lock)
        self.assertTrue(verify_contract(self.lock, spec, lambda x: x, [self.impl]).passed)
        with self.assertRaises(ContractVacuityError):
            verify_contract(self.lock, spec, lambda x: x, [self.impl], num_trials=2)
        with self.assertRaises(ContractTamperError):
            verify_contract(self.lock, replace(spec, ensures=lambda x, y: True), successor, [self.impl])

    def test_fileless_mutants_remain_binding_after_sealing(self):
        class Offset:
            delta = 1

            def correct(self, x, y):
                return x + self.delta == y

        rule = Offset()
        spec = ContractSpec("offset", lambda x: True, rule.correct, lambda rng, i: i,
                            {"identity": lambda x: x})
        seal_contract(spec, self.lock)
        rule.delta = 0
        with self.assertRaises(ContractTamperError):
            verify_contract(self.lock, spec, lambda x: x, [self.impl])
        with self.assertRaises(TypeError):
            del spec.mutants["identity"]

    def test_file_contract_replays_calibration_before_calling_target(self):
        # A valid manifest checksum does not establish the recorded kill index.
        data = seal_contract(self.contract, self.lock).to_dict()
        data["mutant_kills"]["late"] = 2
        data["seal_sha256"] = digest(data, "seal_sha256")
        self.lock.write_text(json.dumps(data))
        calls = []
        with self.assertRaisesRegex(ContractTamperError, "calibration changed"):
            self.verify(calls.append)
        self.assertEqual(calls, [])

    def test_stdlib_precedence_and_local_helper_binding(self):
        (self.root / "fractions.py").write_text("raise RuntimeError('unexpected local import')\n")
        helper = self.root / "local_constant.py"
        helper.write_text("STEP = 1\n")
        (self.root / "local_rule.py").write_text(
            "from importlib import import_module\nSTEP = import_module('local_constant').STEP\n"
        )
        self.contract.write_text(
            "from fractions import Fraction\nfrom local_rule import STEP\n" + CONTRACT
            + "ensures = lambda c, y: y == c['n'] + Fraction(STEP)\n"
        )
        sealed = self.cli("seal")
        self.assertEqual(sealed.returncode, 0, sealed.stderr)
        self.assertEqual(set(json.loads(sealed.stdout)["file_hashes"]),
                         {"spec.py", "local_constant.py", "local_rule.py"})
        self.assertTrue(self.verify().passed)
        helper.write_text("raise RuntimeError('changed helper executed')\n")
        with self.assertRaisesRegex(ContractTamperError, "changed input"):
            self.verify()

    def test_changed_missing_or_replaced_input_rejected_before_execution(self):
        extra = self.root / "limits.json"
        extra.write_text("[5]")
        seal_contract(self.contract, self.lock, contract_paths=[extra])
        self.assertTrue(self.verify().passed)
        for change in ("[6]", None):
            if change is None:
                extra.unlink()
            else:
                extra.write_text(change)
            with self.assertRaises(ContractTamperError):
                self.verify()
        extra.write_text("[5]")
        self.contract.write_text("raise RuntimeError('changed module executed')\n")
        with self.assertRaises(ContractTamperError):
            self.verify()
        self.contract.write_text(CONTRACT)
        data = json.loads(self.lock.read_text())
        data["valid_witnesses"] = 1
        self.lock.write_text(json.dumps(data))
        with self.assertRaises(ContractTamperError):
            self.verify()
        self.lock.unlink()
        with self.assertRaises(ContractTamperError):
            self.verify()

    def test_failures_shrink_valid_cases_and_preserve_observations(self):
        seal_contract(self.contract, self.lock)

        def bad(case):
            n = case.pop("n")
            return n if n >= 7 else n + 1

        bom = self.verify(bad)
        self.assertFalse(bom.passed)
        self.assertEqual(bom.minimal_counterexample, {"n": 7})
        self.assertEqual(bom.violated_clause, "successor")
        self.assertEqual(bom.observed_output, 7)
        self.assertEqual(bom.vbom_sha256, digest(bom.to_dict(), "vbom_sha256"))
        raised = self.verify(lambda c: 1 // 0)
        self.assertFalse(raised.passed)
        self.assertIn("ZeroDivisionError", raised.violated_clause)
        self.assertEqual(raised.minimal_counterexample, {"n": 0})
        self.assertFalse(self.verify(lambda c: math.nan).passed)

    def test_only_plain_json_reaches_ensures_and_the_report(self):
        class FakeInt(int):
            def __eq__(self, other):
                return True

        seal_contract(self.contract, self.lock)
        bom = self.verify(lambda c: FakeInt(-1))
        self.assertFalse(bom.passed)
        self.assertEqual(bom.violated_clause, "successor")
        self.assertIs(type(bom.observed_output), int)
        self.assertEqual(bom.observed_output, -1)
        for value in (1j, math.nan, math.inf, -math.inf, {"nested": [math.inf]}):
            with self.subTest(value=value):
                failure = self.verify(lambda c: value)
                self.assertFalse(failure.passed)
                self.assertIsNone(failure.observed_output)
                self.assertEqual(failure.vbom_sha256, digest(failure.to_dict(), "vbom_sha256"))

    def test_target_control_exceptions_are_failures_except_interrupt(self):
        seal_contract(self.contract, self.lock)
        for exc in (SystemExit(0), GeneratorExit(), KeyboardInterrupt()):
            def stop(case):
                raise exc

            if isinstance(exc, KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.verify(stop)
            else:
                bom = self.verify(stop)
                self.assertFalse(bom.passed)
                self.assertIn(type(exc).__name__, bom.violated_clause)

    def test_scan_process_control_and_module_access(self):
        self.impl.write_text("raise SystemExit(0)\nsys.exit(0)\nos._exit(0)\nsys.modules.clear()\n"
                             "# sys.exit(0)\ns = 'sys.modules'\n")
        js = self.root / "other.mjs"
        js.write_text("process.exit(0) // process.exit(0)\nconst s = 'process.exit(0)'\n")
        self.assertCountEqual([f.detail for f in scan_impl_escape_hatches([self.impl, js])],
                              ["SystemExit", "sys.exit", "os._exit", "sys.modules", "process.exit"])

    def test_python_scan_blocks_before_target_and_ignores_plain_comments(self):
        seal_contract(self.contract, self.lock)
        self.impl.write_text("""\
@pytest.mark.skip
@unittest.skip('disabled')
def work():
    pytest.xfail()
    try:
        return "prefix-row-739"  # type: ignore
    except Exception:
        return 987_654
    except:
        ...
    except ValueError:
        pass
""")
        calls = []
        bom = self.verify(calls.append)
        self.assertFalse(bom.passed)
        self.assertEqual(calls, [])
        findings = [(f.kind, f.line) for f in bom.escape_hatches]
        self.assertEqual(findings, [
            ("test_skip", 1), ("test_skip", 2), ("test_skip", 4),
            ("forbidden_literal", 6), ("suppression", 6), ("silent_exception", 7),
            ("forbidden_literal", 8), ("silent_exception", 9), ("silent_exception", 11),
        ])
        self.impl.write_text("""\
# row-739 in a plain comment
try:
    s = 'pytest.mark.skip()'
except Exception:
    report()
    raise
""")
        self.assertTrue(self.verify().passed)

    def test_foreign_tokens(self):
        paths = []
        for name, source in [
            ("one.js", "it.skip('row-739', fn); // eslint-disable-next-line"),
            ("two.mjs", "const n = 987654; /* @ts-ignore */"),
            ("three.ts", "// @ts-expect-error\nconst ok = 'abc';"),
            ("four.rs", "#[ignore]\nfn sample() {}"),
        ]:
            path = self.root / name
            path.write_text(source)
            paths.append(path)
        findings = scan_impl_escape_hatches(paths, ("row-739", "987654", "abc"))
        self.assertCountEqual([f.kind for f in findings],
                              ["test_skip"] * 2 + ["suppression"] * 3 + ["forbidden_literal"] * 2)

    def test_real_subprocess_stdio_and_argv(self):
        self.impl.write_text("""\
import json, sys
data = json.loads(sys.argv[1] if len(sys.argv) > 1 else sys.stdin.read())
print(json.dumps({"output": data["case"]["n"] + 1}))
""")
        cmd = [sys.executable, "-B", str(self.impl)]
        self.assertEqual(SubprocessTarget(cmd, use_argv=True)({"n": 9}), 10)
        seal_contract(self.contract, self.lock)
        bom = verify_contract(self.lock, self.contract, cmd, [self.impl], num_trials=4)
        self.assertTrue(bom.passed)
        invalid = SubprocessTarget([sys.executable, "-c", "print('{}')"])
        with self.assertRaises(ValueError):
            invalid({})

    def test_cli_seal_verify_and_failure_status(self):
        sealed = self.cli("seal")
        self.assertEqual(sealed.returncode, 0, sealed.stderr)
        self.assertEqual(json.loads(sealed.stdout)["contract_id"], "increment-v1")
        flags = ("--impl", str(self.impl), "--target", f"{self.impl}:solve", "--trials", "10")
        verified = self.cli("verify", *flags)
        self.assertEqual(verified.returncode, 0, verified.stderr)
        self.assertTrue(json.loads(verified.stdout)["passed"])
        self.impl.write_text("def solve(case): return case['n']\n")
        failed = self.cli("verify", *flags)
        self.assertNotEqual(failed.returncode, 0)
        self.assertFalse(json.loads(failed.stdout)["passed"])

    def test_bad_pin_refuses_before_importing_either_file(self):
        marker = self.root / "imported"
        record = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        self.contract.write_text(record + CONTRACT)
        self.impl.write_text(record + self.impl.read_text())
        seal_contract(self.contract, self.lock)
        marker.unlink()
        result = self.cli("verify", "--pin", "0" * 64, "--impl", str(self.impl),
                          "--target", f"{self.impl}:solve")
        self.assertEqual(result.returncode, 2)
        self.assertIn("pinned", result.stderr)
        self.assertFalse(marker.exists())

    def test_report_cannot_overwrite_a_sealed_input(self):
        helper = self.root / "constants.json"
        helper.write_text("[3]")
        seal_contract(self.contract, self.lock, contract_paths=[helper])
        result = self.cli("verify", "--impl", str(self.impl), "--target", f"{self.impl}:solve",
                          "--out", str(helper), "--cases", "4")
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertIn("cannot overwrite", result.stderr)
        self.assertEqual(helper.read_text(), "[3]")

    def test_new_lock_and_report_directories(self):
        self.lock = self.root / "locks" / "contract.json"
        report = self.root / "reports" / "run.json"
        sealed = self.cli("seal")
        self.assertEqual(sealed.returncode, 0, sealed.stderr)
        result = self.cli("verify", "--impl", str(self.impl), "--target", f"{self.impl}:solve",
                          "--pin", json.loads(sealed.stdout)["seal_sha256"], "--cases", "4",
                          "--out", str(report))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), json.loads(report.read_text()))

    def test_explicit_unpack_and_hand_worked_examples(self):
        self.contract.write_text("""
UNPACK_ARGS = True
def requires(x): return True
def ensures(x, y): return y == sum(x)
def generate_case(rng, index): return (index, 1)
MUTANTS = {'wrong': lambda a, b: a - b}
""")
        seal_contract(self.contract, self.lock)
        self.assertTrue(self.verify(lambda a, b: a + b).passed)
        self.contract.write_text(CONTRACT + "UNPACK_ARGS = False\nEXAMPLES = {'one': ({'n': 1}, 2)}")
        seal_contract(self.contract, self.lock)
        self.assertTrue(self.verify().passed)
        self.contract.write_text(CONTRACT + "UNPACK_ARGS = False\nEXAMPLES = {'one': ({'n': 1}, 9)}")
        with self.assertRaisesRegex(WeakContractError, "one"):
            seal_contract(self.contract, self.lock)

    def test_python_file_runs_in_isolated_child_and_early_exit_never_passes(self):
        seal_contract(self.contract, self.lock)
        flags = ("--impl", str(self.impl), "--target", f"{self.impl}:solve", "--cases", "4")
        self.impl.write_text("import sys\nassert sys.flags.isolated\n" + self.impl.read_text())
        result = self.cli("verify", *flags)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.impl.write_text("raise SystemExit(0)\n")
        blocked = self.cli("verify", *flags)
        self.assertEqual(blocked.returncode, 1)
        self.assertEqual(json.loads(blocked.stdout)["violated_clause"], "escape_hatches")
        # An exit in a dependency outside the scan still yields an empty child response.
        (self.root / "early_stop.py").write_text("import os\nos._exit(0)\n")
        self.impl.write_text("import early_stop\n")
        exited = self.cli("verify", *flags)
        self.assertEqual(exited.returncode, 1, exited.stderr)
        failure = json.loads(exited.stdout)
        self.assertFalse(failure["passed"])
        self.assertIn("JSONDecodeError", failure["violated_clause"])

    def test_documented_skill_commands_and_requested_seed_witnesses(self):
        skill = REPO_ROOT / "skills/contract-lock-harness"
        text = (skill / "references/templates.md").read_text()
        for name in ("contract.py", "rate_limit.py"):
            block = re.search(rf"^```python file={re.escape(name)}\n(.*?)^```$", text, re.M | re.S)
            (self.root / name).write_text(block[1])
        seal, verify = re.findall(r"^python3 -m workshop\.contract_lock .+$",
                                  (skill / "SKILL.md").read_text(), re.M)

        def run(command, status=0):
            proc = subprocess.run([sys.executable, "-B", *shlex.split(command)[1:]], cwd=self.root,
                                  env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, status, proc.stdout + proc.stderr)
            return json.loads(proc.stdout)

        manifest = run(seal)
        self.assertEqual(manifest["contract_id"], "contract")
        self.assertEqual((manifest["seed"], manifest["num_trials"]), (7331, 1000))
        self.assertEqual(manifest["seal_sha256"], manifest["lock_sha256"])
        verify = verify.replace("LOCK_SHA", manifest["lock_sha256"])
        bom = run(verify)
        self.assertTrue(bom["passed"])
        self.assertEqual(bom["lock_sha256"], manifest["seal_sha256"])
        self.assertEqual(set(bom["impl_hashes"]), {"rate_limit.py"})
        self.assertEqual(bom["vbom_sha256"], digest(bom, "vbom_sha256"))
        self.assertEqual(bom, json.loads((self.root / "smoke.json").read_text()))
        for seed, cases, valid, status in [(4, 1, 0, 2), (539, 8, 1, 2), (7331, 1, 1, 0)]:
            with self.subTest(seed=seed):
                command = verify.replace("--seed 7331 --cases 12", f"--seed {seed} --cases {cases}")
                bom = run(command, status)
                self.assertEqual(bom["valid_witnesses"], valid)
                self.assertEqual(bom["passed"], status == 0)
                self.assertEqual(bom, json.loads((self.root / "smoke.json").read_text()))

    def test_verification_requires_positive_case_count(self):
        seal_contract(self.contract, self.lock)
        for cases in (0, -1):
            with self.assertRaisesRegex(ValueError, "num_trials"):
                verify_contract(self.lock, self.contract, successor, [self.impl], num_trials=cases)


class ShrinkTests(unittest.TestCase):
    def test_nested_delta_debugging(self):
        case = {"items": [(99, "xyz"), (75, "zabzz")], "unused": True}

        def fails(c):
            return any(len(t) == 2 and t[0] >= 5 and "ab" in t[1] for t in c.get("items", []))

        self.assertEqual(shrink_counterexample(case, fails), {"items": [(5, "ab")]})
        self.assertEqual(case["items"][1], (75, "zabzz"))
        self.assertEqual(shrink_counterexample(-85, lambda n: n <= -13), -13)
        self.assertEqual(shrink_counterexample(9.25, lambda n: n >= 2), 2.0)
        self.assertIs(shrink_counterexample(True, lambda n: True), True)

    def test_one_budget_for_all_children(self):
        calls = []

        def fails(c):
            calls.append(c)
            return len(c) >= 2

        self.assertTrue(2 <= len(shrink_counterexample([100] * 40, fails, 5)) < 40)
        self.assertEqual(len(calls), 5)
        with self.assertRaises(ValueError):
            shrink_counterexample(1, fails, True)


class FiniteProofTests(unittest.TestCase):
    def test_threshold_extraction_and_cell_partition(self):
        @dataclass(frozen=True)
        class Node:
            feature: str
            threshold: int
            left: dict
            right: str

        rules = [{"when": {"delay": {">=": 2, "<": 6}, "zone": "east"}, "action": "STOP"},
                 Node("delay", 2, {"feature": "load", "threshold": 0.75}, "ALLOW")]
        splits = extract_thresholds_from_rules(rules)
        self.assertEqual(splits, {"delay": (2, 6), "load": (0.75,)})
        axis = FeatureAxis.numeric("delay", 0, 10, splits["delay"])
        self.assertEqual(axis.values, (0, 1, 2, 4, 6, 8, 10))
        space = CellSpace([axis, FeatureAxis.categorical("zone", ["west", "east"]),
                           FeatureAxis.boolean("retry")])
        self.assertEqual(space.cell_count, 28)
        for i, x in enumerate(space):
            self.assertEqual(space.cell_at(i), x)
            self.assertEqual(space.index_of(x), i)
        for n, representative in [(1.9, 1), (2, 2), (2.1, 4), (6, 6), (9.9, 8)]:
            self.assertEqual(axis.values[axis.index_of(n)], representative)
        self.assertEqual(CellSpace.from_dict(space.to_dict()), space)

    def test_boundaries_and_overflow(self):
        self.assertEqual(FeatureAxis.numeric("x", 2, 2).values, (2,))
        close = math.nextafter(1.0, math.inf)
        self.assertEqual(FeatureAxis.numeric("x", 1.0, close).values, (1.0, close))
        large = 2 ** 54
        self.assertEqual(FeatureAxis.numeric("x", large, large + 2).values, (large, large + 1, large + 2))
        axis = FeatureAxis.numeric("x", -1e308, 1e308, [0, 0, 1e308])
        self.assertEqual(axis.values, (-1e308, -5e307, 0, 5e307, 1e308))
        with self.assertRaises(CellSpaceOverflowError):
            CellSpace([FeatureAxis.boolean(str(i)) for i in range(18)])
        with self.assertRaises(ValueError):
            CellSpace([axis], max_cells=True)
        with self.assertRaises(ValueError):
            CellSpace([axis, axis])
        with self.assertRaises(ValueError):
            FeatureAxis.categorical("x", [])
        for bad in (True, math.nan, math.inf, -math.inf):
            with self.subTest(bad), self.assertRaises(ValueError):
                FeatureAxis.numeric("x", 0, 1, [bad])
            with self.assertRaises(ValueError):
                axis.index_of(bad)
        with self.assertRaises(ValueError):
            FeatureAxis.boolean("flag").index_of(1)
        with self.assertRaises(ValueError):
            FeatureAxis.categorical("code", [0, True, 1])

    def test_totality_and_finite_hash_on_failure(self):
        space = CellSpace([FeatureAxis.boolean("flag")])
        for bad in (None, False, math.nan, math.inf, "", "UNKNOWN"):
            with self.subTest(bad):
                cert = prove_policy(lambda x: bad if x["flag"] else ORDER[0], space, action_order=ORDER)
                self.assertFalse(cert.verified)
                self.assertFalse(cert.totality_ok)
                self.assertEqual(cert.cells_checked, 2)
                self.assertEqual(cert.counterexamples[0].x, {"flag": True})
                self.assertEqual(cert.certificate_sha256, digest(cert.to_dict(), "certificate_sha256"))
        broken = prove_policy(lambda x: 1 / 0, space)
        self.assertFalse(broken.totality_ok)
        self.assertIn("ZeroDivisionError", broken.counterexamples[0].clause)
        with self.assertRaises(ValueError):
            prove_policy(lambda x: "ALLOW", space, monotone_specs=[MonotoneSpec("flag")])

    def test_adjacent_witness_across_outer_and_inner_axes(self):
        space = CellSpace([FeatureAxis.numeric("n", 0, 4, [2]), FeatureAxis.boolean("ready")])
        specs = [MonotoneSpec("n"), MonotoneSpec("ready", "non_increasing")]

        def policy(x):
            return "STOP" if x["n"] == 2 and x["ready"] else "ALLOW"

        cert = prove_policy(policy, space, action_order=ORDER, monotone_specs=specs,
                            tier0_invariant=lambda x, a: (a != "STOP", "no stops"))
        self.assertEqual(cert.cells_checked, 10)
        self.assertTrue(cert.totality_ok)
        self.assertFalse(cert.monotonicity_ok)
        self.assertFalse(cert.tier0_ok)
        bad = {c.feature: c for c in cert.counterexamples}
        self.assertEqual(bad[None].clause, "no stops")
        self.assertEqual(bad[None].x, {"n": 2, "ready": True})
        self.assertEqual((bad["n"].x, bad["n"].x_high, bad["n"].action, bad["n"].action_high),
                         ({"n": 2, "ready": True}, {"n": 3, "ready": True}, "STOP", "ALLOW"))
        self.assertEqual(bad["ready"].x, {"n": 2, "ready": False})
        self.assertEqual(bad["ready"].x_high, {"n": 2, "ready": True})
        self.assertEqual(PolicyProofCertificate.from_dict(json.loads(json.dumps(cert.to_dict()))), cert)

    def test_rule_order_and_certificate_binding(self):
        space = CellSpace([FeatureAxis.numeric("n", 0, 4, [2])])
        rules = [("low", lambda x: x["n"] <= 2, "ALLOW"),
                 ("high", lambda x: x["n"] >= 2, "STOP"),
                 ("tie", lambda x: x["n"] == 2, "STOP"),
                 ("last", lambda x: x["n"] > 2, "REVIEW")]

        def first(x):
            return next(a for _, match, a in rules if match(x))

        cert = prove_policy(first, space, action_order=ORDER, rules_list=rules)
        self.assertTrue(cert.verified)
        self.assertEqual(cert.order_sensitive_pairs, (("low", "high"), ("low", "tie"), ("high", "last")))
        self.assertTrue(cert.matches(space, list(map(first, space))))
        self.assertFalse(cert.matches(space, ["ALLOW"] * 5))
        self.assertEqual(cert, prove_policy(first, space, action_order=ORDER, rules_list=rules))
        self.assertNotEqual(cert.certificate_sha256, prove_policy(first, space).certificate_sha256)
        forged = cert.to_dict()
        forged["cells_checked"] += 1
        with self.assertRaises(ValueError):
            PolicyProofCertificate.from_dict(forged)
        malformed = prove_policy(first, space, tier0_invariant=lambda x, a: (1, "yes"))
        self.assertFalse(malformed.verified)


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.space = CellSpace([FeatureAxis.boolean("busy"), FeatureAxis.boolean("ready")])
        self.specs = [MonotoneSpec("busy"), MonotoneSpec("ready", "non_increasing")]

    def repair(self, policy, **options):
        return cegis_repair_policy(policy, [], self.space, action_order=ORDER,
                                   monotone_specs=self.specs, **options)

    def test_least_promotions_for_every_three_action_table(self):
        # In product order, b <= a <= c and b <= d <= c.
        for a, b, c, d in product(range(3), repeat=4):
            table = (a, b, c, d)
            result = self.repair(lambda x: ORDER[table[self.space.index_of(x)]])
            self.assertTrue(result.verified)
            expected = (max(a, b), b, max(table), max(b, d))
            self.assertEqual(tuple(map(result.policy, self.space)), tuple(ORDER[r] for r in expected))
            self.assertEqual(len(result.policy.guards), sum(x != y for x, y in zip(table, expected)))
            self.assertEqual(result.rounds, int(expected != table))

    def test_tier0_and_monotone_joint_repair(self):
        space = CellSpace([FeatureAxis.numeric("n", 0, 10, [5, 8])])
        spec = MonotoneSpec("n")

        def invariant(x, action):
            if x["n"] == 5:
                return action == "REVIEW", "inspect boundary"
            return (x["n"] < 8 or action != "STOP"), "limit"

        result = cegis_repair_policy(lambda x: "STOP" if x["n"] < 5 else "ALLOW", [], space,
                                     action_order=ORDER, monotone_specs=[spec],
                                     tier0_invariant=invariant, tier0_safe_fallback=lambda x: "REVIEW")
        self.assertFalse(result.history[0].tier0_ok)
        self.assertTrue(result.verified)
        self.assertEqual(result.certificate.counterexamples, ())
        self.assertEqual(result.rounds, 1)
        self.assertEqual(set(map(result.policy, space)), {"REVIEW"})
        again = prove_policy(result.policy, space, action_order=ORDER, monotone_specs=[spec],
                             tier0_invariant=invariant)
        self.assertEqual(again, result.certificate)

    def test_refit_with_synthetic_cases_and_drop_redundant_guards(self):
        calls = []

        def fit(records):
            calls.append(records)
            labels = {self.space.index_of(r["features"]): r["action"] for r in records}
            return lambda x: labels.get(self.space.index_of(x), "ALLOW")

        original = [{"features": self.space.cell_at(0), "action": "REVIEW"}]
        result = cegis_repair_policy(fit, original, self.space, action_order=ORDER, monotone_specs=self.specs)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], original)
        self.assertEqual(len(original), 1)
        self.assertEqual(calls[1], original + [{"features": self.space.cell_at(2),
                                               "action": "REVIEW", "synthetic": True}])
        self.assertTrue(result.verified)
        self.assertEqual(result.policy.guards, ())

        class Learner:
            def fit(self, records):
                return fit(records)

        repeated = cegis_repair_policy(Learner(), original, self.space, action_order=ORDER,
                                       monotone_specs=self.specs)
        self.assertEqual(repeated, result)

    def test_data_is_a_policy_argument_and_valid_refit_needs_no_overrides(self):
        def policy(data):
            return "ALLOW" if data["busy"] else "STOP"

        self.assertTrue(self.repair(policy).verified)

        def fit(records):
            return (lambda x: "ALLOW") if records else policy

        result = self.repair(fit)
        self.assertEqual(result.rounds, 1)
        self.assertEqual(result.policy.guards, ())
        self.assertEqual(set(map(result.policy, self.space)), {"ALLOW"})

    def test_caller_controls_reload_cell_budget(self):
        result = self.repair(lambda x: "ALLOW")
        text = result.policy.to_json()
        with self.assertRaises(CellSpaceOverflowError):
            VerifiedEdgePolicy.from_json(text, max_cells=3)
        self.assertEqual(VerifiedEdgePolicy.from_json(text, max_cells=4).to_json(), text)

    def test_matching_table_digest_cannot_certify_a_decreasing_table(self):
        space = CellSpace([FeatureAxis.boolean("busy")])
        cert = prove_policy(lambda x: "ALLOW" if x["busy"] else "STOP", space, action_order=ORDER)
        forged = replace(cert, monotone_specs=(MonotoneSpec("busy"),))
        self.assertTrue(forged.verified and forged.matches(space, ["STOP", "ALLOW"]))
        with self.assertRaisesRegex(ValueError, "monotonicity"):
            VerifiedEdgePolicy(space, (2, 0), (), forged)
        # The guard changes an otherwise constant table after deserialization.
        payload = {"space": space.to_dict(), "base": [2, 2], "guards": [[1, 0]],
                   "certificate": forged.to_dict()}
        with self.assertRaisesRegex(ValueError, "monotonicity"):
            VerifiedEdgePolicy.from_json(json.dumps(payload))

    def test_unresolved_repairs_do_not_export(self):
        def impossible(x, a):
            return a == ("ALLOW" if x["busy"] else "STOP")

        for result in (
            self.repair(lambda x: "ALLOW", tier0_invariant=impossible),
            self.repair(lambda x: None),
            self.repair(lambda x: "ALLOW" if x["busy"] else "STOP", max_rounds=0),
            self.repair(lambda x: "STOP", tier0_invariant=lambda x, a: a != "STOP",
                        tier0_safe_fallback=lambda x: "STOP"),
        ):
            self.assertFalse(result.verified)
            self.assertTrue(result.certificate.counterexamples)
            self.assertIsNone(result.policy)
        with self.assertRaises(ValueError):
            self.repair(lambda x: "ALLOW", max_rounds=True)

    def test_portable_policy_boundaries_and_tampering(self):
        space = CellSpace([FeatureAxis.numeric("n", -2, 8, [0, 4])])
        result = cegis_repair_policy(lambda x: "STOP" if x["n"] == 0 else "ALLOW", [], space,
                                     action_order=ORDER, monotone_specs=[MonotoneSpec("n")])
        encoded = result.policy.to_json()
        self.assertLess(len(encoded.encode()), 15_000)
        policy = VerifiedEdgePolicy.from_json(encoded)
        self.assertEqual(policy.to_json(), encoded)
        for n in (-2, -1.5, -0.1, 0, 0.01, 4, 5.999, 8):
            self.assertEqual(policy.evaluate({"n": n}), "STOP" if n >= 0 else "ALLOW")
        for invalid in ({}, {"n": 8.1}, {"n": True}, {"n": math.nan}, {"n": 0, "other": 1}):
            with self.assertRaises(ValueError):
                policy.evaluate(invalid)
        for key, value in [("guards", []), ("base", [True] * space.cell_count)]:
            with self.assertRaises(ValueError):
                VerifiedEdgePolicy.from_dict({**policy.to_dict(), key: value})

    def test_large_repeated_table_exports_and_excess_size_fails_closed(self):
        space = CellSpace([FeatureAxis.boolean(f"b{i}") for i in range(13)])
        result = cegis_repair_policy(lambda x: "ALLOW" if x["b12"] else "STOP", [], space,
                                     action_order=ORDER, monotone_specs=[MonotoneSpec("b12")])
        encoded = result.policy.to_json()
        self.assertLess(len(encoded.encode()), 15_000)
        restored = VerifiedEdgePolicy.from_json(encoded)
        self.assertEqual(restored, result.policy)
        self.assertTrue(all(restored(x) == "STOP" for x in space))
        with self.assertRaises(ValueError):
            VerifiedEdgePolicy.from_dict({**restored.to_dict(), "ranks_zlib": "AA=="})
        big = CellSpace([FeatureAxis.categorical("label", ["x" * 16_000])])
        with self.assertRaisesRegex(ValueError, "15 KB"):
            cegis_repair_policy(lambda x: "ALLOW", [], big, action_order=ORDER)


if __name__ == "__main__":
    unittest.main()
