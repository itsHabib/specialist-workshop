import json
import subprocess
import sys

from experiments.transfer_lab.forge import learn, mint, oracle, reuse
from experiments.transfer_lab.selection import MENU, cases


def test_invent_then_break_and_replace():
    original = mint("overlap")
    assert original["recipe"] == "all:eq:1"
    assert original["errors"] == 0 < min(original["primitive_errors"].values())
    assert reuse(original, "overlap", "xx", "xxx")["answer"] is False
    retired = reuse(original, "disjoint", "x", "x")
    assert retired["status"] == "retired"
    assert retired["failure"] == {"case": "aa/aaa", "expected": True}
    assert reuse(retired, "disjoint", "x", "x")["status"] == "refused"
    replacement = mint("disjoint")
    assert replacement["recipe"] == "disjoint:eq:1"
    assert reuse(replacement, "disjoint", "xx", "xxx")["answer"] is True


def test_keep_primitive_and_abstain():
    for name in MENU:
        assert mint(name)["recipe"] == name
    assert learn(oracle("overlap"), [("a", "a")])["status"] == "abstain"
    assert learn(lambda w, h: False, cases("ab"))["status"] == "abstain"


def test_reject_corruption_and_out_of_scope():
    record = mint("overlap")
    for pair in [("a", "x"), ("", "aa"), ("abc", "abcd"), ("x", "yyyyy")]:
        assert reuse(record, "overlap", *pair)["status"] == "refused"
    for change in [dict(recipe="A"), dict(trace=[]), dict(version=True), dict(errors=1)]:
        assert reuse(record | change, "overlap", "a", "ab")["status"] == "refused"


def test_new_process(tmp_path):
    path = tmp_path / "record.json"
    cmd = [sys.executable, "-B", "-m", "experiments.transfer_lab.forge"]
    subprocess.run(cmd + ["overlap", path], check=True)
    data = path.read_bytes()
    assert json.loads(subprocess.check_output(cmd + ["overlap", path, "--use", "xy", "xy"]))["answer"]
    result = subprocess.run(cmd + ["disjoint", path, "--use", "xy", "xy"], capture_output=True)
    assert result.returncode == 1 and json.loads(result.stdout)["status"] == "retired"
    assert path.read_bytes() == data


def test_extra_symbol_trap_refuses_export(tmp_path):
    check = oracle("one-extra")
    assert all(check(w, h) == (w in h) for w, h in cases("ab"))
    record = mint("one-extra")
    assert record["status"] == "rejected" and record["candidate"] == "A"
    assert record["failure"] == {"case": "x/xyz", "expected": False}
    assert reuse(mint("A"), "one-extra", "x", "x")["status"] == "retired"
    dst = tmp_path / "unsafe.json"
    cmd = [sys.executable, "-B", "-m", "experiments.transfer_lab.forge"]
    run = subprocess.run(cmd + ["one-extra", dst], capture_output=True)
    assert run.returncode == 1 and json.loads(run.stdout) == record
    assert not dst.exists()
