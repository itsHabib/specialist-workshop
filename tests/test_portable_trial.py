"""Check exactly what a recipient can see and run outside the checkout."""

import hashlib
import json
import subprocess
import sys
import zipfile

import pytest

from experiments.forecast_lab import kit
from workshop.teaching_trial import run


def test_portable_exercise(tmp_path):
    target = tmp_path / "trial.zip"
    build = [
        sys.executable,
        "-B",
        "-m",
        "experiments.forecast_lab.kit",
        "--out",
        str(target),
    ]
    subprocess.run(build, cwd=kit.ROOT, check=True)
    assert subprocess.run(build, cwd=kit.ROOT).returncode == 2
    assert target.read_bytes() == kit.archive()
    with zipfile.ZipFile(target) as z:
        entries = set(z.namelist())
        assert len(z.namelist()) == len(entries) == 13
        assert entries == {
            "__main__.py",
            "README.md",
            "LICENSE",
            "SOURCE.txt",
            "SHA256SUMS",
            "three.json",
            "workshop/__init__.py",
            "workshop/teacher_history.py",
            "workshop/forecast_distill.py",
            "workshop/teaching_trial.py",
            "workshop/decision_cost.py",
            "experiments/forecast_lab/COSTS.md",
            "experiments/forecast_lab/TEACHERS.md",
        }
        assert z.read("workshop/__init__.py") == b""
        seen = set()
        for row in z.read("SHA256SUMS").decode().splitlines():
            digest, name = row.split("  ")
            assert digest == hashlib.sha256(z.read(name)).hexdigest()
            seen.add(name)
        assert seen == entries - {"SHA256SUMS"}
        z.extract("three.json", tmp_path)

    def launch(*args, code=0):
        result = subprocess.run(
            [sys.executable, "-I", "-S", str(target), *args],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            timeout=30,
        )
        assert result.returncode == code, result.stderr
        return result.stdout

    first = launch("--out", "first.json")
    assert "At 25% (miss 3, false alarm 1), hints cost 4 extra points" in first
    assert "At 25% (miss 3, false alarm 1), hints save 205 points" in first
    launch("--share", "0", "--out", "first.json", code=2)
    assert json.loads((tmp_path / "first.json").read_text()) == run()
    launch(
        "--pairs",
        "three.json",
        "--low",
        "3/10",
        "--high",
        "3/10",
        "--out",
        "fixed.json",
    )
    assert json.loads((tmp_path / "fixed.json").read_text())["witness_gain"] == "-1/30"
    launch("--pairs", "three.json", "--out", "range.json")
    report = json.loads((tmp_path / "range.json").read_text())
    assert (report["witness"], report["witness_gain"]) == ("7/24", "-1/24")
    launch("--pairs", "three.json", "--seed", "42", code=2)
    launch("--pairs", "three.json", "--high", "1/0", code=2)


def test_no_linked_payloads(tmp_path, monkeypatch):
    outside = tmp_path / "private.txt"
    outside.write_text("not a fixture")
    root = tmp_path / "repo"
    root.mkdir()
    try:
        (root / "LICENSE").symlink_to(outside)
    except OSError:
        pytest.skip("Platform does not permit symlinks")
    monkeypatch.setattr(kit, "ROOT", root)
    with pytest.raises(ValueError, match="ordinary source file"):
        kit.archive()
