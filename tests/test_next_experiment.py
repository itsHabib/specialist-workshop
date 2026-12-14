"""Exercise the portable script from outside the checkout, without site packages."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "skills/next-experiment/scripts/compare.py"
HEADER = "case,base,a,b,both\n"


def invoke(tmp_path, *args, data=""):
    return subprocess.run(
        [sys.executable, "-IS", str(SCRIPT), *args], cwd=tmp_path,
        input=data, capture_output=True, text=True, timeout=10,
    )


def test_demo_marks_synthetic_and_separates_joint_wins(tmp_path):
    demo = invoke(tmp_path, "--demo")
    assert demo.returncode == 0
    assert "Synthetic" in demo.stdout and "2 rescued only together" in demo.stdout
    assert "both orders" in demo.stdout


def test_interaction_and_hidden_regression_with_incomplete_observations(tmp_path):
    path = tmp_path / "record.csv"
    path.write_text(HEADER + "private1,1,1,1,0\nprivate2,0,0,0,1\nprivate3,1,?,1,1\n")
    result = invoke(tmp_path, str(path), "--json")
    assert result.returncode == 0 and "private" not in result.stdout
    report = json.loads(result.stdout)
    assert report["synthetic"] is False
    assert report["arms"]["both"] == dict(paired=3, gains=1, regressions=1)
    assert report["arms"]["a"]["paired"] == 2
    assert report["complete"] == 2 and report["incomplete"] == 1
    assert report["joint_breaks"] == report["joint_rescues"] == 1
    assert "both orders" in report["next_test"]


@pytest.mark.parametrize("values, expected", [
    ("0,1,1,0", "both orders"), ("0,1,0,1", "smallest successful"),
    ("?,?,?,?", "missing"), ("1,0,1,?", "instability"), ("0,0,0,0", "omission"),
])
def test_probe_depends_on_observations(tmp_path, values, expected):
    result = invoke(tmp_path, "-", "--json", data=HEADER + f"row,{values}\n")
    report = json.loads(result.stdout)
    assert expected in report["next_test"]
    assert report["cancelled_rescues"] == int(values == "0,1,1,0")


@pytest.mark.parametrize("data", [
    "", HEADER, HEADER + "x,1,,1,0\n", HEADER + "x,1,1,1\n",
    HEADER + " ,1,0,0,0\n", HEADER + "x,1,1,0,0\n x ,0,1,0,0\n",
])
def test_empty_invalid_or_duplicate_observation_is_rejected(tmp_path, data):
    result = invoke(tmp_path, "-", data=data)
    assert result.returncode == 2 and not result.stdout


def test_saved_totals_distinguish_restoration_from_recovery(tmp_path):
    result = invoke(tmp_path, "--totals", "12", "5", "3", "4", "10")
    assert result.returncode == 0
    assert "3 to 8" in result.stdout and "0 to 7" in result.stdout
    assert "same" in result.stdout and "fully graded" in result.stdout
    reverse = invoke(tmp_path, "--totals", "12", "7", "9", "8", "2", "--json")
    assert json.loads(reverse.stdout)["joint_breaks"] == [0, 7]


def test_ranges_are_tight_for_every_small_table():
    from itertools import combinations_with_replacement, product
    import runpy

    bounds = runpy.run_path(str(SCRIPT))["bounds"]
    for n in range(1, 6):
        seen = {}
        for rows in combinations_with_replacement(product((0, 1), repeat=4), n):
            totals = tuple(map(sum, zip(*rows)))
            result = seen.setdefault(totals, [set(), set(), set()])
            result[0].add(sum(d and not (a or b) for _, a, b, d in rows))
            result[1].add(rows.count((0, 0, 0, 1)))
            result[2].add(rows.count((1, 1, 1, 0)))
        for totals, possible in seen.items():
            report = bounds(n, *totals)
            for name, values in zip(("beats_singles", "joint_rescues", "joint_breaks"), possible):
                low, high = report[name]
                assert set(range(low, high + 1)) == values


@pytest.mark.parametrize("args", [
    ["--totals", "0", "0", "0", "0", "0"],
    ["--totals", "1", "-1", "0", "0", "0"],
    ["--totals", "1", "0", "0", "0", "2"],
    ["--totals", "1", "0", "?", "0", "0"],
    ["--demo", "--totals", "1", "0", "0", "0", "1"],
    ["-", "--totals", "1", "0", "0", "0", "1"],
])
def test_totals_require_one_complete_mode(tmp_path, args):
    result = invoke(tmp_path, *args)
    assert result.returncode == 2 and not result.stdout


def test_paired_counts_distinguish_a_restored_baseline_from_a_new_win(tmp_path):
    data = HEADER + "restored,1,0,0,1\nnew,0,0,0,1\nunknown,?,0,0,1\n"
    report = json.loads(invoke(tmp_path, "-", "--json", data=data).stdout)
    assert report["complete"] == report["beats_singles"] == 2
    assert report["joint_rescues"] == report["incomplete"] == 1
