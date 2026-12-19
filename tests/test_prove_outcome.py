"""Exercise the portable skill without the checkout or installed packages."""

import copy
import json
from pathlib import Path
import random
import runpy
import shutil
import subprocess
import sys

import pytest


SKILL = Path(__file__).resolve().parents[1] / "skills/prove-outcome"
API = runpy.run_path(str(SKILL / "scripts/outcome.py"))


def invoke(directory, *args, script="outcome", code=0):
    cmd = [sys.executable, "-IS", str(directory / "scripts" / (script + ".py")), *args]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=15, cwd=directory.parent)
    assert result.returncode == code, (result.stdout, result.stderr)
    assert "Traceback" not in result.stderr
    return result.stdout


def example(tmp_path):
    directory = shutil.copytree(SKILL, tmp_path / "standalone")
    folder = tmp_path / ".state" / "results"
    invoke(directory, folder, script="demo")
    return directory, folder


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def paths(directory, folder):
    return (directory / "references/goal.json", folder / "development.json",
            folder / "decision.json", folder / "fresh.json")


def test_standalone_transfer_and_replay(tmp_path):
    trial = example(tmp_path)
    skill, folder = trial
    goal, dev, decision, fresh = paths(*trial)
    report = read(decision)
    assert report["pick"] == "ordered"
    assert report["plans"]["quick"]["failed"] == [
        {"case": "same-label", "check": "identities", "value": 1},
        {"case": "same-label", "check": "round_trip", "value": 0},
        {"case": "reordered", "check": "round_trip", "value": 0},
    ]
    assert len(report["plans"]["quick"]["first"]) == 2
    assert report["one_change"] == [
        {"from": "by_id", "to": "ordered", "setting": "order", "cases": ["reordered"]}
    ]
    assert read(folder / "result.json")["state"] == "pass"
    assert json.loads(invoke(skill, "compare", goal, dev, "--json")) == report
    assert json.loads(invoke(skill, "confirm", goal, dev, decision, fresh, "--json")) == read(folder / "result.json")
    assert json.loads(invoke(skill, "plan", goal, "--json"))["backward"][0] == "round_trip"
    original = decision.read_bytes()
    invoke(skill, folder, script="demo", code=1)
    assert decision.read_bytes() == original


@pytest.mark.parametrize("change", ["fresh", "decision", "base", "goal", "foreign", "run", "phase"])
def test_reject_mismatched_runs(tmp_path, change):
    trial = example(tmp_path)
    skill, _ = trial
    goal, dev, decision, fresh = paths(*trial)
    data = read(fresh)
    if change == "fresh":
        data["selection"] = "other"
    elif change == "decision":
        write(decision, dict(read(decision), pick="quick"))
    elif change == "base":
        write(dev, dict(read(dev), run="replayed"))
    elif change == "goal":
        write(goal, dict(read(goal), outcome="moved target"))
    elif change == "foreign":
        data["observations"]["quick"] = {}
    elif change == "run":
        data["run"] = read(dev)["run"]
    elif change == "phase":
        data["observations"]["ordered"]["short"] = {}
    write(fresh, data)
    invoke(skill, "confirm", goal, dev, decision, fresh, code=2)


@pytest.mark.parametrize(("value", "state"), [(None, "open"), (1, "fail"), ("error", "fail")])
def test_final_failure_never_selects_a_replacement(tmp_path, value, state):
    trial = example(tmp_path)
    skill, _ = trial
    goal, dev, decision, fresh = paths(*trial)
    data = read(fresh)
    data["observations"]["ordered"]["empty"]["labels"] = value
    write(fresh, data)
    result = json.loads(invoke(skill, "confirm", goal, dev, decision, fresh, "--json", code=1))
    assert result["state"] == state and result["pick"] == "ordered"
    assert result["plans"]["ordered"]["first"][0]["check"] == "labels"


def test_blank_missing_check_and_no_selection(tmp_path):
    trial = example(tmp_path)
    skill, _ = trial
    goal, dev, _, _ = paths(*trial)
    blank = json.loads(invoke(skill, "plan", goal, "--form"))
    blank["run"] = "observed"
    del blank["observations"]["quick"]
    write(dev, blank)
    result = json.loads(invoke(skill, "compare", goal, dev, "--json", code=1))
    assert result["pick"] is None
    assert len(result["plans"]["quick"]["missing"]) == 12
    assert result["plans"]["ordered"]["first"][0]["check"] == "identities"
    invoke(skill, "compare", goal, dev, "--form", code=2)


def test_incomplete_rival_and_regression(tmp_path):
    trial = example(tmp_path)
    goal, dev, _, _ = map(read, paths(*trial))
    rows = dev["observations"]
    del rows["by_id"]["short"]
    rows["quick"]["reordered"]["round_trip"] = 1
    rows["quick"]["same-label"] = {}
    report = API["compare"](goal, dev)
    assert report["open_rivals"] == ["quick"]
    assert report["contrasts"]["by_id"]["regressed"] == ["reordered"]
    assert report["contrasts"]["by_id"]["lost_evidence"] == ["short"]
    assert report["contrasts"]["ordered"]["rescued"] == []


def test_bad_input_fails_closed(tmp_path):
    trial = example(tmp_path)
    skill, _ = trial
    goal, dev, _, _ = paths(*trial)
    original = read(dev)
    for value in (True, 1.0, "1", [], {}):
        data = copy.deepcopy(original)
        data["observations"]["ordered"]["short"]["round_trip"] = value
        invoke(skill, "compare", goal, write(dev, data), code=2)
    dev.write_text('{"run":"a","run":"b"}')
    with pytest.raises(ValueError, match="duplicate"):
        API["load"](dev)


def test_invalid_graph_or_choice():
    original = read(SKILL / "references/goal.json")
    for bad in ({"min": 4}, {"max": True}, {"needs": ["unknown"]}, {"needs": ["round_trip"]},
                {"needs": ["labels", "labels"]}, {"spare": True}):
        g = copy.deepcopy(original)
        g["checks"]["identities"].update(bad)
        with pytest.raises(ValueError):
            API["validate"](g)
    for bad in ({"fresh": ["short"]}, {"cases": []}, {"finish": "labels"},
                {"baseline": "none"}, {"plans": {"quick": [], "other": {}}}):
        with pytest.raises(ValueError):
            API["validate"]({**original, **bad})


def test_randomized_against_flat_all_required_reference():
    rng = random.Random(48)
    goal = read(SKILL / "references/goal.json")
    for _ in range(200):
        for plan in goal["plans"].values():
            plan["rank"] = rng.randrange(3)
        data = API["form"](goal)
        data["run"] = "independent"
        eligible = []
        for name, cases in data["observations"].items():
            errors = []
            for row in cases.values():
                for key in row:
                    target = int(key == "round_trip")
                    row[key] = rng.choice([target] * 30 + [1 - target, None, "error"])
                    if row[key] != target:
                        errors.append(key)
            if not errors:
                eligible.append((goal["plans"][name]["rank"], name != "quick", name))
        winners = [x[-1] for x in eligible if x[0] == min(eligible)[0]]
        expected = winners[0] if len(winners) == 1 else None
        assert API["compare"](goal, data)["pick"] == expected

def test_valid_empty_result_and_absent_inventory_are_distinct(tmp_path):
    trial = example(tmp_path)
    goal, dev, selection, fresh = map(read, paths(*trial))
    assert API["confirm"](goal, dev, selection, fresh)["state"] == "pass"
    del fresh["observations"]["ordered"]["empty"]
    assert API["confirm"](goal, dev, selection, fresh)["state"] == "open"
    fresh["observations"].clear()
    assert API["confirm"](goal, dev, selection, fresh)["state"] == "open"
    for key in ("cases", "fresh"):
        with pytest.raises(ValueError):
            API["validate"]({**goal, key: []})


def test_preference_is_declared_and_ties_stay_open(tmp_path):
    trial = example(tmp_path)
    goal, dev, _, _ = map(read, paths(*trial))
    dev["observations"]["by_id"] = dev["observations"]["ordered"]
    goal["plans"]["by_id"]["rank"] = goal["plans"]["ordered"]["rank"]
    dev["goal"] = API["digest"](goal)
    result = API["compare"](goal, dev)
    assert result["best_verified"] == ["by_id", "ordered"]
    assert result["pick"] is None
    with pytest.raises(ValueError, match="unique"):
        API["form"](goal, result)
