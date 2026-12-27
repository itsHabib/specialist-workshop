"""Small panels with hand-computable losses."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from workshop.forecast_audit import audit


@pytest.fixture
def panel():
    x, y = [], []
    for group, case, play, choice in [
        ("a", "0", "first", "left"), ("a", "1", "first", "left"),
        ("a", "2", "second", "direct"), ("b", "0", "first", "direct"),
        ("c", "0", "first", "right"),
    ]:
        x.append(dict(group=group, case=case, play=play, cutoff=0, baseline=[3, 4],
                      alternatives={"left": [0, 9], "right": [0, 1], "original": [0, 2]},
                      original=choice, context={"cue": 0.5}, version="v1"))
        y.append(dict(group=group, case=case, outcome=[0, 0], protected=True, excluded=None))
    return x, y, dict(development=["c"], calibration=[], held=["a", "b"])


def test_support_weighting_boundary_and_counterexamples(panel):
    report = audit(*panel, radius=5)["splits"]
    held = report["held"]
    metrics = held["protected"]
    assert (metrics["cases"], metrics["plays"], metrics["groups"]) == (4, 3, 2)
    assert metrics["status"] == "observed"
    assert metrics["direct"]["distance"] == 5
    assert metrics["original"]["distance"] == 6  # mean(mean(9,5),5)
    assert metrics["original"]["gain"] == -1
    assert metrics["original"]["pooled"]["broke"] == 0.5
    assert metrics["original"]["grouped"]["broke"] == 0.25
    assert metrics["original"]["grouped"]["severe_delta"] == 0.25
    assert metrics["original"]["worse"] == 2
    assert metrics["alternatives"]["original"]["distance"] == 2
    assert metrics["alternatives"]["left"]["matches_original"] == 2
    assert metrics["hindsight"]["distance"] == 1
    assert metrics["original"]["regret"] == 5
    assert held["examples"]["protected_break"]["gap"] == 4
    assert held["examples"]["missed_candidate"]["best"] == "right"
    assert held["examples"]["missed_candidate"]["gap"] == 8
    assert "all_miss" not in held["examples"]
    assert held["other"]["status"] == report["calibration"]["all"]["status"] == "empty"
    assert report["development"]["all"]["status"] == "insufficient"


def test_reordered_labels_and_exclusions(panel):
    x, y, split = panel
    y[0].update(outcome=None, excluded="incomplete")
    y[3]["protected"] = False
    y[-1].update(outcome=None, excluded="missing")
    report = audit(x, y[::-1], split, radius=0, min_cases=4)["splits"]
    assert report["held"]["all"]["status"] == "insufficient"
    assert report["held"]["protected"]["cases"] == 2
    assert report["held"]["other"]["cases"] == 1
    assert report["held"]["examples"]["all_miss"]["gap"] == 1
    assert report["development"]["exclusions"] == {"missing": 1}
    assert report["development"]["all"] == dict(groups=0, plays=0, cases=0, status="empty")


def test_paired_rescue_and_break(panel):
    x, y, split = panel
    y[3]["outcome"] = [0, 1]
    x[3]["original"] = "right"
    held = audit(x, y, split, radius=4)["splits"]["held"]
    assert held["all"]["original"]["grouped"]["fixed"] == 0.5
    assert held["all"]["original"]["grouped"]["severe_delta"] == -0.5


@pytest.mark.parametrize("change, message", [
    (lambda x, y, s: s["calibration"].append("b"), "overlap"),
    (lambda x, y, s: s["held"].append("b"), "unique"),
    (lambda x, y, s: s["held"].append("z"), "groups differ"),
    (lambda x, y, s: x.append(x[0]), "duplicate forecast"),
    (lambda x, y, s: y.append(y[0]), "duplicate label"),
    (lambda x, y, s: y.pop(), "match"),
    (lambda x, y, s: y[0].update(group="z"), "match"),
    (lambda x, y, s: x[0].update(cutoff=False), "cutoff"),
    (lambda x, y, s: x[0].update(cutoff=1), "cutoff"),
    (lambda x, y, s: x[0].update(original="unknown"), "unknown"),
    (lambda x, y, s: x[0].update(outcome=[0, 1]), "fields"),
    (lambda x, y, s: x[0].update(version="old"), "version"),
    (lambda x, y, s: x[0]["alternatives"].pop("right"), "candidate"),
    (lambda x, y, s: x[0].update(baseline=[float("inf"), 0]), "finite"),
    (lambda x, y, s: y[0].update(protected=1), "boolean"),
    (lambda x, y, s: y[0].update(excluded="missing"), "null"),
    (lambda x, y, s: y[0].update(outcome=None), "vector|x,y"),
])
def test_reject_before_scoring(panel, change, message):
    change(*panel)
    with pytest.raises(ValueError, match=message):
        audit(*panel, radius=5)


def test_provenance_is_optional_but_strict(panel):
    claims = dict(fit_groups=["c"], latest_observed={"a": -1, "b": 0, "c": 0})
    assert audit(*panel, radius=5)["claims"] == "absent"
    assert audit(*panel, radius=5, claims=claims)["claims"] == "checked"
    for bad in (["a"], ["unknown"], ["c", "c"]):
        with pytest.raises(ValueError, match="fit groups|unique"):
            audit(*panel, radius=5, claims=dict(claims, fit_groups=bad))
    for bad_times in ({"a": 0}, {"a": 0, "b": 1, "c": 0}, {"a": True, "b": 0, "c": 0}):
        with pytest.raises(ValueError, match="latest_observed|finite"):
            audit(*panel, radius=5, claims=dict(claims, latest_observed=bad_times))


@pytest.mark.parametrize("radius", [float("nan"), -1, False])
def test_bad_radius(panel, radius):
    with pytest.raises(ValueError):
        audit(*panel, radius=radius)


def test_cli_without_site_packages(panel, tmp_path):
    x, y, split = panel
    inputs, labels, phases, claims = [tmp_path / name for name in ("x", "y", "split", "claims")]
    inputs.write_text("\n".join(map(json.dumps, x)))
    labels.write_text("\n".join(map(json.dumps, y)))
    phases.write_text(json.dumps(split))
    claims.write_text('{"fit_groups":[],"latest_observed":{"a":-1,"b":0,"c":0}}')
    script = Path(__file__).resolve().parents[1] / "workshop" / "forecast_audit.py"
    cmd = [sys.executable, "-ISB", script, inputs, labels, phases, "--claims", claims,
           "--radius", "1", "--min-groups", "3"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["claims"] == "checked"
    assert report["splits"]["held"]["all"]["status"] == "insufficient"
    phases.write_text('{"held":[],"held":["a","b"],"calibration":[],"development":["c"]}')
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 2
    assert not result.stdout and "duplicate JSON field" in result.stderr


@pytest.mark.parametrize("n", [49, 50, 51])
def test_net_rate_before_division(n):
    # At n=50, (4/50 - 3/50) would incorrectly trip a strict 2% guard.
    rows, labels = [], []
    for i in range(n):
        rows.append(dict(group="g", case=str(i), play=str(i), cutoff=0,
                         baseline=[6 if 4 <= i < 7 else 5, 0],
                         alternatives={"a": [6 if i < 4 else 4, 0], "b": [0, 0]},
                         original="a", context={"cue": 0}, version="v1"))
        labels.append(dict(group="g", case=str(i), outcome=[0, 0],
                           protected=True, excluded=None))
    split = dict(held=["g"], development=[], calibration=[])
    result = audit(rows, labels, split, radius=5)["splits"]["held"]["protected"]
    chosen = result["original"]
    pooled = chosen["pooled"]
    assert pooled["severe_delta"] == 1 / n
    assert (pooled["severe_delta"] > 0.02) == (n < 50)
    assert chosen["grouped"]["severe_delta"] == 1 / n
    assert (pooled["severe_count"], pooled["broke_count"],
            pooled["fixed_count"], pooled["net_severe_count"]) == (4, 4, 3, 1)
