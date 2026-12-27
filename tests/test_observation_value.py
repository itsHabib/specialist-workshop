"""Check paired distances, resampling and the three frozen files."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from workshop.observation_value import compare


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def panel():
    inventory, forecasts, answers = [], [], []
    # Group a has two plays with unequal slot counts. Group c has no late
    # observation. Group d still owes a forecast despite its missing finish.
    for group, play, case, simple, learned in [
        ("a", "p", "0", 9, 5), ("a", "p", "1", 9, 5), ("a", "q", "2", 5, 9),
        ("b", "p", "0", 5, 9), ("c", "p", "0", None, None), ("d", "p", "0", 4, 3),
    ]:
        key = dict(group=group, play=play, case=case, target=12)
        inventory.append(dict(key, deadline=10, available=simple is not None))
        early = dict(point=[3, 4] if simple else [9, 0], observed=0, decided=1)
        forecasts.append(dict(key, early=early,
                              simple=simple and dict(point=[0, simple], observed=7, decided=10),
                              learned=learned and dict(point=[learned, 0], observed=7, decided=10)))
        answers.append(dict(key, outcome=None if group == "d" else [0, 0],
                            excluded="missing" if group == "d" else None,
                            protected=group == "a" and case != "1"))
    return inventory, forecasts, answers


def test_pairing_weighting_fallback_and_support(panel):
    report = compare(*panel, radius=5, min_groups=2, min_cases=4)
    whole = report["all"]
    assert (whole["inventory"], whole["excluded"], whole["cases"]) == (6, 1, 5)
    assert (whole["declared_groups"], whole["groups"], whole["plays"]) == (4, 3, 4)
    assert report["exclusions"] == {"missing": 1}
    assert whole["pooled"]["distance"] == dict(early=5.8, simple=7.4, learned=7.4)
    assert whole["grouped"]["distance"] == dict(early=19 / 3, simple=7, learned=25 / 3)
    assert report["protected"]["status"] == report["other"]["status"] == "insufficient"
    assert report["protected"]["grouped"]["learning"]["interval"] is None
    assert report["fallback"]["grouped"]["distance"] == dict(early=9, simple=9, learned=9)
    assert report["fallback"]["pooled"]["total"]["gain"] == 0

    available = report["available"]
    assert available["status"] == "observed"
    pooled, grouped = available["pooled"], available["grouped"]
    assert pooled["learning"]["gain"] == 0
    assert grouped["distance"] == dict(early=5, simple=6, learned=8)
    assert grouped["severe"] == dict(early=0, simple=0.25, learned=0.75)
    assert grouped["waiting"]["gain"] == -1
    assert grouped["learning"]["gain"] == -2
    assert grouped["total"]["gain"] == -3
    assert grouped["learning"]["fixed"] == 0.25
    assert grouped["learning"]["broke"] == 0.75
    assert pooled["learning"]["fixed_count"] == pooled["learning"]["broke_count"] == 2
    assert pooled["learning"]["fixed"] == pooled["learning"]["broke"] == 0.5
    assert "unresolved" in report["guide"]


def test_intervals_resample_whole_groups_with_replacement(panel):
    inventory, forecasts, answers = panel
    config = dict(radius=5, min_groups=2, min_cases=1, draws=500, seed=23)
    report = compare(*panel, **config)
    assert report == compare(inventory[::-1], forecasts, answers[::-1], **config)
    # Only three multisets are possible for the available slice. For aa,
    # group a saves 4 across three cases but zero after equalizing plays.
    # For bb, group b loses 4 both ways. The mixed draw is between them.
    scores = report["available"]
    assert scores["grouped"]["learning"]["interval"] == [-4, 0]
    assert scores["pooled"]["learning"]["interval"] == pytest.approx([-4, 4 / 3])
    assert scores["grouped"]["waiting"]["interval"] == [-2, 0]
    assert scores["grouped"]["total"]["interval"] == [-4, -2]


def test_small_separation_at_a_large_integer_offset(panel):
    inventory, forecasts, answers = panel
    answers[0]["outcome"] = [10**20, 0]
    forecasts[0]["early"]["point"] = [10**20 + 1, 0]
    result = compare(inventory[:1], forecasts[:1], answers[:1], radius=0)
    assert result["all"]["pooled"]["distance"]["early"] == 1
    assert result["all"]["pooled"]["severe"]["early"] == 1


def test_no_eligible_comparison(panel):
    inventory, forecasts, answers = panel
    result = compare(inventory[-2:], forecasts[-2:], answers[-2:], radius=1)
    assert result["available"]["status"] == "empty"
    assert result["available"]["inventory"] == 1
    assert "No scored case" in result["guide"]
    result = compare(inventory[-1:], forecasts[-1:], answers[-1:], radius=1)
    assert result["all"]["status"] == "empty"
    assert "grouped" not in result["all"]


@pytest.mark.parametrize("change", [
    lambda i, f, a: i.pop(),
    lambda i, f, a: f.pop(),
    lambda i, f, a: a.pop(),
    lambda i, f, a: i.append(i[0]),
    lambda i, f, a: f.append(f[0]),
    lambda i, f, a: a.append(a[0]),
    lambda i, f, a: i[0].update(group="new"),
    lambda i, f, a: f[0].update(play="moved"),
    lambda i, f, a: a[0].update(play="moved"),
    lambda i, f, a: f[0].update(target=13),
    lambda i, f, a: a[0].update(target=13),
    lambda i, f, a: i[0].update(available=1),
    lambda i, f, a: i[0].update(protected=True),
    lambda i, f, a: f[0].update(outcome=[0, 0]),
    lambda i, f, a: f[0]["learned"].update(hint=1),
    lambda i, f, a: a[0].update(hint=1),
    lambda i, f, a: a[0].update(protected=0),
    lambda i, f, a: i[0].update(deadline=12),
    lambda i, f, a: i[0].update(deadline=9),
    lambda i, f, a: f[0]["early"].update(observed=2),
    lambda i, f, a: f[0]["early"].update(decided=7),
    lambda i, f, a: f[0]["learned"].update(observed=8),
    lambda i, f, a: f[0]["simple"].update(decided=9),
    lambda i, f, a: f[0]["simple"].update(observed=11),
    lambda i, f, a: f[-1]["learned"].update(decided=11),
    lambda i, f, a: f[0].update(learned=None),
    lambda i, f, a: f[-2].update(simple=f[0]["simple"]),
    lambda i, f, a: f[-2].update(learned=f[0]["learned"]),
    lambda i, f, a: f[0]["early"].update(observed=False),
    lambda i, f, a: f[0]["simple"].update(decided=10.0),
    lambda i, f, a: i[0].update(deadline="10"),
    lambda i, f, a: a[0].update(target=12.0),
    lambda i, f, a: a[0].update(outcome=[True, 0]),
    lambda i, f, a: f[0]["early"].update(point=[1]),
    lambda i, f, a: f[0]["learned"].update(point=[float("nan"), 0]),
    lambda i, f, a: a[0].update(outcome=None),
    lambda i, f, a: a[0].update(excluded="missing"),
    lambda i, f, a: a[-1].update(excluded=" "),
])
def test_invalid_panel_fails_even_on_excluded_rows(panel, change):
    change(*panel)
    with pytest.raises(ValueError):
        compare(*panel, radius=5)


@pytest.mark.parametrize("bad", [
    dict(radius=False), dict(radius=-1), dict(radius=float("inf")),
    dict(min_groups=1), dict(min_cases=0), dict(draws=1), dict(seed=True),
])
def test_invalid_settings(panel, bad):
    with pytest.raises(ValueError):
        compare(*panel, **{"radius": 1, **bad})


def test_standalone_cli_and_duplicate_json_fields(panel, tmp_path):
    script = tmp_path / "observation_value.py"
    script.write_bytes((ROOT / "workshop" / script.name).read_bytes())
    paths = [tmp_path / name for name in ["inventory", "forecasts", "answers"]]
    for path, records in zip(paths, panel, strict=True):
        path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    cmd = [sys.executable, "-ISB", script, *paths, "--radius", "5"]
    run = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert json.loads(run.stdout) == compare(*panel, radius=5)
    forecasts = paths[1]
    text = forecasts.read_text(encoding="utf-8")
    forecasts.write_text(text.replace('"decided":', '"decided": 99, "decided":', 1),
                         encoding="utf-8")
    run = subprocess.run(cmd, capture_output=True, text=True)
    assert run.returncode == 2 and not run.stdout and "duplicate JSON field" in run.stderr


def test_guide_counterexample():
    guide = (ROOT / "experiments/forecast_lab/TIMING.md").read_text(encoding="utf-8")
    example = guide.split("```python\n")[1].split("```")[0]
    run = subprocess.run([sys.executable, "-SB", "-c", example], cwd=ROOT,
                         capture_output=True, text=True, check=True)
    assert "simple to learned -1.6" in run.stdout
    assert "early to learned +4.8" in run.stdout
    assert "later simple rule had smaller mean error" in run.stdout
    assert run.stdout.strip().endswith("40")
