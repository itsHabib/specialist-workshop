import math
from statistics import mean

from experiments.scaling_lab.routes import fallback, games, study


def test_stress_changes_only_outcomes():
    report = study()
    assert "yards off" in fallback(report)
    usual, stress = report.values()
    train = {g for g, _, _ in games(0, 40)}
    assert len(train) == 40
    for a, b in zip(usual["rows"], stress["rows"], strict=True):
        assert a["game"] not in train
        for k in ("x", "game", "play", "paths", "pick"):
            assert a[k] == b[k]
    for batch in report.values():
        assert len(batch["rows"]) == 96
        misses = [math.dist(r["actual"], r["paths"][r["pick"]]) for r in batch["rows"]]
        assert math.isclose(mean(misses), batch["summary"]["Learned"])
    assert usual["summary"]["Learned"] < usual["summary"]["Shuffled"]
    assert stress["summary"]["Learned"] > stress["summary"]["Shuffled"]
