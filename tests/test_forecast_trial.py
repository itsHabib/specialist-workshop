"""Boundary tests use a valid row first; each corruption changes one fact."""

from copy import deepcopy

import pytest

from workshop.forecast_trial import _inventory, _targets, validate_forecast, validate_label


def example(group="g0"):
    return dict(
        group=group, case="c0", play="p0", cutoff=0, baseline=[0, 0],
        alternatives={"a": [1, 2], "b": [3, 4]}, original="a",
        context={"cue": 0.25}, version="frozen-v1",
    )


def test_allowlist():
    row = example()
    validate_forecast(row)
    for key, value in [
        ("outcome", [1, 2]), ("cutoff", 1), ("cutoff", False),
        ("context", {"cue": 1, "later": 2}), ("context", {"cue": "answer"}),
        ("context", {"cue": float("nan")}), ("baseline", [1, True]),
        ("alternatives", {"direct": [1, 2]}), ("alternatives", {}),
        ("original", "other"), ("version", ""),
    ]:
        with pytest.raises(ValueError):
            validate_forecast({**row, key: value})
    label = dict(group="g0", case="c0", outcome=[0, 1], protected=True, excluded=None)
    validate_label(label)
    with pytest.raises(ValueError):
        validate_label(dict(label, outcome=None))
    validate_label(dict(label, outcome=None, excluded="unobserved"))
    with pytest.raises(ValueError):
        _targets([label, label], {("g0", "c0")})


def test_inventory():
    split = dict(development=["g0"], calibration=["g1"], held=["g2"])
    rows = [example(f"g{i}") for i in range(3)]
    _inventory(rows, split)
    with pytest.raises(ValueError, match="overlap"):
        _inventory(rows, dict(split, held=["g0", "g2"]))
    with pytest.raises(ValueError, match="duplicate"):
        _inventory(rows * 2, split)
    stale = deepcopy(rows)
    stale[2]["version"] = "other"
    with pytest.raises(ValueError, match="version"):
        _inventory(stale, split)
    swapped = deepcopy(rows)
    swapped[1]["alternatives"] = dict(reversed(swapped[1]["alternatives"].items()))
    with pytest.raises(ValueError, match="order"):
        _inventory(swapped, split)


def test_seal_precedes_reveal_and_held_label_changes_cannot_steer_predictions():
    from experiments.forecast_lab.worlds import generate
    from workshop.forecast_trial import digest, evaluate

    inputs, labels, split = generate("cue")
    events = []

    def load(phase):
        events.append(phase)
        return [y for y in labels if y["group"] in split[phase]]

    def commit(rows, receipt):
        assert digest(rows) == receipt["predictions_sha256"]
        assert all(set(r) == {"case", "group", "predictions"} for r in rows)
        assert all("oracle" not in r["predictions"] for r in rows)
        events.append("commit")

    result = evaluate(inputs, load, split, lock=lambda plan: events.append("lock"), commit=commit)
    assert events == ["lock", "development", "calibration", "commit", "held"]
    assert result["exposure"]["reads"] == result["exposure"]["budget"] == 1
    assert result["exposure"]["consumed"] == split["held"]
    assert result["controls"]["changed"] > 0
    assert all(a != b for a, b in result["controls"]["donors"].items())
    for y in labels:
        if y["group"] in split["held"]:
            y["outcome"] = [99, 99]
            y["protected"] = not y["protected"]
    changed = evaluate(inputs, labels, split)
    assert changed["forecasts"] == result["forecasts"]
    assert changed["receipt"] == result["receipt"]
    assert changed["policies"]["risk"]["loss"] > result["policies"]["risk"]["loss"]


def test_poison_and_checkpoint_mutation_block_reveal():
    from experiments.forecast_lab.worlds import generate
    from workshop.forecast_trial import evaluate

    rows, labels, split = generate("missing")
    poisoned = [*rows[:-1], dict(rows[-1], outcome=[1, 2])]
    with pytest.raises(ValueError, match="exactly"):
        evaluate(poisoned, lambda phase: pytest.fail("opened labels"), split)
    phases = []

    def load(phase):
        phases.append(phase)
        return [y for y in labels if y["group"] in split[phase]]

    def corrupt(rows, receipt):
        rows[0]["predictions"]["risk"] = [9, 9]

    with pytest.raises(ValueError, match="changed"):
        evaluate(rows, load, split, commit=corrupt)
    assert phases == ["development", "calibration"]


def test_distance_cost_changes_the_preferred_action():
    from workshop.forecast_trial import _fit_head

    # Seven narrow wins and three severe errors. A winner-count objective
    # selects a. The cost head needs to retain direct.
    rows = [example()] * 10
    losses = [[4.3, 3.7, 12.3]] * 7 + [[8, 16, 0]] * 3
    nearest, count = _fit_head(rows, losses, "nearest")
    risk, replay = _fit_head(rows, losses, "risk")
    assert count == replay == 10
    assert nearest.choose(rows[0]) == 1
    assert risk.choose(rows[0]) == 0
    assert risk.weights != nearest.weights


def test_play_then_group_weighting():
    from workshop.forecast_trial import _average

    # Seven repeated slots get one play vote, and local IDs can recur.
    rows = [dict(group="one", play="p", loss=0)] * 7
    rows.extend([dict(group="one", play="q", loss=12), dict(group="two", play="p", loss=2)])
    assert _average(rows, lambda r: r["loss"]) == 4


def test_safety_veto_and_sparse_evidence():
    from workshop.forecast_trial import _metrics, _screen

    def panel(groups, spike):
        rows = []
        for i in range(groups):
            for j in range(8):
                outcome_loss = 7 if spike and j == 0 else 0.1
                rows.append(dict(
                    group=f"g{i}", play=str(j), protected=j < 4,
                    baseline=[0, 0], predictions=dict(risk=[2, 3], direct=[0, 0]),
                    losses=dict(direct=4, risk=outcome_loss, oracle=0),
                ))
        policies = {p: _metrics(rows, p) for p in ["direct", "risk"]}
        return _screen(rows, policies, "direct", complete=True)

    assert panel(8, False)["status"] == "advance"
    assert panel(7, False)["status"] == "insufficient"
    veto = panel(8, True)
    assert veto["status"] == "reject"
    assert veto["protected_delta"] == 0.25
    assert veto["relative_gain"] > 0.5


def test_world_interventions():
    from experiments.forecast_lab.__main__ import run

    results = {w["id"]: w for w in run()["worlds"]}
    cue = results["cue"]
    assert cue["policies"]["risk"]["loss"] < cue["policies"]["direct"]["loss"]
    assert cue["policies"]["hidden"]["switches"] == 0
    assert cue["policies"]["shuffled"]["switches"] == 0
    assert cue["policies"]["risk"]["loss"] < cue["policies"]["nearest"]["loss"]
    assert cue["decision"]["interval"][0] <= 0
    assert cue["decision"]["status"] == "insufficient"
    assert results["reversed"]["forecasts"] == cue["forecasts"]
    assert results["reversed"]["policies"]["risk"]["gain"] < 0
    assert results["missing"]["policies"]["risk"]["switches"] == 0
    assert results["inadequate"]["policies"]["oracle"]["loss"] > 5
    assert all(results[key]["decision"]["status"] == "reject"
               for key in ["reversed", "missing", "inadequate"])
    for key in ("nearest", "correction"):
        assert cue["training"][key]["steps"] == cue["training"]["risk"]["steps"]
    assert cue["training"]["risk"]["changed"] > 0
    assert cue["training"]["risk"]["examples"] > cue["training"]["correction"]["examples"]
    assert cue["policies"]["risk"]["switches"] < cue["policies"]["nearest"]["switches"]
