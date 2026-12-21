from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

from decision_workshop import __main__, paired
from decision_workshop.budget import compare_budget
from decision_workshop.contracts import read_json


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/search-budget.json"


def test_only_shared_successes_count_toward_cost_and_missing_checks_still_count():
    data = read_json(EXAMPLE)
    original = deepcopy(data)
    report, pairs = compare_budget(data, 3)
    assert data == original
    one, two, three = report["curve"]
    assert one["counts"] == {"pass": 1, "loss": 1, "unknown": 1, "gain": 0, "fail": 0}
    assert one["inspect"] == {"loss": ["accents"], "unknown": ["symbols"], "gain": []}
    assert one["baseline"] == dict(verified=3, shared_cost=100, missing_checks=0)
    assert one["candidate"] == dict(verified=1, shared_cost=40, missing_checks=1)
    for point in (two, three):
        assert point["counts"]["pass"] == 3
        assert point["candidate"] == point["baseline"] == dict(verified=3, shared_cost=215, missing_checks=1)
    assert paired.analyze(pairs)["counts"] == three["counts"]
    assert len(pairs["stages"]) == 1


def test_a_missing_attempt_cannot_look_ahead_and_zero_is_a_valid_cost():
    data = read_json(EXAMPLE)
    data["cases"] = data["cases"][:1]
    data["cases"][0]["observed"].update(standard="fail", compact=None, fallback=0)
    one, two, three = compare_budget(data, 3)[0]["curve"]
    assert one["counts"]["unknown"] == two["counts"]["unknown"] == 1
    assert one["baseline"]["shared_cost"] is two["candidate"]["shared_cost"] is None
    assert three["counts"]["pass"] == 1
    assert three["candidate"]["shared_cost"] == 0


def test_equal_totals_cannot_hide_traded_cases():
    data = read_json(EXAMPLE)
    data["cases"] = data["cases"][:2]
    data["cases"][0]["observed"]["standard"] = "fail"
    report, _ = compare_budget(data, 1)
    point = report["curve"][0]
    assert point["baseline"]["verified"] == point["candidate"]["verified"] == 1
    assert point["inspect"] == dict(gain=["short"], loss=["accents"], unknown=[])
    assert point["candidate"]["shared_cost"] is None


@pytest.mark.parametrize("change", [
    dict(observed={"x": True}), dict(observed={"x": float("nan")}),
    dict(observed={"x": float("inf")}), dict(observed={"x": -1}),
    dict(observed={"x": 1, "X": 2}), dict(observed=None), dict(input=""),
    dict(candidate=["compact", "compact", "standard"]), dict(candidate=["standard"]),
    dict(baseline=["standard", "unknown", "compact"]), dict(extra=2),
])
def test_reject_bad_costs_or_incomparable_orders(change):
    data = read_json(EXAMPLE)
    case = data["cases"][0]
    case.update(change)
    if isinstance(change.get("observed"), dict):
        case["baseline"] = case["candidate"] = list(change["observed"])
    with pytest.raises(ValueError):
        compare_budget(data, 1)


@pytest.mark.parametrize("attempts", [0, 4, 129, True, 1.5])
def test_budget_must_fit_every_case(attempts):
    with pytest.raises(ValueError):
        compare_budget(read_json(EXAMPLE), attempts)


def test_cli_exports_one_limit_for_the_existing_comparison_view(tmp_path, monkeypatch, capsys):
    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["decision_workshop", "lab", *map(str, args)])
        status = __main__.main()
        return status, capsys.readouterr()

    dest = tmp_path / "first.json"
    args = ("budget", EXAMPLE, "--attempts", 1, "--pairs", dest)
    status, printed = invoke(*args)
    assert status == 0 and not printed.err
    before = dest.read_bytes()
    assert b"compact (40 bytes)" in before
    status, compared = invoke("compare", dest, "--out", tmp_path / "view")
    assert status == 0 and (tmp_path / "view/index.html").is_file()
    assert json.loads(compared.out)["counts"] == json.loads(printed.out)["curve"][0]["counts"]
    status, failed = invoke(*args)
    assert status == 1 and failed.err and not failed.out
    assert dest.read_bytes() == before
