from copy import deepcopy

import pytest

from decision_workshop.paired import analyze


def _case(key, group, left, right):
    return dict(id=key, group=group, baseline=dict(input=f"input-{key}", checks=left),
                candidate=dict(input=f"input-{key}", checks=right))


def _data():
    return dict(goal="Does retrying deliver more replies on time?",
                baseline="No retry", candidate="Retry once", stages=["Delivered", "On time"],
                cases=[_case("a", "one", [False, True], [True, True])])


def test_stage_changes_and_first_differences_are_independent_of_the_final_result():
    data = _data()
    data["cases"].extend([
        _case("b", "one", [True, True], [True, False]),
        _case("c", "two", [True, True], [True, True]),
        _case("d", "two", [None, False], [False, True]),
        _case("e", "three", [True, None], [True, False]),
        _case("f", "three", [None, None], [None, None]),
    ])
    data["cases"][2]["candidate"]["notes"] = ["Second attempt\nsucceeded", ""]
    original = deepcopy(data)
    assert analyze(data) == dict(
        total=6, groups=3,
        counts={"gain": 1, "loss": 1, "pass": 1, "fail": 1, "unknown": 2},
        rows=[
            dict(id="a", group="one", before="fail", after="pass", outcome="gain", first=0),
            dict(id="b", group="one", before="pass", after="fail", outcome="loss", first=1),
            dict(id="c", group="two", before="pass", after="pass", outcome="pass", first=None),
            dict(id="d", group="two", before="fail", after="fail", outcome="fail", first=0),
            dict(id="e", group="three", before="unknown", after="fail", outcome="unknown", first=1),
            dict(id="f", group="three", before="unknown", after="unknown", outcome="unknown", first=None),
        ],
        stages=[
            dict(name="Delivered", first=2, counts={"gain": 1, "loss": 0, "pass": 3, "fail": 0, "unknown": 2}),
            dict(name="On time", first=2, counts={"gain": 1, "loss": 1, "pass": 2, "fail": 0, "unknown": 2}),
        ],
    )
    assert data == original


def test_no_comparison_without_matching_input_identities_and_distinct_case_ids():
    data = _data()
    data["cases"][0]["candidate"]["input"] = "INPUT-A"
    with pytest.raises(ValueError, match="same input"):
        analyze(data)
    data = _data()
    data["cases"].append(_case("a", "two", [True, False], [True, True]))
    with pytest.raises(ValueError, match="Duplicate case id"):
        analyze(data)


@pytest.mark.parametrize("changes", [
    {"goal": " "}, {"goal": "x" * 4097}, {"baseline": 1}, {"candidate": None}, {"extra": True},
    {"stages": []}, {"stages": ["one", "one"]}, {"stages": ["one", {}]}, {"stages": "ab"},
    {"stages": [str(i) for i in range(33)]}, {"cases": []}, {"cases": [None]}, {"cases": {}},
])
def test_invalid_comparison(changes):
    with pytest.raises(ValueError):
        analyze({**_data(), **changes})


@pytest.mark.parametrize("changes", [
    {"id": ""}, {"group": 0}, {"group": "g" * 129}, {"extra": False}, {"candidate": None},
])
def test_invalid_case(changes):
    data = _data()
    data["cases"][0].update(changes)
    with pytest.raises(ValueError):
        analyze(data)


@pytest.mark.parametrize("changes", [
    {"input": ""}, {"input": "x" * 513}, {"input": 123}, {"extra": 1},
    {"checks": [True]}, {"checks": [True, False, True]}, {"checks": (True, False)},
    {"checks": [True, 0]}, {"checks": [1, None]}, {"checks": ["true", None]}, {"checks": [[], True]},
    {"notes": None}, {"notes": [None, "ok"]}, {"notes": ["one"]}, {"notes": ["", "x" * 4097]},
])
def test_invalid_run(changes):
    data = _data()
    for side in ("baseline", "candidate"):
        data["cases"][0][side].update(changes)
    with pytest.raises(ValueError):
        analyze(data)


def test_tradeoffs_keep_first_witness_per_group_without_cross_group_leakage():
    from decision_workshop.paired import tradeoffs

    data = _data()
    data["cases"].extend([
        _case("b", "one", [None, True], [False, True]),
        _case("c", "two", [True, True], [True, False]),
        _case("d", "one", [False, True], [True, True]),
    ])
    assert tradeoffs(analyze(data)) == []
    data["cases"].append(_case("e", "one", [True, True], [True, False]))
    assert tradeoffs(analyze(data)) == [dict(group="one", gain="a", loss="e")]
