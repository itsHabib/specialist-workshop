"""Checks for picking a probe from predictions before its label is known."""

from copy import deepcopy

import pytest

from experiments.transfer_lab.probe import DEMO, suggest


def test_teach_in_two_steps_without_labeling_the_pool():
    rows = deepcopy(DEMO)
    first = suggest(rows)
    assert rows == DEMO
    assert first == suggest(rows[::-1])
    assert first["status"] == "suggested"
    assert first["next_id"] == "aabc"
    assert first["worst_case_remaining"] == 2
    assert first["partitions"] == {"yes": ["complete", "shortest"], "no": ["longest"]}
    assert first["eliminated"] == {}

    by_id = {r["id"]: r for r in rows}
    by_id["aabc"]["expected"] = "yes"  # a + a + bc
    second = suggest(rows)
    assert second["next_id"] == "ab"
    assert second["partitions"] == {"yes": ["complete"], "no": ["shortest"]}
    assert second["worst_case_remaining"] == 1
    assert second["eliminated"] == {"longest": "aabc"}

    by_id["ab"]["expected"] = "yes"
    final = suggest(rows)
    assert final["status"] == "identified"
    assert final["remaining"] == ["complete"]
    assert final["eliminated"] == {"longest": "aabc", "shortest": "ab"}
    assert final["next_id"] is None
    assert "generalization" in " ".join(final["limitations"])


def _case(name, labels, expected=None):
    row = {"id": name, "predictions": dict(zip("abcdef", labels))}
    if expected is not None:
        row["expected"] = expected
    return row


def test_minimize_worst_group_instead_of_maximizing_distinct_labels():
    rows = [_case("1", "aaaabc"), _case("2", "aaabbb"), _case("3", "cccddd")]
    report = suggest(rows)
    assert report["next_id"] == "2"
    assert report["partitions"] == {"a": ["a", "b", "c"], "b": ["d", "e", "f"]}
    assert report["worst_case_remaining"] == 3


def test_label_outside_predictions_and_first_witness_in_id_order():
    rows = [_case("z", "xy", "w"), _case("a", "xy", "x"), _case("b", "zy")]
    report = suggest(rows)
    assert report["status"] == "contradicted"
    assert report["eliminated"] == {"a": "z", "b": "a"}
    assert report["remaining"] == []
    assert report["next_id"] is None


def test_no_separating_case_after_elimination():
    rows = [_case("x", "aab", "a"), _case("y", "bba"), _case("z", "aaa")]
    report = suggest(rows)
    assert report["status"] == "indistinguishable"
    assert report["remaining"] == ["a", "b"]
    assert report["next_id"] is report["worst_case_remaining"] is None
    assert report["partitions"] == {}
    assert suggest(rows[:1])["status"] == "exhausted"


@pytest.mark.parametrize("rows", [
    None, [], {}, [1], [{}], [_case("a", "")], [_case(" ", "a")],
    [_case("a", "a"), _case("a", "b")],
    [_case("a", "ab"), _case("b", "a")],
    [_case("a", "a"), {"id": "b", "predictions": {"b": "a"}}],
    [dict(_case("a", "ab"), hidden="a")],
    [dict(_case("a", "ab"), expected=None)],
    [dict(_case("a", "ab"), expected=False)],
    [_case("a", "ab", "")], [_case(0, "ab")],
] + [[{"id": "a", "predictions": labels}] for labels in (
    [], {"": "x"}, {"a": " "}, {"a": True}, {1: "x"}, {"a": ["x"]},
)])
def test_invalid_cases(rows):
    with pytest.raises(ValueError):
        suggest(rows)
