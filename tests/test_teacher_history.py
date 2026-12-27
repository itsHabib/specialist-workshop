import copy

import pytest

from workshop.teacher_history import compare


@pytest.fixture
def panel():
    split = {"w": {"period": 0, "role": "warmup", "items": ["w1"]},
             "s1": {"period": 1, "role": "student", "items": ["a", "b"]},
             "s2": {"period": 2, "role": "student", "items": ["c"]},
             "r": {"period": 3, "role": "reserved", "items": ["r1"]}}
    teachers = [{"id": "t1", "fitted": ["w"], "provided": {"s1": ["b", "a"]}},
                {"id": "t2", "fitted": ["w", "s1"], "provided": {"s2": ["c"]}}]
    return split, teachers


def test_valid_history_and_counts(panel):
    split, teachers = panel
    before = copy.deepcopy(panel)
    assert compare(split, teachers) == {"teachers": 2, "student_groups": 2, "student_items": 3,
                                       "source_groups": 2, "source_periods": 2,
                                       "reserved_groups": 1, "periods": 4}
    assert panel == before


@pytest.mark.parametrize("mutation, message", [
    ("self", "not earlier"), ("later", "not earlier"), ("reserved_source", "reserved"),
    ("unknown_source", "unknown fitted"), ("duplicate_source", "duplicate"),
    ("empty_source", "nonempty"), ("missing_group", "missing teacher"),
    ("duplicate_group", "multiple teachers"), ("partial", "inventory mismatch"),
    ("duplicate_target", "duplicate"), ("extra_target", "inventory mismatch"),
    ("warmup_target", "warmup"), ("reserved_target", "reserved"),
    ("unknown_target", "unknown recipient"), ("duplicate_teacher", "duplicate teacher"),
    ("no_reserved", "reserved groups"),
    ("bad_period", "integer"), ("extra_field", "expected period")])
def test_reject_invalid_histories(panel, mutation, message):
    split, t = panel
    if mutation == "self": t[0]["fitted"] = ["s1"]
    elif mutation == "later": t[0]["fitted"] = ["s2"]
    elif mutation == "reserved_source": t[0]["fitted"] = ["r"]
    elif mutation == "unknown_source": t[0]["fitted"] = ["unknown"]
    elif mutation == "duplicate_source": t[0]["fitted"] = ["w", "w"]
    elif mutation == "empty_source": t[0]["fitted"] = []
    elif mutation == "missing_group": t.pop()
    elif mutation == "duplicate_group": t[1]["provided"]["s1"] = ["a", "b"]
    elif mutation == "partial": t[0]["provided"]["s1"] = ["a"]
    elif mutation == "duplicate_target": t[0]["provided"]["s1"] = ["a", "a", "b"]
    elif mutation == "extra_target": t[0]["provided"]["s1"] += ["extra"]
    elif mutation == "warmup_target": t[0]["provided"]["w"] = ["w1"]
    elif mutation == "reserved_target": t[0]["provided"]["r"] = ["r1"]
    elif mutation == "unknown_target": t[0]["provided"]["unknown"] = ["x"]
    elif mutation == "duplicate_teacher": t[1]["id"] = "t1"
    elif mutation == "no_reserved": del split["r"]
    elif mutation == "bad_period": split["s1"]["period"] = True
    elif mutation == "extra_field": split["s1"]["extra"] = 1
    with pytest.raises(ValueError, match=message):
        compare(split, t)


def test_equal_period_is_not_earlier(panel):
    split, teachers = panel
    split["w"]["period"] = 1
    with pytest.raises(ValueError, match="not earlier"):
        compare(split, teachers)


def test_one_teacher_can_cover_multiple_groups_if_sources_are_earlier(panel):
    split, teachers = panel
    teachers[0]["provided"]["s2"] = ["c"]
    teachers.pop()
    assert compare(split, teachers)["teachers"] == 1


def test_group_scoped_ids_and_empty_reserved_inventory(panel):
    split, teachers = panel
    split["r"]["items"] = []
    split["s2"]["items"] = ["a"]
    teachers[1]["provided"]["s2"] = ["a"]
    assert compare(split, teachers)["student_items"] == 3
