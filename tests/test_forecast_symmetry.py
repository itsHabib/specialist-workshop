import copy

import pytest

from workshop.forecast_symmetry import compare


@pytest.fixture
def panel():
    inventory = [{"group": "a", "id": "1"}, {"group": "a", "id": "2"},
                 {"group": "b", "id": "1"}]
    original = [dict(item, point=[i, i + 1], label="x", keep=True)
                for i, item in enumerate(inventory)]
    reflected = [dict(row, point=[row["point"][0], 10 - row["point"][1]])
                 for row in reversed(original)]
    return inventory, original, reflected


def test_reflection_keyed_and_flips(panel):
    inventory, original, reflected = panel
    reflected[0]["point"][0] += 3
    reflected[0]["label"] = "y"
    reflected[0]["keep"] = False
    report = compare(inventory, original, reflected, tolerance=1, y_total=10)
    assert (report["max_drift"], report["median_drift"], report["over_tolerance"]) == (3, 0, 1)
    assert (report["label_flips"], report["keep_flips"]) == (1, 1)
    assert report["groups"]["b"] == {"count": 1, "over_tolerance": 1, "label_flips": 1, "keep_flips": 1}
    assert report["worst"][0]["id"] == "1"


def test_label_free_identity_and_sorting_bug(panel):
    inventory, original, _ = panel
    first = [{k: v for k, v in row.items() if k not in ("label", "keep")} for row in original]
    report = compare(inventory, first, list(reversed(first)), tolerance=0)
    assert report["max_drift"] == 0 and "label_flips" not in report
    wrong = copy.deepcopy(first)
    wrong[0]["point"], wrong[1]["point"] = wrong[1]["point"], wrong[0]["point"]
    assert compare(inventory, first, wrong, tolerance=0)["over_tolerance"] == 2


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "wrong_id", "extra", "outcome", "schema", "badpoint", "badlabel", "badkeep"])
def test_reject_bad_rows(panel, mutation):
    inventory, original, reflected = panel
    if mutation == "missing": reflected.pop()
    elif mutation == "duplicate": reflected.append(copy.deepcopy(reflected[0]))
    elif mutation == "wrong_id": reflected[0]["id"] = "unknown"
    elif mutation == "extra": reflected[0]["extra"] = 1
    elif mutation == "outcome": reflected[0]["outcome"] = [0, 0]
    elif mutation == "schema": del reflected[0]["label"]
    elif mutation == "badpoint": reflected[0]["point"][0] = float("nan")
    elif mutation == "badlabel": reflected[0]["label"] = ""
    elif mutation == "badkeep": reflected[0]["keep"] = 1
    with pytest.raises(ValueError):
        compare(inventory, original, reflected, tolerance=0, y_total=10)


@pytest.mark.parametrize("kwargs", [{"tolerance": -1}, {"tolerance": float("inf")},
                                    {"tolerance": True}, {"tolerance": 0, "y_total": float("nan")},
                                    {"tolerance": 0, "worst": True}])
def test_invalid_configuration(panel, kwargs):
    with pytest.raises(ValueError):
        compare(*panel, **kwargs)


def test_duplicate_inventory_and_mismatched_schema(panel):
    inventory, original, reflected = panel
    with pytest.raises(ValueError):
        compare(inventory + inventory[:1], original, reflected, tolerance=0)
    for row in reflected:
        del row["label"]
    with pytest.raises(ValueError):
        compare(inventory, original, reflected, tolerance=0)


def test_reflected_decimal_with_practical_tolerance():
    inventory = [{"group": "g", "id": "a"}]
    first = [dict(inventory[0], point=[0, 0.2])]
    mirror = [dict(inventory[0], point=[0, 99.8])]
    report = compare(inventory, first, mirror, tolerance=1e-6, y_total=100)
    assert report["over_tolerance"] == 0
    assert report["max_drift"] < 1e-6
