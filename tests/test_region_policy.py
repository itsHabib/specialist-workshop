"""Calibration sees labels. Applying a pinned profile sees only shapes and tags."""

from copy import deepcopy
import json
from math import inf, nan, pi

import pytest

from workshop.forecast_regions import evaluate
from workshop.region_policy import apply, fingerprint, fit


def panel(groups):
    assignments = [dict(group=g, case=str(i), stratum=s)
                   for g, s in zip(groups, ["level", "up"], strict=True) for i in range(5)]
    proposed = [dict(group=a["group"], case=a["case"], play="p", center=[0, 0], lower=[3, 0, 1])
                for a in assignments]
    return proposed, assignments


def labels(assignments, outcomes):
    return [dict(group=a["group"], case=a["case"], protected=a["stratum"] == "up", outcome=xy)
            for a, xy in zip(assignments, outcomes, strict=True)]


@pytest.fixture
def calibration():
    split = dict(development=["d"], calibration=["a", "b"], held=["c", "e"])
    proposed, tags = panel(split["calibration"])
    reference = [dict(r, center=[0, 0], lower=[1, 0, 1]) for r in proposed]
    truth = labels(tags, [
        [0.25, 0], [0.5, 0], [1.5, 0], [2.25, 0], [2.7, 0],
        [0, 0.25], [0, 0.5], [0, 1.2], [0, 1.25], [2.5, 0],
    ])
    return dict(proposed=proposed, reference=reference, labels=truth, assignments=tags,
                split=split, floor=0.65, reference_scale=2)


def test_correct_a_transfer_and_keep_a_counterexample(calibration):
    policy = fit(**calibration)
    assert policy["profiles"] == {
        "level": dict(cases=5, groups=1, reference_coverage=0.6, target=0.65, scale=0.75),
        "up": dict(cases=5, groups=1, reference_coverage=0.8, target=0.8, scale=1.25),
    }
    pin = fingerprint(policy)
    raw, tags = panel(policy["split"]["held"])
    frozen = deepcopy(raw)
    corrected = apply(json.loads(json.dumps(policy)), raw, tags[::-1], expected_sha256=pin)
    assert raw == frozen
    assert corrected[0] == dict(raw[0], lower=[2.25, 0, 0.75])
    assert corrected[-1] == dict(raw[-1], lower=[3.75, 0, 1.25])
    answers = labels(tags, [
        [0.5, 0], [1, 0], [1.75, 0], [2.125, 0], [2.5, 0],
        [0, 0.5], [0, 0.75], [0, 1.125], [0, 1.25], [0, 2.75],
    ])
    ref = evaluate([dict(r, lower=[1, 0, 1]) for r in raw], answers, scale=2)
    before = evaluate(raw, answers, scale=1)
    after = evaluate(corrected, answers, scale=1)
    assert ref["all"]["covered"] == before["all"]["covered"] == 7
    assert [r["protected"]["covered"] for r in (ref, before, after)] == [4, 2, 4]
    assert after["all"]["pooled"] == pytest.approx(dict(coverage=0.8, area=3.1875 * pi))
    answers[5]["outcome"] = [0, 1.5]
    assert evaluate(corrected, answers, scale=1)["protected"]["covered"] == 3
    assert apply(policy, raw, tags, expected_sha256=pin) == corrected


def test_fingerprint_joins_independently_of_order_and_binds_the_calibration(calibration):
    first = fit(**calibration)
    for key in ("labels", "reference", "assignments"):
        calibration[key].reverse()
    assert fit(**calibration) == first
    calibration["labels"][0]["protected"] = False
    other = fit(**calibration)
    assert other["profiles"] == first["profiles"]
    assert other["calibration_sha256"] != first["calibration_sha256"]
    with pytest.raises(ValueError, match="pinned"):
        apply(other, *panel(first["split"]["held"]), expected_sha256=fingerprint(first))


def test_reference_coverage_is_pooled_within_stratum_and_all_entries_scale(calibration):
    for key in ("proposed", "reference", "labels", "assignments"):
        calibration[key] = calibration[key][:5]
        calibration[key][-1]["group"] = "b"
    calibration["labels"][3]["outcome"] = [2, 0]
    policy = fit(**calibration)
    profile = policy["profiles"]["level"]
    assert profile["groups"] == 2
    assert profile["target"] == 4 / 5  # grouped reference coverage would be 1/2
    rows, tags = panel(policy["split"]["held"])
    for tag in tags:
        tag["stratum"] = "level"
    rows[0]["lower"][1] = -1
    adjusted = apply(policy, rows, tags, expected_sha256=fingerprint(policy))
    assert adjusted[0]["lower"][1] == -profile["scale"]


@pytest.mark.parametrize("key,field,value", [
    ("proposed", "center", [1, 0]), ("reference", "play", "other"),
    ("reference", "case", "z"), ("labels", "group", "c"),
    ("labels", "outcome", [1e200, 0]), ("labels", "protected", 1),
    ("assignments", "protected", True), ("assignments", "stratum", ""),
    ("reference", "lower", [1, nan, 1]), ("proposed", "lower", [1, 1e200, 1]),
])
def test_fit_rejects_label_leakage_geometry_and_panel_drift(calibration, key, field, value):
    calibration[key][0][field] = value
    with pytest.raises(ValueError):
        fit(**calibration)


@pytest.mark.parametrize("key,value", [
    ("reference_scale", True), ("reference_scale", 0), ("reference_scale", inf),
    ("floor", -1), ("floor", nan), ("floor", 1), ("floor", "0.8"),
])
def test_invalid_config(calibration, key, value):
    calibration[key] = value
    with pytest.raises(ValueError):
        fit(**calibration)


@pytest.mark.parametrize("phase,groups", [
    ("held", ["a"]), ("development", ["c"]), ("calibration", ["a", "a", "b"]),
    ("calibration", ["a", "f"]), ("held", []), ("extra", ["f"]),
])
def test_wrong_split(calibration, phase, groups):
    calibration["split"][phase] = groups
    with pytest.raises(ValueError):
        fit(**calibration)


def test_unattainable_floor_or_perfect_reference_is_never_clipped(calibration):
    with pytest.raises(ValueError, match="unattainable"):
        fit(**dict(calibration, floor=0.9))
    with pytest.raises(ValueError, match="unattainable"):
        fit(**dict(calibration, reference_scale=3))


@pytest.mark.parametrize("field,value", [
    ("lower", [0, 1, 1]), ("lower", [1e-300, 0, 1e-300]), ("lower", [1, inf, 1]),
    ("lower", [1, 1e100, 1]), ("center", [0, 1e150]), ("outcome", [0, 0]),
])
def test_reject_invalid_or_overlarge_held_geometry(calibration, field, value):
    policy = fit(**calibration)
    raw, tags = panel(policy["split"]["held"])
    raw[-1][field] = value
    with pytest.raises(ValueError):
        apply(policy, raw, tags, expected_sha256=fingerprint(policy))


def test_no_missing_extra_duplicate_or_unseen_assignments(calibration):
    policy = fit(**calibration)
    raw, tags = panel(policy["split"]["held"])
    for rows, assignments in [
        (raw, tags[:-1]), (raw, tags + tags[:1]), (raw, tags + [dict(tags[0], case="99")]),
        (raw, [dict(tags[0], stratum="unseen")] + tags[1:]),
        (raw, [dict(tags[0], outcome=[1, 1])] + tags[1:]),
        (raw[:5], tags[:5]), (calibration["proposed"], calibration["assignments"]),
    ]:
        with pytest.raises(ValueError):
            apply(policy, rows, assignments, expected_sha256=fingerprint(policy))


def test_pinned_policy_rejects_edits_and_malformed_profiles(calibration):
    policy = fit(**calibration)
    pin = fingerprint(policy)
    raw, tags = panel(policy["split"]["held"])
    policy["profiles"]["up"]["scale"] = 2
    with pytest.raises(ValueError, match="pinned"):
        apply(policy, raw, tags, expected_sha256=pin)
    for field, value in [("scale", -1), ("target", 0.1), ("groups", True), ("extra", 1)]:
        changed = deepcopy(policy)
        changed["profiles"]["up"][field] = value
        with pytest.raises(ValueError):
            fingerprint(changed)
    policy["profiles"]["level"]["reference_coverage"] = 0.3  # impossible in five cases
    with pytest.raises(ValueError, match="whole number of hits"):
        fingerprint(policy)
    del policy["profiles"]["level"]
    with pytest.raises(ValueError, match="every calibration group"):
        fingerprint(policy)
