import pytest

from experiments.forecast_lab.repeats import sweep
from workshop.teaching_trial import run


def test_both_conditions_reuse_frozen_students():
    batch = sweep(261226, 2)
    assert batch["seeds"] == 2
    assert [k["seed"] for k in batch["runs"]] == [261226, 261227]
    run0, run1 = batch["runs"]
    original = run()
    assert run0["checkpoint"] == original["checkpoint"] != run1["checkpoint"]
    for key in ("stable", "reversed"):
        left = original["panels"][key]
        assert run0[key]["changes"] == left["changes"]
        assert run0[key]["checks"] == left["checks"]
        assert batch["summary"][key]["passes"] == int(left["transfer"]) + int(
            run1[key]["transfer"]
        )
    assert batch["summary"]["stable"]["unchanged_calls"] == 1
    assert batch["summary"]["stable"]["fewer_wrong"] == 1


@pytest.mark.parametrize(
    "first,count", [(1, 0), (-1, 2), (999999, 2), (True, 1), (1, True), (1, 129)]
)
def test_seed_range(first, count):
    with pytest.raises(ValueError):
        sweep(first, count)
