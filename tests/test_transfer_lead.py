import json
import subprocess
import sys

import pytest

from experiments.transfer_lab.__main__ import grade, packet, read
from experiments.transfer_lab.coach import DEMO, investigate, recommend
from experiments.transfer_lab.exam import tasks
from experiments.transfer_lab.library import lessons


def test_a_gain_and_loss_can_hide():
    result = investigate(DEMO)
    assert result["base"] == result["candidate"] == result["view_only_ceiling"] == 3
    assert result["conflicting_ids"] == [["b", "c"]]
    assert result["gains"] == ["b"] and result["losses"] == ["c"]
    rows = [dict(r, view=r["id"]) for r in DEMO]
    assert "regression" in investigate(rows)["next_step"]
    with pytest.raises(ValueError):
        investigate(DEMO + DEMO)


def test_repeatable_prompt_and_no_answer_disclosure():
    t = tasks(108)
    p = packet(t)
    assert p == packet(tasks(108)) and p["exam"] != packet(tasks(109))["exam"]
    assert len(p["tasks"]) == 20
    assert all(set(item) == {"id", "problem", "examples", "inputs"} for item in p["tasks"])
    assert [r["input"] for r in t[2]["cases"]] == p["tasks"][2]["inputs"]


def test_demo_grading_with_planted_regression():
    t = tasks(218)
    answers = {task["id"]: [c["expected"] for c in task["cases"]] for task in t}
    entries = {name: dict(model="b" if name == "strong" else "a", budget=2000,
                          exam=packet(t)["exam"], answers=dict(answers))
               for name in ("small", "strong", "current", "coached")}
    for name in ("small", "current", "coached"):
        entries[name]["answers"][t[0]["id"]] = [None] * len(t[0]["cases"])
    entries["small"]["answers"][t[1]["id"]] = [None] * len(t[1]["cases"])
    r = grade(t, entries)
    assert r["gap_closure"] == 0.5 and r["goal_met"] is False
    entries["strong"]["exam"] = "another draw"
    with pytest.raises(ValueError, match="different exam"):
        grade(t, entries)


@pytest.mark.parametrize("bad", ['{"model":"a","model":"b"}', '{"x":[NaN]}', '{"x":Infinity}'])
def test_invalid_submission(tmp_path, bad):
    file = tmp_path / "invalid"
    file.write_text(bad)
    with pytest.raises(ValueError):
        read(file)


def test_practice_requires_an_explicit_reveal():
    assert recommend(lessons(), "intervals")[0]["family"] == "interval"
    command = [sys.executable, "-B", "-m", "experiments.transfer_lab", "try", "interval-start"]
    before = json.loads(subprocess.check_output(command))
    after = json.loads(subprocess.check_output(command + ["--reveal"]))
    assert "expected" not in before and "insight" not in before
    assert after["baseline"] == 1 and after["expected"] == after["improved"] == 2



def test_missing_strategy_requires_rejection_even_after_one_survives():
    from experiments.transfer_lab.selection import MENU, trial

    for rule in MENU:
        result = trial(rule, "A")
        assert result["choice"] == rule and result["checked_errors"] == 0
        assert result["held_count"] == 1440 and len(result["questions"]) == 3
    result = trial("?", "A")
    assert result["survivor"] == "G" and result["status"] == "abstain"
    assert result["choice"] is None and result["checked_errors"] is None


def test_executable_choices_match_independent_check_on_development_pool():
    from experiments.transfer_lab.selection import candidates, cases, label

    for w, h in cases("ab"):
        for name, value in candidates(w, h).items():
            assert value == label(name, w, h)


def test_balanced_question_can_cost_an_extra_label():
    from experiments.transfer_lab.probe import exact_small, suggest

    trap = ("00000", "01000", "00100", "00010", "00001", "00111",
            "11000", "10100", "10010", "11010", "11001", "10101")
    control = ("00000", "00010", "00001", "01010", "00101", "00011",
               "10000", "11000", "10100", "11001", "10110", "11100")
    for table, first in [(trap, "a"), (control, "g")]:
        rows = [{"id": k, "predictions": {str(i): s[j] for i, s in enumerate(table)}}
                for j, k in enumerate("gabcd")]
        assert suggest(rows)["next_id"] == "g"
        result = exact_small(rows)
        assert result["next_id"] == first
        assert result["labels_needed"] == 4
        assert result["costs"] == {k: 4 if k == first else 5 for k in "gabcd"}
        assert exact_small(rows[:1])["status"] == "inseparable"
        rows[0]["expected"] = "unknown"
        assert exact_small(rows)["status"] == "contradicted"
    with pytest.raises(ValueError):
        exact_small([{"id": "big", "predictions": {str(i): str(i) for i in range(13)}}])
