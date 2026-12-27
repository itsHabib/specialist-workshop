import json
import pytest
from experiments.transfer_lab.agent_trial import cases, grade, prompt
from experiments.transfer_lab.pairfold import repair_outputs, reward, verify
from experiments.transfer_lab.recipe import TASKS, compile_recipe, check_recipe, recipe_prompt


def test_repair_and_score():
    answers = []
    for r, bad, cycle, w in cases():
        raw = json.dumps(bad)
        result = repair_outputs(r, raw)
        answers.append(cycle[len(w)])
        assert result["witnesses"] == {answers[-1]: w}
        assert reward(r, json.dumps(result["machine"])) == 1
        assert reward(r, raw) == 0
    assert grade(answers)["correct"] == 12
    assert "Shortest failing" not in prompt("blind")
    assert "Count:" in prompt("trace")
    with pytest.raises(ValueError):
        grade([])


def test_conflict_and_invalid():
    fixed = dict(identity=0, merge=[[0]], letters=[0]*6, out=[1])
    result = repair_outputs(["aa"], json.dumps(fixed))
    assert result == {"ok": False, "conflict": ["", "aa"], "state": 0}
    assert "invalid" in repair_outputs(["aa"], "{}")


def test_compiler():
    for pairs in TASKS:
        raw = json.dumps(dict(left="".join(sorted({a for a,b in pairs})),
                              right="".join(sorted({b for a,b in pairs}))))
        assert check_recipe(pairs, raw)["ok"]
        assert verify(pairs, json.dumps(compile_recipe(raw)))["ok"]
        assert "compiler" in recipe_prompt(pairs)
    assert not check_recipe(["aa","bb"], '{"left":"ab","right":"ab"}')["ok"]
    for bad in ['{}','{"left":"a","left":"b","right":"d"}','{"left":"aa","right":"c"}']:
        assert "invalid" in check_recipe(["aa"], bad)
