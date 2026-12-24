"""Regression checks for the trusted exam generator, without any agent calls."""
import json

from experiments.transfer_lab import exam


def test_replay_and_separation():
    tasks = exam.tasks(15)
    assert tasks == exam.tasks(15) == json.loads(json.dumps(tasks, allow_nan=False))
    assert len(tasks) == len({task["id"] for task in tasks}) == 20
    for task, other in zip(tasks, exam.tasks(16), strict=True):
        assert set(task) == {"id", "problem", "examples", "cases"}
        assert task["cases"] != other["cases"]
        for key in ("id", "problem", "examples"):
            assert task[key] == other[key]
        assert len(task["examples"]) == 2
        assert len(task["cases"]) == 24
        inputs = set()
        for row in task["examples"] + task["cases"]:
            assert set(row["input"]) == {"rows"}
            rows = row["input"]["rows"]
            assert 1 <= len(rows) <= 16
            assert all(type(value) is int for record in rows for value in record)
            inputs.add(json.dumps(rows))
        assert len(inputs) == 26
    tasks[0]["examples"][0]["input"]["rows"].clear()
    assert exam.tasks(15)[0]["examples"][0]["input"]["rows"]


def test_hand_solved_inputs_and_control_counterexamples():
    for task, (reference, _, _, a, b, boundary) in zip(exam.tasks(0), exam._SPECS, strict=True):
        for rows, label in (a, b, boundary):
            assert reference(rows)[0] == label, (task["id"], rows)
        assert task["examples"] == [{"input": {"rows": r}, "output": y} for r, y in (a, b)]
        first = task["cases"][0]
        assert first["input"]["rows"] == boundary[0]
        assert first["expected"] == boundary[1] != first["baseline"], task["id"]
        assert any(c["expected"] == c["baseline"] for c in task["cases"]), task["id"]


def test_independent_numeric_checks():
    for seed in range(6):
        cases = {task["id"]: task["cases"] for task in exam.tasks(seed)}
        for case in cases["median"]:
            expanded = sorted(x for x, weight in case["input"]["rows"] for _ in range(weight))
            assert case["expected"] == expanded[(len(expanded) - 1) // 2]
        for case in cases["rates"]:
            rows = case["input"]["rows"]
            order = case["expected"]
            assert sorted(order) == list(range(len(rows)))
            for i, j in zip(order, order[1:]):
                a, b = rows[i]
                c, d = rows[j]
                assert 0 <= a <= b <= 10**9 and 0 <= c <= d <= 10**9
                assert a * d > b * c or (a * d == b * c and i < j)
        for case in cases["shares"]:
            weights = [x for x, in case["input"]["rows"]]
            total = sum(weights)
            units = case["expected"]
            assert sum(units) == 11
            errors = [11 * w - n * total for w, n in zip(weights, units, strict=True)]
            assert max(errors) - min(errors) <= total
            # Equal remainders must favor earlier indices.
            for i, e in enumerate(errors):
                assert all(e - later < total for later in errors[i + 1:])
