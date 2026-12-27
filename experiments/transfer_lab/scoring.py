"""Exact all-case grading on one paired, twenty-task exam."""

from __future__ import annotations

import math
from itertools import combinations

ARMS = ("small", "current", "coached", "strong")
TASK_COUNT = 20
GOAL_PERCENT = 70


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    return type(value) is str and bool(value.strip()) and value == value.strip()


def _key(value):
    """A strict JSON comparison key, including types even inside arrays and objects."""
    kind = type(value)
    if kind is list:
        return list, tuple(_key(item) for item in value)
    if kind is dict and all(type(name) is str for name in value):
        return dict, frozenset((name, _key(item)) for name, item in value.items())
    if value is None or kind in (str, bool, int) or (kind is float and math.isfinite(value)):
        return kind, value
    raise ValueError("expected a finite JSON value")


def _exam(tasks):
    _require(type(tasks) is list and len(tasks) == TASK_COUNT, "expected exactly 20 tasks")
    expected, baseline = {}, {}
    for task in tasks:
        _require(type(task) is dict and _text(task.get("id")), "invalid task id")
        name = task["id"]
        _require(name not in expected, "duplicate task id")
        problem = task.get("problem")
        _require(type(problem) is str and problem.strip(), f"{name}: missing problem")
        _require(type(task.get("examples")) is list, f"{name}: missing examples")
        cases = task.get("cases")
        _require(type(cases) is list and cases, f"{name}: missing cases")
        expected[name], baseline[name] = [], []
        seen = set()
        for case in cases:
            _require(type(case) is dict and {"input", "expected", "baseline"} <= case.keys(),
                     f"{name}: incomplete case")
            key = _key(case["input"])
            _require(key not in seen, f"{name}: duplicate case input")
            seen.add(key)
            expected[name].append(_key(case["expected"]))
            baseline[name].append(case["baseline"])
    return expected, baseline


def _grade(expected, answers, arm):
    _require(type(answers) is dict and answers.keys() == expected.keys(),
             f"{arm}: answers must cover exactly the exam task ids")
    failures, counts = {}, {}
    for name, targets in expected.items():
        values = answers[name]
        _require(type(values) is list and len(values) == len(targets),
                 f"{arm}/{name}: expected one prediction per case")
        misses = [i for i, value in enumerate(values) if _key(value) != targets[i]]
        counts[name] = len(misses)
        if misses:
            failures[name] = misses
    solved = len(expected) - len(failures)
    return {"solved": solved, "accuracy": solved / len(expected),
            "failures": failures, "missed_cases": counts}


def _pair(left, right):
    a, b = left["failures"].keys(), right["failures"].keys()
    wins, losses = sorted(b - a), sorted(a - b)
    return {"wins": len(wins), "losses": len(losses), "ties": TASK_COUNT - len(wins) - len(losses),
            "won": wins, "lost": losses}


def score(tasks, submissions):
    """Reject incomplete comparisons. JSON loaders must reject duplicate keys before calling."""
    expected, baseline = _exam(tasks)
    _require(type(submissions) is dict and submissions.keys() == set(ARMS),
             "expected exactly small, current, coached and strong")
    arms = {"baseline": _grade(expected, baseline, "baseline")}
    for arm in ARMS:
        entry = submissions[arm]
        _require(type(entry) is dict and _text(entry.get("model")), f"{arm}: invalid model")
        budget = entry.get("budget")
        _require(type(budget) is int and budget > 0, f"{arm}: invalid budget")
        arms[arm] = _grade(expected, entry.get("answers"), arm)
        arms[arm].update(model=entry["model"], budget=budget)

    _require(len({arms[a]["budget"] for a in ARMS}) == 1, "budgets must match")
    _require(arms["small"]["model"] == arms["current"]["model"] == arms["coached"]["model"],
             "small, current and coached must use the same model")
    _require(arms["strong"]["model"] != arms["small"]["model"], "expected distinct strong model")

    gap = arms["strong"]["solved"] - arms["small"]["solved"]
    gain = arms["coached"]["solved"] - arms["small"]["solved"]
    return {
        "task_count": len(expected),
        "arms": arms,
        "paired": {f"{a}_vs_{b}": _pair(arms[a], arms[b])
                   for a, b in combinations(("coached", "current", "small", "strong", "baseline"), 2)},
        "frontier_gap": gap,
        "gap_closure": gain / gap if gap > 0 else None,
        "goal": GOAL_PERCENT / 100,
        "goal_met": gain * 100 >= GOAL_PERCENT * gap if gap > 0 else None,
        "limitations": [
            "Model identity and budget are self-reported. Actual cost and usage are unverified.",
            "Exact answers measure performance on these tasks only. Originality is unmeasured.",
            "Gap closure divides coached minus small by strong minus small in solved tasks. "
            "A nonpositive gap makes the goal undefined. A small gap makes the ratio unstable.",
        ],
    }
