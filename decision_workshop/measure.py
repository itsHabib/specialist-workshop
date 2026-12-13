"""Find missing comparisons and contradictory observations in training data."""

from collections import defaultdict
from copy import deepcopy
from itertools import combinations

from . import core, lab
from .contracts import _object


def _training_cases(project):
    # Evaluation requires at least one complete training case and a dev split.
    # Measurement can start earlier, with only the original choices recorded.
    lab._validate_project(project)
    ids, groups = set(), {}
    train = []
    for index, case in enumerate(project["cases"], 1):
        try:
            lab._validate_case(project["task"], case, ids, groups)
        except ValueError as exc:
            raise ValueError(f"Case {index}: {exc}") from exc
        if case["split"] == "train":
            train.append(case)
    return train


def _conflicts(task, complete):
    """Return one pair with disjoint raw winners per indistinguishable input."""
    features = sorted(key for key, kind in task["features"].items() if kind != "text")
    examples = defaultdict(dict)
    for case in sorted(complete, key=lambda row: row["id"]):
        visible = tuple(case["state"][key] for key in features)
        key = visible, frozenset(case["candidates"])
        best = max(case["values"].values())
        winners = frozenset(name for name, value in case["values"].items() if value == best)
        examples[key].setdefault(winners, case["id"])

    conflicts = []
    for group in examples.values():
        for (left, first), (right, second) in combinations(group.items(), 2):
            if left.isdisjoint(right):
                a = [label for label in task["labels"] if label in left]
                b = [label for label in task["labels"] if label in right]
                conflicts.append({"first": first, "second": second,
                                  "first_best": a[0], "second_best": b[0],
                                  "first_winners": a, "second_winners": b})
                break
    return conflicts


def _prediction_reason(models, case, missing):
    proposals = []
    for _, name, model in models:
        action = core.predict(model, case["state"], case["candidates"])["action"]
        if action is not None:
            proposals.append((name.lower(), action))
    # A difference between two already measured proposals needs no replay.
    if not any(action in missing for _, action in proposals):
        return False, None
    if len(proposals) == 1:
        name, action = proposals[0]
        return False, f"The {name} proposes {action!r}, which has no measured value here."
    (first, a), (second, b) = proposals
    if a == b:
        return False, f"Both trees propose {a!r}, which has no measured value here."
    return True, f"The {first} proposes {a!r} and the {second} proposes {b!r}."


def _requests(task, complete, incomplete, groups, limit):
    if not incomplete or not limit:
        return []
    trials = [{k: v for k, v in case.items() if k != "incumbent"} for case in complete]
    models = list(lab._fit(task, trials)) if trials else []
    categories = sorted(key for key, kind in task["features"].items() if kind == "category")
    covered = {(key, row["state"][key]) for row in complete for key in categories}
    # Even with only original choices, prioritize a gap shared by more groups.
    gaps = defaultdict(set)
    for row in incomplete:
        for key in categories:
            pair = key, row["state"][key]
            if pair not in covered:
                gaps[pair].add(row["group"])
    by_group = defaultdict(list)
    for case in incomplete:
        state, group = case["state"], case["group"]
        missing = [label for label in task["labels"]
                   if label in case["values"] and case["values"][label] is None]
        reasons = []
        disagree, prediction = _prediction_reason(models, case, missing)
        if prediction:
            reasons.append(prediction)
        unseen = [key for key in categories if (key, state[key]) in gaps]
        coverage = 0
        if unseen:
            key = max(unseen, key=lambda name: len(gaps[name, state[name]]))
            coverage = len(gaps[key, state[key]])
            reasons.append(f"No complete training case has {key} = {state[key]!r}.")
            if coverage > 1:
                reasons.append(f"This value occurs in {coverage} training groups.")
        if group not in groups:
            reasons.append(f"Group {group!r} has no complete training case.")
        if len(missing) == 1:
            reasons.append("One more measurement would complete this case.")
        else:
            reasons.append(f"This case needs {len(missing)} more measurements.")

        priority = (not disagree, -len(unseen), prediction is None, group in groups,
                    len(missing), -coverage, case["id"])
        request = {"id": case["id"], "group": group, "missing": missing, "reasons": reasons}
        by_group[group].append((priority, request))

    # Consider the best case from each group before any group's second case.
    ranked = [(index, priority, request) for rows in by_group.values()
              for index, (priority, request) in enumerate(sorted(rows))]
    return [request for _, _, request in sorted(ranked)[:limit]]


def inspect_training(project, limit=5):
    """Prioritize up to limit incomplete cases using training evidence alone."""
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    complete, incomplete = [], []
    for case in _training_cases(project):
        if None in case["values"].values():
            incomplete.append(case)
        else:
            complete.append(case)
    groups = {case["group"] for case in complete}
    task = project["task"]
    return {"complete": len(complete), "incomplete": len(incomplete), "groups": len(groups),
            "requests": _requests(task, complete, incomplete, groups, limit),
            "conflicts": _conflicts(task, complete)}


def complete_case(project, case_id, values):
    """Return a fresh project with one or more missing training outcomes filled."""
    train = _training_cases(project)
    case = next((row for row in train if row["id"] == case_id), None)
    if case is None:
        raise ValueError("Choose an existing training case")
    _object(values, "values")
    if not values:
        raise ValueError("Provide at least one measured value")
    for label, value in values.items():
        if label not in case["values"] or case["values"][label] is not None:
            raise ValueError(f"Only unmeasured candidates can be filled, got {label!r}")
        lab._number(value, f"values.{label}")
    updated = deepcopy(project)
    target = next(row for row in updated["cases"] if row["id"] == case_id)
    target["values"] = {**target["values"], **values}
    return updated
