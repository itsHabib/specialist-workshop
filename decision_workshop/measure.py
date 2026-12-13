"""Find missing comparisons and contradictory observations in training data."""

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
from math import dist, fsum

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


def _numeric_coverage(task, complete, incomplete):
    """Rank training examples by how well their numeric inputs represent the pool."""
    ranges = {}
    for key, kind in sorted(task["features"].items()):
        if kind == "number":
            values = [row["state"][key] for row in complete + incomplete]
            low, high = min(values), max(values)
            if low != high:
                ranges[key] = low, high - low
    if not ranges:
        return {}

    def point(row):
        return tuple((row["state"][k] - low) / span for k, (low, span) in ranges.items())

    # For a new point x, the energy distance between the enlarged sample
    # and the pool depends only on its distances to those two sets. Favor
    # a central point in the pool away from already well-sampled inputs.
    # Within each set a group shares one vote among its rows.
    all_rows = complete + incomplete
    measured = Counter(row["group"] for row in complete)
    sizes = Counter(row["group"] for row in all_rows)
    points = [(row["group"], point(row)) for row in all_rows]
    known, pending = points[:len(complete)], points[len(complete):]
    nearest = [min((dist(p, q) for _, q in known), default=0) for _, p in pending]
    scores = {}
    for row, (_, candidate) in zip(incomplete, pending, strict=True):
        distances = [dist(p, candidate) for _, p in points]
        pool = fsum(d / sizes[g] for d, (g, _) in zip(distances, points)) / len(sizes)
        spread = fsum(d / measured[g] for d, (g, _) in zip(distances, known))
        priority = spread - (len(measured) + 1) * pool
        closer = {g for (g, _), d, old in zip(pending, distances[len(known):], nearest)
                  if d < old}
        reason = "Balance the numeric inputs in measured cases against all training groups."
        if closer:
            count = len(closer)
            reason += (f" Cases in {count} {'group' if count == 1 else 'groups'} would have "
                       "a closer match.")
        if not measured:
            reason = "With no complete cases, favor a central example on numeric inputs."
        scores[row["id"]] = priority, reason, bool(closer) or not measured
    return scores


def _requests(task, complete, incomplete, groups, limit):
    if not incomplete or not limit:
        return []
    trials = [{k: v for k, v in case.items() if k != "incumbent"} for case in complete]
    models = list(lab._fit(task, trials)) if trials else []
    numeric = _numeric_coverage(task, complete, incomplete)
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
        gain, reason, gap = numeric.get(case["id"], (0, None, False))
        if reason:
            reasons.append(reason)
        if group not in groups:
            reasons.append(f"Group {group!r} has no complete training case.")
        if len(missing) == 1:
            reasons.append("One more measurement would complete this case.")
        else:
            reasons.append(f"This case needs {len(missing)} more measurements.")

        # A numeric gap deserves a measurement even if the trees agree on
        # keeping the original choice. Preserve the old order without gaps.
        useful = prediction is not None or gap
        priority = (not disagree, -len(unseen), not useful, group in groups, len(missing),
                    -coverage, -gain, prediction is None, case["id"])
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
