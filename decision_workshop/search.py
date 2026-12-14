"""Compare a bounded family of trees using complete training groups only."""

from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction

from . import core, lab
from .outcomes import _report_number
from .sequence import outcome_labels


def _tree(key, name, depth, *, leaf=2, cutoff=0.0, balanced=False):
    return {"id": key, "name": name,
            "settings": {"max_depth": depth, "min_leaf": leaf,
                         "min_score": cutoff, "balanced_ties": balanced}}


def _choices(limit_range):
    if type(limit_range) is not bool:
        raise ValueError("limit_range must be true or false")
    choices = [
        _tree("simple", "Simple tree", 1),
        _tree("deep", "Deeper tree", 5),
        _tree("constant", "Most common training label", 0),
        _tree("careful-simple", "Simple tree at 80% cutoff", 1, cutoff=0.8),
        _tree("careful-deep", "Deeper tree at 80% cutoff", 5, cutoff=0.8),
        _tree("balanced", "Two levels with balanced split ties", 2, balanced=True),
        _tree("fine", "Deeper tree with smaller leaves", 5, leaf=1, balanced=True),
        _tree("supported", "Three levels with larger leaves", 3, leaf=4, balanced=True),
    ]
    if limit_range:
        for trial in choices:
            trial["settings"]["limit_range"] = True
    return choices


def _training(project):
    lab._validate_project(project)
    ids, groups, complete = set(), {}, []
    for index, case in enumerate(project["cases"], 1):
        try:
            lab._validate_case(project["task"], case, ids, groups)
        except ValueError as exc:
            raise ValueError(f"Case {index}: {exc}") from exc
        if case["split"] == "train" and None not in case["values"].values():
            complete.append(case)
    return sorted(complete, key=lambda case: case["id"])


def _labels(task, cases):
    return outcome_labels(task, [{k: v for k, v in case.items() if k != "incumbent"}
                                 for case in cases])


def _folds(task, groups):
    # Distribute larger groups first. Break size ties by a stable hash to avoid
    # depending on input order or sorting adjacent group names together.
    parts = [[] for _ in range(min(4, len(groups)))]
    for key in sorted(groups, key=lambda g: (-len(groups[g]), core.digest(g))):
        min(parts, key=len).extend(groups[key])
    for held in parts:
        # Labels pool results from equal observations. Pool only after splitting.
        train = (case for part in parts if part is not held for case in part)
        yield _labels(task, train), held


def _score(task, folds, settings):
    counts = Counter()
    net = worst = Fraction()
    for rows, held in folds:
        model = core.train(task, rows, **settings)
        for case in held:
            action = core.predict(model, case["state"], case["candidates"])["action"]
            if action is None:
                counts["fallbacks"] += 1
                continue
            values = case["values"]
            delta = Fraction(values[action]) - Fraction(values[case["incumbent"]])
            lab._number(_report_number(delta, "delta"), f"Case {case['id']} delta")
            counts["wins" if delta > 0 else "losses" if delta < 0 else "ties"] += 1
            net += delta
            worst = min(worst, delta)
    return {"net": net, "worst": worst, "wins": counts["wins"], "losses": counts["losses"],
            "ties": counts["ties"], "fallbacks": counts["fallbacks"]}


def _fit(task, complete, trial):
    return core.train(deepcopy(task), _labels(task, complete), **trial["settings"])


def fit_trial(project, trial_id, *, limit_range=False):
    """Refit a named configuration on complete training cases, without selecting it."""
    complete = _training(project)
    if trial_id == "current":
        return None
    for trial in _choices(limit_range):
        if trial["id"] == trial_id:
            return _fit(project["task"], complete, trial)
    raise ValueError("Unknown trial ID")


def search(project, budget=6, *, limit_range=False):
    """Select by total gain over current choices on the same out-of-fold cases.

    Fallbacks keep the current action and contribute zero. Worst is the largest
    single loss as a signed change, or zero when no case lost value.
    """
    choices = _choices(limit_range)
    if type(budget) is not int or not 1 <= budget <= len(choices):
        raise ValueError(f"budget must be an integer between 1 and {len(choices)}")
    complete = _training(project)
    task = project["task"]
    groups = defaultdict(list)
    for case in complete:
        groups[case["group"]].append(case)
    current = {"id": "current", "name": "Current choices", "settings": None, "net": 0,
               "worst": 0, "wins": 0, "losses": 0, "ties": len(complete), "fallbacks": 0}
    trials = [current]
    result = {"groups": len(groups), "complete": len(complete), "folds": 0, "trials": trials,
              "selected": "current", "model": None,
              "training_sha256": core.digest({"task": task, "unit": project["unit"], "cases": complete})}
    if not any(len(case["candidates"]) > 1 for case in complete):
        return dict(result, reason="Measure every option on training cases with at least two choices.")
    if len(groups) < 2:
        return dict(result, reason="Add complete training cases in at least two separate groups.")

    folds = list(_folds(task, groups))
    result["folds"] = len(folds)
    for choice in choices[:budget]:
        trials.append({**choice, **_score(task, folds, choice["settings"])})

    # Rank exact sums before rounding for JSON. Current wins every zero-gain tie.
    winner = max(trials, key=lambda t: (t["net"], -t["losses"], t["worst"],
                                        -t["settings"]["max_depth"] if t["settings"] else 1))
    for trial in trials:
        for field in ("net", "worst"):
            trial[field] = lab._number(_report_number(trial[field], field), field)
    if winner is current:
        return dict(result, reason="No trial improved on current choices across the training groups.")
    return dict(result, selected=winner["id"], model=_fit(task, complete, winner),
                reason="Highest net gain across training folds. Ties favor fewer losses, then a smaller "
                       "worst loss, then a shallower tree.")
