"""Compare two local trees with the current choices on held-out development cases."""

from collections import Counter
from fractions import Fraction
import unicodedata

from . import core
from .contracts import _fields, _object, _string, validate_candidates, validate_state, validate_task
from .outcomes import _report_number
from .sequence import outcome_labels


_CASE_FIELDS = ("id", "group", "split", "state", "candidates", "incumbent", "values")
_MAX_NUMBER = 2**53 - 1  # Preserve integers across a browser JSON round trip.


def _number(value, field):
    if type(value) not in (int, float) or not -_MAX_NUMBER <= value <= _MAX_NUMBER:
        raise ValueError(f"{field} must be a finite number between {-_MAX_NUMBER} and {_MAX_NUMBER}")
    return value


def _name(value, field):
    _string(value, field)
    if len(value) > 128 or not value.isprintable() or value != value.strip():
        raise ValueError(f"{field} must use 1–128 printable characters without outer whitespace")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _text(value, field):
    if len(value) > 4096 or not value.translate({9: None, 10: None, 13: None}).isprintable():
        raise ValueError(f"{field} must use at most 4096 printable characters or line breaks")


def _validate_project(project):
    _fields(project, ("task", "cases", "unit"), "project")
    _name(project["unit"], "unit")
    if not isinstance(project["cases"], list) or len(project["cases"]) > 1000:
        raise ValueError("cases must be a list of at most 1000 cases")
    task = project["task"]
    _object(task, "task")
    # Labels can appear verbatim in errors for missing descriptions.
    if isinstance(task.get("labels"), list):
        if len(task["labels"]) > 12:
            raise ValueError("Use at most 12 labels")
        for label in task["labels"]:
            _name(label, "label")
    validate_task(task)
    if len(task["features"]) > 24:
        raise ValueError("Use at most 24 features")
    for field in ("name", "version"):
        _name(task[field], f"task.{field}")
    for key in task["features"]:
        _name(key, "feature name")
    if "question" in task:
        _text(task["question"], "question")
    for description in task.get("descriptions", {}).values():
        _text(description, "description")


def _validate_features(task, state):
    validate_state(task, state)
    for feature, value in state.items():
        if task["features"][feature] == "number":
            _number(value, f"state.{feature}")
        elif isinstance(value, str):
            _text(value, f"state.{feature}")


def _validate_case(task, case, ids, groups):
    _fields(case, _CASE_FIELDS, "case")
    key = _name(case["id"], "id")
    if key in ids:
        raise ValueError(f"Duplicate case id {case['id']!r}")
    ids.add(key)
    group = _name(case["group"], "group")
    if case["split"] not in ("train", "dev"):
        raise ValueError("split must be train or dev")
    previous = groups.setdefault(group, (case["group"], case["split"]))
    if previous[1] != case["split"]:
        raise ValueError(f"Keep group {case['group']!r} in one split. It occurs in both train and dev")
    if previous[0] != case["group"]:
        raise ValueError(f"Use one spelling for group {previous[0]!r}")

    _validate_features(task, case["state"])
    validate_candidates(task, case["candidates"])
    _fields(case["values"], case["candidates"], "values")
    for label, value in case["values"].items():
        if value is not None:
            _number(value, f"values.{label}")
    current = case["incumbent"]
    if current not in case["candidates"] or case["values"][current] is None:
        raise ValueError("The incumbent must be an offered candidate with a known value")


def _report(model, dev, identifier, name):
    cases = []
    counts = Counter()
    net = Fraction()
    for case in dev:
        path = []
        decision = core.predict(model, case["state"], case["candidates"], tree_path=path)
        proposed, current = decision["action"], case["incumbent"]
        values = case["values"]
        reasons = decision["reasons"]
        if proposed is None:
            status, delta = "fallback", 0
        elif values[proposed] is None:
            status, delta, reasons = "unknown", None, ["unobserved_value"]
        else:
            # Sum before converting to JSON so small gains survive large offsetting pairs.
            difference = Fraction(values[proposed]) - Fraction(values[current])
            net += difference
            delta = _number(_report_number(difference, "delta"), f"Case {case['id']} delta")
            status = "win" if delta > 0 else "loss" if delta < 0 else "tie"
        counts[status] += 1
        cases.append({"id": case["id"], "current": current, "proposed": proposed,
                      "status": status, "delta": delta, "reasons": reasons, "path": path})
    return {"id": identifier, "name": name, "model": model, "cases": cases,
            "wins": counts["win"], "losses": counts["loss"], "ties": counts["tie"],
            "fallbacks": counts["fallback"], "unknown": counts["unknown"],
            "net": _number(_report_number(net, "net"), "net")}


def _partition(project):
    task = project["task"]
    ids, groups = set(), {}
    train, dev = [], []
    skipped = 0
    for index, case in enumerate(project["cases"], 1):
        try:
            _validate_case(task, case, ids, groups)
        except ValueError as exc:
            raise ValueError(f"Case {index}: {exc}") from exc
        if case["split"] == "dev":
            dev.append(case)
        elif None in case["values"].values():
            skipped += 1
        else:
            train.append({key: value for key, value in case.items() if key != "incumbent"})
    if not train:
        raise ValueError("Add at least one train case with a known value for every candidate")
    if not dev:
        raise ValueError("Add at least one dev case in a separate group")
    return train, dev, skipped


def _fit(task, train):
    rows = outcome_labels(task, train)
    for identifier, name, depth in (("simple", "Simple tree", 1), ("deep", "Deeper tree", 5)):
        model = core.train(task, rows, max_depth=depth, min_leaf=2)
        yield identifier, name, model


def evaluate(project):
    """Use complete training outcomes only. Neither comparison selects a policy."""
    _validate_project(project)
    train, dev, skipped = _partition(project)
    reports = [_report(model, dev, key, name) for key, name, model in _fit(project["task"], train)]
    return {"training": {"used": len(train), "skipped": skipped}, "reports": reports}


def try_decision(project, case_id, state):
    """Change the visible facts of one dev case. No outcomes are inferred or recorded."""
    _validate_project(project)
    train, dev, _ = _partition(project)
    case = next((row for row in dev if row["id"] == case_id), None)
    if case is None:
        raise ValueError("Choose a development case to try.")
    _validate_features(project["task"], state)
    answers = []
    for key, name, model in _fit(project["task"], train):
        path = []
        prediction = core.predict(model, state, case["candidates"], tree_path=path)
        answers.append(dict(id=key, name=name, path=path, proposed=prediction["action"],
                            reasons=prediction["reasons"], model_sha256=model["sha256"]))
    return answers
