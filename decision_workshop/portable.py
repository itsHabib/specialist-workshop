"""Export a fitted classification tree and its decision rules as one Python file."""

import hashlib
import inspect
import json

from . import contracts, core, lab, tree


OBSERVATION_FORMAT = "decision-observation-v1"


def _validate_tree(node, features, categories, labels, depth=0):
    """Check both branches, including leaves a sample prediction might never visit."""
    contracts._object(node, "tree node")
    if "counts" in node:
        contracts._fields(node, ("counts",), "leaf")
        counts = node["counts"]
        contracts._fields(counts, labels, "leaf counts")
        if any(type(n) is not int or n < 0 for n in counts.values()) or not sum(counts.values()):
            raise ValueError("leaf counts must be nonnegative integers with a positive total")
        return counts

    contracts._fields(node, ("feature", "op", "value", "left", "right"), "split")
    feature, op, value = node["feature"], node["op"], node["value"]
    contracts._string(feature, "split feature")
    kind = features.get(feature)
    if depth >= 30 or kind not in ("number", "boolean", "category"):
        raise ValueError("invalid tree split")
    contracts._check_state({"features": {feature: kind}}, {feature: value})
    if op != ("<=" if kind == "number" else "=="):
        raise ValueError("invalid split operator")
    if kind == "category" and value not in categories[feature]:
        raise ValueError("split uses an unknown category")
    left = _validate_tree(node["left"], features, categories, labels, depth + 1)
    right = _validate_tree(node["right"], features, categories, labels, depth + 1)
    return {label: left[label] + right[label] for label in labels}


def _inference_data(model):
    if (not isinstance(model, dict) or model.get("format") != core.FORMAT
            or model.get("algorithm") != core.ALGORITHM):
        raise ValueError("select a supported classification tree to export")
    try:
        checksum = core.digest({key: value for key, value in model.items() if key != "sha256"})
    except (TypeError, RecursionError) as exc:
        raise ValueError("model must contain JSON data") from exc
    if checksum != model.get("sha256"):
        raise ValueError("model digest mismatch")
    cutoff = core.decision_min_score(model, None)
    task = model.get("task")
    contracts.validate_task(task)
    features, labels = task["features"], task["labels"]
    training = model.get("training")
    contracts._object(training, "training")
    categories = training.get("categories")
    contracts._fields(categories, [k for k, v in features.items() if v == "category"], "categories")
    for values in categories.values():
        contracts._strings(values, "seen categories")
        if not values:
            raise ValueError("missing training categories")
    counts = _validate_tree(model.get("tree"), features, categories, labels)
    if counts != training.get("label_counts") or sum(counts.values()) != training.get("rows"):
        raise ValueError("tree counts disagree with the training summary")
    policy = {"categories": categories}
    if model.get("settings", {}).get("limit_range") or "ranges" in training:
        limits = training.get("ranges")
        if model["settings"].get("limit_range") is not True or not limits:
            raise ValueError("inconsistent numeric range settings")
        contracts._fields(limits, [k for k, kind in features.items() if kind == "number"], "ranges")
        for bounds in limits.values():
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError("each range needs two endpoints")
            if lab._number(bounds[0], "lower bound") > lab._number(bounds[1], "upper bound"):
                raise ValueError("reversed numeric range")
        policy["ranges"] = limits
    return {
        "sha256": checksum, "algorithm": core.ALGORITHM, "min_score": cutoff,
        "task": {"features": features, "labels": labels},
        "training": policy, "tree": model["tree"],
    }


_HEADER = '''r"""Use this fitted tree to choose among the actions available now.

Save as decision.py alongside your program. Inspect FEATURES for the required
state fields and types and LABELS for the action names. UNIT and EXPERIMENT
identify the score unit and frozen version for Workshop exports. To try it, use

    from decision import FEATURES, LABELS, decide
    print(FEATURES, LABELS)
    result = decide(state, available_actions, current_action)
    print(result["action"], result["reasons"])

A missing (None) or empty candidate list keeps the current action. Otherwise
include the current action in the list. A fallback has proposed=None.

To bring new training data back to Decision Lab, use the same inputs and
record only measured values, in the original units (larger is better).
Supply a unique case ID, a new group shared by related cases, the actions
actually offered and at least the current action's measured value.

    import json
    from decision import observation
    row = observation(case_id, group, state, available_actions, current_action,
                      {current_action: measured_value})
    line = json.dumps(row, allow_nan=False) + "\\n"

Save one line per observation in a private JSONL file if you want to import
it. Omitted alternatives stay unknown. This module writes nothing. Keep
check cases separate from training. The tree and observations may be sensitive.
"""

import hashlib
import json
import math
import unicodedata

'''

_DECIDE = '''
# The fixed task was validated on export. Check each new input against it.
validate_state = _check_state
validate_candidates = _check_candidates
FEATURES = dict(_MODEL["task"]["features"])
LABELS = list(_MODEL["task"]["labels"])
UNIT = _MODEL.get("unit")
EXPERIMENT = _MODEL.get("experiment")
RANGES = {key: list(v) for key, v in _MODEL["training"].get("ranges", {}).items()}


def _prepare(node):
    # The percentages at a leaf are fixed. Compute the same rounded scores once.
    if "counts" in node:
        counts = node["counts"]
        total = sum(counts.values())
        best, preferred = _preference({label: n / total for label, n in counts.items()})
        return {**node, "vote": (best < _MODEL["min_score"], preferred)}
    return {**node, "left": _prepare(node["left"]), "right": _prepare(node["right"])}


_TREE = _prepare(_MODEL["tree"])
_CATEGORIES = [(k, frozenset(v)) for k, v in _MODEL["training"]["categories"].items()]
_LIMITS = list(_MODEL["training"].get("ranges", {}).items())


def decide(state, candidates, incumbent):
    """Return the eligible proposal, or retain the current action on review."""
    task = _MODEL["task"]
    validate_state(task, state)
    if candidates is not None:
        validate_candidates(task, candidates)
    if incumbent not in task["labels"] or (candidates and incumbent not in candidates):
        raise ValueError("incumbent must be a known action and available when candidates are supplied")
    below, preferred = _leaf(_TREE, state)["vote"]
    unfamiliar = outside = False
    for key, values in _CATEGORIES:
        if state[key] not in values:
            unfamiliar = True
            break
    for key, (low, high) in _LIMITS:
        if not low <= state[key] <= high:
            outside = True
            break
    reasons = _reasons(below, unfamiliar, outside, preferred, candidates)
    proposed = None if reasons else preferred
    return {"action": proposed if proposed is not None else incumbent,
            "proposed": proposed, "reasons": reasons, "model_sha256": _MODEL["sha256"]}


def observation(case_id, group, state, candidates, incumbent, values):
    """Return a training record with a replayable decision and measured values."""
    decision = decide(state, candidates, incumbent)
    if not candidates:
        raise ValueError("Record the actions actually offered, including the incumbent")
    _fields(values, (incumbent,), "values", optional=candidates)
    case = {"id": case_id, "group": group, "split": "train",
            "state": dict(state), "candidates": list(candidates), "incumbent": incumbent,
            "values": {label: values.get(label) for label in candidates}}
    _validate_case(_MODEL["task"], case, set(), {})
    source = {"experiment": EXPERIMENT, "unit": UNIT} if EXPERIMENT else {}
    return {"format": OBSERVATION_FORMAT, **source, **decision, "case": case}
'''


def export_python(model, experiment=None, unit=None) -> str:
    """Build a deterministic stdlib module from local source and a checked model."""
    data = _inference_data(model)
    if experiment is not None or unit is not None:
        lab._name(unit, "unit")
        lab._name(experiment, "experiment")
        data.update(experiment=experiment, unit=unit)
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    checksum = hashlib.sha256(payload.encode("ascii")).hexdigest()
    # Only a quoted JSON string crosses from the model into Python source.
    setup = f'''ALGORITHM = {core.ALGORITHM!r}
OBSERVATION_FORMAT = {OBSERVATION_FORMAT!r}
_CASE_FIELDS = {lab._CASE_FIELDS!r}
_MAX_NUMBER = {lab._MAX_NUMBER!r}
_PAYLOAD = {payload!r}
if hashlib.sha256(_PAYLOAD.encode("ascii")).hexdigest() != {checksum!r}:
    raise ValueError("exported tree digest mismatch")
_MODEL = json.loads(_PAYLOAD)

'''
    # Reuse the path, vote and fallback code while leaving out diagnostics.
    functions = (
        contracts._object, contracts._fields, contracts._string, contracts._strings,
        contracts._check_state, contracts._check_candidates,
        lab._number, lab._name, lab._text, lab._validate_features, lab._validate_case,
        tree._goes_left, tree._leaf, core._preference, core._reasons,
    )
    return _HEADER + setup + "\n\n".join(inspect.getsource(fn) for fn in functions) + "\n" + _DECIDE
