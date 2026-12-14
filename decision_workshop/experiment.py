"""Freeze an experiment before comparing it on a later batch of observations."""

from copy import deepcopy
import re

from . import check, contracts, core
from .search import fit_trial, search


def _without(project, added):
    """Hide exactly the newly entered cells, keeping every other observation fixed."""
    if not isinstance(added, dict):
        raise ValueError("Supply new measurements by case ID.")
    before = deepcopy(project)
    train = {row["id"]: row for row in before["cases"] if row["split"] == "train"}
    for key, actions in added.items():
        if key not in train or not isinstance(actions, list) or not actions:
            raise ValueError("Choose a training case with measured alternatives.")
        row = train[key]
        for action in actions:
            if (not isinstance(action, str) or action == row["incumbent"]
                    or row["values"].get(action) is None):
                raise ValueError("Only newly measured alternative outcomes can be withheld.")
            row["values"][action] = None
    return before


def reference(frozen, project):
    """Describe how to recover the exact earlier inputs from an expanded project.

    Carry one direct predecessor, without nesting reports or copying its check data.
    A round can fill blanks, append observations or supply new input fields.
    Earlier data stays unchanged.
    """
    prior = frozen["proposal"]
    original = prior["project"]
    hidden = {}
    for old, new in zip(original["cases"], project["cases"]):
        labels = [key for key, value in old["values"].items()
                  if value is None and new["values"].get(key) is not None]
        if labels:
            hidden[old["id"]] = labels
    ref = dict(key=frozen["sha256"], count=len(original["cases"]), hidden=hidden,
               limit_range=prior.get("limit_range", False),
               input_sha256=core.digest(original), choice=frozen["choice"],
               model_sha256=frozen["model"]["sha256"] if frozen["model"] else None)
    new_inputs = sorted(project["task"]["features"].keys() - original["task"]["features"].keys())
    if new_inputs:
        ref["new_inputs"] = new_inputs
    return ref


def _previous(project, ref):
    contracts._fields(ref, ("key", "count", "hidden", "input_sha256", "choice", "model_sha256"),
                      "previous version", optional=("limit_range", "new_inputs"))
    if not isinstance(ref["key"], str) or not re.fullmatch("[a-f0-9]{64}", ref["key"]):
        raise ValueError("Expected the previous version’s full ID.")
    count = ref["count"]
    if type(count) is not int or not 0 < count <= len(project["cases"]):
        raise ValueError("Keep every earlier observation in the new project.")
    inputs = ref.get("new_inputs", [])
    contracts._strings(inputs, "new input names")
    if any(k not in project["task"]["features"] for k in inputs):
        raise ValueError("Keep all added input columns in the new project.")
    if count == len(project["cases"]) and not ref["hidden"] and not inputs:
        raise ValueError("Add new observations or inputs before comparing with this version.")
    before = _without(dict(project, cases=project["cases"][:count]), ref["hidden"])
    # Reconstruct the previous schema as well as its observations. The earlier
    # trainer never sees the newly added values, even in the label pooling step.
    for key in inputs:
        del before["task"]["features"][key]
        for row in before["cases"]:
            del row["state"][key]
    if core.digest(before) != ref["input_sha256"]:
        raise ValueError("Keep the previous inputs, choices and measured values unchanged.")
    model = fit_trial(before, ref["choice"], limit_range=ref.get("limit_range", False))
    if (model["sha256"] if model else None) != ref["model_sha256"]:
        raise ValueError("The previous rule could not be reproduced.")
    return model


def plan(project, budget, added, parent=None, limit_range=False):
    """Fit a candidate and recover its comparison from training data alone."""
    sweep = search(project, budget, limit_range=limit_range)
    if not sweep["folds"]:
        raise ValueError(sweep["reason"])
    before = _without(project, added)
    previous = search(before, budget, limit_range=limit_range) if added and parent is None else None
    proposal = dict(format="decision-experiment/1", project=deepcopy(project), budget=budget,
                    added=deepcopy(added), sweep=sweep, without=previous)
    if limit_range:
        proposal["limit_range"] = True
    if parent is not None:
        proposal["parent"] = dict(reference=deepcopy(parent), model=_previous(project, parent))
    return {**proposal, "sha256": core.digest(proposal)}


def freeze(proposal, choice):
    """Record an explicit selection, even when the user prefers a simpler alternative."""
    sweep = proposal["sweep"]
    if choice not in [trial["id"] for trial in sweep["trials"]]:
        raise ValueError("Choose an evaluated rule or keep the current decisions.")
    model = sweep["model"] if choice == sweep["selected"] else fit_trial(
        proposal["project"], choice, limit_range=proposal.get("limit_range", False))
    body = dict(proposal=proposal, choice=choice, model=model)
    return {**body, "sha256": core.digest(body)}


def grade(frozen, cases):
    """A later batch can measure a frozen choice, never retrain it."""
    proposal = frozen["proposal"]
    prior = proposal.get("parent") or proposal["without"]
    comparison = check.compare(proposal["project"], cases, frozen["model"],
                               previous=prior["model"] if prior else None,
                               include_previous=prior is not None)
    body = dict(frozen_sha256=frozen["sha256"], cases=deepcopy(cases), comparison=comparison)
    return {**body, "sha256": core.digest(body)}


def reproduce(bundle):
    """Rerun a downloaded experiment from its raw observations. Trust no imported code."""
    try:
        original = bundle["frozen"]
        source = original["proposal"]
        ref = source["parent"]["reference"] if "parent" in source else None
        proposal = plan(source["project"], source["budget"], source["added"], ref,
                        source.get("limit_range", False))
        locked = freeze(proposal, original["choice"])
        receipt = grade(locked, bundle["receipt"]["cases"]) if bundle["receipt"] is not None else None
    except (TypeError, KeyError, AttributeError, RecursionError) as exc:
        raise ValueError("Expected a Decision Lab experiment bundle.") from exc
    rebuilt = dict(frozen=locked, receipt=receipt)
    if core.digest(rebuilt) != core.digest(bundle):
        raise ValueError("The raw cases did not reproduce this saved rule or score.")
    return rebuilt


def main():
    """Check a downloaded receipt without starting the app or executing a saved rule."""
    import argparse
    import json
    from .contracts import read_json

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("evidence", help="Path to the downloaded experiment JSON")
    parser.add_argument("--compare", help="Optional saved strategy choices JSON for this exact check")
    args = parser.parse_args()
    try:
        rebuilt = reproduce(read_json(args.evidence))
        if args.compare:
            sheet = read_json(args.compare)
            additional = check.additional(rebuilt["receipt"], sheet)
    except (ValueError, RecursionError) as exc:
        parser.exit(1, f"Could not reproduce the experiment. {exc}\n")
    frozen, receipt = rebuilt["frozen"], rebuilt["receipt"]
    result = dict(reproduced=True, key=frozen["sha256"], choice=frozen["choice"],
                  model=frozen["model"]["sha256"] if frozen["model"] else None,
                  unit=frozen["proposal"]["project"]["unit"], checked=receipt is not None)
    if receipt:
        report = receipt["comparison"]
        result.update(total=report["total"], scored=report["scored"], net=report["net"],
                      groups=report["groups"], fixed=report["fixed"],
                      vs_previous=report.get("vs_previous"))
    if args.compare:
        result["additional"] = dict(name=sheet["name"], **additional)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
