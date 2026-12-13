"""Freeze an experiment before comparing it on a later batch of observations."""

from copy import deepcopy

from . import check, core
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
    A round can fill blanks or append new observations, never rewrite earlier data.
    """
    prior = frozen["proposal"]
    original = prior["project"]
    hidden = {}
    for old, new in zip(original["cases"], project["cases"]):
        labels = [key for key, value in old["values"].items()
                  if value is None and new["values"].get(key) is not None]
        if labels:
            hidden[old["id"]] = labels
    return dict(key=frozen["sha256"], count=len(original["cases"]), hidden=hidden,
                input_sha256=core.digest(original), choice=frozen["choice"],
                model_sha256=frozen["model"]["sha256"] if frozen["model"] else None)


def _previous(project, ref):
    count = ref["count"]
    if type(count) is not int or not 0 < count <= len(project["cases"]):
        raise ValueError("Keep every earlier observation in the new project.")
    if count == len(project["cases"]) and not ref["hidden"]:
        raise ValueError("Add new observations before comparing with this version.")
    before = _without(dict(project, cases=project["cases"][:count]), ref["hidden"])
    if core.digest(before) != ref["input_sha256"]:
        raise ValueError("Keep the previous inputs, choices and measured values unchanged.")
    model = fit_trial(before, ref["choice"])
    if (model["sha256"] if model else None) != ref["model_sha256"]:
        raise ValueError("The previous rule could not be reproduced.")
    return model


def plan(project, budget, added, parent=None):
    """Fit a candidate and recover its comparison from training data alone."""
    sweep = search(project, budget)
    if not sweep["folds"]:
        raise ValueError(sweep["reason"])
    before = _without(project, added)
    previous = search(before, budget) if added and parent is None else None
    proposal = dict(format="decision-experiment/1", project=deepcopy(project), budget=budget,
                    added=deepcopy(added), sweep=sweep, without=previous)
    if parent is not None:
        proposal["parent"] = dict(reference=deepcopy(parent), model=_previous(project, parent))
    return {**proposal, "sha256": core.digest(proposal)}


def freeze(proposal, choice):
    """Record an explicit selection, even when the user prefers a simpler alternative."""
    sweep = proposal["sweep"]
    if choice not in [trial["id"] for trial in sweep["trials"]]:
        raise ValueError("Choose an evaluated rule or keep the current decisions.")
    model = sweep["model"] if choice == sweep["selected"] else fit_trial(proposal["project"], choice)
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
        proposal = plan(source["project"], source["budget"], source["added"], ref)
        locked = freeze(proposal, original["choice"])
        receipt = grade(locked, bundle["receipt"]["cases"]) if bundle["receipt"] is not None else None
    except (TypeError, KeyError) as exc:
        raise ValueError("Expected a Decision Lab experiment bundle.") from exc
    rebuilt = dict(frozen=locked, receipt=receipt)
    if core.digest(rebuilt) != core.digest(bundle):
        raise ValueError("The raw cases did not reproduce this saved rule or score.")
    return rebuilt
