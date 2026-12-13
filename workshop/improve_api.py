"""Local measurement, bounded search and durable checks for Decision Lab."""

import csv
from datetime import datetime, timezone
import json
import re
import secrets
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Response

from decision_workshop import check, experiment, measure
from decision_workshop.core import digest
from decision_workshop.portable import export_python
from decision_workshop.table import read_table
from workshop import message_example as example, store
from workshop.lab_api import _body, _encoded, _require


router = APIRouter(prefix="/api/improve")
_lock = Lock()


def _call(function, *args):
    try:
        return function(*args)
    except (ValueError, csv.Error) as exc:
        raise HTTPException(422, str(exc)) from exc


def _root():
    return store.STATE / "experiments"


def _path(key):
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        raise HTTPException(404, "Experiment not found.")
    return _root() / f"{key}.json"


def _read(key):
    try:
        item = store.read_json(_path(key))
        locked = item["frozen"]
        receipt = item["receipt"]
        if locked["sha256"] != key or (receipt and receipt["frozen_sha256"] != key):
            raise ValueError
        for obj in (locked, receipt):
            if obj is not None and digest({k: v for k, v in obj.items() if k != "sha256"}) != obj["sha256"]:
                raise ValueError
        return item
    except FileNotFoundError as exc:
        raise HTTPException(404, "Experiment not found.") from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(409, "Experiment data is damaged. Check your exported copy.") from exc


def _runs():
    for path in _root().glob("*.json"):
        yield _read(path.stem)


def _separate(project, rows, testing=False):
    # The owner supplies stable IDs and group names. A renamed project with the
    # same features and actions still shares this local evaluation history.
    task = project["task"]
    for item in _runs():
        prior = item["frozen"]["proposal"]["project"]
        if (prior["task"]["features"] != task["features"]
                or set(prior["task"]["labels"]) != set(task["labels"])):
            continue
        if testing and check.overlaps(prior["cases"], rows):
            raise HTTPException(409, "These IDs or groups appeared in an earlier experiment. Use fresh cases.")
        if item["receipt"] and check.overlaps(item["receipt"]["cases"], rows):
            raise HTTPException(409, "These IDs or groups were already checked. Keep those observations separate.")


def _preview(project, observed=()):
    info = _call(measure.inspect_training, project)
    if not info["complete"] and not info["incomplete"]:
        raise HTTPException(422, "Include at least one training row with a measured original choice.")
    _separate(project, project["cases"])
    sample = example.matches(project)
    if sample:
        for request in info["requests"]:
            request["input"] = example.preview(request["id"])
    # Preserve integral floats across JavaScript round trips.
    return dict(source=_encoded(project).decode(), info=info, sample=sample, observed=observed)


@router.get("/example")
def starter():
    return _preview(example.project())


@router.post("/open")
def open_project(body=Depends(_body)):
    if "project" in body:
        _require(body, "project")
        return _preview(body["project"])
    _require(body, "name", "unit", "text")
    return _preview(_call(read_table, body["name"], body["unit"], body["text"]))


@router.post("/record")
def record(body=Depends(_body)):
    _require(body, "project", "id", "values")
    project = _call(measure.complete_case, body["project"], body["id"], body["values"])
    if example.matches(body["project"]):
        raise HTTPException(422, "Use local replay to record a built-in measurement.")
    return _preview(project, [dict(id=body["id"], values=body["values"])])


@router.post("/replay")
def replay(body=Depends(_body)):
    _require(body, "project", "count")
    project, count = body["project"], body["count"]
    _call(measure.inspect_training, project, 0)
    if not example.matches(project) or type(count) is not int or not 1 <= count <= 24:
        raise HTTPException(422, "Replay 1–24 messages from the built-in experiment.")
    observed = []
    for _ in range(count):
        queue = measure.inspect_training(project, 1)["requests"]
        if not queue:
            break
        request = queue[0]
        result = example.replay(request["id"])
        result.update(values={"gzip": result["saved"]}, reasons=request["reasons"])
        observed.append(result)
        project = measure.complete_case(project, request["id"], result["values"])
    return _preview(project, observed)


def _plan(body):
    project = body["project"]
    _call(measure.inspect_training, project, 0)
    _separate(project, project["cases"])
    return _call(experiment.plan, project, body["budget"], body["added"])


@router.post("/search")
def search(body=Depends(_body)):
    _require(body, "project", "budget", "added")
    proposal = _plan(body)
    return dict(sha256=proposal["sha256"], sweep=proposal["sweep"], without=proposal["without"])


def _summary(item):
    frozen = item["frozen"]
    proposal = frozen["proposal"]
    choice = next(t for t in proposal["sweep"]["trials"] if t["id"] == frozen["choice"])
    return dict(key=frozen["sha256"], created_at=item["created_at"],
                name=proposal["project"]["task"]["name"], choice=choice["name"],
                checked=item["receipt"] is not None)


def _view(item):
    frozen = item["frozen"]
    project = frozen["proposal"]["project"]
    return dict(**_summary(item), source=_encoded(project).decode(), sample=example.matches(project),
                model=frozen["model"], sweep=frozen["proposal"]["sweep"], receipt=item["receipt"],
                without=frozen["proposal"]["without"], added=frozen["proposal"]["added"])


@router.get("/runs")
def history():
    return sorted((_summary(item) for item in _runs()), key=lambda item: item["created_at"], reverse=True)


@router.get("/runs/{key}")
def get_run(key: str):
    return _view(_read(key))


@router.post("/freeze")
def freeze(body=Depends(_body)):
    _require(body, "project", "budget", "added", "choice", "sha256")
    proposal = _plan(body)
    if body["sha256"] != proposal["sha256"]:
        raise HTTPException(409, "The inputs or results changed. Compare the rules again.")
    frozen = _call(experiment.freeze, proposal, body["choice"])
    path = _path(frozen["sha256"])
    with _lock:
        if path.exists():
            return _view(_read(path.stem))
        _separate(body["project"], body["project"]["cases"])
        item = dict(created_at=datetime.now(timezone.utc).isoformat(), frozen=frozen, receipt=None)
        store.atomic_json(path, item)
    return _view(item)


def _batch(project, body):
    if "text" in body:
        _require(body, "text")
        task = project["task"]
        sheet = _call(read_table, task["name"], project["unit"], body["text"])
        if (sheet["task"]["features"] != task["features"]
                or set(sheet["task"]["labels"]) != set(task["labels"])):
            raise HTTPException(422, "Use exactly the inputs and action columns from the frozen project.")
        return sheet["cases"]
    if "cases" in body:
        _require(body, "cases")
        return body["cases"]
    _require(body, "sample")
    if body["sample"] is not True or not example.matches(project):
        raise HTTPException(422, "This project needs a new batch from you.")
    return example.fresh("batch-" + secrets.token_hex(8))


@router.post("/runs/{key}/check")
def verify(key: str, body=Depends(_body)):
    with _lock:
        item = _read(key)
        if item["receipt"] is not None:
            raise HTTPException(409, "This version has already been checked. Reopen the saved report.")
        frozen = item["frozen"]
        project = frozen["proposal"]["project"]
        cases = _batch(project, body)
        receipt = _call(experiment.grade, frozen, cases)
        _separate(project, cases, testing=True)
        item["receipt"] = receipt
        store.atomic_json(_path(key), item)
    return _view(item)


@router.get("/runs/{key}/download/{kind}")
def download(key: str, kind: str):
    item = _read(key)
    if kind == "python":
        data = _call(export_python, item["frozen"]["model"]).encode()
        filename, media = "decision.py", "text/plain"
    elif kind == "evidence":
        data = _encoded(dict(frozen=item["frozen"], receipt=item["receipt"]))
        filename, media = f"experiment-{key[:12]}.json", "application/json"
    else:
        raise HTTPException(404, "Download not found.")
    return Response(data, media_type=media, headers={
        "Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store",
    })
