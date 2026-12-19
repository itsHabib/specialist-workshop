"""Local measurement, bounded search and durable checks for Decision Lab."""

import csv
from datetime import datetime, timezone
import json
import re
import secrets
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Response

from decision_workshop import check, contracts, experiment, lab, lab_view, measure, observations
from decision_workshop.core import digest, numeric_ranges, predict
from decision_workshop.portable import export_python
from decision_workshop.table import add_inputs, read_choices, read_table
from workshop import decision_download, message_example as example, store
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
    # Preserve the check history across a rename or a change to the inputs.
    # Owners must retain stable case and group IDs.
    task = project["task"]
    for item in _runs():
        prior = item["frozen"]["proposal"]["project"]
        same_name = lab._name(prior["task"]["name"], "name") == lab._name(task["name"], "name")
        same_schema = (prior["task"]["features"] == task["features"]
                       and set(prior["task"]["labels"]) == set(task["labels"]))
        if not (same_name or same_schema):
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
    # A compact spreadsheet can expand beyond the request limit in JSON.
    # Leave room for the measurement list and search metadata during freeze.
    encoded = _encoded(project)
    if len(encoded) > 3_980_000:
        raise HTTPException(422, "The expanded project is too large. Use fewer rows or shorter inputs.")
    return dict(source=encoded.decode(), info=info, sample=sample, observed=observed)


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


def _plan(body, *fields):
    optional = [k for k in ("parent", "limit_range") if k in body]
    _require(body, "project", "budget", "added", *fields, *optional)
    project = body["project"]
    _call(measure.inspect_training, project, 0)
    _separate(project, project["cases"])
    ref = None
    if "parent" in body:
        parent = _read(body["parent"])["frozen"]
        ref = _call(experiment.reference, parent, project)
    return _call(experiment.plan, project, body["budget"], body["added"], ref,
                 body.get("limit_range", False))


def _ranges(project):
    complete = [c for c in project["cases"]
                if c["split"] == "train" and None not in c["values"].values()]
    return numeric_ranges(project["task"], complete)


@router.post("/search")
def search(body=Depends(_body)):
    proposal = _plan(body)
    return dict(sha256=proposal["sha256"], sweep=proposal["sweep"], without=proposal["without"],
                ranges=_ranges(proposal["project"]))


def _summary(item):
    frozen = item["frozen"]
    proposal = frozen["proposal"]
    choice = next(t for t in proposal["sweep"]["trials"] if t["id"] == frozen["choice"])
    ref = proposal["parent"]["reference"] if "parent" in proposal else None
    return dict(key=frozen["sha256"], parent=ref["key"] if ref else None,
                created_at=item["created_at"], choice_id=frozen["choice"],
                limit_range=proposal.get("limit_range", False),
                name=proposal["project"]["task"]["name"], choice=choice["name"],
                restored=item.get("restored", False), checked=item["receipt"] is not None)


def _comparisons(item):
    """The original check stays readable even if an extra file becomes damaged."""
    results = []
    if item["receipt"]:
        folder = _root() / "comparisons" / item["frozen"]["sha256"]
        for path in sorted(folder.glob("*.json")):
            try:
                sheet = store.read_json(path)
                if digest(sheet) != path.stem:
                    raise ValueError("Bad comparison digest.")
                results.append(dict(sheet=sheet, result=check.additional(item["receipt"], sheet)))
            except (ValueError, TypeError, OSError):
                results.append(dict(error=f"Could not read comparison {path.stem[:12]}."))
    return results


def _parent_available(frozen):
    proposal = frozen["proposal"]
    if "parent" not in proposal:
        return False
    ref = proposal["parent"]["reference"]
    if not _path(ref["key"]).is_file():
        return False
    prior = _read(ref["key"])["frozen"]
    return digest(experiment.reference(prior, proposal["project"])) == digest(ref)


def _view(item):
    frozen = item["frozen"]
    project = frozen["proposal"]["project"]
    return dict(**_summary(item), source=_encoded(project).decode(), sample=example.matches(project),
                model=frozen["model"], sweep=frozen["proposal"]["sweep"], receipt=item["receipt"],
                comparisons=_comparisons(item), parent_available=_parent_available(frozen),
                budget=frozen["proposal"]["budget"], ranges=_ranges(project),
                conflicts=measure.inspect_training(project, 0)["conflicts"],
                without=frozen["proposal"]["without"], added=frozen["proposal"]["added"])


@router.get("/runs")
def history():
    return sorted((_summary(item) for item in _runs()), key=lambda item: item["created_at"], reverse=True)


@router.get("/runs/{key}")
def get_run(key: str):
    return _view(_read(key))


@router.post("/freeze")
def freeze(body=Depends(_body)):
    proposal = _plan(body, "choice", "sha256")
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


def _rows(project, text):
    task = project["task"]
    sheet = _call(read_table, task["name"], project["unit"], text)
    if (sheet["task"]["features"] != task["features"]
            or set(sheet["task"]["labels"]) != set(task["labels"])):
        raise HTTPException(422, "Use exactly the inputs and action columns from the frozen project.")
    return sheet["cases"]


def _batch(project, body):
    if "text" in body:
        _require(body, "text")
        return _rows(project, body["text"])
    if "cases" in body:
        _require(body, "cases")
        return body["cases"]
    _require(body, "sample")
    if body["sample"] is not True or not example.matches(project):
        raise HTTPException(422, "This project needs a new batch from you.")
    earlier = (row for item in _runs() if item["receipt"]
               and item["frozen"]["proposal"]["project"]["task"] == project["task"]
               for row in item["receipt"]["cases"])
    return _call(example.new_batch, secrets.token_hex, earlier)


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


def _save_comparisons(item, sheets):
    """Validate every addition before saving any. Identical imports are a no-op."""
    key = item["frozen"]["sha256"]
    names = {lab._name(row["sheet"]["name"], "name"): row["sheet"]
             for row in _comparisons(item) if "sheet" in row}
    pending = {}
    for sheet in sheets:
        _call(check.additional, item["receipt"], sheet)
        name = lab._name(sheet["name"], "name")
        if name in names:
            if sheet != names[name]:
                raise HTTPException(409, "Use a distinct name for different choices.")
            continue
        path = _root() / "comparisons" / key / (digest(sheet) + ".json")
        if path.exists():
            raise HTTPException(409, "This saved comparison is damaged.")
        names[name] = pending[path] = sheet
    for path, sheet in pending.items():
        store.atomic_json(path, sheet)


@router.post("/runs/{key}/comparisons")
def compare_strategy(key: str, body=Depends(_body)):
    _require(body, "name", "text")
    with _lock:
        item = _read(key)
        if not item["receipt"]:
            raise HTTPException(409, "Finish the fresh check before comparing strategies.")
        sheet = dict(name=body["name"], choices=_call(read_choices, body["text"]),
                     receipt_sha256=item["receipt"]["sha256"])
        _save_comparisons(item, [sheet])
    return _view(item)


@router.post("/restore")
def restore(body=Depends(_body)):
    """Rebuild data from another installation. Never accept executable files."""
    _require(body, "files")
    files = body["files"]
    if not isinstance(files, list) or not all(isinstance(f, dict) for f in files):
        raise HTTPException(422, "Choose the evidence JSON and any comparison files.")
    bundles = [f for f in files if "frozen" in f]
    if len(bundles) != 1 or not bundles[0].get("receipt"):
        raise HTTPException(422, "Choose exactly one checked evidence file.")
    sheets = [f for f in files if "frozen" not in f]
    rebuilt = _call(experiment.reproduce, bundles[0])
    frozen = rebuilt["frozen"]
    project = frozen["proposal"]["project"]
    key = frozen["sha256"]
    path = _path(key)
    with _lock:
        saved = _read(key) if path.exists() else None
        if saved and saved["receipt"]:
            if saved["receipt"]["sha256"] != rebuilt["receipt"]["sha256"]:
                raise HTTPException(409, "This version already has a different check. Kept the local result.")
            _save_comparisons(saved, sheets)
            return _view(saved)
        _separate(project, project["cases"])
        _separate(project, rebuilt["receipt"]["cases"], testing=True)
        ref = frozen["proposal"].get("parent", {}).get("reference")
        if ref and _path(ref["key"]).exists() and not _parent_available(frozen):
            raise HTTPException(409, "The earlier version here does not match these measurements.")
        created = saved["created_at"] if saved else datetime.now(timezone.utc).isoformat()
        item = dict(**rebuilt, created_at=created, restored=True)
        _save_comparisons(item, sheets)
        store.atomic_json(path, item)
    return _view(item)


@router.get("/runs/{key}/download/{kind}")
def download(key: str, kind: str):
    item = _read(key)
    frozen = item["frozen"]

    def program():
        return _call(export_python, frozen["model"], key, frozen["proposal"]["project"]["unit"]).encode()

    def evidence():
        return _encoded(dict(frozen=frozen, receipt=item["receipt"]))

    if kind == "python":
        data, filename, media = program(), "decision.py", "text/plain"
    elif kind == "evidence":
        data, filename, media = evidence(), f"experiment-{key[:12]}.json", "application/json"
    elif kind == "lab":
        if item["receipt"] is None:
            raise HTTPException(409, "Finish the check before downloading a lab.")
        bundle = _call(experiment.reproduce, dict(frozen=frozen, receipt=item["receipt"]))
        data = _call(lab_view.render, bundle).encode()
        filename, media = f"lab-{key[:12]}.html", "text/html"
    elif kind == "bundle":
        if item["receipt"] is None:
            raise HTTPException(409, "Finish the check before downloading a report.")
        comparisons = _comparisons(item)
        if any("error" in row for row in comparisons):
            raise HTTPException(409, "A comparison is damaged. The original evidence is still available.")
        files = {"report.html": decision_download.report(item, comparisons).encode(),
                 "evidence.json": evidence()}
        if frozen["model"] is not None:
            files["decision.py"] = program()
        for i, row in enumerate(comparisons, 1):
            files[f"choices-{i}.json"] = _encoded(row["sheet"])
        data = decision_download.bundle(files)
        filename, media = f"decision-{key[:12]}.zip", "application/zip"
    else:
        raise HTTPException(404, "Download not found.")
    return Response(data, media_type=media, headers={
        "Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store",
    })


@router.post("/runs/{key}/inputs")
def extend_inputs(key: str, body=Depends(_body)):
    _require(body, "text")
    project = _read(key)["frozen"]["proposal"]["project"]
    expanded = _call(add_inputs, project, body["text"])
    names = sorted(expanded["task"]["features"].keys() - project["task"]["features"].keys())
    return {**_preview(expanded), "summary": dict(inputs=names, rows=len(project["cases"]))}


@router.post("/runs/{key}/observations")
def observe(key: str, body=Depends(_body)):
    frozen = _read(key)["frozen"]
    project = frozen["proposal"]["project"]
    if "table" in body:
        _require(body, "table")
        rows = _rows(project, body["table"])
        if not rows or any(row["split"] != "train" for row in rows):
            raise HTTPException(422, "Use train for each new training observation.")
        expanded = dict(project, cases=project["cases"] + rows)
        preview = _preview(expanded)
        if check.overlaps(project["cases"], rows):
            raise HTTPException(409, "Add new groups separate from earlier observations.")
        return {**preview, "summary": dict(rows=len(rows), table=True,
                                         complete=sum(None not in c["values"].values() for c in rows))}
    _require(body, "text")
    result = _call(observations.ingest, project, frozen["model"], body["text"], key)
    return {**_preview(result["project"]), "summary": result["summary"]}


def _try(model, body, sample):
    """A separate scratchpad. No changes to the frozen model, history or score."""
    if model is None:
        raise ValueError("There is no trained rule for the original choices.")
    measurement = None
    if sample and set(body) == {"text"}:
        state, measurement = example.typed(body["text"])
        candidates, current = ["plain", "gzip"], "plain"
    else:
        _require(body, "state", "candidates", "incumbent")
        state, candidates, current = body["state"], body["candidates"], body["incumbent"]
        lab._validate_features(model["task"], state)
        contracts.validate_candidates(model["task"], candidates)
        if current not in candidates:
            raise ValueError("Include the original choice among the available actions.")
    path = []
    result = predict(model, state, candidates, tree_path=path)
    action = result["action"] if result["action"] is not None else current
    return dict(state=state, action=action, proposed=result["action"], path=path,
                reasons=result["reasons"], measurement=measurement, model_sha256=model["sha256"])


@router.post("/runs/{key}/try")
def try_rule(key: str, body=Depends(_body)):
    frozen = _read(key)["frozen"]
    return _call(_try, frozen["model"], body, example.matches(frozen["proposal"]["project"]))
