"""Local decision comparisons. Only an explicit save or restore moves the active version."""

import csv
from datetime import datetime, timezone
import json
import re
import threading
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse

from decision_workshop.core import digest
from decision_workshop.lab import evaluate, try_decision
from decision_workshop.table import read_table
from workshop import store

router = APIRouter()
_write_lock = threading.Lock()  # Workshop runs in one process.
_FORMAT = "decision-lab/1"


def _unique(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate JSON fields are ambiguous.")
    return record


def _invalid_number(_):
    raise ValueError("Use finite JSON numbers.")


async def _body(request: Request, *, limit: int | None = None):
    if limit is None:
        raw = await request.body()
    else:
        lengths = request.headers.getlist("content-length")
        if lengths and (len(lengths) != 1 or len(lengths[0]) > 12 or
                        not lengths[0].isascii() or not lengths[0].isdigit() or
                        int(lengths[0]) > limit):
            raise HTTPException(413, f"Send at most {limit} bytes.")
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > limit:
                raise HTTPException(413, f"Send at most {limit} bytes.")
            raw.extend(chunk)
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                          parse_constant=_invalid_number)
        # Escaped unpaired surrogates cannot be written to a UTF-8 checkpoint.
        json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError) as exc:
        raise HTTPException(422, f"Invalid JSON. {exc}") from exc
    if not isinstance(data, dict):
        raise HTTPException(422, "Send a JSON object.")
    return data


def _require(body, *keys):
    if set(body) != set(keys):
        raise HTTPException(422, "Expected fields: " + ", ".join(keys))


def _run(project):
    try:
        return evaluate(project)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _bundle(project, result, choice):
    models = {r["id"]: r["model"] for r in result["reports"]}
    if choice not in ("current", *models):
        raise HTTPException(422, "Choose the current behavior or a compared tree.")
    reports = [{k: v for k, v in report.items() if k != "model"} for report in result["reports"]]
    payload = dict(format=_FORMAT, project=project, choice=choice, model=models.get(choice),
                   training=result["training"], reports=reports)
    return {**payload, "sha256": digest(payload)}


def _replay(bundle):
    if not isinstance(bundle, dict) or bundle.get("format") != _FORMAT:
        raise HTTPException(422, "Choose a Decision lab v1 bundle.")
    project = bundle.get("project")
    result = _run(project)
    # Rebuild from observations, never execute or trust an imported model.
    if digest(bundle) != digest(_bundle(project, result, bundle.get("choice"))):
        raise HTTPException(422, "The saved model or evidence does not match a fresh comparison.")
    return result


def _example():
    return store.read_json(store.ROOT / "examples" / "decision-lab.json")


def _history():
    path = store.STATE / "decision-lab" / "history.json"
    return store.read_json(path) if path.exists() else []


def _head(history):
    return history[0]["revision"] if history else None


def _view(project, result, choice="current", history=None):
    if history is None:
        history = _history()
    starter = _example()
    view = dict(project=project, **result, choice=choice, history=history, revision=_head(history),
                example=project == starter, includes_example=project["task"] == starter["task"]
                and project["cases"][:len(starter["cases"])] == starter["cases"])
    # JS serializes 1.0 as 1, which changes the training digest. Preserve just the
    # affected rows for resubmission, including when the owner appends a case.
    view["exact_rows"] = {
        str(i): _encoded(row).decode() for i, row in enumerate(project["cases"])
        if any(type(v) is float and v.is_integer()
               for fields in (row["state"], row["values"]) for v in fields.values())
    }
    return view


def _saved(revision, history):
    if (not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{32}", revision)
            or not any(item["revision"] == revision for item in history)):
        raise HTTPException(404, "Saved version not found.")
    try:
        bundle = store.read_json(store.STATE / "decision-lab" / f"{revision}.json")
        if bundle["sha256"] != digest({k: v for k, v in bundle.items() if k != "sha256"}):
            raise ValueError
        return bundle
    except (FileNotFoundError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(409, "Saved version is missing or damaged. Check your local backup.") from exc


def _encoded(bundle):
    return json.dumps(bundle, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _save(bundle, result, expected):
    if len(_encoded(bundle)) + len(b'{"bundle":}') > 4_000_000:
        raise HTTPException(413, "Use fewer cases so the exported bundle can be imported again.")
    project = bundle["project"]
    with _write_lock:
        history = _history()
        if _head(history) != expected:
            raise HTTPException(409, "A newer version was saved. Reload before saving again.")
        revision = uuid.uuid4().hex
        entry = dict(revision=revision, name=project["task"]["name"], choice=bundle["choice"],
                     created_at=datetime.now(timezone.utc).isoformat())
        path = store.STATE / "decision-lab"
        store.atomic_json(path / f"{revision}.json", bundle)
        history.insert(0, entry)
        store.atomic_json(path / "history.json", history)
    return _view(project, result, bundle["choice"], history)


@router.get("/lab")
def lab():
    return FileResponse(store.ROOT / "static" / "lab.html")


@router.get("/api/lab")
def open_lab():
    history = _history()
    if not history:
        project = _example()
        return _view(project, _run(project), history=history)
    bundle = _saved(_head(history), history)
    return _view(bundle["project"], _replay(bundle), bundle["choice"], history)


@router.get("/api/lab/example")
def example():
    project = _example()
    return _view(project, _run(project))


@router.post("/api/lab/table")
def table(body=Depends(_body)):
    _require(body, "name", "unit", "text")
    try:
        project = read_table(body["name"], body["unit"], body["text"])
    except (ValueError, csv.Error) as exc:
        raise HTTPException(422, str(exc)) from exc
    return _view(project, _run(project))


@router.post("/api/lab/compare")
def compare(body=Depends(_body)):
    _require(body, "project")
    return _view(body["project"], _run(body["project"]))


@router.post("/api/lab/save")
def save(body=Depends(_body)):
    _require(body, "project", "choice", "expected")
    result = _run(body["project"])
    return _save(_bundle(body["project"], result, body["choice"]), result, body["expected"])


@router.post("/api/lab/restore")
def restore(body=Depends(_body)):
    _require(body, "revision", "expected")
    bundle = _saved(body["revision"], _history())
    return _save(bundle, _replay(bundle), body["expected"])


@router.get("/api/lab/export/{revision}")
def export(revision: str):
    bundle = _saved(revision, _history())
    return Response(_encoded(bundle), media_type="application/json", headers={
        "Content-Disposition": f'attachment; filename="decision-{revision}.json"',
        "Cache-Control": "no-store",
    })


@router.post("/api/lab/import")
def preview(body=Depends(_body)):
    _require(body, "bundle")
    bundle = body["bundle"]
    result = _replay(bundle)
    return _view(bundle["project"], result, bundle["choice"])


@router.post("/api/lab/try")
def try_case(body=Depends(_body)):
    _require(body, "project", "id", "state")
    try:
        return try_decision(body["project"], body["id"], body["state"])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
