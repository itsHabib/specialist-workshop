"""Local inference for the selector trial. Only the built-in synthetic fit is served."""

from functools import cache

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from workshop import forecast_trial as trial
from workshop.lab_api import _body, _require


MAX_ROWS = 256
MAX_BYTES = 256 * 1024
BODY_LIMITS = {"/api/forecast/predict": MAX_BYTES, "/api/forecast/teach": 512}
SCOPE = (
    "Synthetic cue demonstration only. The risk trial had insufficient evidence. "
    "Direction can reverse and every candidate can miss. No outcome or confidence estimate."
)


async def _local(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    origins = request.headers.getlist("origin")
    if origins and origins != [str(request.base_url).rstrip("/")]:
        raise HTTPException(403, "Use the local origin.")
    if request.method == "GET":
        async for chunk in request.stream():
            if chunk:
                raise HTTPException(422, "Send the catalog request without a body.")
    if request.url.query:
        raise HTTPException(422, "Query parameters are disabled.")


router = APIRouter(prefix="/api/forecast", dependencies=[Depends(_local)])


@cache
def _demo():
    """Fit once in this process. Only development and calibration labels enter the fit."""
    from experiments.forecast_lab.worlds import generate

    rows, labels, split = generate("cue")
    inputs, owner = trial._inventory(rows, split)

    def pairs(phase):
        keys = sorted(k for k in inputs if owner[k[0]] == phase)
        targets = trial._targets([y for y in labels if owner[y["group"]] == phase], keys)
        return [(inputs[k], targets[k]) for k in keys if targets[k]["excluded"] is None]

    _, heads, training, _ = trial._train(pairs("development"), pairs("calibration"), None)
    return trial.config(rows[0]), heads, trial.digest(training)


def _selector(config, method, checkpoint_sha256):
    # JSON object keys are sorted for digests. Keep arm order in an explicit array.
    return dict(model=method, version=config["version"], alternatives=config["alternatives"],
                checkpoint_sha256=checkpoint_sha256)


def _predict(head, selector, rows, *, demo=False):
    if type(rows) is not list or not 1 <= len(rows) <= MAX_ROWS:
        raise ValueError(f"send 1 to {MAX_ROWS} forecast rows")
    seen = set()
    predictions = []
    for row in rows:
        trial.validate_forecast(row)
        if (row["version"] != selector["version"] or
                list(row["alternatives"]) != selector["alternatives"]):
            raise ValueError("check the candidate version, names and order")
        key = row["group"], row["case"]
        if key in seen:
            raise ValueError("duplicate group and case")
        seen.add(key)
        if demo:
            x, y = row["baseline"]
            if (type(x) is not int or type(y) is not int or
                    row["alternatives"] != {"a": [x, y + 8], "b": [x, y - 8]} or
                    not 3 <= x <= 10 or not -3 <= y <= 3 or
                    row["context"]["cue"] not in (-1, -0.4, 0, 0.4, 1)):
                raise ValueError("outside the paired-v1 synthetic demo support")
        candidates = trial.points(row)
        choice = list(candidates)[head.choose(row)]
        predictions.append(dict(group=row["group"], case=row["case"], choice=choice,
                                point=candidates[choice]))
    return dict(selector=selector, inputs_sha256=trial.digest(rows), predictions=predictions)


def predict_local(plan, receipt, method, rows, *, expected_sha256):
    """Use your own in-memory trial artifacts, pinned at commit by digest([plan, receipt])."""
    if trial.digest([plan, receipt]) != expected_sha256:
        raise ValueError("trial does not match the pinned digest")
    config, training = plan["config"], receipt["training"]
    if (receipt["plan_sha256"] != trial.digest(plan) or
            receipt["checkpoint_sha256"] != trial.digest(training) or method not in trial.HEADS):
        raise ValueError("invalid plan, training receipt or method")
    state = training[method]["checkpoint"]
    trial._fields(state, "weights margin hidden")
    weights = state["weights"]
    if (type(state["hidden"]) is not bool or state["hidden"] != (method == "hidden") or
            len(weights) != 1 + len(config["alternatives"]) or any(len(w) != 3 for w in weights)):
        raise ValueError("incompatible readout")
    for vector in weights:
        for weight in vector:
            trial._number(weight)
    trial._number(state["margin"])
    if state["margin"] < 0:
        raise ValueError("negative margin")
    selector = _selector(config, method, receipt["checkpoint_sha256"])
    return _predict(trial.Head(**state), selector, rows)


@router.get("/catalog")
def catalog():
    config, heads, checkpoint = _demo()
    return dict(
        scope=SCOPE, max_rows=MAX_ROWS, max_bytes=MAX_BYTES,
        selectors=[_selector(config, method, checkpoint) for method in heads],
        example=dict(group="demo", case="one", play="p0", cutoff=0, baseline=[5, 0],
                     alternatives={"a": [5, 8], "b": [5, -8]}, original="direct",
                     context={"cue": 1}, version=config["version"]),
    )


@router.post("/predict")
async def predict(request: Request):
    body = await _body(request, limit=BODY_LIMITS["/api/forecast/predict"])
    _require(body, "selector", "rows")
    selector = body["selector"]
    if type(selector) is not dict:
        raise HTTPException(422, "Select a catalog entry.")
    _require(selector, "model", "version", "alternatives", "checkpoint_sha256")
    config, heads, checkpoint = await run_in_threadpool(_demo)
    method = selector["model"]
    if type(method) is not str or method not in heads:
        raise HTTPException(422, "Unknown selector.")
    if selector != _selector(config, method, checkpoint):
        raise HTTPException(409, "Selector changed. Refresh the catalog.")
    try:
        return dict(scope=SCOPE, **_predict(heads[method], selector, body["rows"], demo=True))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc



@router.post("/teach")
async def teach(request: Request):
    """Bounded CPU exercise on generated points. Accept settings only."""
    from workshop.teaching_trial import run

    body = await _body(request, limit=BODY_LIMITS["/api/forecast/teach"])
    _require(body, "seed", "passes", "share")
    try:
        return await run_in_threadpool(run, **body)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
