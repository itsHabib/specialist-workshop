"""Exercise the actual Workshop router and compare to pre-reveal trial forecasts."""

import json

from fastapi.testclient import TestClient
import pytest

from experiments.forecast_lab.worlds import generate
from workshop import forecast_api as service
from workshop import forecast_trial as trial
from workshop import store
from workshop.app import app


CATALOG = "/api/forecast/catalog"
PREDICT = "/api/forecast/predict"


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Skip the workbench startup (which owns unrelated jobs and skills).
    monkeypatch.setattr(store, "STATE", tmp_path)
    monkeypatch.delenv("WORKSHOP_REFERENCE_URL", raising=False)
    monkeypatch.delenv("WORKSHOP_REFERENCE_KEY", raising=False)
    client = TestClient(app)
    yield client
    client.close()
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def body(client):
    catalog = client.get(CATALOG).json()
    selector = next(s for s in catalog["selectors"] if s["model"] == "risk")
    return dict(selector=selector, rows=[catalog["example"]])


def test_match_frozen_forecasts_and_local_checkpoint(client):
    rows, labels, split = generate("cue")
    result = trial.evaluate(rows, labels, split)
    plan, receipt = json.loads(json.dumps([result["plan"], result["receipt"]]))
    held = [r for r in rows if r["group"] in split["held"]]
    expected = {(f["group"], f["case"]): f["predictions"] for f in result["forecasts"]}
    catalog = client.get(CATALOG).json()
    assert {s["model"] for s in catalog["selectors"]} == set(trial.HEADS)
    for selector in catalog["selectors"]:
        method = selector["model"]
        assert selector["checkpoint_sha256"] == receipt["checkpoint_sha256"]
        reply = client.post(PREDICT, json=dict(selector=selector, rows=held))
        assert reply.status_code == 200
        data = reply.json()
        assert data.pop("scope") == catalog["scope"]
        assert data == service.predict_local(plan, receipt, method, held,
                                             expected_sha256=trial.digest([plan, receipt]))
        assert data["selector"] == selector
        assert data["inputs_sha256"] == trial.digest(held)
        assert len(data["predictions"]) == len(held)
        for row, forecast in zip(held, data["predictions"], strict=True):
            key = row["group"], row["case"]
            assert forecast["point"] == expected[key][method]
            assert trial.points(row)[forecast["choice"]] == forecast["point"]
    for field in ("weights", "training", "outcome", "oracle", "source", "WORKSHOP_REFERENCE_KEY"):
        assert f'"{field}":' not in json.dumps([catalog, data])
    pin = trial.digest([plan, receipt])
    receipt["training"]["risk"]["checkpoint"]["weights"][0] = (1, 2, 3)
    with pytest.raises(ValueError, match="pinned"):
        service.predict_local(plan, receipt, "risk", held, expected_sha256=pin)
    with pytest.raises(ValueError, match="training receipt"):
        service.predict_local(plan, receipt, "risk", held, expected_sha256=trial.digest([plan, receipt]))


def test_new_cases_and_stale_selector(client, body):
    row = body["rows"][0]
    for cue, choice in [(1, "a"), (0, "direct"), (-1, "b")]:
        row["context"]["cue"] = cue
        response = client.post(PREDICT, json=body)
        assert response.json()["predictions"][0]["choice"] == choice
        assert response.headers["cache-control"] == "no-store"
        assert "default-src 'self'" in response.headers["content-security-policy"]
    for change in [dict(checkpoint_sha256="0" * 64), dict(version="old"),
                   dict(alternatives=["b", "a"])]:
        stale = {**body["selector"], **change}
        assert client.post(PREDICT, json={**body, "selector": stale}).status_code == 409


def test_reject_extras_poison_and_unsupported_cases(client, body):
    row = body["rows"][0]
    for patch in [
        dict(outcome=[1, 2]), dict(context=dict(cue=1, protected=True)),
        dict(alternatives={"b": [5, -8], "a": [5, 8]}), dict(alternatives={"a": [5, -8], "b": [5, 8]}),
        dict(version="other"), dict(cutoff=False), dict(context=dict(cue=0.8)), dict(baseline=[True, 0]),
    ]:
        assert client.post(PREDICT, json={**body, "rows": [{**row, **patch}]}).status_code == 422
    for patch in [
        dict(rows=[]), dict(rows=[row, row]), dict(rows=[row] * 257), dict(path="../model"),
        dict(checkpoint={}), dict(selector={**body["selector"], "weights": []}),
        dict(selector={**body["selector"], "model": []}),
    ]:
        assert client.post(PREDICT, json={**body, **patch}).status_code == 422


def test_json_and_transport(client, body):
    raw = json.dumps(body)
    for invalid in [
        raw.replace('"cue": 1', '"cue": 0, "cue": 1'),
        raw.replace('"cue": 1', '"cue": 1e999'), raw.replace('"cue": 1', '"cue": NaN'),
        raw.replace('"demo"', '"\\ud800"'), raw[:-1], b"\xff", "[" * 2048 + "]" * 2048,
    ]:
        reply = client.post(PREDICT, content=invalid, headers={"content-type": "application/json"})
        assert reply.status_code == 422
    assert client.post(PREDICT, json={"padding": "x" * service.MAX_BYTES}).status_code == 413
    assert client.post(PREDICT, content=raw).status_code == 415
    assert client.post(PREDICT, json=body, headers={"origin": "https://outside.invalid"}).status_code == 403
    assert client.get(CATALOG, headers={"host": "outside.invalid"}).status_code == 400
    assert client.get(CATALOG + "?path=state").status_code == 422
    assert client.request("GET", CATALOG, json={"weights": []}).status_code == 422
    assert client.post(PREDICT, json=body, headers={"origin": "http://testserver"}).status_code == 200
