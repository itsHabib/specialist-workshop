"""Exercise the complete local experiment, including failed and inconclusive trials."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from decision_workshop import check, experiment, measure
from workshop import message_example as messages, store
from workshop.app import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "STATE", tmp_path)
    with TestClient(app) as local:
        yield local


def post(client, suffix, **data):
    return client.post("/api/improve/" + suffix, json=data)


def prepare(client, n=6):
    demo = client.get("/api/improve/example").json()
    project = json.loads(demo["source"])
    run = post(client, "replay", project=project, count=n).json()
    assert len(run["observed"]) == n and run["info"]["complete"] == n+8
    for row in run["observed"]:
        text = messages.preview(row["id"]).encode()
        assert row["round_trip"] and row["saved"] == len(text) - len(gzip.compress(text, compresslevel=6, mtime=0))
    return dict(project=json.loads(run["source"]), budget=6,
                added={entry["id"]: ["gzip"] for entry in run["observed"]})


def lock(client, body, choice=None):
    proposal = post(client, "search", **body).json()
    key = choice or proposal["sweep"]["selected"]
    result = post(client, "freeze", **body, sha256=proposal["sha256"], choice=key)
    assert result.status_code == 200, result.text
    return result.json()


def test_full_experiment_reproduction_and_relocated_runtime(client, tmp_path):
    body = prepare(client)
    assert not client.get("/api/improve/runs").json()
    frozen = lock(client, body)
    key = frozen["key"]
    assert frozen["model"] and not frozen["checked"]
    report = post(client, f"runs/{key}/check", sample=True).json()
    assert report["checked"] and report["model"] == frozen["model"]
    receipt = report["receipt"]
    assert len(receipt["cases"]) == 32
    for row in receipt["cases"]:
        batch, index = row["id"].rsplit("-", 1)
        text = messages._message(batch, int(index)-1)
        assert row["values"]["gzip"] == len(text)-len(gzip.compress(text, compresslevel=6, mtime=0))
    assert post(client, f"runs/{key}/check", sample=True).status_code == 409
    assert lock(client, body)["receipt"] == receipt
    url = "/api/improve/runs/" + key
    assert client.get(url).json() == report
    artifact = client.get(url + "/download/evidence").json()
    assert experiment.reproduce(artifact) == artifact
    script = client.get(url + "/download/python")
    assert script.status_code == 200 and "attachment" in script.headers["content-disposition"]
    (tmp_path / "decision.py").write_bytes(script.content)
    code = """import json, runpy, sys
decide = runpy.run_path("decision.py")["decide"]
print(json.dumps([decide(row["state"], row["candidates"], row["incumbent"]) for row in json.load(sys.stdin)]))
"""
    output = subprocess.run([sys.executable, "-IS", "-c", code], input=json.dumps(receipt["cases"]),
                            cwd=tmp_path, text=True, capture_output=True, check=True)
    comparison = receipt["comparison"]
    for row, result in zip(comparison["cases"], json.loads(output.stdout), strict=True):
        assert result["action"] == row["action"] and result["model_sha256"] == frozen["model"]["sha256"]
    assert comparison["net"] == sum(row["delta"] for row in comparison["cases"])
    assert comparison["vs_previous"]["net"] == comparison["net"] - comparison["previous"]["net"]
    artifact["receipt"]["comparison"]["net"] += 1
    with pytest.raises(ValueError, match="reproduce"):
        experiment.reproduce(artifact)


def test_more_observations_can_hurt_and_the_report_says_so():
    # Reproduce a real regression identified during the first exploratory run.
    ids = ["message-10", "message-11", "message-15", "message-09"]
    project = messages.project()
    for key in ids:
        result = messages.replay(key)
        project = measure.complete_case(project, key, {"gzip": result["saved"]})
    proposal = experiment.plan(project, 6, {k: ["gzip"] for k in ids})
    frozen = experiment.freeze(proposal, proposal["sweep"]["selected"])
    comparison = experiment.grade(frozen, messages.fresh("batch-check"))["comparison"]
    assert comparison["net"] > 0
    assert comparison["vs_previous"]["net"] < 0
    assert comparison["fixed"][1]["paired"]["net"] < 0


def test_sparse_input_only_edits_training_and_protects_development(client):
    table = ("id,group,split,current,number:words,value:short,value:long\n"
             "a,one,train,long,2,,0\nb,two,train,long,3,,0\nc,three,dev,long,4,5,0")
    opened = post(client, "open", name="Reading", unit="points", text=table).json()
    assert opened["info"]["complete"] == 0
    assert all(r["id"] in ("a", "b") for r in opened["info"]["requests"])
    first = json.loads(opened["source"])
    assert post(client, "search", project=first, budget=2, added={}).status_code == 422
    assert post(client, "record", project=first, id="c", values={"short": 2}).status_code == 422
    assert post(client, "replay", project=first, count=1).status_code == 422
    project = first
    for key in ("a", "b"):
        result = post(client, "record", project=project, id=key, values={"short": 4}).json()
        project = json.loads(result["source"])
    assert project["cases"][-1] == first["cases"][-1]
    assert post(client, "record", project=project, id="a", values={"short": 1}).status_code == 422
    request = dict(project=project, added={"a": ["short"], "b": ["short"]}, budget=4)
    item = lock(client, request)
    assert item["without"]["selected"] == "current"
    check_url = f"runs/{item['key']}/check"
    assert post(client, check_url, sample=True).status_code == 422
    header = table.splitlines()[0] + "\n"
    for wrong in ("x,one,check,long,8,3,0", "c,four,check,long,8,4,0",
                  "y,four,dev,long,8,4,0", "x,THREE,check,long,8,4,0"):
        assert post(client, check_url, text=header+wrong).status_code == 422
    rows = "x,four,check,long,9,2,0\ny,five,check,long,6,,0"
    report = post(client, check_url, text=header+rows).json()["receipt"]["comparison"]
    assert report["unknown"] == 1 and report["scored"] == 1
    assert report["net"] == 2 and report["vs_previous"]["scored"] == 1
    assert report["vs_current"]["min_without_one_group"] is None
    second = lock(client, dict(request, budget=3), choice="current")
    assert post(client, f"runs/{second['key']}/check", text=header + rows).status_code == 409
    assert client.get(f"/api/improve/runs/{second['key']}/download/python").status_code == 422
    project["cases"][0]["group"] = "FOUR"
    assert post(client, "search", **request).status_code == 409


def test_freeze_rejects_modified_inputs_and_handles_retries(client):
    body = prepare(client)
    before = post(client, "search", **body).json()
    payload = dict(body, sha256=before["sha256"], choice=before["sweep"]["selected"])
    assert post(client, "freeze", **dict(payload, choice="other")).status_code == 422
    assert post(client, "freeze", **dict(payload, budget=5)).status_code == 409
    for edits in ({"missing": ["plain"]}, {"message-01": ["plain"]}, {"message-01": ["gzip", "gzip"]}):
        assert post(client, "search", **dict(body, added=edits)).status_code == 422
    key = post(client, "freeze", **payload).json()["key"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(lambda _: post(client, f"runs/{key}/check", sample=True).status_code, range(2)))
    assert sorted(codes) == [200, 409]
    assert len(client.get("/api/improve/runs").json()) == 1
    assert client.get("/api/improve/runs/missing").status_code == 404
    path = store.STATE / "experiments" / (key + ".json")
    damaged = json.loads(path.read_text())
    damaged["frozen"]["choice"] = "unknown"
    path.write_text(json.dumps(damaged))
    assert client.get(f"/api/improve/runs/{key}").status_code == 409


def test_group_sensitivity_and_missing_fixed_values():
    project = messages.project()
    cases = messages.fresh("trial")[:3]
    for row, value in zip(cases, (10, -2, None), strict=True):
        row["values"]["gzip"] = value
    result = check.compare(project, cases, None)
    assert result["net"] == 0
    assert result["fixed"][1]["paired"] == dict(scored=2, groups=2, net=-8, min_without_one_group=-10)
    cases[1]["group"] = cases[0]["group"]
    assert check.compare(project, cases, None)["fixed"][1]["paired"]["min_without_one_group"] is None
