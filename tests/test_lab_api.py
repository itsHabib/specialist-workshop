"""Exercise the local owner's full trip from observations to a reusable checkpoint."""

import json

from fastapi.testclient import TestClient
import pytest

from decision_workshop.core import digest, load_model, predict
from workshop.app import app
from workshop import store


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "STATE", tmp_path)
    with TestClient(app) as local:
        yield local


def save(client, project, choice, expected=None):
    return client.post("/api/lab/save", json=dict(project=project, choice=choice, expected=expected))


def test_teaching_changes_an_unseen_category_without_persisting(client):
    opened = client.get("/api/lab").json()
    assert opened == client.get("/api/lab/example").json()
    assert opened["history"] == [] and opened["revision"] is None and opened["example"]
    simple, deep = opened["reports"]
    assert (simple["net"], deep["net"]) == (0, 10)
    for report, expected in ((simple, ["left"]), (deep, ["left", "right"])):
        retry = next(c for c in report["cases"] if c["id"] == "retry")
        assert retry["path"] == expected
    assert [r["unknown"] for r in (simple, deep)] == [1, 1]
    assert {c["id"] for c in deep["cases"] if c["status"] == "loss"} == {"timeout"}
    project = opened["project"]
    project["cases"].append(dict(id="palette", group="run-27", split="train",
                                 state=dict(change="theme", files=1, recent_failure=False),
                                 candidates=["focused", "full"], incumbent="full",
                                 values=dict(focused=4, full=0)))
    preview = client.post("/api/lab/compare", json=dict(project=project)).json()
    assert [r["net"] for r in preview["reports"]] == [6, 16]
    assert preview["training"]["used"] == 17
    assert client.get("/api/lab").json()["training"]["used"] == 16
    assert not (store.STATE / "decision-lab").exists()


def test_keep_export_restart_restore_and_stale_write(client, tmp_path):
    project = client.get("/api/lab").json()["project"]
    first = save(client, project, "deep").json()
    rev = first["revision"]
    assert rev == first["history"][0]["revision"]
    assert save(client, project, "current").status_code == 409
    second = save(client, project, "current", rev).json()
    assert client.get("/api/lab/export/" + second["revision"]).json()["model"] is None
    with TestClient(app) as restarted:
        assert restarted.get("/api/lab").json() == second
        assert restarted.post("/api/lab/restore", json=dict(revision=rev, expected=rev)).status_code == 409
        restored = restarted.post("/api/lab/restore", json=dict(revision=rev, expected=second["revision"])).json()
    assert restored["choice"] == "deep" and restored["reports"] == first["reports"]
    assert len({v["revision"] for v in restored["history"]}) == 3
    out = client.get("/api/lab/export/" + restored["revision"])
    assert out.content == client.get("/api/lab/export/" + rev).content
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(out.json()["model"]))
    model = load_model(path)
    assert model == first["reports"][1]["model"]
    for case, scored in zip((x for x in project["cases"] if x["split"] == "dev"),
                            out.json()["reports"][1]["cases"], strict=True):
        assert predict(model, case["state"], case["candidates"])["action"] == scored["proposed"]


def test_second_project_opens_as_preview_in_empty_workshop(client, monkeypatch, tmp_path):
    task = dict(name="format", version="1", labels=["brief", "long"], features={"size": "number"})
    cases = [dict(id=str(i), group=str(i), split=split, state=dict(size=i),
                  candidates=task["labels"], incumbent="long", values=dict(brief=2.5, long=1))
             for i, split in enumerate(["train", "train", "dev"])]
    project = dict(task=task, cases=cases, unit="points")
    kept = save(client, project, "simple").json()
    out = client.get("/api/lab/export/" + kept["revision"])
    assert "attachment" in out.headers["content-disposition"]
    monkeypatch.setattr(store, "STATE", tmp_path / "another-copy")
    preview = client.post("/api/lab/import", content=b'{"bundle":' + out.content + b'}',
                          headers={"Content-Type": "application/json"}).json()
    assert preview["choice"] == "simple" and not preview["example"]
    assert preview["project"] == project and preview["reports"][0]["net"] == 1.5
    assert preview["revision"] is None and not preview["history"]
    assert client.get("/api/lab").json()["example"]
    new = save(client, preview["project"], preview["choice"]).json()
    assert client.get("/api/lab/export/" + new["revision"]).content == out.content


def test_inconsistent_model_or_claims_rejected_even_with_new_digest(client):
    project = client.get("/api/lab").json()["project"]
    saved = save(client, project, "simple").json()
    out = client.get("/api/lab/export/" + saved["revision"])
    for field in ("model", "reports", "choice"):
        forged = out.json()
        forged[field] = {"model": saved["reports"][1]["model"], "reports": [], "choice": "deep"}[field]
        forged.pop("sha256")
        forged["sha256"] = digest(forged)
        assert client.post("/api/lab/import", json=dict(bundle=forged)).status_code == 422
    assert client.get("/api/lab").json() == saved


def test_bad_requests_never_change_history(client):
    p = client.get("/api/lab").json()["project"]
    assert client.post("/api/lab/save", json={"project": p, "choice": "current"}).status_code == 422
    assert save(client, p, "auto").status_code == 422
    assert client.get("/api/lab/export/nonexistent").status_code == 404
    assert client.post("/api/lab/restore", json=dict(revision="../invalid", expected=None)).status_code == 404
    assert client.post("/api/lab/compare", json={"project": p}, headers={"Origin": "https://other.invalid"}).status_code == 403
    for value in ('{"project":null,"project":{}}', '{"project":NaN}', '{"project":1e999}',
                  '{"project":"\\ud800"}', '[]', '{'):
        r = client.post("/api/lab/compare", content=value, headers={"Content-Type": "application/json"})
        assert r.status_code == 422 and isinstance(r.json()["detail"], str)
    p["cases"][-1]["group"] = p["cases"][0]["group"]
    assert save(client, p, "simple").status_code == 422
    assert not client.get("/api/lab").json()["history"]


def test_damaged_local_artifact_is_never_silently_replaced(client):
    p = client.get("/api/lab").json()["project"]
    rev = save(client, p, "simple").json()["revision"]
    path = store.STATE / "decision-lab" / (rev + ".json")
    path.write_text("{}")
    assert client.get("/api/lab/export/" + rev).status_code == 409
    assert client.get("/api/lab").status_code == 409
    assert client.get("/api/lab/example").json()["revision"] == rev


def test_try_a_new_input_does_not_score_it_or_rewrite_development_cases(client):
    opened = client.get("/api/lab").json()
    project = opened["project"]
    state = dict(change="logic", files=2, recent_failure=True)
    def attempt():
        return client.post("/api/lab/try", json=dict(project=project, id="retry", state=state))
    original = attempt().json()
    assert [r["proposed"] for r in original] == ["focused", "full"]
    state["recent_failure"] = False
    both = attempt().json()
    assert [r["proposed"] for r in both] == ["focused", "focused"]
    assert [r["model_sha256"] for r in both] == [r["model"]["sha256"] for r in opened["reports"]]
    assert all("delta" not in r and "net" not in r for r in both)
    state["change"] = "unseen"
    assert all(r["reasons"] == ["unseen_category"] for r in attempt().json())
    state["files"] = "many"
    assert attempt().status_code == 422
    assert client.get("/api/lab").json() == opened


def test_spreadsheet_roundtrip_and_numeric_identity(client):
    text = ("id,group,split,current,number:size,category:style,boolean:short,value:one,value:two\n"
            'A,G1,train,two,1.0,"a,b",true,4,1\n'
            'B,G2,dev,two,2,"a,b",FALSE,,0\n')
    def table(sheet):
        return client.post("/api/lab/table", json=dict(name="A choice", unit="points", text=sheet))
    csv_input = table(text).json()
    tabs = table(text.replace('"a,b"', "style").replace(",", "\t")).json()
    assert tabs["reports"][0]["unknown"] == csv_input["reports"][0]["unknown"] == 1
    assert csv_input["revision"] is None
    first, second = csv_input["project"]["cases"]
    assert first["state"]["style"] == "a,b" and second["values"]["one"] is None
    assert first["state"]["short"] and not second["state"]["short"]
    assert type(json.loads(csv_input["exact_rows"]["0"])["state"]["size"]) is float
    assert table(text.replace("G2", "G1")).status_code == 422
    assert table(text.replace(",true,", ",maybe,")).status_code == 422
    assert table(text.replace("value:two", "value:one")).status_code == 422
    assert table(text.replace(",FALSE,,0", ",false,0")).status_code == 422
    assert table(text.replace(",dev,", ",test,")).status_code == 422
    assert table(text.replace(",1.0,", ",1e999,")).status_code == 422
    assert not client.get("/api/lab").json()["history"]
