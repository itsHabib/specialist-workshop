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


def test_interactive_lab_is_the_same_file_from_the_app_and_cli(client, tmp_path):
    key = lock(client, prepare(client))["key"]
    path = "runs/" + key
    url = "/api/improve/" + path + "/download/"
    assert client.get(url + "lab").status_code == 409
    assert post(client, path + "/check", sample=True).status_code == 200
    download = client.get(url + "lab")
    assert download.status_code == 200
    assert "attachment" in download.headers["content-disposition"]
    assert download.headers["cache-control"] == "no-store"
    evidence = tmp_path / "evidence.json"
    evidence.write_bytes(client.get(url + "evidence").content)
    target = tmp_path / "copy.html"
    subprocess.run([sys.executable, "-BS", "-m", "decision_workshop", "lab", "render",
                    str(evidence), "--out", str(target)], check=True)
    assert target.read_bytes() == download.content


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


def test_export_return_and_compare_to_owner_selected_rule(client, tmp_path):
    # Deliberately choose a different configuration than the automatic winner.
    body = prepare(client)
    model = lock(client, body, choice="constant")
    key = model["key"]
    path = f"runs/{key}"
    frozen = post(client, path + "/check", sample=True).json()
    prefix = "/api/improve/" + path
    program = client.get(prefix + "/download/python").content
    (tmp_path / "decision.py").write_bytes(program)
    code = """import json, runpy
record = runpy.run_path("decision.py")["observation"]
for i in range(3):
    payload = {"plain": 0, "gzip": 12 if i == 0 else None}
    print(json.dumps(record("later-" + str(i), "later-day", {"bytes": 60, "distinct_bytes": 9},
                            ["plain", "gzip"], "plain", payload)))
"""
    lines = subprocess.run([sys.executable, "-IS", "-c", code], cwd=tmp_path, check=True,
                           capture_output=True, text=True).stdout
    response = post(client, path + "/observations", text=lines)
    assert response.status_code == 200, response.text
    batch = response.json()
    assert batch["summary"]["rows"] == 3 and batch["summary"]["complete"] == 1
    wrong = lines.replace(model["model"]["sha256"], "0"*64)
    assert post(client, path + "/observations", text=wrong).status_code == 422
    group = frozen["receipt"]["cases"][0]["group"]
    assert post(client, path + "/observations", text=lines.replace("later-day", group)).status_code == 409
    with pytest.raises(ValueError, match="new observations"):
        experiment.plan(body["project"], 6, {}, experiment.reference(
            client.get(prefix + "/download/evidence").json()["frozen"], body["project"]))
    # New observations and a filled original measurement must both be reversible.
    project = json.loads(batch["source"])
    old = next(r for r in project["cases"][:32] if r["values"]["gzip"] is None)
    project = measure.complete_case(project, old["id"], {"gzip": messages.replay(old["id"])["saved"]})
    data = dict(project=project, budget=2, added={old["id"]: ["gzip"]}, parent=key)
    expanded = lock(client, data)
    assert expanded["parent"] == key
    assert expanded["without"] is None
    second = f"runs/{expanded['key']}"
    cases = messages.fresh("another-batch")
    checked = post(client, second + "/check", cases=cases).json()
    compare = checked["receipt"]["comparison"]
    first_again = check.compare(body["project"], cases, frozen["model"])
    assert compare["previous"]["cases"] == first_again["cases"]
    assert compare["vs_previous"]["net"] == compare["net"] - first_again["net"]
    evidence = client.get("/api/improve/" + second + "/download/evidence").json()
    assert experiment.reproduce(evidence) == evidence
    assert client.get(prefix).json() == frozen
    project["cases"][0]["values"]["gzip"] += 1
    assert post(client, "search", **data).status_code == 422
    evidence["frozen"]["proposal"]["parent"]["reference"]["choice"] = "current"
    with pytest.raises(ValueError, match="previous rule"):
        experiment.reproduce(evidence)


def test_scratchpad_uses_frozen_tree_and_never_changes_the_record(client):
    body = prepare(client)
    key = lock(client, body)["key"]
    route = f"runs/{key}"
    original = post(client, route + "/check", sample=True).json()
    files = {p: p.read_bytes() for p in (store.STATE / "experiments").iterdir()}
    text = "héllo 📀 " * 25
    probe = post(client, route + "/try", text=text).json()
    assert probe["state"] == {"bytes": len(text.encode()), "distinct_bytes": len(set(text.encode()))}
    assert probe["measurement"]["saved"] == len(text.encode()) - len(gzip.compress(
        text.encode(), compresslevel=6, mtime=0))
    assert probe["measurement"]["round_trip"]
    assert probe["model_sha256"] == original["model"]["sha256"]
    results = []
    for row in original["receipt"]["cases"]:
        payload = {k: row[k] for k in ("state", "incumbent", "candidates")}
        response = post(client, route + "/try", **payload).json()
        results.append(response["action"])
    assert results == [r["action"] for r in original["receipt"]["comparison"]["cases"]]
    restricted = dict(state=probe["state"], candidates=["plain"], incumbent="plain")
    assert post(client, route + "/try", **restricted).json()["action"] == "plain"
    for bad in ({"text": ""}, {"text": "x"*4097}, dict(restricted, incumbent="gzip")):
        assert post(client, route + "/try", **bad).status_code == 422
    assert client.get("/api/improve/" + route).json() == original
    assert files == {p: p.read_bytes() for p in (store.STATE / "experiments").iterdir()}


def test_fresh_messages_exclude_raw_duplicates_even_with_new_ids():
    tokens = iter(["earlier", "earlier"] + [str(n) for n in range(80)])
    prior = messages.fresh("batch-earlier")
    fresh = messages.new_batch(lambda _: next(tokens), prior)

    def raw(row):
        batch, n = row["id"].rsplit("-", 1)
        return messages._message(batch, int(n)-1)

    assert len({raw(row) for row in fresh}) == 32
    assert not set(map(raw, fresh)) & set(map(raw, prior + messages.project()["cases"]))


def test_same_decision_with_new_input_cannot_reuse_earlier_checks(client):
    body = prepare(client)
    key = lock(client, body)["key"]
    cases = messages.fresh("earlier")
    assert post(client, f"runs/{key}/check", cases=cases).status_code == 200
    changed = body["project"]
    changed["task"]["features"]["is_note"] = "boolean"
    changed["task"]["name"] = changed["task"]["name"].upper()
    for case in changed["cases"] + cases:
        case["state"]["is_note"] = True
    other = lock(client, body)["key"]
    assert post(client, f"runs/{other}/check", cases=cases).status_code == 409
    changed["cases"].append(dict(cases[0], split="train"))
    assert post(client, "open", project=changed).status_code == 409
    assert post(client, "search", **body).status_code == 409


def test_same_tree_different_units_do_not_mix(client, tmp_path):
    body = prepare(client)
    first = lock(client, body)
    body["project"]["unit"] = "different score"
    second = lock(client, body)
    assert first["model"]["sha256"] == second["model"]["sha256"]
    assert first["key"] != second["key"]
    path = f"runs/{first['key']}"
    (tmp_path / "rule.py").write_bytes(client.get("/api/improve/" + path + "/download/python").content)
    code = """import json, runpy
mod = runpy.run_path("rule.py")
print(json.dumps(mod["observation"]("x", "x", {"bytes":90, "distinct_bytes":5},
    ["plain","gzip"], "plain", {"plain":0,"gzip":5})))
"""
    line = subprocess.run([sys.executable, "-IS", "-c", code], cwd=tmp_path, text=True,
                          check=True, capture_output=True).stdout
    entry = json.loads(line)
    assert entry["unit"] == "bytes saved" and entry["experiment"] == first["key"]
    assert post(client, path + "/observations", text=line).status_code == 200
    for altered in [entry, dict(entry, experiment=second["key"]), dict(entry, unit="different score")]:
        result = post(client, f"runs/{second['key']}/observations", text=json.dumps(altered))
        assert result.status_code == 422


def test_range_limits_are_per_fold_travel_with_model_and_preserve_parent(client, tmp_path):
    rows = ["id,group,split,current,number:items,value:scan,value:skip"]
    rows += [f"r{i},g{i},train,scan,{i},0,5" for i in range(8)]
    # These two extremes never determine a limit.
    rows += ["missing,h,train,scan,90,0,", "held,j,dev,scan,-100,0,1"]
    source = post(client, "open", name="List review", unit="points", text="\n".join(rows)).json()
    body = dict(project=json.loads(source["source"]), budget=6, added={})
    guarded = dict(body, limit_range=True)
    assert post(client, "search", **dict(body, limit_range=1)).status_code == 422
    normal = lock(client, body, "constant")
    limited = lock(client, guarded, "constant")
    assert limited["model"]["sha256"] != normal["model"]["sha256"]
    assert limited["key"] != normal["key"]
    assert limited["ranges"] == limited["model"]["training"]["ranges"] == {"items": [0, 7]}
    # At least the two endpoints must be beyond every fold that holds them out.
    assert all(row["fallbacks"] >= 2 for row in limited["sweep"]["trials"][1:])
    path = f"runs/{limited['key']}"
    test = [rows[0]] + [f"c{i},new{i},check,scan,{v},0,8" for i,v in enumerate((-1,0,7,8))]
    report = post(client, path + "/check", text="\n".join(test)).json()["receipt"]["comparison"]
    assert report["fallbacks"] == 2 and report["net"] == 16
    artifact = client.get(f"/api/improve/{path}/download/evidence").json()
    assert experiment.reproduce(artifact) == artifact
    (tmp_path / "decision.py").write_bytes(client.get(f"/api/improve/{path}/download/python").content)
    code = """import json, runpy
mod = runpy.run_path("decision.py")
assert mod["RANGES"] == {"items":[0,7]}
print(json.dumps([mod["decide"]({"items":i}, ["scan","skip"], "scan") for i in (-1,0,7,8)]))
"""
    results = json.loads(subprocess.run([sys.executable, "-IS", "-c", code], cwd=tmp_path,
                                        text=True, capture_output=True, check=True).stdout)
    assert [r["action"] for r in results] == ["scan","skip","skip","scan"]
    for row, result in zip(report["cases"], results, strict=True):
        assert result["action"] == row["action"] and result["reasons"] == row["reasons"]
    assert results[-1]["reasons"] == ["outside_measured_range"]
    expanded = measure.complete_case(body["project"], "missing", {"skip": 2})
    follow = lock(client, dict(body, project=expanded, parent=limited["key"], added={"missing": ["skip"]}))
    prior = client.get("/api/improve/runs/" + follow["key"] + "/download/evidence").json()
    assert experiment.reproduce(prior)["frozen"]["proposal"]["parent"]["model"] == limited["model"]


def test_spreadsheet_appends_to_original_choice_and_replays_offline(client, tmp_path):
    body = prepare(client)
    first = lock(client, body, choice="current")
    key = first["key"]
    fresh = post(client, f"runs/{key}/check", sample=True).json()
    rows = ("id,group,split,current,number:bytes,number:distinct_bytes,value:plain,value:gzip\n"
            "new,day-2,train,plain,8,4,0,-20\nother,day-2,train,plain,11,5,0,")
    route = f"runs/{key}/observations"
    initial = body["project"]["cases"][0]["group"]
    checked = fresh["receipt"]["cases"][1]["group"]
    for bad in (rows.replace("day-2", initial), rows.replace("day-2", checked),
                rows.replace("train", "check"), rows.replace("bytes,", "other,")):
        assert post(client, route, table=bad).status_code in (409, 422)
    updated = post(client, route, table=rows).json()
    assert updated["summary"] == dict(table=True, rows=2, complete=1)
    candidate = lock(client, dict(project=json.loads(updated["source"]), parent=key, added={}, budget=4))
    assert candidate["parent"] == key
    receipt = post(client, f"runs/{candidate['key']}/check", cases=messages.fresh("final")).json()
    report = receipt["receipt"]["comparison"]
    assert report["net"] == report["vs_previous"]["net"]
    file = tmp_path / "export.json"
    file.write_bytes(client.get(f"/api/improve/runs/{candidate['key']}/download/evidence").content)
    command = [sys.executable, "-BS", "-m", "decision_workshop.experiment", str(file)]
    result = json.loads(subprocess.check_output(command))
    assert result["reproduced"] and result["checked"] and result["key"] == candidate["key"]
    data = json.loads(file.read_text())
    data["receipt"]["comparison"]["net"] = 333333
    file.write_text(json.dumps(data))
    bad = subprocess.run(command, capture_output=True, text=True)
    assert bad.returncode == 1 and "Could not reproduce" in bad.stderr


def test_new_fact_replays_old_schema_and_preserves_all_existing_evidence(client):
    source = ("id,group,split,current,number:items,value:brief,value:full\n" +
              "\n".join(f"x{i},g{i},train,full,3,{4 if i%2 else -1},0" for i in range(12)))
    project = json.loads(post(client, "open", text=source, unit="points", name="Summary").json()["source"])
    first = lock(client, dict(project=project, budget=6, added={}, limit_range=True), "constant")
    assert len(first["conflicts"]) == 1
    original = first["key"]
    route = f"runs/{original}"
    checked = post(client, route + "/check", text=source.splitlines()[0]+"\nbase,h,check,full,3,-1,0")
    assert checked.status_code == 200
    inputs = "id,boolean:urgent\n" + "\n".join(f"x{i},{bool(i%2)}" for i in reversed(range(12)))
    before = client.get("/api/improve/" + route).json()
    for bad in (inputs.replace("x1,", "base,"), inputs.replace("urgent", "items"),
                inputs.replace("boolean:urgent", "value:full")):
        assert post(client, route + "/inputs", text=bad).status_code == 422
    update = post(client, route + "/inputs", text=inputs).json()
    assert update["summary"] == {"rows": 12, "inputs": ["urgent"]}
    assert not update["info"]["conflicts"]
    changed = json.loads(update["source"])
    assert [r["values"] for r in project["cases"]] == [r["values"] for r in changed["cases"]]
    result = lock(client, dict(project=changed, added={}, parent=original, budget=6, limit_range=True))
    header = "id,group,split,current,number:items,boolean:urgent,value:brief,value:full\n"
    fresh = header + "\n".join(f"y{i},later{i},check,full,3,{bool(i%2)},{4 if i%2 else -1},0"
                                for i in range(6))
    path = f"runs/{result['key']}"
    assert post(client, path + "/check", text=header+"z,h,check,full,3,false,-1,0").status_code == 409
    checked = post(client, path + "/check", text=fresh).json()
    report = checked["receipt"]["comparison"]
    assert report["net"] == 12 and report["previous"]["net"] == 9 and report["vs_previous"]["net"] == 3
    evidence = client.get("/api/improve/" + path + "/download/evidence").json()
    old = experiment.reproduce(evidence)["frozen"]["proposal"]["parent"]
    assert old["reference"]["new_inputs"] == ["urgent"]
    assert old["model"] == first["model"] and "urgent" not in old["model"]["task"]["features"]
    assert client.get("/api/improve/" + route).json() == before


def test_owner_comparison_only_reuses_measured_results_and_preserves_first_check(client, tmp_path):
    head = "id,group,split,current,number:words,value:short,value:long\n"
    train = head + "a,one,train,long,30,5,3\nb,two,train,long,100,1,3"
    project = json.loads(post(client, "open", name="Reading", unit="points", text=train).json()["source"])
    frozen = lock(client, dict(project=project, added={}, budget=2), choice="current")
    path = "runs/" + frozen["key"]
    endpoint = path + "/comparisons"
    name = "Use short first"
    table = "id,choice\ny,long\nx,short"
    assert post(client, endpoint, name=name, text=table).status_code == 409
    cases = head + "x,three,check,long,10,6,1\ny,four,check,long,30,,1"
    original = post(client, path + "/check", text=cases).json()
    evidence = "/api/improve/" + path + "/download/evidence"
    unchanged = client.get(evidence).content
    for wrong in ("id,choice,value\nx,long,30\ny,long,50", "id,choice\nx,short",
                  table + "\nx,short", table + "\nz,short", table.replace("x,", "X,"),
                  table.replace("x,short", "x,other"), "id,choice\nx,short\ny,"):
        assert post(client, endpoint, name=name, text=wrong).status_code == 422
    assert post(client, endpoint, name=" ", text=table).status_code == 422
    result = post(client, endpoint, name=name, text=table).json()
    assert result["receipt"] == original["receipt"]
    addition, = result["comparisons"]
    paired = addition["result"]["paired"]
    assert paired == dict(net=5, groups=2, min_without_one_group=0, scored=2)
    assert addition["result"]["biggest"] == dict(id="x", choice="short", saved="long", gain=5)
    sheet = addition["sheet"]
    assert sheet["receipt_sha256"] == original["receipt"]["sha256"]
    with pytest.raises(ValueError, match="different check"):
        check.additional(original["receipt"], dict(sheet, receipt_sha256="different"))
    assert post(client, endpoint, name=name, text="id,choice\nx,short\ny,long").json() == result
    partial = table.replace("y,long", "y,short")
    assert post(client, endpoint, name=name.upper(), text=partial).status_code == 409
    revised = post(client, endpoint, name="Always short", text=partial).json()
    trial, = [c["result"] for c in revised["comparisons"] if c["sheet"]["name"] == "Always short"]
    assert (trial["paired"]["scored"], trial["wins"], trial["ties"], trial["losses"]) == (1, 1, 0, 0)
    assert client.get("/api/improve/" + path).json() == revised
    assert client.get(evidence).content == unchanged
    assert post(client, path + "/check", text=cases).status_code == 409
    bundle, choices = tmp_path / "bundle.json", tmp_path / "choices.json"
    bundle.write_bytes(unchanged)
    choices.write_text(json.dumps(sheet))
    report = subprocess.run([sys.executable, "-BS", "-m", "decision_workshop.experiment", str(bundle),
                             "--compare", str(choices)], text=True, capture_output=True, check=True)
    assert json.loads(report.stdout)["additional"] == dict(name=name, **addition["result"])
    folder = store.STATE / "experiments" / "comparisons" / frozen["key"]
    next(folder.glob("*.json")).write_text("bad")
    restored = client.get("/api/improve/" + path).json()
    assert sum("error" in row for row in restored["comparisons"]) == 1
    assert restored["receipt"] == original["receipt"]


def test_extra_strategy_preserves_unknowns_and_offered_choices():
    project = messages.project()
    cases = messages.fresh("other")[:2]
    cases[0].update(candidates=["plain"], values={"plain": 0})
    cases[1]["values"]["gzip"] = None
    receipt = dict(cases=cases, comparison=check.compare(project, cases, None), sha256="checked")
    sheet = dict(name="Mix", receipt_sha256="checked", choices={r["id"]: "gzip" for r in cases})
    with pytest.raises(ValueError, match="available"):
        check.additional(receipt, sheet)
    sheet["choices"][cases[0]["id"]] = "plain"
    extra = check.additional(receipt, sheet)
    assert extra["ties"] == 1 and extra["paired"]["scored"] == 1 and extra["biggest"] is None


@pytest.mark.parametrize("trained", [False, True])
def test_private_bundle_runs_without_workshop_and_detects_changes(client, tmp_path, trained):
    from io import BytesIO
    from zipfile import ZipFile
    choice = None if trained else "current"
    key = lock(client, prepare(client), choice=choice)["key"]
    path = f"runs/{key}"
    download = "/api/improve/" + path + "/download/"
    assert client.get(download + "bundle").status_code == 409
    result = post(client, path + "/check", sample=True).json()
    choices = "id,choice\n" + "\n".join(c["id"] + ",plain" for c in result["receipt"]["cases"])
    posted = post(client, path + "/comparisons", name="<example> / β", text=choices).json()
    zipped = client.get(download + "bundle")
    assert zipped.headers["content-type"] == "application/zip"
    assert zipped.content == client.get(download + "bundle").content
    expected = {"report.html", "replay.py", "evidence.json", "choices-1.json"}
    if trained:
        expected.add("decision.py")
    folder = tmp_path / "unpacked"
    with ZipFile(BytesIO(zipped.content)) as archive:
        assert set(archive.namelist()) == expected
        assert archive.read("evidence.json") == client.get(download + "evidence").content
        if trained:
            assert archive.read("decision.py") == client.get(download + "python").content
        html = archive.read("report.html").decode()
        assert "&lt;example&gt; / β" in html and "<example>" not in html
        assert "<script" not in html and key in html
        assert json.loads(archive.read("choices-1.json")) == posted["comparisons"][0]["sheet"]
        archive.extractall(folder)
    cmd = [sys.executable, "-BIS", str(folder / "replay.py")]
    run = subprocess.run(cmd, cwd=tmp_path, text=True, capture_output=True, check=True)
    assert "Replayed 32 decisions." in run.stdout and "on 32 shared cases" in run.stdout
    assert {p.name for p in folder.iterdir()} == expected
    (folder / "evidence.json").write_text("{}")
    failed = subprocess.run(cmd, cwd=tmp_path, text=True, capture_output=True)
    assert failed.returncode != 0 and "evidence.json differs" in failed.stderr


def test_restore_verifies_evidence_before_saving_or_replacing_anything(client, tmp_path, monkeypatch):
    first = lock(client, prepare(client))
    key = first["key"]
    route = f"runs/{key}"
    url = "/api/improve/" + route
    pending = client.get(url + "/download/evidence").json()
    report = post(client, route + "/check", sample=True).json()
    raw = client.get(url + "/download/evidence")
    evidence = raw.json()
    choices = "id,choice\n" + "\n".join(c["id"] + ",plain" for c in evidence["receipt"]["cases"])
    saved = post(client, route + "/comparisons", name="Plain", text=choices).json()
    sheet = saved["comparisons"][0]["sheet"]
    original = client.get(url + "/download/bundle").content
    monkeypatch.setattr(store, "STATE", tmp_path / "new-machine")
    changed = raw.json()
    changed["receipt"]["comparison"]["net"] += 1
    for files in ([pending], [changed], [sheet], [evidence, evidence], [evidence, sheet, {}],
                  [evidence, dict(sheet, receipt_sha256="elsewhere")], [dict(frozen=5, receipt=1)]):
        assert post(client, "restore", files=files).status_code == 422
        assert not list(store.STATE.rglob("*.json"))
    restored = post(client, "restore", files=[sheet, evidence]).json()
    assert restored["restored"] and restored["key"] == key
    assert restored["comparisons"] == saved["comparisons"] and restored["receipt"] == report["receipt"]
    assert post(client, "restore", files=[evidence]).json() == restored
    assert client.get(url + "/download/evidence").content == raw.content
    assert client.get(url + "/download/bundle").content == original
    other = experiment.grade(evidence["frozen"], messages.fresh("different"))
    assert post(client, "restore", files=[dict(evidence, receipt=other)]).status_code == 409
    assert client.get(url).json() == restored
    assert post(client, route + "/check", sample=True).status_code == 409
    # A different model of the same task cannot reuse these observations either.
    body = prepare(client, n=4)
    model = lock(client, body)
    second = f"runs/{model['key']}"
    frozen = client.get("/api/improve/" + second + "/download/evidence").json()["frozen"]
    overlap = experiment.grade(frozen, evidence["receipt"]["cases"])
    assert post(client, "restore", files=[dict(frozen=frozen, receipt=overlap)]).status_code == 409
    assert client.get("/api/improve/" + second).json()["checked"] is False


def test_restore_recovers_previous_choice_without_needing_its_check(client, tmp_path, monkeypatch):
    body = prepare(client, n=5)
    parent = lock(client, body, choice="constant")["key"]
    route = f"runs/{parent}"
    post(client, route + "/check", sample=True).raise_for_status()
    first = client.get("/api/improve/" + route + "/download/evidence").json()
    cols = "id,number:count\n" + "\n".join(f"{r['id']},{i}" for i,r in enumerate(body["project"]["cases"]))
    wider = post(client, route + "/inputs", text=cols).json()
    next_run = lock(client, dict(project=json.loads(wider["source"]), budget=4, parent=parent, added={}))
    cases = messages.fresh("separate")
    for i, case in enumerate(cases):
        case["state"]["count"] = i
    second = f"runs/{next_run['key']}"
    result = post(client, second + "/check", cases=cases).json()
    assert result["parent_available"]
    url = "/api/improve/" + second
    raw = client.get(url + "/download/evidence")
    monkeypatch.setattr(store, "STATE", tmp_path / "restored")
    for field, value in (("key", "../"), ("hidden", 7), ("new_inputs", ["unknown"])):
        bad = raw.json()
        bad["frozen"]["proposal"]["parent"]["reference"][field] = value
        assert post(client, "restore", files=[bad]).status_code == 422
    restored = post(client, "restore", files=[raw.json()]).json()
    assert restored["parent"] == parent and not restored["parent_available"]
    assert restored["receipt"] == result["receipt"]
    assert post(client, "restore", files=[first]).json()["key"] == parent
    assert client.get(url).json()["parent_available"]
