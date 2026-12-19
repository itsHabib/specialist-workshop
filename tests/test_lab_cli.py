"""Exercise lab commands with the real trainer, grader and evidence reader."""

import json
import sys

import pytest

from decision_workshop import __main__, experiment, lab_cli, measure
from decision_workshop.contracts import read_json
from workshop import message_example


@pytest.fixture
def cli(monkeypatch, capsys):
    def invoke(*args, error=None):
        monkeypatch.setattr(sys, "argv", ["decision_workshop", "lab", *map(str, args)])
        status = __main__.main()
        out, err = capsys.readouterr()
        if error:
            assert status == 1 and not out and error in err, (status, out, err)
            return
        assert status == 0 and not err, err
        return json.loads(out)

    return invoke


def _case(key, value, split="train"):
    return dict(id=key, group=key, split=split, state={"length": len(key)},
                candidates=["short", "full"], incumbent="full", values={"short": value, "full": 0})


def _project(path):
    data = dict(task=dict(name="format", version="1", labels=["short", "full"],
                          features={"length": "number"}), unit="points",
                cases=[_case("a", -1), _case("bb", -3), _case("ccc", None), _case("d", None, "dev")])
    path.write_text(json.dumps(data))
    return data


def test_demo_measures_six_suggestions_and_grades_a_frozen_choice(cli, tmp_path):
    folder = tmp_path / "demo"
    result = cli("demo", "--out", folder)
    saved = read_json(result["evidence"])
    assert experiment.reproduce(saved) == saved
    frozen, receipt = saved["frozen"], saved["receipt"]
    proposal = frozen["proposal"]
    assert proposal["budget"] == len(proposal["added"]) == 6
    assert proposal["without"]["complete"] == 8 and proposal["sweep"]["complete"] == 14
    assert message_example.matches(proposal["project"])
    assert result["choice"] == frozen["choice"] == proposal["sweep"]["selected"]
    assert result["total"] == result["scored"] == len(receipt["cases"]) == 32
    assert result["net"] == receipt["comparison"]["net"]
    assert result["decision"] == str(folder / "decision.py")
    assert frozen["sha256"] in (folder / "decision.py").read_text()
    assert receipt["sha256"] in (folder / "index.html").read_text()
    cli("demo", "--out", folder, error="already exists")
    assert read_json(result["evidence"]) == saved


def test_run_can_keep_current_and_only_render_reproducible_checks(cli, tmp_path):
    source, check = tmp_path / "project.json", tmp_path / "check.json"
    project = _project(source)
    check.write_text(json.dumps([_case("fresh", 20, "check")]))
    folder = tmp_path / "lab"
    result = cli("run", source, "--check", check, "--out", folder)
    assert result["choice"] == "current" and result["decision"] is None
    assert result["net"] == 0 and not (folder / "decision.py").exists()
    assert read_json(source) == project
    evidence = folder / "evidence.json"
    copy = tmp_path / "copy.html"
    assert cli("render", evidence, "--out", copy)["key"] == result["key"]
    assert copy.read_bytes() == (folder / "index.html").read_bytes()
    cli("render", evidence, "--out", copy, error="already exists")

    saved = read_json(evidence)
    bad = tmp_path / "bad.json"
    out = tmp_path / "bad.html"
    saved["receipt"]["comparison"]["net"] = 999
    bad.write_text(json.dumps(saved))
    cli("render", bad, "--out", out, error="did not reproduce")
    bad.write_text(json.dumps(dict(saved, receipt=None)))
    cli("render", bad, "--out", out, error="completed check")
    assert not out.exists()


def test_next_and_record_preserve_prior_observations(cli, tmp_path):
    source, out = tmp_path / "project.json", tmp_path / "updated.json"
    project = _project(source)
    queue = cli("next", source, "--limit", "1")
    assert queue == measure.inspect_training(project, 1)
    request, = queue["requests"]
    args = ["--case", request["id"], "--action", request["missing"][0], "--value", "-0.5"]
    cli("record", source, *args, "--out", source, error="already exists")
    assert cli("record", source, *args, "--out", out)["project"] == str(out)
    assert read_json(source) == project
    assert read_json(out) == measure.complete_case(project, "ccc", {"short": -0.5})
    assert cli("next", out)["requests"] == []
    cli("record", out, *args, "--out", tmp_path / "again", error="unmeasured")


def test_run_rejects_bad_inputs_and_never_publishes_a_partial_folder(cli, tmp_path, monkeypatch):
    source, check = tmp_path / "project.json", tmp_path / "check.json"
    _project(source)
    args = ["run", source, "--check", check, "--out", tmp_path / "lab"]
    check.write_text('[{"id":1,"id":2}]')
    cli(*args, error="duplicate JSON field")
    check.write_text(json.dumps([_case("d", 1, "check")]))
    cli(*args, error="overlaps")

    def fail(bundle):
        raise OSError("cannot write report")

    check.write_text(json.dumps([_case("fresh", 1, "check")]))
    monkeypatch.setattr(lab_cli, "_render", fail)
    cli(*args, error="cannot write report")
    assert set(tmp_path.iterdir()) == {source, check}


def test_visible_values_match_evidence_without_leaking_train_cases_or_html(cli, tmp_path):
    source, batch = tmp_path / "project.json", tmp_path / "batch.json"
    project = _project(source)
    literal = "</script><span>example & label</span>"
    project["task"]["question"] = literal
    project["cases"][0]["id"] = "training-example-only"
    source.write_text(json.dumps(project))
    held = [_case("missing", None, "check"), _case("unavailable", 0, "check"),
            _case("gain", 3.75, "check"), _case("loss", -2, "check")]
    held[1].update(candidates=["full"], values={"full": 0})
    batch.write_text(json.dumps(held))
    out = tmp_path / "experiment"
    cli("run", source, "--check", batch, "--out", out)
    html = (out / "index.html").read_text()
    assert literal not in html and "training-example-only" not in html
    payload = json.loads(html.split('<script id="observations" type="application/json">')[1]
                         .split("</script>")[0])
    assert payload["question"] == literal and payload["cases"] == held
    original, short, full = payload["series"]
    assert original["net"] == full["net"] == 0
    assert short["net"] == 1.75 and short["scored"] == 3
    assert [r["status"] for r in short["rows"]] == ["unknown", "fallback", "win", "loss"]
    assert [r["delta"] for r in short["rows"]] == [None, 0, 3.75, -2]


def test_only_reproducible_sample_text_is_shown():
    cases = message_example.fresh("batch-check")
    project = message_example.project()
    messages = message_example.checked_messages(project, cases)
    assert [len(v.encode()) for v in messages] == [r["state"]["bytes"] for r in cases]
    cases[0]["values"]["gzip"] += 1
    assert message_example.checked_messages(project, cases) is None


def test_init_starts_a_custom_goal_without_inventing_observations(cli, tmp_path):
    path = tmp_path / "queue.json"
    question = "Which retry returns the earliest complete answer?"
    args = ["--goal", question, "--unit", "ms saved", "--action", "now=Retry now",
            "--action", "wait=Delay retry", "--field", "pending=number", "--out", path]
    cli("init", *args, "--action", "now=Duplicate", error="duplicate --action")
    cli("init", *args, "--field", "size=unknown", error="needs a type")
    assert not path.exists()
    summary = cli("init", *args)
    assert summary == dict(project=str(path), goal=question, labels=["now", "wait"],
                           unit="ms saved", cases=0)
    data = read_json(path)
    assert data["task"]["question"] == question and data["task"]["features"] == {"pending": "number"}
    assert data["cases"] == [] and cli("next", path)["requests"] == []
    cli("init", *args, error="already exists")
    assert read_json(path) == data


def test_record_preserves_integer_example_and_replay(cli, tmp_path):
    source, out = tmp_path / "project.json", tmp_path / "updated.json"
    project = lab_cli._demo()[0]["proposal"]["project"]
    source.write_text(json.dumps(project))
    key = cli("next", source, "--limit", 1)["requests"][0]["id"]
    observed = message_example.replay(key)["saved"]
    cli("record", source, "--case", key, "--action", "gzip", "--value", observed, "--out", out)
    assert message_example.matches(read_json(out))


def test_modified_sample_with_unavailable_action_keeps_generic_view():
    project = message_example.project()
    project["cases"][-1].update(candidates=["plain"], values={"plain": 0})
    assert not message_example.matches(project)
    assert message_example.checked_messages(project, message_example.fresh("batch-check")) is None


def test_compare_example_transfers_and_rechecks_source(cli, tmp_path):
    import subprocess

    folder = tmp_path / "comparison"
    result = cli("compare", "--example", "--out", folder)
    assert result["counts"] == {"gain": 1, "loss": 1, "fail": 1, "pass": 1, "unknown": 1}
    assert result["inspect"]["loss"] == "team-failed"
    assert read_json(folder / "report.json")["counts"] == result["counts"]
    run = subprocess.run([sys.executable, "-ISB", "example.py"], cwd=folder,
                         capture_output=True, text=True, check=True)
    assert json.loads(run.stdout) == read_json(folder / "pairs.json")
    assert cli("compare", folder / "pairs.json") == {k: v for k, v in result.items() if k != "html"}
    second = tmp_path / "again"
    cli("compare", folder / "pairs.json", "--out", second)
    assert (second / "index.html").read_bytes() == (folder / "index.html").read_bytes()
    assert not (second / "example.py").exists()
    cli("compare", "--example", "--out", folder, error="already exists")


def test_compare_refuses_unmatched_and_preserves_literal_notes(cli, tmp_path):
    from decision_workshop.pair_example import example

    data = example()
    path, folder = tmp_path / "pairs.json", tmp_path / "lab"
    data["cases"][0]["candidate"]["input"] = "changed"
    path.write_text(json.dumps(data))
    cli("compare", path, "--out", folder, error="same input")
    assert not folder.exists()
    literal = "</script><div>only text</div>"
    data = example()
    data["cases"][0]["candidate"]["notes"][0] = literal
    path.write_text(json.dumps(data))
    cli("compare", path, "--out", folder)
    html = (folder / "index.html").read_text()
    assert literal not in html
    assert read_json(folder / "pairs.json") == data


def test_stress_example_preserves_gain_loss_controls_and_replays(cli, tmp_path):
    import subprocess

    path = tmp_path / "stress"
    summary = cli("compare", "--stress-example", "--out", path)
    assert summary["counts"] == {"gain": 6, "loss": 6, "fail": 6, "unknown": 1, "pass": 13}
    assert summary["tradeoffs"] == [
        dict(group="brief", gain="brief-100", loss="brief-0"),
        dict(group="medium", gain="medium-25", loss="medium-150"),
    ]
    replay = subprocess.check_output([sys.executable, "-ISB", "example.py"], cwd=path)
    assert json.loads(replay) == read_json(path / "pairs.json")
    assert cli("compare", path / "pairs.json") == {k: v for k, v in summary.items() if k != "html"}
    report = read_json(path / "report.json")
    assert report["tradeoffs"] == summary["tradeoffs"]
    assert [r["id"] for r in report["rows"] if r["outcome"] == "unknown"] == ["incomplete-0"]


def test_polling_boundaries_against_discrete_event_sets():
    from decision_workshop.stress_example import _case

    original = {0, 250, 500, 750}
    shifted = {125, 375, 625, 875}
    for start in range(500):
        for length in (0, 1, 50, 124, 125, 126, 249, 250, 251, 300):
            case = _case("test", start, length)
            interruption = set(range(start, start+length))
            for arm, polls in (("baseline", original), ("candidate", shifted)):
                correct = not interruption or bool(polls & interruption)
                assert case[arm]["checks"] == [True, correct]
