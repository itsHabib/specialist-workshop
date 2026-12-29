"""Replay the commands a small client actually receives, with site packages disabled."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from workshop import _platform
from workshop.__main__ import main
from workshop.dataset_scope import DatasetScope, ScopeMismatchError
from workshop.guide import GATES, guide_me
from workshop.mcp_server import TOOL_GUIDE_ME, WorkshopMCPServer
from workshop.next_step_advisor import ratchet_compare

ROOT = Path(__file__).resolve().parents[1]


def _cli(*args, status=0, cwd=ROOT, stdin=None, encoding="utf-8"):
    env = {**os.environ, "PYTHONIOENCODING": encoding + ":strict", "PYTHONPATH": str(ROOT)}
    proc = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "workshop", *map(str, args)],
        cwd=cwd, input=stdin, text=True, encoding=encoding, env=env,
        capture_output=True, timeout=30,
    )
    assert proc.returncode == status, (proc.stdout, proc.stderr)
    assert "Traceback" not in proc.stderr and "UnicodeEncodeError" not in proc.stderr
    return proc


def _json(*args, **kwargs):
    return json.loads(_cli(*args, **kwargs).stdout)


def _follow(report, *, cwd=ROOT, status=0):
    command = shlex.split(report["next_command"])
    assert command[:5] == ["python3", "-B", "-S", "-m", "workshop"]
    if command[5] == "guide":
        command.append("--json")
    return _json(*command[5:], cwd=cwd, status=status)


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _decisions(n=80):
    # The first feature is a coarse signal. The observations include an independent proposed rule.
    return [
        {"route_id": f"r{i // 2}", "band": i % 3, "label": i % 2,
         "baseline": 0, "p_new": 0.9 if i % 2 else 0.1,
         "true_failure": i % 2, "verifier_flagged_failure": i % 2, "menu_has_valid_candidate": True}
        for i in range(n)
    ]


def test_one_command_walk_from_empty_directory_to_ratchet(tmp_path):
    cold = _json("guide", "--goal", "Flag delays with expensive false alarms", "--json",
                 "--scope", "synthetic_lab", "--fp-cost", "4", "--fn-cost", "1", cwd=tmp_path)
    state = tmp_path / ".workshop_playbook.json"
    assert state.is_file()
    assert cold["dataset_sha256"] == "unmeasured"
    assert cold["archetype"] == "ASYMMETRIC_BINARY_DECISION"
    assert len(cold["ladder"]) == 4
    sample = [json.loads(line) for line in cold["template_jsonl"].splitlines()]
    assert len(sample) == 5 and all({"group_id", "features", "y", "baseline"} <= r.keys() for r in sample)
    data = _jsonl(tmp_path / "rows.jsonl", _decisions())
    intake = _follow(cold, cwd=tmp_path)
    assert intake["archetype"] == cold["archetype"]
    assert intake["group_key"] == "route_id" and intake["group_count"] == 40
    assert intake["group_candidates"][0]["high_repeat"]
    assert "--group-key route_id --label-key label --baseline-key baseline" in intake["next_command"]
    assert "ratchet" in intake["blocked_now"]
    original = state.read_bytes()
    jump = _json("guide", "--run", "ratchet", "--json", cwd=tmp_path, status=2)
    assert "Out-of-order" in jump["message"] and original == state.read_bytes()
    assert _follow(cold, cwd=tmp_path) == intake
    sealed = _follow(intake, cwd=tmp_path)
    evidence = sealed["evidence"]
    assert 0.5 <= evidence["training_ceiling"] < 1
    assert evidence["sealed_groups"] > 0
    assert sum(evidence[k] for k in ("training_groups", "development_groups", "sealed_groups")) == 40
    assert evidence["features"] == ["band"]
    first_receipt = state.read_bytes()
    assert _follow(intake, cwd=tmp_path) == sealed
    assert state.read_bytes() == first_receipt
    ready = _follow(sealed, cwd=tmp_path)
    assert ready["evidence"]["verdict"] == "GO_FOR_TRAINING"
    assert ready["evidence"]["record_count"] == evidence["training_groups"] * 2
    bakeoff = _follow(ready, cwd=tmp_path)
    scores = bakeoff["evidence"]["arms"]
    assert set(scores) == {"baseline", "lookup", "gbdt", "prevalence", "candidate"}
    assert scores["candidate"]["mean_cost"] == 0 < scores["baseline"]["mean_cost"]
    assert bakeoff["evidence"]["threshold"] == 0.8
    final = _follow(bakeoff, cwd=tmp_path)
    assert final["verdict"] == "ACCEPT" and final["next_command"] is None
    assert final["evidence"]["development_only"]
    assert final["completed_gates"] == list(GATES)
    ledger = json.loads(state.read_text())
    assert all(step["dataset_sha256"] == _digest(data) and step["scope"] == "synthetic_lab"
               for step in ledger["completed"])
    assert _json("guide", "--state", state, "--json", cwd=tmp_path)["evidence"] == final["evidence"]
    assert ledger == json.loads(state.read_text())


@pytest.mark.parametrize(("goal", "kind"), [
    ("Rank plans under constraints", "CONSTRAINED_RANKING"),
    ("Defer low-confidence alerts for review", "CALIBRATED_ABSTAIN"),
    ("Repair a sequence after each failed attempt", "SEQUENTIAL_REPAIR"),
    ("Detect duplicate parcel scans", "ASYMMETRIC_BINARY_DECISION"),
])
def test_archetype_and_mcp_cold_start(tmp_path, goal, kind):
    state = tmp_path / "plan.json"
    request = {"id": 1, "jsonrpc": "2.0", "method": "tools/call",
               "params": {"name": TOOL_GUIDE_ME, "arguments": {"goal": goal, "state": str(state)}}}
    result = _json("mcp", stdin=json.dumps(request) + "\n")["result"]
    assert not result["isError"] and result["structuredContent"]["archetype"] == kind
    assert json.loads(result["content"][0]["text"]) == _json("guide", "--goal", goal, "--state", state, "--json")


def test_csv_and_state_only_progression_no_implicit_judge_or_holdout_read(tmp_path):
    path, state = tmp_path / "trials & scores.csv", tmp_path / "book.json"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["batch", "split", "x", "y", "p_old"])
        for i in range(12):
            writer.writerow([i, "train" if i < 8 else "dev", i % 2, i % 2, 0])
        writer.writerow(["reserved", "holdout", "not a feature", "not a label", "not a forecast"])
    intake = _json("guide", "--input", path, "--state", state, "--json")
    assert intake["group_key"] == "batch" and intake["group_count"] == 13
    assert any("< 30" in warning for warning in intake["warnings"])
    assert _json("guide", "--state", state, "--json")["evidence"]["sealed_groups"] == 1
    preflight = _json("guide", "--state", state, "--json")
    assert preflight["evidence"]["measurement_status"] == "UNMEASURED_ON_THIS_SCOPE"
    assert not preflight["evidence"]["go_for_training"]
    scores = _json("guide", "--state", state, "--json")["evidence"]["arms"]
    assert scores["tree"]["mean_cost"] == scores["lookup"]["mean_cost"] == scores["gbdt"]["mean_cost"] == 0
    assert _json("guide", "--state", state, "--json", status=2)["verdict"] == "REVERT_REGRESSION"


def test_changed_bytes_mixed_groups_and_edited_ledger_fail_closed(tmp_path):
    path = _jsonl(tmp_path / "cases.jsonl", _decisions())
    state = tmp_path / "ledger.json"
    guide_me(input_path=path, state=state, scope="product_replay")
    stable = state.read_bytes()
    with pytest.raises(ScopeMismatchError):
        guide_me(state=state, scope="synthetic_lab")
    with pytest.raises(ValueError, match="fp_cost"):
        guide_me(state=state, fp_cost=2)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ScopeMismatchError):
        guide_me(state=state)
    assert state.read_bytes() == stable
    book = json.loads(state.read_text())
    book["completed"].append({"gate": "five-way-bakeoff"})
    state.write_text(json.dumps(book))
    with pytest.raises(ValueError, match="playbook"):
        guide_me(state=state)
    _jsonl(path, [dict(r, split="dev" if i % 2 else "train") for i, r in enumerate(_decisions(6))])
    with pytest.raises(ValueError, match="leakage"):
        guide_me(input_path=path, state=tmp_path / "more.json")
    with pytest.raises(ValueError, match="group column"):
        guide_me(input_path=path, group_key="row_id", state=tmp_path / "other.json")


def test_guide_stops_on_measured_preflight_block_and_reserved_data(tmp_path):
    path = _jsonl(tmp_path / "rows.jsonl", [dict(r, menu_has_valid_candidate=0) for r in _decisions()])
    state = tmp_path / "ledger.json"
    locked = guide_me(input_path=path, scope="holdout_eval", state=tmp_path / "holdout.json")
    assert locked["verdict"] == "HOLDOUT_LOCKED" and locked["next_command"] is None
    guide_me(input_path=path, state=state)
    guide_me(state=state)
    stopped = guide_me(state=state)
    assert stopped["verdict"] == "BLOCK_MENU_STARVATION" and stopped["next_command"] is None
    assert stopped["completed_gates"] == ["seal-ceiling"]
    with pytest.raises(ValueError, match="Out-of-order"):
        guide_me(state=state, run="five-way-bakeoff")


def test_mcp_and_cli_share_the_same_playbook(tmp_path):
    path = _jsonl(tmp_path / "rows.jsonl", _decisions())
    options = {"records_path": str(path), "state": str(tmp_path / "state.json")}
    server = WorkshopMCPServer()
    first = server.dispatch_tool(TOOL_GUIDE_ME, options)
    assert first == _json("guide", "--input", path, "--state", options["state"], "--json")
    second = _follow(first)
    assert server.dispatch_tool(TOOL_GUIDE_ME, {**options, "run": "seal-ceiling"}) == second
    assert server.dispatch_tool(TOOL_GUIDE_ME, {"state": options["state"]})["next_gate"] == "five-way-bakeoff"


@pytest.mark.parametrize(("regime", "next_step"), [
    ("CAPABILITY_DEFICIT", "curriculum --only sft"),
    ("SELECTION_GAP", "curriculum --only pairs"),
    ("SLICE_BLINDSPOT", "curriculum --only sft"),
    ("CALIBRATION_DRIFT", "manifest"),
    ("FRONTIER_READY", "manifest"),
])
def test_five_rollout_regimes_have_one_executable_scoped_followup(tmp_path, regime, next_step):
    path, state = tmp_path / "rollouts (1).jsonl", tmp_path / "state.json"
    rows = []
    for i in range(40):
        loss = 0.4 if regime == "SLICE_BLINDSPOT" and i < 10 else 0.1
        values = [loss, 1]
        if regime == "CAPABILITY_DEFICIT":
            values = [1, 0] if i < 25 else [1, 1]
        elif regime == "SELECTION_GAP":
            values = [1, 0]
        row = {"group_id": f"g{i}", "case_id": f"case{i}", "candidate_losses": values}
        if regime == "SLICE_BLINDSPOT":
            row["slices"] = ["shifted"] if i < 10 else ["normal"]
        if regime == "CALIBRATION_DRIFT":
            row["in_conformal_set"] = i < 20
        rows.append(row)
    _jsonl(path, rows)
    result = _json("guide", "--input", path, "--scope", "synthetic_lab", "--state", state, "--json")
    assert result["regime"] == regime and result["completed_gates"] == ["diagnose"]
    assert f"workshop posttrain {next_step}" in result["next_command"]
    replay = _follow(result)
    receipt = replay.get("manifest", replay)
    assert receipt["dataset_sha256"] == _digest(path) and receipt["scope"] == "synthetic_lab"
    if regime == "CAPABILITY_DEFICIT":
        assert result["pass_at_k"] == 0.625
        assert result["blocked_now"] == ["DPO", "GRPO", "PPO"]
        assert 'BLOCKED_NOW: ["DPO", "GRPO", "PPO"]' in _cli("guide", "--state", state).stdout
        assert replay["count"] == 25 and "hard_negative_pairs" not in replay and "grpo_advantage_groups" not in replay
    if regime == "SELECTION_GAP":
        assert replay["count"] == 40
    if regime == "SLICE_BLINDSPOT":
        assert "--hard-slice shifted" in result["next_command"] and replay["count"] == 10
    if regime == "CALIBRATION_DRIFT":
        assert result["empirical_coverage"] == 0.5 and receipt["conformal_alpha"] == 0.1
    path.write_bytes(path.read_bytes() + b"\n")
    assert _follow(result, status=2)["error"] == "ScopeMismatchError"


def test_object_rollouts_and_exact_cutoff_keep_reserved_cases_out(tmp_path):
    path, state = tmp_path / "rollouts.json", tmp_path / "state.json"
    rows = [
        {"session_id": i, "rollouts": [{"loss": 2.0}, {"loss": 0.8 if i < 13 else 2.0}],
         "split": "train" if i < 12 else "dev"}
        for i in range(20)
    ]
    rows.append({"session_id": 60, "split": "sealed", "rollouts": []})
    path.write_text(json.dumps({"records": rows, "solve_threshold": 1}))
    guide = guide_me(input_path=path, state=state)
    assert guide["pass_at_k"] == 0.65 and guide["regime"] == "SELECTION_GAP"
    mined = _follow(guide)
    assert mined["total_records"] == 12 and mined["count"] == 12
    assert {p["group_id"] for p in mined["hard_negative_pairs"]} == {str(i) for i in range(12)}


def test_pasted_metric_cannot_block_an_unmeasured_lab(tmp_path):
    target = _jsonl(tmp_path / "training.jsonl", [{"scope": "synthetic_lab", "prompt": "Route parcel"}])
    command = ("advise", "preflight", "--menu-coverage", "0.16", "--scope", "product_replay")
    for dest in ("synthetic_lab", str(target)):
        report = _json(*command, "--target-dataset", dest, status=2)
        assert report["verdict"] == "SCOPE_MISMATCH_UNMEASURED"
        assert report["measurement_status"] == "UNMEASURED_ON_THIS_SCOPE"
        assert report["scope"] == "product_replay" and report["target_scope"] == "synthetic_lab"
        assert report["dataset_sha256"] == "unmeasured" and not report["go_for_training"]
        assert report["block_codes"] == [] and report["blocks"] == []
        assert all(x in report["remediations"][0] for x in
                   ("menu_coverage=0.16", "product_replay", "synthetic_lab", "Measure", "benchmark"))
    assert report["target_dataset_sha256"] == _digest(target)
    scalar = _json(*command, "--judge-recall", "1", "--false-veto", "0", status=2)
    assert scalar["dataset_sha256"] == "unmeasured"
    mismatch = _json("advise", "preflight", "--menu-coverage", "0.16", "--scope", "synthetic_lab",
                     "--target-dataset", target, status=2)
    assert mismatch["verdict"] == "SCOPE_MISMATCH_UNMEASURED"
    assert _json(*command, "--dataset", target, status=2)["verdict"] == "SCOPE_MISMATCH_UNMEASURED"
    assert _json("advise", "preflight", "--dataset", target, status=2)["verdict"] == "UNMEASURED_ON_THIS_SCOPE"


def test_preflight_counts_actual_observations_and_requires_both_scope_and_bytes(tmp_path):
    data = _jsonl(tmp_path / "replay.jsonl", [
        {"menu_has_valid_candidate": i < 16, "true_failure": i < 50,
         "verifier_flagged_failure": i < 48 or i == 90} for i in range(100)
    ])
    other = tmp_path / "different.jsonl"
    other.write_bytes(data.read_bytes() + b"\n")
    command = ("advise", "preflight", "--dataset", data, "--scope", "product_replay")
    result = _json(*command, status=2)
    assert result["measurement_status"] == "MEASURED"
    assert result["verdict"] == "BLOCK_MENU_STARVATION" and result["record_count"] == 100
    assert result["rates"] == {"menu_coverage": 0.16, "judge_recall": 0.96, "false_veto": 0.02}
    assert result["dataset_sha256"] == _digest(data)
    assert result == _json(*command, "--target-dataset", data, status=2)
    assert _json(*command, "--target-dataset", other, status=2)["verdict"] == "SCOPE_MISMATCH_UNMEASURED"
    assert _json(*command, "--target-dataset", data, "--target-scope", "synthetic_lab",
                 status=2)["verdict"] == "SCOPE_MISMATCH_UNMEASURED"
    good = _jsonl(tmp_path / "good.jsonl", _decisions(6))
    ok = _json("advise", "preflight", "--dataset", good, "--scope", "synthetic_lab")
    assert ok["go_for_training"] and ok["rates"]["judge_recall"] == 1
    server = WorkshopMCPServer()
    request = {"scope": "product_replay", "dataset": str(data), "target_dataset": str(good)}
    assert server.dispatch_tool("workshop_readiness_preflight", request)["verdict"] == "SCOPE_MISMATCH_UNMEASURED"
    single = _jsonl(tmp_path / "oneClass.jsonl", _decisions(1))
    partial = _json("advise", "preflight", "--dataset", single, status=2)
    assert partial["verdict"] == "UNMEASURED_ON_THIS_SCOPE" and partial["rates"]["judge_recall"] is None


def test_manifest_validate_and_ratchet_refuse_relabeling_and_stale_files(tmp_path):
    path = _jsonl(tmp_path / "learning data.jsonl", _decisions(6))
    manifest_path, ratchet = tmp_path / "GPU plan.json", tmp_path / "champion.json"
    manifest = ("posttrain", "manifest")
    flags = ("--scope", "synthetic_lab", "--dataset", path)
    built = _json(*manifest, *flags, "--out", manifest_path)
    expected = _digest(path)
    assert json.loads(manifest_path.read_text()) == built["manifest"]
    for receipt in (built["manifest"], built["audit"], _follow({"next_command": built["validate_command"]})):
        assert receipt["dataset_sha256"] == expected and receipt["scope"] == "synthetic_lab"
    assert _json(*manifest)["manifest"]["dataset_sha256"] == "unmeasured"
    after = _jsonl(tmp_path / "scores.jsonl", [{"case_id": "a", "before_loss": 1, "after_loss": 0}])
    compare = ("advise", "ratchet", "--after", after, "--ratchet", ratchet)
    accepted = _json(*compare, *flags)
    saved = json.loads(ratchet.read_text())
    for receipt in (accepted, saved, saved["history"][-1]):
        assert receipt["dataset_sha256"] == expected and receipt["scope"] == "synthetic_lab"
    before = ratchet.read_bytes()
    for cmd in (compare, (*manifest, "--validate", manifest_path)):
        mismatch = _json(*cmd, "--scope", "product_replay", "--dataset", path, status=2)
        assert mismatch["error"] == "ScopeMismatchError"
    assert _json(*compare, status=2)["error"] == "ScopeMismatchError"
    path.write_bytes(path.read_bytes() + b"\n")
    assert _json(*compare, *flags, status=2)["error"] == "ScopeMismatchError"
    assert _json(*manifest, "--validate", manifest_path, *flags, status=2)["error"] == "ScopeMismatchError"
    assert ratchet.read_bytes() == before
    with pytest.raises(ScopeMismatchError):
        ratchet_compare(None, [{"case_id": "a", "after_loss": 0.8}], ratchet_path=ratchet,
                        provenance=DatasetScope("product_replay", expected))
    panel = tmp_path / "scoped.json"
    panel.write_text(json.dumps({"scope": "product_replay", "records": [{"before_loss": 1, "after_loss": 0}]}))
    assert _json("advise", "ratchet", "--after", panel, *flags, status=2)["error"] == "ScopeMismatchError"


def test_cp1252_and_powershell_handoffs_with_spaces_and_metacharacters(tmp_path):
    path = _jsonl(tmp_path / "a $name & two rows.jsonl", _decisions())
    state = tmp_path / "my state.json"
    for args in (("--help",), ("guide", "--help"), ("advise", "--help"), ("posttrain", "--help")):
        assert "usage:" in _cli(*args, encoding="cp1252").stdout
    flags = ("--shell", "powershell")
    guide = _json("guide", "--input", path, "--state", state, "--json", *flags, encoding="cp1252")
    assert guide["next_command"].startswith("python -B -S -m workshop guide")
    assert f'--state "{state}"' in guide["next_command"]
    assert 'a `$name & two rows.jsonl"' in guide["next_command"]
    assert "--shell powershell" in guide["next_command"]
    rollout = _jsonl(tmp_path / "loss data.jsonl", [{"group_id": "g", "candidate_losses": [1, 0]}])
    advice = _json("advise", "generalize", "--input", rollout, *flags, encoding="cp1252")
    assert f'"{rollout}"' in advice["companion_cli_command"]
    out = tmp_path / "plan file.json"
    plan = _json("posttrain", "manifest", "--out", out, "--dataset", path, *flags, encoding="cp1252")
    assert f'--validate "{out}"' in plan["validate_command"]
    for cmd in (guide["next_command"], advice["companion_cli_command"], plan["validate_command"]):
        assert "PYTHONPATH=" not in cmd and "&&" not in cmd and cmd.startswith("python -B -S ")
    assert _json("advise", "preflight", "--demo", encoding="cp1252", status=2)["verdict"] == "BLOCK_MENU_STARVATION"


@pytest.mark.parametrize("ascii_only", [False, True])
def test_strict_streams_and_error_paths_restore_the_callers_streams(tmp_path, monkeypatch, ascii_only):
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict", write_through=True)
    stderr = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict", write_through=True)
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    symbols = "→ ≥ ✓ × ±"
    args = ["--ascii"] if ascii_only else []
    with _platform.safe_stdio(ascii_only):
        print(symbols)
        print(symbols, file=sys.stderr)
    assert main(["guide", "--goal", "flag late arrivals", "--state", str(tmp_path / (symbols + ".json")), *args]) == 0
    assert main(["advise", "preflight", "--dataset", str(tmp_path / symbols), *args]) == 2
    assert main(["posttrain", "manifest", "--task-name", symbols, *args]) == 0
    assert stdout.errors == stderr.errors == "strict"
    for stream in (stdout, stderr):
        raw = stream.buffer.getvalue()
        assert raw and (not ascii_only or raw.isascii())
        if ascii_only:
            assert b"-> >= OK x +/-" in raw


def test_atomic_replacement_closes_first_retries_sharing_violation_and_cleans_up(tmp_path, monkeypatch):
    dest = tmp_path / "plan.json"
    dest.write_text("old")
    replace = os.replace
    handles = []
    attempts = []

    def locked_once(src, target):
        attempts.append(src)
        assert handles[0].closed and dest.read_text() == "old"
        assert Path(src).parent == dest.parent
        if len(attempts) == 1:
            exc = PermissionError("busy")
            exc.winerror = 32
            raise exc
        replace(src, target)

    monkeypatch.setattr(os, "replace", locked_once)
    with _platform.atomic_writer(dest) as stream:
        handles.append(stream)
        stream.write("new")
    assert dest.read_text() == "new" and len(attempts) == 2
    with pytest.raises(ValueError):
        _platform.atomic_json(dest, {"score": float("nan")})
    assert dest.read_text() == "new" and not list(tmp_path.glob(".write-*"))


def test_public_scope_and_guide_exports_are_stdlib_only():
    import specialist_workshop
    import workshop

    for module in (workshop, specialist_workshop, specialist_workshop.advisor):
        assert module.guide_me is guide_me and module.TOOL_GUIDE_ME == "workshop_guide_me"
        assert module.ScopeMismatchError is ScopeMismatchError and module.DatasetScope is DatasetScope


def test_cascade_preflight_does_not_import_a_training_backend():
    response = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "workshop.preflight", "--self-test"], cwd=ROOT,
        text=True, capture_output=True, timeout=30, check=True,
    )
    assert "PREFLIGHT SELF-TEST PASS" in response.stdout


def test_no_false_promotion_on_exact_cost_cutoff():
    # A score at 2/3 is already positive. Rounding the cutoff before comparing invents a gain.
    panel = [{"y": 1, "baseline_prob": 2 / 3, "prob": 1.0}]
    result = ratchet_compare(None, panel, fp_cost=2, fn_cost=1)
    assert result.verdict == "REVERT_REGRESSION"
    assert result.metrics_before["asymmetric_cost"] == result.metrics_after["asymmetric_cost"] == 0


def test_direct_file_scope_cannot_be_overwritten_and_input_is_never_a_playbook(tmp_path):
    path = _jsonl(tmp_path / "known.jsonl", [dict(r, scope="product_replay") for r in _decisions()])
    original = path.read_bytes()
    flags = ("--scope", "synthetic_lab", "--dataset", path)
    refusal = _json("advise", "preflight", *flags, status=2)
    assert refusal["verdict"] == "SCOPE_MISMATCH_UNMEASURED" and refusal["scope"] == "product_replay"
    assert _json("posttrain", "manifest", *flags, status=2)["error"] == "ScopeMismatchError"
    with pytest.raises(ValueError):
        guide_me(input_path=path, state=path)
    assert path.read_bytes() == original


def test_rule_only_data_is_not_mistaken_for_an_outcome_feature(tmp_path):
    path = _jsonl(tmp_path / "decisions.jsonl", [
        {"group_id": f"r{i // 2}", "baseline": 0, "y": i % 2, "candidate_prob": i % 2}
        for i in range(80)
    ])
    state = tmp_path / "ledger.json"
    assert guide_me(input_path=path, state=state)["archetype"] == "ASYMMETRIC_BINARY_DECISION"
    result = guide_me(state=state)
    assert result["evidence"]["features"] == ["rule_output"]
    assert result["evidence"]["training_ceiling"] == 0.5


def test_repairing_the_missing_group_preserves_scope_goal_and_costs(tmp_path):
    path, state = tmp_path / "decisions.jsonl", tmp_path / "book.json"
    rows = [{"x": i % 2, "label": i % 2, "baseline": 0} for i in range(40)]
    _jsonl(path, rows)
    prompt = guide_me(input_path=path, goal="Defer uncertain parcels", state=state,
                      scope="product_replay", fp_cost=9)
    assert prompt["verdict"] == "NEEDS_GROUP_KEY"
    _jsonl(path, [dict(row, group_id=f"r{i}") for i, row in enumerate(rows)])
    intake = _follow(prompt)
    assert intake["archetype"] == "CALIBRATED_ABSTAIN" and intake["scope"] == "product_replay"
    assert json.loads(state.read_text())["config"]["fp_cost"] == 9
    with pytest.raises(ValueError, match="playbook"):
        guide_me(input_path=path, run="seal-ceiling", state=tmp_path / "lost.json")


def test_secondary_group_leaks_and_inconsistent_feature_space_stop_before_bakeoff(tmp_path):
    rows = [dict(r, group_id=str(i), split="train" if i % 2 else "dev")
            for i, r in enumerate(_decisions(12))]
    path = _jsonl(tmp_path / "decisions.jsonl", rows)
    state = tmp_path / "book.json"
    for key in (None, "group_id"):
        with pytest.raises(ValueError, match="leakage in route_id"):
            guide_me(input_path=path, state=state, group_key=key)
    assert not state.exists()
    rows = [dict(r, split="train" if i < 8 else "dev") for i, r in enumerate(_decisions(12))]
    rows[1]["other_feature"] = 1
    _jsonl(path, rows)
    guide_me(input_path=path, state=state)
    with pytest.raises(ValueError, match="same decision-time features"):
        guide_me(state=state)
    assert json.loads(state.read_text())["completed"] == []


def test_known_prediction_and_outcome_columns_cannot_inflate_the_ceiling(tmp_path):
    rows = [{"group_id": i // 2, "x": 1, "Y": i % 2, "old_prob": 0,
             "new_prob": i % 2, "after_solved": i % 2, "before_error": i % 2} for i in range(80)]
    state = tmp_path / "book.json"
    first = guide_me(input_path=_jsonl(tmp_path / "raw.jsonl", rows), state=state)
    assert first["label_key"] == "Y" and first["baseline_key"] == "old_prob"
    assert json.loads(state.read_text())["config"]["candidate_key"] == "new_prob"
    sealed = guide_me(state=state)
    assert sealed["evidence"]["features"] == ["x"] and sealed["evidence"]["training_ceiling"] == 0.5


def test_preflight_skips_reserved_labels_and_refuses_held_out_training(tmp_path):
    rows = [dict(r, split="train" if i < 4 else "sealed", menu_has_valid_candidate=i < 4)
            for i, r in enumerate(_decisions(8))]
    path = _jsonl(tmp_path / "rows.jsonl", rows)
    report = _json("advise", "preflight", "--dataset", path)
    assert report["rates"]["menu_coverage"] == 1 and report["record_count"] == 4
    assert report["excluded_non_training_rows"] == 4
    server = WorkshopMCPServer()
    reserved = server.dispatch_tool("workshop_readiness_preflight", {"dataset": str(path), "scope": "holdout_eval"})
    assert not reserved["go_for_training"] and not reserved["metrics"]
    assert not _json("posttrain", "manifest", "--dataset", path, "--scope", "holdout_eval", status=2)["audit"]["valid"]
    with pytest.raises(ValueError, match="scope"):
        guide_me(input_path=path, scope="HOLDOUT_EVAL", state=tmp_path / "plan.json")


def test_conflicting_legacy_scope_or_hash_never_authorizes_training(tmp_path):
    path = tmp_path / "intake.jsonl"
    for key, one, two in (("scope", "product_replay", "synthetic_lab"), ("dataset_sha256", "a" * 64, "b" * 64)):
        rows = [dict(r, **{key: one if i else two}) for i, r in enumerate(_decisions(2))]
        report = _json("advise", "preflight", "--input", _jsonl(path, rows), status=2)
        assert report["verdict"] == "SCOPE_MISMATCH_UNMEASURED"
        request = {"id": 5, "jsonrpc": "2.0", "method": "tools/call",
                   "params": {"name": "workshop_readiness_preflight", "arguments": {"records": rows}}}
        reply = _json("mcp", stdin=json.dumps(request) + "\n")["result"]
        assert reply["structuredContent"]["verdict"] == report["verdict"]


def test_manifest_validation_checks_its_pin_and_reports_cannot_replace_data(tmp_path):
    rows = _jsonl(tmp_path / "rows.jsonl", _decisions())
    original = rows.read_bytes()
    manifest = tmp_path / "plan.json"
    built = _json("posttrain", "manifest", "--dataset", rows, "--out", manifest)
    assert _digest(rows) in built["validate_command"]
    error = _json("posttrain", "manifest", "--validate", manifest, "--expect-sha256", "a" * 64, status=2)
    assert error["error"] == "ScopeMismatchError"
    for args in (("posttrain", "manifest", "--dataset", rows), ("advise", "preflight", "--dataset", rows),
                 ("advise", "ratchet", "--after", rows)):
        assert "different files" in _cli(*args, "--out", rows, status=2).stderr
        assert rows.read_bytes() == original


def test_ratchet_refuses_unrelated_or_reserved_cases_before_writing(tmp_path):
    data = _jsonl(tmp_path / "data.jsonl", [
        {"case_id": "a", "group_id": "first", "split": "dev", "y": 1},
        {"case_id": "b", "group_id": "last", "split": "test", "y": 0},
    ])
    ledger = tmp_path / "ratchet.json"
    server = WorkshopMCPServer()
    for cid, y in (("missing", 1), ("b", 0), ("a", 0)):
        with pytest.raises(ScopeMismatchError):
            server.dispatch_tool("workshop_ratchet_compare", {
                "after": [{"case_id": cid, "y": y, "p_old": 0, "p_new": 1}],
                "ratchet_path": str(ledger), "dataset": str(data),
            })
    assert not ledger.exists()


def test_rollout_calibration_parses_values_before_testing_truth(tmp_path):
    rows = [{"group_id": i, "in_conformal_set": "true" if i else "false",
             "candidate_losses": [0, 1]} for i in range(10)]
    path = _jsonl(tmp_path / "data.jsonl", rows)
    report = guide_me(input_path=path, state=tmp_path / "plan.json")
    assert report["empirical_coverage"] == 0.9 and report["regime"] == "FRONTIER_READY"
    rows[0]["in_conformal_set"] = 2
    with pytest.raises(ValueError, match="binary flag"):
        guide_me(input_path=_jsonl(path, rows), state=tmp_path / "other.json")


@pytest.mark.parametrize("bad", [
    {"rollouts": [], "features": [0, 1, 2]},
    {"rollouts": [{"loss": 1, "solved": False}, {"loss": 0, "solved": False}]},
    {"rollouts": [{"reward": 10}, {"reward": 20}]},
    {"candidate_losses": [1, 0], "candidate_validity": [False, False]},
    {"candidate_losses": [1, 0], "candidates": [{"valid": False}, {"valid": False}]},
    {"candidate_losses": [1, 0], "rollouts": [{"valid": False}, {"valid": False}]},
    {"candidate_losses": [1, 0], "rollouts": [{"loss": 1}, {"loss": 1}]},
])
def test_malformed_or_contradictory_losses_cannot_create_training_examples(tmp_path, bad):
    state = tmp_path / "book.json"
    path = _jsonl(tmp_path / "bad.jsonl", [dict(bad, group_id="g")])
    with pytest.raises(ValueError):
        guide_me(input_path=path, state=state)
    assert not state.exists()


def test_reserved_scores_cannot_advance_a_ratchet_even_with_an_open_reference(tmp_path):
    rows = [{"case_id": "a", "split": "sealed", "before_loss": 1, "after_loss": 0}]
    reference = _jsonl(tmp_path / "open.jsonl", [{"case_id": "a", "split": "dev"}])
    after = _jsonl(tmp_path / "scores.jsonl", rows)
    ledger = tmp_path / "champion.json"
    for flags in ((), ("--dataset", reference)):
        result = _json("advise", "ratchet", "--after", after, "--ratchet", ledger, *flags, status=2)
        assert result["verdict"] == "REVERT_REGRESSION" and "HOLDOUT_LOCKED" in result["triggered_regressions"]
        assert result["metrics_after"] == {} and not result["ratchet_state_updated"] and not ledger.exists()
    envelope = {"records": [{"case_id": "a", "before_loss": 1, "after_loss": 0}], "partition": "heldout"}
    with pytest.raises(ScopeMismatchError):
        WorkshopMCPServer().dispatch_tool("workshop_ratchet_compare", {
            "after": envelope, "ratchet_path": str(ledger),
        })
    assert not ledger.exists()


def test_command_rendering_quotes_unusual_arguments_and_replays_dash_values(tmp_path):
    ps = _platform.command("guide", "--input", "a“ & b”.csv", shell="powershell")
    assert '"a`“ & b`”.csv"' in ps
    rows = [{"group_id": i, "candidate_losses": [1, 0], "slices": ["-shift"]} for i in range(8)]
    guide = guide_me(input_path=_jsonl(tmp_path / "rollout.jsonl", rows), state=tmp_path / "state.json")
    assert "--hard-slice=-shift" in guide["next_command"]
    assert _follow(guide)["count"] == 8


def test_reserved_columns_cannot_choose_the_workflow_or_label(tmp_path):
    rows = [dict(route_id=f"g{i}", label=i % 2, x=1, split="train" if i < 15 else "dev") for i in range(20)]
    rows.append({"route_id": "last", "split": "sealed", "candidate_losses": [], "y": "reserved"})
    path, state = _jsonl(tmp_path / "rows.jsonl", rows), tmp_path / "state.json"
    report = guide_me(input_path=path, state=state)
    assert report["kind"] == "decisions" and report["label_key"] == "label"
    assert guide_me(state=state)["evidence"]["sealed_groups"] == 1
    only_reserved = _jsonl(tmp_path / "reserved.jsonl", [{"split": "sealed"}])
    assert guide_me(input_path=only_reserved, state=tmp_path / "lock.json")["verdict"] == "HOLDOUT_LOCKED"


def test_group_suggestion_ignores_selection_and_can_be_corrected_before_sealing(tmp_path):
    rows = [{"group_id": f"g{i}", "candidate_losses": [1, 0], "candidate_ids": ["a", "b"],
             "selected_candidate_id": "a"} for i in range(15)]
    path = _jsonl(tmp_path / "rollouts.jsonl", rows)
    report = guide_me(input_path=path, state=tmp_path / "plan.json")
    assert report["group_key"] == "group_id" and report["group_count"] == 15
    assert [c["column"] for c in report["group_candidates"]] == ["group_id"]
    rows = [dict(r, group_id=r["route_id"]) for r in _decisions()]
    path, state = _jsonl(tmp_path / "choices.jsonl", rows), tmp_path / "choices.json"
    assert guide_me(input_path=path, state=state)["group_key"] == "group_id"
    assert guide_me(input_path=path, state=state, group_key="route_id")["group_key"] == "route_id"
    guide_me(state=state)
    with pytest.raises(ValueError, match="group_key"):
        guide_me(input_path=path, state=state, group_key="group_id")


def test_restricted_curriculum_output_cannot_replace_its_source_or_write_blocked_pairs(tmp_path):
    rows = [{"group_id": i, "candidate_losses": [1, int(i > 0)]} for i in range(4)]
    data = _jsonl(tmp_path / "sft_anchors.jsonl", rows)
    start = guide_me(input_path=data, state=tmp_path / "book.json")
    args = shlex.split(start["next_command"])[5:]
    assert args[:4] == ["posttrain", "curriculum", "--only", "sft"]
    digest = _digest(data)
    bad = _cli(*args[:2], "--out-dir", tmp_path, *args[2:], status=2)
    assert "different files" in bad.stderr and _digest(data) == digest
    dest = tmp_path / "eligible"
    report = _json(*args[:2], "--out-dir", dest, *args[2:])
    assert report["count"] == 1
    assert sorted(p.name for p in dest.iterdir()) == ["curriculum_summary.json", "sft_anchors.jsonl"]
    assert json.loads((dest / "curriculum_summary.json").read_text())["dataset_sha256"] == digest


def test_advisor_leakage_benchmark_compares_validation_groups_only(tmp_path):
    from experiments.advisor_lab.evaluate_advisor import _trap_4_scene_id_group_leakage

    comparisons = []

    class RecordingServer(WorkshopMCPServer):
        def dispatch_tool(self, tool_name, arguments):
            if tool_name == "workshop_ratchet_compare":
                comparisons.append(arguments)
            return super().dispatch_tool(tool_name, arguments)

    trap = _trap_4_scene_id_group_leakage(RecordingServer(), tmp_path)
    leaked, corrected = comparisons
    for key in ("before", "after"):
        assert {r["split"] for r in leaked[key]} == {"train", "val"}
        assert {r["split"] for r in corrected[key]} == {"val"}
        assert {r["group_id"] for r in corrected[key]} == {f"scene_{i:03d}" for i in range(12, 16)}
    assert trap["naive_failure"] == "GROUP_LEAKAGE_REJECTED" and trap["advised_passed"]
    assert trap["advised_receipt"]["disjoint_holdout_cost"] is None
    assert trap["advised_receipt"]["disjoint_validation_cost"] is not None


def test_flat_state_column_mixed_feature_types_and_broken_json_fail_honestly(tmp_path):
    rows = [
        {"route_id": f"r{i // 2}", "state": "CA" if i % 2 else "WA", "distance": i % 4,
         "urgent": bool(i % 2), "label": i % 2, "baseline": 0}
        for i in range(40)
    ]
    path = _jsonl(tmp_path / "flat_state.jsonl", rows)
    state = tmp_path / "flat_book.json"
    guide_me(input_path=path, state=state)
    sealed = guide_me(state=state)
    assert sealed["evidence"]["features"] == ["distance", "state", "urgent"]

    mixed = [dict(r, split="train" if i < 28 else "dev",
                  distance="unknown" if i == 3 else str(i % 4)) for i, r in enumerate(rows)]
    mixed_path = _jsonl(tmp_path / "mixed.jsonl", mixed)
    mixed_state = tmp_path / "mixed_book.json"
    guide_me(input_path=mixed_path, state=mixed_state)
    with pytest.raises(ValueError, match="same decision-time features"):
        guide_me(state=mixed_state)
    assert json.loads(mixed_state.read_text())["completed"] == []

    broken = tmp_path / "broken.json"
    broken.write_text('{\n  "records": [\n    {"y": 1,}\n  ]\n}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError) as exc_info:
        guide_me(input_path=broken, state=tmp_path / "broken_book.json")
    assert exc_info.value.lineno == 3


def test_menu_aliases_candidate_field_hints_and_feature_score_columns_stay_sound(tmp_path):
    for row in (
        {"group_id": "g1", "candidates": [{"loss": 1.0, "valid": False}, {"loss": 0.0, "valid": False}]},
        {"group_id": "g1", "rollout_losses": [1.0, 0.0], "candidate_validity": [False, False]},
    ):
        bad_menu = _jsonl(tmp_path / "bad_menu.jsonl", [row])
        assert "conflict" in _cli("posttrain", "curriculum", bad_menu, "--solve-threshold", "0.5", status=2).stderr
        with pytest.raises(ValueError, match="conflict"):
            guide_me(input_path=bad_menu, state=tmp_path / "bad_menu_state.json")

    hinted = tmp_path / "hinted_rollouts.json"
    hinted.write_text(json.dumps({
        "candidate_field": "my_losses",
        "group_hint": "batch_ref",
        "records": [
            {"batch_ref": f"b{i}", "my_losses": [1.0, 0.1], "rollouts": [{"id": "a"}, {"id": "b"}]}
            for i in range(6)
        ],
    }), encoding="utf-8")
    curr = _json("posttrain", "curriculum", hinted, "--solve-threshold", "0.5")
    assert len(curr["sft_anchors"]) == 6
    gen_ps = _json("advise", "generalize", "--input", hinted, "--shell", "powershell")
    assert "--group-hint batch_ref" in gen_ps["companion_cli_command"]

    for score_fn in (lambda i: 100 + i, lambda i: 0.25):
        score_rows = [
            {"route_id": f"r{i // 2}", "distance": i % 3, "score": score_fn(i), "rule": "express", "label": i % 2}
            for i in range(80)
        ]
        score_path = _jsonl(tmp_path / "score_features.jsonl", score_rows)
        score_state = tmp_path / f"score_state_{score_fn(1)}.json"
        intake = guide_me(input_path=score_path, state=score_state)
        assert intake["baseline_key"] is None
        sealed = guide_me(state=score_state)
        assert sealed["evidence"]["features"] == ["distance", "rule", "score"]
        guide_me(state=score_state)
        bakeoff = guide_me(state=score_state)
        assert bakeoff["evidence"]["challenger"] == "tree"

    bad_prob = _jsonl(tmp_path / "bad_prob.jsonl", [
        {"route_id": f"r{i // 2}", "distance": i % 3, "p_new": 100 + i, "label": i % 2}
        for i in range(20)
    ])
    with pytest.raises(ValueError, match="p_new"):
        guide_me(input_path=bad_prob, state=tmp_path / "bad_prob_state.json")

    assert "finite" in _cli("posttrain", "manifest", "--conformal-alpha", "inf", status=2).stderr
    only_sealed = _jsonl(tmp_path / "only_sealed.jsonl", [{"group_id": "g1", "split": "sealed", "y": 1}])
    assert _json("posttrain", "manifest", "--dataset", only_sealed, "--scope", "synthetic_lab",
                 status=2)["error"] == "ScopeMismatchError"
