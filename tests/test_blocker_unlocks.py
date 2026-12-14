"""Verify conjunctive capability unlock ranking, synthetic experiment, and standalone CLI."""

from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

import pytest

from experiments.blocker_unlocks import build_requests, run
from workshop.blocker_unlocks import RequestBlockers, rank_conjunctive_unlocks


SCRIPT = Path(__file__).resolve().parents[1] / "skills/next-experiment/scripts/blockers.py"
CSV_HEADER = "request,cohort,blockers,ungraded\n"


def invoke_cli(tmp_path: Path, *args: str, data: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-IS", str(SCRIPT), *args],
        cwd=tmp_path,
        input=data,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_exhaustive_bundle_counts_and_ungraded_quarantine():
    requests = [
        RequestBlockers("r0", ()),
        RequestBlockers("r1", ("intake",)),
        RequestBlockers("r2", ("intake", "permissions")),
        RequestBlockers("r3", ("intake", "permissions", "formatting", "archival")),
        RequestBlockers("r4", (), ungraded=("compliance",)),
        RequestBlockers("r5", ("intake", "permissions"), ungraded=("compliance",)),
    ]
    report = rank_conjunctive_unlocks(requests, max_bundle_size=3, top_k=10)
    assert json.loads(json.dumps(report)) == report
    assert report["requests"] == 6
    assert report["covered_now"] == 1
    assert report["blocked_now"] == 3
    assert report["unresolved_now"] == 2
    assert report["blocker_count_histogram"] == {"0": 1, "1": 1, "2": 1, "3": 0, "4+": 1}
    assert report["candidates"] == ["archival", "formatting", "intake", "permissions"]

    # Cross-check every bundle size against direct set-inclusion reference counts.
    graded_blocked = [frozenset(r.blockers) for r in requests if not r.ungraded and r.blockers]
    unresolved_all = [frozenset(r.blockers) for r in requests if r.ungraded]
    for k in (1, 2, 3):
        expected = []
        for bundle in combinations(report["candidates"], k):
            bset = frozenset(bundle)
            unlocked = sum(1 for req_b in graded_blocked if req_b <= bset)
            unres_ok = sum(1 for req_b in unresolved_all if req_b <= bset)
            expected.append(
                {
                    "bundle": list(bundle),
                    "newly_unlocked": unlocked,
                    "total_covered": 1 + unlocked,
                    "optimistic_total_if_ungraded_pass": 1 + unlocked + unres_ok,
                }
            )
        expected.sort(key=lambda row: (-row["newly_unlocked"], -row["total_covered"], row["bundle"]))
        assert report["best_bundles_by_size"][str(k)] == expected

    # Verify unresolved mentions count both blockers and ungraded tags on unresolved rows.
    with_compliance = rank_conjunctive_unlocks(
        requests,
        candidates=("intake", "permissions", "compliance"),
        max_bundle_size=2,
    )
    by_cap = {row["capability"]: row for row in with_compliance["by_capability"]}
    assert by_cap["compliance"]["blocked_requests"] == 0
    assert by_cap["compliance"]["unresolved_mentions"] == 2
    assert by_cap["intake"]["unresolved_mentions"] == 1
    # r3 has blockers outside explicit candidates ("formatting", "archival") so never unlocks.
    assert with_compliance["best_bundles_by_size"]["2"][0] == {
        "bundle": ["intake", "permissions"],
        "newly_unlocked": 2,
        "total_covered": 3,
        "optimistic_total_if_ungraded_pass": 5,
    }


def test_task_share_reversal_and_non_candidate_denominator():
    requests = [
        RequestBlockers(
            "r1",
            ("formatting",),
            item_counts={"formatting": 50, "intake": 5, "routing": 45},
        ),
        RequestBlockers(
            "r2",
            ("intake",),
            item_counts={"formatting": 20, "intake": 5},
        ),
        RequestBlockers(
            "r3",
            ("intake",),
            item_counts={"formatting": 20, "intake": 5},
        ),
    ]
    report = rank_conjunctive_unlocks(iter(requests), max_bundle_size=2)
    # Grand total tasks = 50 + 5 + 45 + 20 + 5 + 20 + 5 = 150 (including non-blocking "routing").
    by_cap = {row["capability"]: row for row in report["by_capability"]}
    assert by_cap["formatting"]["item_count"] == 90
    assert by_cap["formatting"]["item_share"] == pytest.approx(90 / 150)
    assert by_cap["intake"]["item_count"] == 15
    assert by_cap["intake"]["item_share"] == pytest.approx(15 / 150)
    assert report["share_vs_unlock_reversals"] == [
        {
            "higher_share": "formatting",
            "higher_unlock": "intake",
            "share_a": pytest.approx(0.60),
            "share_b": pytest.approx(0.10),
            "solo_unlocks_a": 1,
            "solo_unlocks_b": 2,
            "blocked_requests_a": 1,
            "blocked_requests_b": 2,
        }
    ]


def test_keystones_respect_ties_beyond_top_k_and_skip_zero_unlock_sizes():
    # Size 1 unlocks 0 requests; size 2 has two tied winners sharing "intake", even with top_k=1.
    requests = [
        RequestBlockers("r1", ("intake", "permissions")),
        RequestBlockers("r2", ("intake", "translation")),
    ]
    report = rank_conjunctive_unlocks(requests, max_bundle_size=2, top_k=1)
    assert report["best_bundles_by_size"]["1"][0]["newly_unlocked"] == 0
    assert len(report["best_bundles_by_size"]["2"]) == 1
    assert report["keystones"] == ["intake"]

    # Disjoint tied size-2 winners yield no keystone even with top_k=1.
    disjoint = [
        RequestBlockers("d1", ("intake", "permissions")),
        RequestBlockers("d2", ("formatting", "translation")),
    ]
    disjoint_report = rank_conjunctive_unlocks(disjoint, max_bundle_size=2, top_k=1)
    assert disjoint_report["keystones"] == []

    # When no bundle unlocks anything, keystones is empty.
    none_unlocked = rank_conjunctive_unlocks(
        [RequestBlockers("u1", ("intake", "permissions", "translation"))],
        max_bundle_size=2,
    )
    assert none_unlocked["keystones"] == []


def test_cohort_divergence_and_all_covered_edge_cases():
    shared_tie = [
        RequestBlockers("a1", ("intake", "permissions"), cohort="alpha"),
        RequestBlockers("a2", ("intake", "translation"), cohort="alpha"),
        RequestBlockers("b1", ("intake", "translation"), cohort="beta"),
    ]
    # Cohort alpha ties between {intake, permissions} and {intake, translation}, overlapping beta.
    assert rank_conjunctive_unlocks(shared_tie, max_bundle_size=2)["cohort_second_choice_diverges"] is False

    # All covered requests -> empty default candidate list and empty best_bundles_by_size.
    all_ok = rank_conjunctive_unlocks([RequestBlockers("ok1", ())])
    assert all_ok["covered_now"] == 1
    assert all_ok["candidates"] == []
    assert all_ok["best_bundles_by_size"] == {}
    assert all_ok["keystones"] == []
    assert all_ok["by_capability"] == []


def test_synthetic_experiment_matches_design_contract():
    entries = build_requests()
    assert len(entries) == 60
    report = run()
    assert report["requests"] == 60
    assert report["covered_now"] == 3
    assert report["blocked_now"] == 53
    assert report["unresolved_now"] == 4
    assert report["keystones"] == ["intake"]
    assert report["cohort_second_choice_diverges"] is True

    by_cap = {row["capability"]: row for row in report["by_capability"]}
    assert by_cap["formatting"]["item_share"] == pytest.approx(0.38)
    assert by_cap["formatting"]["solo_unlocks"] == 1
    assert by_cap["intake"]["item_share"] == pytest.approx(0.14)
    assert by_cap["intake"]["blocked_requests"] == 52

    top_reversal = report["share_vs_unlock_reversals"][0]
    assert top_reversal["higher_share"] == "formatting"
    assert top_reversal["higher_unlock"] == "intake"

    std_pair = report["by_cohort"]["standard"]["best_bundles_by_size"]["2"][0]["bundle"]
    ent_pair = report["by_cohort"]["enterprise"]["best_bundles_by_size"]["2"][0]["bundle"]
    assert std_pair == ["intake", "permissions"]
    assert ent_pair == ["intake", "translation"]


@pytest.mark.parametrize(
    "bad_requests",
    [
        [],
        "not_a_list",
        ["not_a_dataclass"],
        [RequestBlockers("", ("intake",))],
        [RequestBlockers("   ", ("intake",))],
        [RequestBlockers("dup", ("intake",)), RequestBlockers(" dup ", ("permissions",))],
        [RequestBlockers("r1", ("intake",), cohort="")],
        [RequestBlockers("r1", "intake")],
        [RequestBlockers("r1", b"intake")],
        [RequestBlockers("r1", {"intake": 1})],
        [RequestBlockers("r1", ("",))],
        [RequestBlockers("r1", ("intake",), ungraded="compliance")],
        [RequestBlockers("r1", ("intake",), ungraded=(" ",))],
        [RequestBlockers("r1", ("intake",), item_counts=[("intake", 1)])],  # type: ignore[arg-type]
        [RequestBlockers("r1", ("intake",), item_counts={"": 1})],
        [RequestBlockers("r1", ("intake",), item_counts={"intake": -1})],
        [RequestBlockers("r1", ("intake",), item_counts={"intake": True})],
        [RequestBlockers("r1", ("intake",), item_counts={"intake": 1.5})],  # type: ignore[dict-item]
    ],
)
def test_invalid_requests_rejected(bad_requests):
    with pytest.raises(ValueError):
        rank_conjunctive_unlocks(bad_requests)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"candidates": "intake"},
        {"candidates": ("",)},
        {"max_bundle_size": 0},
        {"max_bundle_size": True},
        {"top_k": 0},
        {"top_k": False},
        {"max_combinations": 0},
        {"max_combinations": 2, "candidates": ("a", "b", "c")},
    ],
)
def test_invalid_options_and_combination_cap_rejected(kwargs):
    sample = [RequestBlockers("r1", ("a", "b"))]
    with pytest.raises(ValueError):
        rank_conjunctive_unlocks(sample, **kwargs)


def test_standalone_cli_demo_and_private_id_redaction(tmp_path: Path):
    demo_txt = invoke_cli(tmp_path, "--demo")
    assert demo_txt.returncode == 0
    assert "Synthetic example" in demo_txt.stdout
    assert "Keystones: intake" in demo_txt.stdout
    assert "cohort" in demo_txt.stdout

    demo_json = invoke_cli(tmp_path, "--demo", "--json")
    assert demo_json.returncode == 0
    parsed_demo = json.loads(demo_json.stdout)
    assert parsed_demo["synthetic"] is True
    assert parsed_demo["keystones"] == ["intake"]
    assert parsed_demo["cohort_second_choice_diverges"] is True

    csv_path = tmp_path / "private_obs.csv"
    csv_path.write_text(
        CSV_HEADER
        + "private_alpha,standard,,\n"
        + "private_beta,standard,intake,\n"
        + "private_gamma,standard,intake;permissions,\n"
        + "private_delta,enterprise,intake;translation,\n"
        + "private_epsilon,enterprise,intake,compliance\n",
        encoding="utf-8",
    )
    res = invoke_cli(tmp_path, str(csv_path), "--json", "--max-bundle", "3")
    assert res.returncode == 0
    assert "private_" not in res.stdout
    assert "private_" not in res.stderr
    cli_report = json.loads(res.stdout)
    assert cli_report["synthetic"] is False

    # Verify exact parity between standalone CLI and workshop.blocker_unlocks library.
    lib_report = rank_conjunctive_unlocks(
        [
            RequestBlockers("private_alpha", (), cohort="standard"),
            RequestBlockers("private_beta", ("intake",), cohort="standard"),
            RequestBlockers("private_gamma", ("intake", "permissions"), cohort="standard"),
            RequestBlockers("private_delta", ("intake", "translation"), cohort="enterprise"),
            RequestBlockers(
                "private_epsilon", ("intake",), cohort="enterprise", ungraded=("compliance",)
            ),
        ],
        max_bundle_size=3,
    )
    for key in (
        "requests",
        "covered_now",
        "blocked_now",
        "unresolved_now",
        "best_bundles_by_size",
        "keystones",
        "by_cohort",
        "cohort_second_choice_diverges",
    ):
        assert cli_report[key] == lib_report[key]


@pytest.mark.parametrize(
    "rows_csv, max_bundle, expected_phrase",
    [
        ("r1,standard,,\n", "2", "already covered"),
        ("r1,standard,,compliance\n", "2", "unmeasured checks"),
        ("r1,standard,intake;permissions;archival,\n", "2", "Increase --max-bundle"),
        ("r1,standard,intake;permissions,\n", "2", "No single capability"),
        ("r1,standard,intake,\nr2,standard,intake;permissions,\n", "2", "in isolation"),
        ("r1,standard,intake,\nr2,standard,permissions,\n", "1", "tied top bundles"),
    ],
)
def test_cli_next_test_adapts_to_observation_pattern(
    tmp_path: Path, rows_csv: str, max_bundle: str, expected_phrase: str
):
    res = invoke_cli(
        tmp_path, "-", "--json", "--max-bundle", max_bundle, data=CSV_HEADER + rows_csv
    )
    assert res.returncode == 0
    payload = json.loads(res.stdout)
    assert expected_phrase in payload["next_test"]


@pytest.mark.parametrize(
    "args, stdin_data",
    [
        ((), ""),
        (("--demo", "-"), CSV_HEADER + "r1,standard,,\n"),
        (("-",), ""),
        (("-",), "wrong,header,only\n1,2,3\n"),
        (("-",), CSV_HEADER),
        (("-",), CSV_HEADER + "r1,standard,\n"),
        (("-",), CSV_HEADER + " ,standard,intake,\n"),
        (("-",), CSV_HEADER + "r1, ,intake,\n"),
        (("-",), CSV_HEADER + "private_dup,standard,,\n private_dup ,enterprise,,\n"),
        (("-",), CSV_HEADER + "r1,standard,intake;,\n"),
        (("-",), CSV_HEADER + "r1,standard,;intake,\n"),
        (("-",), CSV_HEADER + "r1,standard,intake;;permissions,\n"),
        (("-",), CSV_HEADER + "r1,standard, ,\n"),
        (("-",), CSV_HEADER + "r1,standard,, \n"),
        (("-", "--max-bundle", "0"), CSV_HEADER + "r1,standard,intake,\n"),
    ],
)
def test_cli_rejects_malformed_or_duplicate_inputs(
    tmp_path: Path, args: tuple[str, ...], stdin_data: str
):
    res = invoke_cli(tmp_path, *args, data=stdin_data)
    assert res.returncode == 2
    assert not res.stdout
    assert "private_dup" not in res.stderr
