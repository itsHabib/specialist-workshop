"""Unit tests for strict prefix replay projection, future invariance, superset release, and root factors."""

from __future__ import annotations

import json

import pytest

from experiments.prefix_replay import run
from tests.test_domain_neutrality import (
    REPO_ROOT,
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _compile_word_regex,
)
from workshop.prefix_replay import (
    allowlist_projector,
    audit_future_invariance,
    cross_root_factors,
    filter_superset_stable_releases,
)


def test_synthetic_experiment_end_to_end_findings():
    report = run()
    assert json.loads(json.dumps(report)) == report

    inv = report["future_invariance"]
    deny = inv["denylist_audit"]
    allow = inv["allowlist_audit"]
    assert deny["records"] == 8
    assert deny["passed"] is False
    assert deny["leaked_candidates_count"] == 0
    assert deny["leaked_scores_count"] == 8
    assert deny["leaked_choice_count"] == 8
    assert deny["leaked_records"] == 8

    assert allow == {
        "records": 8,
        "passed": True,
        "invariant_records": 8,
        "leaked_records": 0,
        "leaked_candidates_count": 0,
        "leaked_scores_count": 0,
        "leaked_choice_count": 0,
    }

    sup = report["superset_release"]
    f_rep = sup["filter_report"]
    assert f_rep["total_items"] == 20
    assert f_rep["released_count"] == 11
    assert f_rep["held_count"] == 9
    assert f_rep["release_rate"] == pytest.approx(0.55)
    assert f_rep["supersets_checked"] == 8
    assert len(f_rep["released_decisions"]) == 11
    assert len(f_rep["held_items"]) == 9
    assert sup["naive_immediate_released_count"] == 19
    assert sup["naive_reversals_across_completions"] > 0
    assert sup["filtered_reversals_across_completions"] == 0

    rf = report["root_factors"]
    assert rf["cases"] == 16
    assert rf["replays"] == 128
    assert rf["baseline_arm"] == "menu=0,exec=0,flag=0"
    assert rf["by_arm"]["menu=0,exec=0,flag=0"]["wins"] == 4
    assert rf["by_arm"]["menu=0,exec=0,flag=1"]["wins"] == 0
    assert rf["by_arm"]["menu=0,exec=0,flag=1"]["regressions"] == 4
    assert rf["by_arm"]["menu=1,exec=1,flag=0"]["wins"] == 10
    assert rf["by_arm"]["menu=1,exec=1,flag=0"]["regressions"] == 0
    assert rf["by_arm"]["menu=1,exec=1,flag=1"]["wins"] == 16
    assert rf["by_arm"]["menu=1,exec=1,flag=1"]["gains"] == 12
    assert rf["by_arm"]["menu=1,exec=1,flag=1"]["regressions"] == 0
    assert rf["flag_only_premature_regressions"] == [
        "onboard-01",
        "onboard-02",
        "onboard-03",
        "onboard-04",
    ]
    assert len(rf["true_joint_unlocks"]) == 8


def test_allowlist_projector_nested_filtering_generators_and_deepcopy_isolation():
    project = allowlist_projector(
        (k for k in ("account", "intake", "notes", "tags", "absent_key", "account")),
        nested_allowlists={
            "intake": (sk for sk in ("tier", "tracks", "tier")),
            "notes": ("summary",),
        },
    )
    source = {
        "account": "acct-7",
        "intake": {
            "tier": "enterprise",
            "tracks": ["alpha", "beta"],
            "future_override": {"beta": 0.9},
        },
        "notes": [{"summary": "plain-entry", "future_flag": True}],
        "tags": ["plain-tag"],
        "archive_secret": {"score_boost": 99},
    }

    first = project(source)
    assert first == {
        "account": "acct-7",
        "intake": {"tier": "enterprise", "tracks": ["alpha", "beta"]},
        "notes": [{"summary": "plain-entry"}],
        "tags": ["plain-tag"],
    }

    # Mutating projected output must not touch source, and repeated calls reuse consumed generators.
    first["intake"]["tracks"].append("mutated")  # type: ignore[index]
    first["notes"].append({"summary": "extra"})  # type: ignore[attr-defined]
    first["tags"].append("extra-tag")  # type: ignore[attr-defined]
    source["archive_secret"]["score_boost"] = 500  # type: ignore[index]

    second = project(source)
    assert second == {
        "account": "acct-7",
        "intake": {"tier": "enterprise", "tracks": ["alpha", "beta"]},
        "notes": [{"summary": "plain-entry"}],
        "tags": ["plain-tag"],
    }


def test_allowlist_projector_list_and_tuple_of_mappings_and_non_mapping_rejection():
    from types import MappingProxyType

    project = allowlist_projector(
        ["options_list", "options_tuple"],
        nested_allowlists={
            "options_list": ["id", "tier"],
            "options_tuple": ["id"],
        },
    )
    record = {
        "options_list": [
            {"id": "opt_1", "tier": "fast", "secret_future": 99},
            MappingProxyType({"id": "opt_2", "secret_future": 42}),
        ],
        "options_tuple": (
            {"id": "opt_a", "post_audit_hint": "drop_me"},
            {"id": "opt_b"},
        ),
        "unlisted_top": "hidden",
    }
    out = project(record)
    assert type(out["options_list"]) is list
    assert type(out["options_tuple"]) is tuple
    assert out == {
        "options_list": [{"id": "opt_1", "tier": "fast"}, {"id": "opt_2"}],
        "options_tuple": ({"id": "opt_a"}, {"id": "opt_b"}),
    }

    for bad_val in (
        ["plain-string"],
        [{"id": "opt_1"}, "non-mapping"],
        ("not-a-mapping",),
        "raw-string",
        123,
        None,
    ):
        with pytest.raises(ValueError, match="nested_allowlists"):
            project({"options_list": bad_val})


def test_allowlist_projector_validation():
    for bad_keys in ("account", b"account", {"account": 1}, 42, [""], ["   "], [None]):
        with pytest.raises(ValueError):
            allowlist_projector(bad_keys)  # type: ignore[arg-type]

    for bad_nested in (
        "not_a_mapping",
        ["intake"],
        {"": ["tier"]},
        {"   ": ["tier"]},
        {123: ["tier"]},
        {"intake": "tier"},
        {"intake": {"tier": 1}},
        {"intake": [""]},
        {"intake": ["  "]},
        {"intake": [7]},
    ):
        with pytest.raises(ValueError):
            allowlist_projector(["intake"], nested_allowlists=bad_nested)  # type: ignore[arg-type]

    project = allowlist_projector(["account"])
    for bad_record in (None, ["account"], "account", 123):
        with pytest.raises(ValueError):
            project(bad_record)  # type: ignore[arg-type]


def test_audit_future_invariance_detects_order_score_and_type_leaks_independently():
    records = [
        {"id": "r_clean", "future_mode": "none"},
        {"id": "r_order", "future_mode": "none"},
        {"id": "r_score_val", "future_mode": "none"},
        {"id": "r_score_key", "future_mode": "none"},
        {"id": "r_choice_type", "future_mode": "none"},
    ]

    def passthrough(rec):
        return rec

    def perturb(rec):
        out = dict(rec)
        out["future_mode"] = "perturbed"
        return out

    def evaluate(view):
        rid = view["id"]
        pert = view["future_mode"] == "perturbed"
        if rid == "r_clean":
            # Sub-1e-12 numeric noise must pass invariance.
            delta = 5e-13 if pert else 0.0
            return {
                "candidates": ["a", "b"],
                "scores": {"a": 0.8 + delta, "b": 0.2},
                "choice": "a",
            }
        if rid == "r_order":
            # Identical candidate set, different sequence order -> candidate leak only.
            cands = ["b", "a"] if pert else ["a", "b"]
            return {"candidates": cands, "scores": {"a": 0.8, "b": 0.2}, "choice": "a"}
        if rid == "r_score_val":
            # Identical candidates and choice, score shift > 1e-12 -> score leak only.
            bump = 1e-6 if pert else 0.0
            return {
                "candidates": ["a", "b"],
                "scores": {"a": 0.8 + bump, "b": 0.2},
                "choice": "a",
            }
        if rid == "r_score_key":
            # Extra cached key in scores map -> score leak only.
            scores = {"a": 0.8, "b": 0.2, "extra": 0.1} if pert else {"a": 0.8, "b": 0.2}
            return {"candidates": ["a", "b"], "scores": scores, "choice": "a"}
        # True (bool) vs 1 (int) on choice -> type-safe choice leak only!
        return {
            "candidates": ["a", "b"],
            "scores": {"a": 0.8, "b": 0.2},
            "choice": 1 if pert else True,
        }

    report = audit_future_invariance(records, passthrough, evaluate, perturb)
    assert json.loads(json.dumps(report)) == report
    assert report == {
        "records": 5,
        "passed": False,
        "invariant_records": 1,
        "leaked_records": 4,
        "leaked_candidates_count": 1,
        "leaked_scores_count": 2,
        "leaked_choice_count": 1,
    }


def test_audit_future_invariance_catches_in_place_mutating_evaluate_step_and_bytearray():
    shared_cands: list[str] = []
    shared_scores: dict[str, float] = {}
    shared_result: dict[str, object] = {
        "candidates": shared_cands,
        "scores": shared_scores,
        "choice": None,
    }

    def mutating_eval(view: object) -> dict[str, object]:
        assert isinstance(view, dict)
        is_pert = view.get("future_secret") == "mutated"
        shared_cands.clear()
        shared_cands.extend(["opt_b", "opt_a"] if is_pert else ["opt_a", "opt_b"])
        shared_scores.clear()
        shared_scores.update(
            {"opt_a": 0.2, "opt_b": 0.9} if is_pert else {"opt_a": 0.9, "opt_b": 0.2}
        )
        shared_result["choice"] = "opt_b" if is_pert else "opt_a"
        return shared_result

    report = audit_future_invariance(
        [{"id": "rec_1", "future_secret": "orig"}],
        lambda rec: rec,
        mutating_eval,
        lambda rec: {**rec, "future_secret": "mutated"},
    )
    assert report == {
        "records": 1,
        "passed": False,
        "invariant_records": 0,
        "leaked_records": 1,
        "leaked_candidates_count": 1,
        "leaked_scores_count": 1,
        "leaked_choice_count": 1,
    }

    raw_bytes = bytearray(b"account")
    with pytest.raises(ValueError):
        allowlist_projector(raw_bytes)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_future_invariance(
            raw_bytes,  # type: ignore[arg-type]
            lambda r: r,
            mutating_eval,
            lambda r: dict(r),
        )
    with pytest.raises(ValueError):
        filter_superset_stable_releases(raw_bytes, [], ["opt_a"], lambda _i, _s: "ok")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cross_root_factors(raw_bytes, lambda *_a: True)  # type: ignore[arg-type]


def test_audit_future_invariance_validation():
    good_records = [{"k": 1}]
    good_proj = lambda r: r
    good_eval = lambda _v: {"candidates": ["c1"], "scores": {"c1": 1.0}, "choice": "c1"}
    good_pert = lambda r: dict(r)

    for bad_records in ([], "rec", {"k": 1}, [123]):
        with pytest.raises(ValueError):
            audit_future_invariance(bad_records, good_proj, good_eval, good_pert)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        audit_future_invariance(good_records, None, good_eval, good_pert)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_future_invariance(good_records, good_proj, None, good_pert)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_future_invariance(good_records, good_proj, good_eval, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        audit_future_invariance(good_records, good_proj, good_eval, lambda _r: ["not_map"])  # type: ignore[return-value]

    bad_step_outputs = (
        "not_a_mapping",
        {"candidates": ["c1"], "scores": {"c1": 1.0}},
        {"candidates": "c1", "scores": {"c1": 1.0}, "choice": "c1"},
        {"candidates": {"c1"}, "scores": {"c1": 1.0}, "choice": "c1"},
        {"candidates": ["c1", "c1"], "scores": {"c1": 1.0}, "choice": "c1"},
        {"candidates": [""], "scores": {}, "choice": None},
        {"candidates": ["c1"], "scores": ["not_map"], "choice": "c1"},
        {"candidates": ["c1"], "scores": {"": 1.0}, "choice": "c1"},
        {"candidates": ["c1"], "scores": {"c1": True}, "choice": "c1"},
        {"candidates": ["c1"], "scores": {"c1": float("nan")}, "choice": "c1"},
        {"candidates": ["c1"], "scores": {"c1": float("inf")}, "choice": "c1"},
        {"candidates": ["c1"], "scores": {"c1": 1.0}, "choice": 1.5},
        {"candidates": ["c1"], "scores": {"c1": 1.0}, "choice": ["c1"]},
    )
    for bad_out in bad_step_outputs:
        with pytest.raises(ValueError):
            audit_future_invariance(good_records, good_proj, lambda _v, o=bad_out: o, good_pert)  # type: ignore[return-value]


def test_filter_superset_stable_releases_intermediate_supersets_and_type_safety():
    items = ("always_ok", "two_step_flip", "bool_vs_int", "none_base")
    confirmed = ("opt_0",)
    pool = ("opt_0", "opt_1", "opt_2", "opt_3", "opt_4")

    def decide(item: str, active: frozenset[str]) -> object:
        if item == "always_ok":
            return "route_primary"
        if item == "two_step_flip":
            # Same at size 1 (confirmed), size 2 (all single additions), and size 5 (full pool),
            # yet flips at size 3 (two pending additions)!
            return "route_alt" if len(active) == 3 else "route_primary"
        if item == "bool_vs_int":
            return 1 if "opt_4" in active else True
        return None

    exhaustive = filter_superset_stable_releases(
        items, confirmed, pool, decide, check_all_supersets=True
    )
    assert json.loads(json.dumps(exhaustive)) == exhaustive
    assert exhaustive["supersets_checked"] == 16
    assert exhaustive["released_decisions"] == {"always_ok": "route_primary"}
    assert exhaustive["held_items"] == ["two_step_flip", "bool_vs_int", "none_base"]

    endpoint_plus_single = filter_superset_stable_releases(
        items, confirmed, pool, decide, check_all_supersets=False
    )
    # 1 confirmed + 4 single additions + 1 full pool = 6 distinct supersets.
    assert endpoint_plus_single["supersets_checked"] == 6
    assert endpoint_plus_single["released_decisions"] == {
        "always_ok": "route_primary",
        "two_step_flip": "route_primary",
    }
    assert endpoint_plus_single["held_items"] == ["bool_vs_int", "none_base"]

    # Degenerate remainder sizes 0 and 1 must not double-count confirmed_set or pool_set.
    rem_zero = filter_superset_stable_releases(
        ("always_ok",), ("opt_0",), ("opt_0",), decide, check_all_supersets=False
    )
    assert rem_zero["supersets_checked"] == 1

    calls = 0

    def counting_decide(_item: str, _active: frozenset[str]) -> str:
        nonlocal calls
        calls += 1
        return "ok"

    rem_one = filter_superset_stable_releases(
        ("always_ok",), ("opt_0",), ("opt_0", "opt_1"), counting_decide, check_all_supersets=False
    )
    assert rem_one["supersets_checked"] == 2
    assert calls == 2


def test_filter_superset_stable_releases_bounds_and_validation():
    large_pool = [f"opt_{i:02d}" for i in range(14)]
    with pytest.raises(ValueError, match="max_supersets"):
        filter_superset_stable_releases(
            ["item_1"],
            ["opt_00"],
            large_pool,
            lambda _i, _s: "ok",
            check_all_supersets=True,
            max_supersets=4096,
        )

    with pytest.raises(ValueError, match="max_supersets"):
        filter_superset_stable_releases(
            ["item_1"],
            ["opt_00"],
            large_pool,
            lambda _i, _s: "ok",
            check_all_supersets=False,
            max_supersets=3,
        )

    from types import MappingProxyType

    ro_proj = allowlist_projector(["route"], nested_allowlists={"route": ["tier"]})
    ro_out = ro_proj(MappingProxyType({"route": MappingProxyType({"tier": "fast", "secret": 1}), "extra": 2}))
    assert ro_out == {"route": {"tier": "fast"}}
    ro_rel = filter_superset_stable_releases(
        ["item_1"], ["opt_00"], ["opt_00", "opt_01"], lambda _i, _s: MappingProxyType({"tier": "fast"})
    )
    assert json.loads(json.dumps(ro_rel))["released_decisions"] == {"item_1": {"tier": "fast"}}

    bounded_fast = filter_superset_stable_releases(
        ["item_1"],
        ["opt_00"],
        large_pool,
        lambda _i, _s: "ok",
        check_all_supersets=False,
        max_supersets=4096,
    )
    assert bounded_fast["supersets_checked"] == 15
    assert bounded_fast["released_count"] == 1

    # confirmed_options outside candidate_pool must raise ValueError.
    with pytest.raises(ValueError, match="subset"):
        filter_superset_stable_releases(
            ["item_1"], ["unknown_opt"], ["opt_a"], lambda _i, _s: "ok"
        )

    for bad_items in ([], "item_1", ["dup", "dup"], [""], ["  "], [123]):
        with pytest.raises(ValueError):
            filter_superset_stable_releases(bad_items, [], ["opt_a"], lambda _i, _s: "ok")  # type: ignore[arg-type]

    for bad_opts in ("opt_a", {"opt_a": 1}, [""], ["   "], [None]):
        with pytest.raises(ValueError):
            filter_superset_stable_releases(["item_1"], bad_opts, ["opt_a"], lambda _i, _s: "ok")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            filter_superset_stable_releases(["item_1"], [], bad_opts, lambda _i, _s: "ok")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        filter_superset_stable_releases(["item_1"], [], ["opt_a"], None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        filter_superset_stable_releases(
            ["item_1"], [], ["opt_a"], lambda _i, _s: "ok", check_all_supersets=1  # type: ignore[arg-type]
        )
    for bad_max in (0, -5, True, False, 1.5):
        with pytest.raises(ValueError):
            filter_superset_stable_releases(
                ["item_1"], [], ["opt_a"], lambda _i, _s: "ok", max_supersets=bad_max  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError):
        filter_superset_stable_releases(
            ["item_1"], [], ["opt_a"], lambda _i, _s: float("nan")
        )


def test_cross_root_factors_unknown_transitions_deepcopy_and_validation():
    shared_payload = {"kind": "joint", "history": ["seed"]}
    cases = [
        ("c_safe_regress", {"kind": "safe_regress"}),
        ("c_joint", shared_payload),
        ("c_single_menu", {"kind": "single_menu"}),
        ("c_base_unknown", {"kind": "base_unknown"}),
        ("c_arm_unknown", {"kind": "arm_unknown"}),
    ]

    def run_arm(payload: object, menu: bool, exec_done: bool, flag: bool) -> bool | None:
        assert isinstance(payload, dict)
        kind = payload["kind"]
        # Mutate payload in place to verify deepcopy isolation across all 8 arms.
        payload["mutated"] = True
        if "history" in payload:
            payload["history"].append("touched")
            assert payload["history"] == ["seed", "touched"]

        if kind == "safe_regress":
            return False if (not menu and not exec_done and flag) else True
        if kind == "joint":
            return menu and exec_done and flag
        if kind == "single_menu":
            return menu
        if kind == "base_unknown":
            if not menu and not exec_done and not flag:
                return None
            return False
        if menu and exec_done and flag:
            return None
        return False

    report = cross_root_factors(cases, run_arm)
    assert shared_payload == {"kind": "joint", "history": ["seed"]}
    assert json.loads(json.dumps(report)) == report
    assert report["cases"] == 5
    assert report["replays"] == 40
    assert report["flag_only_premature_regressions"] == ["c_safe_regress"]
    assert report["true_joint_unlocks"] == ["c_joint"]

    base_row = report["by_arm"]["menu=0,exec=0,flag=0"]
    assert base_row == {
        "generated_menu": False,
        "stage0_executed": False,
        "completion_declared": False,
        "wins": 1,
        "losses": 3,
        "unknown": 1,
        "gains": 0,
        "regressions": 0,
        "unresolved": 1,
    }
    flag_only_row = report["by_arm"]["menu=0,exec=0,flag=1"]
    assert flag_only_row["wins"] == 0
    assert flag_only_row["losses"] == 5
    assert flag_only_row["regressions"] == 1
    assert flag_only_row["unresolved"] == 1

    full_row = report["by_arm"]["menu=1,exec=1,flag=1"]
    assert full_row["wins"] == 3
    assert full_row["losses"] == 1
    assert full_row["unknown"] == 1
    assert full_row["gains"] == 2
    assert full_row["regressions"] == 0
    # c_base_unknown has None at baseline; c_arm_unknown has None at (1,1,1) -> 2 unresolved.
    assert full_row["unresolved"] == 2

    for bad_cases in (
        [],
        "not_cases",
        {"c1": {}},
        ["not_pair"],
        [("c1", {}, "extra")],
        [("", {})],
        [("   ", {})],
        [(123, {})],
        [("dup", {}), ("dup", {})],
    ):
        with pytest.raises(ValueError):
            cross_root_factors(bad_cases, run_arm)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        cross_root_factors([("c1", {})], None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        cross_root_factors([("c1", {})], lambda *_a: 1)  # type: ignore[return-value]


def test_prefix_replay_files_pass_strict_v6_domain_neutrality():
    strict_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    owned_paths = (
        "workshop/prefix_replay.py",
        "experiments/prefix_replay.py",
        "tests/test_prefix_replay.py",
    )
    offenses: list[str] = []
    for rel in owned_paths:
        path = REPO_ROOT / rel
        assert path.is_file(), f"missing expected file {rel}"
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = strict_pattern.search(line)
            if match:
                offenses.append(f"{rel}:{lineno}: matched {match.group(0)!r}")
    assert not offenses, "Forbidden vocabulary detected:\n" + "\n".join(offenses)
