"""Unit tests for run-compressed revisit detection and caller sequence-visibility diagnostics."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
from types import MappingProxyType

import pytest

from experiments.sequence_visibility import (
    build_dynamic_bound_observations,
    build_dynamic_unbound_observations,
    build_lossy_static_observations,
    build_state_carrying_observations,
    run,
)
from tests.test_domain_neutrality import (
    REPO_ROOT,
    _REPO_WIDE_ENCODED_WORDS,
    _V6_EXTRA_ENCODED_WORDS,
    _compile_word_regex,
)
from workshop.sequence_visibility import (
    DIAGNOSIS_BINDING_OR_RESOLUTION_FAILURE,
    DIAGNOSIS_DISJOINT_ACCEPTABLE_CARRY_STATE,
    DIAGNOSIS_SHARED_CHOICE_PASSES_ALL,
    DIAGNOSIS_UNRESOLVED_UNKNOWN,
    HistoryObservation,
    audit_caller_history_visibility,
    compress_consecutive_runs,
)


def test_shared_note_editor_experiment_end_to_end():
    report = run()
    assert json.loads(json.dumps(report)) == report

    assert report["shared_counts"] == {"A": 2, "B": 1}
    comp = report["run_compression"]
    assert comp["A_B_A"] == {
        "length": 3,
        "runs": ["A", "B", "A"],
        "run_count": 3,
        "distinct_options": ["A", "B"],
        "distinct_count": 2,
        "has_revisit": True,
        "revisited_options": ["A"],
    }
    assert comp["A_A_B"] == {
        "length": 3,
        "runs": ["A", "B"],
        "run_count": 2,
        "distinct_options": ["A", "B"],
        "distinct_count": 2,
        "has_revisit": False,
        "revisited_options": [],
    }

    regimes = report["regimes"]

    lossy = regimes["lossy_static_choices"]
    assert lossy == {
        "observations": 2,
        "revisit_observations": 1,
        "caller_groups": 1,
        "collapsed_history_groups": 1,
        "by_diagnosis": {
            "shared_choice_passes_all": 0,
            "binding_or_resolution_failure": 0,
            "disjoint_acceptable_carry_state": 1,
            "unresolved_unknown": 0,
        },
        "groups": [
            {
                "group_index": 0,
                "member_count": 2,
                "distinct_run_count": 2,
                "has_revisit": True,
                "common_executable_choices": [],
                "diagnosis": DIAGNOSIS_DISJOINT_ACCEPTABLE_CARRY_STATE,
            }
        ],
    }

    carrying = regimes["state_carrying_caller"]
    assert carrying == {
        "observations": 2,
        "revisit_observations": 1,
        "caller_groups": 2,
        "collapsed_history_groups": 0,
        "by_diagnosis": {
            "shared_choice_passes_all": 2,
            "binding_or_resolution_failure": 0,
            "disjoint_acceptable_carry_state": 0,
            "unresolved_unknown": 0,
        },
        "groups": [
            {
                "group_index": 0,
                "member_count": 1,
                "distinct_run_count": 1,
                "has_revisit": True,
                "common_executable_choices": ["notify_A"],
                "diagnosis": DIAGNOSIS_SHARED_CHOICE_PASSES_ALL,
            },
            {
                "group_index": 1,
                "member_count": 1,
                "distinct_run_count": 1,
                "has_revisit": False,
                "common_executable_choices": ["notify_B"],
                "diagnosis": DIAGNOSIS_SHARED_CHOICE_PASSES_ALL,
            },
        ],
    }

    dyn_bound = regimes["dynamic_bound_choice"]
    assert dyn_bound == {
        "observations": 2,
        "revisit_observations": 1,
        "caller_groups": 1,
        "collapsed_history_groups": 1,
        "by_diagnosis": {
            "shared_choice_passes_all": 1,
            "binding_or_resolution_failure": 0,
            "disjoint_acceptable_carry_state": 0,
            "unresolved_unknown": 0,
        },
        "groups": [
            {
                "group_index": 0,
                "member_count": 2,
                "distinct_run_count": 2,
                "has_revisit": True,
                "common_executable_choices": ["notify_last_editor"],
                "diagnosis": DIAGNOSIS_SHARED_CHOICE_PASSES_ALL,
            }
        ],
    }

    dyn_unbound = regimes["dynamic_unbound_choice"]
    assert dyn_unbound == {
        "observations": 2,
        "revisit_observations": 1,
        "caller_groups": 1,
        "collapsed_history_groups": 1,
        "by_diagnosis": {
            "shared_choice_passes_all": 0,
            "binding_or_resolution_failure": 1,
            "disjoint_acceptable_carry_state": 0,
            "unresolved_unknown": 0,
        },
        "groups": [
            {
                "group_index": 0,
                "member_count": 2,
                "distinct_run_count": 2,
                "has_revisit": True,
                "common_executable_choices": [],
                "diagnosis": DIAGNOSIS_BINDING_OR_RESOLUTION_FAILURE,
            }
        ],
    }

    assert len(build_lossy_static_observations()) == 2
    assert len(build_state_carrying_observations()) == 2
    assert len(build_dynamic_bound_observations()) == 2
    assert len(build_dynamic_unbound_observations()) == 2


def test_compress_consecutive_runs_handles_generators_revisits_and_singletons():
    single = compress_consecutive_runs(["queue_alpha"])
    assert single == {
        "length": 1,
        "runs": ["queue_alpha"],
        "run_count": 1,
        "distinct_options": ["queue_alpha"],
        "distinct_count": 1,
        "has_revisit": False,
        "revisited_options": [],
    }

    collapsed = compress_consecutive_runs(["A", "A", "B", "A"])
    assert collapsed == {
        "length": 4,
        "runs": ["A", "B", "A"],
        "run_count": 3,
        "distinct_options": ["A", "B"],
        "distinct_count": 2,
        "has_revisit": True,
        "revisited_options": ["A"],
    }

    multi_gen = compress_consecutive_runs(
        tok for tok in ("C", "C", "A", "B", "B", "A", "C", "A", "A")
    )
    assert json.loads(json.dumps(multi_gen)) == multi_gen
    assert multi_gen == {
        "length": 9,
        "runs": ["C", "A", "B", "A", "C", "A"],
        "run_count": 6,
        "distinct_options": ["A", "B", "C"],
        "distinct_count": 3,
        "has_revisit": True,
        "revisited_options": ["A", "C"],
    }


@pytest.mark.parametrize(
    "bad_sequence",
    [
        [],
        (),
        "ABA",
        b"ABA",
        bytearray(b"ABA"),
        {"A": 1, "B": 2},
        None,
        42,
        [""],
        ["   "],
        ["\t\n"],
        ["A", ""],
        ["A", 1],
        ["A", None],
        [True],
    ],
)
def test_compress_consecutive_runs_rejects_invalid_inputs(bad_sequence):
    with pytest.raises(ValueError):
        compress_consecutive_runs(bad_sequence)  # type: ignore[arg-type]


def test_compress_consecutive_runs_rejects_empty_generator():
    with pytest.raises(ValueError):
        compress_consecutive_runs(tok for tok in ())


def test_privacy_mapping_proxy_key_order_and_json_type_separation():
    obs_ro = HistoryObservation(
        history_id="private_secret_01",
        ordered_steps=("stage_a", "stage_b", "stage_a"),
        caller_visible=MappingProxyType(
            {
                "flag": True,
                "nested": [MappingProxyType({"b": 2, "a": 1})],
            }
        ),
        acceptable_choices=MappingProxyType({"act_y": False, "act_x": True}),
        resolved_ok=MappingProxyType({"act_x": True}),
    )
    with pytest.raises(FrozenInstanceError):
        obs_ro.history_id = "mutated"  # type: ignore[misc]

    obs_reordered = HistoryObservation(
        history_id="private_secret_02",
        ordered_steps=["stage_a", "stage_a", "stage_b"],
        caller_visible={
            "nested": [{"a": 1, "b": 2}],
            "flag": True,
        },
        acceptable_choices={"act_x": True, "act_y": True},
    )
    # JSON int 1 != bool True -> separate caller group.
    obs_int_flag = HistoryObservation(
        history_id="private_secret_03",
        ordered_steps=["stage_a", "stage_b"],
        caller_visible={
            "flag": 1,
            "nested": [{"a": 1, "b": 2}],
        },
        acceptable_choices={"act_x": True, "act_y": False},
    )
    # Different choice menu -> separate caller group.
    obs_diff_menu = HistoryObservation(
        history_id="private_secret_04",
        ordered_steps=["stage_a", "stage_b"],
        caller_visible={
            "flag": True,
            "nested": [{"a": 1, "b": 2}],
        },
        acceptable_choices={"act_x": True},
    )

    report = audit_caller_history_visibility(
        obs for obs in (obs_ro, obs_reordered, obs_int_flag, obs_diff_menu)
    )
    serialized = json.dumps(report)
    assert "private_secret" not in serialized
    assert json.loads(serialized) == report

    assert report["observations"] == 4
    assert report["revisit_observations"] == 1
    assert report["caller_groups"] == 3
    assert report["collapsed_history_groups"] == 1
    assert [g["member_count"] for g in report["groups"]] == [2, 1, 1]
    assert report["groups"][0]["common_executable_choices"] == ["act_x"]
    assert report["by_diagnosis"][DIAGNOSIS_SHARED_CHOICE_PASSES_ALL] == 3


def test_identical_compressed_runs_with_different_raw_lengths_do_not_count_as_collapsed():
    # ["A", "B"] and ["A", "A", "B", "B"] share compressed runs ("A", "B") -> distinct_run_count == 1.
    observations = [
        HistoryObservation(
            history_id="isolated_short",
            ordered_steps=("A", "B"),
            caller_visible={"queue": "shared"},
            acceptable_choices={"dispatch_primary": True, "dispatch_alt": False},
            resolved_ok={"dispatch_primary": False, "dispatch_alt": True},
        ),
        HistoryObservation(
            history_id="isolated_long",
            ordered_steps=("A", "A", "B", "B"),
            caller_visible={"queue": "shared"},
            acceptable_choices={"dispatch_primary": None, "dispatch_alt": False},
            resolved_ok={"dispatch_primary": True, "dispatch_alt": True},
        ),
    ]
    report = audit_caller_history_visibility(observations)
    assert report["caller_groups"] == 1
    assert report["collapsed_history_groups"] == 0
    assert report["revisit_observations"] == 0
    assert report["groups"] == [
        {
            "group_index": 0,
            "member_count": 2,
            "distinct_run_count": 1,
            "has_revisit": False,
            "common_executable_choices": [],
            "diagnosis": DIAGNOSIS_BINDING_OR_RESOLUTION_FAILURE,
        }
    ]


def test_all_four_diagnoses_and_three_valued_unknown_handling():
    observations = [
        # Group 0: shared_choice_passes_all even when another choice fails binding.
        HistoryObservation(
            history_id="g0_a",
            ordered_steps=("A", "B", "A"),
            caller_visible={"group": "g0"},
            acceptable_choices={"c_ok": True, "c_broken": True},
            resolved_ok={"c_ok": True, "c_broken": False},
        ),
        HistoryObservation(
            history_id="g0_b",
            ordered_steps=("A", "A", "B"),
            caller_visible={"group": "g0"},
            acceptable_choices={"c_ok": True, "c_broken": False},
            resolved_ok={"c_ok": True, "c_broken": True},
        ),
        # Group 1: binding_or_resolution_failure via common acceptable choice blocked by False binding.
        HistoryObservation(
            history_id="g1_a",
            ordered_steps=("A", "B", "A"),
            caller_visible={"group": "g1"},
            acceptable_choices={"c_dyn": True, "c_static": False},
            resolved_ok={"c_dyn": True},
        ),
        HistoryObservation(
            history_id="g1_b",
            ordered_steps=("A", "A", "B"),
            caller_visible={"group": "g1"},
            acceptable_choices={"c_dyn": True, "c_static": True},
            resolved_ok={"c_dyn": False},
        ),
        # Group 2: disjoint_acceptable_carry_state even with None on non-failing member.
        HistoryObservation(
            history_id="g2_a",
            ordered_steps=("A", "B", "A"),
            caller_visible={"group": "g2"},
            acceptable_choices={"c1": False, "c2": None},
        ),
        HistoryObservation(
            history_id="g2_b",
            ordered_steps=("A", "A", "B"),
            caller_visible={"group": "g2"},
            acceptable_choices={"c1": True, "c2": False},
        ),
        # Group 3: unresolved_unknown due to None in acceptable_choices.
        HistoryObservation(
            history_id="g3_a",
            ordered_steps=("A", "B", "A"),
            caller_visible={"group": "g3"},
            acceptable_choices={"c1": True, "c2": False},
        ),
        HistoryObservation(
            history_id="g3_b",
            ordered_steps=("A", "A", "B"),
            caller_visible={"group": "g3"},
            acceptable_choices={"c1": None, "c2": True},
        ),
        # Group 4: unresolved_unknown due to None (untested binding) in resolved_ok.
        HistoryObservation(
            history_id="g4_untested_binding",
            ordered_steps=("A", "B"),
            caller_visible={"group": "g4"},
            acceptable_choices={"c1": True, "c2": False},
            resolved_ok={"c1": None},
        ),
    ]

    report = audit_caller_history_visibility(observations)
    assert json.loads(json.dumps(report)) == report
    assert report["observations"] == 9
    assert report["revisit_observations"] == 4
    assert report["caller_groups"] == 5
    assert report["collapsed_history_groups"] == 4
    assert report["by_diagnosis"] == {
        DIAGNOSIS_SHARED_CHOICE_PASSES_ALL: 1,
        DIAGNOSIS_BINDING_OR_RESOLUTION_FAILURE: 1,
        DIAGNOSIS_DISJOINT_ACCEPTABLE_CARRY_STATE: 1,
        DIAGNOSIS_UNRESOLVED_UNKNOWN: 2,
    }
    assert [g["diagnosis"] for g in report["groups"]] == [
        DIAGNOSIS_SHARED_CHOICE_PASSES_ALL,
        DIAGNOSIS_BINDING_OR_RESOLUTION_FAILURE,
        DIAGNOSIS_DISJOINT_ACCEPTABLE_CARRY_STATE,
        DIAGNOSIS_UNRESOLVED_UNKNOWN,
        DIAGNOSIS_UNRESOLVED_UNKNOWN,
    ]


def test_pure_boolean_truth_table_never_emits_unresolved_unknown():
    observations: list[HistoryObservation] = []
    group_id = 0
    for runs_pair in ((("A", "B"), ("A", "A", "B")), (("A", "B", "A"), ("A", "A", "B"))):
        for a0 in (False, True):
            for b0 in (False, True):
                for r0 in (False, True):
                    for a1 in (False, True):
                        for b1 in (False, True):
                            for r1 in (False, True):
                                observations.append(
                                    HistoryObservation(
                                        history_id=f"bool_{group_id}_0",
                                        ordered_steps=runs_pair[0],
                                        caller_visible={"gid": group_id},
                                        acceptable_choices={"c1": a0, "c2": b0},
                                        resolved_ok={"c1": r0, "c2": True},
                                    )
                                )
                                observations.append(
                                    HistoryObservation(
                                        history_id=f"bool_{group_id}_1",
                                        ordered_steps=runs_pair[1],
                                        caller_visible={"gid": group_id},
                                        acceptable_choices={"c1": a1, "c2": b1},
                                        resolved_ok={"c1": r1, "c2": False},
                                    )
                                )
                                group_id += 1

    report = audit_caller_history_visibility(observations)
    assert report["caller_groups"] == group_id
    assert sum(report["by_diagnosis"].values()) == group_id
    assert report["by_diagnosis"][DIAGNOSIS_UNRESOLVED_UNKNOWN] == 0


def test_exhaustive_three_valued_kleene_monotonicity_across_all_13122_states():
    from itertools import product

    tri = (False, True, None)
    runs_pairs = ((("A", "B"), ("A", "A", "B")), (("A", "B", "A"), ("A", "A", "B")))

    for runs_pair in runs_pairs:
        observations: list[HistoryObservation] = []
        states = list(product(tri, repeat=8))
        for gid, (ac00, ac01, rs00, rs01, ac10, ac11, rs10, rs11) in enumerate(states):
            observations.append(
                HistoryObservation(
                    history_id=f"k_{gid}_0",
                    ordered_steps=runs_pair[0],
                    caller_visible={"gid": gid},
                    acceptable_choices={"c1": ac00, "c2": ac01},
                    resolved_ok={"c1": rs00, "c2": rs01},
                )
            )
            observations.append(
                HistoryObservation(
                    history_id=f"k_{gid}_1",
                    ordered_steps=runs_pair[1],
                    caller_visible={"gid": gid},
                    acceptable_choices={"c1": ac10, "c2": ac11},
                    resolved_ok={"c1": rs10, "c2": rs11},
                )
            )
        report = audit_caller_history_visibility(observations)
        diag_by_state = {
            state: row["diagnosis"]
            for state, row in zip(states, report["groups"], strict=True)
        }
        for state, diag in diag_by_state.items():
            if diag == DIAGNOSIS_UNRESOLVED_UNKNOWN:
                continue
            for idx, val in enumerate(state):
                if val is None:
                    for resolved_bool in (False, True):
                        refined = state[:idx] + (resolved_bool,) + state[idx + 1 :]
                        assert diag_by_state[refined] == diag


@pytest.mark.parametrize(
    "bad_observations",
    [
        [],
        "not_observations",
        b"not_observations",
        bytearray(b"not_observations"),
        {"h1": {}},
        None,
        123,
        ["not_an_observation"],
        [HistoryObservation("", ["A"], {}, {"c": True})],
        [HistoryObservation("   ", ["A"], {}, {"c": True})],
        [HistoryObservation(99, ["A"], {}, {"c": True})],  # type: ignore[arg-type]
        [
            HistoryObservation("dup", ["A"], {}, {"c": True}),
            HistoryObservation("dup", ["B"], {}, {"c": True}),
        ],
        [HistoryObservation("h", "ABA", {}, {"c": True})],
        [HistoryObservation("h", b"ABA", {}, {"c": True})],  # type: ignore[arg-type]
        [HistoryObservation("h", [], {}, {"c": True})],
        [HistoryObservation("h", {"A", "B"}, {}, {"c": True})],  # type: ignore[arg-type]
        [HistoryObservation("h", [""], {}, {"c": True})],
        [HistoryObservation("h", ["  "], {}, {"c": True})],
        [HistoryObservation("h", [1], {}, {"c": True})],  # type: ignore[list-item]
        [HistoryObservation("h", ["A"], [], {"c": True})],  # type: ignore[arg-type]
        [HistoryObservation("h", ["A"], {1: "bad"}, {"c": True})],  # type: ignore[dict-item]
        [HistoryObservation("h", ["A"], {"bad": float("nan")}, {"c": True})],
        [HistoryObservation("h", ["A"], {"bad": float("inf")}, {"c": True})],
        [HistoryObservation("h", ["A"], {"bad": (1, 2)}, {"c": True})],
        [HistoryObservation("h", ["A"], {}, {})],
        [HistoryObservation("h", ["A"], {}, [])],  # type: ignore[arg-type]
        [HistoryObservation("h", ["A"], {}, {"": True})],
        [HistoryObservation("h", ["A"], {}, {"   ": True})],
        [HistoryObservation("h", ["A"], {}, {1: True})],  # type: ignore[dict-item]
        [HistoryObservation("h", ["A"], {}, {"c": 1})],  # type: ignore[dict-item]
        [HistoryObservation("h", ["A"], {}, {"c": 0})],  # type: ignore[dict-item]
        [HistoryObservation("h", ["A"], {}, {"c": "yes"})],  # type: ignore[dict-item]
        [HistoryObservation("h", ["A"], {}, {"c": True}, resolved_ok=[])],  # type: ignore[arg-type]
        [HistoryObservation("h", ["A"], {}, {"c": True}, resolved_ok=True)],  # type: ignore[arg-type]
        [HistoryObservation("h", ["A"], {}, {"c": True}, resolved_ok={"extra": True})],
        [HistoryObservation("h", ["A"], {}, {"c": True}, resolved_ok={"": True})],
        [HistoryObservation("h", ["A"], {}, {"c": True}, resolved_ok={1: True})],  # type: ignore[dict-item]
        [HistoryObservation("h", ["A"], {}, {"c": True}, resolved_ok={"c": 1})],  # type: ignore[dict-item]
        [HistoryObservation("h", ["A"], {}, {"c": True}, resolved_ok={"c": "ok"})],  # type: ignore[dict-item]
    ],
)
def test_audit_caller_history_visibility_rejects_malformed_inputs(bad_observations):
    with pytest.raises(ValueError):
        audit_caller_history_visibility(bad_observations)


def test_sequence_visibility_slice_obeys_strict_domain_neutrality():
    repo_root = Path(REPO_ROOT)
    strict_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
    owned_paths = (
        "workshop/sequence_visibility.py",
        "experiments/sequence_visibility.py",
        "tests/test_sequence_visibility.py",
    )
    offenses: list[str] = []
    for rel in owned_paths:
        path = repo_root / rel
        assert path.is_file(), f"missing expected file {rel}"
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = strict_pattern.search(line)
            if match:
                offenses.append(f"{rel}:{lineno}: matched {match.group(0)!r}")
    assert not offenses, "Forbidden vocabulary detected:\n" + "\n".join(offenses)
