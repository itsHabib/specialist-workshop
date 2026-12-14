"""Run-compressed step-history revisit analysis and caller sequence-visibility diagnostics."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
from math import isfinite

DIAGNOSIS_SHARED_CHOICE_PASSES_ALL = "shared_choice_passes_all"
DIAGNOSIS_BINDING_OR_RESOLUTION_FAILURE = "binding_or_resolution_failure"
DIAGNOSIS_DISJOINT_ACCEPTABLE_CARRY_STATE = "disjoint_acceptable_carry_state"
DIAGNOSIS_UNRESOLVED_UNKNOWN = "unresolved_unknown"


@dataclass(frozen=True)
class HistoryObservation:
    """Observed step sequence paired with caller-visible payload, choice acceptability, and binding status."""

    history_id: str
    ordered_steps: Sequence[str]
    caller_visible: Mapping[str, object]
    acceptable_choices: Mapping[str, bool | None]
    resolved_ok: Mapping[str, bool | None] | None = None


def compress_consecutive_runs(sequence: Iterable[str]) -> dict:
    """Collapse consecutive identical step tokens and detect non-consecutive option revisits."""
    if isinstance(sequence, (str, bytes, bytearray, Mapping)) or not isinstance(sequence, Iterable):
        raise ValueError("sequence must be an iterable of nonempty strings")

    runs: list[str] = []
    run_counts: dict[str, int] = {}
    raw_len = 0
    for token in sequence:
        if type(token) is not str or not token.strip():
            raise ValueError("sequence elements must be nonempty strings")
        raw_len += 1
        if not runs or runs[-1] != token:
            runs.append(token)
            run_counts[token] = run_counts.get(token, 0) + 1

    if raw_len == 0:
        raise ValueError("sequence must contain at least one element")

    distinct = sorted(run_counts)
    has_revisit = len(runs) > len(distinct)
    revisited_options = [opt for opt in distinct if run_counts[opt] > 1]
    return {
        "length": raw_len,
        "runs": runs,
        "run_count": len(runs),
        "distinct_options": distinct,
        "distinct_count": len(distinct),
        "has_revisit": has_revisit,
        "revisited_options": revisited_options,
    }


def _snapshot(value: object) -> object:
    """Copy finite JSON data with string mapping keys without preserving aliases or key order."""
    if isinstance(value, Mapping) and all(type(k) is str for k in value):
        return {k: _snapshot(value[k]) for k in sorted(value)}
    if type(value) is list:
        return [_snapshot(v) for v in value]
    if (
        value is None
        or type(value) in (str, bool, int)
        or (type(value) is float and isfinite(value))
    ):
        return value
    raise ValueError("caller_visible must contain only finite JSON data with string keys")


def _prepare_observations(
    observations: Iterable[HistoryObservation],
) -> list[
    tuple[
        tuple[str, ...],
        bool,
        object,
        dict[str, bool | None],
        dict[str, bool | None],
    ]
]:
    if isinstance(observations, (str, bytes, bytearray, Mapping)) or not isinstance(
        observations, Iterable
    ):
        raise ValueError("observations must be an iterable of HistoryObservation")

    seen_ids: set[str] = set()
    prepared: list[
        tuple[
            tuple[str, ...],
            bool,
            object,
            dict[str, bool | None],
            dict[str, bool | None],
        ]
    ] = []

    for obs in observations:
        if (
            not isinstance(obs, HistoryObservation)
            or type(obs.history_id) is not str
            or not obs.history_id.strip()
        ):
            raise ValueError("each HistoryObservation needs a nonempty string history_id")
        if obs.history_id in seen_ids:
            raise ValueError("duplicate history_id")
        seen_ids.add(obs.history_id)

        if not isinstance(obs.ordered_steps, Sequence) or isinstance(
            obs.ordered_steps, (str, bytes, bytearray)
        ):
            raise ValueError("ordered_steps must be a nonempty sequence of nonempty strings")
        run_info = compress_consecutive_runs(obs.ordered_steps)
        runs_tuple = tuple(run_info["runs"])
        obs_has_revisit = bool(run_info["has_revisit"])

        if not isinstance(obs.caller_visible, Mapping):
            raise ValueError("caller_visible must be a mapping")
        visible_snap = _snapshot(obs.caller_visible)

        if not isinstance(obs.acceptable_choices, Mapping):
            raise ValueError("acceptable_choices must be a mapping")
        acceptable = dict(obs.acceptable_choices)
        if not acceptable:
            raise ValueError("acceptable_choices must contain at least one choice")
        if any(type(c) is not str or not c.strip() for c in acceptable):
            raise ValueError("choice_id keys in acceptable_choices must be nonempty strings")
        if any(v is not None and type(v) is not bool for v in acceptable.values()):
            raise ValueError("acceptable_choices values must be bool or None")

        if obs.resolved_ok is None:
            resolved: dict[str, bool | None] = {c: True for c in acceptable}
        else:
            if not isinstance(obs.resolved_ok, Mapping):
                raise ValueError("resolved_ok must be a mapping or None")
            raw_resolved = dict(obs.resolved_ok)
            if any(type(c) is not str or not c.strip() for c in raw_resolved):
                raise ValueError("choice_id keys in resolved_ok must be nonempty strings")
            if not (set(raw_resolved) <= set(acceptable)):
                raise ValueError("resolved_ok keys must be a subset of acceptable_choices")
            if any(v is not None and type(v) is not bool for v in raw_resolved.values()):
                raise ValueError("resolved_ok values must be bool or None")
            resolved = {c: raw_resolved.get(c, True) for c in acceptable}

        prepared.append((runs_tuple, obs_has_revisit, visible_snap, acceptable, resolved))

    if not prepared:
        raise ValueError("provide at least one HistoryObservation")
    return prepared


def audit_caller_history_visibility(observations: Iterable[HistoryObservation]) -> dict:
    """Group histories by caller-visible payload and choice menu, separating state loss from binding failures.

    Each caller-equivalence group is classified into exactly one disjoint diagnosis:
    - ``shared_choice_passes_all``: at least one choice is both acceptable and resolved across all group members.
    - ``binding_or_resolution_failure``: no shared executable choice passes, yet either a universally acceptable
      choice failed action binding or an isolated run sequence encountered an explicit binding failure.
    - ``disjoint_acceptable_carry_state``: every candidate choice is explicitly unacceptable on at least one
      group member, proving the caller omitted distinguishing prior state or revisit order.
    - ``unresolved_unknown``: ``None`` in acceptability or binding leaves open whether a shared choice passes.
    """
    prepared = _prepare_observations(observations)

    revisit_observations = sum(1 for _, has_rev, _, _, _ in prepared if has_rev)

    equiv_groups: dict[
        tuple[str, tuple[str, ...]],
        list[tuple[tuple[str, ...], bool, dict[str, bool | None], dict[str, bool | None]]],
    ] = {}
    for runs_tuple, obs_has_revisit, visible_snap, acceptable, resolved in prepared:
        choice_menu = tuple(sorted(acceptable))
        equiv_key = (json.dumps(visible_snap, sort_keys=True), choice_menu)
        equiv_groups.setdefault(equiv_key, []).append(
            (runs_tuple, obs_has_revisit, acceptable, resolved)
        )

    by_diagnosis: dict[str, int] = {
        DIAGNOSIS_SHARED_CHOICE_PASSES_ALL: 0,
        DIAGNOSIS_BINDING_OR_RESOLUTION_FAILURE: 0,
        DIAGNOSIS_DISJOINT_ACCEPTABLE_CARRY_STATE: 0,
        DIAGNOSIS_UNRESOLVED_UNKNOWN: 0,
    }
    group_rows: list[dict[str, object]] = []
    collapsed_history_groups = 0

    for group_index, ((_, choice_menu), members) in enumerate(equiv_groups.items()):
        distinct_run_sequences = sorted({m[0] for m in members})
        distinct_run_count = len(distinct_run_sequences)
        if distinct_run_count >= 2:
            collapsed_history_groups += 1

        has_revisit_member = any(m[1] for m in members)
        acc = [m[2] for m in members]
        res = [m[3] for m in members]
        member_idxs = range(len(members))

        common_executable_choices = [
            c
            for c in choice_menu
            if all(acc[i][c] is True and res[i][c] is True for i in member_idxs)
        ]
        possibly_executable_choices = [
            c
            for c in choice_menu
            if all(acc[i][c] is not False and res[i][c] is not False for i in member_idxs)
        ]
        common_acceptable_ignoring_binding = [
            c for c in choice_menu if all(acc[i][c] is True for i in member_idxs)
        ]
        common_acceptable_blocked_by_binding = [
            c
            for c in common_acceptable_ignoring_binding
            if any(res[i][c] is False for i in member_idxs)
        ]
        has_explicit_binding_failure = any(
            acc[i][c] is True and res[i][c] is False
            for i in member_idxs
            for c in choice_menu
        )
        has_possible_binding_failure = any(
            acc[i][c] is not False and res[i][c] is not True
            for i in member_idxs
            for c in choice_menu
        )

        if len(common_executable_choices) > 0:
            diagnosis = DIAGNOSIS_SHARED_CHOICE_PASSES_ALL
        elif len(possibly_executable_choices) > 0:
            diagnosis = DIAGNOSIS_UNRESOLVED_UNKNOWN
        elif len(common_acceptable_blocked_by_binding) > 0 or (
            distinct_run_count == 1 and has_explicit_binding_failure
        ):
            diagnosis = DIAGNOSIS_BINDING_OR_RESOLUTION_FAILURE
        elif all(any(acc[i][c] is False for i in member_idxs) for c in choice_menu) and not (
            distinct_run_count == 1 and has_possible_binding_failure
        ):
            diagnosis = DIAGNOSIS_DISJOINT_ACCEPTABLE_CARRY_STATE
        else:
            diagnosis = DIAGNOSIS_UNRESOLVED_UNKNOWN

        by_diagnosis[diagnosis] += 1
        group_rows.append(
            {
                "group_index": group_index,
                "member_count": len(members),
                "distinct_run_count": distinct_run_count,
                "has_revisit": has_revisit_member,
                "common_executable_choices": common_executable_choices,
                "diagnosis": diagnosis,
            }
        )

    return {
        "observations": len(prepared),
        "revisit_observations": revisit_observations,
        "caller_groups": len(group_rows),
        "collapsed_history_groups": collapsed_history_groups,
        "by_diagnosis": by_diagnosis,
        "groups": group_rows,
    }
