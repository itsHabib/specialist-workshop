"""Fixed-identifier verified intervention debt ledger with fresh run-hash evidence checks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


def _validate_nonempty_str(value: object, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _validate_nonneg_int(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be an integer >= 0")
    return value


def _unique_nonempty_strings(values: object, label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{label} must be an iterable of unique nonempty strings")
    raw_items = sorted(values, key=str) if isinstance(values, (set, frozenset)) else list(values)
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in raw_items:
        clean = _validate_nonempty_str(raw, label)
        if clean in seen:
            raise ValueError(f"duplicate {label}: {clean!r}")
        seen.add(clean)
        ordered.append(clean)
    return tuple(ordered)


@dataclass(frozen=True)
class StepExecutionEvidence:
    """Execution and verification evidence for one expected workflow step.

    ``passed`` is ``True`` when the step ran and passed its check, ``False`` on known
    failure, and ``None`` when unmeasured or unexecuted. ``fresh_run`` must be ``True``
    only when the output was produced during the current run rather than read from a
    stale or inherited cache. Any ``diagnostic_error=True`` record fails closed even if
    ``passed`` was recorded as ``True`` or ``None``.
    """

    step_id: str
    passed: bool | None
    fresh_run: bool = False
    run_id: str | None = None
    output_hash: str | None = None
    diagnostic_error: bool = False

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.step_id, "step_id")
        if self.passed is not None and type(self.passed) is not bool:
            raise ValueError("passed must be True, False, or None")
        if type(self.fresh_run) is not bool:
            raise ValueError("fresh_run must be a bool")
        if self.run_id is not None:
            _validate_nonempty_str(self.run_id, "run_id")
        if self.output_hash is not None:
            _validate_nonempty_str(self.output_hash, "output_hash")
        if type(self.diagnostic_error) is not bool:
            raise ValueError("diagnostic_error must be a bool")


def classify_step_evidence(
    ev: StepExecutionEvidence,
    *,
    require_fresh_hash: bool = True,
) -> str:
    """Classify one step evidence record into a disjoint verification state.

    Returns one of:
    - ``"failed"``: ``ev.diagnostic_error`` is ``True`` or ``ev.passed is False``.
    - ``"verified_pass"``: ``ev.passed is True`` with ``ev.fresh_run is True`` (and non-null
      ``run_id`` and ``output_hash`` whenever ``require_fresh_hash=True``).
    - ``"unverified_stale_or_unhashed"``: ``ev.passed is True`` without fresh run evidence
      (or missing ``run_id`` / ``output_hash`` when ``require_fresh_hash=True``).
    - ``"unmeasured"``: ``ev.passed is None`` with ``ev.diagnostic_error is False``.
    """
    if not isinstance(ev, StepExecutionEvidence):
        raise ValueError("ev must be a StepExecutionEvidence")
    ev.__post_init__()
    if type(require_fresh_hash) is not bool:
        raise ValueError("require_fresh_hash must be a bool")

    if ev.diagnostic_error or ev.passed is False:
        return "failed"
    if ev.passed is True:
        if require_fresh_hash:
            if (
                ev.fresh_run is True
                and ev.run_id is not None
                and ev.output_hash is not None
            ):
                return "verified_pass"
            return "unverified_stale_or_unhashed"
        return "verified_pass" if ev.fresh_run is True else "unverified_stale_or_unhashed"
    return "unmeasured"


def _index_evidence(
    records: object,
    expected_set: frozenset[str],
    label: str,
) -> dict[str, StepExecutionEvidence]:
    if isinstance(records, (str, bytes, bytearray, Mapping)) or not isinstance(records, Iterable):
        raise ValueError(f"{label} must be an iterable of StepExecutionEvidence")
    indexed: dict[str, StepExecutionEvidence] = {}
    for entry in records:
        if not isinstance(entry, StepExecutionEvidence):
            raise ValueError(f"each entry in {label} must be a StepExecutionEvidence")
        entry.__post_init__()
        if entry.step_id not in expected_set:
            raise ValueError(
                f"{label} contains unknown step_id {entry.step_id!r} outside expected_steps"
            )
        if entry.step_id in indexed:
            raise ValueError(f"duplicate step_id {entry.step_id!r} in {label}")
        indexed[entry.step_id] = entry
    return indexed


def evaluate_verified_debt_budget(
    expected_steps: Iterable[str],
    baseline: Iterable[StepExecutionEvidence],
    candidate: Iterable[StepExecutionEvidence],
    *,
    human_questions_asked: int = 0,
    deterministic_rules_applied: int = 0,
    action_cap: int = 3,
    require_fresh_hash: bool = True,
) -> dict:
    """Track fixed-ID baseline-to-candidate debt transitions without leaking step IDs.

    Every expected step omitted from ``baseline`` or ``candidate`` defaults to
    ``StepExecutionEvidence(step_id=s, passed=None)`` (``"unmeasured"``). Baseline
    failures that move into ``"unmeasured"`` or ``"unverified_stale_or_unhashed"`` in
    ``candidate`` remain charged in ``retained_prior_failure_debt`` until fresh execution
    evidence verifies resolution, and baseline verified passes that become unmeasured or
    stale are charged in ``unverified_prior_pass_debt`` so fixed-cohort bounds on
    ``baseline_known_steps`` remain Kleene-monotone as unresolved steps are executed.
    Deterministic rules incur zero human action cost, whereas each human question and
    each unresolved or failing step adds one action to the corresponding bound. Returned
    dictionaries contain aggregate counts and booleans only so private step identifiers
    never appear in serialized reports.
    """
    step_tuple = _unique_nonempty_strings(expected_steps, "expected_steps entry")
    if not step_tuple:
        raise ValueError("expected_steps must not be empty")
    expected_set = frozenset(step_tuple)

    _validate_nonneg_int(human_questions_asked, "human_questions_asked")
    _validate_nonneg_int(deterministic_rules_applied, "deterministic_rules_applied")
    _validate_nonneg_int(action_cap, "action_cap")
    if type(require_fresh_hash) is not bool:
        raise ValueError("require_fresh_hash must be a bool")

    base_map = _index_evidence(baseline, expected_set, "baseline")
    cand_map = _index_evidence(candidate, expected_set, "candidate")

    state_keys = (
        "verified_pass",
        "failed",
        "unverified_stale_or_unhashed",
        "unmeasured",
    )
    baseline_counts: dict[str, int] = {k: 0 for k in state_keys}
    candidate_counts: dict[str, int] = {k: 0 for k in state_keys}

    verified_done = 0
    verified_done_on_baseline_known = 0
    known_edit_debt = 0
    known_failures_on_baseline_known = 0
    newly_discovered_failures = 0
    retained_prior_failure_debt = 0
    unverified_prior_pass_debt = 0
    other_unresolved = 0
    verified_rescues = 0
    verified_regressions = 0
    stale_or_unhashed_claims = 0

    for step_id in step_tuple:
        base_ev = base_map.get(step_id)
        if base_ev is None:
            base_ev = StepExecutionEvidence(step_id=step_id, passed=None)
        cand_ev = cand_map.get(step_id)
        if cand_ev is None:
            cand_ev = StepExecutionEvidence(step_id=step_id, passed=None)

        base_state = classify_step_evidence(
            base_ev,
            require_fresh_hash=require_fresh_hash,
        )
        cand_state = classify_step_evidence(
            cand_ev,
            require_fresh_hash=require_fresh_hash,
        )

        baseline_counts[base_state] += 1
        candidate_counts[cand_state] += 1
        base_is_known = base_state in ("verified_pass", "failed")

        if cand_state == "verified_pass":
            verified_done += 1
            if base_is_known:
                verified_done_on_baseline_known += 1
        elif cand_state == "failed":
            known_edit_debt += 1
            if base_is_known:
                known_failures_on_baseline_known += 1
            else:
                newly_discovered_failures += 1
        elif base_state == "failed":
            retained_prior_failure_debt += 1
        elif base_state == "verified_pass":
            unverified_prior_pass_debt += 1
        else:
            other_unresolved += 1

        if base_state == "failed" and cand_state == "verified_pass":
            verified_rescues += 1
        elif base_state == "verified_pass" and cand_state == "failed":
            verified_regressions += 1

        if cand_state == "unverified_stale_or_unhashed":
            stale_or_unhashed_claims += 1

    total_steps = len(step_tuple)
    baseline_known_steps = baseline_counts["verified_pass"] + baseline_counts["failed"]
    baseline_known_actions = baseline_counts["failed"]
    baseline_lower_total_actions = baseline_counts["failed"]
    baseline_upper_total_actions = total_steps - baseline_counts["verified_pass"]

    false_savings_from_unmeasured = (
        retained_prior_failure_debt + unverified_prior_pass_debt
    )
    naive_reported_actions = human_questions_asked + known_edit_debt
    lower_actions_on_baseline_known = (
        human_questions_asked + known_failures_on_baseline_known
    )
    verified_conservative_actions_on_baseline_known = (
        human_questions_asked
        + known_failures_on_baseline_known
        + retained_prior_failure_debt
        + unverified_prior_pass_debt
    )
    lower_total_actions = human_questions_asked + known_edit_debt
    upper_total_actions = (
        human_questions_asked
        + known_edit_debt
        + retained_prior_failure_debt
        + unverified_prior_pass_debt
        + other_unresolved
    )
    meets_action_cap_verified = bool(upper_total_actions <= action_cap)
    exceeds_action_cap_guaranteed = bool(lower_total_actions > action_cap)

    return {
        "total_steps": total_steps,
        "human_questions_asked": human_questions_asked,
        "deterministic_rules_applied": deterministic_rules_applied,
        "action_cap": action_cap,
        "require_fresh_hash": require_fresh_hash,
        "baseline_counts": baseline_counts,
        "candidate_counts": candidate_counts,
        "baseline_known_steps": baseline_known_steps,
        "baseline_known_actions": baseline_known_actions,
        "baseline_lower_total_actions": baseline_lower_total_actions,
        "baseline_upper_total_actions": baseline_upper_total_actions,
        "verified_done": verified_done,
        "verified_done_on_baseline_known": verified_done_on_baseline_known,
        "known_edit_debt": known_edit_debt,
        "known_failures_on_baseline_known": known_failures_on_baseline_known,
        "newly_discovered_failures": newly_discovered_failures,
        "retained_prior_failure_debt": retained_prior_failure_debt,
        "unverified_prior_pass_debt": unverified_prior_pass_debt,
        "other_unresolved": other_unresolved,
        "verified_rescues": verified_rescues,
        "verified_regressions": verified_regressions,
        "stale_or_unhashed_claims": stale_or_unhashed_claims,
        "false_savings_from_unmeasured": false_savings_from_unmeasured,
        "naive_reported_actions": naive_reported_actions,
        "lower_actions_on_baseline_known": lower_actions_on_baseline_known,
        "verified_conservative_actions_on_baseline_known": (
            verified_conservative_actions_on_baseline_known
        ),
        "lower_total_actions": lower_total_actions,
        "upper_total_actions": upper_total_actions,
        "meets_action_cap_verified": meets_action_cap_verified,
        "exceeds_action_cap_guaranteed": exceeds_action_cap_guaranteed,
    }


__all__ = [
    "StepExecutionEvidence",
    "classify_step_evidence",
    "evaluate_verified_debt_budget",
]
