"""Compare paired outcomes and branch coverage before merging a stack of changes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
import math
from typing import Any

from .abstain_sink import _identifier, _sequence
from .lexicographic_gate import _flag, _number


__all__ = [
    "PRManifestEntry", "BisectStep", "IntegrationGateReport",
    "evaluate_integration_gate", "build_demo_integration_gate_payload",
]


@dataclass(frozen=True)
class PRManifestEntry:
    pr_id: str
    title: str
    coverage_status: str
    synthetic_fixture: str | None
    exercises_changed_branch: bool
    changed_files: tuple[str, ...]


@dataclass(frozen=True)
class BisectStep:
    step_index: int
    range_start: int
    range_end: int
    midpoint_index: int
    midpoint_pr_id: str
    left_pr_ids: tuple[str, ...]
    right_pr_ids: tuple[str, ...]


@dataclass(frozen=True)
class IntegrationGateReport:
    verdict: str
    allow_merge: bool
    block_codes: tuple[str, ...]
    newly_solved: int
    new_high_cost_errors: int
    fp_cost: float
    fn_cost: float
    net_utility: float
    cost_regressed: bool
    unverified_prs: tuple[str, ...]
    bisect_order: tuple[str, ...]
    bisect_plan: tuple[BisectStep, ...]
    max_bisect_steps: int
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _entry(row: Mapping[str, Any]) -> PRManifestEntry:
    pid = str(_identifier(row.get("pr_id"), "pr_id")).strip()
    status = _text(row.get("coverage_status")).upper().replace("-", "_").replace(" ", "_")
    if status not in {"FULL", "PARTIAL", "NOT_RUN"}:
        raise ValueError(f"{pid} requires coverage_status FULL, PARTIAL or NOT_RUN")
    files = row.get("changed_files", ())
    if not _sequence(files) or not all(_text(path) for path in files):
        raise ValueError(f"{pid} changed_files must be a sequence of nonempty paths")
    exercises = row.get("exercises_changed_branch", True)
    if type(exercises) is not bool:
        raise ValueError(f"{pid} exercises_changed_branch must be a boolean")
    fixture = row.get("synthetic_unit_fixture", row.get("synthetic_fixture"))
    if isinstance(fixture, Mapping):
        exercises = exercises and fixture.get("exercises_changed_branch") is True
        fixture = _text(fixture.get("path")) or _text(fixture.get("test_id"))
    return PRManifestEntry(
        pid, _text(row.get("title")), status, _text(fixture) or None, exercises, tuple(files),
    )


def _rows(value: Any, field: str) -> Sequence[Mapping[str, Any]]:
    if not _sequence(value) or not all(isinstance(row, Mapping) for row in value):
        raise ValueError(f"{field} must be a sequence of objects")
    return value


def _payload(data: Any) -> Mapping[str, Any]:
    """JSONL accepts a single payload, or a header followed by PRs or paired deltas."""
    if isinstance(data, Mapping):
        return data
    rows = _rows(data, "manifest")
    if not rows:
        raise ValueError("Provide a PR manifest and outcome evidence")
    header, *rest = rows
    if "pr_stack" in header:
        if not rest:
            return header
        if "case_deltas" in header:
            raise ValueError("Duplicate case_deltas in JSONL manifest")
        return {**header, "case_deltas": rest}
    if "pr_id" not in header and not rest:
        raise ValueError("Missing pr_stack in JSONL manifest")
    return {**header, "pr_stack": rows if "pr_id" in header else rest}


def _indexed(rows: Any, name: str) -> dict[str | int, Mapping[str, Any]]:
    rows = _rows(rows, name)
    if not rows:
        raise ValueError(f"{name} needs at least one case")
    result = {}
    for index, row in enumerate(rows):
        ids = {
            str(_identifier(record["case_id"], "case_id")).strip()
            for record in (row, row.get("before"), row.get("after"))
            if isinstance(record, Mapping) and "case_id" in record
        }
        if len(ids) > 1:
            raise ValueError(f"Conflicting case_id in {name} row {index}")
        # Integers represent positions only. Explicit IDs always normalize to strings.
        key = next(iter(ids), index)
        if key in result:
            raise ValueError(f"Duplicate case_id in {name}: {key}")
        result[key] = row
    if len({type(key) for key in result}) != 1:
        raise ValueError(f"Provide case_id for every row of {name} or none")
    return result


def _required_flag(row: Mapping[str, Any], *names: str) -> bool:
    value = _flag(row, *names)
    if value is None:
        raise ValueError(f"Missing {names[0]} flag")
    return value


def _delta(row: Mapping[str, Any]) -> tuple[bool, bool]:
    direct = any(key in row for key in ("newly_solved", "new_high_cost_error", "new_high_cost_errors"))
    nested = "before" in row or "after" in row
    flat = any(
        f"{side}_{field}" in row or f"{field}_{side}" in row
        for side in ("before", "after") for field in ("solved", "high_cost_error")
    )
    if direct + nested + flat != 1:
        raise ValueError("Supply one paired outcome format per case")
    if direct:
        return _required_flag(row, "newly_solved"), _required_flag(row, "new_high_cost_error", "new_high_cost_errors")

    def observation(side: str, field: str) -> bool:
        if nested:
            record = row.get(side)
            if not isinstance(record, Mapping):
                raise ValueError(f"Each case needs a paired {side} record")
            return _required_flag(record, field)
        return _required_flag(row, f"{side}_{field}", f"{field}_{side}")

    old, new = observation("before", "solved"), observation("after", "solved")
    old_error, new_error = observation("before", "high_cost_error"), observation("after", "high_cost_error")
    return not old and new, not old_error and new_error


def _counts(data: Mapping[str, Any]) -> tuple[int, int]:
    totals = "newly_solved" in data or "new_high_cost_errors" in data
    paired = "before" in data or "after" in data
    if totals + paired + ("case_deltas" in data) != 1:
        raise ValueError("Supply exactly one of outcome counts, case_deltas or before and after")
    if totals:
        for field in ("newly_solved", "new_high_cost_errors"):
            if type(data.get(field)) is not int or data[field] < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        return data["newly_solved"], data["new_high_cost_errors"]
    if paired:
        before = _indexed(data.get("before"), "before")
        after = _indexed(data.get("after"), "after")
        if before.keys() != after.keys():
            raise ValueError("before and after must pair the same cases")
        rows = ({"before": record, "after": after[key]} for key, record in before.items())
    else:
        rows = _indexed(data["case_deltas"], "case_deltas").values()
    solved = errors = 0
    for row in rows:
        solved_delta, error_delta = _delta(row)
        solved += solved_delta
        errors += error_delta
    return solved, errors


def _bisect(ids: tuple[str, ...]) -> tuple[BisectStep, ...]:
    """Preorder of possible prefix checks, with zero-based inclusive ranges.

    A failing midpoint becomes the known bad boundary. Search to its left
    for an earlier failure, or to its right if the midpoint passes.
    """
    steps = []

    def visit(start: int, end: int) -> None:
        if start > end:
            return
        mid = (start + end) // 2
        steps.append(BisectStep(
            len(steps) + 1, start, end, mid, ids[mid], ids[start:mid], ids[mid + 1:end + 1],
        ))
        visit(start, mid - 1)
        visit(mid + 1, end)

    visit(0, len(ids) - 1)
    return tuple(steps)


def evaluate_integration_gate(
    manifest_or_payload: Mapping[str, Any] | Sequence[Mapping[str, Any]], *,
    fp_cost: float = 10.0, fn_cost: float = 1.0,
) -> IntegrationGateReport:
    """Compare gains with newly introduced errors and check each PR's coverage.

    Send pr_stack and counts, case_deltas, or before/after records with solved
    and high_cost_error flags. Match records by case_id or, when all IDs are
    omitted, by position. Bisection assumes a known good base and a single
    transition to failure. Follow one branch and skip the known bad tip.
    """
    data = _payload(manifest_or_payload)
    fp = _number(fp_cost, "fp_cost")
    fn = _number(fn_cost, "fn_cost")
    solved, errors = _counts(data)
    stack = [_entry(row) for row in _rows(data.get("pr_stack"), "pr_stack")]
    ids = tuple(pr.pr_id for pr in stack)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate pr_id in pr_stack")
    unverified = tuple(
        pr.pr_id for pr in stack if pr.coverage_status != "FULL"
        and not (pr.synthetic_fixture and pr.exercises_changed_branch)
    )

    # Evaluate exact decimal ties before rounding for JSON output.
    net = Fraction(str(fn_cost)) * solved - Fraction(str(fp_cost)) * errors
    try:
        utility = float(net)
    except OverflowError as exc:
        raise ValueError("net_utility exceeds the finite range") from exc
    regressed = net < 0
    plan = _bisect(ids) if regressed else ()
    codes, reasons = [], []
    if regressed:
        codes.append("ASYMMETRIC_COST_REGRESSION")
        reasons.append("New high-cost errors outweigh newly solved cases. Bisect the PR stack.")
    if unverified:
        codes.append("UNVERIFIED_PR_COVERAGE")
        reasons.append(f"Supply a fixture exercising the changed branch for {', '.join(unverified)}.")
    if regressed:
        verdict = "BLOCK_MERGE_AND_BISECT_PR_STACK"
    elif unverified:
        verdict = "BLOCK_UNVERIFIED_PR_COVERAGE"
    else:
        verdict = "ALLOW_MERGE"
    return IntegrationGateReport(
        verdict, not codes, tuple(codes), solved, errors, fp, fn, utility, regressed,
        unverified, tuple(step.midpoint_pr_id for step in plan), plan,
        math.ceil(math.log2(len(ids))) if plan else 0, tuple(reasons),
    )


def build_demo_integration_gate_payload() -> dict[str, Any]:
    """A query planner solves two more cases but adds thirteen invalid plans."""
    return {
        "newly_solved": 2,
        "new_high_cost_errors": 13,
        "pr_stack": [
            {"pr_id": "q1", "title": "Parse predicates", "coverage_status": "FULL"},
            {"pr_id": "q2", "title": "Push filters", "coverage_status": "FULL"},
            {"pr_id": "q3", "title": "Reorder joins", "coverage_status": "PARTIAL"},
            {"pr_id": "q4", "title": "Estimate cardinality", "coverage_status": "FULL"},
            {"pr_id": "q5", "title": "Cache plans", "coverage_status": "NOT_RUN",
             "synthetic_unit_fixture": {"test_id": "test_cache_miss", "exercises_changed_branch": True}},
            {"pr_id": "q6", "title": "Prune projections", "coverage_status": "FULL"},
        ],
    }
