"""Turn compiler and planner traces into verified repair pairs and abstentions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
import json
import math
from pathlib import Path
from typing import Any

from .abstain_sink import EnvelopeVetoCertificate, NecessaryEnvelopeVeto, _identifier, _sequence
from .lexicographic_gate import _flag, _number
from .posttrain_mix import _training_pool

__all__ = [
    "TraceStepRecord", "CounterfactualRepairPair", "AbstainAnchorRecord",
    "QuarantinedRepairRecord", "TraceLedgerReport", "WilsonInterval", "RepairClaimAudit",
    "compile_trace_ledger", "audit_repair_claim", "build_demo_trace_ledger_payload",
    "write_trace_ledger_jsonl", "load_trace_ledger_jsonl", "write_trace_ledger_outputs",
]


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


def _cost(value: Any, field: str) -> float:
    # Check representability without rounding large integer counters.
    _number(value, field)
    return value


def _margin(value: Any) -> float:
    if type(value) not in (float, int):
        raise ValueError("candidate_margins must contain finite numbers")
    try:
        if math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError("candidate_margins must contain finite numbers")


def _margins(values: Any) -> dict[str, float] | tuple[float, ...]:
    if isinstance(values, Mapping) and values:
        result = {str(_identifier(k, "candidate")).strip(): _margin(v) for k, v in values.items()}
        if len(result) != len(values):
            raise ValueError("candidate_margins contains duplicate candidate identifiers")
        return result
    if _sequence(values) and values:
        return tuple(_margin(v) for v in values)
    raise ValueError("candidate_margins must be a nonempty mapping or numeric sequence")


@dataclass(frozen=True)
class TraceStepRecord:
    group_id: str
    attempt_id: str
    state_hash: str
    operator_kind: str
    candidate_margins: dict[str, float] | tuple[float, ...]
    verifier_ok: bool
    failure_code: str | None
    cost_metrics: dict[str, float]
    case_id: str | None = None
    split: str | None = None
    baseline_cost: float | None = None
    solvable: bool | None = None
    candidate_repair: bool = False

    def __post_init__(self) -> None:
        if self.case_id is None:
            object.__setattr__(self, "case_id", self.group_id)

    @property
    def cost_metric(self) -> str:
        for key in ("total_cost", "cycle_cost"):
            if key in self.cost_metrics:
                return key
        return next(iter(self.cost_metrics))

    @property
    def cost(self) -> float:
        return self.cost_metrics[self.cost_metric]

    def to_dict(self) -> dict[str, Any]:
        row = {k: v for k, v in asdict(self).items() if v is not None or k == "failure_code"}
        if isinstance(self.candidate_margins, tuple):
            row["candidate_margins"] = list(self.candidate_margins)
        return row

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> TraceStepRecord:
        if not isinstance(row, Mapping):
            raise ValueError("Each trace step must be an object")
        group = str(_identifier(row.get("group_id"), "group_id")).strip()
        case = str(_identifier(row.get("case_id", group), "case_id")).strip()
        attempt = str(_identifier(row.get("attempt_id"), "attempt_id")).strip()
        passed = _flag(row, "verifier_ok")
        if passed is None:
            raise ValueError("verifier_ok is required")
        code = row.get("failure_code")
        if "failure_code" not in row or (passed and code not in (None, "")):
            raise ValueError("failure_code is required and must be empty or null on success")
        if not passed:
            code = _text(code, "failure_code")
        raw_costs = row.get("cost_metrics")
        if not isinstance(raw_costs, Mapping) or not raw_costs:
            raise ValueError("cost_metrics must be a nonempty mapping")
        costs = {_text(k, "cost metric"): _cost(v, f"cost_metrics.{k}") for k, v in raw_costs.items()}
        if len(costs) != len(raw_costs):
            raise ValueError("cost_metrics contains duplicate names")
        if len(costs) > 1 and "total_cost" not in costs and "cycle_cost" not in costs:
            raise ValueError("Multiple cost_metrics require total_cost or cycle_cost for comparison")
        margins = _margins(row.get("candidate_margins"))
        if passed and NecessaryEnvelopeVeto().certify(margins).abstain:
            raise ValueError("verifier_ok conflicts with wholly negative candidate_margins")
        return cls(
            group_id=group, case_id=case, attempt_id=attempt,
            state_hash=_text(row.get("state_hash"), "state_hash"),
            operator_kind=_text(row.get("operator_kind"), "operator_kind"),
            candidate_margins=margins,
            verifier_ok=passed, failure_code=code, cost_metrics=costs,
            split=_text(row["split"], "split").lower() if "split" in row else None,
            baseline_cost=_cost(row["baseline_cost"], "baseline_cost") if "baseline_cost" in row else None,
            solvable=_flag(row, "solvable"),
            candidate_repair=bool(_flag(
                row, "candidate_repair", "is_candidate_repair", "repair_candidate", "is_repair",
            )),
        )


@dataclass(frozen=True)
class CounterfactualRepairPair:
    group_id: str
    case_id: str
    failed_attempt: TraceStepRecord
    verified_minimal_repair: TraceStepRecord
    tried_options_count: int
    failure_codes_seen: tuple[str, ...]
    cost_delta: float
    reference_cost: float
    stratum: str = "repair"

    def to_dict(self) -> dict[str, Any]:
        return {
            **vars(self), "failed_attempt": self.failed_attempt.to_dict(),
            "verified_minimal_repair": self.verified_minimal_repair.to_dict(),
            "failure_codes_seen": list(self.failure_codes_seen),
        }


@dataclass(frozen=True)
class AbstainAnchorRecord:
    group_id: str
    case_id: str
    attempts: tuple[TraceStepRecord, ...]
    certificates: tuple[EnvelopeVetoCertificate, ...]
    reason: str
    target: str = "impossible"
    stratum: str = "abstain"

    def to_dict(self) -> dict[str, Any]:
        return {
            **vars(self), "attempts": [step.to_dict() for step in self.attempts],
            "certificates": [proof.to_dict() for proof in self.certificates],
        }


@dataclass(frozen=True)
class QuarantinedRepairRecord:
    group_id: str
    case_id: str
    attempt: TraceStepRecord
    reason: str
    reference_cost: float | None

    def to_dict(self) -> dict[str, Any]:
        return {**vars(self), "attempt": self.attempt.to_dict()}


@dataclass(frozen=True)
class TraceLedgerReport:
    record_count: int
    group_count: int
    case_count: int
    excluded_non_training_rows: int
    max_repair_cost_ratio: float
    repair_pairs: tuple[CounterfactualRepairPair, ...]
    abstain_anchors: tuple[AbstainAnchorRecord, ...]
    quarantined_repairs: tuple[QuarantinedRepairRecord, ...]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "record_count": self.record_count, "group_count": self.group_count,
            "case_count": self.case_count, "excluded_non_training_rows": self.excluded_non_training_rows,
            "max_repair_cost_ratio": self.max_repair_cost_ratio,
            "repair_pair_count": len(self.repair_pairs),
            "abstain_anchor_count": len(self.abstain_anchors),
            "quarantined_repair_count": len(self.quarantined_repairs),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.summary_dict(),
            "repair_pairs": [pair.to_dict() for pair in self.repair_pairs],
            "abstain_anchors": [anchor.to_dict() for anchor in self.abstain_anchors],
            "quarantined_repairs": [row.to_dict() for row in self.quarantined_repairs],
        }


def compile_trace_ledger(
    records: Sequence[Mapping[str, Any] | TraceStepRecord], *, max_repair_cost_ratio: float = 1.25,
) -> TraceLedgerReport:
    """Pair each failure with the cheapest verified, affordable alternative in its case.

    Supply attempts in observation order. An explicit baseline takes precedence
    over prior costs. Cost is total_cost, then cycle_cost, or a single named
    metric. The signed delta is repair cost minus the failed attempt's cost.
    Only train rows are eligible if the input uses split labels.
    """
    ratio = _number(max_repair_cost_ratio, "max_repair_cost_ratio", positive=True)
    multiplier = Fraction(str(max_repair_cost_ratio))
    if not _sequence(records) or not records:
        raise ValueError("Expected a nonempty sequence of trace steps")
    rows = [row.to_dict() if isinstance(row, TraceStepRecord) else row for row in records]
    if not all(isinstance(row, Mapping) for row in rows):
        raise ValueError("Each trace step must be an object")
    train = _training_pool(rows)
    cases: dict[tuple[str, str], list[TraceStepRecord]] = defaultdict(list)
    for row in train:
        step = TraceStepRecord.from_dict(row)
        cases[step.group_id, step.case_id].append(step)

    pairs = []
    anchors = []
    quarantined = []
    veto = NecessaryEnvelopeVeto()
    for (group, case), steps in cases.items():
        if len({step.attempt_id for step in steps}) != len(steps):
            raise ValueError(f"Duplicate attempt_id in case {case!r}")
        if len({step.cost_metric for step in steps}) != 1:
            raise ValueError(f"Inconsistent cost_metrics for case {case!r}")
        labels = {step.solvable for step in steps if step.solvable is not None}
        verified = any(step.verifier_ok for step in steps)
        if len(labels) > 1 or (verified and False in labels):
            raise ValueError(f"Conflicting solvable labels or verified pass in case {case!r}")
        failures = [step for step in steps if not step.verifier_ok and not step.candidate_repair]
        impossible = False
        if not verified and failures:
            proofs = tuple(veto.certify(step.candidate_margins) for step in steps)
            vetoed = all(proof.abstain for proof in proofs)
            if vetoed and True in labels:
                raise ValueError(f"solvable conflicts with the envelope veto for case {case!r}")
            impossible = vetoed or False in labels
            if impossible:
                clean_proofs = tuple(proof for step, proof in zip(steps, proofs) if not step.candidate_repair)
                anchors.append(AbstainAnchorRecord(
                    group, case, tuple(failures), clean_proofs,
                    "STRUCTURAL_IMPOSSIBLE" if vetoed else "EXPLICIT_UNSOLVABLE",
                ))

        best_failed = min((step.cost for step in failures), default=None)
        best_prior = None
        baseline = None
        eligible = []
        for step in steps:
            reference = step.baseline_cost if step.baseline_cost is not None else baseline
            if reference is None:
                reference = best_prior
            if not step.verifier_ok:
                if step.candidate_repair or (not verified and not impossible):
                    quarantined.append(QuarantinedRepairRecord(
                        group, case, step, "UNVERIFIED_REPAIR", reference,
                    ))
                if step.candidate_repair:
                    continue
            else:
                # A verified alternative can also precede the first failed attempt.
                if reference is None:
                    reference = best_failed
                if reference is not None:
                    if Fraction(str(step.cost)) > multiplier * Fraction(str(reference)):
                        quarantined.append(QuarantinedRepairRecord(
                            group, case, step, "COST_REGRESSION", reference,
                        ))
                        continue
                    explicit = step.baseline_cost is not None or baseline is not None
                    eligible.append((step, reference, explicit))
            # A quarantined attempt cannot change the budget for later repairs.
            if step.baseline_cost is not None:
                baseline = step.baseline_cost
            best_prior = step.cost if best_prior is None else min(best_prior, step.cost)
        if eligible and failures:
            repair, reference, explicit = min(eligible, key=lambda item: (item[0].cost, item[0].attempt_id))
            codes = tuple(dict.fromkeys(step.failure_code for step in steps if not step.verifier_ok))
            for failure in failures:
                # An older verified alternative must still fit this failure's budget.
                limit = reference if explicit else min(reference, failure.cost)
                if failure.baseline_cost is not None:
                    limit = min(limit, failure.baseline_cost)
                if Fraction(str(repair.cost)) > multiplier * Fraction(str(limit)):
                    continue
                pairs.append(CounterfactualRepairPair(
                    group, case, failure, repair, len(steps), codes,
                    repair.cost - failure.cost, limit,
                ))
    return TraceLedgerReport(
        len(rows), len({group for group, _ in cases}), len(cases), len(rows) - len(train),
        ratio, tuple(pairs), tuple(anchors), tuple(quarantined),
    )


@dataclass(frozen=True)
class WilsonInterval:
    lower: float
    upper: float
    rate: float
    width: float
    half_width: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class RepairClaimAudit:
    verdict: str
    accepted: bool
    flags: tuple[str, ...]
    n_cases: int
    model_wins: int
    search_wins: int | None
    gbdt_wins: int | None
    min_cases: int
    z: float
    model_ci: WilsonInterval
    search_ci: WilsonInterval | None
    gbdt_ci: WilsonInterval | None

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "flags": list(self.flags)}


def _wilson(wins: int, n: int, z: float, name: str) -> WilsonInterval:
    if type(wins) is not int or not 0 <= wins <= n:
        raise ValueError(f"{name} must be an integer in [0, n_cases]")
    p = wins / n
    try:
        t = z / math.sqrt(n)
    except OverflowError as exc:
        raise ValueError("n_cases exceeds the finite range") from exc
    # Scale both terms before squaring to keep even very large z finite.
    scale = math.hypot(1.0, t)
    a, b = 1.0 / scale, t / scale
    center = p * a * a + 0.5 * b * b
    radius = b * math.sqrt(p * (1 - p) * a * a + 0.25 * b * b)
    lower = 0.0 if not wins else max(0.0, center - radius)
    upper = 1.0 if wins == n else min(1.0, center + radius)
    return WilsonInterval(lower, upper, p, upper - lower, (upper - lower) / 2)


def audit_repair_claim(
    n_cases: int, model_wins: int, search_wins: int | None = None, gbdt_wins: int | None = None,
    *, min_cases: int = 100, z: float = 1.959963984540054,
) -> RepairClaimAudit:
    """Require a clear gap above both deterministic baselines on the same cases."""
    for name, value in (("n_cases", n_cases), ("min_cases", min_cases)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    z = _number(z, "z", positive=True)
    model = _wilson(model_wins, n_cases, z, "model_wins")
    search = None if search_wins is None else _wilson(search_wins, n_cases, z, "search_wins")
    gbdt = None if gbdt_wins is None else _wilson(gbdt_wins, n_cases, z, "gbdt_wins")
    flags = []
    if n_cases < min_cases:
        flags.append("UNDERPOWERED_EVAL_SLICE")
    if search is None or gbdt is None:
        flags.append("MISSING_DETERMINISTIC_BASELINES")
        verdict = "REJECT_MISSING_BASELINES"
    elif n_cases < min_cases:
        verdict = "UNDERPOWERED_EVAL_SLICE"
    elif model_wins <= max(search_wins, gbdt_wins):
        verdict = "REJECT_BEATEN_OR_TIED_BY_DETERMINISTIC_BASELINE"
    elif model.lower <= max(search.upper, gbdt.upper):
        verdict = "INCONCLUSIVE_CI_OVERLAP"
    else:
        verdict = "SUPPORTED_NEURAL_REPAIR_LIFT"
    return RepairClaimAudit(
        verdict, verdict == "SUPPORTED_NEURAL_REPAIR_LIFT", tuple(flags), n_cases,
        model_wins, search_wins, gbdt_wins, min_cases, z, model, search, gbdt,
    )


def write_trace_ledger_jsonl(path: str | Path, records: Iterable[Any]) -> None:
    """Write raw trace objects or compiled examples, one JSON object per line."""
    lines = []
    for record in records:
        row = record.to_dict() if hasattr(record, "to_dict") else record
        if not isinstance(row, Mapping):
            raise ValueError("Expected a JSON object per trace row")
        lines.append(json.dumps(dict(row), allow_nan=False, sort_keys=True) + "\n")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(lines), encoding="utf-8")


def load_trace_ledger_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a trace or a compiled JSONL file. Empty output categories are valid."""
    def finite(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite JSON number {token!r}")
        return value

    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, parse_constant=finite, parse_float=finite)
            except ValueError as exc:
                raise ValueError(f"Invalid JSONL line {index}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object on line {index}")
            rows.append(row)
    return rows


def write_trace_ledger_outputs(
    report: TraceLedgerReport, out_dir: str | Path, *, claim_audit: Mapping[str, Any] | None = None,
) -> None:
    """Keep the training files separate from quarantined evidence and the claim audit."""
    dest = Path(out_dir)
    summary = report.summary_dict()
    if claim_audit is not None:
        summary["claim_audit"] = dict(claim_audit)
    text = json.dumps(summary, indent=2, allow_nan=False, sort_keys=True)
    write_trace_ledger_jsonl(dest / "repair_pairs.jsonl", report.repair_pairs)
    write_trace_ledger_jsonl(dest / "abstain_anchors.jsonl", report.abstain_anchors)
    write_trace_ledger_jsonl(dest / "quarantined_repairs.jsonl", report.quarantined_repairs)
    (dest / "ledger_summary.json").write_text(text + "\n", encoding="utf-8")


def build_demo_trace_ledger_payload() -> dict[str, Any]:
    """Synthetic compiler passes must fit a register budget before code generation."""
    rows = []
    for group, operator, cost, margins in (
        ("loop", "unroll", 10, (-1, 1, 2)),
        ("loop", "peel", 11, (1, -2)),
        ("loop", "fold", 9, (2, -1)),
        ("branch", "inline", 4, (-1, -2)),
        ("block", "unroll", 6, (-2, 1)),
        ("block", "split", 12, (3, 1)),
    ):
        passed = margins[0] >= 0
        rows.append({
            "group_id": group, "case_id": f"{group}_ir", "split": "train",
            "attempt_id": operator, "state_hash": f"ir_{group}", "operator_kind": operator,
            "candidate_margins": list(margins), "verifier_ok": passed,
            "failure_code": "" if passed else "REGISTER_LIMIT",
            "cost_metrics": {"cycle_cost": cost, "action_count": len(margins), "context_switches": 0},
        })
    return {
        "records": rows,
        "claim_audit": {"n_cases": 20, "model_wins": 17, "search_wins": 15, "gbdt_wins": 16},
    }
