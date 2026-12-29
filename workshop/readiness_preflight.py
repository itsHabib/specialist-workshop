"""Check input integrity, verifier quality and menu coverage before training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from .dataset_scope import (
    SCOPES, UNMEASURED, UNSPECIFIED, DatasetScope, ScopeMismatchError, read_dataset,
)
from .lexicographic_gate import _flag, _number

__all__ = [
    "ReadinessBlock", "ReadinessPreflightReport", "evaluate_readiness_preflight",
    "build_demo_readiness_preflight_intake",
]

_METRICS = (
    "candidate_menu_oracle_coverage", "verifier_failure_recall", "verifier_false_veto_rate",
    "corrupted_feature_fraction", "known_missing_input_error_share",
)
_THRESHOLDS = (
    "min_menu_coverage", "min_verifier_recall", "max_verifier_false_veto_rate",
    "max_corrupted_feature_fraction", "max_missing_input_error_share",
)
_ALIASES = {"menu_coverage": _METRICS[0], "judge_recall": _METRICS[1], "false_veto": _METRICS[2]}


@dataclass(frozen=True)
class ReadinessBlock:
    code: str
    metric: str
    observed: float
    threshold: float
    comparison: str
    detail: str
    remediation: str


@dataclass(frozen=True)
class ReadinessPreflightReport:
    verdict: str
    go_for_training: bool
    block_codes: tuple[str, ...]
    blocks: tuple[ReadinessBlock, ...]
    metrics: dict[str, float]
    thresholds: dict[str, float]
    record_count: int | None
    remediations: tuple[str, ...]
    scope: str = UNSPECIFIED
    dataset_sha256: str = UNMEASURED

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _probability(value: Any, field: str) -> float:
    rate = _number(value, field)
    if rate > 1:
        raise ValueError(f"{field} must be in [0, 1]")
    return rate


def _case_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("Provide a diagnostic summary or a nonempty sequence of cases")
    covered = failures = detected = false_vetoes = corrupt = missing_failures = 0
    for index, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"case {index} must be an object")

        def required(field: str) -> bool:
            value = _flag(row, field)
            if value is None:
                raise ValueError(f"case {index} needs {field}")
            return value

        covered += required("menu_has_valid_candidate")
        failed = required("true_failure")
        flagged = required("verifier_flagged_failure")
        failures += failed
        detected += failed and flagged
        false_vetoes += not failed and flagged
        corrupt += required("feature_corrupted")
        missing = required("missing_required_input")
        missing_failures += failed and missing

    count = len(records)
    if failures == 0 or failures == count:
        raise ValueError("Measuring recall and false vetoes requires both true_failure classes")
    return {
        "candidate_menu_oracle_coverage": covered / count,
        "verifier_failure_recall": detected / failures,
        "verifier_false_veto_rate": false_vetoes / (count - failures),
        "corrupted_feature_fraction": corrupt / count,
        "known_missing_input_error_share": missing_failures / failures,
    }


def evaluate_readiness_preflight(
    intake_or_records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    min_menu_coverage: float = 0.85,
    min_verifier_recall: float = 0.95,
    max_verifier_false_veto_rate: float = 0.02,
    max_corrupted_feature_fraction: float = 0.01,
    max_missing_input_error_share: float = 0.10,
    provenance: DatasetScope = DatasetScope(),
) -> ReadinessPreflightReport:
    """Report every breach, with distinct codes in repair priority order.

    Recall and missing-input share use actual failures as denominator.
    False vetoes use the remaining cases. Summary inputs may omit only the
    corruption and missing-input rates, in which case they are treated as zero.
    """
    if provenance.scope == "holdout_eval":
        raise ScopeMismatchError("Holdout evaluation cannot authorize training. Use an open training sample.")
    thresholds = {
        "min_menu_coverage": min_menu_coverage,
        "min_verifier_recall": min_verifier_recall,
        "max_verifier_false_veto_rate": max_verifier_false_veto_rate,
        "max_corrupted_feature_fraction": max_corrupted_feature_fraction,
        "max_missing_input_error_share": max_missing_input_error_share,
    }
    thresholds = {key: _probability(value, key) for key, value in thresholds.items()}
    count = None
    if isinstance(intake_or_records, Mapping):
        summary = {"corrupted_feature_fraction": 0.0, "known_missing_input_error_share": 0.0,
                   **intake_or_records}
        metrics = {key: _probability(summary.get(key), key) for key in _METRICS}
    else:
        metrics = _case_metrics(intake_or_records)
        count = len(intake_or_records)

    blocks = []

    def check(code: str, metric: str, limit: str, detail: str, remedy: str) -> None:
        value, threshold = metrics[metric], thresholds[limit]
        minimum = limit.startswith("min_")
        breached = value < threshold if minimum else value > threshold
        if breached:
            blocks.append(ReadinessBlock(
                code, metric, value, threshold, "<" if minimum else ">", detail, remedy,
            ))

    check("BLOCK_FEATURE_PLUMBING_CORRUPTION", "corrupted_feature_fraction",
          "max_corrupted_feature_fraction", "Too many cases contain corrupted features.",
          "Compare extracted features with the source fields and replay corrected rows.")
    check("BLOCK_FEATURE_PLUMBING_CORRUPTION", "known_missing_input_error_share",
          "max_missing_input_error_share", "Required inputs are missing on too many failures.",
          "Restore required inputs before generating the candidate menu.")
    check("BLOCK_BROKEN_JUDGE", "verifier_failure_recall", "min_verifier_recall",
          "The verifier misses too many actual failures.",
          "Replay missed failures against an independent reference and repair the check.")
    check("BLOCK_BROKEN_JUDGE", "verifier_false_veto_rate", "max_verifier_false_veto_rate",
          "The verifier rejects too many correct results.",
          "Add valid counterexamples to the verifier tests and remove false vetoes.")
    check("BLOCK_MENU_STARVATION", "candidate_menu_oracle_coverage", "min_menu_coverage",
          "Too few menus contain any valid candidate.",
          "Expand candidate generation and measure coverage again before fitting a ranker.")

    codes = tuple(dict.fromkeys(block.code for block in blocks))
    return ReadinessPreflightReport(
        codes[0] if codes else "GO_FOR_TRAINING", not blocks, codes, tuple(blocks),
        metrics, thresholds, count, tuple(block.remediation for block in blocks),
        provenance.scope, provenance.dataset_sha256,
    )


def build_demo_readiness_preflight_intake() -> dict[str, float]:
    """Synthetic query planner with a valid plan on only 16% of menus."""
    return {
        "candidate_menu_oracle_coverage": 0.16,
        "verifier_failure_recall": 0.98,
        "verifier_false_veto_rate": 0.005,
        "corrupted_feature_fraction": 0.0,
        "known_missing_input_error_share": 0.02,
    }


def _unmeasured(source: DatasetScope, reason: str, target: DatasetScope | None = None) -> dict[str, Any]:
    status = "UNMEASURED_ON_THIS_SCOPE"
    return {
        **source.to_dict(),
        "verdict": "SCOPE_MISMATCH_UNMEASURED" if target else status,
        "measurement_status": status,
        "go_for_training": False,
        "blocks": [], "block_codes": [], "metrics": {}, "message": reason, "remediations": [reason],
        **({"target_scope": target.scope, "target_dataset_sha256": target.dataset_sha256} if target else {}),
    }


def measure_readiness(rows: Sequence[Mapping[str, Any]], source: DatasetScope, **options: float) -> dict[str, Any]:
    """Measure only observed cases. A missing class is not a zero error rate."""
    from workshop.problem_generalizer import open_split_rows

    if source.scope == "holdout_eval":
        return _unmeasured(source, "Holdout evaluation cannot authorize training. Use an open training sample.")
    original_count = len(rows)
    rows = open_split_rows(rows, training_only=True)
    if not rows:
        return _unmeasured(source, "No open training observations. Keep development and holdout labels separate.")
    needed = ("menu_has_valid_candidate", "true_failure", "verifier_flagged_failure")
    optional = ("feature_corrupted", "missing_required_input")
    missing = [key for key in needed if not all(key in row for row in rows)]
    if missing:
        return _unmeasured(source, "Collect labeled cases with " + ", ".join(missing) + ".")
    assumed = [key for key in optional if not any(key in row for row in rows)]
    cases = []
    for row in rows:
        case = dict.fromkeys(assumed, False)
        for key in (*needed, *optional):
            if key in row:
                value = row[key]
                if isinstance(value, str) and value.lower() in {"true", "false", "0", "1"}:
                    value = value.lower() in {"true", "1"}
                case[key] = value
            if _flag(case, key) is None:
                raise ValueError(f"Missing {key} on some rows")
        cases.append(case)
    if len({row["true_failure"] for row in cases}) < 2:
        result = _unmeasured(source, "Collect both failures and successes to measure judge recall and false vetoes.")
        result["metrics"][_METRICS[0]] = sum(r["menu_has_valid_candidate"] for r in cases) / len(cases)
    else:
        result = evaluate_readiness_preflight(cases, provenance=source, **options).to_dict()
        result["measurement_status"] = "MEASURED"
    result["rates"] = {short: result["metrics"].get(key) for short, key in _ALIASES.items()}
    result["record_count"] = len(rows)
    result["excluded_non_training_rows"] = original_count - len(rows)
    result["assumed_false"] = assumed
    return result


def readiness_receipt(
    data: Mapping[str, Any], *, scope: str | None = None, dataset: str | None = None,
    target_scope: str | None = None, target_dataset: str | None = None,
) -> dict[str, Any]:
    """Shared CLI/MCP adapter. Check the requested population before testing a threshold."""
    options = {key: data[key] for key in _THRESHOLDS if key in data}
    sources = [key for key in ("records", "intake", "metrics") if key in data]
    direct = bool(data.keys() & {*_METRICS, *_ALIASES})
    if len(sources) + direct > 1 or (not sources and not direct and dataset is None):
        raise ValueError("Provide one of metrics, intake, diagnostic records, dataset or direct metric fields")
    observations = data[sources[0]] if sources else data
    if sources and sources[0] != "records" and not isinstance(observations, Mapping):
        raise ValueError("metrics or intake must be an object")

    metrics = {}
    if isinstance(observations, Mapping):
        for name in (*_METRICS, *_ALIASES):
            if name in observations:
                key = _ALIASES.get(name, name)
                if key in metrics:
                    raise ValueError(f"Duplicate metric {key}")
                metrics[key] = _probability(observations[name], key)

    # A pasted rate cannot acquire a dataset's fingerprint by proximity.
    rows = None
    if dataset is not None and not (sources or direct):
        source, rows, _ = read_dataset(dataset)
        if scope is not None and scope != source.scope:
            if source.scope != UNSPECIFIED:
                return _unmeasured(source, f"Dataset declares {source.scope}. Measure directly on {scope}.",
                                   DatasetScope(scope))
            source = DatasetScope(scope, source.dataset_sha256)
    else:
        observed = [observations] if isinstance(observations, Mapping) else observations
        if not isinstance(observed, (list, tuple)) or not all(isinstance(row, Mapping) for row in observed):
            raise ValueError("Expected diagnostic rows or a metric summary")
        declared = {DatasetScope.from_receipt(row).scope for row in (data, *observed) if "scope" in row}
        digests = {DatasetScope.from_receipt(row).dataset_sha256 for row in (data, *observed) if "dataset_sha256" in row}
        if len(declared) > 1 or len(digests) > 1:
            raise ScopeMismatchError("Conflicting scopes or dataset hashes. Measure each dataset separately.")
        source = DatasetScope(next(iter(declared), scope if scope is not None else UNSPECIFIED))
        if dataset is not None:
            if not metrics:
                raise ValueError("Provide observations or --dataset, not both")
            target_dataset = target_dataset or dataset
        if scope is not None and source.scope != scope:
            target_scope = target_scope or scope

    target = None
    if target_dataset in SCOPES:
        if target_scope is not None and target_scope != target_dataset:
            raise ValueError("Conflicting target scopes")
        target_scope, target_dataset = target_dataset, None
    if target_dataset is not None:
        target = DatasetScope.from_path(None, target_dataset)
        if target_scope is not None and target.scope not in (UNSPECIFIED, target_scope):
            return _unmeasured(source, f"Target declares {target.scope}. Measure directly on {target_scope}.",
                               DatasetScope(target_scope))
        if target.scope == UNSPECIFIED:
            inferred = source.scope if target.dataset_sha256 == source.dataset_sha256 else UNSPECIFIED
            target = DatasetScope(target_scope or inferred, target.dataset_sha256)
    elif target_scope is not None:
        target = source if target_scope == source.scope else DatasetScope(target_scope)
    if target is not None:
        try:
            source.require_same(target, measured=True)
        except ScopeMismatchError:
            name = next((f"{short}={metrics[key]:g}" for short, key in _ALIASES.items() if key in metrics), None)
            label = f"Metric {name}" if name else "The measurement"
            metric = name.split("=")[0] if name else "the metrics"
            dest = f"{target.scope} ({target_dataset})" if target_dataset else target.scope
            return _unmeasured(source, (
                f"{label} belongs to scope {source.scope} or has no matching dataset hash for {dest}. "
                f"Measure {metric} directly on {dest} before blocking training on {dest}. "
                f"Keep {source.scope} benchmark claims gated."
            ), target)

    if rows is not None:
        return measure_readiness(rows, source, **options)
    if sources == ["records"]:
        receipt = measure_readiness(observations, source, **options)
        return {**receipt, "measurement_status": "UNMEASURED_ON_THIS_SCOPE"}
    if source.scope == "holdout_eval":
        return _unmeasured(source, "Holdout evaluation cannot authorize training. Use an open training sample.")
    if metrics and not all(key in metrics for key in _METRICS[:3]):
        return _unmeasured(source, "Measure menu_coverage, judge_recall and false_veto together with --dataset.")
    report = evaluate_readiness_preflight(metrics or observations, provenance=source, **options)
    return {**report.to_dict(), "measurement_status": "UNMEASURED_ON_THIS_SCOPE"}
