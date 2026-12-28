"""Check input integrity, verifier quality and menu coverage before training."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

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
) -> ReadinessPreflightReport:
    """Report every breach, with distinct codes in repair priority order.

    Recall and missing-input share use actual failures as denominator.
    False vetoes use the remaining cases. Summary inputs may omit only the
    corruption and missing-input rates, in which case they are treated as zero.
    """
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
