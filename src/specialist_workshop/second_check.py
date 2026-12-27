"""Public ``specialist_workshop.second_check`` facade over ``workshop.verifier_diversity``."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from workshop.verifier_diversity import (
    ALL_SECOND_CHECK_VERDICTS,
    AsymmetricCostPoint,
    BootstrapEstimate,
    ConditionalInformationAudit,
    ContingencyCube2x2x2,
    ErrorCorrelationAudit,
    FrontierPolicyPoint,
    LatencyFrontierAudit,
    POLICY_AND_GATE,
    POLICY_C1_ONLY,
    POLICY_C2_ONLY,
    POLICY_OR_ESCALATE,
    PairedCheckObservation,
    PolicyBootstrapAudit,
    PolicyCostAudit,
    SecondCheckEvidenceReport,
    VERDICT_ADD_AND_GATE,
    VERDICT_ADD_OR_ESCALATE,
    VERDICT_HARMFUL_VETO,
    VERDICT_REDUNDANT_DROP,
    bootstrap_second_check,
    build_contingency_cube,
    compute_conditional_information,
    compute_error_correlation,
    evaluate_composite_costs,
    evaluate_latency_frontier,
    evaluate_score_ensemble_cost,
    evaluate_second_check,
)

__all__ = [
    "ALL_SECOND_CHECK_VERDICTS",
    "AsymmetricCostPoint",
    "BootstrapEstimate",
    "ConditionalInformationAudit",
    "ContingencyCube2x2x2",
    "ErrorCorrelationAudit",
    "FrontierPolicyPoint",
    "LatencyFrontierAudit",
    "POLICY_AND_GATE",
    "POLICY_C1_ONLY",
    "POLICY_C2_ONLY",
    "POLICY_OR_ESCALATE",
    "PairedCheckObservation",
    "PolicyBootstrapAudit",
    "PolicyCostAudit",
    "SecondCheckEvidenceReport",
    "VERDICT_ADD_AND_GATE",
    "VERDICT_ADD_OR_ESCALATE",
    "VERDICT_HARMFUL_VETO",
    "VERDICT_REDUNDANT_DROP",
    "bootstrap_second_check",
    "build_contingency_cube",
    "compute_conditional_information",
    "compute_error_correlation",
    "evaluate_composite_costs",
    "evaluate_latency_frontier",
    "evaluate_score_ensemble_cost",
    "evaluate_second_check",
]
