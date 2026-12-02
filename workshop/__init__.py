"""A local laboratory for teaching narrow language-model and specialist decision skills."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AsymmetricBinaryGateCascade": ("workshop.binary_stage", "AsymmetricBinaryGateCascade"),
    "CandidatePoolConfig": ("workshop.set_cover_search", "CandidatePoolConfig"),
    "CandidateProfile": ("workshop.scoped_objective", "CandidateProfile"),
    "CascadePreflightAuditor": ("workshop.preflight", "CascadePreflightAuditor"),
    "CoWExecutionState": ("workshop.set_cover_search", "CoWExecutionState"),
    "CohesiveSetCoverPlanner": ("workshop.set_cover_search", "CohesiveSetCoverPlanner"),
    "ColumnMajorHistGBDT": ("workshop.fast_hist_gbdt", "ColumnMajorHistGBDT"),
    "CommitteeDisagreementGate": ("workshop.preflight", "CommitteeDisagreementGate"),
    "ConformalPredictionResult": ("workshop.conformal", "ConformalPredictionResult"),
    "CopyOnWriteBeamSearch": ("workshop.set_cover_search", "CopyOnWriteBeamSearch"),
    "CorroboratedAbortPolicy": ("workshop.transient_guard", "CorroboratedAbortPolicy"),
    "CoupledRepairValidator": ("workshop.apply_repair_ledger", "CoupledRepairValidator"),
    "DoublyRobustCascadeEvaluator": ("workshop.off_policy", "DoublyRobustCascadeEvaluator"),
    "ExecutionFidelityClassifier": ("workshop.apply_repair_ledger", "ExecutionFidelityClassifier"),
    "FailureSlice": ("workshop.slice_finder", "FailureSlice"),
    "FrictionDominanceGuard": ("workshop.scoped_objective", "FrictionDominanceGuard"),
    "FullProgramComposer": ("workshop.program_composer", "FullProgramComposer"),
    "GroupSplitConformalSet": ("workshop.conformal", "GroupSplitConformalSet"),
    "MultiValidListwiseBoostedRanker": ("workshop.listwise_gbdt", "MultiValidListwiseBoostedRanker"),
    "OffPolicyEvaluationReport": ("workshop.off_policy", "OffPolicyEvaluationReport"),
    "PreflightRefusalError": ("workshop.preflight", "PreflightRefusalError"),
    "RegimePolicy": ("workshop.binary_stage", "RegimePolicy"),
    "ResidualDeltaRanker": ("workshop.residual_ranker", "ResidualDeltaRanker"),
    "ResidualFailureSliceMiner": ("workshop.slice_finder", "ResidualFailureSliceMiner"),
    "RiskAndFrictionUnitSizer": ("workshop.scoped_objective", "RiskAndFrictionUnitSizer"),
    "ScopedChainRanker": ("workshop.scoped_objective", "ScopedChainRanker"),
    "TransientObservationGuard": ("workshop.transient_guard", "TransientObservationGuard"),
    "TwinRevisionMemory": ("workshop.twin_memory", "TwinRevisionMemory"),
    "audit_objective_scope_leakage": ("workshop.scoped_objective", "audit_objective_scope_leakage"),
    "audit_vacuous_pass": ("workshop.apply_repair_ledger", "audit_vacuous_pass"),
    "auto_remediate_records": ("workshop.preflight", "auto_remediate_records"),
    "collapse_equivalent_candidates": ("workshop.preflight", "collapse_equivalent_candidates"),
    "compile_binary_gate_edge": ("workshop.binary_stage", "compile_binary_gate_edge"),
    "compile_gbdt_edge": ("workshop.edge_export", "compile_gbdt_edge"),
    "compile_hist_gbdt_edge": ("workshop.fast_hist_gbdt", "compile_hist_gbdt_edge"),
    "compile_transient_guard_edge": ("workshop.transient_guard", "compile_transient_guard_edge"),
    "deterministic_group_folds": ("workshop.fast_hist_gbdt", "deterministic_group_folds"),
    "verify_binary_gate_parity": ("workshop.binary_stage", "verify_binary_gate_parity"),
    "verify_gbdt_edge_parity": ("workshop.edge_export", "verify_gbdt_edge_parity"),
    "verify_hist_gbdt_parity": ("workshop.fast_hist_gbdt", "verify_hist_gbdt_parity"),
    "verify_transient_guard_parity": ("workshop.transient_guard", "verify_transient_guard_parity"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
