"""A local laboratory for teaching narrow language-model and specialist decision skills."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AsymmetricBinaryGateCascade": ("workshop.binary_stage", "AsymmetricBinaryGateCascade"),
    "CandidatePoolConfig": ("workshop.set_cover_search", "CandidatePoolConfig"),
    "CandidateProfile": ("workshop.scoped_objective", "CandidateProfile"),
    "CascadePreflightAuditor": ("workshop.preflight", "CascadePreflightAuditor"),
    "ClaimedSubgraph": ("workshop.claim_dag", "ClaimedSubgraph"),
    "CoWExecutionState": ("workshop.set_cover_search", "CoWExecutionState"),
    "CoarseFinePairSizer": ("workshop.coarse_fine_pair", "CoarseFinePairSizer"),
    "CohesiveSetCoverPlanner": ("workshop.set_cover_search", "CohesiveSetCoverPlanner"),
    "ColumnMajorHistGBDT": ("workshop.fast_hist_gbdt", "ColumnMajorHistGBDT"),
    "CommitteeDisagreementGate": ("workshop.preflight", "CommitteeDisagreementGate"),
    "ConformalPredictionResult": ("workshop.conformal", "ConformalPredictionResult"),
    "CopyOnWriteBeamSearch": ("workshop.set_cover_search", "CopyOnWriteBeamSearch"),
    "CorroboratedAbortPolicy": ("workshop.transient_guard", "CorroboratedAbortPolicy"),
    "CoupledBottleneckPropagator": ("workshop.coupled_bottleneck", "CoupledBottleneckPropagator"),
    "CoupledRepairValidator": ("workshop.apply_repair_ledger", "CoupledRepairValidator"),
    "CoupledSingleVsSplitSelector": ("workshop.coupled_bottleneck", "CoupledSingleVsSplitSelector"),
    "DependencyCycleError": ("workshop.claim_dag", "DependencyCycleError"),
    "DoublyRobustCascadeEvaluator": ("workshop.off_policy", "DoublyRobustCascadeEvaluator"),
    "ExceedanceBudgetScorer": ("workshop.monotonic_metrics", "ExceedanceBudgetScorer"),
    "ExecutionFidelityClassifier": ("workshop.apply_repair_ledger", "ExecutionFidelityClassifier"),
    "ExecutionUnitSpec": ("workshop.coarse_fine_pair", "ExecutionUnitSpec"),
    "FailureSlice": ("workshop.slice_finder", "FailureSlice"),
    "FixedScopeQuantileScorer": ("workshop.monotonic_metrics", "FixedScopeQuantileScorer"),
    "FrictionDominanceGuard": ("workshop.scoped_objective", "FrictionDominanceGuard"),
    "FullProgramComposer": ("workshop.program_composer", "FullProgramComposer"),
    "GroupSplitConformalSet": ("workshop.conformal", "GroupSplitConformalSet"),
    "MultiValidListwiseBoostedRanker": ("workshop.listwise_gbdt", "MultiValidListwiseBoostedRanker"),
    "OffPolicyEvaluationReport": ("workshop.off_policy", "OffPolicyEvaluationReport"),
    "PatternClaimer": ("workshop.claim_dag", "PatternClaimer"),
    "PreflightRefusalError": ("workshop.preflight", "PreflightRefusalError"),
    "ReferenceOutcomeDiffScorer": ("workshop.monotonic_metrics", "ReferenceOutcomeDiffScorer"),
    "ReferenceSanityError": ("workshop.monotonic_metrics", "ReferenceSanityError"),
    "RegimePolicy": ("workshop.binary_stage", "RegimePolicy"),
    "ResidualDeltaRanker": ("workshop.residual_ranker", "ResidualDeltaRanker"),
    "ResidualFailureSliceMiner": ("workshop.slice_finder", "ResidualFailureSliceMiner"),
    "RiskAndFrictionUnitSizer": ("workshop.scoped_objective", "RiskAndFrictionUnitSizer"),
    "ScopedChainRanker": ("workshop.scoped_objective", "ScopedChainRanker"),
    "SpecificityClaimPlanner": ("workshop.claim_dag", "SpecificityClaimPlanner"),
    "Step0ReferenceSanityGate": ("workshop.monotonic_metrics", "Step0ReferenceSanityGate"),
    "TopologicalExecutionSorter": ("workshop.claim_dag", "TopologicalExecutionSorter"),
    "TransientObservationGuard": ("workshop.transient_guard", "TransientObservationGuard"),
    "TwinRevisionMemory": ("workshop.twin_memory", "TwinRevisionMemory"),
    "WorkerEnvelopeSpec": ("workshop.coupled_bottleneck", "WorkerEnvelopeSpec"),
    "audit_objective_scope_leakage": ("workshop.scoped_objective", "audit_objective_scope_leakage"),
    "audit_vacuous_pass": ("workshop.apply_repair_ledger", "audit_vacuous_pass"),
    "auto_remediate_records": ("workshop.preflight", "auto_remediate_records"),
    "collapse_equivalent_candidates": ("workshop.preflight", "collapse_equivalent_candidates"),
    "compile_binary_gate_edge": ("workshop.binary_stage", "compile_binary_gate_edge"),
    "compile_gbdt_edge": ("workshop.edge_export", "compile_gbdt_edge"),
    "compile_hist_gbdt_edge": ("workshop.fast_hist_gbdt", "compile_hist_gbdt_edge"),
    "compile_transient_guard_edge": ("workshop.transient_guard", "compile_transient_guard_edge"),
    "decompose_verifier_veto_rate": ("workshop.coupled_bottleneck", "decompose_verifier_veto_rate"),
    "deterministic_group_folds": ("workshop.fast_hist_gbdt", "deterministic_group_folds"),
    "verify_binary_gate_parity": ("workshop.binary_stage", "verify_binary_gate_parity"),
    "verify_gbdt_edge_parity": ("workshop.edge_export", "verify_gbdt_edge_parity"),
    "verify_hist_gbdt_parity": ("workshop.fast_hist_gbdt", "verify_hist_gbdt_parity"),
    "verify_metric_monotonicity": ("workshop.monotonic_metrics", "verify_metric_monotonicity"),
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
