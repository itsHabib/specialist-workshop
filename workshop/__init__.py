"""A local laboratory for teaching narrow language-model and specialist decision skills."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AbstentionAuditReport": ("workshop.reachable_regret", "AbstentionAuditReport"),
    "AbstentionTraceRow": ("workshop.reachable_regret", "AbstentionTraceRow"),
    "AsymmetricBinaryGateCascade": ("workshop.binary_stage", "AsymmetricBinaryGateCascade"),
    "CandidateCard": ("workshop.pairwise_coldstart", "CandidateCard"),
    "CandidateFootprintSpec": ("workshop.reachable_regret", "CandidateFootprintSpec"),
    "CandidatePoolConfig": ("workshop.set_cover_search", "CandidatePoolConfig"),
    "CandidateProfile": ("workshop.scoped_objective", "CandidateProfile"),
    "CandidateRelativePatchProjector": ("workshop.reachable_regret", "CandidateRelativePatchProjector"),
    "CascadePreflightAuditor": ("workshop.preflight", "CascadePreflightAuditor"),
    "ClaimedSubgraph": ("workshop.claim_dag", "ClaimedSubgraph"),
    "CoWExecutionState": ("workshop.set_cover_search", "CoWExecutionState"),
    "CoarseFinePairSizer": ("workshop.coarse_fine_pair", "CoarseFinePairSizer"),
    "CohesiveSetCoverPlanner": ("workshop.set_cover_search", "CohesiveSetCoverPlanner"),
    "ColdStartBakeoffReport": ("workshop.pairwise_coldstart", "ColdStartBakeoffReport"),
    "ColumnMajorHistGBDT": ("workshop.fast_hist_gbdt", "ColumnMajorHistGBDT"),
    "CommitteeDisagreementGate": ("workshop.preflight", "CommitteeDisagreementGate"),
    "CompiledInterviewBundle": ("workshop.pairwise_coldstart", "CompiledInterviewBundle"),
    "ConformalPredictionResult": ("workshop.conformal", "ConformalPredictionResult"),
    "CopyOnWriteBeamSearch": ("workshop.set_cover_search", "CopyOnWriteBeamSearch"),
    "CorroboratedAbortPolicy": ("workshop.transient_guard", "CorroboratedAbortPolicy"),
    "CoupledBottleneckPropagator": ("workshop.coupled_bottleneck", "CoupledBottleneckPropagator"),
    "CoupledRepairValidator": ("workshop.apply_repair_ledger", "CoupledRepairValidator"),
    "CoupledSingleVsSplitSelector": ("workshop.coupled_bottleneck", "CoupledSingleVsSplitSelector"),
    "DependencyCycleError": ("workshop.claim_dag", "DependencyCycleError"),
    "DoseAnchorOffset": ("workshop.pairwise_coldstart", "DoseAnchorOffset"),
    "DoublyRobustCascadeEvaluator": ("workshop.off_policy", "DoublyRobustCascadeEvaluator"),
    "EmpiricalCategoryWinRateTable": ("workshop.pairwise_coldstart", "EmpiricalCategoryWinRateTable"),
    "ExceedanceBudgetScorer": ("workshop.monotonic_metrics", "ExceedanceBudgetScorer"),
    "ExecutionFidelityClassifier": ("workshop.apply_repair_ledger", "ExecutionFidelityClassifier"),
    "ExecutionUnitSpec": ("workshop.coarse_fine_pair", "ExecutionUnitSpec"),
    "FailureSlice": ("workshop.slice_finder", "FailureSlice"),
    "FeasibilityGatedSuggester": ("workshop.suggester", "FeasibilityGatedSuggester"),
    "FixedScopeQuantileScorer": ("workshop.monotonic_metrics", "FixedScopeQuantileScorer"),
    "FrictionDominanceGuard": ("workshop.scoped_objective", "FrictionDominanceGuard"),
    "FullProgramComposer": ("workshop.program_composer", "FullProgramComposer"),
    "GroupSplitConformalSet": ("workshop.conformal", "GroupSplitConformalSet"),
    "InterviewEvent": ("workshop.pairwise_coldstart", "InterviewEvent"),
    "InterviewPair": ("workshop.pairwise_coldstart", "InterviewPair"),
    "MicroTag": ("workshop.pairwise_coldstart", "MicroTag"),
    "MonotoneAbstentionGuard": ("workshop.reachable_regret", "MonotoneAbstentionGuard"),
    "MultiValidListwiseBoostedRanker": ("workshop.listwise_gbdt", "MultiValidListwiseBoostedRanker"),
    "OffPolicyEvaluationReport": ("workshop.off_policy", "OffPolicyEvaluationReport"),
    "PairwiseColdStartEngine": ("workshop.pairwise_coldstart", "PairwiseColdStartEngine"),
    "PatternClaimer": ("workshop.claim_dag", "PatternClaimer"),
    "PreflightRefusalError": ("workshop.preflight", "PreflightRefusalError"),
    "PrimitiveThroughputOption": ("workshop.reachable_regret", "PrimitiveThroughputOption"),
    "PrizeCollectingSetCoverPlanner": ("workshop.prize_set_cover", "PrizeCollectingSetCoverPlanner"),
    "ProjectedCandidatePatch": ("workshop.reachable_regret", "ProjectedCandidatePatch"),
    "ReachableHorizonRegretScorer": ("workshop.reachable_regret", "ReachableHorizonRegretScorer"),
    "ReachableRegretResult": ("workshop.reachable_regret", "ReachableRegretResult"),
    "ReferenceOutcomeDiffScorer": ("workshop.monotonic_metrics", "ReferenceOutcomeDiffScorer"),
    "ReferenceSanityError": ("workshop.monotonic_metrics", "ReferenceSanityError"),
    "RegimePolicy": ("workshop.binary_stage", "RegimePolicy"),
    "RegularizedColdStartRanker": ("workshop.pairwise_coldstart", "RegularizedColdStartRanker"),
    "ResidualDeltaRanker": ("workshop.residual_ranker", "ResidualDeltaRanker"),
    "ResidualFailureSliceMiner": ("workshop.slice_finder", "ResidualFailureSliceMiner"),
    "RiskAndFrictionUnitSizer": ("workshop.scoped_objective", "RiskAndFrictionUnitSizer"),
    "ScopedChainRanker": ("workshop.scoped_objective", "ScopedChainRanker"),
    "ShrinkVsSplitBottleneckSelector": ("workshop.reachable_regret", "ShrinkVsSplitBottleneckSelector"),
    "ShrinkVsSplitDecision": ("workshop.reachable_regret", "ShrinkVsSplitDecision"),
    "SpecificityClaimPlanner": ("workshop.claim_dag", "SpecificityClaimPlanner"),
    "StateReconciler": ("workshop.reconciler", "StateReconciler"),
    "Step0ReferenceSanityGate": ("workshop.monotonic_metrics", "Step0ReferenceSanityGate"),
    "TieredPoolConfig": ("workshop.prize_set_cover", "TieredPoolConfig"),
    "TopologicalExecutionSorter": ("workshop.claim_dag", "TopologicalExecutionSorter"),
    "TransientObservationGuard": ("workshop.transient_guard", "TransientObservationGuard"),
    "TwinRevisionMemory": ("workshop.twin_memory", "TwinRevisionMemory"),
    "UnitResidualObservation": ("workshop.reachable_regret", "UnitResidualObservation"),
    "VetoAuditDecision": ("workshop.pairwise_coldstart", "VetoAuditDecision"),
    "WorkerEnvelopeSpec": ("workshop.coupled_bottleneck", "WorkerEnvelopeSpec"),
    "audit_caller_candidate_parity": ("workshop.suggester", "audit_caller_candidate_parity"),
    "audit_catalog_bounds": ("workshop.suggester", "audit_catalog_bounds"),
    "audit_objective_scope_leakage": ("workshop.scoped_objective", "audit_objective_scope_leakage"),
    "audit_vacuous_pass": ("workshop.apply_repair_ledger", "audit_vacuous_pass"),
    "auto_remediate_records": ("workshop.preflight", "auto_remediate_records"),
    "check_cluster_concentration": ("workshop.suggester", "check_cluster_concentration"),
    "collapse_equivalent_candidates": ("workshop.preflight", "collapse_equivalent_candidates"),
    "compile_binary_gate_edge": ("workshop.binary_stage", "compile_binary_gate_edge"),
    "compile_gbdt_edge": ("workshop.edge_export", "compile_gbdt_edge"),
    "compile_hist_gbdt_edge": ("workshop.fast_hist_gbdt", "compile_hist_gbdt_edge"),
    "compile_interview_to_counterfactuals": ("workshop.pairwise_coldstart", "compile_interview_to_counterfactuals"),
    "compile_transient_guard_edge": ("workshop.transient_guard", "compile_transient_guard_edge"),
    "compute_twin_invariance": ("workshop.pairwise_coldstart", "compute_twin_invariance"),
    "conjunctive_unit_coverage": ("workshop.suggester", "conjunctive_unit_coverage"),
    "decompose_verifier_veto_rate": ("workshop.coupled_bottleneck", "decompose_verifier_veto_rate"),
    "default_readback_gate": ("workshop.reconciler", "default_readback_gate"),
    "deterministic_group_folds": ("workshop.fast_hist_gbdt", "deterministic_group_folds"),
    "evaluate_coldstart_bakeoff": ("workshop.pairwise_coldstart", "evaluate_coldstart_bakeoff"),
    "split_derived_vs_chosen_fields": ("workshop.suggester", "split_derived_vs_chosen_fields"),
    "verify_binary_gate_parity": ("workshop.binary_stage", "verify_binary_gate_parity"),
    "verify_gbdt_edge_parity": ("workshop.edge_export", "verify_gbdt_edge_parity"),
    "verify_hist_gbdt_parity": ("workshop.fast_hist_gbdt", "verify_hist_gbdt_parity"),
    "verify_metric_monotonicity": ("workshop.monotonic_metrics", "verify_metric_monotonicity"),
    "verify_readback_gate_with_mutants": ("workshop.reconciler", "verify_readback_gate_with_mutants"),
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
