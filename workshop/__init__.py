"""A local laboratory for teaching narrow language-model and specialist decision skills."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CandidatePoolConfig": ("workshop.set_cover_search", "CandidatePoolConfig"),
    "CascadePreflightAuditor": ("workshop.preflight", "CascadePreflightAuditor"),
    "CoWExecutionState": ("workshop.set_cover_search", "CoWExecutionState"),
    "CohesiveSetCoverPlanner": ("workshop.set_cover_search", "CohesiveSetCoverPlanner"),
    "CommitteeDisagreementGate": ("workshop.preflight", "CommitteeDisagreementGate"),
    "ConformalPredictionResult": ("workshop.conformal", "ConformalPredictionResult"),
    "CopyOnWriteBeamSearch": ("workshop.set_cover_search", "CopyOnWriteBeamSearch"),
    "DoublyRobustCascadeEvaluator": ("workshop.off_policy", "DoublyRobustCascadeEvaluator"),
    "FailureSlice": ("workshop.slice_finder", "FailureSlice"),
    "FullProgramComposer": ("workshop.program_composer", "FullProgramComposer"),
    "GroupSplitConformalSet": ("workshop.conformal", "GroupSplitConformalSet"),
    "MultiValidListwiseBoostedRanker": ("workshop.listwise_gbdt", "MultiValidListwiseBoostedRanker"),
    "OffPolicyEvaluationReport": ("workshop.off_policy", "OffPolicyEvaluationReport"),
    "PreflightRefusalError": ("workshop.preflight", "PreflightRefusalError"),
    "ResidualDeltaRanker": ("workshop.residual_ranker", "ResidualDeltaRanker"),
    "ResidualFailureSliceMiner": ("workshop.slice_finder", "ResidualFailureSliceMiner"),
    "TwinRevisionMemory": ("workshop.twin_memory", "TwinRevisionMemory"),
    "auto_remediate_records": ("workshop.preflight", "auto_remediate_records"),
    "collapse_equivalent_candidates": ("workshop.preflight", "collapse_equivalent_candidates"),
    "compile_gbdt_edge": ("workshop.edge_export", "compile_gbdt_edge"),
    "verify_gbdt_edge_parity": ("workshop.edge_export", "verify_gbdt_edge_parity"),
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
