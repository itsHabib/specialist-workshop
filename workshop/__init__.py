"""A local laboratory for teaching narrow language-model skills."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CascadePreflightAuditor": ("workshop.preflight", "CascadePreflightAuditor"),
    "CommitteeDisagreementGate": ("workshop.preflight", "CommitteeDisagreementGate"),
    "FullProgramComposer": ("workshop.program_composer", "FullProgramComposer"),
    "PreflightRefusalError": ("workshop.preflight", "PreflightRefusalError"),
    "ResidualDeltaRanker": ("workshop.residual_ranker", "ResidualDeltaRanker"),
    "TwinRevisionMemory": ("workshop.twin_memory", "TwinRevisionMemory"),
    "auto_remediate_records": ("workshop.preflight", "auto_remediate_records"),
    "collapse_equivalent_candidates": ("workshop.preflight", "collapse_equivalent_candidates"),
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
