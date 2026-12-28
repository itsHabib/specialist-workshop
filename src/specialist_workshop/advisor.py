"""Public ``specialist_workshop.advisor`` facade over Workshop's lower-model advisor & MCP server."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from workshop.mcp_server import (
    ALL_MCP_TOOL_NAMES,
    MCP_PROTOCOL_DEFAULT,
    MCP_TOOLS_SPEC,
    TOOL_CHECK_SECOND_VERIFIER,
    TOOL_COMPILE_EDGE_BUNDLE,
    TOOL_DIAGNOSE_NEXT_STEP,
    TOOL_GENERALIZE_PROBLEM,
    TOOL_RATCHET_COMPARE,
    WorkshopMCPServer,
    run_mcp_self_test,
    serve_stdio,
)
from workshop.next_step_advisor import (
    AdvisorPrescription,
    BlockedTrap,
    MAX_PRESCRIPTION_TOKENS,
    NextStepAction,
    RATCHET_SCHEMA,
    RatchetComparisonReport,
    check_second_verifier,
    compile_advisor_edge_bundle,
    couple_keyed_draws,
    estimate_prescription_tokens,
    prescribe_next_step,
    ratchet_compare,
    ratchet_evaluate,
)
from workshop.problem_generalizer import (
    ALL_DECISION_ARCHETYPES,
    ARCHETYPE_ASYMMETRIC_BINARY_DECISION,
    ARCHETYPE_CORRELATED_VERIFIER_CASCADE,
    ARCHETYPE_DELAYED_OBSERVATION_FORECAST,
    ARCHETYPE_K_ROLLOUT_POSTTRAINING,
    ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT,
    ARCHETYPE_REGIME_SHIFT_RETENTION,
    ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL,
    GeneralizedProblemReport,
    GroupLeakageRiskReport,
    InferredSchemaMapping,
    build_demo_problem_intake,
    generalize_problem,
)

__all__ = [
    "ALL_DECISION_ARCHETYPES",
    "ALL_MCP_TOOL_NAMES",
    "ARCHETYPE_ASYMMETRIC_BINARY_DECISION",
    "ARCHETYPE_CORRELATED_VERIFIER_CASCADE",
    "ARCHETYPE_DELAYED_OBSERVATION_FORECAST",
    "ARCHETYPE_K_ROLLOUT_POSTTRAINING",
    "ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT",
    "ARCHETYPE_REGIME_SHIFT_RETENTION",
    "ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL",
    "AdvisorPrescription",
    "BlockedTrap",
    "GeneralizedProblemReport",
    "GroupLeakageRiskReport",
    "InferredSchemaMapping",
    "MAX_PRESCRIPTION_TOKENS",
    "MCP_PROTOCOL_DEFAULT",
    "MCP_TOOLS_SPEC",
    "NextStepAction",
    "RATCHET_SCHEMA",
    "RatchetComparisonReport",
    "TOOL_CHECK_SECOND_VERIFIER",
    "TOOL_COMPILE_EDGE_BUNDLE",
    "TOOL_DIAGNOSE_NEXT_STEP",
    "TOOL_GENERALIZE_PROBLEM",
    "TOOL_RATCHET_COMPARE",
    "WorkshopMCPServer",
    "build_demo_problem_intake",
    "check_second_verifier",
    "compile_advisor_edge_bundle",
    "couple_keyed_draws",
    "estimate_prescription_tokens",
    "generalize_problem",
    "prescribe_next_step",
    "ratchet_compare",
    "ratchet_evaluate",
    "run_mcp_self_test",
    "serve_stdio",
]
