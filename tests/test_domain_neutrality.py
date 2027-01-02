"""Check exported examples for key headers and machine-specific paths."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess


REPO_ROOT = Path(__file__).resolve().parent.parent

_KEY_HEADER = r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
_LOCAL_PATH = r"(?:/(?:Users|home|Volumes)/[^/\s]+/|[A-Za-z]:[\\/]Users[\\/])"
REPO_PATTERN = re.compile(_KEY_HEADER)
STRICT_PATTERN = re.compile(f"{_KEY_HEADER}|{_LOCAL_PATH}", re.IGNORECASE)


def test_public_examples_are_portable():
    assert STRICT_PATTERN.search("/" + "Users/example/file")
    assert STRICT_PATTERN.search("C:" + "/Use" + "rs/example/file")
    assert REPO_PATTERN.search("-----BEGIN " + "PRIVATE KEY-----")
    assert not STRICT_PATTERN.search("examples/demo.json")


_V6_STRICT_FILES = (
    "workshop/information_loss.py",
    "experiments/information_loss.py",
    "tests/test_information_loss.py",
    "workshop/sequence_visibility.py",
    "experiments/sequence_visibility.py",
    "tests/test_sequence_visibility.py",
    "workshop/batch_controls.py",
    "experiments/batch_controls.py",
    "tests/test_batch_controls.py",
    "workshop/shared_plan.py",
    "experiments/shared_plan.py",
    "tests/test_shared_plan.py",
    "workshop/prefix_replay.py",
    "experiments/prefix_replay.py",
    "tests/test_prefix_replay.py",
    "workshop/bounded_repair.py",
    "experiments/bounded_repair.py",
    "tests/test_bounded_repair.py",
    "workshop/role_handoff.py",
    "experiments/role_handoff.py",
    "tests/test_role_handoff.py",
    "workshop/verified_debt.py",
    "experiments/verified_debt.py",
    "tests/test_verified_debt.py",
    "workshop/apply_repair_ledger.py",
    "workshop/evaluator_audit.py",
    "experiments/evaluator_audit.py",
    "tests/test_evaluator_audit.py",
    "workshop/blocker_unlocks.py",
    "experiments/blocker_unlocks.py",
    "skills/next-experiment/scripts/blockers.py",
    "tests/test_blocker_unlocks.py",
    "workshop/intervention_budget.py",
    "experiments/intervention_budget.py",
    "tests/test_intervention_budget.py",
    "workshop/question_budget.py",
    "experiments/question_budget.py",
    "tests/test_question_budget.py",
    "tests/test_next_experiment.py",
    "skills/next-experiment/SKILL.md",
    "skills/next-experiment/references/probes.md",
    "skills/next-experiment/scripts/compare.py",
    "skills/next-experiment/agents/openai.yaml",
    "workshop/monotonic_metrics.py",
    "workshop/claim_dag.py",
    "workshop/coarse_fine_pair.py",
    "workshop/coupled_bottleneck.py",
    "workshop/prize_set_cover.py",
    "workshop/reconciler.py",
    "workshop/suggester.py",
    "workshop/claim_fallback_dag.py",
    "workshop/intake_sanitizer.py",
    "workshop/namespace_join_auditor.py",
    "workshop/handoff_contracts.py",
    "workshop/clean_draft_quarantine.py",
    "workshop/sealed_hash_ledger.py",
    "workshop/habit_tiebreaker.py",
    "workshop/feasibility_agreement_split.py",
    "workshop/rule_interaction_matrix.py",
    "workshop/plan_time_dropout.py",
    "experiments/decision_stability.py",
    "workshop/filter_bounds.py",
    "tests/test_filter_bounds.py",
    "workshop/declarative_reconciler.py",
    "workshop/referential_rebind_verifier.py",
    "workshop/bidirectional_cache_guard.py",
    "workshop/dominance_quotient.py",
    "workshop/holdout_wear_budget.py",
    "workshop/blind_consensus_arbiter.py",
    "tests/test_workshop_v6.py",
    "tests/test_workshop_v6_round5.py",
    "tests/test_workshop_v6_2.py",
    "tests/test_workshop_v8_pipeline.py",
    "tests/test_workshop_v8_governance.py",
    "tests/test_workshop_v9_evaluation.py",
    "tests/test_workshop_v9_reconciliation.py",
    "tests/test_workshop_v10_dominance.py",
    "tests/test_workshop_v10_governance.py",
    "workshop/__main__.py",
    "workshop/ast_xray.py",
    "workshop/pipeline_ceiling.py",
    "workshop/proof_carrying_edge.py",
    "workshop/evaporate.py",
    "workshop/studio_export.py",
    "static/studio.html",
    "static/studio.css",
    "static/studio.js",
    "tests/test_workshop_v12_xray_ceiling.py",
    "tests/test_workshop_v12_compile_evaporate.py",
    "tests/test_workshop_v12_studio_cli.py",
    "workshop/posttrain_xray.py",
    "workshop/lab_ui.py",
    "tests/test_workshop_v13_posttrain_and_lab_ui.py",
    "README.md",
    "workshop/posttrain_foundry.py",
    "docs/LOWER-MODEL-POSTTRAINING-PLAYBOOK.md",
    "skills/posttrain-specialist/SKILL.md",
    "skills/posttrain-specialist/agents/openai.yaml",
    "skills/posttrain-specialist/scripts/foundry_gate.py",
    "tests/test_workshop_v14_posttrain_foundry.py",
    "workshop/native_kernel_foundry.py",
    "workshop/instrument_lab_ui.py",
    "skills/native-c-kernel-foundry/SKILL.md",
    "skills/native-c-kernel-foundry/agents/openai.yaml",
    "skills/native-c-kernel-foundry/scripts/foundry_kernel_gate.py",
    "skills/instrument-lab-ui/SKILL.md",
    "skills/instrument-lab-ui/agents/openai.yaml",
    "skills/instrument-lab-ui/scripts/instrument_ui_gate.py",
    "tests/test_native_kernel_foundry.py",
    "tests/test_instrument_lab_ui.py",
    "tests/test_domain_neutrality.py",
    "workshop/verifier_diversity.py",
    "src/specialist_workshop/__init__.py",
    "src/specialist_workshop/second_check.py",
    "experiments/verifier_lab/__init__.py",
    "experiments/verifier_lab/inspect_second_check.py",
    "experiments/verifier_lab/README.md",
    "tests/test_second_check_evidence.py",
    ".mcp.json",
    "workshop/problem_generalizer.py",
    "workshop/next_step_advisor.py",
    "workshop/mcp_server.py",
    "src/specialist_workshop/advisor.py",
    "skills/ask-workshop/SKILL.md",
    "skills/ask-workshop/agents/openai.yaml",
    "experiments/advisor_lab/__init__.py",
    "experiments/advisor_lab/evaluate_advisor.py",
    "experiments/advisor_lab/README.md",
    "tests/test_lower_model_advisor_and_mcp.py",
    "workshop/lexicographic_gate.py",
    "workshop/conformal.py",
    "workshop/abstain_sink.py",
    "workshop/posttrain_mix.py",
    "workshop/verifier_alignment.py",
    "skills/invariant-cascade-bakeoff/scripts/bakeoff_gate.py",
    "docs/AGENT-ADOPTION.md",
    "tests/test_workshop_v24_gates_abstain_mix_alignment.py",
    "workshop/readiness_preflight.py",
    "workshop/five_way_bakeoff.py",
    "workshop/trace_ledger.py",
    "workshop/integration_gate.py",
    "tests/test_workshop_v25_readiness_bakeoff_ledger_integration.py",
    "workshop/guide.py",
    "workshop/_guide_decisions.py",
    "workshop/dataset_scope.py",
    "workshop/_platform.py",
    "tests/test_v26_guide_and_scope.py",
    "workshop/planted_fault_gate.py",
    "workshop/abstain_taxonomy.py",
    "workshop/menu_vs_free.py",
    "tests/test_v27_verifier_and_abstain_gates.py",
    "workshop/multi_head_diagnostics.py",
    "tests/test_v28_multi_head_and_native_kernel.py",
    "tests/test_v29_conformal_and_action_ranking.py",
)

_TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".txt",
    ".json",
    ".jsonl",
    ".yml",
    ".yaml",
    ".toml",
    ".cfg",
    ".ini",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".h",
    ".c",
    ".sh",
    ".html",
    ".css",
}


def _tracked_files() -> list[Path]:
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        files = [REPO_ROOT / line.strip() for line in proc.stdout.splitlines() if line.strip()]
    else:
        files = [p for p in REPO_ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]

    seen = {p.resolve() for p in files}
    for sub in ("workshop", "src", "tests", "experiments", "skills", "static", "docs"):
        sub_dir = REPO_ROOT / sub
        if sub_dir.is_dir():
            for p in sub_dir.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("._"):
                    rp = p.resolve()
                    if rp not in seen:
                        files.append(p)
                        seen.add(rp)
    return sorted(files, key=lambda p: str(p))


_MAC_HOST_PATH_PATTERN = re.compile(
    r"(?:/(?:Users|Volumes)/[A-Za-z0-9._-]+|C:[\\/]Users[\\/][A-Za-z0-9._-]+)",
    re.IGNORECASE,
)


def test_public_files_and_examples():
    offenses: list[str] = []

    for path in _tracked_files():
        if not path.is_file() or path.name.startswith("._"):
            continue
        if path.suffix.lower() not in _TEXT_SUFFIXES and path.name not in (
            "AGENTS.md",
            "CLAUDE.md",
            "README.md",
            "LICENSE",
        ):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        pat = STRICT_PATTERN if rel in _V6_STRICT_FILES else REPO_PATTERN
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = pat.search(line)
            if m:
                offenses.append(f"{rel}:{lineno}: matched {m.group(0)!r}")
            m_host = _MAC_HOST_PATH_PATTERN.search(line)
            if m_host:
                offenses.append(f"{rel}:{lineno}: host path matched {m_host.group(0)!r}")

    assert not offenses, "Public file check failed:\n" + "\n".join(offenses[:25])


_PROPRIETARY_DOMAIN_PATTERN = re.compile(
    r"\b(?:"
    r"NFL|NextGenStats|quarterback|touchdown|scrimmage|pass_rush|"
    r"DXF|LandXML|SWMM|CAD\s+Preflight|Civil3D|AutoCAD|"
    r"ThetaData|MetaTrader|greeks_all|vanna|charm|option_chain"
    r")\b",
    re.IGNORECASE,
)


def test_zero_proprietary_domain_leakage_across_tracked_files():
    offenses: list[str] = []
    for path in _tracked_files():
        if not path.is_file() or path.name.startswith("._"):
            continue
        if path.name == "test_domain_neutrality.py":
            continue
        if path.suffix.lower() not in _TEXT_SUFFIXES and path.name not in (
            "AGENTS.md",
            "CLAUDE.md",
            "README.md",
            "LICENSE",
        ):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = _PROPRIETARY_DOMAIN_PATTERN.search(line)
            if m:
                offenses.append(f"{rel}:{lineno}: proprietary domain token {m.group(0)!r}")

    assert not offenses, "Proprietary domain leakage detected:\n" + "\n".join(offenses[:25])


def test_zero_disallowed_model_tokens_across_tracked_files():
    from workshop.posttrain_foundry import DEFAULT_OPEN_BASE_MODEL, find_disallowed_model_tokens

    assert DEFAULT_OPEN_BASE_MODEL == "ibm-granite/granite-4.2-3b"
    assert find_disallowed_model_tokens(DEFAULT_OPEN_BASE_MODEL) == ()

    offenses: list[str] = []
    for path in _tracked_files():
        if not path.is_file() or path.name.startswith("._"):
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        path_hits = find_disallowed_model_tokens(rel)
        if path_hits:
            offenses.append(f"{rel}:path: disallowed model token(s) {path_hits!r}")
        if path.suffix.lower() not in _TEXT_SUFFIXES and path.name not in (
            "AGENTS.md",
            "CLAUDE.md",
            "README.md",
            "LICENSE",
        ):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            hits = find_disallowed_model_tokens(line)
            if hits:
                offenses.append(f"{rel}:{lineno}: disallowed model token(s) {hits!r}")

    assert not offenses, "Disallowed model family token(s) found:\n" + "\n".join(offenses[:25])
