"""Automated repository-wide domain-neutrality boundary check."""

from __future__ import annotations

import base64
from pathlib import Path
import re
import subprocess


REPO_ROOT = Path(__file__).resolve().parent.parent

# Encoded unambiguous physical/domain-specific vocabulary forbidden anywhere in the repo.
_REPO_WIDE_ENCODED_WORDS = (
    "dm94ZWw=",
    "dm94ZWxz",
    "bWFjaGluaW5n",
    "Y2Fk",
    "bWFudWZhY3R1cmluZw==",
    "cG9ja2V0",
    "cG9ja2V0cw==",
    "bWlsbGluZw==",
    "d29ya3BpZWNl",
    "c3BpbmRsZQ==",
    "ZW5kbWlsbA==",
    "YmFsbG5vc2U=",
    "dG9vbHBhdGg=",
    "M2Q=",
    "Y25j",
    "Z2NvZGU=",
    "bGF0aGU=",
    "ZHJpbGxpbmc=",
    "cm91Z2hpbmc=",
    "YmlsbGV0",
    "Y2h1Y2s=",
    "Y2xhbXBpbmc=",
    "Y29sbGV0",
    "Y2hhbWZlcg==",
    "ZmlsbGV0",
    "c3RlcG92ZXI=",
    "c3RlcGRvd24=",
    "ZmVlZHJhdGU=",
    "cGx1bmdl",
)

# Additional stricter vocabulary forbidden in all Workshop 6.0 modules and tests.
_V6_EXTRA_ENCODED_WORDS = (
    "Zml4dHVyZQ==",
    "Zml4dHVyZXM=",
    "c3VyZmFjZQ==",
    "c3VyZmFjZXM=",
    "d2FsbA==",
    "d2FsbHM=",
    "Zmxvb3I=",
    "Zmxvb3Jz",
    "dG9vbA==",
    "dG9vbHM=",
    "Y3V0",
    "Y3V0cw==",
    "Z2VvbWV0cmlj",
    "Z2VvbWV0cnk=",
    "c3BhdGlhbA==",
)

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
    "tests/test_domain_neutrality.py",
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


def _compile_word_regex(encoded_tokens: tuple[str, ...]) -> re.Pattern[str]:
    words = [base64.b64decode(tok).decode("ascii") for tok in encoded_tokens]
    joined = "|".join(re.escape(w) for w in words)
    return re.compile(rf"\b(?:{joined})\b", re.IGNORECASE)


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
    for sub in ("workshop", "tests", "experiments", "skills", "static"):
        sub_dir = REPO_ROOT / sub
        if sub_dir.is_dir():
            for p in sub_dir.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("._"):
                    rp = p.resolve()
                    if rp not in seen:
                        files.append(p)
                        seen.add(rp)
    return sorted(files, key=lambda p: str(p))


def test_repo_contains_zero_forbidden_domain_vocabulary():
    repo_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS)
    v6_pattern = _compile_word_regex(_REPO_WIDE_ENCODED_WORDS + _V6_EXTRA_ENCODED_WORDS)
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
        pat = v6_pattern if rel in _V6_STRICT_FILES else repo_pattern
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = pat.search(line)
            if m:
                offenses.append(f"{rel}:{lineno}: matched {m.group(0)!r}")

    assert not offenses, "Domain-neutrality boundary violated:\n" + "\n".join(offenses[:25])
