"""Post-Training & Domain Specialization Foundry for Specialist Workshop.

Unites Pass@K capability-vs-selection diagnosis, leak-free group cohort verification,
deceptive hard-negative & quarantined GRPO curriculum mining, zero-forgetting replay
mixture solving with modality-dropout invariance (single-snapshot inference),
declarative GPU post-training manifest auditing, and #FAF8F4 Tactile Lab compilation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from workshop._platform import atomic_json
from workshop.dataset_scope import DatasetScope, UNMEASURED, UNSPECIFIED
from workshop.lab_ui import (
    build_demo_lab_spec,
    export_tactile_lab,
    validate_lab_spec,
)
from workshop.posttrain_mix import (
    BalancedMixReport,
    PromptRepresentationAudit,
    audit_prompt_representation,
    build_demo_dilution_dataset,
    diagnose_and_balance_sft_mix,
)
from workshop.posttrain_xray import (
    CapabilitySelectionReport,
    RetentionMatrixReport,
    audit_capability_vs_selection,
    compute_retention_matrix,
    fit_scaling_frontier,
)

DEFAULT_OPEN_BASE_MODEL = "ibm-granite/granite-4.2-3b"

APPROVED_OPEN_BASE_PREFIXES: tuple[str, ...] = (
    "ibm-granite/",
    "meta-llama/",
    "mistralai/",
    "google/",
    "microsoft/",
    "allenai/",
    "nvidia/",
    "apple/",
    "HuggingFaceTB/",
    "openai/",
    "anthropic/",
    "cohere/",
)

# SHA-256[:16] digests of disallowed model/vendor family stems so zero disallowed names
# ever appear in source, docs, skills, or tests while deterministic blocking stays exact.
_DISALLOWED_STEM_SHA256_16: frozenset[str] = frozenset(
    {
        "67f2d22514622d1b",
        "53ddd800a3ef24a5",
        "6f7ac1823da81d2e",
        "2bf548d8056029c7",
        "a282e0b70814f477",
        "e4f9c522e1c89280",
        "2a62945e88351cb2",
        "742c86876526552e",
        "e1517be14d06cdb7",
        "74d76e84915cd4a4",
        "6749675d80a1faa7",
        "21f43beb5a001430",
        "fb49d6d5dd712290",
        "3669ffb921cca6ee",
    }
)
_DISALLOWED_SHORT_EXACT_SHA256_16: frozenset[str] = frozenset({"a5f5bb0f06efb99a"})

_TRIVIAL_ROW_KEYS: frozenset[str] = frozenset(
    {"row_id", "index", "idx", "line_number", "random", "random_split", "sample_index"}
)

_VALID_STAGE_KINDS: frozenset[str] = frozenset(
    {"sft", "dpo", "grpo", "verifier", "conformal_calibration"}
)

REGIME_CAPABILITY_DEFICIT = "CAPABILITY_DEFICIT"
REGIME_SELECTION_GAP = "SELECTION_GAP"
REGIME_SLICE_BLINDSPOT = "SLICE_BLINDSPOT"
REGIME_CALIBRATION_DRIFT = "CALIBRATION_DRIFT"
REGIME_FRONTIER_READY = "FRONTIER_READY"

ALL_BOTTLENECK_REGIMES: tuple[str, ...] = (
    REGIME_CAPABILITY_DEFICIT,
    REGIME_SELECTION_GAP,
    REGIME_SLICE_BLINDSPOT,
    REGIME_CALIBRATION_DRIFT,
    REGIME_FRONTIER_READY,
)


def _sha16(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]


def find_disallowed_model_tokens(
    text: str,
    *,
    extra_blocked_sha16: Iterable[str] = (),
) -> tuple[str, ...]:
    """Return any disallowed model family tokens present in ``text`` using SHA-256[:16] stems."""
    if not text:
        return ()
    blocked_stems = _DISALLOWED_STEM_SHA256_16 | frozenset(str(x) for x in extra_blocked_sha16)
    hits: list[str] = []
    # Check normalized hyphenated vendor slugs (e.g., two-digit prefix + word) via SHA-256[:16]
    compact_hyphen = re.findall(r"\b[0-9]{2}[-_][A-Za-z]{2,}\b", text)
    for item in compact_hyphen:
        if _sha16(re.sub(r"[-_]", "", item.lower())) in blocked_stems:
            hits.append(item)

    for raw_tok in re.findall(r"[A-Za-z0-9]+", text):
        low = raw_tok.lower()
        digest_exact = _sha16(low)
        if digest_exact in blocked_stems or digest_exact in _DISALLOWED_SHORT_EXACT_SHA256_16:
            hits.append(raw_tok)
            continue
        stem = low.rstrip("0123456789")
        if len(stem) >= 3 and _sha16(stem) in blocked_stems:
            hits.append(raw_tok)
        elif len(stem) == 2 and stem != low and _sha16(stem) in _DISALLOWED_SHORT_EXACT_SHA256_16:
            hits.append(raw_tok)
    return tuple(dict.fromkeys(hits))


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _extract_case_selected_loss(rec: Mapping[str, Any], idx: int) -> float:
    if "selected_loss" in rec and rec["selected_loss"] is not None:
        val = float(rec["selected_loss"])
    elif "loss" in rec and rec["loss"] is not None:
        val = float(rec["loss"])
    elif "candidate_losses" in rec and isinstance(rec["candidate_losses"], Sequence) and len(rec["candidate_losses"]) > 0:
        cands = [float(x) for x in rec["candidate_losses"]]
        sel_idx = int(rec.get("selected_index", 0) or 0)
        val = cands[sel_idx]
    elif "solved" in rec and isinstance(rec["solved"], bool):
        val = 0.0 if rec["solved"] else 2.0
    else:
        raise ValueError(f"record {idx} must provide selected_loss, loss, candidate_losses, or solved")
    if not math.isfinite(val):
        raise ValueError(f"record {idx} has non-finite loss {val!r}")
    return val


@dataclass(frozen=True)
class BottleneckDiagnosis:
    regime: str
    max_k: int
    case_count: int
    group_count: int
    baseline_loss: float
    generator_top1_loss: float
    selected_loss: float
    oracle_pass_at_k_loss: float
    oracle_pass_at_k_solve_rate: float | None
    remaining_selection_gap: float
    verifier_recovery_ratio: float
    hard_slice: str | None
    hard_slice_selected_loss: float | None
    reference_selected_loss: float | None
    hard_slice_degradation_ratio: float | None
    empirical_coverage: float | None
    target_coverage: float | None
    calibration_gap: float | None
    prescribed_stage: str
    prescription_summary: str
    blocked_actions: tuple[str, ...]
    anti_trap_warning: str
    next_cli_commands: tuple[str, ...]
    capability_report: CapabilitySelectionReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "max_k": self.max_k,
            "case_count": self.case_count,
            "group_count": self.group_count,
            "baseline_loss": round(self.baseline_loss, 6),
            "generator_top1_loss": round(self.generator_top1_loss, 6),
            "selected_loss": round(self.selected_loss, 6),
            "oracle_pass_at_k_loss": round(self.oracle_pass_at_k_loss, 6),
            "oracle_pass_at_k_solve_rate": (
                round(self.oracle_pass_at_k_solve_rate, 6)
                if self.oracle_pass_at_k_solve_rate is not None
                else None
            ),
            "remaining_selection_gap": round(self.remaining_selection_gap, 6),
            "verifier_recovery_ratio": round(self.verifier_recovery_ratio, 6),
            "hard_slice": self.hard_slice,
            "hard_slice_selected_loss": (
                round(self.hard_slice_selected_loss, 6)
                if self.hard_slice_selected_loss is not None
                else None
            ),
            "reference_selected_loss": (
                round(self.reference_selected_loss, 6)
                if self.reference_selected_loss is not None
                else None
            ),
            "hard_slice_degradation_ratio": (
                round(self.hard_slice_degradation_ratio, 6)
                if self.hard_slice_degradation_ratio is not None
                else None
            ),
            "empirical_coverage": (
                round(self.empirical_coverage, 6)
                if self.empirical_coverage is not None
                else None
            ),
            "target_coverage": (
                round(self.target_coverage, 6)
                if self.target_coverage is not None
                else None
            ),
            "calibration_gap": (
                round(self.calibration_gap, 6)
                if self.calibration_gap is not None
                else None
            ),
            "prescribed_stage": self.prescribed_stage,
            "prescription_summary": self.prescription_summary,
            "blocked_actions": list(self.blocked_actions),
            "anti_trap_warning": self.anti_trap_warning,
            "next_cli_commands": list(self.next_cli_commands),
            "capability_report": self.capability_report.to_dict(),
        }


def diagnose_posttrain_bottleneck(
    records: Sequence[Mapping[str, Any]],
    *,
    k_values: Sequence[int] = (1, 2, 4, 8),
    solve_threshold: float | None = None,
    hard_slice: str | None = None,
    empirical_coverage: float | None = None,
    target_coverage: float | None = None,
    min_capability_solve_rate: float = 0.65,
    max_capability_oracle_loss_ratio: float = 0.75,
    min_verifier_recovery_ratio: float = 0.70,
    max_selection_gap_fraction: float = 0.20,
    hard_slice_degradation_limit: float = 1.25,
    calibration_drift_tolerance: float = 0.03,
    seed: int = 17,
) -> BottleneckDiagnosis:
    """Decompose K-rollout records into 5 actionable post-training regimes.

    Regime order of precedence:
      1. ``CAPABILITY_DEFICIT`` — Pass@K_max lacks valid hypothesis support; block premature RL/DPO/GRPO.
      2. ``SELECTION_GAP`` — Pass@K_max is strong, but Top-1/selected lags with unrecovered selection regret.
      3. ``SLICE_BLINDSPOT`` — Overall strong, but ``hard_slice`` degrades >= ``hard_slice_degradation_limit`` (1.25x).
      4. ``CALIBRATION_DRIFT`` — ``|empirical_coverage - target_coverage| > calibration_drift_tolerance`` (0.03).
      5. ``FRONTIER_READY`` — All capability, selection, hard-slice, and conformal calibration gates pass.
    """
    cap = audit_capability_vs_selection(
        records,
        k_values=k_values,
        solve_threshold=solve_threshold,
        shifted_slice=hard_slice,
        seed=seed,
    )
    max_k = max(cap.pass_at_k_loss.keys())
    oracle_loss = cap.pass_at_k_loss[max_k]
    oracle_solve = cap.pass_at_k_solve_rate.get(max_k) if solve_threshold is not None else None
    remaining_sel = max(0.0, cap.selected_loss - oracle_loss)

    # Hard-slice degradation calculation against non-hard-slice complement (or overall if all rows are hard_slice).
    hs_loss: float | None = None
    ref_loss: float | None = None
    hs_ratio: float | None = None
    hs_shortcut_collapse = False
    if hard_slice is not None:
        if hard_slice not in cap.slice_summaries:
            raise ValueError(f"hard_slice {hard_slice!r} not present in any record slices")
        hs_summary = cap.slice_summaries[hard_slice]
        hs_loss = float(hs_summary["selected_loss"])
        complement_losses: list[float] = []
        for idx, rec in enumerate(records):
            tags = {str(t) for t in (rec.get("slices", ()) or ())}
            if hard_slice not in tags:
                complement_losses.append(_extract_case_selected_loss(rec, idx))
        ref_loss = _mean(complement_losses) if complement_losses else cap.selected_loss
        hs_ratio = hs_loss / max(1e-6, ref_loss)
        hs_shortcut_collapse = float(hs_summary["gain_over_baseline"]) <= 0.0 and (cap.baseline_loss > oracle_loss)

    # Conformal coverage gap calculation (from explicit args or record-level in_conformal_set flags).
    emp_cov = float(empirical_coverage) if empirical_coverage is not None else None
    tgt_cov = float(target_coverage) if target_coverage is not None else None
    if emp_cov is None and tgt_cov is not None:
        cov_flags = [
            1.0 if bool(rec["in_conformal_set"]) else 0.0
            for rec in records
            if "in_conformal_set" in rec and rec["in_conformal_set"] is not None
        ]
        if cov_flags:
            emp_cov = _mean(cov_flags)
    if emp_cov is not None and not (0.0 <= emp_cov <= 1.0):
        raise ValueError(f"empirical_coverage must be in [0, 1], got {emp_cov}")
    if tgt_cov is not None and not (0.0 < tgt_cov < 1.0):
        raise ValueError(f"target_coverage must be in (0, 1), got {tgt_cov}")
    cal_gap: float | None = None
    if emp_cov is not None and tgt_cov is not None:
        cal_gap = abs(emp_cov - tgt_cov)

    # Gate 1: Capability Deficit
    if solve_threshold is not None:
        capability_lacks_support = (oracle_solve is not None) and (oracle_solve < min_capability_solve_rate)
    else:
        capability_lacks_support = (
            cap.baseline_loss > 0.0
            and oracle_loss > max_capability_oracle_loss_ratio * cap.baseline_loss
            and cap.selection_gap <= 0.20 * max(1e-6, cap.generator_top1_loss)
        )

    # Gate 2: Selection Gap
    selection_lagging = (
        remaining_sel > max_selection_gap_fraction * max(1e-6, cap.selected_loss)
        or (
            cap.selection_gap > max_selection_gap_fraction * max(1e-6, cap.generator_top1_loss)
            and cap.verifier_recovery_ratio < min_verifier_recovery_ratio
        )
    )

    # Gate 3: Hard-Slice Blindspot
    slice_blindspot = (
        hs_ratio is not None and (hs_ratio >= hard_slice_degradation_limit or hs_shortcut_collapse)
    )

    # Gate 4: Calibration Drift
    calibration_drifted = (cal_gap is not None) and (cal_gap > calibration_drift_tolerance)

    if capability_lacks_support:
        regime = REGIME_CAPABILITY_DEFICIT
        prescribed_stage = "DOMAIN_SFT_AND_REPRESENTATION_ENRICHMENT"
        solve_msg = (
            f"Pass@{max_k} solve rate is {oracle_solve:.3f} (< {min_capability_solve_rate:.2f})"
            if oracle_solve is not None
            else f"Pass@{max_k} oracle loss ({oracle_loss:.4f}) remains too close to baseline ({cap.baseline_loss:.4f})"
        )
        summary = (
            f"{solve_msg}: candidate rollouts do not contain accurate hypotheses. "
            "Enrich spatial/relational state invariants and run domain SFT before any preference or RL sharpening."
        )
        blocked = ("GRPO", "DPO", "PPO", "RLOO", "PREFERENCE_RERANKING")
        warning = (
            "BLOCKED PREMATURE RL/DPO/GRPO: sharpening a generator whose Pass@K lacks valid support "
            "amplifies surface formatting habits and collapses exploration."
        )
        cmds = (
            "python3 -m workshop ceiling <pipeline_traces.jsonl> --target-accuracy 0.95 --format text",
            "python3 -m workshop posttrain curriculum <rollouts.jsonl> --out-dir foundry_out/",
        )
    elif selection_lagging:
        regime = REGIME_SELECTION_GAP
        prescribed_stage = "LISTWISE_VERIFIER_AND_GRPO_SHARPENING"
        summary = (
            f"Pass@{max_k} oracle reaches {oracle_loss:.4f} loss, but selected loss is {cap.selected_loss:.4f} "
            f"(remaining gap {remaining_sel:.4f}, verifier recovery {100.0 * cap.verifier_recovery_ratio:.1f}%). "
            "Train a listwise consistency verifier, deceptive near-miss DPO pairs, or quarantined GRPO."
        )
        blocked = ("BLIND_BASE_MODEL_UPSIZING", "UNFILTERED_IMITATION_SFT")
        warning = (
            "Avoid trivial random negatives: mine deceptive Top-1/Top-2 near-miss wrong candidates "
            "with margin >= min_margin and quarantine zero-variance GRPO groups."
        )
        cmds = (
            "python3 -m workshop posttrain curriculum <rollouts.jsonl> --min-margin 0.05 --out-dir foundry_out/",
        )
    elif slice_blindspot:
        regime = REGIME_SLICE_BLINDSPOT
        prescribed_stage = "COUNTERFACTUAL_HARD_SLICE_CURRICULUM_WITH_REPLAY"
        summary = (
            f"Overall performance is strong ({cap.selected_loss:.4f}), but hard slice {hard_slice!r} degrades to "
            f"{hs_loss:.4f} ({hs_ratio:.2f}x vs reference {ref_loss:.4f}, limit {hard_slice_degradation_limit:.2f}x). "
            "Mine counterfactual disguise/shift pairs and bind them with a zero-forgetting replay mix."
        )
        blocked = ("UNWEIGHTED_IID_TRAINING", "ZERO_REPLAY_SLICE_FINE_TUNE")
        warning = (
            "Fine-tuning exclusively on shifted or disguised states triggers catastrophic forgetting on nominal "
            "regimes; pair hard-slice curriculum weights with solve_zero_forgetting_replay_mix."
        )
        cmds = (
            f"python3 -m workshop posttrain curriculum <rollouts.jsonl> --hard-slice {hard_slice} --out-dir foundry_out/",
            "python3 -m workshop posttrain replay-mix <before.jsonl> <after_probe.jsonl> --retention-floor 0.98",
        )
    elif calibration_drifted:
        regime = REGIME_CALIBRATION_DRIFT
        prescribed_stage = "GROUP_SPLIT_CONFORMAL_RECALIBRATION"
        alpha_str = f"{max(0.01, min(0.50, 1.0 - float(tgt_cov or 0.90))):.2f}"
        summary = (
            f"Empirical uncertainty coverage ({emp_cov:.3f}) drifted from target ({tgt_cov:.3f}) by "
            f"{cal_gap:.3f} (> {calibration_drift_tolerance:.2f}). Run group-weighted split conformal recalibration."
        )
        blocked = ("TRAIN_SPLIT_TEMPERATURE_TUNING", "UNCALIBRATED_AUTONOMOUS_EXECUTION")
        warning = (
            "Never fit conformal thresholds on SFT/RL training groups; calibrate strictly on a "
            "group-disjoint calibration cohort verified via verify_zero_group_leakage."
        )
        cmds = (
            f"python3 -m workshop posttrain manifest --conformal-alpha {alpha_str} --out manifest.json",
        )
    else:
        regime = REGIME_FRONTIER_READY
        prescribed_stage = "COMPILE_TACTILE_COUNTERFACTUAL_LAB_AND_DEPLOY"
        summary = (
            f"All capability (Pass@{max_k}={oracle_loss:.4f}), selection (selected={cap.selected_loss:.4f}), "
            "hard-slice invariance, and conformal calibration gates passed. Ready for Tactile Lab compilation."
        )
        blocked = ()
        warning = "Keep sealed holdout locked and attach rolling step-change drift canaries in production."
        cmds = (
            "python3 -m workshop posttrain demo --out-dir foundry_workbench/",
            "python3 -m workshop lab-ui verify --input foundry_workbench/lab.html",
        )

    return BottleneckDiagnosis(
        regime=regime,
        max_k=max_k,
        case_count=cap.case_count,
        group_count=cap.group_count,
        baseline_loss=cap.baseline_loss,
        generator_top1_loss=cap.generator_top1_loss,
        selected_loss=cap.selected_loss,
        oracle_pass_at_k_loss=oracle_loss,
        oracle_pass_at_k_solve_rate=oracle_solve,
        remaining_selection_gap=remaining_sel,
        verifier_recovery_ratio=cap.verifier_recovery_ratio,
        hard_slice=hard_slice,
        hard_slice_selected_loss=hs_loss,
        reference_selected_loss=ref_loss,
        hard_slice_degradation_ratio=hs_ratio,
        empirical_coverage=emp_cov,
        target_coverage=tgt_cov,
        calibration_gap=cal_gap,
        prescribed_stage=prescribed_stage,
        prescription_summary=summary,
        blocked_actions=blocked,
        anti_trap_warning=warning,
        next_cli_commands=cmds,
        capability_report=cap,
    )


@dataclass(frozen=True)
class GroupSplitAudit:
    passed: bool
    train_group_count: int
    val_group_count: int
    holdout_group_count: int
    total_unique_groups: int
    cardinality_ratios: dict[str, float]
    train_val_overlap: tuple[str, ...]
    train_holdout_overlap: tuple[str, ...]
    val_holdout_overlap: tuple[str, ...]
    leaking_group_ids: tuple[str, ...]
    empty_splits: tuple[str, ...]
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "train_group_count": self.train_group_count,
            "val_group_count": self.val_group_count,
            "holdout_group_count": self.holdout_group_count,
            "total_unique_groups": self.total_unique_groups,
            "cardinality_ratios": dict(self.cardinality_ratios),
            "train_val_overlap": list(self.train_val_overlap),
            "train_holdout_overlap": list(self.train_holdout_overlap),
            "val_holdout_overlap": list(self.val_holdout_overlap),
            "leaking_group_ids": list(self.leaking_group_ids),
            "empty_splits": list(self.empty_splits),
            "violations": list(self.violations),
        }


def _normalize_group_collection(
    items: Iterable[Any],
    split_name: str,
    violations: list[str],
) -> set[str]:
    out: set[str] = set()
    for idx, item in enumerate(items):
        raw: Any = item.get("group_id") if isinstance(item, Mapping) else item
        if raw is None or isinstance(raw, bool):
            violations.append(f"BLANK_GROUP_ID:{split_name}[{idx}]")
            continue
        gid = str(raw).strip()
        if not gid:
            violations.append(f"BLANK_GROUP_ID:{split_name}[{idx}]")
            continue
        out.add(gid)
    return out


def verify_zero_group_leakage(
    train_groups: Iterable[Any],
    val_groups: Iterable[Any],
    holdout_groups: Iterable[Any],
) -> GroupSplitAudit:
    """Strictly verify non-empty, pairwise-disjoint group cohorts across train, val, and holdout."""
    violations: list[str] = []
    g_train = _normalize_group_collection(train_groups, "train", violations)
    g_val = _normalize_group_collection(val_groups, "val", violations)
    g_hold = _normalize_group_collection(holdout_groups, "holdout", violations)

    empty_splits: list[str] = []
    for name, grp in (("train", g_train), ("val", g_val), ("holdout", g_hold)):
        if not grp:
            empty_splits.append(name)
            violations.append(f"EMPTY_SPLIT_COHORT:{name}")

    tv = tuple(sorted(g_train & g_val))
    th = tuple(sorted(g_train & g_hold))
    vh = tuple(sorted(g_val & g_hold))
    if tv:
        violations.append(f"TRAIN_VAL_GROUP_LEAKAGE:{','.join(tv)}")
    if th:
        violations.append(f"TRAIN_HOLDOUT_GROUP_LEAKAGE:{','.join(th)}")
    if vh:
        violations.append(f"VAL_HOLDOUT_GROUP_LEAKAGE:{','.join(vh)}")

    leaking = tuple(sorted(set(tv) | set(th) | set(vh)))
    total_assigned = len(g_train) + len(g_val) + len(g_hold)
    denom = max(1, total_assigned)
    ratios = {
        "train": round(len(g_train) / denom, 6),
        "val": round(len(g_val) / denom, 6),
        "holdout": round(len(g_hold) / denom, 6),
    }
    total_unique = len(g_train | g_val | g_hold)

    return GroupSplitAudit(
        passed=(len(violations) == 0),
        train_group_count=len(g_train),
        val_group_count=len(g_val),
        holdout_group_count=len(g_hold),
        total_unique_groups=total_unique,
        cardinality_ratios=ratios,
        train_val_overlap=tv,
        train_holdout_overlap=th,
        val_holdout_overlap=vh,
        leaking_group_ids=leaking,
        empty_splits=tuple(empty_splits),
        violations=tuple(violations),
    )


@dataclass(frozen=True)
class CounterfactualCurriculum:
    total_records: int
    sft_anchors: tuple[dict[str, Any], ...]
    hard_negative_pairs: tuple[dict[str, Any], ...]
    grpo_advantage_groups: tuple[dict[str, Any], ...]
    quarantined_grpo_groups: tuple[dict[str, Any], ...]
    skipped_trivial_or_tied_pairs: int
    hard_slices: tuple[str, ...]
    top_hard_fraction: float
    min_margin: float

    def summary_dict(self) -> dict[str, Any]:
        return {
            "total_records": self.total_records,
            "sft_anchor_count": len(self.sft_anchors),
            "hard_negative_pair_count": len(self.hard_negative_pairs),
            "grpo_active_group_count": len(self.grpo_advantage_groups),
            "grpo_quarantined_group_count": len(self.quarantined_grpo_groups),
            "skipped_trivial_or_tied_pairs": self.skipped_trivial_or_tied_pairs,
            "hard_slices": list(self.hard_slices),
            "top_hard_fraction": round(self.top_hard_fraction, 6),
            "min_margin": round(self.min_margin, 6),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.summary_dict(),
            "sft_anchors": list(self.sft_anchors),
            "hard_negative_pairs": list(self.hard_negative_pairs),
            "grpo_advantage_groups": list(self.grpo_advantage_groups),
            "quarantined_grpo_groups": list(self.quarantined_grpo_groups),
        }


def mine_counterfactual_curriculum(
    records: Sequence[Mapping[str, Any]],
    *,
    hard_slices: Sequence[str] = (),
    top_hard_fraction: float = 0.25,
    min_margin: float = 0.05,
    solve_threshold: float | None = None,
    degenerate_std_eps: float = 1e-5,
) -> CounterfactualCurriculum:
    """Mine SFT anchors, deceptive near-miss DPO pairs, and variance-quarantined GRPO groups."""
    if not records:
        raise ValueError("records must be non-empty")
    if not (0.0 < top_hard_fraction <= 1.0):
        raise ValueError("top_hard_fraction must be in (0, 1]")
    if min_margin < 0.0 or not math.isfinite(min_margin):
        raise ValueError("min_margin must be finite and >= 0")
    if degenerate_std_eps <= 0.0 or not math.isfinite(degenerate_std_eps):
        raise ValueError("degenerate_std_eps must be finite and > 0")

    hard_slice_set = {str(s) for s in hard_slices if str(s).strip()}
    parsed_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        raw_cands = rec.get("candidate_losses")
        if not isinstance(raw_cands, Sequence) or len(raw_cands) == 0:
            raise ValueError(f"record {idx} missing non-empty candidate_losses")
        cands = [float(v) for v in raw_cands]
        if any(not math.isfinite(v) for v in cands):
            raise ValueError(f"record {idx} contains non-finite candidate_losses")

        cid = str(rec.get("case_id", f"case_{idx}"))
        gid = str(rec.get("group_id", f"group_{idx}"))
        tags = tuple(str(t) for t in (rec.get("slices", ()) or ()))
        candidates_payload = rec.get("candidates")
        if candidates_payload is not None and (
            not isinstance(candidates_payload, Sequence) or len(candidates_payload) != len(cands)
        ):
            raise ValueError(f"record {idx} candidates length must match candidate_losses")

        oracle_idx = min(range(len(cands)), key=lambda j: cands[j])
        oracle_loss = cands[oracle_idx]
        top1_loss = cands[0]
        regret = max(0.0, top1_loss - oracle_loss)

        raw_rewards = rec.get("candidate_rewards")
        if raw_rewards is not None:
            if not isinstance(raw_rewards, Sequence) or len(raw_rewards) != len(cands):
                raise ValueError(f"record {idx} candidate_rewards length must match candidate_losses")
            rewards = [float(r) for r in raw_rewards]
            if any(not math.isfinite(r) for r in rewards):
                raise ValueError(f"record {idx} contains non-finite candidate_rewards")
        else:
            rewards = [-v for v in cands]

        parsed_rows.append(
            {
                "idx": idx,
                "case_id": cid,
                "group_id": gid,
                "slices": tags,
                "cands": cands,
                "rewards": rewards,
                "candidates": candidates_payload,
                "state": rec.get("state"),
                "oracle_idx": oracle_idx,
                "oracle_loss": oracle_loss,
                "top1_loss": top1_loss,
                "regret": regret,
            }
        )

    # Identify top hard-regret indices across the dataset.
    top_n = max(1, int(math.ceil(len(parsed_rows) * top_hard_fraction)))
    ranked_by_regret = sorted(
        parsed_rows,
        key=lambda r: (r["regret"], r["top1_loss"], -r["idx"]),
        reverse=True,
    )
    top_hard_indices = {r["idx"] for r in ranked_by_regret[:top_n] if r["regret"] > 0.0}

    sft_anchors: list[dict[str, Any]] = []
    hard_negative_pairs: list[dict[str, Any]] = []
    grpo_groups: list[dict[str, Any]] = []
    quarantined_grpo: list[dict[str, Any]] = []
    skipped_pairs = 0

    for row in parsed_rows:
        cands = row["cands"]
        oracle_idx = row["oracle_idx"]
        oracle_loss = row["oracle_loss"]
        top1_loss = row["top1_loss"]
        regret = row["regret"]
        tags = row["slices"]
        in_hard_slice = bool(hard_slice_set.intersection(tags))
        oracle_solved = True if solve_threshold is None else (oracle_loss <= solve_threshold)

        # 1. SFT Anchors: oracle-in-K discoveries + high-regret / hard-slice states.
        is_oracle_discovery = (oracle_idx != 0) and (regret >= min_margin)
        is_hard_slice_anchor = in_hard_slice and (regret >= min_margin or row["idx"] in top_hard_indices or oracle_solved)
        is_top_regret_anchor = (row["idx"] in top_hard_indices) and (regret >= min_margin)
        if oracle_solved and (is_oracle_discovery or is_hard_slice_anchor or is_top_regret_anchor):
            reason = (
                "oracle_in_k_discovery"
                if is_oracle_discovery
                else ("hard_slice_anchor" if is_hard_slice_anchor else "high_regret_anchor")
            )
            anchor: dict[str, Any] = {
                "case_id": row["case_id"],
                "group_id": row["group_id"],
                "chosen_idx": oracle_idx,
                "oracle_loss": round(oracle_loss, 6),
                "top1_loss": round(top1_loss, 6),
                "selection_regret": round(regret, 6),
                "slices": list(tags),
                "reason": reason,
            }
            if row["candidates"] is not None:
                anchor["chosen_candidate"] = row["candidates"][oracle_idx]
            if row["state"] is not None:
                anchor["state"] = row["state"]
            sft_anchors.append(anchor)

        # 2. Deceptive Near-Miss Hard-Negative Pairs:
        # chosen_idx = lowest-loss candidate in K; rejected_idx strictly from highest-ranked
        # deceptive candidates (idx 0 or 1) with margin >= min_margin — never random tail negatives.
        if oracle_solved and len(cands) >= 2:
            rejected_idx: int | None = None
            for top_rank_idx in (0, 1):
                if top_rank_idx >= len(cands) or top_rank_idx == oracle_idx:
                    continue
                if (cands[top_rank_idx] - oracle_loss) >= min_margin:
                    rejected_idx = top_rank_idx
                    break
            if rejected_idx is not None:
                margin = cands[rejected_idx] - oracle_loss
                pair: dict[str, Any] = {
                    "case_id": row["case_id"],
                    "group_id": row["group_id"],
                    "chosen_idx": oracle_idx,
                    "rejected_idx": rejected_idx,
                    "chosen_loss": round(oracle_loss, 6),
                    "rejected_loss": round(cands[rejected_idx], 6),
                    "loss_margin": round(margin, 6),
                    "deceptive_rank": rejected_idx,
                    "slices": list(tags),
                }
                if row["candidates"] is not None:
                    pair["chosen_candidate"] = row["candidates"][oracle_idx]
                    pair["rejected_candidate"] = row["candidates"][rejected_idx]
                if row["state"] is not None:
                    pair["state"] = row["state"]
                hard_negative_pairs.append(pair)
            else:
                skipped_pairs += 1
        else:
            skipped_pairs += 1

        # 3. GRPO Group-Normalized Advantages with explicit zero-variance quarantine.
        rewards = row["rewards"]
        if len(rewards) < 2:
            quarantined_grpo.append(
                {
                    "case_id": row["case_id"],
                    "group_id": row["group_id"],
                    "rollout_k": len(rewards),
                    "reward_std": 0.0,
                    "quarantine_reason": "singleton_rollout_no_contrast",
                }
            )
            continue

        mu = _mean(rewards)
        var = sum((r - mu) ** 2 for r in rewards) / len(rewards)
        std = math.sqrt(max(0.0, var))
        if std <= degenerate_std_eps:
            quarantined_grpo.append(
                {
                    "case_id": row["case_id"],
                    "group_id": row["group_id"],
                    "rollout_k": len(rewards),
                    "mean_reward": round(mu, 6),
                    "reward_std": round(std, 9),
                    "quarantine_reason": "zero_variance_degenerate_group",
                }
            )
            continue

        advantages = [round((r - mu) / std, 6) for r in rewards]
        grp_entry: dict[str, Any] = {
            "case_id": row["case_id"],
            "group_id": row["group_id"],
            "rollout_k": len(rewards),
            "rewards": [round(r, 6) for r in rewards],
            "mean_reward": round(mu, 6),
            "reward_std": round(std, 6),
            "advantages": advantages,
            "slices": list(tags),
        }
        if row["state"] is not None:
            grp_entry["state"] = row["state"]
        grpo_groups.append(grp_entry)

    return CounterfactualCurriculum(
        total_records=len(parsed_rows),
        sft_anchors=tuple(sft_anchors),
        hard_negative_pairs=tuple(hard_negative_pairs),
        grpo_advantage_groups=tuple(grpo_groups),
        quarantined_grpo_groups=tuple(quarantined_grpo),
        skipped_trivial_or_tied_pairs=skipped_pairs,
        hard_slices=tuple(sorted(hard_slice_set)),
        top_hard_fraction=top_hard_fraction,
        min_margin=min_margin,
    )


@dataclass(frozen=True)
class ReplayMixPlan:
    sampling_weights: dict[str, float]
    clean_replay_weight: float
    hard_slice_weight: float
    counterfactual_pair_weight: float
    modality_dropout_p: float
    dropped_modalities: tuple[str, ...]
    retention_floor: float
    empirical_retention: float
    forgotten_rate: float
    newly_solved_rate: float
    net_gain: float
    retention_gate_passed: bool
    forgotten_case_ids: tuple[str, ...]
    newly_solved_case_ids: tuple[str, ...]
    retention_report: RetentionMatrixReport
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sampling_weights": dict(self.sampling_weights),
            "clean_replay_weight": round(self.clean_replay_weight, 6),
            "hard_slice_weight": round(self.hard_slice_weight, 6),
            "counterfactual_pair_weight": round(self.counterfactual_pair_weight, 6),
            "modality_dropout_p": round(self.modality_dropout_p, 6),
            "dropped_modalities": list(self.dropped_modalities),
            "retention_floor": round(self.retention_floor, 6),
            "empirical_retention": round(self.empirical_retention, 6),
            "forgotten_rate": round(self.forgotten_rate, 6),
            "newly_solved_rate": round(self.newly_solved_rate, 6),
            "net_gain": round(self.net_gain, 6),
            "retention_gate_passed": self.retention_gate_passed,
            "forgotten_case_ids": list(self.forgotten_case_ids),
            "newly_solved_case_ids": list(self.newly_solved_case_ids),
            "retention_report": self.retention_report.to_dict(),
            "rationale": self.rationale,
        }


def solve_zero_forgetting_replay_mix(
    before_records: Sequence[Mapping[str, Any]],
    after_probe_records: Sequence[Mapping[str, Any]],
    *,
    retention_floor: float = 0.98,
    modality_dropout_p: float = 0.50,
    solve_threshold: float = 1.0,
    dropped_modalities: Sequence[str] = ("temporal_velocity", "motion_history"),
) -> ReplayMixPlan:
    """Compute bounded replay & counterfactual mixture weights plus modality-dropout probability."""
    if not before_records or not after_probe_records:
        raise ValueError("before_records and after_probe_records must be non-empty")
    if not (0.50 <= retention_floor <= 1.0):
        raise ValueError(f"retention_floor must lie in [0.50, 1.0], got {retention_floor}")
    if not (0.0 <= modality_dropout_p < 1.0):
        raise ValueError(f"modality_dropout_p must lie in [0.0, 1.0), got {modality_dropout_p}")
    if not math.isfinite(solve_threshold):
        raise ValueError("solve_threshold must be finite")

    has_ids = ("case_id" in before_records[0]) or ("case_id" in after_probe_records[0])
    paired_cases: list[dict[str, Any]] = []
    if has_ids:
        before_by_id: dict[str, float] = {}
        after_by_id: dict[str, float] = {}
        order: list[str] = []
        for idx, rec in enumerate(before_records):
            cid = str(rec.get("case_id", "")).strip()
            if not cid:
                raise ValueError(f"before_records[{idx}] missing case_id")
            if cid in before_by_id:
                raise ValueError(f"duplicate case_id {cid!r} in before_records")
            before_by_id[cid] = _extract_case_selected_loss(rec, idx)
            order.append(cid)
        for idx, rec in enumerate(after_probe_records):
            cid = str(rec.get("case_id", "")).strip()
            if not cid:
                raise ValueError(f"after_probe_records[{idx}] missing case_id")
            if cid in after_by_id:
                raise ValueError(f"duplicate case_id {cid!r} in after_probe_records")
            after_by_id[cid] = _extract_case_selected_loss(rec, idx)
        if set(before_by_id.keys()) != set(after_by_id.keys()):
            missing = sorted(set(before_by_id.keys()) ^ set(after_by_id.keys()))
            raise ValueError(f"before/after case_id mismatch on: {missing[:10]}")
        for cid in order:
            paired_cases.append(
                {"case_id": cid, "losses": {"before": before_by_id[cid], "after_probe": after_by_id[cid]}}
            )
    else:
        if len(before_records) != len(after_probe_records):
            raise ValueError("before_records and after_probe_records must have equal length")
        for idx, (b_rec, a_rec) in enumerate(zip(before_records, after_probe_records)):
            paired_cases.append(
                {
                    "case_id": f"case_{idx}",
                    "losses": {
                        "before": _extract_case_selected_loss(b_rec, idx),
                        "after_probe": _extract_case_selected_loss(a_rec, idx),
                    },
                }
            )

    max_forget = max(0.0, 1.0 - retention_floor)
    ret = compute_retention_matrix(
        ("before", "after_probe"),
        paired_cases,
        solve_threshold=solve_threshold,
        max_forgetting_rate=max_forget,
    )

    forgotten_rate = ret.forgetting_rate
    empirical_retention = 1.0 - forgotten_rate
    newly_solved_rate = ret.end_to_end["newly_solved"] / max(1, ret.case_count)
    net_gain = (ret.end_to_end["newly_solved"] - ret.end_to_end["forgotten"]) / max(1, ret.case_count)
    forgetting_excess = max(0.0, forgotten_rate - max_forget)

    # Monotone bounded replay controller in [0.15, 0.70]:
    raw_clean = 0.20 + 2.50 * forgetting_excess + 0.50 * forgotten_rate
    clean_w = round(min(0.70, max(0.15, raw_clean)), 6)
    rem = 1.0 - clean_w
    cf_share = min(0.65, max(0.35, 0.40 + 0.75 * forgetting_excess - 0.15 * newly_solved_rate))
    cf_w = round(rem * cf_share, 6)
    hard_w = round(1.0 - clean_w - cf_w, 6)

    weights = {
        "clean_replay_weight": clean_w,
        "hard_slice_weight": hard_w,
        "counterfactual_pair_weight": cf_w,
    }
    drop_mods = tuple(str(m) for m in dropped_modalities if str(m).strip())
    gate_ok = empirical_retention + 1e-9 >= retention_floor and net_gain >= 0.0

    rationale = (
        f"Probe retention={100.0 * empirical_retention:.1f}% (floor {100.0 * retention_floor:.1f}%, "
        f"forgotten_rate={100.0 * forgotten_rate:.1f}%, newly_solved_rate={100.0 * newly_solved_rate:.1f}%, "
        f"net_gain={100.0 * net_gain:+.1f}%). Solved replay mix allocates {clean_w:.2f} clean anchor replay, "
        f"{hard_w:.2f} hard-slice focus, and {cf_w:.2f} counterfactual pairs with p={modality_dropout_p:.2f} "
        "modality dropout for single-snapshot inference invariance."
    )

    return ReplayMixPlan(
        sampling_weights=weights,
        clean_replay_weight=clean_w,
        hard_slice_weight=hard_w,
        counterfactual_pair_weight=cf_w,
        modality_dropout_p=float(modality_dropout_p),
        dropped_modalities=drop_mods,
        retention_floor=float(retention_floor),
        empirical_retention=empirical_retention,
        forgotten_rate=forgotten_rate,
        newly_solved_rate=newly_solved_rate,
        net_gain=net_gain,
        retention_gate_passed=gate_ok,
        forgotten_case_ids=ret.forgotten_case_ids,
        newly_solved_case_ids=ret.newly_solved_case_ids,
        retention_report=ret,
        rationale=rationale,
    )


@dataclass(frozen=True)
class ManifestAudit:
    valid: bool
    base_model: str
    stage_count: int
    group_key: str
    clean_replay_weight: float
    modality_dropout_p: float
    conformal_alpha: float
    sealed_holdout_locked: bool
    violations: tuple[str, ...]
    warnings: tuple[str, ...]
    group_split_audit: GroupSplitAudit | None = None
    scope: str = UNSPECIFIED
    dataset_sha256: str = UNMEASURED

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "scope": self.scope,
            "dataset_sha256": self.dataset_sha256,
            "base_model": self.base_model,
            "stage_count": self.stage_count,
            "group_key": self.group_key,
            "clean_replay_weight": round(self.clean_replay_weight, 6),
            "modality_dropout_p": round(self.modality_dropout_p, 6),
            "conformal_alpha": round(self.conformal_alpha, 6),
            "sealed_holdout_locked": self.sealed_holdout_locked,
            "violations": list(self.violations),
            "warnings": list(self.warnings),
            "group_split_audit": (
                self.group_split_audit.to_dict() if self.group_split_audit is not None else None
            ),
        }


def build_reference_posttrain_manifest(
    *,
    task_name: str = "multi_agent_spatial_formation_decoder",
    base_model: str = DEFAULT_OPEN_BASE_MODEL,
    group_key: str = "formation_family_id",
    replay_mix: Mapping[str, float] | None = None,
    modality_dropout_p: float = 0.50,
    conformal_alpha: float = 0.10,
    snapshot_inference_required: bool = True,
    train_groups: Sequence[str] | None = None,
    val_groups: Sequence[str] | None = None,
    holdout_groups: Sequence[str] | None = None,
    provenance: DatasetScope = DatasetScope(),
) -> dict[str, Any]:
    """Construct a complete, audited GPU post-training manifest using IBM Granite by default."""
    mix = (
        {
            "clean_replay_weight": float(replay_mix["clean_replay_weight"]),
            "hard_slice_weight": float(replay_mix["hard_slice_weight"]),
            "counterfactual_pair_weight": float(replay_mix["counterfactual_pair_weight"]),
        }
        if replay_mix is not None
        else {
            "clean_replay_weight": 0.22,
            "hard_slice_weight": 0.43,
            "counterfactual_pair_weight": 0.35,
        }
    )
    splits_block: dict[str, Any] = {
        "group_key": group_key,
        "strategy": "group_disjoint_stratified",
        "train": "splits/train.jsonl",
        "val": "splits/val_calibration.jsonl",
        "holdout": "splits/sealed_holdout.jsonl",
    }
    if train_groups is not None and val_groups is not None and holdout_groups is not None:
        splits_block["train_groups"] = list(train_groups)
        splits_block["val_groups"] = list(val_groups)
        splits_block["holdout_groups"] = list(holdout_groups)

    return {
        "schema": "workshop-posttrain-manifest/v1",
        **provenance.to_dict(),
        "task_name": task_name,
        "base_model": base_model,
        "architecture": {
            "input_views": [
                "canonical_2d_homography_geometry",
                "pairwise_relational_leverage_tokens",
                "temporal_velocity_channels_optional",
            ],
            "policy_heads": [
                "regime_family_logits",
                "entity_assignment_vectors",
                "auxiliary_latent_velocity_head",
                "conformal_uncertainty_radius",
            ],
            "snapshot_inference_required": bool(snapshot_inference_required),
        },
        "splits": splits_block,
        "stages": [
            {
                "name": "stage1_domain_geometry_sft",
                "kind": "sft",
                "epochs": 2,
                "learning_rate": 2.0e-5,
                "dataset_key": "sft_anchors",
            },
            {
                "name": "stage2_deceptive_near_miss_dpo",
                "kind": "dpo",
                "epochs": 1,
                "beta": 0.10,
                "min_margin": 0.05,
                "dataset_key": "hard_negative_pairs",
            },
            {
                "name": "stage3_quarantined_grpo_and_conformal",
                "kind": "grpo",
                "steps": 400,
                "rollout_k": 8,
                "quarantine_zero_variance_groups": True,
                "dataset_key": "grpo_advantage_groups",
            },
        ],
        "replay_mix": mix,
        "modality_dropout_p": float(modality_dropout_p),
        "dropped_modalities": ["temporal_velocity", "motion_history"],
        "conformal_alpha": float(conformal_alpha),
        "sealed_holdout_locked": True,
    }


def validate_gpu_posttrain_manifest(
    manifest: Mapping[str, Any],
    *,
    extra_blocked_model_sha16: Iterable[str] = (),
    expected: DatasetScope | None = None,
) -> ManifestAudit:
    """Validate a declarative GPU post-training manifest against all foundry safety invariants."""
    if not isinstance(manifest, Mapping):
        raise ValueError("manifest must be a mapping")
    provenance = DatasetScope.from_receipt(manifest)
    if expected is not None:
        provenance.require_same(expected)

    violations: list[str] = []
    warnings: list[str] = []
    if provenance.scope == "holdout_eval":
        violations.append("HOLDOUT_LOCKED")

    raw_model = manifest.get("base_model")
    base_model = str(raw_model).strip() if raw_model is not None else ""
    if not base_model:
        violations.append("MISSING_BASE_MODEL")
    else:
        disallowed = find_disallowed_model_tokens(
            base_model,
            extra_blocked_sha16=extra_blocked_model_sha16,
        )
        if disallowed:
            violations.append("DISALLOWED_BASE_MODEL_FAMILY")
        elif not bool(manifest.get("allow_local_checkpoint", False)):
            if not any(base_model.startswith(pref) for pref in APPROVED_OPEN_BASE_PREFIXES):
                violations.append(f"UNAPPROVED_BASE_MODEL_NAMESPACE:{base_model}")

    # Splits & group_key check
    splits = manifest.get("splits")
    group_key = ""
    split_audit: GroupSplitAudit | None = None
    if not isinstance(splits, Mapping):
        violations.append("MISSING_SPLITS_CONFIG")
    else:
        group_key = str(splits.get("group_key", "")).strip()
        if not group_key or group_key.lower() in _TRIVIAL_ROW_KEYS:
            violations.append("MISSING_OR_TRIVIAL_GROUP_KEY")
        for req_split in ("train", "val", "holdout"):
            has_path = bool(str(splits.get(req_split, "")).strip())
            has_inline = bool(splits.get(f"{req_split}_groups"))
            if not (has_path or has_inline):
                violations.append(f"MISSING_SPLIT_DEFINITION:{req_split}")
        if any(k in splits for k in ("train_groups", "val_groups", "holdout_groups")):
            split_audit = verify_zero_group_leakage(
                splits.get("train_groups", ()),
                splits.get("val_groups", ()),
                splits.get("holdout_groups", ()),
            )
            if not split_audit.passed:
                violations.append("GROUP_SPLIT_LEAKAGE")
                violations.extend(split_audit.violations)

    # Holdout lock check
    holdout_locked = manifest.get("sealed_holdout_locked") is True
    if not holdout_locked:
        violations.append("UNLOCKED_SEALED_HOLDOUT")

    # Stages check
    stages = manifest.get("stages")
    stage_count = 0
    has_specialization_stage = False
    if not isinstance(stages, Sequence) or isinstance(stages, (str, bytes)) or len(stages) == 0:
        violations.append("MISSING_POSTTRAIN_STAGES")
    else:
        stage_count = len(stages)
        for idx, st in enumerate(stages):
            if not isinstance(st, Mapping):
                violations.append(f"INVALID_STAGE_ENTRY:{idx}")
                continue
            kind = str(st.get("kind", "")).strip().lower()
            name = str(st.get("name", "")).strip()
            if not name:
                violations.append(f"STAGE_MISSING_NAME:{idx}")
            if kind not in _VALID_STAGE_KINDS:
                violations.append(f"UNKNOWN_STAGE_KIND:{kind or idx}")
            if kind in {"dpo", "grpo", "verifier"}:
                has_specialization_stage = True
            if kind == "grpo" and st.get("quarantine_zero_variance_groups", True) is not True:
                violations.append(f"UNSAFE_GRPO_ZERO_VARIANCE:{name or idx}")

    # Replay mix check
    replay = manifest.get("replay_mix")
    clean_replay_w = 0.0
    if not isinstance(replay, Mapping):
        violations.append("MISSING_REPLAY_MIX")
    else:
        req_keys = ("clean_replay_weight", "hard_slice_weight", "counterfactual_pair_weight")
        vals: list[float] = []
        keys_ok = True
        for k in req_keys:
            if k not in replay:
                violations.append(f"MISSING_REPLAY_WEIGHT:{k}")
                keys_ok = False
                continue
            v = float(replay[k])
            if not math.isfinite(v) or v < 0.0 or v > 1.0:
                violations.append(f"OUT_OF_RANGE_REPLAY_WEIGHT:{k}")
                keys_ok = False
            vals.append(v)
        if "clean_replay_weight" in replay and math.isfinite(float(replay["clean_replay_weight"])):
            clean_replay_w = float(replay["clean_replay_weight"])
        if keys_ok and abs(sum(vals) - 1.0) > 1e-4:
            violations.append(f"REPLAY_MIX_SUM_NOT_ONE:{sum(vals):.6f}")
        if (stage_count >= 2 or has_specialization_stage) and clean_replay_w < 0.10:
            violations.append(f"INSUFFICIENT_REPLAY_WEIGHT:{clean_replay_w:.4f}<0.10")

    # Modality dropout check
    raw_drop = manifest.get("modality_dropout_p")
    mod_drop_p = -1.0
    if raw_drop is None or isinstance(raw_drop, bool):
        violations.append("MISSING_MODALITY_DROPOUT_P")
    else:
        mod_drop_p = float(raw_drop)
        if not math.isfinite(mod_drop_p) or not (0.0 <= mod_drop_p <= 0.95):
            violations.append("INVALID_MODALITY_DROPOUT_P")
        else:
            arch = manifest.get("architecture")
            snap_req = (
                isinstance(arch, Mapping) and arch.get("snapshot_inference_required") is True
            ) or (manifest.get("snapshot_inference_required") is True)
            if snap_req and mod_drop_p <= 0.0:
                violations.append("ZERO_MODALITY_DROPOUT_FOR_SNAPSHOT_INFERENCE")
            elif mod_drop_p == 0.0:
                warnings.append("modality_dropout_p=0.0 disables static-snapshot sensor invariance")

    # Conformal alpha check
    raw_alpha = manifest.get("conformal_alpha")
    conf_alpha = -1.0
    if raw_alpha is None or isinstance(raw_alpha, bool):
        violations.append("MISSING_CONFORMAL_ALPHA")
    else:
        conf_alpha = float(raw_alpha)
        if not math.isfinite(conf_alpha) or not (0.0 < conf_alpha <= 0.50):
            violations.append("INVALID_CONFORMAL_ALPHA")

    return ManifestAudit(
        **provenance.to_dict(),
        valid=(len(violations) == 0),
        base_model=base_model,
        stage_count=stage_count,
        group_key=group_key,
        clean_replay_weight=max(0.0, clean_replay_w) if math.isfinite(clean_replay_w) else 0.0,
        modality_dropout_p=max(0.0, mod_drop_p) if math.isfinite(mod_drop_p) else 0.0,
        conformal_alpha=max(0.0, conf_alpha) if math.isfinite(conf_alpha) else 0.0,
        sealed_holdout_locked=holdout_locked,
        violations=tuple(violations),
        warnings=tuple(warnings),
        group_split_audit=split_audit,
    )


def build_demo_foundry_spec() -> dict[str, Any]:
    """Build an end-to-end domain-neutral spatial formation & snapshot-to-policy foundry benchmark."""
    rollout_records: list[dict[str, Any]] = []
    before_records: list[dict[str, Any]] = []
    after_probe_records: list[dict[str, Any]] = []

    for i in range(16):
        is_disguised = i % 3 == 0
        is_snapshot = i % 2 == 1
        slices = ["nominal_formation"] if not is_disguised else ["disguised_regime_shift"]
        if is_snapshot:
            slices.append("static_snapshot_only")
        cid = f"formation_case_{i:02d}"
        gid = f"family_{i // 2:02d}"
        cand_losses = (
            [0.58, 0.51, 1.35, 2.10]
            if not is_disguised
            else [0.72, 0.54, 1.48, 2.30]
        )
        sel_idx = 1
        base_loss = 1.85 if not is_disguised else 2.35
        rollout_records.append(
            {
                "case_id": cid,
                "group_id": gid,
                "baseline_loss": base_loss,
                "candidate_losses": cand_losses,
                "selected_index": sel_idx,
                "slices": slices,
                "in_conformal_set": (i != 15),
                "candidates": [
                    {"regime": "zone_rotate_alpha", "horizon_error": cand_losses[0]},
                    {"regime": "split_leverage_trap", "horizon_error": cand_losses[1]},
                    {"regime": "flat_anchor_hold", "horizon_error": cand_losses[2]},
                    {"regime": "wide_contain_fallback", "horizon_error": cand_losses[3]},
                ],
            }
        )
        before_records.append({"case_id": cid, "selected_loss": 0.78 if not is_disguised else 1.65})
        after_probe_records.append({"case_id": cid, "selected_loss": cand_losses[sel_idx]})

    train_groups = [f"family_{i:02d}" for i in range(0, 8)]
    val_groups = [f"cal_family_{i:02d}" for i in range(0, 4)]
    holdout_groups = [f"sealed_family_{i:02d}" for i in range(0, 4)]

    lab_spec = build_demo_lab_spec()
    lab_spec["title"] = "Spatial Formation & Snapshot-to-Policy Counterfactual Lab"
    lab_spec["subtitle"] = (
        "Inspect single-snapshot formation decoding, Pass@K vs Top-1 selection, "
        "zero-forgetting retention, and 60fps counterfactual agent dragging."
    )

    return {
        "task_name": "multi_agent_spatial_formation_decoder",
        "base_model": DEFAULT_OPEN_BASE_MODEL,
        "group_key": "formation_family_id",
        "solve_threshold": 1.0,
        "hard_slice": "disguised_regime_shift",
        "target_coverage": 0.90,
        "modality_dropout_p": 0.50,
        "conformal_alpha": 0.10,
        "rollout_records": rollout_records,
        "before_records": before_records,
        "after_probe_records": after_probe_records,
        "split_groups": {
            "train": train_groups,
            "val": val_groups,
            "holdout": holdout_groups,
        },
        "scaling_rungs": [
            {"scale": 8, "loss": 1.64, "shifted_loss": 1.98},
            {"scale": 32, "loss": 1.12, "shifted_loss": 1.36},
            {"scale": 128, "loss": 0.74, "shifted_loss": 0.89},
            {"scale": 256, "loss": 0.56, "shifted_loss": 0.66},
        ],
        "lab_spec": lab_spec,
    }


def compile_foundry_workbench(
    spec: Mapping[str, Any],
    out_dir: Path | str,
) -> dict[str, Any]:
    """Compile an end-to-end post-training foundry bundle: diagnosis, curriculum, manifest, and lab.html."""
    if not isinstance(spec, Mapping):
        raise ValueError("spec must be a mapping")
    records = spec.get("rollout_records") or spec.get("records")
    if not isinstance(records, Sequence) or len(records) == 0:
        raise ValueError("spec must include non-empty 'rollout_records' (or 'records')")

    solve_threshold = (
        float(spec["solve_threshold"])
        if "solve_threshold" in spec and spec["solve_threshold"] is not None
        else None
    )
    hard_slice = str(spec["hard_slice"]) if spec.get("hard_slice") else None
    emp_cov = (
        float(spec["empirical_coverage"])
        if "empirical_coverage" in spec and spec["empirical_coverage"] is not None
        else None
    )
    tgt_cov = (
        float(spec["target_coverage"])
        if "target_coverage" in spec and spec["target_coverage"] is not None
        else None
    )
    k_vals = tuple(int(k) for k in spec.get("k_values", (1, 2, 4)))

    diagnosis = diagnose_posttrain_bottleneck(
        records,
        k_values=k_vals,
        solve_threshold=solve_threshold,
        hard_slice=hard_slice,
        empirical_coverage=emp_cov,
        target_coverage=tgt_cov,
    )

    split_audit: GroupSplitAudit | None = None
    split_cfg = spec.get("split_groups")
    train_g: Sequence[str] | None = None
    val_g: Sequence[str] | None = None
    hold_g: Sequence[str] | None = None
    if isinstance(split_cfg, Mapping):
        train_g = [str(x) for x in split_cfg.get("train", ())]
        val_g = [str(x) for x in split_cfg.get("val", ())]
        hold_g = [str(x) for x in split_cfg.get("holdout", ())]
        split_audit = verify_zero_group_leakage(train_g, val_g, hold_g)
        if not split_audit.passed:
            raise ValueError(
                "Foundry workbench refused due to group split leakage: "
                + "; ".join(split_audit.violations)
            )

    curriculum = mine_counterfactual_curriculum(
        records,
        hard_slices=(hard_slice,) if hard_slice else (),
        top_hard_fraction=float(spec.get("top_hard_fraction", 0.25)),
        min_margin=float(spec.get("min_margin", 0.05)),
        solve_threshold=solve_threshold,
    )

    replay_plan: ReplayMixPlan | None = None
    mod_drop_p = float(spec.get("modality_dropout_p", 0.50))
    if spec.get("before_records") and spec.get("after_probe_records"):
        replay_plan = solve_zero_forgetting_replay_mix(
            spec["before_records"],
            spec["after_probe_records"],
            retention_floor=float(spec.get("retention_floor", 0.98)),
            modality_dropout_p=mod_drop_p,
            solve_threshold=solve_threshold if solve_threshold is not None else 1.0,
        )

    if "manifest" in spec and isinstance(spec["manifest"], Mapping):
        manifest = dict(spec["manifest"])
    else:
        manifest = build_reference_posttrain_manifest(
            task_name=str(spec.get("task_name", "multi_agent_spatial_formation_decoder")),
            base_model=str(spec.get("base_model", DEFAULT_OPEN_BASE_MODEL)),
            group_key=str(spec.get("group_key", "formation_family_id")),
            replay_mix=replay_plan.sampling_weights if replay_plan is not None else None,
            modality_dropout_p=mod_drop_p,
            conformal_alpha=float(spec.get("conformal_alpha", 0.10)),
            train_groups=train_g,
            val_groups=val_g,
            holdout_groups=hold_g,
        )

    manifest_audit = validate_gpu_posttrain_manifest(manifest)
    if not manifest_audit.valid:
        raise ValueError(
            "Foundry workbench refused invalid GPU post-training manifest: "
            + "; ".join(manifest_audit.violations)
        )

    scaling_dict: dict[str, Any] | None = None
    if isinstance(spec.get("scaling_rungs"), Sequence) and len(spec["scaling_rungs"]) >= 3:
        scaling_dict = fit_scaling_frontier(spec["scaling_rungs"]).to_dict()

    lab_spec = dict(spec["lab_spec"]) if isinstance(spec.get("lab_spec"), Mapping) else build_demo_lab_spec()
    lab_errs = validate_lab_spec(lab_spec)
    if lab_errs:
        raise ValueError("Invalid TactileLabSpec in foundry spec: " + "; ".join(lab_errs))

    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    diag_payload: dict[str, Any] = {
        "diagnosis": diagnosis.to_dict(),
        "group_split_audit": split_audit.to_dict() if split_audit is not None else None,
        "replay_mix_plan": replay_plan.to_dict() if replay_plan is not None else None,
        "scaling_frontier": scaling_dict,
    }
    curr_payload = curriculum.to_dict()
    manifest_payload = {
        "manifest": manifest,
        "audit": manifest_audit.to_dict(),
    }

    diag_path = dest / "diagnosis.json"
    curr_path = dest / "curriculum_summary.json"
    man_path = dest / "manifest.json"
    lab_path = dest / "lab.html"

    atomic_json(diag_path, diag_payload)
    atomic_json(curr_path, curr_payload)
    atomic_json(man_path, manifest_payload)
    lab_verdict = export_tactile_lab(lab_spec, lab_path)

    return {
        "out_dir": str(dest),
        "regime": diagnosis.regime,
        "prescribed_stage": diagnosis.prescribed_stage,
        "manifest_valid": manifest_audit.valid,
        "base_model": manifest_audit.base_model,
        "curriculum_counts": curriculum.summary_dict(),
        "artifacts": {
            "diagnosis_json": str(diag_path),
            "curriculum_summary_json": str(curr_path),
            "manifest_json": str(man_path),
            "lab_html": str(lab_path),
        },
        "lab_verification": lab_verdict,
    }
