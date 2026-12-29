"""Hallucination-proof next-step prescription engine and stateful autopilot ratchet.

Chains Specialist Workshop's zero-dependency mathematical solvers into a compact
(< 400-token) decision tree and multi-gate anti-regression ratchet engineered for
lower-capacity models (3B-8B open models and lightweight coding agents).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any

from workshop import decision_cost, displacement, observation_value
from workshop._platform import atomic_json
from workshop.dataset_scope import DatasetScope, ScopeMismatchError, UNSPECIFIED, UNMEASURED
from workshop.conformal import GroupSplitConformalSet
from workshop.instrument_lab_ui import (
    build_demo_instrument_spec,
    export_instrument_lab,
    verify_instrument_lab_html,
    verify_zero_post_event_leakage,
)
from workshop.native_kernel_foundry import (
    audit_ffi_bounds_safety,
    benchmark_native_kernel,
    build_demo_mlp_spec,
    compile_native_kernel,
    export_spec_to_safetensors,
    load_kernel_spec,
    verify_native_parity,
)
from workshop.pipeline_ceiling import diagnose_pipeline_ceiling
from workshop.posttrain_foundry import (
    REGIME_CALIBRATION_DRIFT,
    REGIME_CAPABILITY_DEFICIT,
    REGIME_FRONTIER_READY,
    REGIME_SELECTION_GAP,
    REGIME_SLICE_BLINDSPOT,
    diagnose_posttrain_bottleneck,
    mine_counterfactual_curriculum,
    solve_zero_forgetting_replay_mix,
    verify_zero_group_leakage,
)
from workshop.posttrain_xray import compute_retention_matrix, fit_scaling_frontier
from workshop.problem_generalizer import (
    ARCHETYPE_ASYMMETRIC_BINARY_DECISION,
    ARCHETYPE_CORRELATED_VERIFIER_CASCADE,
    ARCHETYPE_DELAYED_OBSERVATION_FORECAST,
    ARCHETYPE_K_ROLLOUT_POSTTRAINING,
    ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT,
    ARCHETYPE_REGIME_SHIFT_RETENTION,
    ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL,
    GeneralizedProblemReport,
    HOLDOUT_SPLIT_LABELS,
    TRAIN_SPLIT_LABELS,
    VAL_SPLIT_LABELS,
    _SPLIT_CANDIDATES,
    _coerce_finite_float,
    _try_binary_int,
    generalize_problem,
    normalize_slice_tags,
)
from workshop.verifier_diversity import (
    VERDICT_ADD_AND_GATE,
    VERDICT_ADD_OR_ESCALATE,
    VERDICT_HARMFUL_VETO,
    VERDICT_REDUNDANT_DROP,
    evaluate_second_check,
)

RATCHET_SCHEMA = "specialist-workshop/advisor-ratchet-v1"
MAX_PRESCRIPTION_TOKENS = 400

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_GROUP_COL_RE = re.compile(
    r"(?:^|_)(?:group|scene|session|user|customer|account|family|entity|episode|batch|cluster|thread|doc|document|device|org|tenant)(?:_id|s)?$",
    re.IGNORECASE,
)


def estimate_prescription_tokens(payload: Mapping[str, Any]) -> int:
    """Conservatively bound BPE token consumption of a compact JSON payload."""
    compact_json = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    lexical_count = len(_TOKEN_RE.findall(compact_json))
    byte_bound = int(math.ceil(len(compact_json.encode("utf-8")) / 3.6))
    return max(lexical_count, byte_bound)


def couple_keyed_draws(
    before: Sequence[Sequence[Any]],
    after: Sequence[Sequence[Any]],
    draws: Sequence[str],
    *,
    seed: int = 17,
) -> tuple[list[str], dict[str, Any]]:
    """Maximally couple revised sample draws by stable (ID, fingerprint, weight).

    Uses ``workshop.keyed_draws.couple_ids`` when NumPy is installed and falls back
    to an exact pure-stdlib ``Fraction`` maximal coupling under ``python3 -S``.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative Python int")

    b_list = [list(x) for x in before]
    a_list = [list(x) for x in after]
    d_list = list(draws)

    try:
        from workshop.keyed_draws import couple_ids

        return couple_ids(b_list, a_list, d_list, seed=seed)
    except ModuleNotFoundError as exc:
        if exc.name not in ("numpy", "workshop.paired_draws"):
            raise

    def _inventory(records: list[list[Any]], name: str) -> dict[str, tuple[str, Fraction]]:
        if not records:
            raise ValueError(f"{name} must be a nonempty list of records")
        result: dict[str, tuple[str, Fraction]] = {}
        for rec in records:
            if len(rec) != 3:
                raise ValueError(f"{name} records must have ID, fingerprint, weight")
            key, fp, weight = rec
            if type(key) is not str or not key.strip():
                raise ValueError(f"{name} IDs must be nonempty strings")
            if type(fp) is not str or not fp.strip():
                raise ValueError(f"{name} fingerprints must be nonempty strings")
            if key in result:
                raise ValueError(f"duplicate ID in {name}: {key!r}")
            if (
                type(weight) not in (int, float)
                or weight < 0
                or (type(weight) is float and not math.isfinite(weight))
            ):
                raise ValueError(f"{name} weights must be finite nonnegative numbers")
            result[key] = (fp, Fraction(str(weight)) if type(weight) is float else Fraction(weight))
        if not any(w for _, w in result.values()):
            raise ValueError(f"{name} must have positive total mass")
        return result

    left = _inventory(b_list, "before")
    right = _inventory(a_list, "after")
    for key in left.keys() & right.keys():
        if left[key][0] != right[key][0]:
            raise ValueError(f"fingerprint changed for ID {key!r}")
    if not d_list:
        raise ValueError("draws must be a nonempty list of before IDs")
    for key in d_list:
        if type(key) is not str or key not in left or left[key][1] <= 0:
            raise ValueError("each draw must be an ID with positive before weight")

    ids = sorted(left.keys() | right.keys())
    total_left = sum((w for _, w in left.values()), Fraction())
    total_right = sum((w for _, w in right.values()), Fraction())

    p_map: dict[str, Fraction] = {}
    q_map: dict[str, Fraction] = {}
    for k in ids:
        w_l = left[k][1] if k in left else Fraction(0)
        p_frac = w_l / total_left
        if w_l and float(p_frac) == 0.0:
            raise ValueError("before positive weight underflows normalized probability")
        p_map[k] = p_frac

        w_r = right[k][1] if k in right else Fraction(0)
        q_frac = w_r / total_right
        if w_r and float(q_frac) == 0.0:
            raise ValueError("after positive weight underflows normalized probability")
        q_map[k] = q_frac

    keep_map = {k: min(p_map[k], q_map[k]) for k in ids}
    pos_ids: list[str] = []
    pos_res: list[float] = []
    for k in ids:
        rem = float(q_map[k] - keep_map[k])
        if rem > 0.0:
            pos_ids.append(k)
            pos_res.append(rem)
    res_total = math.fsum(pos_res)
    tv = float(sum((abs(p_map[k] - q_map[k]) for k in ids), Fraction(0)) / 2)

    rng = random.Random(seed)
    revised: list[str] = []
    changed = 0
    if res_total > 0.0 and pos_ids:
        cdf: list[float] = []
        running = 0.0
        for val in pos_res:
            running += val / res_total
            cdf.append(running)
        cdf[-1] = 1.0
    else:
        cdf = []

    for key in d_list:
        retain_prob = float(keep_map[key] / p_map[key])
        if rng.random() < retain_prob or not cdf:
            revised.append(key)
        else:
            changed += 1
            u = rng.random()
            chosen_idx = len(pos_ids) - 1
            for idx, bound in enumerate(cdf):
                if u <= bound:
                    chosen_idx = idx
                    break
            revised.append(pos_ids[chosen_idx])

    return revised, {
        "draws": len(d_list),
        "changed": changed,
        "total_variation": tv,
    }


@dataclass(frozen=True)
class NextStepAction:
    """Single highest-leverage action with exact CLI and Python invocations."""

    action: str
    cli_command: str
    python_call: str

    def to_dict(self) -> dict[str, str]:
        return {
            "action": self.action,
            "cli_command": self.cli_command,
            "python_call": self.python_call,
        }


@dataclass(frozen=True)
class BlockedTrap:
    """Explicit DO_NOT_DO directive explaining why a tempting move fails."""

    do_not_do: str
    why: str

    def to_dict(self) -> dict[str, str]:
        return {
            "do_not_do": self.do_not_do,
            "why": self.why,
        }


@dataclass(frozen=True)
class AdvisorPrescription:
    """Compact (< 400-token) structured prescription for lower-capacity models."""

    archetype: str
    diagnosed_bottleneck: str
    evidence_numbers: dict[str, Any]
    do_this_next: NextStepAction
    blocked_traps: tuple[BlockedTrap, ...]
    verify_command: str
    token_estimate: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "archetype": self.archetype,
            "diagnosed_bottleneck": self.diagnosed_bottleneck,
            "evidence_numbers": dict(self.evidence_numbers),
            "do_this_next": self.do_this_next.to_dict(),
            "blocked_traps": [t.to_dict() for t in self.blocked_traps],
            "verify_command": self.verify_command,
            "token_estimate": self.token_estimate,
        }


@dataclass(frozen=True)
class RatchetComparisonReport:
    """Multi-gate comparison receipt deciding ACCEPT vs REVERT_REGRESSION."""

    verdict: str
    primary_reason: str
    gates_passed: dict[str, bool]
    triggered_regressions: tuple[str, ...]
    metrics_before: dict[str, Any]
    metrics_after: dict[str, Any]
    metrics_delta: dict[str, Any]
    slice_breakdown: dict[str, dict[str, float]]
    forgotten_case_ids: tuple[str, ...]
    newly_solved_case_ids: tuple[str, ...]
    ratchet_state_updated: bool
    champion_step: int
    next_action_hint: str
    scope: str = UNSPECIFIED
    dataset_sha256: str = UNMEASURED

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "primary_reason": self.primary_reason,
            "gates_passed": dict(self.gates_passed),
            "triggered_regressions": list(self.triggered_regressions),
            "metrics_before": dict(self.metrics_before),
            "metrics_after": dict(self.metrics_after),
            "metrics_delta": dict(self.metrics_delta),
            "slice_breakdown": {k: dict(v) for k, v in sorted(self.slice_breakdown.items())},
            "forgotten_case_ids": list(self.forgotten_case_ids),
            "newly_solved_case_ids": list(self.newly_solved_case_ids),
            "ratchet_state_updated": self.ratchet_state_updated,
            "champion_step": self.champion_step,
            "next_action_hint": self.next_action_hint,
            "scope": self.scope,
            "dataset_sha256": self.dataset_sha256,
        }


def _cap_str(text: str, limit: int) -> str:
    """Bound both Python character length and JSON ASCII-escaped byte expansion."""
    out = text if len(text) <= limit else (text[: max(1, limit - 3)].rstrip() + "...")
    max_json_bytes = max(8, limit + 12)
    while len(json.dumps(out, ensure_ascii=True)) - 2 > max_json_bytes and len(out) > 1:
        cut = max(1, (len(out) - 3) // 2)
        out = text[:cut].rstrip() + "..."
    return out


def _sanitize_evidence_numbers(evidence: Mapping[str, Any], *, str_cap: int = 44) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for idx, (k, v) in enumerate(evidence.items()):
        if idx >= 10:
            break
        clean_k = _cap_str(str(k), 32)
        if isinstance(v, str):
            out[clean_k] = _cap_str(v, str_cap)
        else:
            out[clean_k] = v
    return out


def _measure_sealed_tokens(
    *,
    archetype: str,
    bottleneck: str,
    evidence: dict[str, Any],
    act: NextStepAction,
    traps: Sequence[BlockedTrap],
    verify_cmd: str,
) -> int:
    draft = {
        "archetype": archetype,
        "diagnosed_bottleneck": bottleneck,
        "evidence_numbers": evidence,
        "do_this_next": act.to_dict(),
        "blocked_traps": [t.to_dict() for t in traps],
        "verify_command": verify_cmd,
        "token_estimate": 399,
    }
    tok = estimate_prescription_tokens(draft)
    draft["token_estimate"] = tok
    return estimate_prescription_tokens(draft)


def _seal_prescription(
    *,
    archetype: str,
    diagnosed_bottleneck: str,
    evidence_numbers: dict[str, Any],
    action: NextStepAction,
    blocked_traps: Sequence[BlockedTrap],
    verify_command: str,
) -> AdvisorPrescription:
    ev = _sanitize_evidence_numbers(evidence_numbers, str_cap=44)
    act = NextStepAction(
        action=_cap_str(action.action, 160),
        cli_command=_cap_str(action.cli_command, 130),
        python_call=_cap_str(action.python_call, 110),
    )
    traps = tuple(
        BlockedTrap(do_not_do=_cap_str(t.do_not_do, 64), why=_cap_str(t.why, 130))
        for t in list(blocked_traps)[:3]
    )
    v_cmd = _cap_str(verify_command, 130)

    tok = _measure_sealed_tokens(
        archetype=archetype,
        bottleneck=diagnosed_bottleneck,
        evidence=ev,
        act=act,
        traps=traps,
        verify_cmd=v_cmd,
    )
    if tok >= MAX_PRESCRIPTION_TOKENS:
        ev = _sanitize_evidence_numbers(evidence_numbers, str_cap=24)
        act = NextStepAction(
            action=_cap_str(action.action, 96),
            cli_command=_cap_str(action.cli_command, 88),
            python_call=_cap_str(action.python_call, 72),
        )
        traps = tuple(
            BlockedTrap(do_not_do=_cap_str(t.do_not_do, 48), why=_cap_str(t.why, 76))
            for t in list(blocked_traps)[:2]
        )
        v_cmd = _cap_str(verify_command, 88)
        tok = _measure_sealed_tokens(
            archetype=archetype,
            bottleneck=diagnosed_bottleneck,
            evidence=ev,
            act=act,
            traps=traps,
            verify_cmd=v_cmd,
        )
    if tok >= MAX_PRESCRIPTION_TOKENS:
        traps = traps[:1]
        act = NextStepAction(
            action=_cap_str(act.action, 64),
            cli_command=_cap_str(act.cli_command, 64),
            python_call=_cap_str(act.python_call, 56),
        )
        v_cmd = _cap_str(v_cmd, 64)
        tok = _measure_sealed_tokens(
            archetype=archetype,
            bottleneck=diagnosed_bottleneck,
            evidence=ev,
            act=act,
            traps=traps,
            verify_cmd=v_cmd,
        )

    cap_step = 40
    while tok >= MAX_PRESCRIPTION_TOKENS and cap_step >= 8:
        ev = _sanitize_evidence_numbers(ev, str_cap=max(8, cap_step // 2))
        act = NextStepAction(
            action=_cap_str(act.action, cap_step),
            cli_command=_cap_str(act.cli_command, cap_step),
            python_call=_cap_str(act.python_call, cap_step),
        )
        traps = tuple(
            BlockedTrap(do_not_do=_cap_str(t.do_not_do, cap_step), why=_cap_str(t.why, cap_step))
            for t in traps[:1]
        )
        v_cmd = _cap_str(v_cmd, cap_step)
        tok = _measure_sealed_tokens(
            archetype=archetype,
            bottleneck=diagnosed_bottleneck,
            evidence=ev,
            act=act,
            traps=traps,
            verify_cmd=v_cmd,
        )
        cap_step //= 2

    return AdvisorPrescription(
        archetype=archetype,
        diagnosed_bottleneck=diagnosed_bottleneck,
        evidence_numbers=ev,
        do_this_next=act,
        blocked_traps=traps,
        verify_command=v_cmd,
        token_estimate=tok,
    )


def check_second_verifier(
    observations: Iterable[Any],
    *,
    fp_fn_ratio: float = 1.0,
    threshold_c1: float = 0.5,
    threshold_c2: float = 0.5,
    latency_c1_ms: float = 10.0,
    latency_c2_ms: float = 10.0,
    latency_cost_per_ms: float = 0.0,
    max_extra_latency_ms: float | None = None,
    min_net_gain: float = 0.0,
    proposed_mode: str = "auto",
    n_resamples: int = 1000,
    seed: int = 17,
    include_full_report: bool = False,
    verify_command: str = "python3 -m workshop advise ratchet --before c1_preds.json --after cascade_preds.json",
) -> dict[str, Any]:
    """Audit whether a proposed second verifier adds independent evidence or wastes latency."""
    report = evaluate_second_check(
        observations,
        threshold_c1=threshold_c1,
        threshold_c2=threshold_c2,
        fp_fn_ratio=fp_fn_ratio,
        latency_c1_ms=latency_c1_ms,
        latency_c2_ms=latency_c2_ms,
        latency_cost_per_ms=latency_cost_per_ms,
        max_extra_latency_ms=max_extra_latency_ms,
        min_net_gain=min_net_gain,
        proposed_mode=proposed_mode,
        n_resamples=n_resamples,
        seed=seed,
    )
    corr = report.correlation
    info = report.information
    rho_err = round(corr.conditional_error_overlap or 0.0, 4)
    phi = round(corr.error_phi_correlation or 0.0, 4)
    cmi = round(info.cmi_y_c2_given_c1, 4)

    selected_pt = next(p for p in report.frontier.policies if p.policy == report.selected_policy)
    and_pt = next(p for p in report.frontier.policies if p.policy == "AND_GATE")
    or_pt = next(p for p in report.frontier.policies if p.policy == "OR_ESCALATE")

    if report.verdict == VERDICT_REDUNDANT_DROP:
        bottleneck = "REDUNDANT_SECOND_CHECK"
        action = NextStepAction(
            action="Drop correlated second judge (keep C1_ONLY) or replace C2 with an orthogonal deterministic invariant check.",
            cli_command="python3 -m workshop advise second-check --input paired_checks.jsonl",
            python_call="evaluate_second_check(rows, fp_fn_ratio=" + f"{fp_fn_ratio:.3g})",
        )
        traps = (
            BlockedTrap(
                "DO_NOT_STACK_CORRELATED_SECOND_JUDGE",
                f"Error overlap rho_err={rho_err} (CMI={cmi} bits) shares C1 blind spots while burning +{latency_c2_ms:.1f}ms.",
            ),
            BlockedTrap(
                "DO_NOT_ASSUME_INDEPENDENT_ERROR_PRODUCT",
                f"Joint error is {corr.empirical_joint_error:.3f} vs naive err1*err2={corr.naive_independent_joint_error:.3f}.",
            ),
        )
    elif report.verdict == VERDICT_HARMFUL_VETO:
        bottleneck = "HARMFUL_SECOND_CHECK"
        action = NextStepAction(
            action="Veto C2 immediately (keep C1_ONLY); C2 breaks more valid C1 calls than it rescues.",
            cli_command="python3 -m workshop advise second-check --input paired_checks.jsonl",
            python_call="evaluate_second_check(rows, fp_fn_ratio=" + f"{fp_fn_ratio:.3g})",
        )
        traps = (
            BlockedTrap(
                "DO_NOT_DEPLOY_OVERSTRICT_VETO_JUDGE",
                f"AND gain={and_pt.cost_gain_vs_c1:+.4f} and OR gain={or_pt.cost_gain_vs_c1:+.4f} both degrade C1.",
            ),
        )
    elif report.verdict == VERDICT_ADD_AND_GATE:
        bottleneck = "SECOND_CHECK_AND_GATE_READY"
        action = NextStepAction(
            action="Invoke C2 selectively only when C1 predicts positive (AND_GATE) to filter costly false positives.",
            cli_command="python3 -m workshop advise ratchet --before c1.jsonl --after and_gate.jsonl",
            python_call="c1_hat and c2_hat  # selective AND_GATE on C1 positives",
        )
        traps = (
            BlockedTrap(
                "DO_NOT_RUN_C2_UNCONDITIONALLY_ON_C1_NEGATIVES",
                f"Selective invocation runs C2 on {and_pt.invocation_rate_c2:.1%} of traffic (+{and_pt.extra_latency_ms:.2f}ms).",
            ),
        )
    else:
        bottleneck = "SECOND_CHECK_OR_ESCALATE_READY"
        action = NextStepAction(
            action="Invoke C2 selectively only on C1 rejections (OR_ESCALATE) to rescue costly false negatives.",
            cli_command="python3 -m workshop advise ratchet --before c1.jsonl --after or_escalate.jsonl",
            python_call="c1_hat or c2_hat  # selective OR_ESCALATE on C1 negatives",
        )
        traps = (
            BlockedTrap(
                "DO_NOT_USE_AND_GATE_UNDER_HIGH_FN_COST",
                f"OR_ESCALATE gains {or_pt.cost_gain_vs_c1:+.4f} vs AND_GATE {and_pt.cost_gain_vs_c1:+.4f}.",
            ),
        )

    evidence = {
        "verdict": report.verdict,
        "selected_policy": report.selected_policy,
        "conditional_error_overlap": rho_err,
        "error_phi_correlation": phi,
        "cmi_bits": cmi,
        "cost_gain_vs_c1": round(selected_pt.cost_gain_vs_c1, 5),
        "extra_latency_ms": round(selected_pt.extra_latency_ms, 3),
    }
    rx = _seal_prescription(
        archetype=ARCHETYPE_CORRELATED_VERIFIER_CASCADE,
        diagnosed_bottleneck=bottleneck,
        evidence_numbers=evidence,
        action=action,
        blocked_traps=traps,
        verify_command=verify_command,
    )
    out = rx.to_dict()
    if include_full_report:
        out["second_check_report"] = report.to_dict()
    return out


def prescribe_next_step(
    intake_or_records: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    fp_cost: float | None = None,
    fn_cost: float | None = None,
    solve_threshold: float | None = None,
    hard_slice: str | None = None,
    empirical_coverage: float | None = None,
    target_coverage: float | None = None,
    latency_budget_ms: float | None = None,
    current_latency_ms: float | None = None,
    retention_floor: float = 0.95,
    max_forgetting_rate: float = 0.05,
    ratchet_path: str | Path | None = None,
) -> AdvisorPrescription:
    """Run the deterministic Workshop diagnostic tree and emit a < 400-token prescription."""
    intake_dict: dict[str, Any]
    if isinstance(intake_or_records, Mapping):
        intake_dict = dict(intake_or_records)
    elif isinstance(intake_or_records, Sequence) and not isinstance(intake_or_records, (str, bytes)):
        intake_dict = {"sample_records": list(intake_or_records)}
    else:
        raise ValueError("intake_or_records must be a problem dict or a sequence of record dicts")

    if fp_cost is not None or fn_cost is not None:
        base_costs = dict(intake_dict.get("mistake_costs") or {})
        if fp_cost is not None:
            base_costs["fp_cost"] = fp_cost
        if fn_cost is not None:
            base_costs["fn_cost"] = fn_cost
        intake_dict["mistake_costs"] = base_costs
    if latency_budget_ms is not None:
        intake_dict["latency_budget_ms"] = latency_budget_ms
    if current_latency_ms is not None:
        intake_dict["current_latency_ms"] = current_latency_ms

    ratchet_name = _cap_str(Path(ratchet_path).name, 36) if ratchet_path else ""
    ratchet_flag = f" --ratchet {ratchet_name}" if ratchet_name else ""
    verify_cmd = f"python3 -m workshop advise ratchet --before before.json --after after.json{ratchet_flag}"

    # Pre-Gate A: Seed-drift / uncoupled draw audit when draw inventories are supplied.
    draw_audit = intake_dict.get("draw_audit")
    if isinstance(draw_audit, Mapping):
        rx_draw = _diagnose_draw_coupling_trap(draw_audit, verify_cmd=verify_cmd)
        if rx_draw is not None:
            return rx_draw

    # Pre-Gate B: Pipeline ceiling / scaling saturation audit when explicitly supplied.
    pipeline_traces = intake_dict.get("pipeline_traces")
    if isinstance(pipeline_traces, Sequence) and len(pipeline_traces) > 0:
        tgt_acc = float(intake_dict.get("target_accuracy", 0.95))
        ceil_rep = diagnose_pipeline_ceiling(list(pipeline_traces), target_accuracy=tgt_acc)
        worst_stage = min(ceil_rep.stages, key=lambda s: s.attainable_accuracy)
        if ceil_rep.target_mathematically_impossible or worst_stage.attainable_accuracy + 1e-9 < tgt_acc:
            rescue_fields = (
                list(ceil_rep.top_field_rescues[0].fields)
                if ceil_rep.top_field_rescues
                else []
            )
            rescue_str = _cap_str(", ".join(rescue_fields) if rescue_fields else "causal state", 36)
            st_label = _cap_str(worst_stage.stage_name, 28)
            return _seal_prescription(
                archetype=ARCHETYPE_K_ROLLOUT_POSTTRAINING,
                diagnosed_bottleneck="FEATURE_CEILING_SATURATED",
                evidence_numbers={
                    "bottleneck_stage": ceil_rep.bottleneck_stage or worst_stage.stage_name,
                    "upper_bound_accuracy": round(worst_stage.attainable_accuracy, 4),
                    "target_accuracy": round(tgt_acc, 4),
                    "rescue_fields": ",".join(rescue_fields) if rescue_fields else "upstream_context",
                },
                action=NextStepAction(
                    action=f"Plumb missing upstream field(s) ({rescue_str}) into {st_label} before fitting weights.",
                    cli_command=f"python3 -m workshop ceiling traces.jsonl --target-accuracy {tgt_acc:.2f} --format text",
                    python_call="diagnose_pipeline_ceiling(traces, target_accuracy=" + f"{tgt_acc:.2f})",
                ),
                blocked_traps=(
                    BlockedTrap(
                        "DO_NOT_TRAIN_LARGER_MODEL_ON_COLLAPSED_FEATURES",
                        f"Identical stage inputs map to conflicting labels; Bayes ceiling is {worst_stage.attainable_accuracy:.3f} < {tgt_acc:.3f}.",
                    ),
                ),
                verify_command=verify_cmd,
            )

    scaling_rungs = intake_dict.get("scaling_rungs")
    if isinstance(scaling_rungs, Sequence) and len(scaling_rungs) >= 3:
        sf = fit_scaling_frontier(list(scaling_rungs))
        if sf.regime in ("FEATURE_CEILING_SATURATED", "SHIFT_DIVERGENCE_DETECTED"):
            return _seal_prescription(
                archetype=ARCHETYPE_K_ROLLOUT_POSTTRAINING,
                diagnosed_bottleneck=sf.regime,
                evidence_numbers={
                    "current_loss": round(sf.current_loss, 4),
                    "asymptote_floor": round(sf.asymptote_floor, 4),
                    "gain_next_2x": round(sf.marginal_gain_next_doubling, 4),
                },
                action=NextStepAction(
                    action="Stop scaling IID epochs/data; enrich causal input state or add hard-slice counterfactuals.",
                    cli_command="python3 -m workshop ceiling traces.jsonl --target-accuracy 0.95 --format text",
                    python_call="fit_scaling_frontier(rungs)",
                ),
                blocked_traps=(
                    BlockedTrap(
                        "DO_NOT_DOUBLE_COMPUTE_AT_ASYMPTOTE_FLOOR",
                        f"2x scale yields only {sf.marginal_gain_next_doubling:.4f} loss drop above floor {sf.asymptote_floor:.4f}.",
                    ),
                ),
                verify_command=verify_cmd,
            )

    gen: GeneralizedProblemReport = generalize_problem(intake_dict)

    # Gate 1: Active cross-split group leakage overrides every downstream metric.
    if gen.group_leakage.active_split_leakage:
        leak_cnt = len(gen.group_leakage.leaking_group_ids)
        grp_col = _cap_str(gen.group_leakage.group_field or "group_id", 28)
        return _seal_prescription(
            archetype=gen.archetype,
            diagnosed_bottleneck="GROUP_LEAKAGE_DETECTED",
            evidence_numbers={
                "group_field": grp_col,
                "leaking_group_count": leak_cnt,
                "unique_groups": gen.group_leakage.unique_groups,
                "total_rows": gen.row_count,
                "sample_leaking_id": _cap_str(gen.group_leakage.leaking_group_ids[0], 32),
            },
            action=NextStepAction(
                action=f"Invalidate current metrics and re-split train/val/holdout into pairwise-disjoint {grp_col!r} cohorts.",
                cli_command=f"python3 -m workshop posttrain manifest --group-key {grp_col} --out manifest.json",
                python_call="verify_zero_group_leakage(train_groups, val_groups, holdout_groups)",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_RANDOM_SPLIT_ROWS_WITH_REPEATED_GROUP_IDS",
                    f"{leak_cnt} {grp_col!r} group(s) appear in both train and eval, inflating scores via memorization.",
                ),
                BlockedTrap(
                    "DO_NOT_SELECT_CHECKPOINTS_ON_LEAKED_VAL",
                    "Nearest-neighbor group memorization collapses on genuinely unseen groups.",
                ),
            ),
            verify_command=verify_cmd,
        )

    # Gate 2: Dispatch by Canonical Decision Archetype.
    if gen.archetype == ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL:
        return _prescribe_sub_ms_kernel(gen, intake_dict=intake_dict, verify_cmd=verify_cmd)

    if gen.archetype == ARCHETYPE_CORRELATED_VERIFIER_CASCADE:
        lat1 = float(intake_dict.get("latency_c1_ms", 10.0))
        lat2 = float(intake_dict.get("latency_c2_ms", 10.0))
        max_extra = (
            max(0.0, gen.latency_budget_ms - lat1)
            if gen.latency_budget_ms is not None
            else None
        )
        res = check_second_verifier(
            gen.normalized_records,
            fp_fn_ratio=gen.fp_fn_ratio,
            latency_c1_ms=lat1,
            latency_c2_ms=lat2,
            max_extra_latency_ms=max_extra,
            verify_command=verify_cmd,
        )
        return AdvisorPrescription(
            archetype=res["archetype"],
            diagnosed_bottleneck=res["diagnosed_bottleneck"],
            evidence_numbers=res["evidence_numbers"],
            do_this_next=NextStepAction(**res["do_this_next"]),
            blocked_traps=tuple(BlockedTrap(**t) for t in res["blocked_traps"]),
            verify_command=res["verify_command"],
            token_estimate=res["token_estimate"],
        )

    if gen.archetype == ARCHETYPE_ASYMMETRIC_BINARY_DECISION:
        return _prescribe_asymmetric_binary(gen, verify_cmd=verify_cmd)

    if gen.archetype == ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT:
        return _prescribe_coordinate_displacement(gen, verify_cmd=verify_cmd)

    if gen.archetype == ARCHETYPE_DELAYED_OBSERVATION_FORECAST:
        return _prescribe_delayed_observation(gen, intake_dict=intake_dict, verify_cmd=verify_cmd)

    if gen.archetype == ARCHETYPE_REGIME_SHIFT_RETENTION:
        return _prescribe_regime_retention(
            gen,
            solve_threshold=solve_threshold if solve_threshold is not None else 0.5,
            retention_floor=retention_floor,
            max_forgetting_rate=max_forgetting_rate,
            verify_cmd=verify_cmd,
        )

    return _prescribe_k_rollout(
        gen,
        solve_threshold=solve_threshold,
        hard_slice=hard_slice,
        empirical_coverage=empirical_coverage,
        target_coverage=target_coverage,
        verify_cmd=verify_cmd,
    )


def _diagnose_draw_coupling_trap(
    draw_audit: Mapping[str, Any],
    *,
    verify_cmd: str,
) -> AdvisorPrescription | None:
    b_inv = draw_audit.get("before_inventory")
    a_inv = draw_audit.get("after_inventory")
    b_draws = draw_audit.get("before_draws")
    uncoupled_after = draw_audit.get("after_draws")
    seed = int(draw_audit.get("seed", 17))
    if not (b_inv and a_inv and b_draws):
        return None
    _, stats = couple_keyed_draws(b_inv, a_inv, b_draws, seed=seed)
    tv = float(stats["total_variation"])
    coupled_frac = stats["changed"] / max(1, stats["draws"])
    if uncoupled_after is not None and len(uncoupled_after) == len(b_draws):
        uncoupled_changed = sum(1 for x, y in zip(b_draws, uncoupled_after) if x != y)
        uncoupled_frac = uncoupled_changed / max(1, len(b_draws))
    else:
        uncoupled_frac = 0.0

    if uncoupled_frac > max(tv * 3.0, tv + 0.12):
        return _seal_prescription(
            archetype=ARCHETYPE_ASYMMETRIC_BINARY_DECISION,
            diagnosed_bottleneck="SEED_DRIFT_ABLATION_MIRAGE",
            evidence_numbers={
                "total_variation": round(tv, 4),
                "uncoupled_changed_fraction": round(uncoupled_frac, 4),
                "coupled_changed_fraction": round(coupled_frac, 4),
                "draw_count": len(b_draws),
            },
            action=NextStepAction(
                action="Pair revised training draws by stable (ID, fingerprint, weight) via couple_keyed_draws and replay from identical initial weights.",
                cli_command="python3 -m workshop advise next-step --input draw_audit.json",
                python_call="couple_keyed_draws(before_inv, after_inv, before_draws, seed=17)",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_RESAMPLE_BATCH_INDICES_AFTER_ROW_EDITS",
                    f"Naive index re-seeding churned {uncoupled_frac:.1%} of draws for a {tv:.1%} edit, fabricating noise lift.",
                ),
            ),
            verify_command=verify_cmd,
        )
    return None


def _prescribe_sub_ms_kernel(
    gen: GeneralizedProblemReport,
    *,
    intake_dict: Mapping[str, Any],
    verify_cmd: str,
) -> AdvisorPrescription:
    budget_ms = gen.latency_budget_ms if gen.latency_budget_ms is not None else 0.20
    cur_ms = gen.current_latency_ms
    if cur_ms is None or cur_ms > budget_ms:
        return _seal_prescription(
            archetype=ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL,
            diagnosed_bottleneck="NATIVE_KERNEL_LATENCY_BREACH",
            evidence_numbers={
                "current_latency_ms": round(cur_ms, 4) if cur_ms is not None else None,
                "latency_budget_ms": round(budget_ms, 4),
                "required_speedup_x": round(cur_ms / budget_ms, 2) if cur_ms is not None else None,
                "parity_atol": 1e-12,
            },
            action=NextStepAction(
                action="Compile specialist weights into a 64B-aligned clang -O3 C11/C99 shared library and enforce <=1e-12 float64 parity.",
                cli_command="python3 -m workshop native-foundry compile specialist.safetensors --out-dir dist_kernel/ --verify",
                python_call="compile_advisor_edge_bundle(bundle_kind='native_c_kernel', out_dir='dist_kernel')",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_MICRO_OPTIMIZE_PURE_PYTHON_LOOPS_FOR_SUB_MS_SLA",
                    f"Python interpreter dispatch ({cur_ms or 25.0}ms) cannot reliably meet {budget_ms}ms ({budget_ms * 1000:.0f}us).",
                ),
                BlockedTrap(
                    "DO_NOT_SHIP_UNVERIFIED_APPROXIMATE_C_CODE",
                    "Require <=1e-12 float64 parity + 20-point FFI bounds checks so decision boundaries never drift.",
                ),
            ),
            verify_command=verify_cmd,
        )

    return _seal_prescription(
        archetype=ARCHETYPE_SUB_MILLISECOND_EDGE_KERNEL,
        diagnosed_bottleneck="FRONTIER_READY",
        evidence_numbers={
            "current_latency_ms": round(cur_ms, 4),
            "latency_budget_ms": round(budget_ms, 4),
        },
        action=NextStepAction(
            action="Latency and parity clear sub-millisecond gates; seal contract-lock bundle.",
            cli_command="python3 -m workshop native-foundry verify specialist.safetensors --kernel-dir dist_kernel/",
            python_call="verify_native_parity(spec, compiled, atol=1e-12)",
        ),
        blocked_traps=(
            BlockedTrap(
                "DO_NOT_SKIP_FFI_BOUNDS_AUDIT",
                "Keep <PREFIX>_DISABLE_NATIVE=1 fallback and thread-local arena checks enabled.",
            ),
        ),
        verify_command=verify_cmd,
    )


def _prescribe_asymmetric_binary(
    gen: GeneralizedProblemReport,
    *,
    verify_cmd: str,
) -> AdvisorPrescription:
    t_star = gen.bayes_operating_threshold
    if "MISSING_BASELINE_PROBABILITY_COLUMN" in gen.missing_baselines:
        return _seal_prescription(
            archetype=ARCHETYPE_ASYMMETRIC_BINARY_DECISION,
            diagnosed_bottleneck="MISSING_BASELINE_COMPARISON",
            evidence_numbers={
                "row_count": gen.row_count,
                "fp_fn_ratio": round(gen.fp_fn_ratio, 4),
                "operating_threshold": round(t_star, 4),
            },
            action=NextStepAction(
                action=f"Record a deterministic majority/rule baseline probability column before evaluating candidate probabilities at t*={t_star:.3f}.",
                cli_command=f"python3 -m workshop advise next-step --input records.json --fp-cost {gen.fp_cost} --fn-cost {gen.fn_cost}",
                python_call=f"decision_cost.compare(rows, thresholds=({t_star:.4f},))",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_PROMOTE_SINGLE_MODEL_BRIER_WITHOUT_BASELINE",
                    "Raw Brier or 0.5-cutoff accuracy hides asymmetric FP/FN boundary regressions.",
                ),
            ),
            verify_command=verify_cmd,
        )

    cost_rows = [
        [int(r["y"]), float(r["baseline_prob"]), float(r["candidate_prob"])]
        for r in gen.normalized_records
    ]
    comp = decision_cost.compare(cost_rows, thresholds=(t_star,))
    pt = comp["points"][0]
    w_lo = round(max(0.01, t_star - 0.05), 4)
    w_hi = round(min(0.99, t_star + 0.05), 4)
    win = decision_cost.window(cost_rows, low=w_lo, high=w_hi)

    base_brier = float(comp["baseline_brier"])
    cand_brier = float(comp["candidate_brier"])
    brier_delta = cand_brier - base_brier
    base_cost = float(pt["baseline_cost"])
    cand_cost = float(pt["candidate_cost"])
    cost_gain = float(pt["gain"])
    win_worst = float(win["worst"])

    if brier_delta < -1e-9 and (cost_gain < -1e-9 or win_worst < -1e-9):
        return _seal_prescription(
            archetype=ARCHETYPE_ASYMMETRIC_BINARY_DECISION,
            diagnosed_bottleneck="BRIER_VS_COST_MISMATCH",
            evidence_numbers={
                "baseline_brier": round(base_brier, 5),
                "candidate_brier": round(cand_brier, 5),
                "operating_threshold": round(t_star, 4),
                "baseline_cost": round(base_cost, 5),
                "candidate_cost": round(cand_cost, 5),
                "cost_gain": round(cost_gain, 5),
                "window_worst_gain": round(win_worst, 5),
                "broken_calls": int(pt["broken"]),
                "fixed_calls": int(pt["fixed"]),
            },
            action=NextStepAction(
                action=f"Reject Brier-only checkpoint; recalibrate or fit cost-weighted objective around operating cutoff t*={t_star:.3f}.",
                cli_command=f"python3 -m workshop advise ratchet --before before.json --after after.json --fp-cost {gen.fp_cost} --fn-cost {gen.fn_cost}",
                python_call=f"decision_cost.window(rows, low={w_lo}, high={w_hi})",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_PROMOTE_LOWER_BRIER_WHEN_OPERATING_COST_WORSENED",
                    f"Brier dropped {brier_delta:+.4f} on easy cases while breaking {pt['broken']} calls across cutoff t*={t_star:.2f}.",
                ),
                BlockedTrap(
                    "DO_NOT_EVALUATE_AT_0_50_CUTOFF",
                    f"FP/FN ratio {gen.fp_fn_ratio:.2f} places Bayes decision boundary at t*={t_star:.2f}, not 0.50.",
                ),
            ),
            verify_command=verify_cmd,
        )

    if cost_gain <= 0.0:
        return _seal_prescription(
            archetype=ARCHETYPE_ASYMMETRIC_BINARY_DECISION,
            diagnosed_bottleneck="ASYMMETRIC_COST_REGRESSION",
            evidence_numbers={
                "operating_threshold": round(t_star, 4),
                "baseline_cost": round(base_cost, 5),
                "candidate_cost": round(cand_cost, 5),
                "cost_gain": round(cost_gain, 5),
                "broken_calls": int(pt["broken"]),
            },
            action=NextStepAction(
                action=f"Keep baseline model; inspect {pt['broken']} broken boundary cases near t*={t_star:.3f} and recalibrate on group-disjoint data.",
                cli_command=f"python3 -m workshop advise ratchet --before before.json --after after.json --fp-cost {gen.fp_cost} --fn-cost {gen.fn_cost}",
                python_call=f"decision_cost.compare(rows, thresholds=({t_star:.4f},))",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_TUNE_CUTOFF_ON_EVALUATION_ROWS",
                    "Post-hoc threshold fishing overfits jump boundaries; freeze t* = fp_cost / (fp_cost + fn_cost).",
                ),
            ),
            verify_command=verify_cmd,
        )

    return _seal_prescription(
        archetype=ARCHETYPE_ASYMMETRIC_BINARY_DECISION,
        diagnosed_bottleneck="FRONTIER_READY",
        evidence_numbers={
            "operating_threshold": round(t_star, 4),
            "baseline_cost": round(base_cost, 5),
            "candidate_cost": round(cand_cost, 5),
            "cost_gain": round(cost_gain, 5),
            "window_worst_gain": round(win_worst, 5),
            "fixed_calls": int(pt["fixed"]),
            "broken_calls": int(pt["broken"]),
        },
        action=NextStepAction(
            action="Candidate lowers asymmetric decision cost across the operating window; lock ratification via ratchet_compare.",
            cli_command=verify_cmd,
            python_call=f"ratchet_compare(before, after, fp_cost={gen.fp_cost}, fn_cost={gen.fn_cost})",
        ),
        blocked_traps=(
            BlockedTrap(
                "DO_NOT_REUSE_HOLDOUT_FOR_FURTHER_TUNING",
                "Record single evaluation read and deploy with pre-commit calibration drift monitoring.",
            ),
        ),
        verify_command=verify_cmd,
    )


def _prescribe_coordinate_displacement(
    gen: GeneralizedProblemReport,
    *,
    verify_cmd: str,
) -> AdvisorPrescription:
    naive_triggers = 0
    verified_triggers = 0
    ambiguous_jitter = 0
    for rec in gen.normalized_records:
        p0, p1 = rec["earlier"], rec["later"]
        dt = float(rec["elapsed"])
        cutoff = float(rec["threshold"])
        naive_speed = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / dt
        res = displacement.bounds(
            p0,
            p1,
            earlier_error=rec["earlier_error"],
            later_error=rec["later_error"],
            elapsed=dt,
            threshold=cutoff,
        )
        if naive_speed >= cutoff:
            naive_triggers += 1
            if res["verdict"] == "at_least":
                verified_triggers += 1
            else:
                ambiguous_jitter += 1

    jitter_share = ambiguous_jitter / max(1, naive_triggers)
    if ambiguous_jitter > 0 and jitter_share >= 0.15:
        return _seal_prescription(
            archetype=ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT,
            diagnosed_bottleneck="SENSOR_JITTER_DOMINATES_SIGNAL",
            evidence_numbers={
                "total_intervals": gen.row_count,
                "naive_triggers": naive_triggers,
                "verified_at_least": verified_triggers,
                "ambiguous_jitter_triggers": ambiguous_jitter,
                "false_jitter_fraction": round(jitter_share, 4),
            },
            action=NextStepAction(
                action="Gate motion/drift alerts strictly on displacement.bounds(...)[verdict == 'at_least'] or widen elapsed window dt.",
                cli_command="python3 -m workshop advise next-step --input coordinate_rows.json",
                python_call="displacement.bounds(earlier, later, earlier_error=e1, later_error=e2, elapsed=dt, threshold=cutoff)",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_DIFFERENTIATE_RAW_NOISY_COORDINATES",
                    f"{ambiguous_jitter}/{naive_triggers} apparent triggers lie inside position error envelopes (lower bound < threshold).",
                ),
                BlockedTrap(
                    "DO_NOT_TRAIN_CLASSIFIER_ON_UNVERIFIED_JITTER_LABELS",
                    "Labeling 'unknown'-verdict sensor jitter as positive drift bakes measurement noise into weights.",
                ),
            ),
            verify_command=verify_cmd,
        )

    return _seal_prescription(
        archetype=ARCHETYPE_NOISY_COORDINATE_DISPLACEMENT,
        diagnosed_bottleneck="FRONTIER_READY",
        evidence_numbers={
            "total_intervals": gen.row_count,
            "verified_at_least": verified_triggers,
            "ambiguous_jitter_triggers": ambiguous_jitter,
        },
        action=NextStepAction(
            action="Displacement bounds cleanly separate physical movement from position error; lock outward-rounded interval guard.",
            cli_command=verify_cmd,
            python_call="displacement.bounds(earlier, later, earlier_error=e1, later_error=e2, elapsed=dt, threshold=cutoff)",
        ),
        blocked_traps=(
            BlockedTrap(
                "DO_NOT_INTERPOLATE_UNOBSERVED_MIDPOINT_PATHS",
                "Endpoint bounds prove chord rate only; intervening excursions require higher-rate sampling.",
            ),
        ),
        verify_command=verify_cmd,
    )


def _prescribe_delayed_observation(
    gen: GeneralizedProblemReport,
    *,
    intake_dict: Mapping[str, Any],
    verify_cmd: str,
) -> AdvisorPrescription:
    if all(k in intake_dict for k in ("inventory", "forecasts", "answers")):
        rep = observation_value.compare(
            list(intake_dict["inventory"]),
            list(intake_dict["forecasts"]),
            list(intake_dict["answers"]),
            radius=float(intake_dict.get("radius", 1.0)),
            min_groups=int(intake_dict.get("min_groups", 2)),
            min_cases=int(intake_dict.get("min_cases", 4)),
            draws=int(intake_dict.get("draws", 400)),
            seed=int(intake_dict.get("seed", 17)),
        )
        all_grp = rep["all"]["grouped"]
        wait_gain = float(all_grp["waiting"]["gain"])
        learn_gain = float(all_grp["learning"]["gain"])
        status = rep["available"]["status"]
    else:
        e_losses = [float(r.get("early_loss", 1.0)) for r in gen.normalized_records]
        s_losses = [float(r.get("simple_loss", r.get("early_loss", 1.0))) for r in gen.normalized_records]
        l_losses = [float(r.get("learned_loss", r.get("late_loss", s_losses[0]))) for r in gen.normalized_records]
        n = max(1, len(gen.normalized_records))
        wait_gain = (sum(e_losses) - sum(s_losses)) / n
        learn_gain = (sum(s_losses) - sum(l_losses)) / n
        status = "observed" if gen.group_leakage.unique_groups >= 4 or n >= 8 else "insufficient"

    if status != "observed":
        return _seal_prescription(
            archetype=ARCHETYPE_DELAYED_OBSERVATION_FORECAST,
            diagnosed_bottleneck="INSUFFICIENT_DELAYED_SUPPORT",
            evidence_numbers={
                "status": status,
                "waiting_gain": round(wait_gain, 4),
                "learning_gain": round(learn_gain, 4),
            },
            action=NextStepAction(
                action="Collect >=8 disjoint groups with matched late observation clocks before fitting a delayed forecast model.",
                cli_command="python3 -m workshop.observation_value inventory.jsonl forecasts.jsonl answers.jsonl --radius 1.0",
                python_call="observation_value.compare(inventory, forecasts, answers, radius=1.0)",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_CREDIT_LEARNED_MODEL_FOR_LATER_OBSERVATION_CLOCK",
                    "Compare learned late forecast strictly against a simple rule evaluated at the exact same late clock.",
                ),
            ),
            verify_command=verify_cmd,
        )

    if learn_gain <= 0.0:
        return _seal_prescription(
            archetype=ARCHETYPE_DELAYED_OBSERVATION_FORECAST,
            diagnosed_bottleneck="SIMPLE_LATE_RULE_BEATS_LEARNED",
            evidence_numbers={
                "waiting_gain": round(wait_gain, 4),
                "learning_gain": round(learn_gain, 4),
            },
            action=NextStepAction(
                action="Ship the zero-weight simple late rule (with early fallback when unavailable); skip learned model complexity.",
                cli_command="python3 -m workshop.observation_value inventory.jsonl forecasts.jsonl answers.jsonl --radius 1.0",
                python_call="observation_value.compare(inventory, forecasts, answers, radius=1.0)",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_CONFLATE_WAITING_GAIN_WITH_MODEL_SKILL",
                    f"Waiting saved {wait_gain:+.4f}, whereas learned vs simple at matched clock gained {learn_gain:+.4f}.",
                ),
            ),
            verify_command=verify_cmd,
        )

    return _seal_prescription(
        archetype=ARCHETYPE_DELAYED_OBSERVATION_FORECAST,
        diagnosed_bottleneck="FRONTIER_READY",
        evidence_numbers={
            "waiting_gain": round(wait_gain, 4),
            "learning_gain": round(learn_gain, 4),
        },
        action=NextStepAction(
            action="Learned delayed forecast beats time-matched simple baseline; verify unavailable-observation fallback slice via ratchet.",
            cli_command=verify_cmd,
            python_call="observation_value.compare(inventory, forecasts, answers, radius=1.0)",
        ),
        blocked_traps=(
            BlockedTrap(
                "DO_NOT_OMIT_UNAVAILABLE_FALLBACK_CASES_FROM_DENOMINATOR",
                "Score the complete held panel including cases where late readings missed the deadline.",
            ),
        ),
        verify_command=verify_cmd,
    )


def _prescribe_regime_retention(
    gen: GeneralizedProblemReport,
    *,
    solve_threshold: float,
    retention_floor: float,
    max_forgetting_rate: float,
    verify_cmd: str,
) -> AdvisorPrescription:
    before_rows = [
        {"case_id": r["case_id"], "selected_loss": r["before_loss"], "slices": r["slices"]}
        for r in gen.normalized_records
    ]
    after_rows = [
        {"case_id": r["case_id"], "selected_loss": r["after_loss"], "slices": r["slices"]}
        for r in gen.normalized_records
    ]
    mean_before = sum(float(r["before_loss"]) for r in gen.normalized_records) / max(1, len(gen.normalized_records))
    mean_after = sum(float(r["after_loss"]) for r in gen.normalized_records) / max(1, len(gen.normalized_records))
    plan = solve_zero_forgetting_replay_mix(
        before_rows,
        after_rows,
        retention_floor=retention_floor,
        solve_threshold=solve_threshold,
    )
    if not plan.retention_gate_passed or plan.forgotten_rate > max_forgetting_rate:
        return _seal_prescription(
            archetype=ARCHETYPE_REGIME_SHIFT_RETENTION,
            diagnosed_bottleneck="CATASTROPHIC_FORGETTING_REGRESSION",
            evidence_numbers={
                "empirical_retention": round(plan.empirical_retention, 4),
                "retention_floor": round(retention_floor, 4),
                "forgotten_rate": round(plan.forgotten_rate, 4),
                "newly_solved_rate": round(plan.newly_solved_rate, 4),
                "clean_replay_weight": round(plan.clean_replay_weight, 4),
                "hard_slice_weight": round(plan.hard_slice_weight, 4),
            },
            action=NextStepAction(
                action=(
                    f"Revert slice-only fine-tune; retrain with bounded replay mix "
                    f"(clean={plan.clean_replay_weight:.2f}, hard={plan.hard_slice_weight:.2f}, "
                    f"cf_pairs={plan.counterfactual_pair_weight:.2f}, dropout={plan.modality_dropout_p:.2f})."
                ),
                cli_command=f"python3 -m workshop posttrain replay-mix before.jsonl after_probe.jsonl --retention-floor {retention_floor:.2f}",
                python_call=f"solve_zero_forgetting_replay_mix(before, after, retention_floor={retention_floor:.2f})",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_ACCEPT_AVERAGE_GAIN_THAT_ERASES_CLEAN_CASES",
                    f"Probe forgot {len(plan.forgotten_case_ids)} prior solved cases ({plan.forgotten_rate:.1%} > {max_forgetting_rate:.1%} limit).",
                ),
                BlockedTrap(
                    "DO_NOT_FINE_TUNE_100_PERCENT_ON_HARD_SLICE",
                    "Exclusive shifted-slice updates overwrite nominal representations without clean anchor replay.",
                ),
            ),
            verify_command=verify_cmd,
        )

    if plan.newly_solved_rate <= 0.0 and mean_after >= mean_before - 1e-12:
        return _seal_prescription(
            archetype=ARCHETYPE_REGIME_SHIFT_RETENTION,
            diagnosed_bottleneck=REGIME_CAPABILITY_DEFICIT,
            evidence_numbers={
                "before_mean_loss": round(mean_before, 4),
                "after_mean_loss": round(mean_after, 4),
                "newly_solved_rate": round(plan.newly_solved_rate, 4),
            },
            action=NextStepAction(
                action="Keep baseline checkpoint; probe solved zero new cases and failed to reduce mean loss — enrich state features or SFT anchors.",
                cli_command="python3 -m workshop ceiling traces.jsonl --target-accuracy 0.95 --format text",
                python_call="ratchet_compare(before, after)",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_PROMOTE_ZERO_PLASTICITY_PROBE",
                    f"Mean loss moved from {mean_before:.4f} to {mean_after:.4f} with 0 newly solved cases.",
                ),
            ),
            verify_command=verify_cmd,
        )

    return _seal_prescription(
        archetype=ARCHETYPE_REGIME_SHIFT_RETENTION,
        diagnosed_bottleneck="FRONTIER_READY",
        evidence_numbers={
            "empirical_retention": round(plan.empirical_retention, 4),
            "forgotten_rate": round(plan.forgotten_rate, 4),
            "newly_solved_rate": round(plan.newly_solved_rate, 4),
        },
        action=NextStepAction(
            action="Retention floor and hard-slice plasticity both pass; ratify checkpoint via ratchet_compare.",
            cli_command=verify_cmd,
            python_call="ratchet_compare(before, after)",
        ),
        blocked_traps=(
            BlockedTrap(
                "DO_NOT_DROP_REPLAY_ANCHORS_IN_SUBSEQUENT_STAGES",
                "Maintain clean anchor mixture across any follow-up RL or distillation pass.",
            ),
        ),
        verify_command=verify_cmd,
    )


def _prescribe_k_rollout(
    gen: GeneralizedProblemReport,
    *,
    solve_threshold: float | None,
    hard_slice: str | None,
    empirical_coverage: float | None,
    target_coverage: float | None,
    verify_cmd: str,
) -> AdvisorPrescription:
    inferred_hard = hard_slice
    if inferred_hard is None:
        all_tags: set[str] = set()
        for r in gen.normalized_records:
            all_tags.update(r.get("slices", ()))
        for candidate_tag in sorted(all_tags):
            if any(k in candidate_tag.lower() for k in ("hard", "shift", "disguise", "ood", "adverse", "reverse")):
                inferred_hard = candidate_tag
                break

    max_len = max(len(r["candidate_losses"]) for r in gen.normalized_records)
    ks = tuple(sorted({k for k in (1, 2, 4, 8, max_len) if 1 <= k <= max_len}))
    diag = diagnose_posttrain_bottleneck(
        gen.normalized_records,
        k_values=ks,
        solve_threshold=solve_threshold,
        hard_slice=inferred_hard,
        empirical_coverage=empirical_coverage,
        target_coverage=target_coverage,
    )
    curr = mine_counterfactual_curriculum(
        gen.normalized_records,
        hard_slices=(inferred_hard,) if inferred_hard else (),
        solve_threshold=solve_threshold,
    )

    if diag.regime == REGIME_CAPABILITY_DEFICIT:
        return _seal_prescription(
            archetype=ARCHETYPE_K_ROLLOUT_POSTTRAINING,
            diagnosed_bottleneck=REGIME_CAPABILITY_DEFICIT,
            evidence_numbers={
                "max_k": diag.max_k,
                "oracle_pass_at_k_loss": round(diag.oracle_pass_at_k_loss, 4),
                "oracle_pass_at_k_solve_rate": (
                    round(diag.oracle_pass_at_k_solve_rate, 4)
                    if diag.oracle_pass_at_k_solve_rate is not None
                    else None
                ),
                "selected_loss": round(diag.selected_loss, 4),
                "quarantined_zero_var_grpo_groups": len(curr.quarantined_grpo_groups),
            },
            action=NextStepAction(
                action="Audit representation ceiling and run domain SFT on expert demonstrations before any RL/DPO/GRPO.",
                cli_command="python3 -m workshop posttrain diagnose rollouts.jsonl",
                python_call="diagnose_posttrain_bottleneck(records)",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_RUN_GRPO_OR_DPO_ON_ZERO_GENERATOR_SUPPORT",
                    f"Pass@{diag.max_k} lacks valid solutions ({len(curr.quarantined_grpo_groups)}/{curr.total_records} zero-variance groups quarantined); RL sharpens noise.",
                ),
                BlockedTrap(
                    "DO_NOT_STACK_RERANKER_WHEN_ORACLE_IN_K_FAILS",
                    "No reranker can select an answer absent from all K rollouts.",
                ),
            ),
            verify_command=verify_cmd,
        )

    if diag.regime == REGIME_SELECTION_GAP:
        return _seal_prescription(
            archetype=ARCHETYPE_K_ROLLOUT_POSTTRAINING,
            diagnosed_bottleneck=REGIME_SELECTION_GAP,
            evidence_numbers={
                "max_k": diag.max_k,
                "oracle_pass_at_k_loss": round(diag.oracle_pass_at_k_loss, 4),
                "selected_loss": round(diag.selected_loss, 4),
                "remaining_selection_gap": round(diag.remaining_selection_gap, 4),
                "deceptive_dpo_pairs": len(curr.hard_negative_pairs),
                "active_grpo_groups": len(curr.grpo_advantage_groups),
            },
            action=NextStepAction(
                action="Mine deceptive Rank-0/Rank-1 near-miss pairs and variance-quarantined GRPO groups to close selection gap.",
                cli_command="python3 -m workshop posttrain curriculum rollouts.jsonl --min-margin 0.05 --out-dir curriculum_out/",
                python_call="mine_counterfactual_curriculum(records, min_margin=0.05)",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_UPSIZE_BASE_MODEL_WHEN_PASS_AT_K_ALREADY_SOLVES",
                    f"Generator already reaches {diag.oracle_pass_at_k_loss:.4f} at K={diag.max_k}; bottleneck is Top-1 ranking ({diag.selected_loss:.4f}).",
                ),
                BlockedTrap(
                    "DO_NOT_MINE_RANDOM_TAIL_DPO_NEGATIVES",
                    "Train against deceptive Rank-0/1 near-misses and quarantine zero-std GRPO groups.",
                ),
            ),
            verify_command=verify_cmd,
        )

    if diag.regime == REGIME_SLICE_BLINDSPOT:
        hs_short = _cap_str(str(diag.hard_slice or "hard_slice"), 28)
        return _seal_prescription(
            archetype=ARCHETYPE_K_ROLLOUT_POSTTRAINING,
            diagnosed_bottleneck=REGIME_SLICE_BLINDSPOT,
            evidence_numbers={
                "hard_slice": hs_short,
                "hard_slice_loss": round(diag.hard_slice_selected_loss or 0.0, 4),
                "reference_loss": round(diag.reference_selected_loss or 0.0, 4),
                "degradation_ratio": round(diag.hard_slice_degradation_ratio or 1.0, 3),
            },
            action=NextStepAction(
                action=f"Mine counterfactual anchors on {hs_short!r} bound with solve_zero_forgetting_replay_mix (>=0.98 retention).",
                cli_command=f"python3 -m workshop posttrain curriculum rollouts.jsonl --hard-slice {hs_short} --out-dir curriculum_out/",
                python_call=f"mine_counterfactual_curriculum(records, hard_slices=({hs_short!r},))",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_FINE_TUNE_EXCLUSIVELY_ON_HARD_SLICE",
                    "Unmixed hard-slice fine-tuning triggers catastrophic forgetting on clean nominal cases.",
                ),
            ),
            verify_command=verify_cmd,
        )

    if diag.regime == REGIME_CALIBRATION_DRIFT:
        alpha = round(max(0.01, min(0.50, 1.0 - float(diag.target_coverage or 0.90))), 3)
        return _seal_prescription(
            archetype=ARCHETYPE_K_ROLLOUT_POSTTRAINING,
            diagnosed_bottleneck=REGIME_CALIBRATION_DRIFT,
            evidence_numbers={
                "empirical_coverage": round(diag.empirical_coverage or 0.0, 4),
                "target_coverage": round(diag.target_coverage or 0.9, 4),
                "calibration_gap": round(diag.calibration_gap or 0.0, 4),
            },
            action=NextStepAction(
                action=f"Fit GroupSplitConformalSet(alpha={alpha}) on a group-disjoint calibration cohort.",
                cli_command=f"python3 -m workshop posttrain manifest --conformal-alpha {alpha:.2f} --out manifest.json",
                python_call=f"GroupSplitConformalSet(alpha={alpha}).fit(calibration_records)",
            ),
            blocked_traps=(
                BlockedTrap(
                    "DO_NOT_CALIBRATE_UNCERTAINTY_ON_TRAINING_GROUPS",
                    "In-sample temperature/quantile fitting severely undercovers unseen groups.",
                ),
            ),
            verify_command=verify_cmd,
        )

    if (
        gen.latency_budget_ms is not None
        and gen.latency_budget_ms <= 1.0
        and gen.current_latency_ms is not None
        and gen.current_latency_ms > gen.latency_budget_ms
    ):
        return _prescribe_sub_ms_kernel(gen, intake_dict={}, verify_cmd=verify_cmd)

    return _seal_prescription(
        archetype=ARCHETYPE_K_ROLLOUT_POSTTRAINING,
        diagnosed_bottleneck=REGIME_FRONTIER_READY,
        evidence_numbers={
            "max_k": diag.max_k,
            "selected_loss": round(diag.selected_loss, 4),
            "oracle_pass_at_k_loss": round(diag.oracle_pass_at_k_loss, 4),
        },
        action=NextStepAction(
            action="All capability, selection, slice, and calibration gates pass; compile edge kernel or #FAF8F4 pre-commit instrument.",
            cli_command="python3 -m workshop advise compile-bundle --kind precommit_instrument --out-dir dist_bundle/",
            python_call="compile_advisor_edge_bundle(bundle_kind='precommit_instrument', out_dir='dist_bundle')",
        ),
        blocked_traps=(
            BlockedTrap(
                "DO_NOT_UNLOCK_SEALED_HOLDOUT_REPEATEDLY",
                "Export edge bundle once and monitor live Fisher drift canaries.",
            ),
        ),
        verify_command=verify_cmd,
    )


def _extract_row_slices(rec: Mapping[str, Any]) -> list[str]:
    for key in ("slices", "slice", "regime"):
        if key in rec and rec[key] is not None:
            return normalize_slice_tags(rec[key])
    return []


def _extract_row_group_candidates(rec: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in rec.items():
        if v is None:
            continue
        k_str = str(k)
        if k_str.lower() in ("row_id", "rowid", "index", "idx", "case_id", "id"):
            continue
        if k_str == "group_id" or _GROUP_COL_RE.search(k_str.lower()):
            val = str(v).strip()
            if val:
                out[k_str] = val
    return out


def verify_panel_observations(reference, *panels) -> None:
    """Check scored cases against stable case IDs and labels when the dataset supplies them."""
    from workshop.problem_generalizer import open_split_rows

    available = open_split_rows(reference, training_only=False)
    if not available:
        raise ScopeMismatchError("Reserved cases cannot drive a development ratchet.")
    if not any("case_id" in row for row in reference):
        if len(available) != len(reference):
            raise ScopeMismatchError("Supply case_id to distinguish the scored cases from reserved rows.")
        return
    cases = {}
    for row in available:
        cid = str(row["case_id"]).strip() if row.get("case_id") is not None else ""
        if not cid or cid in cases:
            raise ScopeMismatchError("Dataset case_id must be present and unique.")
        cases[cid] = row
    for panel in panels:
        for row in panel or ():
            cid = str(row["case_id"]).strip() if row.get("case_id") is not None else ""
            if cid not in cases:
                raise ScopeMismatchError(f"Scored case {cid!r} is missing from the open dataset.")
            observed = cases[cid]
            label = observed.get("y", observed.get("label"))
            if label is not None and "y" in row and _try_binary_int(label) != _try_binary_int(row["y"]):
                raise ScopeMismatchError(f"Scored outcome differs from the dataset for {cid!r}.")
            groups = _extract_row_group_candidates(observed)
            if any(groups[key] != value for key, value in _extract_row_group_candidates(row).items() if key in groups):
                raise ScopeMismatchError(f"Group differs from the dataset for {cid!r}.")


def _reserved_panel(row: Mapping[str, Any]) -> bool:
    return any(key.lower() in _SPLIT_CANDIDATES and str(value).strip().lower() in HOLDOUT_SPLIT_LABELS
               for key, value in row.items())


def _extract_binary_prob(rec: Mapping[str, Any], keys: Sequence[str], cid: str, side: str) -> float:
    for k in keys:
        if k in rec and rec[k] is not None:
            val = rec[k]
            fval = (1.0 if val else 0.0) if isinstance(val, bool) else float(val)
            if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
                raise ValueError(f"case {cid!r} {side} probability {k!r}={val!r} must lie in [0, 1]")
            return fval
    raise ValueError(f"case {cid!r} missing {side} probability field among {list(keys)}")


def _extract_continuous_loss(rec: Mapping[str, Any], keys: Sequence[str], cid: str, side: str) -> float:
    for k in keys:
        if k in rec and rec[k] is not None:
            val = rec[k]
            if isinstance(val, bool):
                return 0.0 if val else 2.0
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError(f"case {cid!r} {side} loss {k!r} must be finite")
            return fval
    raise ValueError(f"case {cid!r} missing {side} loss field among {list(keys)}")


def _extract_ratchet_panel(
    before: Sequence[Mapping[str, Any]] | None,
    after: Sequence[Mapping[str, Any]],
    *,
    fp_cost: float,
    fn_cost: float,
    solve_threshold: float,
) -> dict[str, Any]:
    """Align before/after per-case records and compute binary-cost or continuous-loss metrics."""
    if not after:
        raise ValueError("after records must be non-empty")

    t_star = fp_cost / (fp_cost + fn_cost)
    combined_single_panel = before is None

    if combined_single_panel:
        aligned_pairs: list[tuple[str, Mapping[str, Any], Mapping[str, Any]]] = []
        seen_ids: set[str] = set()
        for idx, rec in enumerate(after):
            raw_cid = rec.get("case_id")
            cid = str(raw_cid).strip() if raw_cid is not None and str(raw_cid).strip() else f"case_{idx}"
            if cid in seen_ids:
                raise ValueError(f"duplicate case_id {cid!r} in records")
            seen_ids.add(cid)
            aligned_pairs.append((cid, rec, rec))
    else:
        b_map: dict[str, Mapping[str, Any]] = {}
        order: list[str] = []
        for idx, rec in enumerate(before):
            raw_cid = rec.get("case_id")
            cid = str(raw_cid).strip() if raw_cid is not None and str(raw_cid).strip() else f"case_{idx}"
            if cid in b_map:
                raise ValueError(f"duplicate case_id {cid!r} in before")
            b_map[cid] = rec
            order.append(cid)
        a_map: dict[str, Mapping[str, Any]] = {}
        for idx, rec in enumerate(after):
            raw_cid = rec.get("case_id")
            cid = str(raw_cid).strip() if raw_cid is not None and str(raw_cid).strip() else f"case_{idx}"
            if cid in a_map:
                raise ValueError(f"duplicate case_id {cid!r} in after")
            a_map[cid] = rec
        if set(b_map.keys()) != set(a_map.keys()):
            diff = sorted(set(b_map.keys()) ^ set(a_map.keys()))
            raise ValueError(f"before/after case_id mismatch ({len(diff)} rows): {diff[:5]}")
        aligned_pairs = [(cid, b_map[cid], a_map[cid]) for cid in order]

    first_b, first_a = aligned_pairs[0][1], aligned_pairs[0][2]
    binary_keys = ("prob", "candidate_prob", "p_new", "baseline_prob", "p_old", "alert", "prediction", "c_hat")
    loss_keys = ("selected_loss", "loss", "before_loss", "baseline_loss", "after_loss", "probe_loss")
    is_binary = (
        ("y" in first_b or "y" in first_a)
        and any(k in first_a for k in binary_keys)
        and not any(k in first_a for k in loss_keys)
    )

    # Check cross-split leakage across ALL group-like columns (group_id, scene_id, user_id, etc.)
    split_groups_by_col: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"train": set(), "val": set(), "holdout": set()}
    )
    for _, b_rec, a_rec in aligned_pairs:
        sp_raw = a_rec.get("split", b_rec.get("split"))
        if sp_raw is None:
            continue
        sp = str(sp_raw).strip().lower()
        bucket = (
            "train"
            if sp in TRAIN_SPLIT_LABELS
            else ("val" if sp in VAL_SPLIT_LABELS else ("holdout" if sp in HOLDOUT_SPLIT_LABELS else ""))
        )
        if not bucket:
            continue
        merged_groups = {**_extract_row_group_candidates(b_rec), **_extract_row_group_candidates(a_rec)}
        for gcol, gval in merged_groups.items():
            split_groups_by_col[gcol][bucket].add(gval)

    active_leak = False
    for buckets in split_groups_by_col.values():
        if (
            (buckets["train"] & buckets["val"])
            | (buckets["train"] & buckets["holdout"])
            | (buckets["val"] & buckets["holdout"])
        ):
            active_leak = True
            break

    hasher = hashlib.sha256()
    retention_cases: list[dict[str, Any]] = []
    slice_before: dict[str, list[float]] = defaultdict(list)
    slice_after: dict[str, list[float]] = defaultdict(list)
    canonical_baseline_records: list[dict[str, Any]] = []
    canonical_champion_records: list[dict[str, Any]] = []

    if is_binary:
        cost_rows: list[list[Any]] = []
        for cid, b_rec, a_rec in aligned_pairs:
            yb_opt = _try_binary_int(b_rec.get("y", a_rec.get("y")))
            ya_opt = _try_binary_int(a_rec.get("y", b_rec.get("y")))
            if yb_opt is None or ya_opt is None or yb_opt != ya_opt:
                raise ValueError(f"case {cid!r} has mismatched or non-binary ground-truth y")
            yb = yb_opt
            if combined_single_panel:
                pb = _extract_binary_prob(
                    b_rec,
                    ("baseline_prob", "p_old", "prob", "alert", "prediction", "c_hat"),
                    cid,
                    "before",
                )
            else:
                pb = _extract_binary_prob(
                    b_rec,
                    ("prob", "candidate_prob", "baseline_prob", "p_old", "p_new", "alert", "prediction", "c_hat"),
                    cid,
                    "before",
                )
            pa = _extract_binary_prob(
                a_rec,
                ("prob", "candidate_prob", "p_new", "alert", "prediction", "c_hat"),
                cid,
                "after",
            )

            b_slices = _extract_row_slices(b_rec)
            a_slices = _extract_row_slices(a_rec)
            if not combined_single_panel and a_slices and sorted(b_slices) != sorted(a_slices):
                raise ValueError(
                    f"case {cid!r} slice tags mutated from {b_slices!r} to {a_slices!r}"
                )
            tags = b_slices if not combined_single_panel else (b_slices or a_slices)

            cost_rows.append([yb, pb, pa])
            b_err = (pb >= t_star) != bool(yb)
            a_err = (pa >= t_star) != bool(yb)
            b_case_cost = (t_star if yb == 0 else (1.0 - t_star)) if b_err else 0.0
            a_case_cost = (t_star if yb == 0 else (1.0 - t_star)) if a_err else 0.0
            retention_cases.append({"case_id": cid, "losses": {"before": b_case_cost, "after": a_case_cost}})
            for tag in tags:
                slice_before[tag].append(b_case_cost)
                slice_after[tag].append(a_case_cost)

            b_groups = _extract_row_group_candidates(b_rec)
            a_groups = _extract_row_group_candidates(a_rec)
            if not combined_single_panel:
                for gk in b_groups.keys() & a_groups.keys():
                    if b_groups[gk] != a_groups[gk]:
                        raise ValueError(
                            f"case {cid!r} group {gk!r} mutated from {b_groups[gk]!r} to {a_groups[gk]!r}"
                        )
            base_groups = b_groups if not combined_single_panel else {**a_groups, **b_groups}
            champ_groups = {**a_groups, **b_groups}
            b_sp = b_rec.get("split")
            a_sp = a_rec.get("split")
            if not combined_single_panel and b_sp is not None and a_sp is not None:
                if str(b_sp).strip().lower() != str(a_sp).strip().lower():
                    raise ValueError(f"case {cid!r} split mutated from {b_sp!r} to {a_sp!r}")
            base_sp = b_sp if not combined_single_panel else (b_sp if b_sp is not None else a_sp)
            champ_sp = b_sp if b_sp is not None else a_sp
            base_row: dict[str, Any] = {"case_id": cid, "y": yb, "prob": pb, "slices": list(tags), **base_groups}
            champ_row: dict[str, Any] = {"case_id": cid, "y": yb, "prob": pa, "slices": list(tags), **champ_groups}
            if base_sp is not None:
                base_row["split"] = str(base_sp).strip().lower()
            if champ_sp is not None:
                champ_row["split"] = str(champ_sp).strip().lower()
            canonical_baseline_records.append(base_row)
            canonical_champion_records.append(champ_row)
            hasher.update(f"{cid}:{yb}:{','.join(sorted(tags))}\n".encode("utf-8"))

        # A prediction exactly on the cutoff must agree with the retention decision above.
        comp = decision_cost.compare(cost_rows, thresholds=(t_star,))
        pt = comp["points"][0]
        ret = compute_retention_matrix(
            ("before", "after"),
            retention_cases,
            solve_threshold=0.0,
        )
        metrics_before = {
            "asymmetric_cost": round(float(pt["baseline_cost"]), 6),
            "brier": round(float(comp["baseline_brier"]), 6),
            "solve_rate": round(ret.solve_rates["before"], 6),
            "operating_threshold": round(t_star, 6),
        }
        metrics_after = {
            "asymmetric_cost": round(float(pt["candidate_cost"]), 6),
            "brier": round(float(comp["candidate_brier"]), 6),
            "solve_rate": round(ret.solve_rates["after"], 6),
            "operating_threshold": round(t_star, 6),
        }
        primary_before = float(pt["baseline_cost"])
        primary_after = float(pt["candidate_cost"])
        brier_cost_mismatch = (
            float(comp["candidate_brier"]) < float(comp["baseline_brier"]) - 1e-9
            and primary_after > primary_before + 1e-9
        )
    else:
        b_losses: list[float] = []
        a_losses: list[float] = []
        for cid, b_rec, a_rec in aligned_pairs:
            if combined_single_panel:
                bl = _extract_continuous_loss(
                    b_rec,
                    ("before_loss", "baseline_loss", "old_loss", "selected_loss", "loss"),
                    cid,
                    "before",
                )
            else:
                bl = _extract_continuous_loss(
                    b_rec,
                    ("selected_loss", "loss", "before_loss", "baseline_loss", "after_loss", "probe_loss"),
                    cid,
                    "before",
                )
            al = _extract_continuous_loss(
                a_rec,
                ("selected_loss", "loss", "after_loss", "probe_loss"),
                cid,
                "after",
            )

            b_slices = _extract_row_slices(b_rec)
            a_slices = _extract_row_slices(a_rec)
            if not combined_single_panel and a_slices and sorted(b_slices) != sorted(a_slices):
                raise ValueError(
                    f"case {cid!r} slice tags mutated from {b_slices!r} to {a_slices!r}"
                )
            tags = b_slices if not combined_single_panel else (b_slices or a_slices)

            b_losses.append(bl)
            a_losses.append(al)
            retention_cases.append({"case_id": cid, "losses": {"before": bl, "after": al}})
            for tag in tags:
                slice_before[tag].append(bl)
                slice_after[tag].append(al)

            b_groups = _extract_row_group_candidates(b_rec)
            a_groups = _extract_row_group_candidates(a_rec)
            if not combined_single_panel:
                for gk in b_groups.keys() & a_groups.keys():
                    if b_groups[gk] != a_groups[gk]:
                        raise ValueError(
                            f"case {cid!r} group {gk!r} mutated from {b_groups[gk]!r} to {a_groups[gk]!r}"
                        )
            base_groups = b_groups if not combined_single_panel else {**a_groups, **b_groups}
            champ_groups = {**a_groups, **b_groups}
            b_sp = b_rec.get("split")
            a_sp = a_rec.get("split")
            if not combined_single_panel and b_sp is not None and a_sp is not None:
                if str(b_sp).strip().lower() != str(a_sp).strip().lower():
                    raise ValueError(f"case {cid!r} split mutated from {b_sp!r} to {a_sp!r}")
            base_sp = b_sp if not combined_single_panel else (b_sp if b_sp is not None else a_sp)
            champ_sp = b_sp if b_sp is not None else a_sp
            base_row = {"case_id": cid, "selected_loss": bl, "slices": list(tags), **base_groups}
            champ_row = {"case_id": cid, "selected_loss": al, "slices": list(tags), **champ_groups}
            if base_sp is not None:
                base_row["split"] = str(base_sp).strip().lower()
            if champ_sp is not None:
                champ_row["split"] = str(champ_sp).strip().lower()
            canonical_baseline_records.append(base_row)
            canonical_champion_records.append(champ_row)
            hasher.update(f"{cid}:{','.join(sorted(tags))}\n".encode("utf-8"))

        ret = compute_retention_matrix(
            ("before", "after"),
            retention_cases,
            solve_threshold=solve_threshold,
        )
        mean_b = sum(b_losses) / len(b_losses)
        mean_a = sum(a_losses) / len(a_losses)
        metrics_before = {
            "mean_loss": round(mean_b, 6),
            "solve_rate": round(ret.solve_rates["before"], 6),
            "solve_threshold": round(solve_threshold, 6),
        }
        metrics_after = {
            "mean_loss": round(mean_a, 6),
            "solve_rate": round(ret.solve_rates["after"], 6),
            "solve_threshold": round(solve_threshold, 6),
        }
        primary_before = mean_b
        primary_after = mean_a
        brier_cost_mismatch = False

    slice_breakdown: dict[str, dict[str, float]] = {}
    worst_slice_regression = 0.0
    worst_slice_name = ""
    for tag in sorted(slice_before.keys()):
        sb = sum(slice_before[tag]) / len(slice_before[tag])
        sa = sum(slice_after[tag]) / len(slice_after[tag])
        reg = sa - sb
        slice_breakdown[tag] = {
            "before": round(sb, 6),
            "after": round(sa, 6),
            "delta": round(reg, 6),
        }
        if reg > worst_slice_regression:
            worst_slice_regression = reg
            worst_slice_name = tag

    return {
        "is_binary": is_binary,
        "panel_sha256": hasher.hexdigest(),
        "active_leak": active_leak,
        "retention": ret,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "primary_before": primary_before,
        "primary_after": primary_after,
        "brier_cost_mismatch": brier_cost_mismatch,
        "slice_breakdown": slice_breakdown,
        "worst_slice_regression": worst_slice_regression,
        "worst_slice_name": worst_slice_name,
        "canonical_baseline_records": canonical_baseline_records,
        "canonical_champion_records": canonical_champion_records,
    }


def ratchet_compare(
    before: Sequence[Mapping[str, Any]] | None,
    after: Sequence[Mapping[str, Any]],
    *,
    ratchet_path: str | Path | None = None,
    fp_cost: float | None = None,
    fn_cost: float | None = None,
    solve_threshold: float | None = None,
    max_forgetting_rate: float | None = None,
    retention_floor: float | None = None,
    max_slice_regression: float | None = None,
    latency_budget_ms: float | None = None,
    before_latency_ms: float | None = None,
    after_latency_ms: float | None = None,
    max_parity_diff: float = 1e-12,
    observed_parity_diff: float | None = None,
    draw_audit: Mapping[str, Any] | None = None,
    candidate_label: str = "candidate",
    provenance: DatasetScope = DatasetScope(),
) -> RatchetComparisonReport:
    """Compare before vs after across 5 anti-regression gates and update .workshop_ratchet.json."""
    if provenance.scope == "holdout_eval":
        raise ScopeMismatchError("Reserved holdout evaluation cannot drive a development ratchet.")
    r_file = Path(ratchet_path).resolve() if ratchet_path is not None else None
    persisted: dict[str, Any] | None = None
    if r_file is not None and r_file.is_file():
        persisted = json.loads(r_file.read_text(encoding="utf-8"))
        if not isinstance(persisted, dict) or persisted.get("schema") != RATCHET_SCHEMA:
            raise ValueError("Expected a Workshop ratchet ledger")
        DatasetScope.from_receipt(persisted).require_same(provenance)
        if before is None and isinstance(persisted.get("champion_records"), list):
            before = persisted["champion_records"]

    for rows in (before, after):
        for row in rows or ():
            if not isinstance(row, Mapping):
                raise ValueError("Ratchet panels need rows of objects")
            provenance.check_metadata(row)
            if _reserved_panel(row):
                # Preserve a regression receipt while refusing to score or persist held-out cases.
                return RatchetComparisonReport(
                    verdict="REVERT_REGRESSION", primary_reason="Reserved cases cannot drive a development ratchet.",
                    gates_passed={"identity_and_leak_gate": False},
                    triggered_regressions=("GROUP_LEAKAGE_REJECTED", "HOLDOUT_LOCKED"),
                    metrics_before={}, metrics_after={}, metrics_delta={}, slice_breakdown={},
                    forgotten_case_ids=(), newly_solved_case_ids=(), ratchet_state_updated=False,
                    champion_step=int(persisted.get("champion_step", 0)) if persisted else 0,
                    next_action_hint="Supply only open development scores.", **provenance.to_dict(),
                )

    eff_fp_cost = (
        _coerce_finite_float(fp_cost, "fp_cost")
        if fp_cost is not None
        else float(persisted["fp_cost"])
        if (persisted and persisted.get("fp_cost") is not None)
        else 1.0
    )
    eff_fn_cost = (
        _coerce_finite_float(fn_cost, "fn_cost")
        if fn_cost is not None
        else float(persisted["fn_cost"])
        if (persisted and persisted.get("fn_cost") is not None)
        else 1.0
    )
    eff_solve_th = (
        _coerce_finite_float(solve_threshold, "solve_threshold")
        if solve_threshold is not None
        else float(persisted["solve_threshold"])
        if (persisted and persisted.get("solve_threshold") is not None)
        else 0.5
    )
    eff_max_forget = (
        _coerce_finite_float(max_forgetting_rate, "max_forgetting_rate")
        if max_forgetting_rate is not None
        else float(persisted["max_forgetting_rate"])
        if (persisted and persisted.get("max_forgetting_rate") is not None)
        else 0.05
    )
    eff_ret_floor = (
        _coerce_finite_float(retention_floor, "retention_floor")
        if retention_floor is not None
        else float(persisted["retention_floor"])
        if (persisted and persisted.get("retention_floor") is not None)
        else 0.95
    )
    eff_max_slice_reg = (
        _coerce_finite_float(max_slice_regression, "max_slice_regression")
        if max_slice_regression is not None
        else float(persisted["max_slice_regression"])
        if (persisted and persisted.get("max_slice_regression") is not None)
        else 0.02
    )
    eff_lat_budget = (
        _coerce_finite_float(latency_budget_ms, "latency_budget_ms")
        if latency_budget_ms is not None
        else float(persisted["latency_budget_ms"])
        if (persisted and persisted.get("latency_budget_ms") is not None)
        else None
    )
    eff_before_lat = (
        _coerce_finite_float(before_latency_ms, "before_latency_ms")
        if before_latency_ms is not None
        else float(persisted["champion_metrics"]["latency_ms"])
        if (
            persisted
            and isinstance(persisted.get("champion_metrics"), Mapping)
            and persisted["champion_metrics"].get("latency_ms") is not None
        )
        else None
    )
    eff_after_lat = (
        _coerce_finite_float(after_latency_ms, "after_latency_ms")
        if after_latency_ms is not None
        else None
    )
    eff_obs_parity = (
        _coerce_finite_float(observed_parity_diff, "observed_parity_diff")
        if observed_parity_diff is not None
        else None
    )
    eff_max_parity = _coerce_finite_float(max_parity_diff, "max_parity_diff")

    if (
        eff_fp_cost <= 0.0
        or eff_fn_cost <= 0.0
        or not (math.isfinite(eff_fp_cost) and math.isfinite(eff_fn_cost) and math.isfinite(eff_fp_cost + eff_fn_cost))
    ):
        raise ValueError("fp_cost and fn_cost must be finite numbers > 0")

    panel = _extract_ratchet_panel(
        before,
        after,
        fp_cost=eff_fp_cost,
        fn_cost=eff_fn_cost,
        solve_threshold=eff_solve_th,
    )
    ret = panel["retention"]

    uncoupled_seed_drift = False
    if isinstance(draw_audit, Mapping):
        rx_draw = _diagnose_draw_coupling_trap(draw_audit, verify_cmd="")
        if rx_draw is not None:
            uncoupled_seed_drift = True

    panel_mismatch = False
    if persisted is not None and persisted.get("panel_sha256"):
        if persisted["panel_sha256"] != panel["panel_sha256"]:
            panel_mismatch = True

    identity_ok = (not panel["active_leak"]) and (not uncoupled_seed_drift) and (not panel_mismatch)
    cost_ok = panel["primary_after"] <= panel["primary_before"] + 1e-12
    emp_retention = 1.0 - ret.forgetting_rate
    retention_ok = (ret.forgetting_rate <= eff_max_forget + 1e-12) and (
        emp_retention + 1e-12 >= eff_ret_floor
    )
    slice_ok = panel["worst_slice_regression"] <= eff_max_slice_reg + 1e-12

    lat_ok = True
    if eff_lat_budget is not None and eff_after_lat is not None:
        lat_ok = eff_after_lat <= eff_lat_budget + 1e-12
    parity_ok = True
    if eff_obs_parity is not None:
        parity_ok = eff_obs_parity <= eff_max_parity

    cost_improved = panel["primary_after"] < panel["primary_before"] - 1e-12
    solve_improved = ret.solve_rates["after"] > ret.solve_rates["before"] + 1e-12
    latency_improved = (
        eff_before_lat is not None
        and eff_after_lat is not None
        and eff_after_lat < eff_before_lat - 1e-9
        and lat_ok
        and parity_ok
    )
    strict_improvement = cost_improved or solve_improved or latency_improved

    regressions: list[str] = []
    if panel["active_leak"]:
        regressions.append("GROUP_LEAKAGE_REJECTED")
    if uncoupled_seed_drift:
        regressions.append("UNCOUPLED_SEED_DRIFT_REJECTED")
    if panel_mismatch:
        regressions.append("EVALUATION_PANEL_MUTATION_REJECTED")
    if panel["brier_cost_mismatch"]:
        regressions.append("BRIER_IMPROVED_WHILE_ASYMMETRIC_COST_WORSENED")
    elif not cost_ok:
        regressions.append("PRIMARY_COST_OR_LOSS_REGRESSION")
    if not retention_ok:
        regressions.append(
            f"CATASTROPHIC_FORGETTING_REGRESSION(forgotten_rate={ret.forgetting_rate:.3f})"
        )
    if not slice_ok:
        regressions.append(
            f"WORST_SLICE_REGRESSION({panel['worst_slice_name']}:+{panel['worst_slice_regression']:.4f})"
        )
    if not lat_ok:
        regressions.append(
            f"LATENCY_BUDGET_EXCEEDED({eff_after_lat}ms>{eff_lat_budget}ms)"
        )
    if not parity_ok:
        regressions.append(
            f"NUMERICAL_PARITY_DRIFT({eff_obs_parity}>{eff_max_parity})"
        )
    if not regressions and not strict_improvement:
        regressions.append("NO_STRICT_IMPROVEMENT_TIE_KEEPS_BASELINE")

    gates = {
        "identity_and_leak_gate": identity_ok,
        "asymmetric_cost_gate": cost_ok,
        "retention_gate": retention_ok,
        "worst_slice_gate": slice_ok,
        "latency_and_parity_gate": lat_ok and parity_ok,
        "strict_improvement_gate": strict_improvement,
    }

    accepted = all(gates.values()) and not regressions
    verdict = "ACCEPT" if accepted else "REVERT_REGRESSION"

    m_before = dict(panel["metrics_before"])
    m_after = dict(panel["metrics_after"])
    m_before["forgetting_rate"] = 0.0
    m_after["forgetting_rate"] = round(ret.forgetting_rate, 6)
    m_after["empirical_retention"] = round(emp_retention, 6)
    if eff_before_lat is not None:
        m_before["latency_ms"] = round(eff_before_lat, 6)
    if eff_after_lat is not None:
        m_after["latency_ms"] = round(eff_after_lat, 6)
    if eff_obs_parity is not None:
        m_after["max_abs_parity_diff"] = eff_obs_parity

    m_delta: dict[str, Any] = {}
    for k in ("asymmetric_cost", "brier", "mean_loss", "solve_rate", "latency_ms"):
        if k in m_before and k in m_after and m_before[k] is not None and m_after[k] is not None:
            m_delta[k] = round(float(m_after[k]) - float(m_before[k]), 6)

    if accepted:
        primary_reason = (
            f"Accepted {candidate_label!r}: all 5 anti-regression gates passed "
            f"(newly_solved={len(ret.newly_solved_case_ids)}, forgotten={len(ret.forgotten_case_ids)})."
        )
        next_hint = "Champion ratcheted forward. Run workshop_diagnose_and_next_step on the new champion or compile edge bundle if FRONTIER_READY."
    else:
        primary_reason = f"Reverted {candidate_label!r}: {'; '.join(regressions)}."
        next_hint = "Keep previous champion weights/policy and apply workshop_diagnose_and_next_step to fix the triggered gate."

    state_updated = False
    champion_step = 0
    if r_file is not None:
        history = list(persisted.get("history", ())) if persisted else []
        prev_champ_step = int(persisted.get("champion_step", 0)) if persisted else 0
        next_step_idx = len(history) + 1
        if accepted:
            champion_step = next_step_idx
            champ_metrics = m_after
            champ_records: list[dict[str, Any]] | None = panel["canonical_champion_records"]
            sealed_sha: str | None = panel["panel_sha256"]
            state_updated = True
        else:
            champion_step = prev_champ_step
            if persisted and persisted.get("champion_records") is not None:
                champ_metrics = persisted.get("champion_metrics", m_before)
                champ_records = persisted["champion_records"]
                sealed_sha = persisted.get("panel_sha256")
            elif identity_ok:
                champ_metrics = m_before
                champ_records = panel["canonical_baseline_records"]
                sealed_sha = panel["panel_sha256"]
            else:
                # Never seal an initial leaked/invalid panel into .workshop_ratchet.json!
                champ_metrics = None
                champ_records = None
                sealed_sha = None
        history.append(
            {
                **provenance.to_dict(),
                "step": next_step_idx,
                "candidate_label": candidate_label,
                "verdict": verdict,
                "triggered_regressions": list(regressions),
                "metrics_delta": m_delta,
            }
        )
        ledger = {
            "schema": RATCHET_SCHEMA,
            **provenance.to_dict(),
            "panel_sha256": sealed_sha,
            "fp_cost": eff_fp_cost,
            "fn_cost": eff_fn_cost,
            "solve_threshold": eff_solve_th,
            "retention_floor": eff_ret_floor,
            "max_forgetting_rate": eff_max_forget,
            "max_slice_regression": eff_max_slice_reg,
            "latency_budget_ms": eff_lat_budget,
            "champion_step": champion_step,
            "champion_metrics": champ_metrics,
            "champion_records": champ_records,
            "history": history,
        }
        atomic_json(r_file, ledger)

    return RatchetComparisonReport(
        **provenance.to_dict(),
        verdict=verdict,
        primary_reason=primary_reason,
        gates_passed=gates,
        triggered_regressions=tuple(regressions),
        metrics_before=m_before,
        metrics_after=m_after,
        metrics_delta=m_delta,
        slice_breakdown=panel["slice_breakdown"],
        forgotten_case_ids=ret.forgotten_case_ids,
        newly_solved_case_ids=ret.newly_solved_case_ids,
        ratchet_state_updated=state_updated,
        champion_step=champion_step,
        next_action_hint=next_hint,
    )


ratchet_evaluate = ratchet_compare


def compile_advisor_edge_bundle(
    *,
    out_dir: str | Path,
    bundle_kind: str = "native_c_kernel",
    weights_spec: Mapping[str, Any] | None = None,
    weights_path: str | Path | None = None,
    instrument_spec: Mapping[str, Any] | None = None,
    verified_policy_path: str | Path | None = None,
    verified_policy_dict: Mapping[str, Any] | None = None,
    ratchet_path: str | Path | None = None,
    require_frontier_ready: bool = False,
    backend: str = "auto",
    batch_size: int = 8,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """Compile a verified specialist into a C11/C99 native kernel, #FAF8F4 instrument, or 4-target policy."""
    if ratchet_path is not None:
        rp = Path(ratchet_path).resolve()
        if not rp.is_file():
            raise ValueError(f"ratchet_path not found: {rp}")
        r_obj = json.loads(rp.read_text(encoding="utf-8"))
        if require_frontier_ready and int(r_obj.get("champion_step", 0)) <= 0:
            return {
                "passed": False,
                "status": "BLOCKED_NOT_RATCHETED",
                "reason": "Ratchet ledger has zero accepted champion steps; pass workshop_ratchet_compare before compiling.",
            }

    dest = Path(out_dir).resolve()
    if dest.exists() and not dest.is_dir():
        raise ValueError(f"out_dir points to an existing non-directory file: {dest}")
    dest.mkdir(parents=True, exist_ok=True)

    if bundle_kind == "native_c_kernel":
        if weights_path is not None:
            spec = load_kernel_spec(Path(weights_path).resolve())
        elif weights_spec is not None:
            st_file = export_spec_to_safetensors(dict(weights_spec), dest / "specialist.safetensors")
            spec = load_kernel_spec(st_file)
        else:
            demo_spec = build_demo_mlp_spec()
            st_file = export_spec_to_safetensors(demo_spec, dest / "specialist.safetensors")
            spec = load_kernel_spec(st_file)

        compiled = compile_native_kernel(spec, dest, backend=backend)
        parity = verify_native_parity(spec, compiled, atol=atol)
        ffi = audit_ffi_bounds_safety(spec, compiled)
        bench = benchmark_native_kernel(
            spec,
            compiled,
            batch_size=batch_size,
            iterations=30,
            warmup=5,
            python_iterations=8,
        )
        ok = parity.passed and ffi.passed
        return {
            "passed": ok,
            "bundle_kind": "native_c_kernel",
            "out_dir": str(dest),
            "compiled": compiled.to_dict(),
            "parity_passed": parity.passed,
            "max_abs_diff": parity.max_abs_diff,
            "ffi_bounds_passed": ffi.passed,
            "native_p50_us": round(bench.native_p50_us, 3),
            "python_p50_us": round(bench.python_p50_us, 3),
            "speedup_p50": round(bench.speedup_p50, 2),
        }

    if bundle_kind == "precommit_instrument":
        spec_obj = dict(instrument_spec) if instrument_spec is not None else build_demo_instrument_spec()
        html_out = dest / "instrument-lab.html"
        exported = export_instrument_lab(spec_obj, str(html_out))
        html_audit = verify_instrument_lab_html(html_out.read_text(encoding="utf-8"), mode="standalone")
        leak_audit = verify_zero_post_event_leakage(spec_obj)
        ok = html_audit.passed and leak_audit.passed
        return {
            "passed": ok,
            "bundle_kind": "precommit_instrument",
            "out_dir": str(dest),
            "html_path": str(html_out),
            "byte_size": exported.get("byte_size"),
            "html_audit_passed": html_audit.passed,
            "zero_leakage_passed": leak_audit.passed,
        }

    if bundle_kind == "proof_carrying_policy":
        from workshop.cegis_repair import VerifiedEdgePolicy
        from workshop.proof_carrying_edge import compile_proof_carrying_bundle, verify_four_target_parity

        if verified_policy_path is not None:
            policy = VerifiedEdgePolicy.from_json(
                Path(verified_policy_path).resolve().read_text(encoding="utf-8")
            )
        elif verified_policy_dict is not None:
            policy = VerifiedEdgePolicy.from_json(json.dumps(dict(verified_policy_dict)))
        else:
            raise ValueError(
                "proof_carrying_policy requires verified_policy_path or verified_policy_dict"
            )
        bundle = compile_proof_carrying_bundle(policy, str(dest), targets=("py", "mjs", "c"))
        sample_count = min(16, policy.cell_space.cell_count)
        states = [policy.cell_space.cell_at(i) for i in range(sample_count)]
        parity_res = verify_four_target_parity(policy, states, bundle=bundle)
        return {
            "passed": bool(parity_res.get("contract_verified", False)) and not parity_res.get("mismatches"),
            "bundle_kind": "proof_carrying_policy",
            "out_dir": str(dest),
            "bundle": bundle.to_dict(),
            "parity": parity_res,
        }

    raise ValueError(
        f"unsupported bundle_kind {bundle_kind!r}; expected 'native_c_kernel', 'precommit_instrument', or 'proof_carrying_policy'"
    )


__all__ = [
    "AdvisorPrescription",
    "BlockedTrap",
    "MAX_PRESCRIPTION_TOKENS",
    "NextStepAction",
    "RATCHET_SCHEMA",
    "RatchetComparisonReport",
    "check_second_verifier",
    "compile_advisor_edge_bundle",
    "couple_keyed_draws",
    "estimate_prescription_tokens",
    "prescribe_next_step",
    "ratchet_compare",
    "ratchet_evaluate",
]
