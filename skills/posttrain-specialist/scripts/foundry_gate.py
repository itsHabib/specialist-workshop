#!/usr/bin/env python3
"""Deterministic pre-launch & post-probe gate for domain post-training loops.

Audits rollout JSONL files, GPU post-training manifests, group-split cohorts, and
checkpoint retention probes. Exits 0 when all safety invariants pass and exits 2
with machine-readable violations on group leakage, zero-support RL attempts,
catastrophic forgetting risk, disallowed base models, or uncalibrated intervals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

# Ensure repo checkout root is importable when executed directly as a script.
_REPO_CANDIDATE = Path(__file__).resolve().parents[3]
if (_REPO_CANDIDATE / "workshop" / "posttrain_foundry.py").is_file():
    if str(_REPO_CANDIDATE) not in sys.path:
        sys.path.insert(0, str(_REPO_CANDIDATE))

from workshop.posttrain_foundry import (  # noqa: E402
    REGIME_CALIBRATION_DRIFT,
    REGIME_CAPABILITY_DEFICIT,
    build_demo_foundry_spec,
    build_reference_posttrain_manifest,
    diagnose_posttrain_bottleneck,
    solve_zero_forgetting_replay_mix,
    validate_gpu_posttrain_manifest,
    verify_zero_group_leakage,
)


def _load_jsonl(path_str: str) -> list[dict[str, Any]]:
    p = Path(path_str).resolve()
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_groups(path_str: str, group_key: str = "group_id") -> list[str]:
    p = Path(path_str).resolve()
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if p.suffix.lower() == ".json":
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [
                str(item[group_key] if isinstance(item, dict) and group_key in item else item)
                for item in parsed
            ]
    groups: list[str] = []
    for line in raw.splitlines():
        ln = line.strip()
        if not ln:
            continue
        if ln.startswith("{"):
            obj = json.loads(ln)
            val = obj.get(group_key, obj.get("group_id", ""))
            groups.append(str(val))
        else:
            groups.append(ln)
    return groups


def evaluate_foundry_gate(
    *,
    rollouts: list[dict[str, Any]] | None = None,
    manifest: dict[str, Any] | None = None,
    train_groups: list[str] | None = None,
    val_groups: list[str] | None = None,
    holdout_groups: list[str] | None = None,
    before_records: list[dict[str, Any]] | None = None,
    after_records: list[dict[str, Any]] | None = None,
    planned_stage: str = "auto",
    k_values: tuple[int, ...] = (1, 2, 4, 8),
    solve_threshold: float | None = None,
    hard_slice: str | None = None,
    empirical_coverage: float | None = None,
    target_coverage: float | None = None,
    retention_floor: float = 0.98,
    require_calibrated: bool = False,
) -> dict[str, Any]:
    """Run all configured post-training foundry gates and return a consolidated audit dictionary."""
    violations: list[str] = []
    prescriptions: list[str] = []
    report: dict[str, Any] = {}

    stage_norm = planned_stage.strip().lower()

    if manifest is not None:
        m_audit = validate_gpu_posttrain_manifest(manifest)
        report["manifest_audit"] = m_audit.to_dict()
        if not m_audit.valid:
            violations.extend(m_audit.violations)
            prescriptions.append(
                "Fix GPU post-training manifest violations (use approved base_model such as "
                "ibm-granite/granite-4.2-3b, non-trivial group_key, clean_replay_weight >= 0.10, "
                "and sealed_holdout_locked=True)."
            )

    if train_groups is not None or val_groups is not None or holdout_groups is not None:
        g_audit = verify_zero_group_leakage(
            train_groups or (),
            val_groups or (),
            holdout_groups or (),
        )
        report["group_split_audit"] = g_audit.to_dict()
        if not g_audit.passed:
            violations.append("GROUP_SPLIT_LEAKAGE")
            violations.extend(g_audit.violations)
            prescriptions.append(
                f"Repartition splits by group_id so leaking groups {list(g_audit.leaking_group_ids)} "
                "belong to exactly one split."
            )

    if rollouts is not None:
        diag = diagnose_posttrain_bottleneck(
            rollouts,
            k_values=k_values,
            solve_threshold=solve_threshold,
            hard_slice=hard_slice,
            empirical_coverage=empirical_coverage,
            target_coverage=target_coverage,
        )
        report["bottleneck_diagnosis"] = diag.to_dict()
        prescriptions.append(diag.prescription_summary)

        rl_like_stages = {"dpo", "grpo", "ppo", "rloo", "rl", "verifier", "preference"}
        inferred_rl = stage_norm in rl_like_stages
        if stage_norm == "auto" and manifest is not None:
            active = str(manifest.get("active_stage", "")).strip().lower()
            if active in rl_like_stages:
                inferred_rl = True

        if diag.regime == REGIME_CAPABILITY_DEFICIT and inferred_rl:
            violations.append("ZERO_SUPPORT_RL_ATTEMPT_BLOCKED")

        cal_gap = diag.calibration_gap
        cal_tolerance = 0.03
        has_uncalibrated_drift = (
            diag.regime == REGIME_CALIBRATION_DRIFT
            or (cal_gap is not None and cal_gap > cal_tolerance)
        )
        if has_uncalibrated_drift and (
            require_calibrated or stage_norm in {"deploy", "release", "auto"}
        ):
            violations.append("UNCALIBRATED_INTERVAL_DRIFT")

    if before_records is not None or after_records is not None:
        if not before_records or not after_records:
            violations.append("INCOMPLETE_RETENTION_PROBE_PAIR")
        else:
            mix = solve_zero_forgetting_replay_mix(
                before_records,
                after_records,
                retention_floor=retention_floor,
                solve_threshold=solve_threshold if solve_threshold is not None else 1.0,
            )
            report["replay_mix_plan"] = mix.to_dict()
            if not mix.retention_gate_passed:
                violations.append(
                    f"CATASTROPHIC_FORGETTING_RISK:retention={mix.empirical_retention:.4f}<{retention_floor:.4f}"
                )
                prescriptions.append(mix.rationale)

    dedup_violations = list(dict.fromkeys(violations))
    return {
        "passed": len(dedup_violations) == 0,
        "planned_stage": stage_norm,
        "violations": dedup_violations,
        "prescriptions": prescriptions,
        **report,
    }


def _run_demo() -> int:
    spec = build_demo_foundry_spec()
    manifest = build_reference_posttrain_manifest(
        train_groups=spec["split_groups"]["train"],
        val_groups=spec["split_groups"]["val"],
        holdout_groups=spec["split_groups"]["holdout"],
    )
    clean_res = evaluate_foundry_gate(
        rollouts=spec["rollout_records"],
        manifest=manifest,
        before_records=spec["before_records"],
        after_records=spec["after_probe_records"],
        planned_stage="deploy",
        k_values=(1, 2, 4),
        solve_threshold=1.0,
        hard_slice="disguised_regime_shift",
        empirical_coverage=0.91,
        target_coverage=0.90,
        require_calibrated=True,
    )
    zero_support_rollouts = [
        {"group_id": f"g_{i}", "baseline_loss": 2.4, "candidate_losses": [2.5, 2.3, 2.2, 2.6]}
        for i in range(8)
    ]
    blocked_res = evaluate_foundry_gate(
        rollouts=zero_support_rollouts,
        planned_stage="grpo",
        k_values=(1, 2, 4),
        solve_threshold=1.0,
    )
    summary = {
        "clean_demo_passed": clean_res["passed"],
        "clean_regime": clean_res["bottleneck_diagnosis"]["regime"],
        "trap_demo_blocked": not blocked_res["passed"],
        "trap_violations": blocked_res["violations"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if (clean_res["passed"] and not blocked_res["passed"]) else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Deterministic Foundry Gate for domain post-training loops (exits 2 on any safety/trap violation)."
    )
    p.add_argument("--rollouts", default="", help="Path to K-rollout JSONL file")
    p.add_argument("--manifest", default="", help="Path to GPU post-training manifest JSON")
    p.add_argument("--train-groups", default="", help="Optional train split JSONL/group list")
    p.add_argument("--val-groups", default="", help="Optional validation/calibration split JSONL/group list")
    p.add_argument("--holdout-groups", default="", help="Optional sealed holdout split JSONL/group list")
    p.add_argument("--group-key", default="group_id", help="Group identifier key when reading split JSONLs")
    p.add_argument("--before", default="", help="Optional pre-specialization per-case JSONL")
    p.add_argument("--after", default="", help="Optional post-probe per-case JSONL")
    p.add_argument(
        "--planned-stage",
        default="auto",
        help="Planned action/stage: auto, sft, dpo, grpo, rl, verifier, deploy",
    )
    p.add_argument("--k-values", default="1,2,4,8", help="Comma-separated K values for Pass@K")
    p.add_argument("--solve-threshold", type=float, default=None, help="Optional solve loss threshold")
    p.add_argument("--hard-slice", default="", help="Optional disguised/shifted slice tag")
    p.add_argument("--empirical-coverage", type=float, default=None, help="Observed conformal coverage in [0, 1]")
    p.add_argument("--target-coverage", type=float, default=None, help="Target conformal coverage in (0, 1)")
    p.add_argument("--retention-floor", type=float, default=0.98, help="Minimum required retention rate")
    p.add_argument("--require-calibrated", action="store_true", help="Fail gate on any conformal calibration drift")
    p.add_argument("--out", default="", help="Optional path to save gate JSON report")
    p.add_argument("--demo", action="store_true", help="Run built-in passing + blocked self-check demo")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo:
        return _run_demo()

    if not any((args.rollouts, args.manifest, args.train_groups, args.before)):
        parser.error("provide at least one of --rollouts, --manifest, --train-groups, --before, or --demo")

    rollouts = _load_jsonl(args.rollouts) if args.rollouts else None
    manifest = json.loads(Path(args.manifest).resolve().read_text(encoding="utf-8")) if args.manifest else None
    g_train = _load_groups(args.train_groups, args.group_key) if args.train_groups else None
    g_val = _load_groups(args.val_groups, args.group_key) if args.val_groups else None
    g_hold = _load_groups(args.holdout_groups, args.group_key) if args.holdout_groups else None
    before_rows = _load_jsonl(args.before) if args.before else None
    after_rows = _load_jsonl(args.after) if args.after else None
    ks = tuple(int(x.strip()) for x in args.k_values.split(",") if x.strip())

    res = evaluate_foundry_gate(
        rollouts=rollouts,
        manifest=manifest,
        train_groups=g_train,
        val_groups=g_val,
        holdout_groups=g_hold,
        before_records=before_rows,
        after_records=after_rows,
        planned_stage=args.planned_stage,
        k_values=ks,
        solve_threshold=args.solve_threshold,
        hard_slice=args.hard_slice or None,
        empirical_coverage=args.empirical_coverage,
        target_coverage=args.target_coverage,
        retention_floor=args.retention_floor,
        require_calibrated=args.require_calibrated,
    )
    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
