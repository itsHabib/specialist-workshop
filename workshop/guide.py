"""One next command for a goal, a decision table or a rollout file."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from ._guide_decisions import BASELINES, CANDIDATES, DIAGNOSTICS, STRICT_PROB_KEYS, decision_step, is_prob_column
from ._platform import atomic_json, command, require_distinct_output
from .dataset_scope import DatasetScope, ScopeMismatchError, read_dataset
from .lexicographic_gate import _number
from .posttrain_foundry import (
    REGIME_CALIBRATION_DRIFT, REGIME_CAPABILITY_DEFICIT, REGIME_FRONTIER_READY,
    REGIME_SELECTION_GAP, diagnose_posttrain_bottleneck,
)
from .problem_generalizer import (
    ARCHETYPE_ASYMMETRIC_BINARY_DECISION, ARCHETYPE_K_ROLLOUT_POSTTRAINING,
    TRAIN_SPLIT_LABELS, _MENU_KEYS, _OUTCOME_CANDIDATES, _ROLLOUT_CANDIDATES, _SELECTION_KEYS, _TRIVIAL_ROW_KEYS,
    _audit_candidate_group_column, _collect_columns, _infer_common_schema, _possible_entity_key,
    open_split_rows, project_rollout_dataset,
)

__all__ = ["guide_me"]
PLAYBOOK = ".workshop_playbook.json"
_SCHEMA = "workshop-playbook/v1"
GATES = ("seal-ceiling", "preflight", "five-way-bakeoff", "ratchet")
_LADDER = ["1. Seal by group", "2. Check judge/ceiling", "3. Beat lookup+GBDT bakeoff", "4. Ratchet"]
_HARD_BLOCKS = ["DPO", "GRPO", "PPO"]


def _archetype(goal: str, columns=()) -> str:
    signals = [c for c in columns if c not in (*BASELINES, *CANDIDATES, *DIAGNOSTICS)]
    text = " ".join([goal, *signals]).lower().replace("_", " ")
    if re.search(r"\b(repair\w*|sequential|retry|retries|attempt|multi.step|trajectory)\b", text):
        return "SEQUENTIAL_REPAIR"
    if re.search(r"\b(abstain\w*|abstention|defer\w*|calibrat\w*|uncertainty|confidence|human review)\b", text):
        return "CALIBRATED_ABSTAIN"
    if re.search(r"\b(rank\w*|candidates?|menu|top.k|ordering|constraints?|cheapest|best of|rerank\w*)\b", text):
        return "CONSTRAINED_RANKING"
    return ARCHETYPE_ASYMMETRIC_BINARY_DECISION


def _group_profile(rows: list[dict], columns: list[str], hint: str | None) -> tuple[dict, list, list]:
    if hint is not None and hint not in columns:
        raise ValueError(f"Expected a real group column, got {hint!r}")
    common, audit = _infer_common_schema(rows, columns, None, hint, None)
    candidates = []
    for col in columns:
        if col != common.group_field and not _possible_entity_key(col):
            continue
        counts, _, leak = _audit_candidate_group_column(rows, col, common.split_field)
        if not counts or (col == common.id_field and len(counts) == len(rows) and col != hint):
            continue
        candidates.append({"column": col, "groups": len(counts), "max_repeat": max(counts.values()),
                           "high_repeat": max(counts.values()) > 1, "cross_split": leak})
    candidates.sort(key=lambda x: (not x["cross_split"], x["groups"], x["column"]))
    group = hint or common.group_field
    if candidates and not hint and (not group or candidates[0]["groups"] < audit.unique_groups):
        group = candidates[0]["column"]
    if group and group != common.group_field:
        common, audit = _infer_common_schema(rows, columns, None, group, None)
    if group and any(type(r.get(group)) not in (int, str) or not str(r[group]).strip() for r in rows):
        raise ValueError(f"Supply a nonempty {group} on every row")
    leaking = [c["column"] for c in candidates if c["cross_split"]]
    if leaking or audit.active_split_leakage:
        raise ValueError(f"Group split leakage in {', '.join(leaking) or group}. Keep each group in one split.")
    warnings = []
    if not group:
        warnings.append("No independent group found. Add group_id or specify --group-key.")
    if audit.max_rows_per_group > 1:
        warnings.append(f"HIGH_REPEAT_GROUP_RISK: {group} repeats up to {audit.max_rows_per_group} times. Split by group.")
    if audit.unique_groups < 30:
        warnings.append(f"SAMPLE_TOO_SMALL_FOR_GROUP_AUDIT: {audit.unique_groups} groups (< 30). Treat results as exploratory.")
    return {"group_key": group, "split_key": common.split_field, "slice_key": common.slice_field,
            "entity_keys": [c["column"] for c in candidates if c["high_repeat"]],
            "group_count": audit.unique_groups}, candidates, warnings


def _checksum(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _load(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema") != _SCHEMA or data.pop("checksum", None) != _checksum(data):
        raise ValueError("Invalid or edited playbook. Use a new --state file to start over.")
    source = DatasetScope.from_receipt(data)
    gates = [step["gate"] for step in data["completed"]]
    order = ("diagnose",) if data.get("kind") == "rollouts" else GATES
    if gates != list(order[:len(gates)]):
        raise ValueError("Playbook contains out-of-order gates")
    for step in data["completed"]:
        source.require_same(DatasetScope.from_receipt(step), measured=True)
    return data


def _save(path: Path, data: dict, previous: str) -> None:
    checksum = _checksum(data)
    if checksum != previous:
        atomic_json(path, {**data, "checksum": checksum})


def _cold_start(goal: str, state: str, shell: str | None) -> dict:
    template = [
        {"group_id": f"route_{i}", "features": {"distance": i}, "baseline": int(i > 3), "y": int(i > 2)}
        for i in range(1, 6)
    ]
    return {
        "kind": "goal", "archetype": _archetype(goal), "ladder": _LADDER,
        "template_jsonl": "\n".join(json.dumps(row) for row in template),
        "instruction": "Replace the five example rows with observed decisions in rows.jsonl. Use only features known at decision time.",
        "next_command": command("guide", "--input", "rows.jsonl", "--state", state,
                                *(["--shell", shell] if shell else []), shell=shell),
        "blocked_now": ["TRAIN", "EVALUATE_HOLDOUT", *_HARD_BLOCKS],
    }


def _diagnose(rows: list, meta: dict, config: dict) -> dict:
    threshold = _number(meta.get("solve_threshold", 0.5), "solve_threshold")
    projected = project_rollout_dataset(rows, meta, config["group_key"], solve_threshold=threshold)
    tags = {s for row in projected for s in row.get("slices", [])}
    hard = meta.get("hard_slice") or next(
        (tag for tag in sorted(tags) if re.search("hard|shift|disguise|ood|adverse|reverse", tag, re.I)), None,
    )
    empirical = meta.get("empirical_coverage")
    coverage = meta.get("target_coverage")
    if coverage is None and (empirical is not None or any("in_conformal_set" in r for r in projected)):
        coverage = 0.90
    k = max(len(r["candidate_losses"]) for r in projected)
    diag = diagnose_posttrain_bottleneck(
        projected, k_values=(1, k), solve_threshold=threshold, hard_slice=hard,
        empirical_coverage=empirical, target_coverage=coverage,
    )
    return {
        "regime": diag.regime, "pass_at_k": diag.oracle_pass_at_k_solve_rate, "k": k,
        "solve_threshold": threshold, "selection_gap": diag.remaining_selection_gap,
        "hard_slice": hard, "empirical_coverage": diag.empirical_coverage, "target_coverage": coverage,
        "prescribed_stage": "CHECK_MANIFEST" if diag.regime == REGIME_FRONTIER_READY else diag.prescribed_stage,
        "blocked_now": _HARD_BLOCKS if diag.regime == REGIME_CAPABILITY_DEFICIT else [*diag.blocked_actions, "DEPLOY"],
    }


def _posttrain_command(diag: dict, path: str, source: DatasetScope, config: dict, shell: str | None) -> str:
    flags = ["--scope", source.scope, "--expect-sha256", source.dataset_sha256]
    group = config["group_key"]
    regime = diag["regime"]
    if not group or not config["has_training_rows"] or (
        regime in (REGIME_CALIBRATION_DRIFT, REGIME_FRONTIER_READY) and (diag["target_coverage"] or 0.90) < 0.5
    ):
        args = ["diagnose", "--solve-threshold", str(diag["solve_threshold"]), "--k-values", f"1,{diag['k']}"]
        if group:
            args.extend(["--group-hint", group])
        if diag["target_coverage"] is not None:
            args.extend(["--target-coverage", str(diag["target_coverage"])])
        if diag["empirical_coverage"] is not None:
            args.extend(["--empirical-coverage", str(diag["empirical_coverage"])])
    elif regime in (REGIME_CALIBRATION_DRIFT, REGIME_FRONTIER_READY):
        alpha = 1.0 - (diag["target_coverage"] or 0.90)
        return command("posttrain", "manifest", "--dataset", path, "--group-key", group,
                       "--conformal-alpha", f"{alpha:.8g}", *flags, shell=shell)
    else:
        only = "pairs" if regime == REGIME_SELECTION_GAP else "sft"
        args = ["curriculum", "--only", only, "--group-hint", group,
                "--solve-threshold", str(diag["solve_threshold"])]
    if diag["hard_slice"]:
        args.extend(["--hard-slice", diag["hard_slice"]])
    return command("posttrain", *args, *flags, "--", path, shell=shell)


def guide_me(
    *, input_path: str | Path | None = None, goal: str | None = None,
    state: str | Path = PLAYBOOK, fp_cost: float | None = None, fn_cost: float | None = None,
    group_key: str | None = None, scope: str | None = None, shell: str | None = None,
    run: str | None = None, label_key: str | None = None, baseline_key: str | None = None,
) -> dict[str, Any]:
    """Inspect new input, replay one named command, or advance a saved decision by one gate."""
    if input_path is not None and (not isinstance(input_path, (Path, str)) or not str(input_path).strip()):
        raise ValueError("input must be a nonempty path")
    if not isinstance(state, (Path, str)) or not str(state).strip():
        raise ValueError("state must be a nonempty path")
    state_path = Path(state)
    require_distinct_output(state_path, input_path)
    book = _load(state_path)
    if run is not None and "input" not in book:
        raise ValueError("Start with --input PATH and save its playbook before running gates")
    previous = _checksum(book)
    resume = input_path is None and goal is None
    if not book:
        book = {"schema": _SCHEMA, "kind": "goal", "completed": [], "config": {}, **DatasetScope().to_dict()}
    config = book["config"]
    for name, value in (("goal", goal), ("group_key", group_key), ("fp_cost", fp_cost), ("fn_cost", fn_cost)):
        if value is None:
            continue
        if name.endswith("_cost"):
            value = _number(value, name, positive=True)
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be nonempty")
        correcting_group = name == "group_key" and input_path and run is None and not book["completed"]
        if name in config and config[name] != value and not correcting_group:
            raise ValueError(f"Different {name}. Use a new --state file.")
        config[name] = value
    if scope is not None:
        if book["scope"] != scope and ("input" in book or book["scope"] != "unspecified"):
            raise ScopeMismatchError(f"Playbook belongs to {book['scope']}, not {scope}. Use a new --state.")
        book["scope"] = DatasetScope(scope).scope
    path = input_path or book.get("input")
    if path is None:
        if not config.get("goal") or run is not None:
            raise ValueError("Start with --goal TEXT or --input PATH before running gates")
        report = _cold_start(config["goal"], str(state), shell)
        _save(state_path, book, previous)
        return {**report, **DatasetScope.from_receipt(book).to_dict(), "state": str(state), "completed_gates": []}

    source, rows, meta = read_dataset(path, None if book["scope"] == "unspecified" else book["scope"])
    if "input" in book:
        DatasetScope.from_receipt(book).require_same(source, measured=True)
    hint = config.get("group_key") or meta.get("group_hint")
    if hint is not None and (not isinstance(hint, str) or hint.lower() in _TRIVIAL_ROW_KEYS
                             or not any(hint in row for row in rows)):
        raise ValueError(f"Expected a real group column, got {hint!r}")
    visible = [] if source.scope == "holdout_eval" else open_split_rows(rows, training_only=False, group_hint=hint)
    if not visible:
        book.update(source.to_dict(), input=str(Path(path).resolve()), kind="reserved")
        _save(state_path, book, previous)
        return {
            **source.to_dict(), "kind": "reserved", "state": str(state), "archetype": "HOLDOUT_EVAL",
            "verdict": "HOLDOUT_LOCKED", "blocked_now": ["TRAIN", "TUNE", "READ_HOLDOUT"],
            "instruction": "Use an open development dataset and a separate playbook. Keep evaluation groups sealed.",
            "next_command": None, "completed_gates": [],
        }
    columns = _collect_columns(visible)
    profile, candidates, warnings = _group_profile(rows, columns, hint)
    by_name = {c.lower(): c for c in columns}
    label = next((by_name[k] for k in _OUTCOME_CANDIDATES if k in by_name), None)
    rollout = any(k in columns for k in ("candidate_losses", "rollouts", *_ROLLOUT_CANDIDATES)) or (
        not label and any(k in columns for k in _MENU_KEYS)
    )
    if not rollout:
        for strict_key in STRICT_PROB_KEYS:
            if strict_key in by_name and not is_prob_column(visible, by_name[strict_key]):
                raise ValueError(f"{by_name[strict_key]} must be a decision or probability in [0, 1]")
    prob_pred_cols = [
        by_name[k] for k in dict.fromkeys((*BASELINES, *CANDIDATES))
        if k in by_name and (not rollout) and is_prob_column(visible, by_name[k])
    ]
    base = next((by_name[k] for k in BASELINES if k in by_name and by_name[k] in prob_pred_cols), None)
    cand = next((by_name[k] for k in CANDIDATES if k in by_name and by_name[k] in prob_pred_cols), None)
    if not rollout and not label:
        raise ValueError("Need decision labels (y or label) or rollouts (candidate_losses or rollouts)")
    excluded = (*_OUTCOME_CANDIDATES, *_SELECTION_KEYS, "candidate_id", *BASELINES, *CANDIDATES, *DIAGNOSTICS)
    if (profile["group_key"] or "").lower() in excluded:
        raise ValueError("Group by an independent entity, not a label or prediction")
    if (label_key and label_key != label) or (baseline_key and baseline_key != base):
        raise ValueError("The requested label or baseline differs from the input schema")
    config.update(profile, label_key=label, baseline_key=base, candidate_key=cand,
                  prob_prediction_cols=prob_pred_cols)
    config.setdefault("fp_cost", 1.0)
    config.setdefault("fn_cost", 1.0)
    if not math.isfinite(config["fp_cost"] + config["fn_cost"]):
        raise ValueError("The cost sum must be finite")
    kind = "rollouts" if rollout else "decisions"
    book.update(source.to_dict(), input=str(Path(path).resolve()), kind=kind)
    completed = book["completed"]
    report = {
        **source.to_dict(), **profile, "kind": kind, "state": str(state), "group_candidates": candidates,
        "warnings": warnings, "label_key": label, "baseline_key": base, "next_command": None,
        "archetype": ARCHETYPE_K_ROLLOUT_POSTTRAINING if rollout else _archetype(config.get("goal", ""), columns),
    }
    if rollout:
        if run is not None:
            raise ValueError("Decision gates do not apply to rollout data")
        split = config["split_key"]
        config["has_training_rows"] = not split or any(
            str(r.get(split, "")).strip().lower() in TRAIN_SPLIT_LABELS for r in rows
        )
        if not completed:
            completed.append({"gate": "diagnose", **source.to_dict(), "evidence": _diagnose(rows, meta, config)})
        diag = completed[0]["evidence"]
        report.update(diag, next_command=_posttrain_command(diag, str(path), source, config, shell))
        if not config["group_key"] or not config["has_training_rows"]:
            warnings.append("Diagnosis only. Supply grouped training rows before mining examples.")
        if diag["empirical_coverage"] is None:
            warnings.append("Calibration is unmeasured. This diagnosis cannot authorize deployment.")
    elif not profile["group_key"]:
        if run:
            raise ValueError("A group key is required before sealing")
        report.update(verdict="NEEDS_GROUP_KEY", blocked_now=[*GATES, "TRAIN"],
                      instruction="Add a stable group_id to each decision, then run the command.",
                      next_command=command("guide", "--input", str(path), "--state", str(state),
                                           "--group-key", "group_id", *(["--shell", shell] if shell else []), shell=shell))
        # Retain scope, costs and goal while allowing a repair to change the bytes.
        pending = {key: config[key] for key in ("fp_cost", "fn_cost", "goal") if key in config}
        _save(state_path, {"schema": _SCHEMA, "kind": "goal", "completed": [], "config": pending,
                           **DatasetScope(source.scope).to_dict()}, previous)
        return {**report, "completed_gates": []}
    else:
        _advance(book, report, rows, source, run, resume, str(path), shell)
    report["completed_gates"] = [step["gate"] for step in completed]
    _save(state_path, book, previous)
    return report


def _advance(book, report, rows, source, run, resume, path, shell):
    completed, config = book["completed"], book["config"]
    pending = GATES[len(completed):]
    if run is not None and (run not in GATES or GATES.index(run) > len(completed)):
        raise ValueError(f"Out-of-order gate {run}. Complete {pending[0] if pending else 'the current plan'} first.")
    if pending and (run == pending[0] or (resume and run is None)):
        gate = pending[0]
        evidence = decision_step(gate, rows, config, source, completed)
        if gate == "preflight" and not evidence["go_for_training"] and evidence["verdict"] != "DEVELOPMENT_ONLY":
            report.update(evidence=evidence, verdict=evidence["verdict"], blocked_now=[*pending[1:], "TRAIN"],
                          instruction=evidence["remediations"][0] + " Start a new playbook after repairing the data.")
            return
        completed.append({"gate": gate, **source.to_dict(), "evidence": evidence})
        pending = pending[1:]
    if completed:
        report["evidence"] = completed[-1]["evidence"]
    report["blocked_now"] = [*pending[1:], "POSTTRAIN", "EVALUATE_HOLDOUT", "DEPLOY"]
    if pending:
        gate = pending[0]
        flags = []
        if gate == "seal-ceiling":
            flags = ["--input", path, "--group-key", config["group_key"], "--label-key", config["label_key"]]
            if config["baseline_key"]:
                flags += ["--baseline-key", config["baseline_key"]]
        if shell:
            flags += ["--shell", shell]
        report.update(next_gate=gate, next_command=command("guide", "--state", report["state"],
                                                          "--run", gate, *flags, shell=shell))
    else:
        report.update(verdict=report["evidence"]["verdict"], instruction="Stop here. This comparison covers development groups only.")
