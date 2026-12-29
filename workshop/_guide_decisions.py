"""Development-only comparisons for the guide's binary outcome tables."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import re
from statistics import fmean
from typing import Any

from workshop.dataset_scope import DatasetScope
from workshop.pipeline_ceiling import diagnose_pipeline_ceiling
from workshop.problem_generalizer import (
    HOLDOUT_SPLIT_LABELS, TRAIN_SPLIT_LABELS, VAL_SPLIT_LABELS,
    _CHECK_PAIR_CANDIDATES, _DISCRETE_BASELINE_KEYS, _OUTCOME_CANDIDATES, _PROB_BASELINE_KEYS,
    _PROB_CANDIDATE_KEYS, _RETENTION_PAIR_CANDIDATES, _SPLIT_CANDIDATES,
    _try_binary_int, _try_unit_interval_float, normalize_slice_tags,
)
from workshop.readiness_preflight import measure_readiness
from workshop.sealed_hash_ledger import CryptographicModuloGroupSealer

BASELINES = ("baseline", "baseline_prediction", "rule", *_PROB_BASELINE_KEYS, *_DISCRETE_BASELINE_KEYS)
CANDIDATES = (*(k for k in _PROB_CANDIDATE_KEYS if k != "score"), "prediction", "candidate")
STRICT_PROB_KEYS = frozenset({*_PROB_BASELINE_KEYS, *(k for k in _PROB_CANDIDATE_KEYS if k != "score")})
DIAGNOSTICS = (
    "menu_has_valid_candidate", "true_failure", "verifier_flagged_failure",
    "feature_corrupted", "missing_required_input",
)
_EXCLUDE = {
    *_OUTCOME_CANDIDATES, *_SPLIT_CANDIDATES, *STRICT_PROB_KEYS, *DIAGNOSTICS,
    "scope", "dataset_sha256", "id", "group", "slice", "slices", "arms", "index",
    "loss", "reward", "selected_loss", "baseline_loss", "result", "truth",
    *(key for pair in (*_RETENTION_PAIR_CANDIDATES, *_CHECK_PAIR_CANDIDATES) for key in pair),
}


def _is_prob_value(value: Any) -> bool:
    return _try_unit_interval_float(value, allow_bool=True) is not None or _try_binary_int(value) is not None


def is_prob_column(rows: list[dict], field: str) -> bool:
    return bool(rows) and all(field in row and _is_prob_value(row.get(field)) for row in rows)


def partition(rows: list[dict], group: str, split: str | None, entity_keys: list[str]) -> tuple[list, list, int]:
    """Respect declared cohorts. Otherwise reserve groups before looking at labels."""
    pool = []
    dev = []
    sealed = set()
    owners = {}
    sealer = CryptographicModuloGroupSealer("workshop-guide-v1")
    for row in rows:
        gid = str(row[group]).strip()
        if split:
            value = str(row.get(split, "")).strip().lower()
            if value in TRAIN_SPLIT_LABELS:
                role = "train"
            elif value in VAL_SPLIT_LABELS:
                role = "dev"
            elif value in HOLDOUT_SPLIT_LABELS:
                role = "sealed"
            else:
                raise ValueError(f"Missing or unknown {split} label. Use train, dev or holdout.")
        else:
            role = "sealed" if sealer.is_sealed(gid) else "train"
        if owners.setdefault(gid, role) != role:
            raise ValueError(f"Group split leakage in {group}")
        if role == "sealed":
            sealed.add(gid)
        elif role == "dev":
            dev.append(row)
        else:
            pool.append(row)
    if not dev:
        groups = sorted({str(r[group]).strip() for r in pool},
                        key=lambda gid: hashlib.sha256(("dev:" + gid).encode()).digest())
        reserved = set(groups[:max(1, len(groups) // 4)])
        dev = [row for row in pool if str(row[group]).strip() in reserved]
        pool = [row for row in pool if str(row[group]).strip() not in reserved]
        for gid in reserved:
            owners[gid] = "dev"
    for key in entity_keys:
        if key == group:
            continue
        secondary = {}
        for row in rows:
            role = owners[str(row[group]).strip()]
            value = str(row[key]).strip() if row.get(key) is not None else ""
            if value and secondary.setdefault(value, role) != role:
                raise ValueError(f"Group split leakage in {key}. Keep linked entities in one split.")
    if not pool or not dev:
        raise ValueError("Need independent training and development groups. Add groups before fitting.")
    return pool, dev, len(sealed)


def _is_nested_features(value: Any) -> bool:
    return isinstance(value, (dict, list)) or (
        isinstance(value, str) and value.lstrip().startswith(("{", "["))
    )


def _coerce_feature_value(value: Any) -> str | int | float:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _features(row: dict, group: str, drop_cols: frozenset[str] = frozenset()) -> dict:
    if "features" in row:
        raw = row["features"]
    elif _is_nested_features(row.get("state")):
        raw = row["state"]
    else:
        raw = row
    if isinstance(raw, str) and raw.lstrip().startswith(("{", "[")):
        raw = json.loads(raw)
    if isinstance(raw, list):
        raw = {f"x{i}": value for i, value in enumerate(raw)}
    if not isinstance(raw, dict):
        raw = {"features": raw}
    state = {}
    for name, value in raw.items():
        low = name.lower()
        if name == group or low in _EXCLUDE or low in drop_cols or re.search(r"(_id|_key|_label|_outcome)$", name, re.I):
            continue
        if not isinstance(value, (str, int, float)) or value == "":
            continue
        value = _coerce_feature_value(value)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Non-finite feature {name}")
        state[name] = value
    return state


def _prediction_drop_cols(config: dict) -> frozenset[str]:
    explicit = {str(config[k]).lower() for k in ("baseline_key", "candidate_key") if config.get(k)}
    prob_cols = {str(c).lower() for c in config.get("prob_prediction_cols", ())}
    return frozenset(explicit | prob_cols)


def _observed_state(row: dict, group: str, base: str | None, drop_cols: frozenset[str] = frozenset()) -> dict:
    state = _features(row, group, drop_cols)
    if not state and base:
        # A rule-only table can test whether its observable output is sufficient.
        state = {"rule_output": _prob(row, base)}
    if not state:
        raise ValueError("Supply observed decision-time features in a features object or table columns")
    return state


def _labeled(rows: list[dict], config: dict) -> list[dict]:
    group, label, base = config["group_key"], config["label_key"], config["baseline_key"]
    drop_cols = _prediction_drop_cols(config)
    result = []
    for row in rows:
        target = _try_binary_int(row.get(label))
        if target is None:
            raise ValueError(f"Supply a binary outcome in {label} for each decision")
        result.append({"target": target, "state": _observed_state(row, group, base, drop_cols)})
    return result


def _prob(row: dict, field: str) -> float:
    value = _try_unit_interval_float(row.get(field), allow_bool=True)
    if value is None:
        value = _try_binary_int(row.get(field))
    if value is None:
        raise ValueError(f"{field} must be a decision or probability in [0, 1]")
    return float(value)


def _boost(train: list[dict], dev: list[dict], kinds: dict, prior: float) -> list[float]:
    """Squared-error gradient boosting with depth-one trees and fixed shrinkage."""
    fitted = [prior] * len(train)
    predicted = [prior] * len(dev)
    order = {key: sorted(range(len(train)), key=lambda i: train[i]["state"][key]) for key in kinds}
    for _ in range(16):
        residual = [row["target"] - p for row, p in zip(train, fitted)]
        total = math.fsum(residual)
        best = None
        best_gain = 0.0
        for key, indices in order.items():
            numeric = kinds[key] == "number"
            left, count = 0.0, 0
            for pos, i in enumerate(indices):
                value = train[i]["state"][key]
                left += residual[i]
                count += 1
                if pos + 1 < len(indices) and train[indices[pos + 1]]["state"][key] == value:
                    continue
                other = len(train) - count
                if other:
                    gain = left * left / count + (total - left) ** 2 / other
                    if gain > best_gain:
                        best_gain = gain
                        best = key, numeric, value, left / count, (total - left) / other
                if not numeric:
                    left, count = 0.0, 0
        if best is None:
            break
        key, numeric, threshold, lo, hi = best
        for rows, predictions in ((train, fitted), (dev, predicted)):
            for i, row in enumerate(rows):
                value = row["state"][key]
                goes_left = value <= threshold if numeric else value == threshold
                predictions[i] += 0.2 * (lo if goes_left else hi)
    return [min(1.0, max(0.0, value)) for value in predicted]


def _bakeoff(train: list, dev: list, source_rows: list, keys: dict, fp: float, fn: float) -> tuple[dict, list]:
    """Compare the proposed policy with four baselines on one untouched development panel."""
    prior = fmean(row["target"] for row in train)
    lookup = defaultdict(list)
    features = sorted(train[0]["state"])
    kinds = {k: "category" if isinstance(train[0]["state"][k], str) else "number" for k in features}

    def signature(row):
        return tuple(row["state"][k] for k in features)

    for row in train:
        lookup[signature(row)].append(row["target"])
    rates = {k: fmean(v) for k, v in lookup.items()}
    base, candidate = keys["baseline_key"], keys["candidate_key"]
    arms = {
        "baseline" if base else "always_negative": [_prob(r, base) if base else 0.0 for r in source_rows],
        "prevalence": [prior] * len(dev),
        "lookup": [rates.get(signature(r), prior) for r in dev],
        "gbdt": _boost(train, dev, kinds, prior),
    }
    challenger = "candidate" if candidate else "tree"
    if candidate:
        arms[challenger] = [_prob(row, candidate) for row in source_rows]
    else:
        from decision_workshop import tree

        model = tree.fit(kinds, train, [0, 1])
        counts = [tree.predict_counts(model, r["state"]) for r in dev]
        arms[challenger] = [c[1] / (c[0] + c[1]) for c in counts]

    threshold = fp / (fp + fn)
    scores = {}
    for name, predictions in arms.items():
        false_pos = sum(p >= threshold and not r["target"] for p, r in zip(predictions, dev))
        false_neg = sum(p < threshold and r["target"] for p, r in zip(predictions, dev))
        scores[name] = {"fp": false_pos, "fn": false_neg,
                        "mean_cost": fp * (false_pos / len(dev)) + fn * (false_neg / len(dev))}
    best = min((arm for arm in arms if arm != challenger), key=lambda name: scores[name]["mean_cost"])
    panel = [
        {"case_id": str(i), "group_id": raw[keys["group_key"]], "y": row["target"],
         "baseline_prob": arms[best][i], "prob": arms[challenger][i],
         "slices": normalize_slice_tags(raw.get(keys["slice_key"]))}
        for i, (row, raw) in enumerate(zip(dev, source_rows))
    ]
    return {"arms": scores, "best_baseline": best, "challenger": challenger,
            "development_rows": len(dev), "threshold": threshold}, panel


def decision_step(gate: str, rows: list, config: dict, source: DatasetScope, completed: list) -> dict[str, Any]:
    group = config["group_key"]
    pool, development, sealed_count = partition(rows, group, config["split_key"], config["entity_keys"])
    train = _labeled(pool, config)
    if gate == "seal-ceiling":
        keys = train[0]["state"].keys()
        drop_cols = _prediction_drop_cols(config)
        dev_states = [_observed_state(r, group, config["baseline_key"], drop_cols) for r in development]
        if any(
            state.keys() != keys
            or any(isinstance(state[k], str) != isinstance(train[0]["state"][k], str) for k in keys)
            for state in (*(r["state"] for r in train), *dev_states)
        ):
            raise ValueError("Use the same decision-time features on every training row")
        bound = diagnose_pipeline_ceiling([
            {"target_action": str(r["target"]), "stage_states": {"features": r["state"]}} for r in train
        ])
        features = sorted(set(train[0]["state"]) - set(bound.quarantined_fields))
        if not features:
            raise ValueError("Only identifier-like fields remain. Supply decision-time features.")
        return {"training_groups": len({str(r[group]).strip() for r in pool}),
                "development_groups": len({str(r[group]).strip() for r in development}),
                "sealed_groups": sealed_count, "features": features,
                "training_ceiling": bound.final_ceiling_accuracy, "quarantined": list(bound.quarantined_fields)}

    dev = _labeled(development, config)
    features = completed[0]["evidence"]["features"]
    for row in train + dev:
        for key in features:
            if key not in row["state"] or isinstance(row["state"][key], str) != isinstance(train[0]["state"][key], str):
                raise ValueError(f"Missing or inconsistent feature {key}")
        row["state"] = {key: row["state"][key] for key in features}
    if gate == "preflight":
        if any(set(DIAGNOSTICS).intersection(r) for r in pool):
            return measure_readiness(pool, source)
        # A binary label alone says nothing about a menu generator or verifier.
        return {"verdict": "DEVELOPMENT_ONLY", "measurement_status": "UNMEASURED_ON_THIS_SCOPE",
                "go_for_training": False, "checked": ["binary_labels", "feature_types", "disjoint_groups"]}

    fp, fn = config["fp_cost"], config["fn_cost"]
    scores, panel = _bakeoff(train, dev, development, config, fp, fn)
    if gate == "five-way-bakeoff":
        return scores
    if gate != "ratchet" or scores != completed[-1]["evidence"]:
        raise ValueError("Ratchet requires a reproducible five-way bakeoff on this dataset")
    from workshop.next_step_advisor import ratchet_compare

    result = ratchet_compare(None, panel, fp_cost=fp, fn_cost=fn, candidate_label=scores["challenger"],
                             provenance=source)
    return {"verdict": result.verdict, "gates_passed": result.gates_passed,
            "reason": result.primary_reason, "metrics_delta": result.metrics_delta, "development_only": True}
