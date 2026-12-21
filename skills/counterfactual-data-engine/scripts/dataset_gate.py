#!/usr/bin/env python3
"""Counterfactual dataset hygiene auditor and SHA-256 group-split sealer (stdlib only)."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Optional, Sequence

VALID_SPLITS = frozenset({"train", "val", "validation", "dev", "test", "holdout"})
_STRICT_ID_OR_TIME_TOKENS = frozenset(
    {
        "id",
        "ids",
        "uuid",
        "uuids",
        "guid",
        "guids",
        "nonce",
        "nonces",
        "reqid",
        "requestid",
        "traceid",
        "spanid",
        "caseid",
        "sessionid",
        "rowid",
        "jobid",
        "userid",
        "timestamp",
        "timestamps",
        "ts",
        "time",
        "datetime",
        "epoch",
        "created",
        "updated",
        "recorded",
        "logged",
        "rownum",
        "rowindex",
        "serial",
        "cursor",
        "hash",
        "token",
        "fingerprint",
    }
)
_DISCRETE_INDEX_TOKENS = frozenset({"seq", "sequence", "index", "idx", "offset", "key"})
_STRICT_ID_OR_TIME_SUFFIXES = ("_at", "_ts", "_id", "_uuid", "_guid", "_time")
CANDIDATE_META_KEYS = frozenset(
    {
        "id",
        "candidate_id",
        "action",
        "name",
        "admissible",
        "violated_constraints",
        "downstream_outcome",
        "verified_good",
        "outcome",
        "chosen",
        "label",
    }
)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    try:
        return math.isfinite(float(val))
    except (OverflowError, TypeError, ValueError):
        return False


def _has_overflowing_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return False
    if isinstance(value, (int, float)):
        return not _is_finite_number(value)
    if isinstance(value, Mapping):
        return any(_has_overflowing_number(k) or _has_overflowing_number(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_has_overflowing_number(item) for item in value)
    return False


def _normalize_numeric_tree(value: Any) -> Any:
    if isinstance(value, bool):
        return ["b", value]
    if value is None:
        return ["n", None]
    if isinstance(value, str):
        return ["s", value]
    if isinstance(value, int):
        return ["q", str(value)]
    if isinstance(value, float) and _is_finite_number(value):
        frac = Fraction(value)
        rep = str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
        return ["q", rep]
    if isinstance(value, Mapping):
        return ["m", [[str(k), _normalize_numeric_tree(v)] for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))]]
    if isinstance(value, (list, tuple)):
        return ["l", [_normalize_numeric_tree(v) for v in value]]
    return ["o", repr(value)]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _split_field_tokens(field_name: str) -> tuple[str, list[str]]:
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", field_name).lower()
    norm = re.sub(r"[^a-z0-9]+", "_", camel_split).strip("_")
    tokens = [tok for tok in norm.split("_") if tok]
    return norm, tokens


def _is_strict_id_or_time_field(field_name: str) -> bool:
    norm, tokens = _split_field_tokens(field_name)
    if any(tok in _STRICT_ID_OR_TIME_TOKENS for tok in tokens):
        return True
    return norm.endswith(_STRICT_ID_OR_TIME_SUFFIXES)


def _is_discrete_id_field(field_name: str) -> bool:
    if _is_strict_id_or_time_field(field_name):
        return True
    norm, tokens = _split_field_tokens(field_name)
    if norm in _DISCRETE_INDEX_TOKENS or norm.endswith(("_seq", "_key")):
        return True
    return any(tok in _DISCRETE_INDEX_TOKENS for tok in tokens)


def _sha256_fold_bucket(group_id: str) -> int:
    digest = hashlib.sha256(group_id.encode("utf-8")).digest()
    return int.from_bytes(digest, "big") % 100


def _assign_sha256_split(group_id: str) -> str:
    bucket = _sha256_fold_bucket(group_id)
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


def _extract_candidate_features(
    cand: Mapping[str, Any],
    record_cand_map: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    for subkey in ("features", "descriptors", "projected_features"):
        sub = cand.get(subkey)
        if isinstance(sub, Mapping):
            return dict(sub)
    cid = cand.get("id", cand.get("candidate_id"))
    if isinstance(record_cand_map, Mapping) and cid is not None and str(cid) in record_cand_map:
        mapped = record_cand_map[str(cid)]
        if isinstance(mapped, Mapping):
            return dict(mapped)
    return {k: v for k, v in cand.items() if k not in CANDIDATE_META_KEYS}


def _build_demo_leaky_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    # Plants all 4 dataset defects across 10 records:
    # 1) GROUP_SPLIT_LEAKAGE: grp-alpha appears in both 'train' and 'test'
    # 2) HIGH_CARDINALITY_MEMORIZATION: state_features.request_uuid is unique per row (1.0 > 0.85)
    # 3) CANDIDATE_BLIND_FEATURES: identical per-candidate descriptors on every candidate
    # 4) OVER_ZEALOUS_GUARD_FALSE_VETO: admissible=False on verified-good candidates (30% > 2%)
    for idx in range(10):
        gid = "grp-alpha" if idx in (0, 9) else f"grp-{idx // 2:02d}"
        split = "test" if idx >= 8 else "train"
        false_veto = idx in (1, 4, 7)
        records.append(
            {
                "group_id": gid,
                "split": split,
                "state_features": {
                    "request_uuid": f"req-9940-{idx:04d}",
                    "queue_tier": "burst" if idx % 2 == 0 else "steady",
                    "active_shards": 4 + (idx % 3),
                },
                "candidates": [
                    {
                        "id": "opt_a",
                        "features": {"constant_tag": 1},
                        "admissible": not false_veto,
                        "violated_constraints": [{"code": "SOFT_PREF_AS_HARD_RULE", "margin": -0.1}]
                        if false_veto
                        else [],
                        "verified_good": True,
                        "downstream_outcome": {"passed": True, "score": 0.92},
                    },
                    {
                        "id": "opt_b",
                        "features": {"constant_tag": 1},
                        "admissible": True,
                        "violated_constraints": [],
                        "verified_good": False,
                        "downstream_outcome": {"passed": False, "score": 0.35},
                    },
                ],
            }
        )
    return records


def _build_demo_clean_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    group_ids = ("grp-east-01", "grp-east-02", "grp-west-01", "grp-west-02", "grp-core-01", "grp-core-02")
    queue_tiers = ("steady", "elevated", "burst")
    for idx in range(12):
        gid = group_ids[idx // 2]
        split = _assign_sha256_split(gid)
        q_tier = queue_tiers[idx % 3]
        headroom = 20 + 10 * (idx % 3)
        records.append(
            {
                "group_id": gid,
                "split": split,
                "state_features": {
                    "queue_tier": q_tier,
                    "headroom_pct": headroom,
                    "active_shards": 4 + 2 * (idx % 2),
                },
                "candidates": [
                    {
                        "id": "staggered_batch",
                        "features": {"uncontended_share": 0.91, "contention_count": 0, "headroom_margin": 0.24},
                        "admissible": True,
                        "violated_constraints": [],
                        "verified_good": True,
                        "downstream_outcome": {"passed": True, "score": 0.94},
                    },
                    {
                        "id": "balanced_queue",
                        "features": {"uncontended_share": 0.78, "contention_count": 1, "headroom_margin": 0.14},
                        "admissible": True,
                        "violated_constraints": [],
                        "verified_good": True,
                        "downstream_outcome": {"passed": True, "score": 0.86},
                    },
                    {
                        "id": "greedy_burst",
                        "features": {"uncontended_share": 0.22, "contention_count": 5, "headroom_margin": -0.18},
                        "admissible": False,
                        "violated_constraints": [{"code": "CAPACITY_HEADROOM", "margin": -0.18}],
                        "verified_good": False,
                        "downstream_outcome": {"passed": False, "score": 0.12},
                    },
                ],
            }
        )
    return records


def _parse_records(lines: Sequence[str]) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(
                stripped,
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite JSON constant {c}")),
            )
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            errors.append(f"line {idx}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            errors.append(f"line {idx}: expected JSON object")
            continue
        try:
            has_overflow = _has_overflowing_number(obj)
        except RecursionError:
            errors.append(f"line {idx}: JSON nesting depth limit exceeded")
            continue
        if has_overflow:
            errors.append(f"line {idx}: record contains overflowing or non-finite numeric value")
            continue
        gid = obj.get("group_id")
        if not isinstance(gid, str) or not gid.strip():
            errors.append(f"line {idx}: missing non-empty string 'group_id'")
            continue
        state_features = obj.get("state_features")
        if not isinstance(state_features, dict):
            errors.append(f"line {idx}: missing object 'state_features'")
            continue
        candidates = obj.get("candidates")
        if not isinstance(candidates, list) or len(candidates) == 0:
            errors.append(f"line {idx}: 'candidates' must be a non-empty list")
            continue
        if not all(isinstance(c, dict) for c in candidates):
            errors.append(f"line {idx}: every item in 'candidates' must be an object")
            continue
        bad_cand = False
        seen_cids: set[str] = set()
        for c_idx, cand in enumerate(candidates, start=1):
            raw_cid = next(
                (cand.get(k) for k in ("id", "candidate_id", "action", "name") if cand.get(k) is not None),
                None,
            )
            if (
                isinstance(raw_cid, bool)
                or not isinstance(raw_cid, (str, int))
                or (isinstance(raw_cid, str) and not raw_cid.strip())
            ):
                errors.append(
                    f"line {idx}, candidate {c_idx}: missing non-empty candidate identifier "
                    "('id', 'candidate_id', 'action', or 'name')"
                )
                bad_cand = True
                break
            norm_cid = str(raw_cid).strip()
            if norm_cid in seen_cids:
                errors.append(f"line {idx}: duplicate candidate identifier {norm_cid!r} within candidates[]")
                bad_cand = True
                break
            seen_cids.add(norm_cid)
            if not isinstance(cand.get("admissible"), bool):
                errors.append(f"line {idx}, candidate {c_idx}: 'admissible' must be a boolean")
                bad_cand = True
                break
            outcome = cand.get("downstream_outcome")
            if outcome is not None and not isinstance(outcome, dict):
                errors.append(f"line {idx}, candidate {c_idx}: 'downstream_outcome' must be an object or null")
                bad_cand = True
                break
        if bad_cand:
            continue
        if "split" in obj and obj["split"] is not None:
            sp = str(obj["split"]).strip().lower()
            if sp not in VALID_SPLITS:
                errors.append(f"line {idx}: unrecognized split {obj['split']!r}")
                continue
        records.append(obj)
    if not records and not errors:
        errors.append("input contained zero records")
    return records, errors


def audit_dataset(
    records: Sequence[Mapping[str, Any]],
    *,
    max_false_veto: float,
    max_blind_share: float,
    max_singleton_share: float,
    min_multi_candidate_share: float = 0.50,
) -> dict[str, Any]:
    violations: list[dict[str, Any]] = []

    empty_sf_records = sum(
        1
        for rec in records
        if not isinstance(rec.get("state_features"), Mapping)
        or not any(v is not None for v in rec["state_features"].values())
    )
    if empty_sf_records > 0:
        violations.append(
            {
                "code": "EMPTY_STATE_FEATURES",
                "empty_records": empty_sf_records,
                "record_count": len(records),
                "message": f"{empty_sf_records} record(s) have empty or all-null state_features",
            }
        )

    # 1. Cross-split group_id leakage + deterministic SHA-256 80/10/10 assignments
    splits_by_group: dict[str, set[str]] = {}
    sha256_assignments: dict[str, dict[str, Any]] = {}
    explicit_split_rows = 0
    for rec in records:
        gid = str(rec["group_id"]).strip()
        if gid not in sha256_assignments:
            sha256_assignments[gid] = {
                "bucket": _sha256_fold_bucket(gid),
                "assigned_split": _assign_sha256_split(gid),
            }
        raw_split = rec.get("split")
        if raw_split is not None:
            explicit_split_rows += 1
            norm_split = str(raw_split).strip().lower()
            splits_by_group.setdefault(gid, set()).add(norm_split)

    leaked_groups = {
        gid: sorted(sps) for gid, sps in sorted(splits_by_group.items()) if len(sps) > 1
    }
    if leaked_groups:
        violations.append(
            {
                "code": "GROUP_SPLIT_LEAKAGE",
                "leaked_groups": leaked_groups,
                "message": f"{len(leaked_groups)} group_id(s) appear across multiple splits",
            }
        )

    # 2. High-cardinality ID memorization on state_features keys (>= 8 records)
    values_by_key: dict[str, list[Any]] = {}
    for rec in records:
        sf = rec.get("state_features")
        if isinstance(sf, Mapping):
            for key, val in sf.items():
                if val is not None:
                    values_by_key.setdefault(str(key), []).append(val)

    memorization_keys: list[dict[str, Any]] = []
    for key in sorted(values_by_key.keys()):
        vals = values_by_key[key]
        if len(vals) < 8 or all(isinstance(v, bool) for v in vals):
            continue
        all_strings = all(type(v) is str for v in vals)
        all_ints = all(type(v) is int for v in vals)
        all_nums = all(type(v) in (int, float) and not isinstance(v, bool) for v in vals)
        all_id_scalars = all(type(v) in (str, int) for v in vals)
        counts = Counter(_canonical_json(_normalize_numeric_tree(v)) for v in vals)
        is_epoch_or_seq = False
        if all_ints:
            if min(abs(v) for v in vals) >= 100_000_000:
                is_epoch_or_seq = True
            elif len(counts) == len(vals) and (max(vals) - min(vals) == len(vals) - 1):
                is_epoch_or_seq = True
        elif all_nums:
            fvals = [float(v) for v in vals]
            if min(abs(v) for v in fvals) >= 946_684_800.0 and (
                fvals == sorted(fvals) or fvals == sorted(fvals, reverse=True)
            ):
                is_epoch_or_seq = True
        # Continuous float measurements (e.g. price_index, cpu_load) are not ID keys unless named as an unambiguous ID/timestamp or carrying epoch timestamps.
        if (
            not all_strings
            and not is_epoch_or_seq
            and not _is_strict_id_or_time_field(key)
            and not (all_id_scalars and _is_discrete_id_field(key))
        ):
            continue
        singleton_count = sum(1 for c in counts.values() if c == 1)
        singleton_share = singleton_count / len(vals)
        if singleton_share > max_singleton_share:
            memorization_keys.append(
                {
                    "field": key,
                    "present_count": len(vals),
                    "distinct_count": len(counts),
                    "singleton_count": singleton_count,
                    "singleton_share": round(singleton_share, 6),
                }
            )
    if memorization_keys:
        violations.append(
            {
                "code": "HIGH_CARDINALITY_MEMORIZATION",
                "fields": memorization_keys,
                "max_singleton_share": max_singleton_share,
                "message": (
                    f"{len(memorization_keys)} state_features key(s) exceed "
                    f"--max-singleton-share={max_singleton_share:.4f}"
                ),
            }
        )

    # 3. Counterfactual coverage (>= 2 admissible candidates) & candidate-blind descriptor check
    multi_cand_count = 0
    multi_admissible_count = 0
    blind_record_indices: list[int] = []
    for idx, rec in enumerate(records):
        cands = rec.get("candidates", ())
        if not isinstance(cands, Sequence):
            continue
        admissible_cands = [c for c in cands if isinstance(c, Mapping) and c.get("admissible") is True]
        if len(admissible_cands) >= 2:
            multi_admissible_count += 1
        if len(cands) < 2:
            continue
        multi_cand_count += 1
        rec_cand_map = rec.get("candidate_features")
        cmap = rec_cand_map if isinstance(rec_cand_map, Mapping) else None
        projected = [
            _canonical_json(_normalize_numeric_tree(_extract_candidate_features(c, cmap)))
            for c in cands
        ]
        all_empty = all(not _extract_candidate_features(c, cmap) for c in cands)
        zero_variance = len(set(projected)) <= 1
        admissible_zero_var = False
        if len(admissible_cands) >= 2:
            adm_proj = [
                _canonical_json(_normalize_numeric_tree(_extract_candidate_features(c, cmap)))
                for c in admissible_cands
            ]
            admissible_zero_var = len(set(adm_proj)) <= 1
        if all_empty or zero_variance or admissible_zero_var:
            blind_record_indices.append(idx)

    multi_adm_share = (multi_admissible_count / len(records)) if records else 0.0
    if multi_admissible_count == 0 or multi_adm_share + 1e-12 < min_multi_candidate_share:
        violations.append(
            {
                "code": "INSUFFICIENT_COUNTERFACTUAL_COVERAGE",
                "multi_admissible_records": multi_admissible_count,
                "multi_candidate_records": multi_cand_count,
                "record_count": len(records),
                "multi_admissible_share": round(multi_adm_share, 6),
                "min_multi_candidate_share": min_multi_candidate_share,
                "message": (
                    f"records with >= 2 admissible candidates share {multi_adm_share:.4f} is below "
                    f"--min-multi-candidate-share={min_multi_candidate_share:.4f}"
                ),
            }
        )

    blind_share = (len(blind_record_indices) / multi_cand_count) if multi_cand_count > 0 else 0.0
    if multi_cand_count > 0 and blind_share > max_blind_share:
        violations.append(
            {
                "code": "CANDIDATE_BLIND_FEATURES",
                "blind_records": len(blind_record_indices),
                "multi_candidate_records": multi_cand_count,
                "blind_share": round(blind_share, 6),
                "max_blind_share": max_blind_share,
                "message": (
                    f"candidate-blind share {blind_share:.4f} exceeds --max-blind-share={max_blind_share:.4f}"
                ),
            }
        )

    # 4. Over-zealous guard false-veto audit
    verified_positive_count = 0
    false_veto_count = 0
    for rec in records:
        for cand in rec.get("candidates", ()):
            outcome = cand.get("downstream_outcome")
            is_positive = (cand.get("verified_good") is True) or (
                isinstance(outcome, Mapping) and outcome.get("passed") is True
            )
            if is_positive:
                verified_positive_count += 1
                if cand.get("admissible") is False:
                    false_veto_count += 1

    if verified_positive_count == 0:
        violations.append(
            {
                "code": "ZERO_VERIFIED_POSITIVES",
                "message": (
                    "dataset contains zero verified-positive candidates "
                    "(verified_good=true or downstream_outcome.passed=true)"
                ),
            }
        )

    false_veto_rate = (false_veto_count / verified_positive_count) if verified_positive_count > 0 else 0.0
    if verified_positive_count > 0 and false_veto_rate > max_false_veto:
        violations.append(
            {
                "code": "OVER_ZEALOUS_GUARD_FALSE_VETO",
                "false_veto_count": false_veto_count,
                "verified_positive_count": verified_positive_count,
                "false_veto_rate": round(false_veto_rate, 6),
                "max_false_veto": max_false_veto,
                "message": (
                    f"guard false-veto rate {false_veto_rate:.4f} exceeds --max-false-veto={max_false_veto:.4f}"
                ),
            }
        )

    fold_counts = Counter(info["assigned_split"] for info in sha256_assignments.values())
    return {
        "passed": len(violations) == 0,
        "record_count": len(records),
        "distinct_groups": len(sha256_assignments),
        "explicit_split_records": explicit_split_rows,
        "metrics": {
            "leaked_group_count": len(leaked_groups),
            "high_cardinality_fields": [m["field"] for m in memorization_keys],
            "multi_candidate_records": multi_cand_count,
            "blind_record_count": len(blind_record_indices),
            "blind_share": round(blind_share, 6),
            "verified_positive_candidates": verified_positive_count,
            "false_veto_candidates": false_veto_count,
            "false_veto_rate": round(false_veto_rate, 6),
        },
        "sha256_split_counts": {
            "train": fold_counts.get("train", 0),
            "val": fold_counts.get("val", 0),
            "test": fold_counts.get("test", 0),
        },
        "sha256_group_assignments": dict(sorted(sha256_assignments.items())),
        "violations": violations,
    }


def _render_text(report: Mapping[str, Any]) -> str:
    status = "PASS" if report["passed"] else "REFUSED"
    metrics = report["metrics"]
    lines = [
        f"Dataset Gate: {status} (records={report['record_count']}, groups={report['distinct_groups']})",
        f"  blind_share={metrics['blind_share']:.4f} false_veto_rate={metrics['false_veto_rate']:.4f} "
        f"leaked_groups={metrics['leaked_group_count']} "
        f"memorization_fields={len(metrics['high_cardinality_fields'])}",
    ]
    for item in report.get("violations", ()):
        lines.append(f"  VIOLATION [{item['code']}]: {item['message']}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit counterfactual JSONL datasets for group leakage, ID memorization, blind features, and false vetoes."
    )
    parser.add_argument("input_path", nargs="?", help="Path to records.jsonl or '-' for stdin.")
    parser.add_argument("--demo", action="store_true", help="Run planted defective dataset demo (exits 2).")
    parser.add_argument("--demo-clean", action="store_true", help="Run clean counterfactual dataset demo (exits 0).")
    parser.add_argument("--max-false-veto", type=float, default=0.02, help="Max false-veto rate on verified positives.")
    parser.add_argument("--max-blind-share", type=float, default=0.05, help="Max candidate-blind multi-option share.")
    parser.add_argument(
        "--max-singleton-share",
        type=float,
        default=0.85,
        help="Max singleton value share on state_features keys with >= 8 rows.",
    )
    parser.add_argument(
        "--min-multi-candidate-share",
        type=float,
        default=0.50,
        help="Minimum share of records evaluating >= 2 counterfactual candidates (default: 0.50).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    args = parser.parse_args(argv)

    if args.demo and args.demo_clean:
        sys.stderr.write("error: choose at most one of --demo or --demo-clean\n")
        return 2
    for flag_name, val in (
        ("--max-false-veto", args.max_false_veto),
        ("--max-blind-share", args.max_blind_share),
        ("--max-singleton-share", args.max_singleton_share),
        ("--min-multi-candidate-share", args.min_multi_candidate_share),
    ):
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            sys.stderr.write(f"error: {flag_name} must be in [0.0, 1.0]\n")
            return 2

    if args.demo:
        records = _build_demo_leaky_records()
    elif args.demo_clean:
        records = _build_demo_clean_records()
    else:
        if not args.input_path:
            sys.stderr.write("error: supply <records.jsonl>, '-', --demo, or --demo-clean\n")
            return 2
        try:
            if args.input_path == "-":
                raw_lines = sys.stdin.read().splitlines()
            else:
                path = Path(args.input_path)
                if not path.is_file():
                    sys.stderr.write(f"error: file not found: {args.input_path}\n")
                    return 2
                raw_lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            sys.stderr.write(f"error: unable to read input ({exc})\n")
            return 2
        records, parse_errors = _parse_records(raw_lines)
        if parse_errors:
            payload = {"passed": False, "violations": [{"code": "SCHEMA_ERROR", "message": e} for e in parse_errors]}
            if args.json:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                for err in parse_errors:
                    sys.stderr.write(f"SCHEMA_ERROR: {err}\n")
            return 2

    try:
        report = audit_dataset(
            records,
            max_false_veto=args.max_false_veto,
            max_blind_share=args.max_blind_share,
            max_singleton_share=args.max_singleton_share,
            min_multi_candidate_share=args.min_multi_candidate_share,
        )
    except RecursionError as exc:
        msg = f"maximum recursion depth exceeded ({exc})"
        if args.json:
            print(json.dumps({"passed": False, "violations": [{"code": "SCHEMA_ERROR", "message": msg}]}, indent=2, sort_keys=True))
        else:
            sys.stderr.write(f"SCHEMA_ERROR: {msg}\n")
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_render_text(report))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
