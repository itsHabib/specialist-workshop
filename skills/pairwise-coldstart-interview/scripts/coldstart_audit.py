#!/usr/bin/env python3
"""Pairwise cold-start interview auditor, hard-veto conflict checker, and 5-fold Occam bakeoff (stdlib only)."""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Optional, Sequence

VALID_CHOICES = frozenset({"A", "B", "tie", "pass_both"})
_CHOICE_ALIASES = {
    "A": "A",
    "B": "B",
    "tie": "tie",
    "pass_both": "pass_both",
    "pick_a": "A",
    "pick_b": "B",
    "both_great": "tie",
}
DECISIVE_CHOICES = frozenset({"A", "B", "tie"})
VALID_TAGS = frozenset({"dose_nudge", "context_mismatch", "state_mismatch", "hard_veto", "hard_veto_candidate"})
VALID_RULE_OPS = frozenset({"==", "!=", "<=", "<", ">=", ">", "in"})


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _strict_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if type(left) is int and type(right) is int:
        return left == right
    if _is_number(left) and _is_number(right):
        return abs(Fraction(left) - Fraction(right)) <= Fraction(1, 10**9)
    return left == right


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _has_overflowing_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return False
    if isinstance(value, (int, float)):
        return not _is_number(value)
    if isinstance(value, Mapping):
        return any(_has_overflowing_number(k) or _has_overflowing_number(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return any(_has_overflowing_number(v) for v in value)
    return False


def _normalize_num_tree(value: Any) -> Any:
    if isinstance(value, bool):
        return ["b", value]
    if value is None:
        return ["n", None]
    if isinstance(value, str):
        return ["s", value]
    if type(value) is int:
        return ["q", str(value)]
    if type(value) is float and _is_number(value):
        frac = Fraction(value)
        rep = str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
        return ["q", rep]
    if isinstance(value, Mapping):
        return ["m", [[str(k), _normalize_num_tree(v)] for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))]]
    if isinstance(value, (list, tuple)):
        return ["l", [_normalize_num_tree(v) for v in value]]
    return ["o", repr(value)]


def _card_canonical(card: Mapping[str, Any]) -> str:
    return _canonical_json(
        {
            "archetype": card["archetype"],
            "features": _normalize_num_tree(card["features"]),
        }
    )


def _pair_fingerprint(ev: Mapping[str, Any]) -> str:
    ca = _card_canonical(ev["card_a"])
    cb = _card_canonical(ev["card_b"])
    ordered_cards = [ca, cb] if ca <= cb else [cb, ca]
    raw = _canonical_json({"context": _normalize_num_tree(ev["context"]), "pair": ordered_cards})
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _eval_mapping_predicate(mapping: Mapping[str, Any], field: str, op: str, expected: Any) -> bool:
    if field not in mapping or mapping[field] is None:
        return False
    val = mapping[field]
    if op == "==":
        return _strict_equal(val, expected)
    if op == "!=":
        return not _strict_equal(val, expected)
    if op == "in":
        if not isinstance(expected, (list, tuple)):
            return False
        return any(_strict_equal(val, item) for item in expected)
    if not (_is_number(val) and _is_number(expected)):
        return False
    fval = Fraction(val)
    ftarget = Fraction(expected)
    eps = Fraction(0) if (type(val) is int and type(expected) is int) else Fraction(1, 10**12)
    if op == "<=":
        return fval <= ftarget + eps
    if op == "<":
        return fval < ftarget - eps
    if op == ">=":
        return fval >= ftarget - eps
    if op == ">":
        return fval > ftarget + eps
    return False


def _context_clauses_match(context: Mapping[str, Any], clauses: Sequence[Mapping[str, Any]]) -> bool:
    if not clauses:
        return True
    return all(
        _eval_mapping_predicate(context, str(c["field"]), str(c.get("op") or "=="), c["value"])
        for c in clauses
    )


def _card_matches_predicate(card: Mapping[str, Any], field: str, op: str, expected: Any) -> bool:
    combined: dict[str, Any] = {"archetype": card.get("archetype")}
    features = card.get("features")
    if isinstance(features, Mapping):
        combined.update(features)
    return _eval_mapping_predicate(combined, field, op, expected)


def _build_demo_events(*, inject_conflict: bool) -> list[dict[str, Any]]:
    # 15-round scheduling & routing cold-start interview:
    # Rounds 1-5: space-filling archetypes
    # Rounds 6-13: controlled 1-factor twins (differ on == 1 feature key)
    # Rounds 14-15: hard-veto rejection + tie-break probe
    events: list[dict[str, Any]] = [
        {
            "round": 1,
            "context": {"backlog": "high", "sla_min": 15},
            "card_a": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "deadline", "concurrency_cap": 6, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "eager_flood",
                "features": {"priority_mode": "fifo", "concurrency_cap": 16, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "A",
            "tag": None,
            "veto_predicate": None,
        },
        {
            "round": 2,
            "context": {"backlog": "steady", "sla_min": 30},
            "card_a": {
                "archetype": "batched_queue",
                "features": {"priority_mode": "deadline", "concurrency_cap": 4, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "eager_flood",
                "features": {"priority_mode": "fifo", "concurrency_cap": 16, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "A",
            "tag": None,
            "veto_predicate": None,
        },
        {
            "round": 3,
            "context": {"backlog": "high", "sla_min": 10},
            "card_a": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "deadline", "concurrency_cap": 6, "route_mode": "cross_region", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "batched_queue",
                "features": {"priority_mode": "fifo", "concurrency_cap": 4, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "A",
            "tag": None,
            "veto_predicate": None,
        },
        {
            "round": 4,
            "context": {"backlog": "steady", "sla_min": 45},
            "card_a": {
                "archetype": "eager_flood",
                "features": {"priority_mode": "fifo", "concurrency_cap": 16, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "deadline", "concurrency_cap": 6, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "B",
            "tag": "dose_nudge",
            "veto_predicate": None,
        },
        {
            "round": 5,
            "context": {"backlog": "high", "sla_min": 20},
            "card_a": {
                "archetype": "batched_queue",
                "features": {"priority_mode": "deadline", "concurrency_cap": 6, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "deadline", "concurrency_cap": 6, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "tie",
            "tag": None,
            "veto_predicate": None,
        },
        # Controlled 1-factor twins (8 rounds, identical except 1 key):
        {
            "round": 6,
            "context": {"backlog": "high", "sla_min": 15},
            "card_a": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "deadline", "concurrency_cap": 6, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "fifo", "concurrency_cap": 6, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "A",
            "tag": None,
            "veto_predicate": None,
        },
        {
            "round": 7,
            "context": {"backlog": "high", "sla_min": 15},
            "card_a": {
                "archetype": "batched_queue",
                "features": {"priority_mode": "fifo", "concurrency_cap": 4, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "batched_queue",
                "features": {"priority_mode": "deadline", "concurrency_cap": 4, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "B",
            "tag": None,
            "veto_predicate": None,
        },
        {
            "round": 8,
            "context": {"backlog": "steady", "sla_min": 30},
            "card_a": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "deadline", "concurrency_cap": 6, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "deadline", "concurrency_cap": 16, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "A",
            "tag": None,
            "veto_predicate": None,
        },
        {
            "round": 9,
            "context": {"backlog": "steady", "sla_min": 30},
            "card_a": {
                "archetype": "batched_queue",
                "features": {"priority_mode": "deadline", "concurrency_cap": 16, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "batched_queue",
                "features": {"priority_mode": "deadline", "concurrency_cap": 4, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "B",
            "tag": None,
            "veto_predicate": None,
        },
        {
            "round": 10,
            "context": {"backlog": "high", "sla_min": 20},
            "card_a": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "fifo", "concurrency_cap": 8, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "deadline", "concurrency_cap": 8, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "B",
            "tag": None,
            "veto_predicate": None,
        },
        {
            "round": 11,
            "context": {"backlog": "high", "sla_min": 12},
            "card_a": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "deadline", "concurrency_cap": 6, "route_mode": "cross_region", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "deadline", "concurrency_cap": 16, "route_mode": "cross_region", "unbounded_retry": False},
            },
            "choice": "A",
            "tag": "context_mismatch",
            "veto_predicate": None,
        },
        {
            "round": 12,
            "context": {"backlog": "steady", "sla_min": 40},
            "card_a": {
                "archetype": "eager_flood",
                "features": {"priority_mode": "fifo", "concurrency_cap": 12, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "eager_flood",
                "features": {"priority_mode": "deadline", "concurrency_cap": 12, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "B",
            "tag": None,
            "veto_predicate": None,
        },
        {
            "round": 13,
            "context": {"backlog": "high", "sla_min": 15},
            "card_a": {
                "archetype": "batched_queue",
                "features": {"priority_mode": "deadline", "concurrency_cap": 6, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "batched_queue",
                "features": {"priority_mode": "deadline", "concurrency_cap": 14, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "A",
            "tag": None,
            "veto_predicate": None,
        },
        {
            "round": 14,
            "context": {"backlog": "high", "sla_min": 10},
            "card_a": {
                "archetype": "eager_flood",
                "features": {"priority_mode": "fifo", "concurrency_cap": 16, "route_mode": "cross_region", "unbounded_retry": True},
            },
            "card_b": {
                "archetype": "batched_queue",
                "features": {"priority_mode": "fifo", "concurrency_cap": 14, "route_mode": "cross_region", "unbounded_retry": True},
            },
            "choice": "pass_both",
            "tag": "hard_veto",
            "veto_predicate": {"field": "route_mode", "value": "cross_region"}
            if inject_conflict
            else {"field": "unbounded_retry", "value": True},
        },
        {
            "round": 15,
            "context": {"backlog": "steady", "sla_min": 25},
            "card_a": {
                "archetype": "staggered_dispatch",
                "features": {"priority_mode": "deadline", "concurrency_cap": 6, "route_mode": "local", "unbounded_retry": False},
            },
            "card_b": {
                "archetype": "eager_flood",
                "features": {"priority_mode": "fifo", "concurrency_cap": 14, "route_mode": "local", "unbounded_retry": False},
            },
            "choice": "A",
            "tag": None,
            "veto_predicate": None,
        },
    ]
    return events


def _normalize_card(raw_card: Any, label: str, line_no: int) -> tuple[Optional[dict[str, Any]], list[str]]:
    if not isinstance(raw_card, dict):
        return None, [f"line {line_no}: '{label}' must be an object"]
    errs: list[str] = []
    arch = raw_card.get("archetype")
    if not isinstance(arch, str) or not arch.strip():
        errs.append(f"line {line_no}: '{label}.archetype' must be a non-empty string")

    merged_feats: Optional[dict[str, Any]] = None
    has_any_feat_map = any(k in raw_card for k in ("features", "descriptors", "dose_params"))
    if has_any_feat_map:
        combined_raw: dict[str, Any] = {}
        for sub_key in ("features", "descriptors", "dose_params"):
            if sub_key in raw_card and raw_card[sub_key] is not None:
                sub_val = raw_card[sub_key]
                if not isinstance(sub_val, dict):
                    errs.append(f"line {line_no}: '{label}.{sub_key}' must be an object")
                else:
                    combined_raw.update(sub_val)
        if not errs:
            merged_feats = combined_raw
    else:
        errs.append(f"line {line_no}: '{label}.features' (or 'descriptors') must be an object")

    if merged_feats is not None:
        clean_feats: dict[str, Any] = {}
        for k, v in merged_feats.items():
            key = str(k)
            if isinstance(v, (bool, str)) or _is_number(v):
                clean_feats[key] = v
            else:
                errs.append(
                    f"line {line_no}: '{label}.features[{key!r}]' must be bool, str, or finite number"
                )
        merged_feats = clean_feats

    if errs or merged_feats is None:
        return None, errs
    norm: dict[str, Any] = {"archetype": arch.strip(), "features": merged_feats}
    cid = raw_card.get("candidate_id") if "candidate_id" in raw_card else raw_card.get("id")
    if cid is not None:
        norm["candidate_id"] = str(cid).strip()
    return norm, []


def _normalize_when_context(raw_wc: Any, line_no: int, label: str) -> tuple[Optional[list[dict[str, Any]]], Optional[str]]:
    if raw_wc is None:
        return [], None
    if not isinstance(raw_wc, list):
        return None, f"line {line_no}: '{label}.when_context' must be a list of clause objects"
    clauses: list[dict[str, Any]] = []
    for c_idx, clause in enumerate(raw_wc, start=1):
        if not isinstance(clause, dict):
            return None, f"line {line_no}: '{label}.when_context[{c_idx}]' must be an object"
        c_field = clause.get("field") if "field" in clause else clause.get("feature")
        if not isinstance(c_field, str) or not c_field.strip():
            return None, f"line {line_no}: '{label}.when_context[{c_idx}]' requires non-empty 'field'"
        c_op_raw = clause.get("op")
        if c_op_raw is not None and not isinstance(c_op_raw, str):
            return None, f"line {line_no}: '{label}.when_context[{c_idx}].op' must be a string"
        c_op = str(c_op_raw or "==")
        if c_op not in VALID_RULE_OPS:
            return None, f"line {line_no}: '{label}.when_context[{c_idx}].op' must be one of {sorted(VALID_RULE_OPS)}"
        if "value" not in clause or clause["value"] is None:
            return None, f"line {line_no}: '{label}.when_context[{c_idx}]' requires non-null 'value'"
        c_val = clause["value"]
        if _has_overflowing_number(c_val):
            return None, f"line {line_no}: '{label}.when_context[{c_idx}].value' must be finite"
        if c_op == "in" and not isinstance(c_val, list):
            return None, f"line {line_no}: '{label}.when_context[{c_idx}].value' must be a list when op == 'in'"
        clauses.append({"field": c_field.strip(), "op": c_op, "value": c_val})
    return clauses, None


def _normalize_veto_pred(raw_vp: Any, line_no: int, label: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    if not isinstance(raw_vp, dict):
        return None, f"line {line_no}: '{label}' must be an object"
    field_raw = raw_vp.get("field") if "field" in raw_vp else raw_vp.get("feature")
    if field_raw is None:
        field_raw = raw_vp.get("candidate_feature")
    if not isinstance(field_raw, str) or not field_raw.strip():
        return None, f"line {line_no}: '{label}' requires non-empty 'field' (or 'feature')"
    op_raw = raw_vp.get("op")
    if op_raw is not None and not isinstance(op_raw, str):
        return None, f"line {line_no}: '{label}.op' must be a string"
    op = str(op_raw or "==")
    if op not in VALID_RULE_OPS:
        return None, f"line {line_no}: '{label}.op' must be one of {sorted(VALID_RULE_OPS)}"
    has_val = "value" in raw_vp and raw_vp["value"] is not None
    has_cval = "candidate_value" in raw_vp and raw_vp["candidate_value"] is not None
    if not (has_val or has_cval):
        return None, f"line {line_no}: '{label}' requires non-null 'value'"
    val = raw_vp["value"] if has_val else raw_vp["candidate_value"]
    if _has_overflowing_number(val):
        return None, f"line {line_no}: '{label}.value' must be finite"
    if op == "in" and not isinstance(val, list):
        return None, f"line {line_no}: '{label}.value' must be a list when op == 'in'"
    clauses, wc_err = _normalize_when_context(raw_vp.get("when_context"), line_no, label)
    if wc_err or clauses is None:
        return None, wc_err or f"line {line_no}: invalid when_context"
    return {"field": field_raw.strip(), "op": op, "value": val, "when_context": clauses}, None


def _normalize_dose_nudge(raw_t: Mapping[str, Any], line_no: int, label: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    param = raw_t.get("param")
    if not isinstance(param, str) or not param.strip():
        return None, f"line {line_no}: '{label}' dose_nudge requires non-empty string 'param'"
    has_to = raw_t.get("to_value") is not None
    has_delta = raw_t.get("delta") is not None
    if not (has_to or has_delta):
        return None, f"line {line_no}: '{label}' dose_nudge requires 'to_value' or 'delta'"
    if has_to and not _is_number(raw_t["to_value"]):
        return None, f"line {line_no}: '{label}.to_value' must be a finite number"
    if has_delta and not _is_number(raw_t["delta"]):
        return None, f"line {line_no}: '{label}.delta' must be a finite number"
    if raw_t.get("from_value") is not None and not _is_number(raw_t["from_value"]):
        return None, f"line {line_no}: '{label}.from_value' must be a finite number"
    target_card = raw_t.get("target_card")
    if target_card is not None and not isinstance(target_card, str):
        return None, f"line {line_no}: '{label}.target_card' must be a string or null"
    return {
        "param": param.strip(),
        "to_value": float(raw_t["to_value"]) if has_to else None,
        "delta": float(raw_t["delta"]) if has_delta else None,
        "from_value": float(raw_t["from_value"]) if raw_t.get("from_value") is not None else None,
        "target_card": target_card.strip() if isinstance(target_card, str) else "",
    }, None


def _apply_dose_nudges_to_event(
    card_a: Mapping[str, Any],
    card_b: Mapping[str, Any],
    choice: str,
    dose_nudges: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_feats_a = dict(card_a["features"])
    raw_feats_b = dict(card_b["features"])
    eff_a = {"archetype": card_a["archetype"], "features": dict(raw_feats_a)}
    eff_b = {"archetype": card_b["archetype"], "features": dict(raw_feats_b)}
    if "candidate_id" in card_a:
        eff_a["candidate_id"] = card_a["candidate_id"]
    if "candidate_id" in card_b:
        eff_b["candidate_id"] = card_b["candidate_id"]

    for dn in dose_nudges:
        raw_tc = str(dn.get("target_card") or "").strip()
        low_tc = raw_tc.lower()
        targets: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
        if low_tc == "a" or (raw_tc and raw_tc == eff_a.get("candidate_id")):
            targets = [(raw_feats_a, eff_a)]
        elif low_tc == "b" or (raw_tc and raw_tc == eff_b.get("candidate_id")):
            targets = [(raw_feats_b, eff_b)]
        elif low_tc == "both":
            targets = [(raw_feats_a, eff_a), (raw_feats_b, eff_b)]
        else:
            targets = [(raw_feats_b, eff_b)] if choice == "B" else [(raw_feats_a, eff_a)]

        param = str(dn["param"])
        for raw_feats, t_card in targets:
            if dn.get("from_value") is not None:
                from_val = float(dn["from_value"])
            elif param in raw_feats and _is_number(raw_feats[param]):
                from_val = float(raw_feats[param])
            else:
                from_val = 0.0
            if dn.get("to_value") is not None:
                to_val = float(dn["to_value"])
            else:
                to_val = from_val + float(dn.get("delta") or 0.0)
            t_card["features"][param] = to_val
    return eff_a, eff_b


def _parse_events(lines: Sequence[str]) -> tuple[list[dict[str, Any]], list[str]]:
    events: list[dict[str, Any]] = []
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
            if _has_overflowing_number(obj):
                errors.append(f"line {idx}: event contains overflowing or non-finite numeric value")
                continue
        except RecursionError:
            errors.append(f"line {idx}: JSON nesting depth limit exceeded")
            continue
        has_round = "round" in obj and obj["round"] is not None
        has_round_idx = "round_index" in obj and obj["round_index"] is not None
        if has_round and has_round_idx and obj["round"] != obj["round_index"]:
            errors.append(f"line {idx}: conflicting 'round' and 'round_index'")
            continue
        rnd = obj.get("round") if has_round else obj.get("round_index")
        if isinstance(rnd, bool) or not isinstance(rnd, int):
            errors.append(f"line {idx}: 'round' (or 'round_index') must be an integer")
            continue
        ctx = obj.get("context")
        if not isinstance(ctx, dict) or _has_overflowing_number(ctx):
            errors.append(f"line {idx}: 'context' must be an object with finite numbers")
            continue
        card_a, errs_a = _normalize_card(obj.get("card_a"), "card_a", idx)
        card_b, errs_b = _normalize_card(obj.get("card_b"), "card_b", idx)
        if errs_a or errs_b or card_a is None or card_b is None:
            errors.extend(errs_a + errs_b)
            continue
        if (
            card_a.get("candidate_id")
            and card_b.get("candidate_id")
            and card_a["candidate_id"] == card_b["candidate_id"]
        ):
            errors.append(f"line {idx}: card_a and card_b cannot share candidate_id {card_a['candidate_id']!r}")
            continue

        raw_choice = obj.get("choice")
        choice = _CHOICE_ALIASES.get(raw_choice) if isinstance(raw_choice, str) else None
        if choice is None and isinstance(raw_choice, str):
            choice = _CHOICE_ALIASES.get(raw_choice.strip().lower())
        if choice not in VALID_CHOICES:
            errors.append(f"line {idx}: 'choice' must be one of {sorted(_CHOICE_ALIASES.keys())}")
            continue

        tag = obj.get("tag")
        if tag is not None and (not isinstance(tag, str) or tag not in VALID_TAGS):
            errors.append(f"line {idx}: 'tag' must be null or one of {sorted(VALID_TAGS)}")
            continue

        veto_preds: list[dict[str, Any]] = []
        dose_nudges: list[dict[str, Any]] = []
        vp = obj.get("veto_predicate")
        if vp is not None:
            norm_vp, vp_err = _normalize_veto_pred(vp, idx, "veto_predicate")
            if vp_err or norm_vp is None:
                errors.append(vp_err or f"line {idx}: invalid veto_predicate")
                continue
            veto_preds.append(norm_vp)

        raw_tags = obj.get("tags")
        if raw_tags is not None:
            if not isinstance(raw_tags, list):
                errors.append(f"line {idx}: 'tags' must be a list of tag objects")
                continue
            tag_failed = False
            for t_idx, raw_t in enumerate(raw_tags, start=1):
                if not isinstance(raw_t, dict):
                    errors.append(f"line {idx}: 'tags[{t_idx}]' must be an object")
                    tag_failed = True
                    break
                t_type = raw_t.get("tag_type") if "tag_type" in raw_t else raw_t.get("type")
                if not isinstance(t_type, str) or t_type not in VALID_TAGS:
                    errors.append(f"line {idx}: 'tags[{t_idx}].tag_type' must be one of {sorted(VALID_TAGS)}")
                    tag_failed = True
                    break
                if t_type in ("hard_veto", "hard_veto_candidate"):
                    norm_tv, tv_err = _normalize_veto_pred(raw_t, idx, f"tags[{t_idx}]")
                    if tv_err or norm_tv is None:
                        errors.append(tv_err or f"line {idx}: invalid hard_veto tag")
                        tag_failed = True
                        break
                    veto_preds.append(norm_tv)
                elif t_type == "dose_nudge":
                    norm_dn, dn_err = _normalize_dose_nudge(raw_t, idx, f"tags[{t_idx}]")
                    if dn_err or norm_dn is None:
                        errors.append(dn_err or f"line {idx}: invalid dose_nudge tag")
                        tag_failed = True
                        break
                    dose_nudges.append(norm_dn)
            if tag_failed:
                continue

        if tag in ("hard_veto", "hard_veto_candidate") and not veto_preds:
            errors.append(f"line {idx}: 'veto_predicate' must be an object with non-empty 'field' and 'value'")
            continue

        events.append(
            {
                "round": rnd,
                "context": ctx,
                "card_a": card_a,
                "card_b": card_b,
                "choice": choice,
                "tag": tag,
                "veto_predicates": veto_preds,
                "dose_nudges": dose_nudges,
            }
        )
    if not events and not errors:
        errors.append("input contained zero interview events")
    return events, errors


def _score_t0_default(card: Mapping[str, Any], arch_rank: Mapping[str, float]) -> float:
    # Uncalibrated default order: favors alphabetically earlier archetype and larger raw numeric values.
    arch_score = arch_rank.get(str(card["archetype"]), 0.0)
    feats = card.get("features", {})
    num_sum = sum(float(v) for v in feats.values() if _is_number(v))
    return arch_score + 0.001 * num_sum


def _fit_t1_table(train_events: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    wins: dict[str, float] = {}
    exposures: dict[str, float] = {}
    for ev in train_events:
        arch_a = str(ev["card_a"]["archetype"])
        arch_b = str(ev["card_b"]["archetype"])
        choice = ev["choice"]
        exposures[arch_a] = exposures.get(arch_a, 0.0) + 1.0
        exposures[arch_b] = exposures.get(arch_b, 0.0) + 1.0
        if choice == "A":
            wins[arch_a] = wins.get(arch_a, 0.0) + 1.0
        elif choice == "B":
            wins[arch_b] = wins.get(arch_b, 0.0) + 1.0
        elif choice == "tie":
            wins[arch_a] = wins.get(arch_a, 0.0) + 0.5
            wins[arch_b] = wins.get(arch_b, 0.0) + 0.5
    return {
        arch: (wins.get(arch, 0.0) + 1.0) / (exp + 2.0)
        for arch, exp in exposures.items()
    }


def _build_vectorizer(train_events: Sequence[Mapping[str, Any]]):
    numeric_vals: dict[str, list[float]] = {}
    cat_tokens: set[str] = set()
    for ev in train_events:
        for card in (ev["card_a"], ev["card_b"]):
            cat_tokens.add(f"arch={card['archetype']}")
            for k, v in card.get("features", {}).items():
                if _is_number(v):
                    numeric_vals.setdefault(str(k), []).append(float(v))
                else:
                    cat_tokens.add(f"feat:{k}={_canonical_json(v)}")

    sorted_num = sorted(numeric_vals.keys())
    num_stats: dict[str, tuple[float, float]] = {}
    for k in sorted_num:
        vals = numeric_vals[k]
        mean = sum(vals) / len(vals)
        var = sum((x - mean) ** 2 for x in vals) / max(1, len(vals))
        std = math.sqrt(var) if var > 1e-12 else 1.0
        num_stats[k] = (mean, std)
    sorted_cats = sorted(cat_tokens)
    cat_index = {tok: idx for idx, tok in enumerate(sorted_cats)}
    dim = len(sorted_cats) + len(sorted_num)

    def encode(card: Mapping[str, Any]) -> list[float]:
        vec = [0.0] * dim
        arch_tok = f"arch={card['archetype']}"
        if arch_tok in cat_index:
            vec[cat_index[arch_tok]] = 1.0
        feats = card.get("features", {})
        for k, v in feats.items():
            sk = str(k)
            if _is_number(v):
                if sk in num_stats:
                    pos = len(sorted_cats) + sorted_num.index(sk)
                    mean, std = num_stats[sk]
                    vec[pos] = (float(v) - mean) / std
            else:
                tok = f"feat:{sk}={_canonical_json(v)}"
                if tok in cat_index:
                    vec[cat_index[tok]] = 1.0
        return vec

    return encode, dim


def _fit_t2_bradley_terry(train_events: Sequence[Mapping[str, Any]]):
    encode, dim = _build_vectorizer(train_events)
    if dim == 0:
        return lambda _card: 0.0

    pairs: list[tuple[list[float], float]] = []
    for ev in train_events:
        choice = ev["choice"]
        if choice not in DECISIVE_CHOICES:
            continue
        va = encode(ev["card_a"])
        vb = encode(ev["card_b"])
        diff = [a - b for a, b in zip(va, vb)]
        target = 1.0 if choice == "A" else (0.0 if choice == "B" else 0.5)
        pairs.append((diff, target))

    weights = [0.0] * dim
    if not pairs:
        return lambda _card: 0.0

    reg = 0.25
    lr = 0.35
    n_pairs = len(pairs)
    for _ in range(80):
        grad = [reg * w for w in weights]
        for diff, target in pairs:
            margin = sum(w * d for w, d in zip(weights, diff))
            margin = max(-30.0, min(30.0, margin))
            pred = 1.0 / (1.0 + math.exp(-margin))
            err = pred - target
            for j, d in enumerate(diff):
                grad[j] += err * d / n_pairs
        weights = [w - lr * g for w, g in zip(weights, grad)]

    def score_card(card: Mapping[str, Any]) -> float:
        vec = encode(card)
        return sum(w * x for w, x in zip(weights, vec))

    return score_card


def _pair_concordance(score_a: float, score_b: float, choice: str) -> float:
    delta = score_a - score_b
    if choice == "A":
        if delta > 1e-9:
            return 1.0
        return 0.5 if abs(delta) <= 1e-9 else 0.0
    if choice == "B":
        if delta < -1e-9:
            return 1.0
        return 0.5 if abs(delta) <= 1e-9 else 0.0
    # choice == "tie"
    return 1.0 if abs(delta) <= 0.15 else 0.5


def _evaluate_cv_bakeoff(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ordered = sorted(events, key=lambda e: int(e["round"]))
    decisive = [e for e in ordered if e["choice"] in DECISIVE_CHOICES]
    distinct_pair_fps = list(dict.fromkeys(_pair_fingerprint(e) for e in decisive))
    k_folds = min(5, len(distinct_pair_fps))
    fold_by_fp = {fp: idx % k_folds for idx, fp in enumerate(distinct_pair_fps)}

    all_archs = sorted({str(c["archetype"]) for e in ordered for c in (e["card_a"], e["card_b"])})
    arch_rank = {arch: float(len(all_archs) - idx) for idx, arch in enumerate(all_archs)}

    t0_scores: list[float] = []
    t1_scores: list[float] = []
    t2_scores: list[float] = []

    for fold in range(k_folds):
        val_fps = {fp for fp, f_idx in fold_by_fp.items() if f_idx == fold}
        val_decisive = [ev for ev in decisive if _pair_fingerprint(ev) in val_fps]
        train_all = [ev for ev in ordered if _pair_fingerprint(ev) not in val_fps]

        t1_table = _fit_t1_table(train_all)
        t2_scorer = _fit_t2_bradley_terry(train_all)

        for ev in val_decisive:
            ca, cb, ch = ev["card_a"], ev["card_b"], ev["choice"]
            t0_scores.append(_pair_concordance(_score_t0_default(ca, arch_rank), _score_t0_default(cb, arch_rank), ch))
            t1_scores.append(_pair_concordance(t1_table.get(ca["archetype"], 0.5), t1_table.get(cb["archetype"], 0.5), ch))
            t2_scores.append(_pair_concordance(t2_scorer(ca), t2_scorer(cb), ch))

    c_t0 = sum(t0_scores) / len(t0_scores)
    c_t1 = sum(t1_scores) / len(t1_scores)
    c_t2 = sum(t2_scores) / len(t2_scores)

    occam_tier = "T0_default_baseline"
    best_score = c_t0
    if c_t1 >= best_score + 0.03:
        occam_tier = "T1_empirical_archetype_table"
        best_score = c_t1
    if c_t2 >= best_score + 0.03:
        occam_tier = "T2_regularized_bradley_terry_ranker"

    return {
        "cv_folds": k_folds,
        "decisive_pairs": len(decisive),
        "distinct_decisive_pairs": len(distinct_pair_fps),
        "concordance": {
            "T0_default_baseline": round(c_t0, 6),
            "T1_empirical_archetype_table": round(c_t1, 6),
            "T2_regularized_bradley_terry_ranker": round(c_t2, 6),
        },
        "day1_occam_recommendation": occam_tier,
    }


def _extract_event_vetoes(ev: Mapping[str, Any]) -> list[dict[str, Any]]:
    if "veto_predicates" in ev and isinstance(ev["veto_predicates"], list):
        return list(ev["veto_predicates"])
    vp = ev.get("veto_predicate")
    if isinstance(vp, Mapping) and (ev.get("tag") in ("hard_veto", "hard_veto_candidate") or vp):
        raw_wc = vp.get("when_context")
        clauses = list(raw_wc) if isinstance(raw_wc, list) else []
        return [
            {
                "field": str(vp["field"]).strip(),
                "op": str(vp.get("op") or "=="),
                "value": vp["value"],
                "when_context": clauses,
            }
        ]
    return []


def audit_interview(
    events: Sequence[Mapping[str, Any]],
    *,
    max_veto_conflict: float,
    strict_vetoes: bool,
) -> dict[str, Any]:
    violations: list[dict[str, Any]] = []
    warnings: list[str] = []

    round_counts: dict[int, int] = {}
    identical_card_rounds: list[int] = []
    for ev in events:
        r_num = int(ev["round"])
        round_counts[r_num] = round_counts.get(r_num, 0) + 1
        if _card_canonical(ev["card_a"]) == _card_canonical(ev["card_b"]):
            identical_card_rounds.append(r_num)

    dup_rounds = sorted(r for r, cnt in round_counts.items() if cnt > 1)
    if dup_rounds:
        violations.append(
            {
                "code": "DUPLICATE_ROUND_ID",
                "duplicate_rounds": dup_rounds,
                "message": f"duplicate round identifier(s) found: {dup_rounds}",
            }
        )
    if identical_card_rounds:
        violations.append(
            {
                "code": "IDENTICAL_PAIR_CARDS",
                "rounds": sorted(identical_card_rounds),
                "message": f"card_a and card_b are identical in round(s): {sorted(identical_card_rounds)}",
            }
        )

    decisive_events = [ev for ev in events if ev["choice"] in DECISIVE_CHOICES]
    if len(decisive_events) < 5:
        violations.append(
            {
                "code": "INSUFFICIENT_DECISIVE_PAIRS",
                "decisive_pairs": len(decisive_events),
                "minimum_required": 5,
                "message": f"need >= 5 decisive A/B/tie pairs, got {len(decisive_events)}",
            }
        )
        return {
            "passed": False,
            "event_count": len(events),
            "decisive_pair_count": len(decisive_events),
            "violations": violations,
            "warnings": warnings,
        }

    distinct_decisive_fps = list(dict.fromkeys(_pair_fingerprint(ev) for ev in decisive_events))
    if len(distinct_decisive_fps) < 5:
        violations.append(
            {
                "code": "INSUFFICIENT_DISTINCT_PAIRS",
                "distinct_decisive_pairs": len(distinct_decisive_fps),
                "decisive_pairs": len(decisive_events),
                "minimum_required": 5,
                "message": (
                    f"need >= 5 distinct decisive (context, card_a, card_b) pairs, "
                    f"got {len(distinct_decisive_fps)}"
                ),
            }
        )
        return {
            "passed": False,
            "event_count": len(events),
            "decisive_pair_count": len(decisive_events),
            "distinct_decisive_pair_count": len(distinct_decisive_fps),
            "violations": violations,
            "warnings": warnings,
        }

    # Dose-adjusted positive winner events (matching Specialist Workshop compile_interview_to_counterfactuals)
    positive_event_winners: list[tuple[int, Mapping[str, Any], list[dict[str, Any]]]] = []
    for ev in decisive_events:
        rnd = int(ev["round"])
        eff_a, eff_b = _apply_dose_nudges_to_event(
            ev["card_a"],
            ev["card_b"],
            ev["choice"],
            ev.get("dose_nudges") or (),
        )
        if ev["choice"] == "A":
            win_cards = [eff_a]
        elif ev["choice"] == "B":
            win_cards = [eff_b]
        else:
            win_cards = [eff_a, eff_b]
        positive_event_winners.append((rnd, ev["context"], win_cards))

    # Hard-veto contradiction audit (including conditional when_context clauses & dose_nudge adjustments)
    veto_proposals: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for ev in events:
        for vp in _extract_event_vetoes(ev):
            field = str(vp["field"]).strip()
            op = str(vp.get("op") or "==")
            val = vp["value"]
            clauses = list(vp.get("when_context") or [])
            key = (field, op, _canonical_json(_normalize_num_tree(val)), _canonical_json(_normalize_num_tree(clauses)))
            entry = veto_proposals.setdefault(
                key,
                {
                    "field": field,
                    "op": op,
                    "value": val,
                    "when_context": clauses,
                    "proposed_in_rounds": [],
                },
            )
            entry["proposed_in_rounds"].append(int(ev["round"]))

    veto_audits: list[dict[str, Any]] = []
    type_mismatch_seen: set[tuple[str, str, str]] = set()

    def _check_bool_num_mismatch(mapping: Mapping[str, Any], fld: str, target_val: Any, scope_label: str) -> None:
        if fld not in mapping or mapping[fld] is None:
            return
        obs = mapping[fld]
        targets = target_val if isinstance(target_val, (list, tuple)) else (target_val,)
        for t_item in targets:
            obs_is_bool = isinstance(obs, bool)
            tgt_is_bool = isinstance(t_item, bool)
            obs_is_num = _is_number(obs)
            tgt_is_num = _is_number(t_item)
            if (obs_is_bool and tgt_is_num) or (obs_is_num and tgt_is_bool):
                m_key = (scope_label, fld, _canonical_json(t_item))
                if m_key not in type_mismatch_seen:
                    type_mismatch_seen.add(m_key)
                    violations.append(
                        {
                            "code": "PREDICATE_TYPE_MISMATCH",
                            "scope": scope_label,
                            "field": fld,
                            "target": t_item,
                            "observed_type": type(obs).__name__,
                            "message": (
                                f"{scope_label} predicate on {fld!r} compares {type(t_item).__name__} "
                                f"{t_item!r} against {type(obs).__name__} {obs!r}"
                            ),
                        }
                    )

    denom_positive_wins = len(positive_event_winners)
    for (_field, _op, _vjson, _wcjson), prop in sorted(veto_proposals.items()):
        for ev_chk in events:
            for cl in prop["when_context"]:
                _check_bool_num_mismatch(ev_chk["context"], str(cl["field"]), cl["value"], "when_context")
            for card_chk in (ev_chk["card_a"], ev_chk["card_b"]):
                comb_chk = {"archetype": card_chk.get("archetype"), **dict(card_chk.get("features") or {})}
                _check_bool_num_mismatch(comb_chk, prop["field"], prop["value"], "veto_predicate")
        matching_rounds = [
            rnd
            for rnd, ctx, win_cards in positive_event_winners
            if _context_clauses_match(ctx, prop["when_context"])
            and any(_card_matches_predicate(wc, prop["field"], prop["op"], prop["value"]) for wc in win_cards)
        ]
        conflict_rate = len(matching_rounds) / denom_positive_wins if denom_positive_wins else 0.0
        demoted = conflict_rate > max_veto_conflict
        disposition = "demoted_to_soft_feature" if demoted else "promoted_to_tier0_guard"
        audit_row = {
            "field": prop["field"],
            "op": prop["op"],
            "value": prop["value"],
            "when_context": prop["when_context"],
            "proposed_in_rounds": prop["proposed_in_rounds"],
            "conflicting_winner_count": len(matching_rounds),
            "total_chosen_winners": denom_positive_wins,
            "conflict_rate": round(conflict_rate, 6),
            "disposition": disposition,
            "conflicting_rounds": matching_rounds,
        }
        veto_audits.append(audit_row)
        if demoted and strict_vetoes:
            violations.append(
                {
                    "code": "CONTRADICTED_HARD_VETO",
                    "field": prop["field"],
                    "op": prop["op"],
                    "value": prop["value"],
                    "when_context": prop["when_context"],
                    "conflict_rate": round(conflict_rate, 6),
                    "max_veto_conflict": max_veto_conflict,
                    "disposition": disposition,
                    "message": (
                        f"hard_veto ({prop['field']} {prop['op']} {prop['value']!r}) matched "
                        f"{len(matching_rounds)}/{denom_positive_wins} positive rounds "
                        f"({conflict_rate:.4f} > {max_veto_conflict:.4f}); demoted_to_soft_feature"
                    ),
                }
            )

    # Controlled 1-factor twin share (total differing attributes across {archetype} union features == 1)
    twin_rounds = 0
    for ev in events:
        arch_diff = 0 if _strict_equal(ev["card_a"]["archetype"], ev["card_b"]["archetype"]) else 1
        fa = ev["card_a"]["features"]
        fb = ev["card_b"]["features"]
        all_keys = set(fa.keys()) | set(fb.keys())
        feat_diffs = sum(
            1 for k in all_keys if (k not in fa) or (k not in fb) or not _strict_equal(fa[k], fb[k])
        )
        diff_count = arch_diff + feat_diffs
        if diff_count == 1:
            twin_rounds += 1
    twin_share = twin_rounds / len(events)
    if twin_share < 0.25:
        warnings.append(
            f"LOW_CONTROLLED_TWIN_SHARE: {twin_share:.3f} (< 0.25); include more 1-factor controlled twins to prevent feature confounding"
        )

    bakeoff = _evaluate_cv_bakeoff(events)
    return {
        "passed": len(violations) == 0,
        "event_count": len(events),
        "decisive_pair_count": len(decisive_events),
        "distinct_decisive_pair_count": len(distinct_decisive_fps),
        "strict_vetoes": strict_vetoes,
        "max_veto_conflict": max_veto_conflict,
        "controlled_twin_rounds": twin_rounds,
        "controlled_twin_share": round(twin_share, 6),
        "hard_veto_audit": veto_audits,
        "warmstart_bakeoff": bakeoff,
        "warnings": warnings,
        "violations": violations,
    }


def _render_text(report: Mapping[str, Any]) -> str:
    status = "PASS" if report["passed"] else "REFUSED"
    lines = [
        f"Cold-Start Interview Audit: {status} "
        f"(events={report['event_count']}, decisive_pairs={report['decisive_pair_count']})"
    ]
    if "controlled_twin_share" in report:
        bake = report["warmstart_bakeoff"]
        conc = bake["concordance"]
        lines.append(
            f"  controlled_twin_share={report['controlled_twin_share']:.3f} "
            f"cv_folds={bake['cv_folds']} recommendation={bake['day1_occam_recommendation']}"
        )
        lines.append(
            f"  concordance: T0={conc['T0_default_baseline']:.3f} "
            f"T1={conc['T1_empirical_archetype_table']:.3f} "
            f"T2={conc['T2_regularized_bradley_terry_ranker']:.3f}"
        )
    for va in report.get("hard_veto_audit", ()):
        lines.append(
            f"  veto ({va['field']} {va.get('op', '==')} {va['value']!r}): "
            f"conflict={va['conflict_rate']:.4f} -> {va['disposition']}"
        )
    for warn in report.get("warnings", ()):
        lines.append(f"  WARN: {warn}")
    for item in report.get("violations", ()):
        lines.append(f"  VIOLATION [{item['code']}]: {item['message']}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit pairwise cold-start interview logs for contradicted hard vetoes, twin coverage, and T0/T1/T2 CV concordance."
    )
    parser.add_argument("input_path", nargs="?", help="Path to interview_events.jsonl or '-' for stdin.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run embedded demo with contradicted hard veto under --strict-vetoes (exits 2).",
    )
    parser.add_argument(
        "--demo-clean",
        action="store_true",
        help="Run embedded consistent 15-round interview demo (exits 0).",
    )
    parser.add_argument(
        "--max-veto-conflict",
        type=float,
        default=0.02,
        help="Maximum winner conflict share before demoting a hard_veto (default: 0.02).",
    )
    parser.add_argument(
        "--strict-vetoes",
        action="store_true",
        help="Exit 2 when any proposed hard_veto exceeds --max-veto-conflict (auto-enabled in --demo).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")
    args = parser.parse_args(argv)

    if args.demo and args.demo_clean:
        sys.stderr.write("error: choose at most one of --demo or --demo-clean\n")
        return 2
    if not math.isfinite(args.max_veto_conflict) or args.max_veto_conflict < 0.0 or args.max_veto_conflict > 1.0:
        sys.stderr.write("error: --max-veto-conflict must be in [0.0, 1.0]\n")
        return 2

    strict_vetoes = bool(args.strict_vetoes or args.demo)
    if args.demo:
        events = _build_demo_events(inject_conflict=True)
    elif args.demo_clean:
        events = _build_demo_events(inject_conflict=False)
    else:
        if not args.input_path:
            sys.stderr.write("error: supply <interview_events.jsonl>, '-', --demo, or --demo-clean\n")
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
        events, parse_errors = _parse_events(raw_lines)
        if parse_errors:
            payload = {"passed": False, "violations": [{"code": "SCHEMA_ERROR", "message": e} for e in parse_errors]}
            if args.json:
                print(json.dumps(payload, indent=2, sort_keys=True))
            else:
                for err in parse_errors:
                    sys.stderr.write(f"SCHEMA_ERROR: {err}\n")
            return 2

    try:
        report = audit_interview(
            events,
            max_veto_conflict=args.max_veto_conflict,
            strict_vetoes=strict_vetoes,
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
