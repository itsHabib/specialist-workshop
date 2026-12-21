#!/usr/bin/env python3
"""Symbolic AST policy X-ray and multi-stage pipeline information-ceiling verifier (stdlib only)."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
from dataclasses import dataclass, field
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any, Callable, Mapping, Optional, Sequence, Union

Number = Union[int, float]
_MAX_EXACT_FLOAT_INT = 1 << 53
_AST_MATCH = getattr(ast, "Match", ())
_CONTAINER_ANNOTATIONS = frozenset({"dict", "Mapping", "MutableMapping", "Cell"})
_MISSING_KEY = object()
_MISSING_KEY_REPR = "<missing>"
_CEILING_ID_TOKENS = frozenset(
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
_CEILING_ID_SUFFIXES = ("_at", "_ts", "_id", "_uuid", "_guid", "_time", "_seq")


def _is_ceiling_id_field(field_name: str) -> bool:
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", field_name).lower()
    norm = re.sub(r"[^a-z0-9]+", "_", camel_split).strip("_")
    tokens = [tok for tok in norm.split("_") if tok]
    if any(tok in _CEILING_ID_TOKENS for tok in tokens):
        return True
    return norm in ("seq", "sequence", "index", "idx") or norm.endswith(_CEILING_ID_SUFFIXES)

DEMO_XRAY_DEFECTIVE = """\
MAX_ERROR_RATE = 0.25
VIP_TIERS = ("gold", "platinum")


def _effective_priority(row):
    return 2 * row["priority_score"] + 10


def decide_admission(row):
    if row["error_rate"] > 0.50:
        return "BLOCK"
    elif row["error_rate"] > 0.80:
        return "BLOCK"

    eff = _effective_priority(row)
    if eff < 90:
        return "BLOCK"

    verified = row.get("verified", False)
    if eff >= 190 and not verified:
        return "BLOCK"
    if row["error_rate"] > MAX_ERROR_RATE:
        return "THROTTLE"

    tier = row.get("tier", "standard")
    if eff >= 150 and (verified or tier in VIP_TIERS):
        return "ALLOW"
    return "THROTTLE"
"""

DEMO_XRAY_CLEAN = """\
MAX_ERROR_RATE = 0.25
VIP_TIERS = ("gold", "platinum")


def _effective_priority(row):
    return 2 * row["priority_score"] + 10


def decide_admission(row):
    if row["error_rate"] > 0.50:
        return "BLOCK"

    eff = _effective_priority(row)
    if eff < 90:
        return "BLOCK"
    if row["error_rate"] > MAX_ERROR_RATE:
        return "THROTTLE"

    verified = row.get("verified", False)
    tier = row.get("tier", "standard")
    if eff >= 150 and (verified or tier in VIP_TIERS):
        return "ALLOW"
    return "THROTTLE"
"""

DEMO_XRAY_ACTIONS = ["BLOCK", "THROTTLE", "ALLOW"]
DEMO_XRAY_MONOTONE = [("priority_score", "asc"), ("error_rate", "desc")]

DEMO_CEILING_RECORDS = [
    {"req_id": "req-01", "sla_tier": "priority", "retry_count": 0, "queue_band": "low", "outcome": "fast_lane"},
    {"req_id": "req-02", "sla_tier": "priority", "retry_count": 0, "queue_band": "low", "outcome": "fast_lane"},
    {"req_id": "req-03", "sla_tier": "priority", "retry_count": 1, "queue_band": "low", "outcome": "fast_lane"},
    {"req_id": "req-04", "sla_tier": "priority", "retry_count": 1, "queue_band": "high", "outcome": "fast_lane"},
    {"req_id": "req-05", "sla_tier": "priority", "retry_count": 2, "queue_band": "high", "outcome": "fast_lane"},
    {"req_id": "req-06", "sla_tier": "priority", "retry_count": 2, "queue_band": "high", "outcome": "batch_queue"},
    {"req_id": "req-07", "sla_tier": "standard", "retry_count": 0, "queue_band": "low", "outcome": "batch_queue"},
    {"req_id": "req-08", "sla_tier": "standard", "retry_count": 0, "queue_band": "low", "outcome": "batch_queue"},
    {"req_id": "req-09", "sla_tier": "standard", "retry_count": 1, "queue_band": "low", "outcome": "batch_queue"},
    {"req_id": "req-10", "sla_tier": "standard", "retry_count": 1, "queue_band": "high", "outcome": "batch_queue"},
    {"req_id": "req-11", "sla_tier": "standard", "retry_count": 2, "queue_band": "high", "outcome": "batch_queue"},
    {"req_id": "req-12", "sla_tier": "standard", "retry_count": 2, "queue_band": "high", "outcome": "batch_queue"},
]

DEMO_CEILING_STAGES_DEFECTIVE = [
    "intake:req_id,sla_tier,retry_count,queue_band",
    "router:sla_tier,queue_band",
    "ranker:queue_band",
]
DEMO_CEILING_STAGES_CLEAN = [
    "intake:sla_tier,retry_count,queue_band",
    "router:sla_tier,retry_count,queue_band",
    "ranker:sla_tier,retry_count,queue_band",
]


class PolicyXRayUsageError(Exception):
    """Raised on CLI argument or input schema violations (always exits 2)."""


def _fail_usage(message: str, *, as_json: bool) -> int:
    if as_json:
        print(json.dumps({"passed": False, "error": message}, indent=2, sort_keys=True))
        return 2
    sys.stderr.write(f"error: {message}\n")
    return 2


def _is_finite_num(val: Any) -> bool:
    if type(val) is int:
        try:
            return math.isfinite(float(val))
        except OverflowError:
            return False
    if type(val) is float:
        return math.isfinite(val)
    return False


def _canonical_json(val: Any) -> str:
    try:
        return json.dumps(val, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise PolicyXRayUsageError(f"record contains non-JSON-serializable value: {exc}") from exc


def _unparse(node: ast.AST) -> str:
    return " ".join(ast.unparse(node).split())


def _eval_static_literal(node: ast.AST, constants: Optional[Mapping[str, Any]] = None) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        val = node.value
        if val is None or type(val) in (bool, str):
            return True, val
        if type(val) in (int, float) and _is_finite_num(val):
            return True, val
        return False, None
    if isinstance(node, ast.Name) and constants is not None and node.id in constants:
        return True, constants[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        ok, sub = _eval_static_literal(node.operand, constants)
        if ok and type(sub) in (int, float):
            res = +sub if isinstance(node.op, ast.UAdd) else -sub
            return (_is_finite_num(res), res)
        return False, None
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        items: list[Any] = []
        for elt in node.elts:
            ok, val = _eval_static_literal(elt, constants)
            if not ok:
                return False, None
            items.append(val)
        return True, tuple(items)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("tuple", "frozenset", "set", "list")
        and len(node.args) == 1
        and not node.keywords
    ):
        return _eval_static_literal(node.args[0], constants)
    return False, None


def _is_runtime_literal(val: Any) -> bool:
    if val is None or type(val) in (bool, str):
        return True
    if type(val) in (int, float):
        return _is_finite_num(val)
    if type(val) in (tuple, list, set, frozenset):
        return len(val) <= 256 and all(_is_runtime_literal(item) for item in val)
    return False


def _normalize_runtime_literal(val: Any) -> Any:
    if type(val) in (list, tuple):
        return tuple(_normalize_runtime_literal(item) for item in val)
    if type(val) in (set, frozenset):
        items = [_normalize_runtime_literal(item) for item in val]
        items.sort(key=lambda x: (type(x).__name__, repr(x)))
        return tuple(items)
    return val


def _extract_target_names(target: ast.AST) -> list[str]:
    names: list[str] = []
    if isinstance(target, ast.Name):
        names.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.extend(_extract_target_names(elt))
    elif isinstance(target, ast.Starred):
        names.extend(_extract_target_names(target.value))
    return names


def _extract_pattern_names(pattern: Any) -> list[str]:
    names: list[str] = []
    cls_name = type(pattern).__name__
    if cls_name == "MatchAs":
        if pattern.name is not None:
            names.append(pattern.name)
        if pattern.pattern is not None:
            names.extend(_extract_pattern_names(pattern.pattern))
    elif cls_name == "MatchStar":
        if pattern.name is not None:
            names.append(pattern.name)
    elif cls_name == "MatchMapping":
        for sub in pattern.patterns:
            names.extend(_extract_pattern_names(sub))
        if pattern.rest is not None:
            names.append(pattern.rest)
    elif cls_name in ("MatchSequence", "MatchOr"):
        for sub in pattern.patterns:
            names.extend(_extract_pattern_names(sub))
    elif cls_name == "MatchClass":
        for sub in pattern.patterns:
            names.extend(_extract_pattern_names(sub))
        for sub in pattern.kwd_patterns:
            names.extend(_extract_pattern_names(sub))
    return names


def _collect_global_declarations(tree: ast.Module) -> set[str]:
    mutated_globals: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            mutated_globals.update(node.names)
    return mutated_globals


def _collect_module_constants(tree: ast.Module) -> tuple[dict[str, Any], set[str]]:
    assigned_counts: Counter[str] = Counter()
    module_bound_names: set[str] = set()
    candidates: dict[str, ast.AST] = {}
    scope_boundaries = (
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Lambda,
        ast.ListComp,
        ast.SetComp,
        ast.DictComp,
        ast.GeneratorExp,
    )

    def _scan_expr(expr: Optional[ast.AST]) -> None:
        if expr is None or isinstance(expr, scope_boundaries):
            return
        if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
            assigned_counts[expr.target.id] += 2
            module_bound_names.add(expr.target.id)
        for child in ast.iter_child_nodes(expr):
            _scan_expr(child)

    def _walk_module_stmts(stmts: Sequence[ast.stmt], *, is_top: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assigned_counts[stmt.name] += 2
                continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    assigned_counts[bound] += 2
                continue
            if isinstance(stmt, ast.Assign):
                _scan_expr(stmt.value)
                for target in stmt.targets:
                    for nm in _extract_target_names(target):
                        assigned_counts[nm] += 1 if (is_top and isinstance(target, ast.Name) and len(stmt.targets) == 1) else 2
                        module_bound_names.add(nm)
                if is_top and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                    candidates[stmt.targets[0].id] = stmt.value
                continue
            if isinstance(stmt, ast.AnnAssign):
                _scan_expr(stmt.value)
                for nm in _extract_target_names(stmt.target):
                    assigned_counts[nm] += 1 if (is_top and isinstance(stmt.target, ast.Name) and stmt.value is not None) else 2
                    module_bound_names.add(nm)
                if is_top and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                    candidates[stmt.target.id] = stmt.value
                continue
            if isinstance(stmt, ast.AugAssign):
                _scan_expr(stmt.value)
                for nm in _extract_target_names(stmt.target):
                    assigned_counts[nm] += 2
                    module_bound_names.add(nm)
                continue
            if isinstance(stmt, ast.Delete):
                for target in stmt.targets:
                    for nm in _extract_target_names(target):
                        assigned_counts[nm] += 2
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                _scan_expr(stmt.iter)
                for nm in _extract_target_names(stmt.target):
                    assigned_counts[nm] += 2
                    module_bound_names.add(nm)
                _walk_module_stmts(stmt.body, is_top=False)
                _walk_module_stmts(stmt.orelse, is_top=False)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _scan_expr(item.context_expr)
                    if item.optional_vars is not None:
                        for nm in _extract_target_names(item.optional_vars):
                            assigned_counts[nm] += 2
                            module_bound_names.add(nm)
                _walk_module_stmts(stmt.body, is_top=False)
                continue
            if _AST_MATCH and isinstance(stmt, _AST_MATCH):
                _scan_expr(stmt.subject)
                for case in stmt.cases:
                    for nm in _extract_pattern_names(case.pattern):
                        assigned_counts[nm] += 2
                        module_bound_names.add(nm)
                    _scan_expr(case.guard)
                    _walk_module_stmts(case.body, is_top=False)
                continue
            if isinstance(stmt, ast.Try) or type(stmt).__name__ == "TryStar":
                _walk_module_stmts(stmt.body, is_top=False)
                for handler in getattr(stmt, "handlers", ()):
                    if getattr(handler, "name", None):
                        assigned_counts[handler.name] += 2
                        module_bound_names.add(handler.name)
                    _walk_module_stmts(handler.body, is_top=False)
                _walk_module_stmts(getattr(stmt, "orelse", ()), is_top=False)
                _walk_module_stmts(getattr(stmt, "finalbody", ()), is_top=False)
                continue
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.expr):
                    _scan_expr(child)
                elif isinstance(child, ast.stmt):
                    _walk_module_stmts([child], is_top=False)

    _walk_module_stmts(tree.body, is_top=True)
    global_decls = _collect_global_declarations(tree)

    resolved: dict[str, Any] = {}
    for name, expr in candidates.items():
        if assigned_counts[name] != 1 or name in global_decls:
            continue
        ok, val = _eval_static_literal(expr, resolved)
        if ok:
            resolved[name] = val
    return resolved, (module_bound_names - global_decls)


@dataclass(frozen=True)
class _ConstSym:
    value: Any


@dataclass(frozen=True)
class _ContainerSym:
    param_name: str


@dataclass(frozen=True)
class _AffineTerm:
    feature: str
    scale: Fraction = Fraction(1)
    offset: Fraction = Fraction(0)
    wrap: str = "none"  # "none" | "abs" | "int"
    outer_scale: Fraction = Fraction(1)
    outer_offset: Fraction = Fraction(0)
    force_float: bool = False
    is_compound: bool = False
    extra_mag: float = 0.0
    max_abs_scale: float = 1.0
    str_ops: tuple[str, ...] = ()
    eval_fn: Callable[[Number], Number] = lambda v: v

    @property
    def is_plain_or_str(self) -> bool:
        return (
            self.wrap == "none"
            and self.scale == 1
            and self.offset == 0
            and self.outer_scale == 1
            and self.outer_offset == 0
            and not self.force_float
        )

    @property
    def is_identity(self) -> bool:
        return self.is_plain_or_str and not self.str_ops


@dataclass(frozen=True)
class _BoolCondSym:
    """Represents a boolean result whose underlying feature thresholds were already harvested."""


@dataclass(frozen=True)
class _OpaqueSym:
    reason: str


_SymVal = Union[_ConstSym, _ContainerSym, _AffineTerm, _BoolCondSym, _OpaqueSym]


def _sym_key(item: _SymVal) -> tuple[Any, ...]:
    if isinstance(item, _ConstSym):
        return ("const", type(item.value).__name__, repr(item.value))
    if isinstance(item, _ContainerSym):
        return ("container", item.param_name)
    if isinstance(item, _AffineTerm):
        return (
            "affine",
            item.feature,
            item.scale,
            item.offset,
            item.wrap,
            item.outer_scale,
            item.outer_offset,
            item.force_float,
            item.is_compound,
            item.str_ops,
        )
    if isinstance(item, _BoolCondSym):
        return ("bool",)
    return ("opaque", item.reason)


def _dedupe_syms(items: Sequence[_SymVal], limit: int = 16) -> tuple[_SymVal, ...]:
    out: list[_SymVal] = []
    seen: set[tuple[Any, ...]] = set()
    for item in items:
        key = _sym_key(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
            if len(out) >= limit:
                break
    return tuple(out)


def _safe_float(val: Any) -> Optional[float]:
    try:
        f = float(val)
    except (OverflowError, TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _affine_add_const(term: _AffineTerm, c: Number, *, const_on_left: bool = False) -> _SymVal:
    if term.str_ops:
        return _OpaqueSym("arithmetic on string-transformed feature")
    c_frac = Fraction(c)
    off_f = _safe_float(term.offset)
    ooff_f = _safe_float(term.outer_offset)
    sc_f = _safe_float(term.scale)
    c_f = _safe_float(c)
    if off_f is None or ooff_f is None or sc_f is None or c_f is None:
        return _OpaqueSym("overflowing affine offset")
    is_flt = term.force_float or (type(c) is float)
    fn = term.eval_fn
    next_mag = term.extra_mag + abs(off_f) + abs(ooff_f) + abs(c_f)
    next_scale_mag = max(term.max_abs_scale, abs(sc_f))
    if not (math.isfinite(next_mag) and math.isfinite(next_scale_mag)):
        return _OpaqueSym("overflowing affine magnitude")
    eval_next = (lambda v, f=fn, k=c: k + f(v)) if const_on_left else (lambda v, f=fn, k=c: f(v) + k)
    if term.wrap == "none":
        new_off = term.offset + c_frac
        if _safe_float(new_off) is None:
            return _OpaqueSym("overflowing affine offset")
        return _AffineTerm(
            feature=term.feature,
            scale=term.scale,
            offset=new_off,
            wrap="none",
            force_float=is_flt,
            is_compound=term.is_compound,
            extra_mag=next_mag,
            max_abs_scale=next_scale_mag,
            eval_fn=eval_next,
        )
    new_ooff = term.outer_offset + c_frac
    if _safe_float(new_ooff) is None:
        return _OpaqueSym("overflowing affine outer offset")
    return _AffineTerm(
        feature=term.feature,
        scale=term.scale,
        offset=term.offset,
        wrap=term.wrap,
        outer_scale=term.outer_scale,
        outer_offset=new_ooff,
        force_float=is_flt,
        is_compound=term.is_compound,
        extra_mag=next_mag,
        max_abs_scale=next_scale_mag,
        eval_fn=eval_next,
    )


def _affine_negate(term: _AffineTerm) -> _SymVal:
    if term.str_ops:
        return _OpaqueSym("unary minus on string-transformed feature")
    sc_f = _safe_float(term.scale)
    if sc_f is None:
        return _OpaqueSym("overflowing affine scale")
    fn = term.eval_fn
    next_scale_mag = max(term.max_abs_scale, abs(sc_f))
    if term.wrap == "none":
        return _AffineTerm(
            feature=term.feature,
            scale=-term.scale,
            offset=-term.offset,
            wrap="none",
            force_float=term.force_float,
            is_compound=term.is_compound,
            extra_mag=term.extra_mag,
            max_abs_scale=next_scale_mag,
            eval_fn=lambda v, f=fn: -f(v),
        )
    return _AffineTerm(
        feature=term.feature,
        scale=term.scale,
        offset=term.offset,
        wrap=term.wrap,
        outer_scale=-term.outer_scale,
        outer_offset=-term.outer_offset,
        force_float=term.force_float,
        is_compound=term.is_compound,
        extra_mag=term.extra_mag,
        max_abs_scale=next_scale_mag,
        eval_fn=lambda v, f=fn: -f(v),
    )


def _affine_mul_const(term: _AffineTerm, c: Number, *, const_on_left: bool = False) -> _SymVal:
    if term.str_ops:
        return _OpaqueSym("multiplication on string-transformed feature")
    c_frac = Fraction(c)
    if c_frac == 0:
        return _OpaqueSym("zero-multiplied feature expression")
    sc_f = _safe_float(term.scale)
    c_f = _safe_float(c)
    if sc_f is None or c_f is None:
        return _OpaqueSym("overflowing affine multiplier")
    is_flt = term.force_float or (type(c) is float) or abs(c_frac) != 1
    fn = term.eval_fn
    abs_c = abs(c_f)
    next_mag = term.extra_mag * abs_c
    next_scale_mag = max(term.max_abs_scale, abs(sc_f)) * abs_c
    if not (math.isfinite(next_mag) and math.isfinite(next_scale_mag)):
        return _OpaqueSym("overflowing affine magnitude")
    eval_next = (lambda v, f=fn, k=c: k * f(v)) if const_on_left else (lambda v, f=fn, k=c: f(v) * k)
    if term.wrap == "none":
        new_sc = term.scale * c_frac
        new_off = term.offset * c_frac
        if _safe_float(new_sc) is None or _safe_float(new_off) is None:
            return _OpaqueSym("overflowing affine product")
        return _AffineTerm(
            feature=term.feature,
            scale=new_sc,
            offset=new_off,
            wrap="none",
            force_float=is_flt,
            is_compound=term.is_compound,
            extra_mag=next_mag,
            max_abs_scale=next_scale_mag,
            eval_fn=eval_next,
        )
    new_osc = term.outer_scale * c_frac
    new_ooff = term.outer_offset * c_frac
    if _safe_float(new_osc) is None or _safe_float(new_ooff) is None:
        return _OpaqueSym("overflowing affine outer product")
    return _AffineTerm(
        feature=term.feature,
        scale=term.scale,
        offset=term.offset,
        wrap=term.wrap,
        outer_scale=new_osc,
        outer_offset=new_ooff,
        force_float=is_flt,
        is_compound=term.is_compound,
        extra_mag=next_mag,
        max_abs_scale=next_scale_mag,
        eval_fn=eval_next,
    )


def _affine_div_const(term: _AffineTerm, c: Number) -> _SymVal:
    if term.str_ops:
        return _OpaqueSym("division on string-transformed feature")
    c_f = _safe_float(c)
    sc_f = _safe_float(term.scale)
    if c_f is None or sc_f is None or c == 0:
        return _OpaqueSym("invalid or overflowing affine divisor")
    inv_frac = Fraction(1) / Fraction(c)
    fn = term.eval_fn
    denom_f = max(1e-300, abs(c_f))
    next_mag = term.extra_mag / denom_f
    next_scale_mag = max(term.max_abs_scale, abs(sc_f)) / denom_f
    if not (math.isfinite(next_mag) and math.isfinite(next_scale_mag)):
        return _OpaqueSym("overflowing affine quotient")
    eval_next = lambda v, f=fn, k=c: f(v) / k
    if term.wrap == "none":
        new_sc = term.scale * inv_frac
        new_off = term.offset * inv_frac
        if _safe_float(new_sc) is None or _safe_float(new_off) is None:
            return _OpaqueSym("overflowing affine quotient")
        return _AffineTerm(
            feature=term.feature,
            scale=new_sc,
            offset=new_off,
            wrap="none",
            force_float=True,
            is_compound=term.is_compound,
            extra_mag=next_mag,
            max_abs_scale=next_scale_mag,
            eval_fn=eval_next,
        )
    new_osc = term.outer_scale * inv_frac
    new_ooff = term.outer_offset * inv_frac
    if _safe_float(new_osc) is None or _safe_float(new_ooff) is None:
        return _OpaqueSym("overflowing affine outer quotient")
    return _AffineTerm(
        feature=term.feature,
        scale=term.scale,
        offset=term.offset,
        wrap=term.wrap,
        outer_scale=new_osc,
        outer_offset=new_ooff,
        force_float=True,
        is_compound=term.is_compound,
        extra_mag=next_mag,
        max_abs_scale=next_scale_mag,
        eval_fn=eval_next,
    )


def _combine_affine_terms(lhs: _AffineTerm, rhs: _AffineTerm, subtract: bool) -> _SymVal:
    if (
        lhs.feature != rhs.feature
        or lhs.wrap != "none"
        or rhs.wrap != "none"
        or lhs.str_ops
        or rhs.str_ops
    ):
        return _OpaqueSym("multi-feature or wrapped linear combination")
    comb_scale = lhs.scale - rhs.scale if subtract else lhs.scale + rhs.scale
    comb_off = lhs.offset - rhs.offset if subtract else lhs.offset + rhs.offset
    if comb_scale == 0:
        if subtract and lhs.is_identity and rhs.is_identity:
            return _ConstSym(0)
        return _OpaqueSym("cancelled affine feature expression")
    l_off = _safe_float(lhs.offset)
    r_off = _safe_float(rhs.offset)
    l_sc = _safe_float(lhs.scale)
    r_sc = _safe_float(rhs.scale)
    if (
        l_off is None
        or r_off is None
        or l_sc is None
        or r_sc is None
        or _safe_float(comb_scale) is None
        or _safe_float(comb_off) is None
    ):
        return _OpaqueSym("overflowing combined affine coefficient")
    lf, rf = lhs.eval_fn, rhs.eval_fn
    comb_fn = (lambda v, a=lf, b=rf: a(v) - b(v)) if subtract else (lambda v, a=lf, b=rf: a(v) + b(v))
    comb_mag = lhs.extra_mag + rhs.extra_mag + abs(l_off) + abs(r_off)
    comb_max_scale = max(lhs.max_abs_scale, abs(l_sc)) + max(rhs.max_abs_scale, abs(r_sc))
    if not (math.isfinite(comb_mag) and math.isfinite(comb_max_scale)):
        return _OpaqueSym("overflowing combined affine magnitude")
    is_flt = lhs.force_float or rhs.force_float or abs(comb_scale) != 1
    return _AffineTerm(
        feature=lhs.feature,
        scale=comb_scale,
        offset=comb_off,
        wrap="none",
        force_float=is_flt,
        is_compound=True,
        extra_mag=comb_mag,
        max_abs_scale=comb_max_scale,
        eval_fn=comb_fn,
    )


def _is_real_num(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _is_numerically_affine(term: _AffineTerm) -> bool:
    probes = [-13.375, -0.875, 0.125, 0.375, 0.9, 1.125, 3.625, 42.25]
    if term.scale != 0:
        try:
            center = float(-term.offset / term.scale)
            if math.isfinite(center):
                probes.extend([center - 0.375, center - 0.03125, center + 0.03125, center + 0.375])
        except OverflowError:
            return False
    for p in probes:
        try:
            got = float(term.eval_fn(p))
            inner_exact = term.scale * Fraction(p) + term.offset
            if term.wrap == "abs":
                wrapped_exact = abs(inner_exact)
            elif term.wrap == "int":
                inner_f = float(inner_exact)
                if abs(inner_f - round(inner_f)) < 1e-6:
                    continue
                wrapped_exact = Fraction(int(inner_f))
            else:
                wrapped_exact = inner_exact
            exact = float(term.outer_scale * wrapped_exact + term.outer_offset)
        except (ArithmeticError, OverflowError, TypeError, ValueError):
            return False
        if not (math.isfinite(got) and math.isfinite(exact)):
            return False
        tol = 1e-9 * max(1.0, abs(exact))
        if abs(got - exact) > tol:
            return False
    return True


def _float_to_ord(val: float) -> int:
    f = 0.0 if val == 0.0 else float(val)
    bits = struct.unpack(">Q", struct.pack(">d", f))[0]
    if bits & (1 << 63):
        return -int(bits ^ (1 << 63))
    return int(bits)


def _ord_to_float(idx: int) -> float:
    bits = ((-idx) | (1 << 63)) if idx < 0 else idx
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


def _bisect_float_adjacent(
    lo_f: float,
    hi_f: float,
    pred_left: Callable[[float], bool],
) -> tuple[float, float]:
    lo_ord = _float_to_ord(lo_f)
    hi_ord = _float_to_ord(hi_f)
    if hi_ord < lo_ord:
        lo_ord, hi_ord = hi_ord, lo_ord
    while hi_ord - lo_ord > 1:
        mid_ord = (lo_ord + hi_ord) >> 1
        if pred_left(_ord_to_float(mid_ord)):
            lo_ord = mid_ord
        else:
            hi_ord = mid_ord
    return _ord_to_float(lo_ord), _ord_to_float(hi_ord)


def _solve_affine_thresholds(term: _AffineTerm, target_const: Number) -> tuple[bool, list[Number]]:
    if not _is_finite_num(target_const) or not _is_numerically_affine(term):
        return False, []
    if term.scale == 0 or term.outer_scale == 0:
        return False, []

    c_frac = Fraction(target_const)
    w_target = (c_frac - term.outer_offset) / term.outer_scale
    use_float = term.force_float or (type(target_const) is float)

    if term.wrap == "abs" and w_target < 0:
        inner_term = _AffineTerm(
            feature=term.feature,
            scale=term.scale,
            offset=term.offset,
            wrap="none",
            force_float=use_float,
            is_compound=term.is_compound,
            extra_mag=term.extra_mag,
            max_abs_scale=term.max_abs_scale,
            eval_fn=lambda v: float(term.scale) * v + float(term.offset)
            if use_float
            else int(term.scale) * v + int(term.offset),
        )
        if term.scale.denominator == 1 and term.offset.denominator == 1 and not use_float:
            return _solve_affine_thresholds(inner_term, 0)
        x_v = -term.offset / term.scale
        try:
            vf = float(x_v)
        except OverflowError:
            return False, []
        return (math.isfinite(vf), [vf] if math.isfinite(vf) else [])

    inner_targets: list[tuple[Fraction, bool]] = []
    if term.wrap == "none":
        inner_targets.append((w_target, use_float))
    elif term.wrap == "abs":
        if w_target > 0:
            inner_targets.append((w_target, use_float))
            inner_targets.append((-w_target, use_float))
        else:
            inner_targets.append((Fraction(0), use_float))
    elif term.wrap == "int":
        k = int(w_target)
        for cand_k in (k - 1, k, k + 1):
            inner_targets.append((Fraction(cand_k), term.force_float))

    roots: list[Number] = []
    for inner_t, want_float in inner_targets:
        x_frac = (inner_t - term.offset) / term.scale
        try:
            root_f = float(x_frac)
        except OverflowError:
            return False, []
        if not math.isfinite(root_f):
            return False, []

        if term.wrap in ("none", "abs"):
            try:
                t_f = float(target_const)
                peak_scale_term = max(abs(float(term.scale)), term.max_abs_scale) * abs(root_f)
                base_mag = max(
                    abs(float(term.offset)),
                    abs(float(term.outer_offset)),
                    abs(t_f),
                    abs(float(term.scale) * root_f),
                )
                mag = base_mag + term.extra_mag + peak_scale_term
                eff_scale = max(1e-300, abs(float(term.scale * term.outer_scale)))
                delta_max = (8.0 * math.ulp(mag)) / eff_scale
                out_lo = min(math.nextafter(root_f, -math.inf), root_f - delta_max)
                out_hi = max(math.nextafter(root_f, math.inf), root_f + delta_max)
                if not (math.isfinite(out_lo) and math.isfinite(out_hi)):
                    return False, []
                x_vertex: Optional[Fraction] = None
                if term.wrap == "abs" and w_target > 0:
                    x_vertex = -term.offset / term.scale
                    vf_center = float(x_vertex)
                    if not math.isfinite(vf_center):
                        return False, []
                    vf_cands = [
                        vf
                        for vf in (
                            math.nextafter(vf_center, -math.inf),
                            vf_center,
                            math.nextafter(vf_center, math.inf),
                        )
                        if math.isfinite(vf)
                    ]
                    v_min_f = vf_center
                    best_vf_score: Any = None
                    for vf in vf_cands:
                        val_vf = term.eval_fn(vf)
                        if not _is_real_num(val_vf):
                            return False, []
                        score_vf = val_vf if term.outer_scale > 0 else -val_vf
                        if best_vf_score is None or score_vf < best_vf_score:
                            best_vf_score = score_vf
                            v_min_f = vf
                    if x_frac > x_vertex:
                        out_lo = max(out_lo, v_min_f)
                        if out_hi <= out_lo:
                            out_hi = math.nextafter(out_lo, math.inf)
                    elif x_frac < x_vertex:
                        out_hi = min(out_hi, v_min_f)
                        if out_lo >= out_hi:
                            out_lo = math.nextafter(out_hi, -math.inf)
                    if not (math.isfinite(out_lo) and math.isfinite(out_hi)):
                        return False, []
                v_lo = term.eval_fn(out_lo)
                v_hi = term.eval_fn(out_hi)
                if not (_is_real_num(v_lo) and _is_real_num(v_hi)):
                    return False, []
                if v_lo == target_const or v_hi == target_const:
                    return False, []
                is_abs_vertex = term.wrap == "abs" and w_target == 0
                if is_abs_vertex:
                    if term.outer_scale > 0 and not (v_lo > target_const and v_hi > target_const):
                        return False, []
                    if term.outer_scale < 0 and not (v_lo < target_const and v_hi < target_const):
                        return False, []
                else:
                    if not ((v_lo < target_const < v_hi) or (v_hi < target_const < v_lo)):
                        return False, []

                swept_transitions: list[float] = []
                jump_floats: tuple[float, ...] = ()
                large_float_window = max(abs(out_lo), abs(out_hi)) >= float(_MAX_EXACT_FLOAT_INT)
                needs_exact_ulp_sweep = term.is_compound or (term.extra_mag > 2.0 * max(base_mag, 1e-300))
                if needs_exact_ulp_sweep:
                    cur_f = out_lo
                    prev_v = v_lo
                    prev_cmp = -1 if prev_v < target_const else (0 if prev_v == target_const else 1)
                    reached_hi = False
                    for _ in range(4096):
                        nxt_f = math.nextafter(cur_f, math.inf)
                        nxt_v = term.eval_fn(nxt_f)
                        if not _is_real_num(nxt_v):
                            return False, []
                        nxt_cmp = -1 if nxt_v < target_const else (0 if nxt_v == target_const else 1)
                        if nxt_cmp != prev_cmp:
                            swept_transitions.append(cur_f)
                            swept_transitions.append(nxt_f)
                        cur_f = nxt_f
                        prev_cmp = nxt_cmp
                        if cur_f >= out_hi:
                            reached_hi = True
                            break
                    if not reached_hi:
                        return False, []
                elif is_abs_vertex:
                    if term.eval_fn(root_f) == target_const:
                        a_l, b_l = _bisect_float_adjacent(
                            out_lo,
                            root_f,
                            lambda m: term.eval_fn(m) != target_const,
                        )
                        a_r, b_r = _bisect_float_adjacent(
                            root_f,
                            out_hi,
                            lambda m: term.eval_fn(m) == target_const,
                        )
                        if abs(_float_to_ord(a_r) - _float_to_ord(b_l)) > 2:
                            return False, []
                        jump_floats = (a_l, b_l, a_r, b_r)
                else:
                    inc = v_lo < v_hi
                    a_1, b_1 = _bisect_float_adjacent(
                        out_lo,
                        out_hi,
                        lambda m, inc_s=inc: (term.eval_fn(m) < target_const)
                        if inc_s
                        else (term.eval_fn(m) > target_const),
                    )
                    a_2, b_2 = _bisect_float_adjacent(
                        out_lo,
                        out_hi,
                        lambda m, inc_s=inc: (term.eval_fn(m) <= target_const)
                        if inc_s
                        else (term.eval_fn(m) >= target_const),
                    )
                    if abs(_float_to_ord(a_2) - _float_to_ord(b_1)) > 2:
                        return False, []
                    jump_floats = (a_1, b_1, a_2, b_2)
            except Exception:
                return False, []

            if large_float_window:
                try:
                    i_lo = int(Fraction(out_lo)) - 2
                    i_hi = int(Fraction(out_hi)) + 2
                    clamped_at_lo = False
                    clamped_at_hi = False
                    if x_vertex is not None:
                        iv_low = x_vertex.numerator // x_vertex.denominator
                        iv_high = -((-x_vertex.numerator) // x_vertex.denominator)
                        i_min = iv_low
                        best_iv_score: Any = None
                        for iv in (iv_low - 1, iv_low, iv_high, iv_high + 1):
                            val_iv = term.eval_fn(iv)
                            if not _is_real_num(val_iv):
                                return False, []
                            score_iv = val_iv if term.outer_scale > 0 else -val_iv
                            if best_iv_score is None or score_iv < best_iv_score:
                                best_iv_score = score_iv
                                i_min = iv
                        if x_frac > x_vertex and i_lo < i_min:
                            i_lo = i_min
                            i_hi = max(i_hi, i_lo + 1)
                            clamped_at_lo = True
                        elif x_frac < x_vertex and i_hi > i_min:
                            i_hi = i_min
                            i_lo = min(i_lo, i_hi - 1)
                            clamped_at_hi = True
                    if needs_exact_ulp_sweep:
                        if i_hi - i_lo > 4096:
                            return False, []
                        prev_vi_s = term.eval_fn(i_lo)
                        if not _is_real_num(prev_vi_s):
                            return False, []
                        prev_cmp_i = -1 if prev_vi_s < target_const else (0 if prev_vi_s == target_const else 1)
                        for im_s in range(i_lo + 1, i_hi + 1):
                            nxt_vi_s = term.eval_fn(im_s)
                            if not _is_real_num(nxt_vi_s):
                                return False, []
                            nxt_cmp_i = -1 if nxt_vi_s < target_const else (0 if nxt_vi_s == target_const else 1)
                            if nxt_cmp_i != prev_cmp_i:
                                roots.append(im_s - 1)
                                roots.append(im_s)
                            prev_cmp_i = nxt_cmp_i
                    elif is_abs_vertex:
                        v_ilo = term.eval_fn(i_lo)
                        v_ihi = term.eval_fn(i_hi)
                        if not (_is_real_num(v_ilo) and _is_real_num(v_ihi)):
                            return False, []
                        if v_ilo == target_const or v_ihi == target_const:
                            return False, []
                        i_mid_cands = (
                            int(Fraction(root_f)),
                            x_frac.numerator // x_frac.denominator,
                            -((-x_frac.numerator) // x_frac.denominator),
                        )
                        i_mid_hit: Optional[int] = None
                        for cand_m in i_mid_cands:
                            if i_lo < cand_m < i_hi and term.eval_fn(cand_m) == target_const:
                                i_mid_hit = cand_m
                                break
                        if i_mid_hit is not None:
                            ia, ib = i_lo, i_mid_hit
                            while ib - ia > 1:
                                im = (ia + ib) >> 1
                                if term.eval_fn(im) == target_const:
                                    ib = im
                                else:
                                    ia = im
                            ic, id_ = i_mid_hit, i_hi
                            while id_ - ic > 1:
                                im = (ic + id_) >> 1
                                if term.eval_fn(im) == target_const:
                                    ic = im
                                else:
                                    id_ = im
                            for cand_int in {ia, ib, ic, id_}:
                                roots.append(cand_int)
                    else:
                        v_ilo = term.eval_fn(i_lo)
                        v_ihi = term.eval_fn(i_hi)
                        if not (_is_real_num(v_ilo) and _is_real_num(v_ihi)):
                            return False, []
                        strict_bracket = (v_ilo < target_const < v_ihi) or (v_ihi < target_const < v_ilo)
                        clamped_hit = (
                            (clamped_at_lo and v_ilo == target_const and v_ihi != target_const)
                            or (clamped_at_hi and v_ihi == target_const and v_ilo != target_const)
                        )
                        if not (strict_bracket or clamped_hit):
                            return False, []
                        inc_i = v_ilo < v_ihi
                        ia, ib = i_lo, i_hi
                        while ib - ia > 1:
                            im = (ia + ib) >> 1
                            vim = term.eval_fn(im)
                            if (vim < target_const) if inc_i else (vim > target_const):
                                ia = im
                            else:
                                ib = im
                        ic, id_ = i_lo, i_hi
                        while id_ - ic > 1:
                            im = (ic + id_) >> 1
                            vim = term.eval_fn(im)
                            if (vim <= target_const) if inc_i else (vim >= target_const):
                                ic = im
                            else:
                                id_ = im
                        for cand_int in {ia, ib, ic, id_}:
                            roots.append(cand_int)
                except Exception:
                    return False, []

            if swept_transitions:
                for st_f in swept_transitions:
                    if math.isfinite(st_f):
                        roots.append(st_f)

            if not want_float and x_frac.denominator == 1:
                int_root = int(x_frac)
                if not _is_finite_num(int_root):
                    return False, []
                roots.append(int_root)
                if not term.is_identity:
                    for extra_f in jump_floats:
                        if math.isfinite(extra_f) and extra_f != float(int_root):
                            roots.append(extra_f)
                continue

            roots.append(root_f)
            if not term.is_identity:
                for extra_f in jump_floats:
                    if math.isfinite(extra_f):
                        roots.append(extra_f)
            continue

        # term.wrap == "int"
        try:
            t_f_int = float(target_const)
            peak_scale_i = max(abs(float(term.scale)), term.max_abs_scale) * abs(root_f)
            base_mag_i = max(
                abs(float(term.offset)),
                abs(float(term.outer_offset)),
                abs(t_f_int),
                abs(float(term.scale) * root_f),
            )
            mag_i = base_mag_i + term.extra_mag + peak_scale_i
            eff_scale_i = max(1e-300, abs(float(term.scale * term.outer_scale)))
            delta_max_i = (8.0 * math.ulp(mag_i)) / eff_scale_i
            out_lo_i = min(math.nextafter(root_f, -math.inf), root_f - delta_max_i)
            out_hi_i = max(math.nextafter(root_f, math.inf), root_f + delta_max_i)
            if not (math.isfinite(out_lo_i) and math.isfinite(out_hi_i)):
                return False, []
            v_lo_i = term.eval_fn(out_lo_i)
            v_hi_i = term.eval_fn(out_hi_i)
            if inner_t != 0 and v_lo_i == v_hi_i:
                return False, []
            cur_fi = out_lo_i
            prev_vi = v_lo_i
            reached_hi_i = False
            for _ in range(4096):
                nxt_fi = math.nextafter(cur_fi, math.inf)
                nxt_vi = term.eval_fn(nxt_fi)
                if nxt_vi != prev_vi:
                    roots.append(cur_fi)
                    roots.append(nxt_fi)
                cur_fi = nxt_fi
                prev_vi = nxt_vi
                if cur_fi >= out_hi_i:
                    reached_hi_i = True
                    break
            if not reached_hi_i:
                return False, []
            if not want_float and x_frac.denominator == 1:
                int_root = int(x_frac)
                if _is_finite_num(int_root):
                    roots.append(int_root)
            else:
                roots.append(root_f)
        except Exception:
            return False, []

    int_equiv_probes: set[int] = set(range(-4, 10))
    for r_val in roots:
        try:
            rf_probe = float(r_val)
            if math.isfinite(rf_probe):
                ir = int(round(rf_probe))
                int_equiv_probes.update((ir - 2, ir - 1, ir, ir + 1, ir + 2))
                for nf in (
                    math.nextafter(rf_probe, -math.inf),
                    rf_probe,
                    math.nextafter(rf_probe, math.inf),
                ):
                    if math.isfinite(nf) and Fraction(nf).denominator == 1:
                        int_equiv_probes.add(int(Fraction(nf)))
        except (OverflowError, TypeError, ValueError):
            pass
    for i_cand in int_equiv_probes:
        try:
            f_cand = float(i_cand)
            if not math.isfinite(f_cand) or Fraction(f_cand) != Fraction(i_cand):
                continue
            vi_c = term.eval_fn(i_cand)
            vf_c = term.eval_fn(f_cand)
            ci = -1 if vi_c < target_const else (0 if vi_c == target_const else 1)
            cf = -1 if vf_c < target_const else (0 if vf_c == target_const else 1)
            if ci != cf:
                return False, []
        except Exception:
            return False, []

    if not roots:
        return False, []
    return True, roots


@dataclass
class _AxisAcc:
    name: str
    numeric_thresholds: list[Number] = field(default_factory=list)
    has_float: bool = False
    param_int_only: bool = False
    optional_key_seen: bool = False
    string_values: set[str] = field(default_factory=set)
    string_probes: set[str] = field(default_factory=set)
    string_views: set[tuple[str, ...]] = field(default_factory=set)
    boolean_seen: bool = False
    truthiness_seen: bool = False
    truthiness_str_ops: set[tuple[str, ...]] = field(default_factory=set)
    is_bool_identity_seen: bool = False
    hint_kind: Optional[str] = None

    def add_numeric(self, values: Sequence[Number]) -> None:
        for val in values:
            if type(val) is float:
                self.has_float = True
            self.numeric_thresholds.append(val)

    def add_string(self, val: str) -> None:
        self.string_values.add(val)

    def has_type_conflict(self) -> bool:
        has_num = bool(self.numeric_thresholds)
        has_str = bool(self.string_values)
        return has_num and has_str

    def resolved_kind(self) -> str:
        if self.numeric_thresholds:
            return "numeric"
        if self.string_values:
            return "categorical"
        if self.hint_kind is not None:
            return self.hint_kind
        if self.boolean_seen or self.truthiness_seen:
            return "boolean"
        return "boolean"


@dataclass(frozen=True)
class HarvestedAxis:
    name: str
    kind: str
    raw_thresholds: tuple[Any, ...]
    values: tuple[Any, ...]


def _dedupe_sorted_numbers(nums: Sequence[Number], prefer_float: bool) -> list[Number]:
    by_val: dict[Fraction, Number] = {}
    for num in nums:
        key = Fraction(num)
        prev = by_val.get(key)
        if prev is None:
            by_val[key] = float(num) if (prefer_float and type(num) is int) else num
        elif type(num) is float and type(prev) is int:
            by_val[key] = num
    return [by_val[k] for k in sorted(by_val.keys())]


def _midpoint(a: Number, b: Number) -> Optional[Number]:
    if type(a) is int and type(b) is int and b - a >= 2:
        mid_i = (a + b) // 2
        if a < mid_i < b:
            return mid_i
    try:
        mid_f = a / 2 + b / 2
        if a < mid_f < b:
            return mid_f
        nxt = math.nextafter(float(a), math.inf)
        if a < nxt < b:
            return nxt
    except OverflowError:
        mid_big = (a + b) // 2
        if a < mid_big < b:
            return mid_big
    return None


def _flip_first_cased(text: str) -> str:
    chars = list(text)
    for idx, ch in enumerate(chars):
        swapped = ch.swapcase()
        if swapped != ch:
            chars[idx] = swapped
            return "".join(chars)
    return text


def _build_axis(acc: _AxisAcc) -> HarvestedAxis:
    prefix: tuple[Any, ...] = (_MISSING_KEY,) if acc.optional_key_seen else ()
    kind = acc.resolved_kind()
    if kind == "numeric":
        raw_nums: list[Number] = list(acc.numeric_thresholds)
        if acc.truthiness_seen:
            raw_nums.append(0 if acc.param_int_only or not acc.has_float else 0.0)
        if acc.boolean_seen:
            raw_nums.extend([0, 1] if acc.param_int_only or not acc.has_float else [0.0, 1.0])
        if acc.param_int_only:
            int_splits_set: set[int] = set()
            for num in raw_nums or [0]:
                fv = Fraction(num)
                if fv.denominator == 1:
                    int_splits_set.add(int(fv))
                else:
                    int_splits_set.add(fv.numerator // fv.denominator)
                    int_splits_set.add(-((-fv.numerator) // fv.denominator))
            int_splits = sorted(int_splits_set)
            int_reps: list[Number] = [int_splits[0] - 1]
            for idx, split_i in enumerate(int_splits):
                int_reps.append(split_i)
                if idx + 1 < len(int_splits) and int_splits[idx + 1] - split_i >= 2:
                    int_reps.append((split_i + int_splits[idx + 1]) // 2)
            int_reps.append(int_splits[-1] + 1)
            return HarvestedAxis(acc.name, "numeric", tuple(int_splits), (*prefix, *int_reps))

        splits = _dedupe_sorted_numbers(raw_nums or [0], acc.has_float)
        lo_cand = splits[0] - 1
        lo_pt = lo_cand if lo_cand < splits[0] else math.nextafter(float(splits[0]), -math.inf)
        hi_cand = splits[-1] + 1
        hi_pt = hi_cand if hi_cand > splits[-1] else math.nextafter(float(splits[-1]), math.inf)
        reps: list[Number] = [lo_pt]
        for idx, split in enumerate(splits):
            reps.append(split)
            if idx + 1 < len(splits):
                mid = _midpoint(split, splits[idx + 1])
                if mid is not None:
                    reps.append(mid)
        reps.append(hi_pt)
        return HarvestedAxis(acc.name, "numeric", tuple(splits), (*prefix, *reps))

    if kind == "categorical":
        str_set = set(acc.string_values)
        if acc.truthiness_seen:
            str_set.add("")
        known = sorted(str_set)
        rep_set = set(str_set) | set(acc.string_probes)
        ordered_reps = sorted(rep_set)
        sentinel = "__other__"
        idx = 1
        while sentinel in rep_set:
            sentinel = f"__other_{idx}__"
            idx += 1
        return HarvestedAxis(acc.name, "categorical", tuple(known), (*prefix, *ordered_reps, sentinel))

    return HarvestedAxis(acc.name, "boolean", (False, True), (*prefix, False, True))


def _param_names_and_defaults(fn_node: ast.FunctionDef) -> tuple[list[str], dict[str, ast.AST], dict[str, str]]:
    pos_args = [*fn_node.args.posonlyargs, *fn_node.args.args]
    names = [a.arg for a in pos_args] + [a.arg for a in fn_node.args.kwonlyargs]
    defaults: dict[str, ast.AST] = {}
    n_pos_def = len(fn_node.args.defaults)
    if n_pos_def:
        for arg_node, def_expr in zip(pos_args[-n_pos_def:], fn_node.args.defaults):
            defaults[arg_node.arg] = def_expr
    for arg_node, def_expr in zip(fn_node.args.kwonlyargs, fn_node.args.kw_defaults):
        if def_expr is not None:
            defaults[arg_node.arg] = def_expr
    annotations: dict[str, str] = {}
    for arg_node in [*pos_args, *fn_node.args.kwonlyargs]:
        if isinstance(arg_node.annotation, ast.Name):
            annotations[arg_node.arg] = arg_node.annotation.id
        elif isinstance(arg_node.annotation, ast.Subscript) and isinstance(arg_node.annotation.value, ast.Name):
            annotations[arg_node.arg] = arg_node.annotation.value.id
    return names, defaults, annotations


def _detect_container_param(
    target_fn: ast.FunctionDef,
    functions: Mapping[str, ast.FunctionDef],
) -> bool:
    names, _, annotations = _param_names_and_defaults(target_fn)
    if len(names) != 1 or target_fn.args.vararg or target_fn.args.kwarg:
        return False
    p0 = names[0]
    if annotations.get(p0) in _CONTAINER_ANNOTATIONS:
        return True

    visited: set[tuple[str, str]] = set()

    def _uses_as_mapping(fn_node: ast.FunctionDef, tracked_var: str) -> bool:
        key = (fn_node.name, tracked_var)
        if key in visited:
            return False
        visited.add(key)
        for node in ast.walk(fn_node):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == tracked_var:
                return True
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == tracked_var
                and node.func.attr == "get"
            ):
                return True
            if (
                isinstance(node, ast.Compare)
                and any(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops)
                and any(isinstance(c, ast.Name) and c.id == tracked_var for c in node.comparators)
            ):
                return True
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
                callee = functions[node.func.id]
                c_names, _, _ = _param_names_and_defaults(callee)
                for idx_a, arg_expr in enumerate(node.args):
                    if isinstance(arg_expr, ast.Name) and arg_expr.id == tracked_var and idx_a < len(c_names):
                        if _uses_as_mapping(callee, c_names[idx_a]):
                            return True
                for kw in node.keywords:
                    if (
                        kw.arg
                        and isinstance(kw.value, ast.Name)
                        and kw.value.id == tracked_var
                        and kw.arg in c_names
                    ):
                        if _uses_as_mapping(callee, kw.arg):
                            return True
        return False

    return _uses_as_mapping(target_fn, p0)


class _ASTHarvester:
    def __init__(
        self,
        functions: Mapping[str, ast.FunctionDef],
        constants: Mapping[str, Any],
        input_mode: str,
    ) -> None:
        self.functions = functions
        self.constants = constants
        self.input_mode = input_mode
        self.axes: dict[str, _AxisAcc] = {}
        self.axis_order: list[str] = []
        self.unharvested: list[str] = []
        self._unharvested_seen: set[str] = set()
        self.called_helpers: set[str] = set()

    def ensure_axis(self, name: str) -> _AxisAcc:
        if name not in self.axes:
            self.axes[name] = _AxisAcc(name)
            self.axis_order.append(name)
        return self.axes[name]

    def record_unharvested(self, desc: str) -> None:
        cleaned = " ".join(desc.split())
        if cleaned not in self._unharvested_seen:
            self._unharvested_seen.add(cleaned)
            self.unharvested.append(cleaned)

    def apply_literal_hint(self, acc: _AxisAcc, val: Any) -> None:
        if type(val) is bool:
            acc.boolean_seen = True
            if acc.hint_kind is None:
                acc.hint_kind = "boolean"
        elif type(val) in (int, float) and _is_finite_num(val):
            if type(val) is float:
                acc.has_float = True
            acc.hint_kind = "numeric"
        elif type(val) is str:
            acc.hint_kind = "categorical"
            acc.add_string(val)

    def apply_annotation_hint(self, acc: _AxisAcc, ann: Optional[str]) -> None:
        if ann in ("int", "float"):
            acc.hint_kind = "numeric"
            if ann == "float":
                acc.has_float = True
        elif ann == "str":
            acc.hint_kind = "categorical"
        elif ann == "bool" and acc.hint_kind is None:
            acc.hint_kind = "boolean"

    def _visible_constants(self, env: Mapping[str, tuple[_SymVal, ...]]) -> dict[str, Any]:
        if not env:
            return dict(self.constants)
        return {k: v for k, v in self.constants.items() if k not in env}

    def harvest_entry(self, fn_node: ast.FunctionDef) -> None:
        for dec in fn_node.decorator_list:
            self.record_unharvested(f"decorator @{_unparse(dec)} on {fn_node.name}")
        if fn_node.args.vararg or fn_node.args.kwarg:
            self.record_unharvested(f"variadic signature on {fn_node.name}")
        names, defaults, annotations = _param_names_and_defaults(fn_node)
        env: dict[str, tuple[_SymVal, ...]] = {}
        if self.input_mode == "dict":
            env[names[0]] = (_ContainerSym(names[0]),)
        else:
            for p_name in names:
                acc = self.ensure_axis(p_name)
                p_ann = annotations.get(p_name)
                self.apply_annotation_hint(acc, p_ann)
                if p_ann == "int":
                    acc.param_int_only = True
                if p_name in defaults:
                    ok, lit = _eval_static_literal(defaults[p_name], self.constants)
                    if ok:
                        if acc.param_int_only and type(lit) is float:
                            self.record_unharvested(f"float default {lit!r} on int-annotated parameter {p_name!r}")
                        self.apply_literal_hint(acc, lit)
                env[p_name] = (_AffineTerm(p_name),)

        self._walk_block(fn_node.body, env, frozenset({fn_node.name}))
        for name in self.axis_order:
            acc = self.axes[name]
            if acc.has_type_conflict():
                self.record_unharvested(f"conflicting numeric and string comparisons on {name!r}")
            if acc.is_bool_identity_seen and acc.resolved_kind() != "boolean":
                self.record_unharvested(f"boolean identity check (is True/False) mixed with {acc.resolved_kind()} on {name!r}")
            if acc.resolved_kind() == "categorical":
                views = set(acc.string_views)
                for t_ops in acc.truthiness_str_ops:
                    if any(op in ("strip", "lstrip", "rstrip") for op in t_ops):
                        views.add(t_ops)
                    elif views:
                        views.add(t_ops)
                if len(views) > 1:
                    self.record_unharvested(f"mixed raw and normalized string views on {name!r}")

    def _walk_block(
        self,
        stmts: Sequence[ast.stmt],
        env: dict[str, tuple[_SymVal, ...]],
        call_stack: frozenset[str],
    ) -> tuple[bool, list[_SymVal]]:
        returns: list[_SymVal] = []
        for stmt in stmts:
            terminated, sub_returns = self._walk_stmt(stmt, env, call_stack)
            returns.extend(sub_returns)
            if terminated:
                return True, returns
        return False, returns

    def _walk_stmt(
        self,
        stmt: ast.stmt,
        env: dict[str, tuple[_SymVal, ...]],
        call_stack: frozenset[str],
    ) -> tuple[bool, list[_SymVal]]:
        if isinstance(stmt, ast.Pass):
            return False, []

        if isinstance(stmt, ast.Return):
            if stmt.value is None:
                return True, [_ConstSym(None)]
            ret_vals = list(self._eval_expr(stmt.value, env, call_stack))
            for rv_item in ret_vals:
                if isinstance(rv_item, _OpaqueSym):
                    self.record_unharvested(rv_item.reason)
                elif isinstance(rv_item, _AffineTerm):
                    if rv_item.is_plain_or_str:
                        self.ensure_axis(rv_item.feature).string_views.add(rv_item.str_ops)
                    if len(call_stack) == 1:
                        self.record_unharvested(
                            f"non-constant return expression depending on input {rv_item.feature!r}"
                        )
            return True, ret_vals

        if isinstance(stmt, ast.Raise):
            if stmt.exc is not None:
                for exc_v in self._eval_expr(stmt.exc, env, call_stack):
                    if isinstance(exc_v, _OpaqueSym):
                        self.record_unharvested(exc_v.reason)
            return True, []

        if isinstance(stmt, ast.Assert):
            self._harvest_condition(stmt.test, env, call_stack)
            if stmt.msg is not None:
                for msg_v in self._eval_expr(stmt.msg, env, call_stack):
                    if isinstance(msg_v, _OpaqueSym):
                        self.record_unharvested(msg_v.reason)
            return False, []

        if isinstance(stmt, ast.Assign):
            rhs_tree = self._eval_rhs_value(stmt.value, env, call_stack)
            for target in stmt.targets:
                self._bind_lhs_target(target, rhs_tree, env)
            return False, []

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                rhs_tree = self._eval_rhs_value(stmt.value, env, call_stack)
                self._bind_lhs_target(stmt.target, rhs_tree, env)
            return False, []

        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name):
                synthesized = ast.BinOp(
                    left=ast.Name(id=stmt.target.id, ctx=ast.Load()),
                    op=stmt.op,
                    right=stmt.value,
                )
                aug_vals = self._eval_expr(synthesized, env, call_stack)
                for av in aug_vals:
                    if isinstance(av, _OpaqueSym):
                        self.record_unharvested(av.reason)
                env[stmt.target.id] = aug_vals
            else:
                self.record_unharvested(_unparse(stmt))
            return False, []

        if isinstance(stmt, ast.Expr):
            for expr_v in self._eval_expr(stmt.value, env, call_stack):
                if isinstance(expr_v, _OpaqueSym):
                    self.record_unharvested(expr_v.reason)
            return False, []

        if isinstance(stmt, ast.If):
            self._harvest_condition(stmt.test, env, call_stack)
            body_env = dict(env)
            else_env = dict(env)
            b_term, b_ret = self._walk_block(stmt.body, body_env, call_stack)
            e_term, e_ret = self._walk_block(stmt.orelse, else_env, call_stack)
            if not b_term and not e_term:
                self._merge_env_into(env, body_env, else_env)
            elif not b_term:
                env.clear()
                env.update(body_env)
            elif not e_term:
                env.clear()
                env.update(else_env)
            return (b_term and e_term), [*b_ret, *e_ret]

        if _AST_MATCH and isinstance(stmt, _AST_MATCH):
            return self._walk_match(stmt, env, call_stack)

        if isinstance(stmt, (ast.For, ast.While)):
            self.record_unharvested(f"loop construct: {_unparse(stmt).splitlines()[0]}")
            loop_env = dict(env)
            if isinstance(stmt, ast.For):
                for nm in _extract_target_names(stmt.target):
                    loop_env[nm] = (_OpaqueSym(f"loop variable {nm}"),)
            else:
                self._harvest_condition(stmt.test, loop_env, call_stack)
            _, l_ret = self._walk_block(stmt.body, loop_env, call_stack)
            for k in loop_env:
                if _sym_key_tuple(env.get(k, ())) != _sym_key_tuple(loop_env.get(k, ())):
                    env[k] = (_OpaqueSym(f"loop-mutated variable {k}"),)
            return False, l_ret

        self.record_unharvested(
            f"unsupported statement {type(stmt).__name__} at line {getattr(stmt, 'lineno', '?')}"
        )
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                env[sub.id] = (_OpaqueSym(f"mutated in {type(stmt).__name__}: {sub.id}"),)
        return False, []

    def _walk_match(
        self,
        stmt: Any,
        env: dict[str, tuple[_SymVal, ...]],
        call_stack: frozenset[str],
    ) -> tuple[bool, list[_SymVal]]:
        subj_syms = self._eval_expr(stmt.subject, env, call_stack)
        returns: list[_SymVal] = []
        live_envs: list[dict[str, tuple[_SymVal, ...]]] = []
        has_wildcard = False
        all_terminated = True

        for case in stmt.cases:
            c_env = dict(env)
            is_wild = self._harvest_match_pattern(subj_syms, case.pattern, c_env)
            if is_wild and case.guard is None:
                has_wildcard = True
            if case.guard is not None:
                self._harvest_condition(case.guard, c_env, call_stack)
            c_term, c_ret = self._walk_block(case.body, c_env, call_stack)
            returns.extend(c_ret)
            if not c_term:
                all_terminated = False
                live_envs.append(c_env)

        if live_envs:
            base = dict(live_envs[0])
            for extra in live_envs[1:]:
                self._merge_env_into(base, dict(base), extra)
            if not has_wildcard:
                self._merge_env_into(base, dict(base), dict(env))
            env.clear()
            env.update(base)
        return (has_wildcard and all_terminated), returns

    def _harvest_match_pattern(
        self,
        subj_syms: tuple[_SymVal, ...],
        pattern: Any,
        env: dict[str, tuple[_SymVal, ...]],
    ) -> bool:
        cls_name = type(pattern).__name__
        if cls_name == "MatchAs":
            if pattern.name:
                env[pattern.name] = subj_syms
            if pattern.pattern is None:
                return True
            return self._harvest_match_pattern(subj_syms, pattern.pattern, env)
        if cls_name == "MatchValue":
            ok, lit = _eval_static_literal(pattern.value, self._visible_constants(env))
            if not ok:
                self.record_unharvested(f"match pattern {_unparse(pattern)}")
                return False
            for sym in subj_syms:
                if not self._harvest_pair(sym, ast.Eq(), _ConstSym(lit)):
                    self.record_unharvested(f"match pattern {_unparse(pattern)}")
            return False
        if cls_name == "MatchSingleton":
            for sym in subj_syms:
                if not self._harvest_pair(sym, ast.Eq(), _ConstSym(pattern.value)):
                    self.record_unharvested(f"match pattern {_unparse(pattern)}")
            return False
        if cls_name == "MatchOr":
            return any(self._harvest_match_pattern(subj_syms, p, env) for p in pattern.patterns)
        self.record_unharvested(f"structural match pattern {_unparse(pattern)}")
        return False

    def _eval_rhs_value(
        self,
        value_expr: ast.AST,
        env: dict[str, tuple[_SymVal, ...]],
        call_stack: frozenset[str],
    ) -> tuple[str, Any]:
        if isinstance(value_expr, (ast.Tuple, ast.List)) and not any(
            isinstance(e, ast.Starred) for e in value_expr.elts
        ):
            items = [self._eval_rhs_value(elt, env, call_stack) for elt in value_expr.elts]
            return ("seq", items)
        vals = self._eval_expr(value_expr, env, call_stack)
        for bv in vals:
            if isinstance(bv, _OpaqueSym):
                self.record_unharvested(bv.reason)
        return ("leaf", vals)

    def _flatten_rhs_tree(self, rhs_tree: tuple[str, Any]) -> tuple[_SymVal, ...]:
        kind, payload = rhs_tree
        if kind == "leaf":
            return payload
        const_elems: list[Any] = []
        for sub in payload:
            sub_syms = self._flatten_rhs_tree(sub)
            if len(sub_syms) == 1 and isinstance(sub_syms[0], _ConstSym):
                const_elems.append(sub_syms[0].value)
            else:
                return (_OpaqueSym("non-literal sequence value"),)
        return (_ConstSym(tuple(const_elems)),)

    def _bind_lhs_target(
        self,
        target: ast.AST,
        rhs_tree: tuple[str, Any],
        env: dict[str, tuple[_SymVal, ...]],
    ) -> None:
        if isinstance(target, ast.Name):
            syms = self._flatten_rhs_tree(rhs_tree)
            for s_item in syms:
                if isinstance(s_item, _OpaqueSym):
                    self.record_unharvested(s_item.reason)
            env[target.id] = syms
            return
        if isinstance(target, (ast.Tuple, ast.List)) and not any(
            isinstance(e, ast.Starred) for e in target.elts
        ):
            kind, payload = rhs_tree
            if kind == "seq" and len(payload) == len(target.elts):
                for t_elt, sub_rhs in zip(target.elts, payload):
                    self._bind_lhs_target(t_elt, sub_rhs, env)
                return
            if (
                kind == "leaf"
                and len(payload) == 1
                and isinstance(payload[0], _ConstSym)
                and isinstance(payload[0].value, tuple)
                and len(payload[0].value) == len(target.elts)
            ):
                for t_elt, elem_val in zip(target.elts, payload[0].value):
                    self._bind_lhs_target(t_elt, ("leaf", (_ConstSym(elem_val),)), env)
                return
        self.record_unharvested(f"non-scalar assignment target {_unparse(target)}")
        for nm in _extract_target_names(target):
            env[nm] = (_OpaqueSym(f"unpacked target {nm}"),)

    @staticmethod
    def _merge_env_into(
        dest: dict[str, tuple[_SymVal, ...]],
        left: Mapping[str, tuple[_SymVal, ...]],
        right: Mapping[str, tuple[_SymVal, ...]],
    ) -> None:
        merged: dict[str, tuple[_SymVal, ...]] = {}
        for key in set(left) | set(right):
            merged[key] = _dedupe_syms([*left.get(key, ()), *right.get(key, ())], limit=8)
        dest.clear()
        dest.update(merged)

    def _eval_expr(
        self,
        expr: ast.AST,
        env: dict[str, tuple[_SymVal, ...]],
        call_stack: frozenset[str],
    ) -> tuple[_SymVal, ...]:
        if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
            vals = self._eval_expr(expr.value, env, call_stack)
            env[expr.target.id] = vals
            return vals

        if isinstance(expr, ast.Name):
            if expr.id in env:
                return env[expr.id]
            if expr.id in self.constants:
                return (_ConstSym(self.constants[expr.id]),)
            return (_OpaqueSym(f"unresolved symbol {expr.id}"),)

        ok, lit = _eval_static_literal(expr, self._visible_constants(env))
        if ok:
            return (_ConstSym(lit),)

        if isinstance(expr, ast.Subscript):
            return self._eval_subscript(expr, env, call_stack)

        if isinstance(expr, ast.UnaryOp):
            return self._eval_unary(expr, env, call_stack)

        if isinstance(expr, ast.BinOp):
            return self._eval_binop(expr, env, call_stack)

        if isinstance(expr, ast.BoolOp):
            ok_all = all(self._harvest_condition(v, env, call_stack) for v in expr.values)
            return (_BoolCondSym() if ok_all else _OpaqueSym(_unparse(expr)),)

        if isinstance(expr, ast.Compare):
            ok_cmp = self._harvest_compare(expr, env, call_stack)
            return (_BoolCondSym() if ok_cmp else _OpaqueSym(_unparse(expr)),)

        if isinstance(expr, ast.IfExp):
            self._harvest_condition(expr.test, env, call_stack)
            b_vals = self._eval_expr(expr.body, dict(env), call_stack)
            e_vals = self._eval_expr(expr.orelse, dict(env), call_stack)
            return _dedupe_syms([*b_vals, *e_vals])

        if isinstance(expr, ast.Call):
            return self._eval_call(expr, env, call_stack)

        return (_OpaqueSym(_unparse(expr)),)

    def _eval_subscript(
        self,
        expr: ast.Subscript,
        env: dict[str, tuple[_SymVal, ...]],
        call_stack: frozenset[str],
    ) -> tuple[_SymVal, ...]:
        base_vals = self._eval_expr(expr.value, env, call_stack)
        slice_node = expr.slice
        if type(slice_node).__name__ == "Index":
            slice_node = getattr(slice_node, "value")
        ok_key, key_val = _eval_static_literal(slice_node, self._visible_constants(env))
        out: list[_SymVal] = []
        for base in base_vals:
            if isinstance(base, _ContainerSym):
                if ok_key and type(key_val) is str and key_val.strip():
                    self.ensure_axis(key_val)
                    out.append(_AffineTerm(key_val))
                else:
                    out.append(_OpaqueSym(f"dynamic container subscript {_unparse(expr)}"))
            else:
                out.append(_OpaqueSym(f"subscript {_unparse(expr)}"))
        return _dedupe_syms(out) or (_OpaqueSym(_unparse(expr)),)

    def _eval_unary(
        self,
        expr: ast.UnaryOp,
        env: dict[str, tuple[_SymVal, ...]],
        call_stack: frozenset[str],
    ) -> tuple[_SymVal, ...]:
        if isinstance(expr.op, ast.Not):
            ok = self._harvest_condition(expr.operand, env, call_stack)
            return (_BoolCondSym() if ok else _OpaqueSym(_unparse(expr)),)
        sub_vals = self._eval_expr(expr.operand, env, call_stack)
        if isinstance(expr.op, ast.UAdd):
            return sub_vals
        if isinstance(expr.op, ast.USub):
            out: list[_SymVal] = []
            for item in sub_vals:
                if isinstance(item, _AffineTerm):
                    out.append(_affine_negate(item))
                elif isinstance(item, _ConstSym) and type(item.value) in (int, float):
                    res = -item.value
                    out.append(_ConstSym(res) if _is_finite_num(res) else _OpaqueSym(_unparse(expr)))
                else:
                    out.append(_OpaqueSym(_unparse(expr)))
            return _dedupe_syms(out)
        return (_OpaqueSym(_unparse(expr)),)

    def _eval_binop(
        self,
        expr: ast.BinOp,
        env: dict[str, tuple[_SymVal, ...]],
        call_stack: frozenset[str],
    ) -> tuple[_SymVal, ...]:
        lhs_vals = self._eval_expr(expr.left, env, call_stack)
        rhs_vals = self._eval_expr(expr.right, env, call_stack)
        out: list[_SymVal] = []
        for lv in lhs_vals:
            for rv in rhs_vals:
                out.append(self._combine_binop_pair(lv, expr.op, rv, expr))
        return _dedupe_syms(out)

    def _combine_binop_pair(self, lv: _SymVal, op: ast.operator, rv: _SymVal, raw: ast.AST) -> _SymVal:
        if isinstance(lv, _ConstSym) and isinstance(rv, _ConstSym):
            if type(lv.value) in (int, float) and type(rv.value) in (int, float):
                try:
                    if isinstance(op, ast.Add):
                        res = lv.value + rv.value
                    elif isinstance(op, ast.Sub):
                        res = lv.value - rv.value
                    elif isinstance(op, ast.Mult):
                        res = lv.value * rv.value
                    elif isinstance(op, ast.Div) and rv.value != 0:
                        res = lv.value / rv.value
                    else:
                        return _OpaqueSym(_unparse(raw))
                    return _ConstSym(res) if _is_finite_num(res) else _OpaqueSym(_unparse(raw))
                except (ArithmeticError, OverflowError):
                    return _OpaqueSym(_unparse(raw))
            return _OpaqueSym(_unparse(raw))

        if isinstance(op, (ast.Add, ast.Sub)):
            sub = isinstance(op, ast.Sub)
            if isinstance(lv, _AffineTerm) and isinstance(rv, _ConstSym) and type(rv.value) in (int, float) and _is_finite_num(rv.value):
                delta = -rv.value if sub else rv.value
                return _affine_add_const(lv, delta)
            if isinstance(lv, _ConstSym) and type(lv.value) in (int, float) and _is_finite_num(lv.value) and isinstance(rv, _AffineTerm):
                if sub:
                    neg_rv = _affine_negate(rv)
                    if not isinstance(neg_rv, _AffineTerm):
                        return neg_rv
                    target_rv = neg_rv
                else:
                    target_rv = rv
                return _affine_add_const(target_rv, lv.value, const_on_left=True)
            if isinstance(lv, _AffineTerm) and isinstance(rv, _AffineTerm):
                return _combine_affine_terms(lv, rv, subtract=sub)

        if isinstance(op, ast.Mult):
            if isinstance(lv, _AffineTerm) and isinstance(rv, _ConstSym) and type(rv.value) in (int, float) and _is_finite_num(rv.value):
                return _affine_mul_const(lv, rv.value)
            if isinstance(lv, _ConstSym) and type(lv.value) in (int, float) and _is_finite_num(lv.value) and isinstance(rv, _AffineTerm):
                return _affine_mul_const(rv, lv.value, const_on_left=True)

        if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if (
                isinstance(op, ast.Div)
                and isinstance(lv, _AffineTerm)
                and isinstance(rv, _ConstSym)
                and type(rv.value) in (int, float)
                and _is_finite_num(rv.value)
                and rv.value != 0
            ):
                return _affine_div_const(lv, rv.value)
            if isinstance(rv, _AffineTerm):
                self._harvest_pair(rv, ast.Eq(), _ConstSym(0))

        return _OpaqueSym(_unparse(raw))

    def _eval_call(
        self,
        expr: ast.Call,
        env: dict[str, tuple[_SymVal, ...]],
        call_stack: frozenset[str],
    ) -> tuple[_SymVal, ...]:
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "get":
            base_vals = self._eval_expr(expr.func.value, env, call_stack)
            if any(isinstance(b, _ContainerSym) for b in base_vals):
                if not (1 <= len(expr.args) <= 2) or expr.keywords:
                    return (_OpaqueSym(_unparse(expr)),)
                ok_k, key_val = _eval_static_literal(expr.args[0], self._visible_constants(env))
                if not (ok_k and type(key_val) is str and key_val.strip()):
                    return (_OpaqueSym(f"dynamic container .get({_unparse(expr)})"),)
                acc = self.ensure_axis(key_val)
                acc.optional_key_seen = True
                if len(expr.args) == 2:
                    ok_d, def_val = _eval_static_literal(expr.args[1], self._visible_constants(env))
                    if ok_d:
                        if def_val is not None:
                            self.apply_literal_hint(acc, def_val)
                    else:
                        return (_OpaqueSym(f"non-literal default in {_unparse(expr)}"),)
                return (_AffineTerm(key_val),)

        if (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr in ("strip", "lstrip", "rstrip", "lower", "upper")
            and not expr.args
            and not expr.keywords
        ):
            m_name = expr.func.attr
            base_vals = self._eval_expr(expr.func.value, env, call_stack)
            str_out: list[_SymVal] = []
            for item in base_vals:
                if isinstance(item, _ConstSym) and type(item.value) is str:
                    str_out.append(_ConstSym(getattr(item.value, m_name)()))
                elif isinstance(item, _AffineTerm) and item.is_plain_or_str:
                    self.ensure_axis(item.feature).hint_kind = "categorical"
                    str_out.append(_AffineTerm(feature=item.feature, str_ops=(*item.str_ops, m_name)))
                else:
                    str_out.append(_OpaqueSym(_unparse(expr)))
            return _dedupe_syms(str_out)

        if (
            isinstance(expr.func, ast.Name)
            and expr.func.id in ("abs", "int", "float")
            and len(expr.args) == 1
            and not expr.keywords
        ):
            fn_id = expr.func.id
            arg_vals = self._eval_expr(expr.args[0], env, call_stack)
            out: list[_SymVal] = []
            for item in arg_vals:
                if isinstance(item, _AffineTerm) and item.wrap == "none" and not item.str_ops:
                    fn = item.eval_fn
                    if fn_id == "abs":
                        out.append(
                            _AffineTerm(
                                feature=item.feature,
                                scale=item.scale,
                                offset=item.offset,
                                wrap="abs",
                                force_float=item.force_float,
                                is_compound=item.is_compound,
                                extra_mag=item.extra_mag,
                                max_abs_scale=item.max_abs_scale,
                                eval_fn=lambda v, f=fn: abs(f(v)),
                            )
                        )
                    elif fn_id == "int":
                        out.append(
                            _AffineTerm(
                                feature=item.feature,
                                scale=item.scale,
                                offset=item.offset,
                                wrap="int",
                                force_float=item.force_float,
                                is_compound=item.is_compound,
                                extra_mag=item.extra_mag,
                                max_abs_scale=item.max_abs_scale,
                                eval_fn=lambda v, f=fn: int(f(v)),
                            )
                        )
                    else:
                        self.ensure_axis(item.feature).has_float = True
                        out.append(
                            _AffineTerm(
                                feature=item.feature,
                                scale=item.scale,
                                offset=item.offset,
                                wrap="none",
                                force_float=True,
                                is_compound=item.is_compound,
                                extra_mag=item.extra_mag,
                                max_abs_scale=item.max_abs_scale,
                                eval_fn=lambda v, f=fn: float(f(v)),
                            )
                        )
                elif isinstance(item, _ConstSym) and type(item.value) in (int, float) and _is_finite_num(item.value):
                    res_c = abs(item.value) if fn_id == "abs" else (int(item.value) if fn_id == "int" else float(item.value))
                    out.append(_ConstSym(res_c) if _is_finite_num(res_c) else _OpaqueSym(_unparse(expr)))
                else:
                    out.append(_OpaqueSym(_unparse(expr)))
            return _dedupe_syms(out)

        if isinstance(expr.func, ast.Name) and expr.func.id == "bool" and len(expr.args) == 1 and not expr.keywords:
            ok = self._harvest_condition(expr.args[0], env, call_stack)
            return (_BoolCondSym() if ok else _OpaqueSym(_unparse(expr)),)

        if isinstance(expr.func, ast.Name) and expr.func.id in self.functions:
            helper_name = expr.func.id
            if helper_name in call_stack:
                return (_OpaqueSym(f"recursive helper call {helper_name}"),)
            if any(isinstance(a, ast.Starred) for a in expr.args) or any(kw.arg is None for kw in expr.keywords):
                return (_OpaqueSym(f"starred call {_unparse(expr)}"),)
            helper_fn = self.functions[helper_name]
            for dec in helper_fn.decorator_list:
                self.record_unharvested(f"decorator @{_unparse(dec)} on {helper_name}")
            if helper_fn.args.vararg or helper_fn.args.kwarg:
                return (_OpaqueSym(f"variadic helper {helper_name}"),)
            p_names, p_defaults, p_ann = _param_names_and_defaults(helper_fn)
            if len(expr.args) > len(p_names):
                return (_OpaqueSym(f"arity mismatch in {_unparse(expr)}"),)
            h_env: dict[str, tuple[_SymVal, ...]] = {}
            for idx_a, arg_node in enumerate(expr.args):
                h_env[p_names[idx_a]] = self._eval_expr(arg_node, env, call_stack)
            for kw in expr.keywords:
                if kw.arg not in p_names or kw.arg in h_env:
                    return (_OpaqueSym(f"invalid keyword in {_unparse(expr)}"),)
                h_env[kw.arg] = self._eval_expr(kw.value, env, call_stack)
            for p_name in p_names:
                if p_name not in h_env:
                    if p_name not in p_defaults:
                        return (_OpaqueSym(f"missing argument {p_name} in {_unparse(expr)}"),)
                    h_env[p_name] = self._eval_expr(p_defaults[p_name], {}, call_stack)
                for bound in h_env[p_name]:
                    if isinstance(bound, _AffineTerm) and bound.is_identity:
                        self.apply_annotation_hint(self.ensure_axis(bound.feature), p_ann.get(p_name))

            self.called_helpers.add(helper_name)
            _, h_returns = self._walk_block(helper_fn.body, h_env, call_stack | {helper_name})
            return _dedupe_syms(h_returns) or (_ConstSym(None),)

        return (_OpaqueSym(f"external call {_unparse(expr)}"),)

    def _harvest_condition(
        self,
        test: ast.AST,
        env: dict[str, tuple[_SymVal, ...]],
        call_stack: frozenset[str],
    ) -> bool:
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._harvest_condition(test.operand, env, call_stack)
        if isinstance(test, ast.BoolOp):
            results = [self._harvest_condition(v, env, call_stack) for v in test.values]
            return all(results)
        if isinstance(test, ast.Compare):
            return self._harvest_compare(test, env, call_stack)
        if isinstance(test, ast.IfExp):
            c1 = self._harvest_condition(test.test, env, call_stack)
            c2 = self._harvest_condition(test.body, dict(env), call_stack)
            c3 = self._harvest_condition(test.orelse, dict(env), call_stack)
            return c1 and c2 and c3

        vals = self._eval_expr(test, env, call_stack)
        ok_all = True
        for val in vals:
            if isinstance(val, (_ConstSym, _BoolCondSym)):
                continue
            if isinstance(val, _AffineTerm):
                acc = self.ensure_axis(val.feature)
                if val.is_plain_or_str:
                    acc.truthiness_seen = True
                    acc.truthiness_str_ops.add(val.str_ops)
                    if any(op in ("strip", "lstrip", "rstrip") for op in val.str_ops):
                        acc.string_probes.add(" ")
                else:
                    ok_r, roots = _solve_affine_thresholds(val, 0)
                    if not ok_r:
                        ok_all = False
                        self.record_unharvested(_unparse(test))
                    else:
                        acc.add_numeric(roots)
                continue
            ok_all = False
            self.record_unharvested(_unparse(test))
        return ok_all

    def _harvest_compare(
        self,
        node: ast.Compare,
        env: dict[str, tuple[_SymVal, ...]],
        call_stack: frozenset[str],
    ) -> bool:
        operands = [node.left, *node.comparators]
        prev_vals = self._eval_expr(operands[0], env, call_stack)
        all_ok = True
        for idx, (op, rhs_node) in enumerate(zip(node.ops, operands[1:])):
            lhs_node = operands[idx]
            rhs_vals = self._eval_expr(rhs_node, env, call_stack)
            pair_desc = f"{_unparse(lhs_node)} {self._op_str(op)} {_unparse(rhs_node)}"
            pair_ok = True
            for lv in prev_vals:
                for rv in rhs_vals:
                    if not self._harvest_pair(lv, op, rv):
                        pair_ok = False
            if not pair_ok:
                all_ok = False
                self.record_unharvested(pair_desc)
            prev_vals = rhs_vals
        return all_ok

    def _harvest_pair(self, lv: _SymVal, op: ast.cmpop, rv: _SymVal) -> bool:
        if isinstance(lv, _OpaqueSym) or isinstance(rv, _OpaqueSym):
            return False
        if isinstance(lv, _ConstSym) and isinstance(rv, _ConstSym):
            return True

        if isinstance(op, (ast.In, ast.NotIn)):
            if isinstance(rv, _ContainerSym):
                if isinstance(lv, _ConstSym) and type(lv.value) is str and lv.value.strip():
                    acc_in = self.ensure_axis(lv.value)
                    if self.input_mode == "dict":
                        acc_in.optional_key_seen = True
                    return True
                return False
            if isinstance(rv, _ConstSym) and isinstance(rv.value, tuple):
                return all(self._harvest_pair(lv, ast.Eq(), _ConstSym(elem)) for elem in rv.value)
            return False

        if isinstance(lv, _ConstSym) and isinstance(rv, _AffineTerm):
            return self._harvest_pair(rv, self._flip_cmp(op), lv)

        if isinstance(lv, _AffineTerm) and isinstance(rv, _AffineTerm):
            if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                self.ensure_axis(lv.feature).hint_kind = "numeric"
                self.ensure_axis(rv.feature).hint_kind = "numeric"
            diff = _combine_affine_terms(lv, rv, subtract=True)
            if isinstance(diff, _ConstSym):
                return True
            if isinstance(diff, _AffineTerm):
                return self._harvest_pair(diff, op, _ConstSym(0))
            return False

        if isinstance(lv, _AffineTerm) and isinstance(rv, _ConstSym):
            c_val = rv.value
            acc = self.ensure_axis(lv.feature)
            if type(c_val) is bool:
                if not lv.is_identity or isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                    return False
                if isinstance(op, (ast.Is, ast.IsNot)):
                    acc.is_bool_identity_seen = True
                acc.boolean_seen = True
                return True
            if type(c_val) in (int, float) and _is_finite_num(c_val):
                if isinstance(op, (ast.Is, ast.IsNot)):
                    return False
                ok_r, roots = _solve_affine_thresholds(lv, c_val)
                if not ok_r:
                    return False
                acc.add_numeric(roots)
                return True
            if type(c_val) is str:
                if not lv.is_plain_or_str or not isinstance(op, (ast.Eq, ast.NotEq)):
                    return False
                acc.string_views.add(lv.str_ops)
                acc.add_string(c_val)
                if any(m in ("lower", "upper") for m in lv.str_ops):
                    for variant in (c_val.lower(), c_val.upper(), _flip_first_cased(c_val)):
                        acc.string_probes.add(variant)
                if any(m in ("strip", "lstrip", "rstrip") for m in lv.str_ops):
                    acc.string_probes.add(f" {c_val}")
                    acc.string_probes.add(f"{c_val} ")
                return True
            return False

        return False

    @staticmethod
    def _flip_cmp(op: ast.cmpop) -> ast.cmpop:
        if isinstance(op, ast.Lt):
            return ast.Gt()
        if isinstance(op, ast.LtE):
            return ast.GtE()
        if isinstance(op, ast.Gt):
            return ast.Lt()
        if isinstance(op, ast.GtE):
            return ast.LtE()
        return op

    @staticmethod
    def _op_str(op: ast.cmpop) -> str:
        table = {
            ast.Eq: "==",
            ast.NotEq: "!=",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
            ast.Is: "is",
            ast.IsNot: "is not",
            ast.In: "in",
            ast.NotIn: "not in",
        }
        return table.get(type(op), "?")


def _sym_key_tuple(items: Sequence[_SymVal]) -> tuple[tuple[Any, ...], ...]:
    return tuple(_sym_key(item) for item in items)


def _compile_instrumented_module(
    tree: ast.Module,
    filename: str,
) -> tuple[dict[str, Any], str, dict[int, tuple[str, int]], set[int]]:
    mod_copy = copy.deepcopy(tree)
    branch_sites: dict[int, tuple[str, int]] = {}
    entered_branches: set[int] = set()
    next_id = 0
    rec_fn_name = "__policy_xray_rec__"

    def _record_stmt(bid: int, ref_stmt: ast.stmt) -> ast.stmt:
        node = ast.Expr(
            value=ast.Call(
                func=ast.Name(id=rec_fn_name, ctx=ast.Load()),
                args=[ast.Constant(value=bid)],
                keywords=[],
            )
        )
        return ast.copy_location(node, ref_stmt)

    def _rewrite_stmts(stmts: list[ast.stmt], fn_label: str) -> list[ast.stmt]:
        nonlocal next_id
        out: list[ast.stmt] = []
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                new_body = _rewrite_stmts(stmt.body, fn_label)
                if stmt.body:
                    bid = next_id
                    next_id += 1
                    branch_sites[bid] = (fn_label, stmt.body[0].lineno)
                    new_body = [_record_stmt(bid, stmt.body[0]), *new_body]
                if stmt.orelse:
                    if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
                        new_else = _rewrite_stmts(stmt.orelse, fn_label)
                    else:
                        new_else = _rewrite_stmts(stmt.orelse, fn_label)
                        bid = next_id
                        next_id += 1
                        branch_sites[bid] = (fn_label, stmt.orelse[0].lineno)
                        new_else = [_record_stmt(bid, stmt.orelse[0]), *new_else]
                else:
                    new_else = []
                stmt.body = new_body
                stmt.orelse = new_else
                out.append(stmt)
                continue

            if _AST_MATCH and isinstance(stmt, _AST_MATCH):
                for case in stmt.cases:
                    new_case_body = _rewrite_stmts(case.body, fn_label)
                    if case.body:
                        bid = next_id
                        next_id += 1
                        branch_sites[bid] = (fn_label, case.body[0].lineno)
                        new_case_body = [_record_stmt(bid, case.body[0]), *new_case_body]
                    case.body = new_case_body
                out.append(stmt)
                continue

            for fld_name, fld_val in ast.iter_fields(stmt):
                if isinstance(fld_val, list) and fld_val and all(isinstance(x, ast.stmt) for x in fld_val):
                    setattr(stmt, fld_name, _rewrite_stmts(fld_val, fn_label))
                elif fld_name == "handlers" and isinstance(fld_val, list):
                    for handler in fld_val:
                        if isinstance(handler, ast.ExceptHandler):
                            handler.body = _rewrite_stmts(handler.body, fn_label)
            out.append(stmt)
        return out

    def _wrap_expr_record(bid: int, ref_expr: ast.expr) -> ast.expr:
        rec_call = ast.Call(
            func=ast.Name(id=rec_fn_name, ctx=ast.Load()),
            args=[ast.Constant(value=bid)],
            keywords=[],
        )
        tup = ast.Tuple(elts=[rec_call, ref_expr], ctx=ast.Load())
        indexed = ast.Subscript(
            value=tup,
            slice=ast.Constant(value=1),
            ctx=ast.Load(),
        )
        return ast.copy_location(indexed, ref_expr)

    class _IfExpInstrumenter(ast.NodeTransformer):
        def __init__(self, fn_label: str) -> None:
            self.fn_label = fn_label

        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            return node

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
            return node

        def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
            return node

        def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
            nonlocal next_id
            self.generic_visit(node)
            bid_b = next_id
            next_id += 1
            branch_sites[bid_b] = (self.fn_label, getattr(node.body, "lineno", node.lineno))
            bid_e = next_id
            next_id += 1
            branch_sites[bid_e] = (self.fn_label, getattr(node.orelse, "lineno", node.lineno))
            node.body = _wrap_expr_record(bid_b, node.body)
            node.orelse = _wrap_expr_record(bid_e, node.orelse)
            return node

    for top_stmt in mod_copy.body:
        if isinstance(top_stmt, ast.FunctionDef):
            ifexp_rewriter = _IfExpInstrumenter(top_stmt.name)
            rewritten_body = [ifexp_rewriter.visit(st) for st in top_stmt.body]
            top_stmt.body = _rewrite_stmts(rewritten_body, top_stmt.name)

    ast.fix_missing_locations(mod_copy)
    code_obj = compile(mod_copy, filename, "exec", optimize=0)
    ns: dict[str, Any] = {
        "__name__": "__policy_xray_target__",
        "__file__": filename,
        rec_fn_name: entered_branches.add,
    }
    exec(code_obj, ns)
    return ns, rec_fn_name, branch_sites, entered_branches


def _parse_monotone_arg(raw_items: Sequence[str]) -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for chunk in raw_items:
        for item in chunk.split(","):
            tok = item.strip()
            if not tok:
                continue
            if ":" not in tok:
                raise PolicyXRayUsageError(f"invalid --monotone item {tok!r}; expected feature:asc or feature:desc")
            feat, raw_dir = (p.strip() for p in tok.split(":", 1))
            if not feat:
                raise PolicyXRayUsageError(f"empty feature name in --monotone {tok!r}")
            dir_low = raw_dir.lower()
            if dir_low in ("asc", "non_decreasing", "increasing"):
                norm_dir = "asc"
            elif dir_low in ("desc", "non_increasing", "decreasing"):
                norm_dir = "desc"
            else:
                raise PolicyXRayUsageError(f"invalid direction {raw_dir!r} for {feat!r}; use asc or desc")
            if feat in seen:
                raise PolicyXRayUsageError(f"duplicate feature {feat!r} in --monotone")
            seen.add(feat)
            specs.append((feat, norm_dir))
    return specs


def _parse_action_order(raw: str) -> list[str]:
    if not raw.strip():
        return []
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if len(set(items)) != len(items):
        raise PolicyXRayUsageError("--action-order must not contain duplicate actions")
    return items


def _is_valid_scalar_action(val: Any) -> bool:
    if val is None:
        return False
    if type(val) in (str, bool, int):
        return True
    if type(val) is float:
        return math.isfinite(val)
    return False


def _invoke_policy(
    fn: Callable[..., Any],
    fn_node: ast.FunctionDef,
    input_mode: str,
    cell: dict[str, Any],
) -> Any:
    if input_mode == "dict":
        return fn(dict(cell))
    pos_only = [cell[a.arg] for a in fn_node.args.posonlyargs]
    reg_args = [cell[a.arg] for a in fn_node.args.args]
    kw_only = {a.arg: cell[a.arg] for a in fn_node.args.kwonlyargs}
    return fn(*pos_only, *reg_args, **kw_only)


def analyze_xray(
    source: str,
    *,
    filename: str,
    fn_name: str = "",
    action_order: Sequence[str] = (),
    monotone_specs: Sequence[tuple[str, str]] = (),
    max_cells: int = 25_000,
    allow_dead_branches: bool = False,
    allow_unharvested: bool = False,
    synthetic: bool = False,
) -> dict[str, Any]:
    if isinstance(max_cells, bool) or not isinstance(max_cells, int) or max_cells < 1:
        raise PolicyXRayUsageError("--max-cells must be an integer >= 1")
    if monotone_specs and not action_order:
        raise PolicyXRayUsageError("--action-order is required when --monotone is specified")

    try:
        tree = ast.parse(source, filename=filename)
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise PolicyXRayUsageError(f"Python syntax error in {filename}: {exc}") from exc

    functions = {
        stmt.name: stmt
        for stmt in tree.body
        if isinstance(stmt, ast.FunctionDef)
    }
    if not functions:
        raise PolicyXRayUsageError(f"no top-level synchronous def functions found in {filename}")

    chosen_fn = fn_name.strip()
    if chosen_fn:
        if chosen_fn not in functions:
            raise PolicyXRayUsageError(f"function {chosen_fn!r} not found in {filename}")
    else:
        public_fns = [name for name in functions if not name.startswith("_")]
        pool = public_fns if len(public_fns) == 1 else (list(functions) if len(functions) == 1 else [])
        if len(pool) != 1:
            raise PolicyXRayUsageError(
                f"multiple functions in {filename} ({', '.join(functions)}); specify --fn <name>"
            )
        chosen_fn = pool[0]

    target_node = functions[chosen_fn]
    static_consts, safe_module_names = _collect_module_constants(tree)

    try:
        ns, _, branch_sites, entered_branches = _compile_instrumented_module(tree, filename)
    except (Exception, SystemExit, GeneratorExit) as exc:
        raise PolicyXRayUsageError(f"failed loading {filename}: {type(exc).__name__}: {exc}") from exc

    live_fn = ns.get(chosen_fn)
    if not callable(live_fn):
        raise PolicyXRayUsageError(f"{chosen_fn!r} is not callable after loading {filename}")

    constants: dict[str, Any] = dict(static_consts)
    pre_eval_snapshots: dict[str, Any] = {}
    for k_name in safe_module_names:
        if k_name in ns and _is_runtime_literal(ns[k_name]):
            constants[k_name] = _normalize_runtime_literal(ns[k_name])
            pre_eval_snapshots[k_name] = copy.deepcopy(ns[k_name])
        else:
            constants.pop(k_name, None)

    input_mode = "dict" if _detect_container_param(target_node, functions) else "params"

    harvester = _ASTHarvester(functions, constants, input_mode)
    try:
        harvester.harvest_entry(target_node)
    except RecursionError as exc:
        raise PolicyXRayUsageError(f"AST recursion depth exceeded in {filename}: {exc}") from exc

    axes = [_build_axis(harvester.axes[name]) for name in harvester.axis_order]
    axis_by_name = {ax.name: (idx, ax) for idx, ax in enumerate(axes)}

    for feat, _ in monotone_specs:
        if feat not in axis_by_name:
            raise PolicyXRayUsageError(f"--monotone feature {feat!r} not found in harvested inputs")
        _, m_ax = axis_by_name[feat]
        if m_ax.kind == "categorical":
            raise PolicyXRayUsageError(f"--monotone cannot be applied to categorical string feature {feat!r}")

    total_cells = 1
    for ax in axes:
        total_cells *= len(ax.values)
        if total_cells > max_cells:
            raise PolicyXRayUsageError(
                f"finite cell count exceeds --max-cells ({max_cells}); narrow thresholds or raise --max-cells"
            )

    instrumented_set = frozenset({chosen_fn, *harvester.called_helpers})
    entered_branches.clear()

    action_rank = {act: idx for idx, act in enumerate(action_order)}
    axis_names = [ax.name for ax in axes]
    index_ranges = [range(len(ax.values)) for ax in axes]

    outcomes: dict[tuple[int, ...], Any] = {}
    cells_by_coord: dict[tuple[int, ...], dict[str, Any]] = {}
    totality_errors: list[dict[str, Any]] = []
    observed_actions: list[str] = []
    observed_seen: set[str] = set()

    for coord in itertools.product(*index_ranges):
        cell = {
            axis_names[i]: axes[i].values[coord[i]]
            for i in range(len(axes))
            if axes[i].values[coord[i]] is not _MISSING_KEY
        }
        cells_by_coord[coord] = cell
        try:
            res = _invoke_policy(live_fn, target_node, input_mode, cell)
        except (Exception, SystemExit, GeneratorExit) as exc:
            totality_errors.append({"cell": cell, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if not _is_valid_scalar_action(res):
            totality_errors.append({"cell": cell, "action": repr(res), "error": "non-scalar or None return value"})
            continue
        act_str = str(res) if action_order and type(res) is not str and str(res) in action_rank else res
        if action_order and act_str not in action_rank:
            totality_errors.append(
                {
                    "cell": cell,
                    "action": res,
                    "error": f"returned action {res!r} not in --action-order {list(action_order)!r}",
                }
            )
            continue
        outcomes[coord] = act_str
        disp = str(act_str)
        if disp not in observed_seen:
            observed_seen.add(disp)
            observed_actions.append(disp)

    for k_name, snap_val in sorted(pre_eval_snapshots.items()):
        if k_name not in ns or ns[k_name] != snap_val:
            harvester.record_unharvested(f"module global {k_name!r} mutated during policy evaluation")

    dead_branch_lines = sorted(
        {
            line
            for bid, (fn_label, line) in branch_sites.items()
            if fn_label in instrumented_set and bid not in entered_branches
        }
    )

    cliffs: list[dict[str, Any]] = []
    for feat, direction in monotone_specs:
        ax_idx, ax = axis_by_name[feat]
        if len(ax.values) < 2:
            continue
        other_ranges = [
            range(len(ax.values) - 1) if i == ax_idx else range(len(axes[i].values))
            for i in range(len(axes))
        ]
        for base_coord in itertools.product(*other_ranges):
            next_list = list(base_coord)
            next_list[ax_idx] += 1
            next_coord = tuple(next_list)
            if (
                ax.values[base_coord[ax_idx]] is _MISSING_KEY
                or ax.values[next_coord[ax_idx]] is _MISSING_KEY
            ):
                continue
            if base_coord not in outcomes or next_coord not in outcomes:
                continue
            act_a = outcomes[base_coord]
            act_b = outcomes[next_coord]
            rank_a = action_rank[act_a]
            rank_b = action_rank[act_b]
            violated = (rank_b < rank_a) if direction == "asc" else (rank_b > rank_a)
            if violated:
                cliffs.append(
                    {
                        "feature": feat,
                        "direction": direction,
                        "cell_a": cells_by_coord[base_coord],
                        "cell_b": cells_by_coord[next_coord],
                        "action_a": act_a,
                        "action_b": act_b,
                    }
                )

    defects: list[str] = []
    if totality_errors:
        defects.append(f"totality_failures:{len(totality_errors)}")
    if cliffs:
        defects.append(f"non_monotone_cliffs:{len(cliffs)}")
    if dead_branch_lines and not allow_dead_branches:
        defects.append(f"dead_branches:{len(dead_branch_lines)}")
    if harvester.unharvested and not allow_unharvested:
        defects.append(f"unharvested_conditions:{len(harvester.unharvested)}")

    return {
        "mode": "xray",
        "passed": len(defects) == 0,
        "function": chosen_fn,
        "input_mode": input_mode,
        "cell_count": total_cells,
        "axes": [
            {
                "name": ax.name,
                "kind": ax.kind,
                "thresholds": list(ax.raw_thresholds),
                "representatives": [_MISSING_KEY_REPR if v is _MISSING_KEY else v for v in ax.values],
            }
            for ax in axes
        ],
        "action_order": list(action_order),
        "observed_actions": observed_actions,
        "totality_errors": totality_errors,
        "non_monotone_cliffs": cliffs,
        "dead_branch_lines": dead_branch_lines,
        "unharvested_conditions": list(harvester.unharvested),
        "defects": defects,
        "synthetic": synthetic,
    }


def _parse_stage_specs(raw_specs: Sequence[str]) -> list[tuple[str, tuple[str, ...]]]:
    parsed: list[tuple[str, tuple[str, ...]]] = []
    seen_stages: set[str] = set()
    for item in raw_specs:
        tok = item.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise PolicyXRayUsageError(f"invalid --stages entry {tok!r}; expected stage_name:field1,field2")
        stage_name, fields_raw = (p.strip() for p in tok.split(":", 1))
        if not stage_name:
            raise PolicyXRayUsageError(f"empty stage name in --stages entry {tok!r}")
        if stage_name in seen_stages:
            raise PolicyXRayUsageError(f"duplicate stage name {stage_name!r} in --stages")
        fields = tuple(dict.fromkeys(f.strip() for f in fields_raw.split(",") if f.strip()))
        if not fields:
            raise PolicyXRayUsageError(f"stage {stage_name!r} must declare at least one field")
        seen_stages.add(stage_name)
        parsed.append((stage_name, fields))
    if not parsed:
        raise PolicyXRayUsageError("at least one stage specification is required in --stages")
    return parsed


def _extract_stage_states(
    records: Sequence[Mapping[str, Any]],
    stage_specs: Sequence[tuple[str, tuple[str, ...]]],
    label_field: str,
) -> tuple[list[tuple[str, tuple[str, ...]]], list[dict[str, dict[str, Any]]], list[str]]:
    if not records:
        raise PolicyXRayUsageError("JSONL input contains 0 records")

    using_inferred_stage_states = not bool(stage_specs)
    inferred_specs = list(stage_specs)
    if using_inferred_stage_states:
        first_rec = records[0]
        if not isinstance(first_rec, Mapping):
            raise PolicyXRayUsageError("record 1 must be a JSON object")
        first_ss = first_rec.get("stage_states")
        if not isinstance(first_ss, Mapping) or not first_ss:
            raise PolicyXRayUsageError("supply --stages stage1:f1,f2 ... (or provide stage_states in records)")
        stage_names: list[str] = []
        for s_name, s_map in first_ss.items():
            if not isinstance(s_name, str) or not s_name.strip() or not isinstance(s_map, Mapping):
                raise PolicyXRayUsageError("invalid stage_states mapping in record 1")
            stage_names.append(s_name)
        expected_stage_set = set(stage_names)
        union_by_stage: dict[str, set[str]] = {s_name: set() for s_name in stage_names}
        for idx, rec in enumerate(records, start=1):
            if not isinstance(rec, Mapping):
                raise PolicyXRayUsageError(f"record {idx} must be a JSON object")
            ss = rec.get("stage_states")
            if not isinstance(ss, Mapping) or not ss:
                raise PolicyXRayUsageError(f"record {idx} is missing non-empty stage_states mapping")
            if set(ss.keys()) != expected_stage_set:
                raise PolicyXRayUsageError(
                    f"record {idx} stage_states keys {sorted(map(str, ss.keys()))} do not match {sorted(expected_stage_set)}"
                )
            if list(ss.keys()) != stage_names:
                raise PolicyXRayUsageError(f"record {idx} stage_states stage order differs from record 1")
            for s_name in stage_names:
                s_map = ss.get(s_name)
                if not isinstance(s_map, Mapping):
                    raise PolicyXRayUsageError(f"record {idx} stage_states[{s_name!r}] must be an object")
                union_by_stage[s_name].update(str(k) for k in s_map.keys())
        for s_name in stage_names:
            inferred_specs.append((s_name, tuple(sorted(union_by_stage[s_name]))))

    labels: list[str] = []
    per_row_stages: list[dict[str, dict[str, Any]]] = []
    field_presence: Counter[tuple[str, str]] = Counter()

    for idx, rec in enumerate(records, start=1):
        if not isinstance(rec, Mapping):
            raise PolicyXRayUsageError(f"record {idx} must be a JSON object")
        if label_field not in rec or rec[label_field] is None:
            raise PolicyXRayUsageError(f"record {idx} is missing non-null label field {label_field!r}")
        labels.append(_canonical_json(rec[label_field]))

        nested = rec.get("stage_states") if isinstance(rec.get("stage_states"), Mapping) else None
        row_map: dict[str, dict[str, Any]] = {}
        for s_name, s_fields in inferred_specs:
            has_nested_stage = nested is not None and s_name in nested
            if has_nested_stage and not isinstance(nested[s_name], Mapping):
                raise PolicyXRayUsageError(f"record {idx} stage_states[{s_name!r}] must be an object")
            s_src = nested[s_name] if has_nested_stage else None
            extracted: dict[str, Any] = {}
            for fld in s_fields:
                if fld == label_field:
                    raise PolicyXRayUsageError(
                        f"stage {s_name!r} includes target label {label_field!r}, leaking the outcome"
                    )
                if s_src is not None:
                    if fld in s_src:
                        extracted[fld] = s_src[fld]
                        field_presence[(s_name, fld)] += 1
                elif not using_inferred_stage_states and fld in rec:
                    extracted[fld] = rec[fld]
                    field_presence[(s_name, fld)] += 1
            row_map[s_name] = extracted
        per_row_stages.append(row_map)

    if not using_inferred_stage_states:
        for s_name, s_fields in inferred_specs:
            for fld in s_fields:
                if field_presence[(s_name, fld)] == 0:
                    raise PolicyXRayUsageError(
                        f"declared field {fld!r} in stage {s_name!r} was not found in any record"
                    )

    return inferred_specs, per_row_stages, labels


def _plurality_ceiling(bucket_keys: Sequence[str], labels: Sequence[str]) -> tuple[int, int, int, float]:
    by_bucket: dict[str, Counter[str]] = {}
    for b_key, lbl in zip(bucket_keys, labels):
        by_bucket.setdefault(b_key, Counter())[lbl] += 1
    distinct_buckets = len(by_bucket)
    singleton_buckets = sum(1 for counts in by_bucket.values() if sum(counts.values()) == 1)
    wins = sum(max(counts.values()) for counts in by_bucket.values())
    return distinct_buckets, singleton_buckets, wins, wins / len(labels)


def _strip_raw_prefix(field_name: str) -> str:
    if field_name.startswith("raw::"):
        return field_name[5:]
    return field_name


def analyze_ceiling(
    records: Sequence[Mapping[str, Any]],
    *,
    stage_specs: Sequence[tuple[str, tuple[str, ...]]] = (),
    label_field: str = "outcome",
    max_singleton_share: float = 0.85,
    drop_quarantined: bool = False,
    max_stage_drop: Optional[float] = None,
    synthetic: bool = False,
) -> dict[str, Any]:
    if not label_field.strip():
        raise PolicyXRayUsageError("--label must be a non-empty field name")
    if (
        isinstance(max_singleton_share, bool)
        or not isinstance(max_singleton_share, (int, float))
        or not (0.0 <= float(max_singleton_share) <= 1.0)
    ):
        raise PolicyXRayUsageError("--max-singleton-share must be between 0.0 and 1.0")
    if max_stage_drop is not None:
        if (
            isinstance(max_stage_drop, bool)
            or not isinstance(max_stage_drop, (int, float))
            or not math.isfinite(float(max_stage_drop))
            or float(max_stage_drop) < 0.0
        ):
            raise PolicyXRayUsageError("--max-stage-drop must be a finite float >= 0.0")

    resolved_specs, row_stages, labels = _extract_stage_states(records, stage_specs, label_field)
    total_rows = len(records)

    quarantined_pairs: set[tuple[str, str]] = set()
    quarantined_details: list[dict[str, Any]] = []
    quarantined_names: list[str] = []

    if total_rows >= 2:
        for s_name, s_fields in resolved_specs:
            for fld in s_fields:
                is_id_name = _is_ceiling_id_field(_strip_raw_prefix(fld))
                if total_rows < 8 and not is_id_name and total_rows < 4:
                    continue
                vals = [row_stages[i][s_name].get(fld) for i in range(total_rows) if fld in row_stages[i][s_name]]
                if vals and all(type(v) is bool for v in vals):
                    continue
                f_keys = [
                    _canonical_json([fld in row_stages[i][s_name], row_stages[i][s_name].get(fld)])
                    for i in range(total_rows)
                ]
                f_counts = Counter(f_keys)
                singleton_rows = sum(1 for cnt in f_counts.values() if cnt == 1)
                if total_rows < 8 and not is_id_name and singleton_rows < total_rows:
                    continue
                share = singleton_rows / total_rows
                if share > float(max_singleton_share) + 1e-12:
                    quarantined_pairs.add((s_name, fld))
                    quarantined_details.append(
                        {
                            "stage": s_name,
                            "field": fld,
                            "reason": "high_cardinality_memorization",
                            "singleton_buckets": singleton_rows,
                            "total_rows": total_rows,
                            "singleton_share": round(share, 6),
                        }
                    )
                    if fld not in quarantined_names:
                        quarantined_names.append(fld)

    stage_reports: list[dict[str, Any]] = []
    stage_clean_keys: list[list[str]] = []
    best_prior_ceiling = 0.0
    max_observed_drop = 0.0

    for idx, (s_name, s_fields) in enumerate(resolved_specs):
        active_fields = [f for f in s_fields if (s_name, f) not in quarantined_pairs]
        clean_keys = [
            _canonical_json({f: row_stages[r_i][s_name][f] for f in active_fields if f in row_stages[r_i][s_name]})
            for r_i in range(total_rows)
        ]
        stage_clean_keys.append(clean_keys)
        n_buckets, n_singletons, wins, ceiling = _plurality_ceiling(clean_keys, labels)

        raw_keys = [
            _canonical_json({f: row_stages[r_i][s_name][f] for f in s_fields if f in row_stages[r_i][s_name]})
            for r_i in range(total_rows)
        ]
        _, raw_singletons, _, raw_ceiling = _plurality_ceiling(raw_keys, labels)

        prev_ceiling = stage_reports[-1]["ceiling_accuracy"] if idx > 0 else ceiling
        drop_from_prev = max(0.0, prev_ceiling - ceiling)
        drop_from_peak = max(0.0, best_prior_ceiling - ceiling) if idx > 0 else 0.0
        best_prior_ceiling = max(best_prior_ceiling, ceiling)
        max_observed_drop = max(max_observed_drop, drop_from_peak)

        stage_reports.append(
            {
                "stage": s_name,
                "declared_fields": list(s_fields),
                "active_fields": active_fields,
                "quarantined_fields": [f for f in s_fields if (s_name, f) in quarantined_pairs],
                "distinct_buckets": n_buckets,
                "singleton_buckets": n_singletons,
                "attainable_wins": wins,
                "total_rows": total_rows,
                "ceiling_accuracy": round(ceiling, 6),
                "raw_memorized_ceiling": round(raw_ceiling, 6),
                "raw_singleton_buckets": raw_singletons,
                "drop_from_previous": round(drop_from_prev, 6),
                "drop_from_upstream_peak": round(drop_from_peak, 6),
            }
        )

    rescues: list[dict[str, Any]] = []
    for dst_idx in range(1, len(resolved_specs)):
        dst_stage, dst_fields = resolved_specs[dst_idx]
        dst_active = [f for f in dst_fields if (dst_stage, f) not in quarantined_pairs]
        dst_base_names = {_strip_raw_prefix(f): f for f in dst_active}
        dst_ceiling = stage_reports[dst_idx]["ceiling_accuracy"]
        dst_keys = stage_clean_keys[dst_idx]

        seen_field_vectors: set[tuple[str, bool, tuple[str, ...]]] = set()
        for src_idx in range(dst_idx):
            src_stage, src_fields = resolved_specs[src_idx]
            for src_fld in src_fields:
                if (src_stage, src_fld) in quarantined_pairs:
                    continue
                vec = tuple(
                    _canonical_json([src_fld in row_stages[r_i][src_stage], row_stages[r_i][src_stage].get(src_fld)])
                    for r_i in range(total_rows)
                )

                base_name = _strip_raw_prefix(src_fld)
                same_name_in_dst = src_fld in dst_active
                base_match_in_dst = base_name in dst_base_names

                is_collision = False
                if same_name_in_dst:
                    dst_vec = tuple(
                        _canonical_json(
                            [src_fld in row_stages[r_i][dst_stage], row_stages[r_i][dst_stage].get(src_fld)]
                        )
                        for r_i in range(total_rows)
                    )
                    if dst_vec == vec:
                        continue
                    is_collision = True
                elif base_match_in_dst:
                    collided_fld = dst_base_names[base_name]
                    dst_vec = tuple(
                        _canonical_json(
                            [collided_fld in row_stages[r_i][dst_stage], row_stages[r_i][dst_stage].get(collided_fld)]
                        )
                        for r_i in range(total_rows)
                    )
                    if dst_vec == vec:
                        continue
                    is_collision = True

                dedupe_key = (src_fld, is_collision, vec)
                if dedupe_key in seen_field_vectors:
                    continue
                seen_field_vectors.add(dedupe_key)
                aug_keys = [f"{dst_keys[r_i]}|{vec[r_i]}" for r_i in range(total_rows)]
                _, _, _, restored = _plurality_ceiling(aug_keys, labels)
                gain = restored - dst_ceiling
                if gain >= 0.05 - 1e-12:
                    rescue_tag = f"raw::{base_name}"
                    rescues.append(
                        {
                            "kind": "stage_feature_collision" if is_collision else "upstream_field_dropped",
                            "from_stage": src_stage,
                            "to_stage": dst_stage,
                            "field": src_fld,
                            "rescue_field": rescue_tag,
                            "downstream_ceiling": round(dst_ceiling, 6),
                            "restored_ceiling": round(restored, 6),
                            "ceiling_gain": round(gain, 6),
                        }
                    )

    rescues.sort(
        key=lambda item: (
            -item["ceiling_gain"],
            item["to_stage"],
            item["kind"],
            item["field"],
            item["from_stage"],
        )
    )

    defects: list[str] = []
    if quarantined_details and not drop_quarantined:
        defects.append(f"high_cardinality_memorization:{','.join(quarantined_names)}")
    if max_stage_drop is not None and max_observed_drop > float(max_stage_drop) + 1e-12:
        defects.append(
            f"stage_ceiling_drop:{max_observed_drop:.4f}>{float(max_stage_drop):.4f}"
        )

    bottleneck_stage = None
    if len(stage_reports) > 1:
        worst = max(stage_reports[1:], key=lambda r: r["drop_from_previous"])
        if worst["drop_from_previous"] > 1e-12:
            bottleneck_stage = worst["stage"]

    return {
        "mode": "ceiling",
        "passed": len(defects) == 0,
        "total_rows": total_rows,
        "label": label_field,
        "drop_quarantined": drop_quarantined,
        "quarantined_fields": quarantined_names,
        "quarantine_audit": quarantined_details,
        "stages": stage_reports,
        "bottleneck_stage": bottleneck_stage,
        "max_stage_drop_observed": round(max_observed_drop, 6),
        "field_rescues": rescues,
        "defects": defects,
        "synthetic": synthetic,
    }


def _render_xray_text(report: Mapping[str, Any]) -> str:
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        f"Policy X-Ray [{status}] fn={report['function']} ({report['input_mode']}, cells={report['cell_count']})"
    ]
    for ax in report["axes"]:
        lines.append(f"  axis {ax['name']} ({ax['kind']}): thresholds={ax['thresholds']} -> {len(ax['representatives'])} reps")
    if report["totality_errors"]:
        lines.append(f"  totality errors: {len(report['totality_errors'])}")
    if report["non_monotone_cliffs"]:
        lines.append(f"  non-monotone cliffs: {len(report['non_monotone_cliffs'])}")
        first = report["non_monotone_cliffs"][0]
        lines.append(
            f"    e.g. {first['feature']} ({first['direction']}): "
            f"{first['action_a']} -> {first['action_b']} between {first['cell_a']} and {first['cell_b']}"
        )
    if report["dead_branch_lines"]:
        lines.append(f"  dead branch lines: {report['dead_branch_lines']}")
    if report["unharvested_conditions"]:
        lines.append(f"  unharvested conditions: {report['unharvested_conditions']}")
    return "\n".join(lines)


def _render_ceiling_text(report: Mapping[str, Any]) -> str:
    status = "PASS" if report["passed"] else "FAIL"
    lines = [f"Pipeline Information Ceiling [{status}] rows={report['total_rows']} label={report['label']}"]
    if report["quarantined_fields"]:
        tag = "dropped" if report["drop_quarantined"] else "UNQUARANTINED -> exit 2"
        lines.append(f"  quarantined high-cardinality fields ({tag}): {report['quarantined_fields']}")
    for st in report["stages"]:
        lines.append(
            f"  stage {st['stage']}: ceiling={st['ceiling_accuracy'] * 100:.1f}% "
            f"({st['attainable_wins']}/{st['total_rows']}, buckets={st['distinct_buckets']}, "
            f"drop={st['drop_from_previous'] * 100:.1f}%)"
        )
    for rsc in report["field_rescues"]:
        lines.append(
            f"  {rsc['kind']}: restore {rsc['rescue_field']} ({rsc['from_stage']} -> {rsc['to_stage']}) "
            f"for +{rsc['ceiling_gain'] * 100:.1f}% ceiling ({rsc['restored_ceiling'] * 100:.1f}%)"
        )
    return "\n".join(lines)


def _load_jsonl_records(path_arg: str) -> list[dict[str, Any]]:
    try:
        if path_arg == "-":
            raw_lines = sys.stdin.read().splitlines()
        else:
            p = Path(path_arg)
            if not p.is_file():
                raise PolicyXRayUsageError(f"JSONL file not found: {path_arg}")
            raw_lines = p.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise PolicyXRayUsageError(f"unable to read JSONL input {path_arg}: {exc}") from exc

    records: list[dict[str, Any]] = []
    for line_no, raw in enumerate(raw_lines, start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(
                stripped,
                parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-finite JSON constant {c}")),
            )
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            raise PolicyXRayUsageError(f"invalid JSON on line {line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise PolicyXRayUsageError(f"line {line_no} must be a JSON object")
        records.append(obj)
    if not records:
        raise PolicyXRayUsageError("JSONL input contains 0 records")
    return records


def _cmd_xray(args: argparse.Namespace) -> int:
    sources_chosen = sum([args.file is not None, bool(args.demo), bool(args.demo_clean)])
    if sources_chosen != 1:
        raise PolicyXRayUsageError("supply exactly one of <file.py>, --demo, or --demo-clean")

    if args.demo or args.demo_clean:
        source = DEMO_XRAY_DEFECTIVE if args.demo else DEMO_XRAY_CLEAN
        filename = "<demo_defective.py>" if args.demo else "<demo_clean.py>"
        actions = _parse_action_order(args.action_order) if args.action_order else list(DEMO_XRAY_ACTIONS)
        monotone = _parse_monotone_arg(args.monotone) if args.monotone else list(DEMO_XRAY_MONOTONE)
        fn_name = args.fn or "decide_admission"
        synthetic = True
    else:
        try:
            if args.file == "-":
                source = sys.stdin.read()
                filename = "<stdin>"
            else:
                fpath = Path(args.file)
                if not fpath.is_file():
                    raise PolicyXRayUsageError(f"Python file not found: {args.file}")
                source = fpath.read_text(encoding="utf-8")
                filename = str(fpath)
        except (OSError, UnicodeDecodeError) as exc:
            raise PolicyXRayUsageError(f"unable to read Python file {args.file}: {exc}") from exc
        actions = _parse_action_order(args.action_order)
        monotone = _parse_monotone_arg(args.monotone)
        fn_name = args.fn
        synthetic = False

    report = analyze_xray(
        source,
        filename=filename,
        fn_name=fn_name,
        action_order=actions,
        monotone_specs=monotone,
        max_cells=args.max_cells,
        allow_dead_branches=args.allow_dead_branches,
        allow_unharvested=args.allow_unharvested,
        synthetic=synthetic,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_render_xray_text(report))
    return 0 if report["passed"] else 2


def _cmd_ceiling(args: argparse.Namespace) -> int:
    sources_chosen = sum([args.records is not None, bool(args.demo), bool(args.demo_clean)])
    if sources_chosen != 1:
        raise PolicyXRayUsageError("supply exactly one of <records.jsonl>, --demo, or --demo-clean")

    flat_stages = [item for group in (args.stages or []) for item in group]
    if args.demo or args.demo_clean:
        records = DEMO_CEILING_RECORDS
        default_stages = DEMO_CEILING_STAGES_DEFECTIVE if args.demo else DEMO_CEILING_STAGES_CLEAN
        stage_specs = _parse_stage_specs(flat_stages or default_stages)
        synthetic = True
    else:
        records = _load_jsonl_records(args.records)
        stage_specs = _parse_stage_specs(flat_stages) if flat_stages else []
        synthetic = False

    report = analyze_ceiling(
        records,
        stage_specs=stage_specs,
        label_field=args.label,
        max_singleton_share=args.max_singleton_share,
        drop_quarantined=args.drop_quarantined,
        max_stage_drop=args.max_stage_drop,
        synthetic=synthetic,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_render_ceiling_text(report))
    return 0 if report["passed"] else 2


class _Exit2ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise PolicyXRayUsageError(message)


def build_parser() -> argparse.ArgumentParser:
    parser = _Exit2ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_xray = sub.add_parser("xray", help="Harvest AST decision thresholds and prove finite-cell properties")
    p_xray.add_argument("file", nargs="?", help="Path to Python policy file (or - for stdin)")
    p_xray.add_argument("--fn", "--function", dest="fn", default="", help="Target policy function name")
    p_xray.add_argument("--action-order", default="", help="Comma-separated ordered actions (lowest to highest)")
    p_xray.add_argument(
        "--monotone",
        action="append",
        default=[],
        help="Monotonicity spec feat:asc,feat2:desc (repeatable)",
    )
    p_xray.add_argument("--max-cells", type=int, default=25_000, help="Maximum Cartesian cell budget")
    p_xray.add_argument("--allow-dead-branches", action="store_true", help="Do not fail on unreachable branches")
    p_xray.add_argument(
        "--allow-unharvested",
        action="store_true",
        help="Do not fail on nonlinear or external branch conditions",
    )
    p_xray.add_argument("--demo", action="store_true", help="Run synthetic defective policy demo (exits 2)")
    p_xray.add_argument("--demo-clean", action="store_true", help="Run synthetic repaired policy demo (exits 0)")
    p_xray.add_argument("--json", action="store_true", help="Emit structured JSON report")
    p_xray.set_defaults(func=_cmd_xray)

    p_ceil = sub.add_parser("ceiling", help="Compute stage-by-stage equivalence-bucket plurality ceilings")
    p_ceil.add_argument("records", nargs="?", help="Path to JSONL records file (or - for stdin)")
    p_ceil.add_argument(
        "--stages",
        nargs="+",
        action="append",
        default=[],
        help="Stage field declarations: stage1:f1,f2 stage2:g1,g2 ...",
    )
    p_ceil.add_argument("--label", default="outcome", help="Outcome label field name (default: outcome)")
    p_ceil.add_argument(
        "--max-singleton-share",
        type=float,
        default=0.85,
        help="Max singleton-bucket share before quarantining high-cardinality IDs (default: 0.85)",
    )
    p_ceil.add_argument(
        "--drop-quarantined",
        action="store_true",
        help="Drop quarantined high-cardinality fields instead of failing",
    )
    p_ceil.add_argument(
        "--max-stage-drop",
        type=float,
        default=None,
        help="Fail if any downstream stage loses more than FLOAT ceiling accuracy",
    )
    p_ceil.add_argument("--demo", action="store_true", help="Run synthetic defective 3-stage demo (exits 2)")
    p_ceil.add_argument("--demo-clean", action="store_true", help="Run synthetic clean 3-stage demo (exits 0)")
    p_ceil.add_argument("--json", action="store_true", help="Emit structured JSON report")
    p_ceil.set_defaults(func=_cmd_ceiling)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    wants_json = "--json" in raw_argv
    parser = build_parser()
    try:
        args = parser.parse_args(raw_argv)
        return int(args.func(args))
    except PolicyXRayUsageError as exc:
        return _fail_usage(str(exc), as_json=wants_json)
    except RecursionError as exc:
        return _fail_usage(f"maximum recursion depth exceeded ({exc})", as_json=wants_json)


if __name__ == "__main__":
    sys.exit(main())
