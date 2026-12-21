"""Static AST feature harvesting, finite-cell policy X-ray, and CEGIS repair."""

from __future__ import annotations

import __future__
import ast
import copy
from dataclasses import dataclass
from fractions import Fraction
import inspect
import math
from pathlib import Path
import re
import struct
import sys
import sysconfig
import textwrap
from types import CodeType
from typing import Any, Callable, Mapping, Sequence

from .cegis_repair import CEGISResult, VerifiedEdgePolicy, cegis_repair_policy
from .rule_prover import (
    Cell,
    CellSpace,
    Counterexample,
    FeatureAxis,
    MonotoneSpec,
    Number,
    PolicyProofCertificate,
    prove_policy,
)


_STRING_PASSTHROUGH_METHODS = frozenset({"lower", "upper", "strip", "lstrip", "rstrip"})
_CONTAINER_TYPE_NAMES = frozenset({"dict", "Mapping", "MutableMapping", "Cell"})
_JS_GO_KEYWORDS = frozenset(
    {
        "if",
        "else",
        "for",
        "while",
        "switch",
        "case",
        "default",
        "return",
        "break",
        "continue",
        "const",
        "let",
        "var",
        "func",
        "function",
        "true",
        "false",
        "null",
        "nil",
        "undefined",
        "typeof",
        "instanceof",
        "in",
        "of",
        "range",
        "type",
        "struct",
        "interface",
        "package",
        "import",
        "defer",
        "go",
        "select",
        "chan",
        "map",
        "fallthrough",
        "new",
        "throw",
        "try",
        "catch",
        "finally",
        "async",
        "await",
    }
)


class _AttrCell(dict):
    """Dictionary wrapper supporting attribute-style reads during policy evaluation."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def copy(self) -> _AttrCell:
        return _AttrCell(self)


@dataclass(frozen=True)
class HarvestedAxis:
    """Summary of one feature axis extracted from policy source code."""

    name: str
    kind: str
    values: tuple[Any, ...]
    raw_thresholds: tuple[Any, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "values": list(self.values),
            "raw_thresholds": list(self.raw_thresholds),
        }


@dataclass(frozen=True)
class PolicyXRayReport:
    """End-to-end diagnostic and repair report for a decision policy callable."""

    function_name: str
    cell_space: CellSpace
    harvested_axes: tuple[HarvestedAxis, ...]
    initial_certificate: PolicyProofCertificate
    non_monotone_cliffs: tuple[dict[str, Any], ...]
    invariant_violations: tuple[dict[str, Any], ...]
    dead_branch_lines: tuple[int, ...]
    repaired_result: CEGISResult | None
    changed_cell_count: int
    unharvested_conditions: tuple[str, ...] = ()
    verified_policy: VerifiedEdgePolicy | None = None

    def to_dict(self) -> dict[str, Any]:
        repaired_payload: dict[str, Any] | None = None
        if self.repaired_result is not None:
            repaired_payload = {
                "verified": self.repaired_result.verified,
                "rounds": self.repaired_result.rounds,
                "certificate": self.repaired_result.certificate.to_dict(),
                "policy": (
                    None
                    if self.repaired_result.policy is None
                    else self.repaired_result.policy.to_dict()
                ),
                "synthetic_record_count": len(self.repaired_result.synthetic_records),
            }
        return {
            "function_name": self.function_name,
            "cell_space": self.cell_space.to_dict(),
            "harvested_axes": [axis.to_dict() for axis in self.harvested_axes],
            "initial_certificate": self.initial_certificate.to_dict(),
            "non_monotone_cliffs": [dict(item) for item in self.non_monotone_cliffs],
            "invariant_violations": [dict(item) for item in self.invariant_violations],
            "dead_branch_lines": list(self.dead_branch_lines),
            "repaired_result": repaired_payload,
            "changed_cell_count": self.changed_cell_count,
            "unharvested_conditions": list(self.unharvested_conditions),
        }


class _AxisAccumulator:
    """Mutable collector of comparisons and type hints for one feature."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.numeric_thresholds: list[Number] = []
        self.string_values: set[str] = set()
        self.boolean_seen: bool = False
        self.hint_kind: str | None = None
        self.affine_probes: list[tuple[Callable[[Number], Number], Number]] = []

    def add_value(self, value: Any) -> None:
        if value is None:
            return
        if type(value) is bool:
            self.boolean_seen = True
        elif type(value) in (int, float) and math.isfinite(value):
            self.numeric_thresholds.append(value)
        elif type(value) is str:
            self.string_values.add(value)
        elif isinstance(value, (tuple, list, set, frozenset)):
            for item in value:
                self.add_value(item)

    def add_hint_from_literal(self, value: Any) -> None:
        if type(value) is bool:
            if self.hint_kind is None:
                self.hint_kind = "boolean"
        elif type(value) in (int, float) and math.isfinite(value):
            if self.hint_kind in (None, "boolean"):
                self.hint_kind = "numeric"
        elif type(value) is str:
            if self.hint_kind in (None, "boolean"):
                self.hint_kind = "categorical"
                self.string_values.add(value)

    def add_hint_from_annotation(self, ann_name: str | None) -> None:
        if ann_name == "bool" and self.hint_kind is None:
            self.hint_kind = "boolean"
        elif ann_name in ("int", "float") and self.hint_kind in (None, "boolean"):
            self.hint_kind = "numeric"
        elif ann_name == "str" and self.hint_kind in (None, "boolean"):
            self.hint_kind = "categorical"

    def resolved_kind(self) -> str:
        if self.numeric_thresholds:
            return "numeric"
        if self.string_values:
            return "categorical"
        if self.hint_kind == "numeric":
            return "numeric"
        if self.boolean_seen:
            return "boolean"
        if self.hint_kind is not None:
            return self.hint_kind
        return "boolean"


def _is_finite_number(value: Any) -> bool:
    if type(value) is int:
        try:
            return math.isfinite(float(value))
        except OverflowError:
            return False
    if type(value) is float:
        return math.isfinite(value)
    return False


def _is_literal_value(value: Any) -> bool:
    if value is None or type(value) in (bool, str):
        return True
    if type(value) in (int, float):
        return _is_finite_number(value)
    if isinstance(value, (tuple, list, set, frozenset)):
        return all(_is_literal_value(v) for v in value)
    return False


def _normalize_runtime_constant(value: Any) -> Any:
    if isinstance(value, (list, set, frozenset)):
        items = [_normalize_runtime_constant(v) for v in value]
        if isinstance(value, (set, frozenset)):
            items.sort(key=lambda x: (str(type(x).__name__), repr(x)))
        return tuple(items)
    if isinstance(value, tuple):
        return tuple(_normalize_runtime_constant(v) for v in value)
    return value


def _is_namespace_candidate(value: Any) -> bool:
    if value is None or _is_literal_value(value) or inspect.isfunction(value) or inspect.isbuiltin(value):
        return False
    if inspect.ismodule(value):
        return True
    mod_name = getattr(type(value), "__module__", "")
    if mod_name == "builtins" and not isinstance(value, type):
        return False
    return True


def _is_codebase_function(fn_obj: Any, reference_path: Path | None) -> bool:
    try:
        unwrapped = inspect.unwrap(fn_obj)
    except Exception:
        return False
    if not inspect.isfunction(unwrapped):
        return False
    src_file = inspect.getsourcefile(unwrapped)
    if src_file is None:
        return False
    try:
        fn_path = Path(src_file).resolve()
    except OSError:
        return False
    if reference_path is not None and fn_path == reference_path:
        return True
    if "site-packages" in fn_path.parts or "dist-packages" in fn_path.parts:
        return False
    for key in ("stdlib", "platstdlib"):
        raw_std = sysconfig.get_paths().get(key)
        if raw_std:
            try:
                std_path = Path(raw_std).resolve()
                if fn_path.is_relative_to(std_path):
                    if reference_path is None or not reference_path.is_relative_to(std_path):
                        return False
            except (OSError, ValueError):
                pass
    return True


def _collect_transitive_runtime_bindings(
    root_fn: Callable[..., Any],
) -> tuple[dict[str, Any], dict[str, Callable[..., Any]], dict[str, Any]]:
    """Collect module globals, namespaces, and transitive closure bindings across multi-hop helper chains."""
    consts: dict[str, Any] = {}
    helpers: dict[str, Callable[..., Any]] = {}
    namespaces: dict[str, Any] = {}
    seen_fns: set[int] = set()
    seen_globals: set[int] = set()
    queue: list[Callable[..., Any]] = [root_fn]

    while queue:
        curr = inspect.unwrap(queue.pop(0))
        if id(curr) in seen_fns:
            continue
        seen_fns.add(id(curr))

        g_dict = getattr(curr, "__globals__", None)
        if isinstance(g_dict, dict) and id(g_dict) not in seen_globals:
            seen_globals.add(id(g_dict))
            for key, val in g_dict.items():
                if key.startswith("__") and key.endswith("__"):
                    continue
                if _is_literal_value(val):
                    consts.setdefault(key, _normalize_runtime_constant(val))
                elif inspect.isfunction(val):
                    helpers.setdefault(key, val)
                elif _is_namespace_candidate(val):
                    namespaces.setdefault(key, val)

        try:
            closure_vars = inspect.getclosurevars(curr)
            direct_bindings = {**closure_vars.globals, **closure_vars.nonlocals}
        except TypeError:
            direct_bindings = {}

        for key, val in direct_bindings.items():
            if _is_literal_value(val):
                consts[key] = _normalize_runtime_constant(val)
            elif inspect.isfunction(val):
                helpers[key] = val
                if id(val) not in seen_fns:
                    queue.append(val)
            elif _is_namespace_candidate(val):
                namespaces[key] = val

    return consts, helpers, namespaces


def _parse_single_function_ast(fn_obj: Callable[..., Any]) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    try:
        if inspect.getsourcefile(fn_obj) is None:
            return None
        h_lines, h_start = inspect.getsourcelines(fn_obj)
        h_tree = ast.parse(textwrap.dedent("".join(h_lines)))
        ast.increment_lineno(h_tree, h_start - 1)
        for node in h_tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node
    except (OSError, TypeError, SyntaxError):
        return None
    return None


def _attribute_chain_parts(node: ast.AST) -> list[str] | None:
    parts: list[str] = []
    curr = node
    while isinstance(curr, ast.Attribute):
        parts.append(curr.attr)
        curr = curr.value
    if isinstance(curr, ast.Name):
        parts.append(curr.id)
        parts.reverse()
        return parts
    return None


def _resolve_namespace_attr(
    node: ast.AST,
    namespaces: Mapping[str, Any] | None,
    shadowed_names: set[str] | None = None,
) -> tuple[bool, str, Any]:
    if not namespaces:
        return False, "", None
    parts = _attribute_chain_parts(node)
    if parts is None or len(parts) < 2:
        return False, "", None
    root_name = parts[0]
    if shadowed_names and root_name in shadowed_names:
        return False, "", None
    if root_name not in namespaces:
        return False, "", None
    curr = namespaces[root_name]
    for attr in parts[1:]:
        try:
            curr = getattr(curr, attr)
        except Exception:
            return False, "", None
    return True, ".".join(parts), curr


def _eval_binary_arith(op: ast.operator, left: Any, right: Any) -> tuple[bool, Number]:
    if not (_is_finite_number(left) and _is_finite_number(right)):
        return False, 0
    try:
        if isinstance(op, ast.Add):
            res = left + right
        elif isinstance(op, ast.Sub):
            res = left - right
        elif isinstance(op, ast.Mult):
            res = left * right
        elif isinstance(op, ast.Div):
            if right == 0:
                return False, 0
            res = left / right
        elif isinstance(op, ast.FloorDiv):
            if right == 0:
                return False, 0
            res = left // right
        elif isinstance(op, ast.Mod):
            if right == 0:
                return False, 0
            res = left % right
        else:
            return False, 0
    except (ArithmeticError, OverflowError, TypeError):
        return False, 0
    if _is_finite_number(res):
        return True, res
    return False, 0


def _eval_ast_literal(
    node: ast.AST,
    constants: Mapping[str, Any],
    namespaces: Mapping[str, Any] | None = None,
) -> tuple[bool, Any]:
    """Resolve an AST expression to a compile-time literal (including folded constant arithmetic)."""
    if isinstance(node, ast.Constant):
        val = node.value
        if type(val) is float and not math.isfinite(val):
            return False, None
        if val is None or type(val) in (bool, int, float, str):
            return True, val
        return False, None

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, (ast.USub, ast.UAdd)):
            ok, operand = _eval_ast_literal(node.operand, constants, namespaces)
            if ok and _is_finite_number(operand):
                res = -operand if isinstance(node.op, ast.USub) else +operand
                if _is_finite_number(res):
                    return True, res
            return False, None
        if isinstance(node.op, ast.Not):
            ok, operand = _eval_ast_literal(node.operand, constants, namespaces)
            if ok and type(operand) is bool:
                return True, not operand
            return False, None

    if isinstance(node, ast.BinOp):
        ok_l, left = _eval_ast_literal(node.left, constants, namespaces)
        if not ok_l:
            return False, None
        ok_r, right = _eval_ast_literal(node.right, constants, namespaces)
        if not ok_r:
            return False, None
        ok_b, res_b = _eval_binary_arith(node.op, left, right)
        if ok_b:
            return True, res_b
        return False, None

    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        items: list[Any] = []
        for elt in node.elts:
            ok, val = _eval_ast_literal(elt, constants, namespaces)
            if not ok:
                return False, None
            items.append(val)
        if isinstance(node, ast.Set):
            items.sort(key=lambda x: (str(type(x).__name__), repr(x)))
        return True, tuple(items)

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and len(node.args) == 1
        and not node.keywords
    ):
        fn_id = node.func.id
        if fn_id in ("tuple", "list", "set", "frozenset"):
            return _eval_ast_literal(node.args[0], constants, namespaces)
        if fn_id == "abs":
            ok, val = _eval_ast_literal(node.args[0], constants, namespaces)
            if ok and _is_finite_number(val):
                res = abs(val)
                if _is_finite_number(res):
                    return True, res
        elif fn_id == "int":
            ok, val = _eval_ast_literal(node.args[0], constants, namespaces)
            if ok and _is_finite_number(val):
                return True, int(val)
        elif fn_id == "float":
            ok, val = _eval_ast_literal(node.args[0], constants, namespaces)
            if ok and _is_finite_number(val):
                res_f = float(val)
                if math.isfinite(res_f):
                    return True, res_f

    if isinstance(node, ast.Name) and node.id in constants:
        return True, constants[node.id]

    if isinstance(node, ast.Attribute) and namespaces:
        ok_ns, _, ns_val = _resolve_namespace_attr(node, namespaces)
        if ok_ns and _is_literal_value(ns_val):
            return True, _normalize_runtime_constant(ns_val)

    return False, None


def _dedupe_literals(values: Sequence[Any]) -> tuple[Any, ...]:
    out: list[Any] = []
    seen: set[tuple[type, Any]] = set()
    for val in values:
        key = (type(val), val)
        if key not in seen:
            seen.add(key)
            out.append(val)
    return tuple(out)


def _eval_ast_literal_set(
    node: ast.AST,
    constants: Mapping[str, Any],
    multi_constants: Mapping[str, tuple[Any, ...]],
    namespaces: Mapping[str, Any] | None = None,
) -> tuple[bool, tuple[Any, ...]]:
    """Resolve an AST expression to one or more candidate compile-time literals across branches."""
    ok_single, single_val = _eval_ast_literal(node, constants, namespaces)
    if ok_single:
        return True, (single_val,)

    if isinstance(node, ast.Name) and node.id in multi_constants:
        return True, multi_constants[node.id]

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        ok_op, vals = _eval_ast_literal_set(node.operand, constants, multi_constants, namespaces)
        if not ok_op or not vals:
            return False, ()
        out_u: list[Any] = []
        for item in vals:
            if not _is_finite_number(item):
                return False, ()
            res = -item if isinstance(node.op, ast.USub) else +item
            if not _is_finite_number(res):
                return False, ()
            out_u.append(res)
        return True, _dedupe_literals(out_u)

    if isinstance(node, ast.BinOp):
        ok_l, vals_l = _eval_ast_literal_set(node.left, constants, multi_constants, namespaces)
        if not ok_l or not vals_l:
            return False, ()
        ok_r, vals_r = _eval_ast_literal_set(node.right, constants, multi_constants, namespaces)
        if not ok_r or not vals_r or len(vals_l) * len(vals_r) > 32:
            return False, ()
        out_b: list[Any] = []
        for lv in vals_l:
            for rv in vals_r:
                ok_item, res_item = _eval_binary_arith(node.op, lv, rv)
                if not ok_item:
                    return False, ()
                out_b.append(res_item)
        return True, _dedupe_literals(out_b)

    return False, ()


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


def _extract_pattern_names(pattern: ast.pattern) -> list[str]:
    names: list[str] = []
    if isinstance(pattern, ast.MatchAs):
        if pattern.name is not None:
            names.append(pattern.name)
        if pattern.pattern is not None:
            names.extend(_extract_pattern_names(pattern.pattern))
    elif isinstance(pattern, ast.MatchStar):
        if pattern.name is not None:
            names.append(pattern.name)
    elif isinstance(pattern, ast.MatchMapping):
        for sub in pattern.patterns:
            names.extend(_extract_pattern_names(sub))
        if pattern.rest is not None:
            names.append(pattern.rest)
    elif isinstance(pattern, ast.MatchSequence):
        for sub in pattern.patterns:
            names.extend(_extract_pattern_names(sub))
    elif isinstance(pattern, ast.MatchClass):
        for sub in pattern.patterns:
            names.extend(_extract_pattern_names(sub))
        for sub in pattern.kwd_patterns:
            names.extend(_extract_pattern_names(sub))
    elif isinstance(pattern, ast.MatchOr):
        for sub in pattern.patterns:
            names.extend(_extract_pattern_names(sub))
    return names


def _collect_function_constants(
    stmts: Sequence[ast.stmt],
    base_constants: Mapping[str, Any],
    namespaces: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, tuple[Any, ...]]]:
    """Collect single-assignment constants and branch-reassigned multi-constants across a full scope."""
    total_assigns: dict[str, int] = {}
    top_assigns: dict[str, int] = {}
    non_const_names: set[str] = set()
    assigned_exprs: dict[str, list[ast.AST]] = {}
    top_candidates: list[tuple[str, ast.AST]] = []

    def _scan_expr_for_named(expr: ast.AST | None) -> None:
        if expr is None or isinstance(expr, ast.Lambda):
            return
        if isinstance(expr, ast.NamedExpr) and isinstance(expr.target, ast.Name):
            name = expr.target.id
            total_assigns[name] = total_assigns.get(name, 0) + 1
            non_const_names.add(name)
        for child in ast.iter_child_nodes(expr):
            if not isinstance(child, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _scan_expr_for_named(child)

    def _record_assign(target: ast.AST, value: ast.AST | None, *, is_top: bool) -> None:
        if isinstance(target, ast.Name):
            name = target.id
            total_assigns[name] = total_assigns.get(name, 0) + 1
            if is_top:
                top_assigns[name] = top_assigns.get(name, 0) + 1
            if value is not None:
                assigned_exprs.setdefault(name, []).append(value)
                if is_top:
                    top_candidates.append((name, value))
            else:
                non_const_names.add(name)
            return

        if (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(target.elts) == len(value.elts)
            and not any(isinstance(e, ast.Starred) for e in target.elts)
            and not any(isinstance(e, ast.Starred) for e in value.elts)
        ):
            for t_elt, v_elt in zip(target.elts, value.elts):
                _record_assign(t_elt, v_elt, is_top=is_top)
            return

        for name in _extract_target_names(target):
            total_assigns[name] = total_assigns.get(name, 0) + 1
            non_const_names.add(name)

    def _walk_stmts(block: Sequence[ast.stmt], *, is_top: bool) -> None:
        for stmt in block:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = stmt.name
                total_assigns[name] = total_assigns.get(name, 0) + 1
                non_const_names.add(name)
                continue

            if isinstance(stmt, ast.Assign):
                _scan_expr_for_named(stmt.value)
                for target in stmt.targets:
                    _record_assign(target, stmt.value, is_top=is_top)
                continue

            if isinstance(stmt, ast.AnnAssign):
                _scan_expr_for_named(stmt.value)
                if stmt.value is not None:
                    _record_assign(stmt.target, stmt.value, is_top=is_top)
                continue

            if isinstance(stmt, ast.AugAssign):
                _scan_expr_for_named(stmt.value)
                for name in _extract_target_names(stmt.target):
                    total_assigns[name] = total_assigns.get(name, 0) + 2
                    non_const_names.add(name)
                continue

            if isinstance(stmt, ast.If):
                _scan_expr_for_named(stmt.test)
                _walk_stmts(stmt.body, is_top=False)
                _walk_stmts(stmt.orelse, is_top=False)
                continue

            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                _scan_expr_for_named(stmt.iter)
                for name in _extract_target_names(stmt.target):
                    total_assigns[name] = total_assigns.get(name, 0) + 2
                    non_const_names.add(name)
                _walk_stmts(stmt.body, is_top=False)
                _walk_stmts(stmt.orelse, is_top=False)
                continue

            if isinstance(stmt, ast.While):
                _scan_expr_for_named(stmt.test)
                _walk_stmts(stmt.body, is_top=False)
                _walk_stmts(stmt.orelse, is_top=False)
                continue

            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _scan_expr_for_named(item.context_expr)
                    if item.optional_vars is not None:
                        for name in _extract_target_names(item.optional_vars):
                            total_assigns[name] = total_assigns.get(name, 0) + 1
                            non_const_names.add(name)
                _walk_stmts(stmt.body, is_top=False)
                continue

            if isinstance(stmt, ast.Match):
                _scan_expr_for_named(stmt.subject)
                for case in stmt.cases:
                    for name in _extract_pattern_names(case.pattern):
                        total_assigns[name] = total_assigns.get(name, 0) + 1
                        non_const_names.add(name)
                    _scan_expr_for_named(case.guard)
                    _walk_stmts(case.body, is_top=False)
                continue

            if isinstance(stmt, ast.Try) or stmt.__class__.__name__ == "TryStar":
                _walk_stmts(stmt.body, is_top=False)
                for handler in getattr(stmt, "handlers", ()):
                    if getattr(handler, "name", None):
                        h_name = handler.name
                        total_assigns[h_name] = total_assigns.get(h_name, 0) + 1
                        non_const_names.add(h_name)
                    _walk_stmts(handler.body, is_top=False)
                _walk_stmts(getattr(stmt, "orelse", ()), is_top=False)
                _walk_stmts(getattr(stmt, "finalbody", ()), is_top=False)
                continue

            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.expr):
                    _scan_expr_for_named(child)
                elif isinstance(child, ast.stmt):
                    _walk_stmts([child], is_top=False)

    _walk_stmts(stmts, is_top=True)

    resolved_single = dict(base_constants)
    for local_name in total_assigns:
        if total_assigns[local_name] != 1 or top_assigns.get(local_name, 0) != 1 or local_name in non_const_names:
            resolved_single.pop(local_name, None)

    for name, val_node in top_candidates:
        if total_assigns.get(name, 0) == 1 and top_assigns.get(name, 0) == 1 and name not in non_const_names:
            ok, lit = _eval_ast_literal(val_node, resolved_single, namespaces)
            if ok:
                resolved_single[name] = lit
            else:
                resolved_single.pop(name, None)

    multi_constants: dict[str, tuple[Any, ...]] = {}
    for name, expr_list in assigned_exprs.items():
        if name in resolved_single or name in non_const_names or not expr_list:
            continue
        collected_vals: list[Any] = []
        all_ok = True
        for expr_node in expr_list:
            ok_m, vals_m = _eval_ast_literal_set(expr_node, resolved_single, multi_constants, namespaces)
            if not ok_m or not vals_m:
                all_ok = False
                break
            collected_vals.extend(vals_m)
        if all_ok and collected_vals:
            deduped = _dedupe_literals(collected_vals)
            if len(deduped) <= 32:
                multi_constants[name] = deduped

    return resolved_single, multi_constants


def _collect_scope_constants(
    stmts: Sequence[ast.stmt],
    base_constants: Mapping[str, Any],
    namespaces: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect single-assignment literal bindings within a block of statements."""
    single_consts, _ = _collect_function_constants(stmts, base_constants, namespaces)
    return single_consts


def _annotation_base_name(ann: ast.AST | None) -> str | None:
    if ann is None:
        return None
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Attribute):
        return ann.attr
    if isinstance(ann, ast.Subscript):
        return _annotation_base_name(ann.value)
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        token = ann.value.split("[", 1)[0].strip()
        return token.rsplit(".", 1)[-1]
    return None


def _param_entries(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[tuple[str, ast.AST | None, ast.AST | None]]:
    """Return ordered (name, annotation, default_expr) for positional/keyword args."""
    args = fn_node.args
    pos_args = list(args.posonlyargs) + list(args.args)
    pos_defaults: list[ast.AST | None] = [None] * (len(pos_args) - len(args.defaults)) + list(args.defaults)
    entries: list[tuple[str, ast.AST | None, ast.AST | None]] = [
        (arg.arg, arg.annotation, default)
        for arg, default in zip(pos_args, pos_defaults)
    ]
    for kw_arg, kw_default in zip(args.kwonlyargs, args.kw_defaults):
        entries.append((kw_arg.arg, kw_arg.annotation, kw_default))
    return entries


def _detect_container_params(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    helpers: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
    runtime_namespaces: Mapping[str, Any] | None = None,
    same_file_path: Path | None = None,
    _visited: frozenset[str] = frozenset(),
) -> set[str]:
    """Identify parameters used as mapping or object containers rather than scalar values."""
    param_info = _param_entries(fn_node)
    param_names = {name for name, _, _ in param_info}
    containers: set[str] = set()

    for name, ann, _ in param_info:
        if _annotation_base_name(ann) in _CONTAINER_TYPE_NAMES:
            containers.add(name)

    call_parents: set[int] = set()
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call):
            call_parents.add(id(node.func))

    # Track trivial container aliases like `record = ctx` inside the function.
    alias_to_param: dict[str, str] = {p: p for p in param_names}
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in alias_to_param:
            src = alias_to_param[node.value.id]
            for target in node.targets:
                if isinstance(target, ast.Name):
                    alias_to_param[target.id] = src

    for node in ast.walk(fn_node):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in alias_to_param:
            containers.add(alias_to_param[node.value.id])
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in alias_to_param:
            if id(node) not in call_parents:
                containers.add(alias_to_param[node.value.id])
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in alias_to_param
            and node.func.attr in ("get", "keys", "values", "items")
        ):
            containers.add(alias_to_param[node.func.value.id])
        elif isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(comp, ast.Name) and comp.id in alias_to_param:
                    containers.add(alias_to_param[comp.id])
        elif isinstance(node, ast.Call):
            callee_key: str | None = None
            callee_ast: ast.FunctionDef | ast.AsyncFunctionDef | None = None
            if isinstance(node.func, ast.Name) and node.func.id in helpers:
                callee_key = node.func.id
                callee_ast = helpers[callee_key]
            elif isinstance(node.func, ast.Attribute) and runtime_namespaces:
                ok_ns, qual_name, ns_val = _resolve_namespace_attr(
                    node.func,
                    runtime_namespaces,
                    set(alias_to_param.keys()),
                )
                if ok_ns and _is_codebase_function(ns_val, same_file_path):
                    callee_key = qual_name
                    callee_ast = helpers.get(qual_name) or _parse_single_function_ast(inspect.unwrap(ns_val))
            if callee_key is not None and callee_ast is not None and callee_key not in _visited:
                callee_containers = _detect_container_params(
                    callee_ast,
                    helpers,
                    runtime_namespaces,
                    same_file_path,
                    _visited | {callee_key},
                )
                callee_params = [n for n, _, _ in _param_entries(callee_ast)]
                for idx, arg in enumerate(node.args):
                    if (
                        idx < len(callee_params)
                        and callee_params[idx] in callee_containers
                        and isinstance(arg, ast.Name)
                        and arg.id in alias_to_param
                    ):
                        containers.add(alias_to_param[arg.id])
                for kw in node.keywords:
                    if (
                        kw.arg in callee_containers
                        and isinstance(kw.value, ast.Name)
                        and kw.value.id in alias_to_param
                    ):
                        containers.add(alias_to_param[kw.value.id])

    return containers


def _numeric_bounds_for_thresholds(thresholds: Sequence[Number]) -> tuple[Number, Number, tuple[Number, ...]]:
    """Choose finite lower and upper domain bounds enveloping all harvested thresholds."""
    unique_sorted = tuple(sorted(set(thresholds)))
    if not unique_sorted:
        return 0, 1, ()

    has_float = any(type(t) is float for t in unique_sorted)
    min_t = unique_sorted[0]
    max_t = unique_sorted[-1]

    if has_float:
        min_f = float(min_t)
        max_f = float(max_t)
        if 0.0 < min_f and max_f < 1.0:
            return 0.0, 1.0, unique_sorted
        span = max(1.0, max_f - min_f)
        lo_f = 0.0 if min_f > 0.0 else min_f - max(1.0, abs(min_f), 0.5 * span)
        hi_f = max_f + max(1.0, abs(max_f), 0.5 * span)
        return lo_f, hi_f, unique_sorted

    min_i = int(min_t)
    max_i = int(max_t)
    lo_i = 0 if min_i > 0 else min_i - max(10, abs(min_i))
    hi_i = max(100 if max_i >= 10 else max_i + 10, max_i + max(10, abs(max_i)))
    return lo_i, hi_i, unique_sorted


def _build_axes_from_accumulators(
    ordered_names: Sequence[str],
    accumulators: Mapping[str, _AxisAccumulator],
    extra_axes: Sequence[FeatureAxis],
    max_cells: int,
) -> tuple[CellSpace, tuple[HarvestedAxis, ...]]:
    if isinstance(extra_axes, (str, bytes)) or not isinstance(extra_axes, Sequence):
        raise ValueError("extra_axes must be a sequence of FeatureAxis instances")
    for axis in extra_axes:
        if not isinstance(axis, FeatureAxis):
            raise TypeError(f"extra_axes items must be FeatureAxis, got {type(axis).__name__}")

    extra_by_name: dict[str, FeatureAxis] = {}
    for axis in extra_axes:
        if axis.name in extra_by_name:
            raise ValueError(f"duplicate FeatureAxis {axis.name!r} in extra_axes")
        extra_by_name[axis.name] = axis

    all_names: list[str] = []
    seen: set[str] = set()
    for name in ordered_names:
        if name not in seen:
            all_names.append(name)
            seen.add(name)
    for axis in extra_axes:
        if axis.name not in seen:
            all_names.append(axis.name)
            seen.add(axis.name)

    if not all_names:
        raise ValueError("no decision features harvested; supply extra_axes")

    built_axes: list[FeatureAxis] = []
    harvested_meta: list[HarvestedAxis] = []

    for name in all_names:
        acc = accumulators.get(name)
        extra = extra_by_name.get(name)

        if extra is not None and acc is None:
            raw_thresh = extra.thresholds if extra.kind == "numeric" else ()
            built_axes.append(extra)
            harvested_meta.append(
                HarvestedAxis(
                    name=extra.name,
                    kind=extra.kind,
                    values=extra.values,
                    raw_thresholds=raw_thresh,
                )
            )
            continue

        assert acc is not None
        kind = extra.kind if extra is not None else acc.resolved_kind()

        if kind == "numeric":
            raw_nums: list[Number] = list(acc.numeric_thresholds)
            if acc.boolean_seen:
                raw_nums.append(0)
            if extra is not None and extra.kind == "numeric":
                merged_splits = tuple(sorted(set(raw_nums) | set(extra.thresholds)))
                lo = extra.lo
                hi = extra.hi
                assert lo is not None and hi is not None
                if merged_splits:
                    if merged_splits[0] < lo:
                        auto_lo, _, _ = _numeric_bounds_for_thresholds(merged_splits)
                        lo = min(lo, auto_lo)
                    if merged_splits[-1] > hi:
                        _, auto_hi, _ = _numeric_bounds_for_thresholds(merged_splits)
                        hi = max(hi, auto_hi)
                f_axis = FeatureAxis.numeric(name, lo, hi, merged_splits)
                raw_tuple = tuple(sorted(set(raw_nums))) if raw_nums else extra.thresholds
            else:
                lo, hi, raw_tuple = _numeric_bounds_for_thresholds(raw_nums)
                f_axis = FeatureAxis.numeric(name, lo, hi, raw_tuple)
            built_axes.append(f_axis)
            harvested_meta.append(
                HarvestedAxis(
                    name=name,
                    kind="numeric",
                    values=f_axis.values,
                    raw_thresholds=raw_tuple,
                )
            )
        elif kind == "categorical":
            sorted_lits = sorted(acc.string_values)
            if extra is not None and extra.kind == "categorical":
                cat_vals = list(extra.values)
                for lit in sorted_lits:
                    if lit not in cat_vals:
                        cat_vals.append(lit)
            else:
                fallback = "__other__" if "__other__" not in acc.string_values else "__other_fallback__"
                cat_vals = [*sorted_lits, fallback]
            f_axis = FeatureAxis.categorical(name, cat_vals)
            built_axes.append(f_axis)
            harvested_meta.append(
                HarvestedAxis(
                    name=name,
                    kind="categorical",
                    values=f_axis.values,
                    raw_thresholds=tuple(sorted_lits),
                )
            )
        else:
            f_axis = FeatureAxis.boolean(name)
            built_axes.append(f_axis)
            harvested_meta.append(
                HarvestedAxis(
                    name=name,
                    kind="boolean",
                    values=f_axis.values,
                    raw_thresholds=(),
                )
            )

    space = CellSpace(tuple(built_axes), max_cells=max_cells)
    return space, tuple(harvested_meta)


def _locate_callable_context(
    fn_or_source: Callable[..., Any] | str,
    fn_name: str | None,
) -> tuple[
    ast.FunctionDef | ast.AsyncFunctionDef,
    dict[str, Any],
    dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    dict[str, Callable[..., Any]],
    dict[str, Any],
    Path | None,
]:
    """Locate target AST node, visible constants, sibling/closure helpers, and runtime namespaces."""
    if isinstance(fn_or_source, str):
        dedented = textwrap.dedent(fn_or_source)
        module_tree = ast.parse(dedented)
        module_consts = _collect_scope_constants(module_tree.body, {})
        top_fns: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {
            node.name: node
            for node in module_tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        if not top_fns:
            for node in ast.walk(module_tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    top_fns[node.name] = node
        if not top_fns:
            raise ValueError("no Python function definition found in source")

        if fn_name is not None:
            if fn_name not in top_fns:
                raise ValueError(f"function {fn_name!r} not found in source")
            target_node = top_fns[fn_name]
        elif len(top_fns) == 1:
            target_node = next(iter(top_fns.values()))
        else:
            called_names: set[str] = set()
            for f_node in top_fns.values():
                for sub in ast.walk(f_node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                        called_names.add(sub.func.id)
            roots = [f for name, f in top_fns.items() if name not in called_names]
            public_roots = [f for f in roots if not f.name.startswith("_")]
            pool = public_roots or roots or list(top_fns.values())
            target_node = pool[-1]

        return target_node, module_consts, top_fns, {}, {}, None

    if not callable(fn_or_source):
        raise TypeError("fn_or_source must be a Python callable or source string")

    live_fn = inspect.unwrap(fn_or_source)
    target_name = fn_name or getattr(live_fn, "__name__", "")
    runtime_consts, runtime_helpers, runtime_namespaces = _collect_transitive_runtime_bindings(live_fn)

    src_file_raw = inspect.getsourcefile(live_fn)
    src_path = Path(src_file_raw).resolve() if src_file_raw else None

    helper_asts: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    scope_consts = dict(runtime_consts)
    target_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None

    if src_path is not None and src_path.is_file():
        try:
            full_source = src_path.read_text(encoding="utf-8")
            module_tree = ast.parse(full_source, filename=str(src_path))
            scope_consts.update(_collect_scope_constants(module_tree.body, scope_consts, runtime_namespaces))
            for node in module_tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    helper_asts[node.name] = node

            expected_line = getattr(getattr(live_fn, "__code__", None), "co_firstlineno", None)

            def _walk_scopes(
                stmts: Sequence[ast.stmt],
                inherited_consts: Mapping[str, Any],
                inherited_helpers: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
            ) -> bool:
                nonlocal target_node, scope_consts, helper_asts
                local_consts = _collect_scope_constants(stmts, inherited_consts, runtime_namespaces)
                local_helpers = dict(inherited_helpers)
                fn_defs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
                for st in stmts:
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        local_helpers[st.name] = st
                        fn_defs.append(st)

                for f_def in fn_defs:
                    first_line = (
                        f_def.decorator_list[0].lineno
                        if f_def.decorator_list
                        else f_def.lineno
                    )
                    if f_def.name == target_name and (
                        expected_line is None or expected_line in (f_def.lineno, first_line)
                    ):
                        target_node = f_def
                        assign_counts: dict[str, int] = {}
                        for st_c in stmts:
                            for sub_c in ast.walk(st_c):
                                if isinstance(sub_c, ast.FunctionDef) and sub_c is not st_c:
                                    continue
                                if isinstance(sub_c, ast.Assign):
                                    for t_c in sub_c.targets:
                                        for nm_c in _extract_target_names(t_c):
                                            assign_counts[nm_c] = assign_counts.get(nm_c, 0) + 1
                                elif isinstance(sub_c, (ast.AnnAssign, ast.AugAssign)):
                                    for nm_c in _extract_target_names(sub_c.target):
                                        assign_counts[nm_c] = assign_counts.get(nm_c, 0) + 1
                        merged_scope = dict(local_consts)
                        for fv_name in getattr(getattr(live_fn, "__code__", None), "co_freevars", ()):
                            if fv_name in runtime_consts and assign_counts.get(fv_name, 0) <= 1:
                                merged_scope.setdefault(fv_name, runtime_consts[fv_name])
                        scope_consts = merged_scope
                        helper_asts = local_helpers
                        return True
                    if _walk_scopes(f_def.body, local_consts, local_helpers):
                        return True
                return False

            _walk_scopes(module_tree.body, scope_consts, helper_asts)
        except (OSError, SyntaxError):
            target_node = None

    if target_node is None:
        lines, start_line = inspect.getsourcelines(live_fn)
        dedented = textwrap.dedent("".join(lines))
        snippet_tree = ast.parse(dedented)
        ast.increment_lineno(snippet_tree, start_line - 1)
        for node in snippet_tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == target_name or target_node is None:
                    target_node = node
        if target_node is None:
            raise ValueError(f"unable to parse AST for callable {target_name!r}")
        helper_asts[target_node.name] = target_node

    root_module = getattr(live_fn, "__module__", None)
    for h_name, h_fn in list(runtime_helpers.items()):
        if h_name in helper_asts:
            continue
        if root_module is not None and getattr(h_fn, "__module__", None) != root_module:
            if not _is_codebase_function(h_fn, src_path):
                continue
        parsed_h = _parse_single_function_ast(h_fn)
        if parsed_h is not None:
            helper_asts[h_name] = parsed_h

    return target_node, scope_consts, helper_asts, runtime_helpers, runtime_namespaces, src_path


@dataclass(frozen=True)
class _ConstSym:
    value: Any


@dataclass(frozen=True)
class _AffineTerm:
    """Single-feature affine form `outer_scale * wrap(scale * x + offset) + outer_offset`."""

    feature: str
    scale: Fraction = Fraction(1)
    offset: Fraction = Fraction(0)
    wrap: str = "none"  # "none" | "int" | "abs"
    outer_scale: Fraction = Fraction(1)
    outer_offset: Fraction = Fraction(0)
    force_float: bool = False
    is_compound: bool = False
    extra_mag: float = 0.0
    max_abs_scale: float = 1.0
    eval_fn: Callable[[Number], Number] = lambda v: v

    @property
    def is_identity(self) -> bool:
        return (
            self.wrap == "none"
            and self.scale == 1
            and self.offset == 0
            and self.outer_scale == 1
            and self.outer_offset == 0
            and not self.force_float
        )


@dataclass(frozen=True)
class _TaintedSym:
    features: frozenset[str]
    desc: str


@dataclass(frozen=True)
class _UnknownExternalSym:
    desc: str


@dataclass(frozen=True)
class _HarvestedBoolSym:
    pass


@dataclass(frozen=True)
class _NonFeatureOutputSym:
    pass


_SymItem = (
    _ConstSym
    | _AffineTerm
    | _TaintedSym
    | _UnknownExternalSym
    | _HarvestedBoolSym
    | _NonFeatureOutputSym
)


def _affine_add_const(term: _AffineTerm, c: Number, *, const_on_left: bool = False) -> _AffineTerm:
    c_frac = Fraction(c)
    is_flt = term.force_float or (type(c) is float)
    fn = term.eval_fn
    next_mag = term.extra_mag + abs(float(term.offset)) + abs(float(term.outer_offset)) + abs(float(c))
    next_scale_mag = max(term.max_abs_scale, abs(float(term.scale)))
    eval_next = (lambda v, f=fn, k=c: k + f(v)) if const_on_left else (lambda v, f=fn, k=c: f(v) + k)
    if term.wrap == "none":
        return _AffineTerm(
            feature=term.feature,
            scale=term.scale,
            offset=term.offset + c_frac,
            wrap="none",
            force_float=is_flt,
            is_compound=term.is_compound,
            extra_mag=next_mag,
            max_abs_scale=next_scale_mag,
            eval_fn=eval_next,
        )
    return _AffineTerm(
        feature=term.feature,
        scale=term.scale,
        offset=term.offset,
        wrap=term.wrap,
        outer_scale=term.outer_scale,
        outer_offset=term.outer_offset + c_frac,
        force_float=is_flt,
        is_compound=term.is_compound,
        extra_mag=next_mag,
        max_abs_scale=next_scale_mag,
        eval_fn=eval_next,
    )


def _affine_negate(term: _AffineTerm) -> _AffineTerm:
    fn = term.eval_fn
    next_scale_mag = max(term.max_abs_scale, abs(float(term.scale)))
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


def _affine_mul_const(term: _AffineTerm, c: Number, *, const_on_left: bool = False) -> _AffineTerm:
    c_frac = Fraction(c)
    is_flt = term.force_float or (type(c) is float) or abs(c_frac) != 1
    fn = term.eval_fn
    abs_c = abs(float(c))
    next_mag = term.extra_mag * abs_c
    next_scale_mag = max(term.max_abs_scale, abs(float(term.scale))) * abs_c
    eval_next = (lambda v, f=fn, k=c: k * f(v)) if const_on_left else (lambda v, f=fn, k=c: f(v) * k)
    if term.wrap == "none":
        return _AffineTerm(
            feature=term.feature,
            scale=term.scale * c_frac,
            offset=term.offset * c_frac,
            wrap="none",
            force_float=is_flt,
            is_compound=term.is_compound,
            extra_mag=next_mag,
            max_abs_scale=next_scale_mag,
            eval_fn=eval_next,
        )
    return _AffineTerm(
        feature=term.feature,
        scale=term.scale,
        offset=term.offset,
        wrap=term.wrap,
        outer_scale=term.outer_scale * c_frac,
        outer_offset=term.outer_offset * c_frac,
        force_float=is_flt,
        is_compound=term.is_compound,
        extra_mag=next_mag,
        max_abs_scale=next_scale_mag,
        eval_fn=eval_next,
    )


def _affine_div_const(term: _AffineTerm, c: Number) -> _AffineTerm:
    inv_frac = Fraction(1) / Fraction(c)
    fn = term.eval_fn
    denom_f = max(1e-300, abs(float(c)))
    next_mag = term.extra_mag / denom_f
    next_scale_mag = max(term.max_abs_scale, abs(float(term.scale))) / denom_f
    eval_next = lambda v, f=fn, k=c: f(v) / k
    if term.wrap == "none":
        return _AffineTerm(
            feature=term.feature,
            scale=term.scale * inv_frac,
            offset=term.offset * inv_frac,
            wrap="none",
            force_float=True,
            is_compound=term.is_compound,
            extra_mag=next_mag,
            max_abs_scale=next_scale_mag,
            eval_fn=eval_next,
        )
    return _AffineTerm(
        feature=term.feature,
        scale=term.scale,
        offset=term.offset,
        wrap=term.wrap,
        outer_scale=term.outer_scale * inv_frac,
        outer_offset=term.outer_offset * inv_frac,
        force_float=True,
        is_compound=term.is_compound,
        extra_mag=next_mag,
        max_abs_scale=next_scale_mag,
        eval_fn=eval_next,
    )


def _is_numerically_affine(term: _AffineTerm) -> bool:
    """Reject expressions like `(x + 1e16) - 1e16` (even inside `abs`/`int`) where IEEE-754 rounding destroys linearity."""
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


def _is_real_num(value: Any) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _float_to_ord(val: float) -> int:
    """Map every finite IEEE-754 binary64 float monotonically onto signed integers (`-0.0` -> `0`)."""
    f = 0.0 if val == 0.0 else float(val)
    bits = struct.unpack(">Q", struct.pack(">d", f))[0]
    if bits & (1 << 63):
        return -int(bits ^ (1 << 63))
    return int(bits)


def _ord_to_float(idx: int) -> float:
    """Inverse of `_float_to_ord` for finite IEEE-754 binary64 ordinals."""
    bits = ((-idx) | (1 << 63)) if idx < 0 else idx
    return struct.unpack(">d", struct.pack(">Q", bits))[0]


def _bisect_float_adjacent(
    lo_f: float,
    hi_f: float,
    pred_left: Callable[[float], bool],
) -> tuple[float, float]:
    """Binary-search IEEE-754 float64 ordinals in `<= 64` steps to exact adjacent representable floats."""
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


def _solve_affine_thresholds(term: _AffineTerm, target_const: Number) -> list[Number]:
    """Invert `term == target_const` into exact 1D thresholds (including IEEE-754 float neighbors)."""
    if not _is_finite_number(target_const) or not _is_numerically_affine(term):
        return []

    c_frac = Fraction(target_const)
    w_target = (c_frac - term.outer_offset) / term.outer_scale
    use_float = term.force_float or (type(target_const) is float)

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
            continue
        if not math.isfinite(root_f):
            continue

        if term.wrap in ("none", "abs") and (term.wrap != "abs" or w_target >= 0):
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
                    return []
                x_vertex: Fraction | None = None
                if term.wrap == "abs" and w_target > 0:
                    x_vertex = -term.offset / term.scale
                    vf_center = float(x_vertex)
                    if not math.isfinite(vf_center):
                        return []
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
                            return []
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
                        return []
                v_lo = term.eval_fn(out_lo)
                v_hi = term.eval_fn(out_hi)
                if not (_is_real_num(v_lo) and _is_real_num(v_hi)):
                    return []
                if v_lo == target_const or v_hi == target_const:
                    return []
                is_abs_vertex = term.wrap == "abs" and w_target == 0
                if is_abs_vertex:
                    if term.outer_scale > 0 and not (v_lo > target_const and v_hi > target_const):
                        return []
                    if term.outer_scale < 0 and not (v_lo < target_const and v_hi < target_const):
                        return []
                else:
                    if not ((v_lo < target_const < v_hi) or (v_hi < target_const < v_lo)):
                        return []

                swept_transitions: list[float] = []
                jump_floats: tuple[float, ...] = ()
                large_float_window = max(abs(out_lo), abs(out_hi)) >= float(1 << 53)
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
                            return []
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
                        return []
                    b1, a2 = root_f, root_f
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
                        b1, a2 = b_l, a_r
                        jump_floats = (b_l, a_r)
                    else:
                        b1, a2 = root_f, root_f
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
                    if _float_to_ord(b_1) - _float_to_ord(a_2) > 1:
                        return []
                    b1, a2 = b_1, a_2
                    if b_1 <= a_2:
                        jump_floats = (b_1, a_2)
                    elif large_float_window:
                        jump_floats = (a_2, b_1)
                    elif root_f != a_2 and root_f != b_1:
                        jump_floats = (a_2,)
            except Exception:
                return []

            # Harvest exact Python int preimages when float64 ulp >= 2 (e.g. `float(x) >= float(2**53 + 4)` or `abs(float(x) - c) >= 17.0`).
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
                                return []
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
                            return []
                        prev_vi_s = term.eval_fn(i_lo)
                        if not _is_real_num(prev_vi_s):
                            return []
                        prev_cmp_i = -1 if prev_vi_s < target_const else (0 if prev_vi_s == target_const else 1)
                        for im_s in range(i_lo + 1, i_hi + 1):
                            nxt_vi_s = term.eval_fn(im_s)
                            if not _is_real_num(nxt_vi_s):
                                return []
                            nxt_cmp_i = -1 if nxt_vi_s < target_const else (0 if nxt_vi_s == target_const else 1)
                            if nxt_cmp_i != prev_cmp_i:
                                roots.append(im_s - 1)
                                roots.append(im_s)
                            prev_cmp_i = nxt_cmp_i
                    elif is_abs_vertex:
                        v_ilo = term.eval_fn(i_lo)
                        v_ihi = term.eval_fn(i_hi)
                        if not (_is_real_num(v_ilo) and _is_real_num(v_ihi)):
                            return []
                        if v_ilo == target_const or v_ihi == target_const:
                            return []
                        i_mid_cands = (
                            int(Fraction(root_f)),
                            x_frac.numerator // x_frac.denominator,
                            -((-x_frac.numerator) // x_frac.denominator),
                        )
                        i_mid_hit: int | None = None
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
                            return []
                        strict_bracket = (v_ilo < target_const < v_ihi) or (v_ihi < target_const < v_ilo)
                        clamped_hit = (
                            (clamped_at_lo and v_ilo == target_const and v_ihi != target_const)
                            or (clamped_at_hi and v_ihi == target_const and v_ilo != target_const)
                        )
                        if not (strict_bracket or clamped_hit):
                            return []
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
                    return []

            if swept_transitions:
                for st_f in swept_transitions:
                    if math.isfinite(st_f):
                        roots.append(st_f)

            if not want_float and x_frac.denominator == 1:
                int_root = int(x_frac)
                if _is_finite_number(int_root):
                    roots.append(int_root)
                for extra_f in jump_floats:
                    if math.isfinite(extra_f) and extra_f != float(int_root):
                        roots.append(extra_f)
                continue

            roots.append(root_f)
            for extra_f in jump_floats:
                if math.isfinite(extra_f):
                    roots.append(extra_f)
            for direction in (-math.inf, math.inf):
                neighbor = math.nextafter(root_f, direction)
                if not math.isfinite(neighbor):
                    continue
                hit = False
                try:
                    if term.eval_fn(neighbor) == target_const:
                        hit = True
                except Exception:
                    pass
                if not hit and term.wrap == "none":
                    try:
                        if float(term.scale) * neighbor + float(term.offset) == float(w_target):
                            hit = True
                    except Exception:
                        pass
                if hit:
                    roots.append(neighbor)
            continue

        # `term.wrap == "int"` step transitions around integer `inner_t`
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
                return []
            v_lo_i = term.eval_fn(out_lo_i)
            v_hi_i = term.eval_fn(out_hi_i)
            if inner_t != 0 and v_lo_i == v_hi_i:
                return []
            needs_sweep_i = term.is_compound or (term.extra_mag > 2.0 * max(base_mag_i, 1e-300))
            if needs_sweep_i:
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
                    return []
            elif v_lo_i != v_hi_i:
                inc_step = v_lo_i < v_hi_i
                exact_step_target: Any = term.outer_scale * inner_t + term.outer_offset
                step_targets: tuple[Any, ...] = (exact_step_target, target_const)
                matched_step_f = False
                for st_t in step_targets:
                    if not ((v_lo_i <= st_t <= v_hi_i) if inc_step else (v_hi_i <= st_t <= v_lo_i)):
                        continue
                    matched_step_f = True
                    has_strict_f = ((v_lo_i < st_t) if inc_step else (v_lo_i > st_t)) and (
                        (v_hi_i >= st_t) if inc_step else (v_hi_i <= st_t)
                    )
                    has_incl_f = ((v_lo_i <= st_t) if inc_step else (v_lo_i >= st_t)) and (
                        (v_hi_i > st_t) if inc_step else (v_hi_i < st_t)
                    )
                    bi_check: float | None = None
                    ci_check: float | None = None
                    if has_strict_f:
                        ai, bi = _bisect_float_adjacent(
                            out_lo_i,
                            out_hi_i,
                            lambda mi, st=st_t, inc_s=inc_step: (term.eval_fn(mi) < st)
                            if inc_s
                            else (term.eval_fn(mi) > st),
                        )
                        bi_check = bi
                        for cand_bf in (ai, bi):
                            if math.isfinite(cand_bf):
                                roots.append(cand_bf)
                    if has_incl_f:
                        ci_b, di_b = _bisect_float_adjacent(
                            out_lo_i,
                            out_hi_i,
                            lambda mi, st=st_t, inc_s=inc_step: (term.eval_fn(mi) <= st)
                            if inc_s
                            else (term.eval_fn(mi) >= st),
                        )
                        ci_check = ci_b
                        for cand_bf in (ci_b, di_b):
                            if math.isfinite(cand_bf):
                                roots.append(cand_bf)
                    if (
                        bi_check is not None
                        and ci_check is not None
                        and _float_to_ord(bi_check) - _float_to_ord(ci_check) > 1
                    ):
                        return []
                if inner_t != 0 and not matched_step_f:
                    return []

            if max(abs(out_lo_i), abs(out_hi_i)) >= float(1 << 53):
                try:
                    i_lo_w = int(Fraction(out_lo_i)) - 2
                    i_hi_w = int(Fraction(out_hi_i)) + 2
                    if needs_sweep_i:
                        if i_hi_w - i_lo_w > 4096:
                            return []
                        prev_vi_w = term.eval_fn(i_lo_w)
                        for im_w in range(i_lo_w + 1, i_hi_w + 1):
                            nxt_vi_w = term.eval_fn(im_w)
                            if nxt_vi_w != prev_vi_w:
                                roots.append(im_w - 1)
                                roots.append(im_w)
                            prev_vi_w = nxt_vi_w
                    else:
                        v_ilo_w = term.eval_fn(i_lo_w)
                        v_ihi_w = term.eval_fn(i_hi_w)
                        if inner_t != 0 and v_ilo_w == v_ihi_w:
                            return []
                        if v_ilo_w != v_ihi_w:
                            inc_iw = v_ilo_w < v_ihi_w
                            exact_step_ti: Any = term.outer_scale * inner_t + term.outer_offset
                            for st_ti in (exact_step_ti, target_const):
                                if not ((v_ilo_w <= st_ti <= v_ihi_w) if inc_iw else (v_ihi_w <= st_ti <= v_ilo_w)):
                                    continue
                                ia_w, ib_w = i_lo_w, i_hi_w
                                while ib_w - ia_w > 1:
                                    im_w = (ia_w + ib_w) >> 1
                                    vim_w = term.eval_fn(im_w)
                                    if (vim_w < st_ti) if inc_iw else (vim_w > st_ti):
                                        ia_w = im_w
                                    else:
                                        ib_w = im_w
                                ic_w, id_w = i_lo_w, i_hi_w
                                while id_w - ic_w > 1:
                                    im_w = (ic_w + id_w) >> 1
                                    vim_w = term.eval_fn(im_w)
                                    if (vim_w <= st_ti) if inc_iw else (vim_w >= st_ti):
                                        ic_w = im_w
                                    else:
                                        id_w = im_w
                                for cand_iw in {ia_w, ib_w, ic_w, id_w}:
                                    roots.append(cand_iw)
                except Exception:
                    return []
        except Exception:
            return []

        if not want_float and x_frac.denominator == 1:
            int_root = int(x_frac)
            if _is_finite_number(int_root):
                roots.append(int_root)
            continue

        roots.append(root_f)
        for direction in (-math.inf, math.inf):
            neighbor = math.nextafter(root_f, direction)
            if not math.isfinite(neighbor):
                continue
            hit = False
            try:
                if term.eval_fn(neighbor) == target_const:
                    hit = True
            except Exception:
                pass
            if hit:
                roots.append(neighbor)

    # Reject mixed int/float arithmetic (e.g. `v + 2**53 == 2**53` or `3*x + c == c + 20`) that disagrees on exact `int(k)` vs `float(k)`.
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
                return []
        except Exception:
            return []

    return roots


def _unparse_compact(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return f"<ast:{type(node).__name__}@L{getattr(node, 'lineno', '?')}>"


def _block_always_terminates(stmts: Sequence[ast.stmt]) -> bool:
    for stmt in stmts:
        if isinstance(stmt, (ast.Return, ast.Raise)):
            return True
        if isinstance(stmt, ast.If) and stmt.orelse:
            if _block_always_terminates(stmt.body) and _block_always_terminates(stmt.orelse):
                return True
    return False


def _sym_item_key(item: _SymItem) -> tuple[Any, ...]:
    if isinstance(item, _ConstSym):
        return ("const", type(item.value).__name__, repr(item.value))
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
        )
    if isinstance(item, _TaintedSym):
        return ("tainted", tuple(sorted(item.features)), item.desc)
    if isinstance(item, _UnknownExternalSym):
        return ("unknown", item.desc)
    if isinstance(item, _HarvestedBoolSym):
        return ("bool_ok",)
    return ("non_feature_out",)


def _dedupe_syms(items: Sequence[_SymItem], limit: int = 32) -> tuple[_SymItem, ...]:
    out: list[_SymItem] = []
    seen: set[tuple[Any, ...]] = set()
    for item in items:
        key = _sym_item_key(item)
        if key not in seen:
            seen.add(key)
            out.append(item)
            if len(out) >= limit:
                break
    return tuple(out)


def _features_in_syms(items: Sequence[_SymItem]) -> frozenset[str]:
    feats: set[str] = set()
    for item in items:
        if isinstance(item, _AffineTerm):
            feats.add(item.feature)
        elif isinstance(item, _TaintedSym):
            feats.update(item.features)
    return frozenset(feats)


class _SymEnv:
    """Flow-sensitive symbolic environment tracking constants, affine aliases, and tainted locals."""

    def __init__(
        self,
        *,
        constants: Mapping[str, Any],
        multi_constants: Mapping[str, tuple[Any, ...]],
        bindings: Mapping[str, tuple[_SymItem, ...]],
        containers: set[str],
    ) -> None:
        self.constants: dict[str, Any] = dict(constants)
        self.multi_constants: dict[str, tuple[Any, ...]] = dict(multi_constants)
        self.bindings: dict[str, tuple[_SymItem, ...]] = dict(bindings)
        self.containers: set[str] = set(containers)

    def clone(self) -> _SymEnv:
        return _SymEnv(
            constants=self.constants,
            multi_constants=self.multi_constants,
            bindings=self.bindings,
            containers=self.containers,
        )

    def merge_from(self, other: _SymEnv) -> _SymEnv:
        merged_bindings: dict[str, tuple[_SymItem, ...]] = {}
        all_keys = set(self.bindings.keys()) | set(other.bindings.keys())
        for key in all_keys:
            left_vals = self.bindings.get(key)
            if left_vals is None:
                left_vals = self.lookup_name(key)
            right_vals = other.bindings.get(key)
            if right_vals is None:
                right_vals = other.lookup_name(key)
            combined = [*(left_vals or ()), *(right_vals or ())]
            if combined:
                merged_bindings[key] = _dedupe_syms(combined)
        return _SymEnv(
            constants=self.constants,
            multi_constants=self.multi_constants,
            bindings=merged_bindings,
            containers=self.containers | other.containers,
        )

    def lookup_name(self, name: str) -> tuple[_SymItem, ...] | None:
        if name in self.bindings:
            return self.bindings[name]
        if name in self.multi_constants:
            return tuple(_ConstSym(v) for v in self.multi_constants[name])
        if name in self.constants:
            return (_ConstSym(self.constants[name]),)
        return None


class _PythonFeatureHarvester:
    """Symbolic AST walker resolving affine expressions, multi-constants, and transitive helpers."""

    def __init__(
        self,
        helpers: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
        runtime_helpers: Mapping[str, Callable[..., Any]],
        same_file_path: Path | None,
        runtime_namespaces: Mapping[str, Any] | None = None,
    ) -> None:
        self.helpers = dict(helpers)
        self.runtime_helpers = dict(runtime_helpers)
        self.runtime_namespaces = dict(runtime_namespaces or {})
        self.same_file_path = same_file_path
        self.accumulators: dict[str, _AxisAccumulator] = {}
        self.ordered_names: list[str] = []
        self.visited_calls: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
        self.visited_helper_names: set[str] = set()
        self.call_return_cache: dict[tuple[str, tuple[tuple[str, str], ...]], tuple[_SymItem, ...]] = {}
        self.active_calls: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
        self.unharvested_conditions: list[str] = []
        self._unharvested_seen: set[str] = set()
        self.unharvested_branch_sites: set[tuple[str, int, int]] = set()
        self.none_guard_true_sites: set[tuple[str, int, int]] = set()
        self.none_guard_false_sites: set[tuple[str, int, int]] = set()
        self._current_fn_name: str = ""

    def ensure_axis(self, name: str) -> _AxisAccumulator:
        if name not in self.accumulators:
            self.accumulators[name] = _AxisAccumulator(name)
            self.ordered_names.append(name)
        return self.accumulators[name]

    def record_unharvested(self, desc: str) -> None:
        clean_desc = " ".join(desc.split())
        if clean_desc not in self._unharvested_seen:
            self._unharvested_seen.add(clean_desc)
            self.unharvested_conditions.append(clean_desc)

    def harvest_root(
        self,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        base_constants: Mapping[str, Any],
        *,
        only_first_param_container: bool = False,
    ) -> set[str]:
        param_entries = _param_entries(fn_node)
        bindings: dict[str, tuple[_SymItem, ...]] = {}
        if only_first_param_container:
            containers = {param_entries[0][0]} if param_entries else set()
            for p_name, _, _ in param_entries[1:]:
                bindings[p_name] = (_NonFeatureOutputSym(),)
        else:
            containers = _detect_container_params(
                fn_node,
                self.helpers,
                self.runtime_namespaces,
                self.same_file_path,
            )
            for p_name, p_ann, p_default in param_entries:
                if p_name not in containers:
                    bindings[p_name] = (_AffineTerm(feature=p_name),)
                    acc = self.ensure_axis(p_name)
                    acc.add_hint_from_annotation(_annotation_base_name(p_ann))
                    if p_default is not None:
                        ok, def_val = _eval_ast_literal(p_default, base_constants, self.runtime_namespaces)
                        if ok:
                            acc.add_hint_from_literal(def_val)

        local_consts, multi_consts = _collect_function_constants(
            fn_node.body,
            base_constants,
            self.runtime_namespaces,
        )
        for p_name, _, _ in param_entries:
            local_consts.pop(p_name, None)
            multi_consts.pop(p_name, None)

        env = _SymEnv(
            constants=local_consts,
            multi_constants=multi_consts,
            bindings=bindings,
            containers=set(containers),
        )
        prev_fn = self._current_fn_name
        self._current_fn_name = fn_node.name
        try:
            _, return_syms = self._walk_block(fn_node.body, env=env, is_root_policy=not only_first_param_container)
            if not only_first_param_container:
                for ret_item in return_syms:
                    if isinstance(ret_item, _TaintedSym):
                        self.record_unharvested(f"return {ret_item.desc}")
            self._audit_unvisited_ast_nodes(fn_node, set(containers))
            for h_name in sorted(self.visited_helper_names):
                h_ast = self.helpers.get(h_name)
                if h_ast is not None:
                    self._audit_unvisited_ast_nodes(h_ast, set())
        finally:
            self._current_fn_name = prev_fn
        return containers

    def _audit_unvisited_ast_nodes(
        self,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        root_containers: set[str],
    ) -> None:
        """Fail-closed safety net: record any `Compare` or container access never reached by the walker."""
        visited_cmps = getattr(self, "_visited_compare_ids", set())
        visited_exprs = getattr(self, "_visited_expr_ids", set())

        def _scan_scope(nodes: Sequence[ast.AST]) -> None:
            for node in nodes:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(node, ast.Compare) and id(node) not in visited_cmps:
                    self.record_unharvested(_unparse_compact(node))
                elif (
                    root_containers
                    and isinstance(node, ast.Subscript)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in root_containers
                    and id(node) not in visited_exprs
                ):
                    self.record_unharvested(_unparse_compact(node))
                elif (
                    root_containers
                    and isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in root_containers
                    and node.func.attr == "get"
                    and id(node) not in visited_exprs
                ):
                    self.record_unharvested(_unparse_compact(node))
                _scan_scope(list(ast.iter_child_nodes(node)))

        _scan_scope(fn_node.body)

    def _extract_affine_feature(
        self,
        expr: ast.AST,
        *,
        env: _SymEnv,
    ) -> tuple[str, Number, Number, bool] | None:
        """Return `(feature_name, scale_a, offset_b, is_int_cast)` if `expr` is single-feature affine."""
        syms = self._eval_sym_expr(expr, env=env)
        if len(syms) != 1 or not isinstance(syms[0], _AffineTerm):
            return None
        term = syms[0]
        if term.wrap not in ("none", "int"):
            return None
        eff_scale = term.outer_scale * term.scale
        eff_offset = term.outer_scale * term.offset + term.outer_offset
        a_num: Number = int(eff_scale) if (not term.force_float and eff_scale.denominator == 1) else float(eff_scale)
        b_num: Number = int(eff_offset) if (not term.force_float and eff_offset.denominator == 1) else float(eff_offset)
        return (term.feature, a_num, b_num, term.wrap == "int")

    def _classify_none_guard(self, test_expr: ast.AST, *, env: _SymEnv) -> str | None:
        """Return `'is_none'` or `'is_not_none'` when `test_expr` guards `None` on non-None axes."""
        if isinstance(test_expr, ast.UnaryOp) and isinstance(test_expr.op, ast.Not):
            inner = self._classify_none_guard(test_expr.operand, env=env.clone())
            if inner == "is_none":
                return "is_not_none"
            if inner == "is_not_none":
                return "is_none"
            return None

        if isinstance(test_expr, ast.BoolOp):
            sub_kinds = [self._classify_none_guard(v, env=env.clone()) for v in test_expr.values]
            if isinstance(test_expr.op, ast.And) and any(k == "is_none" for k in sub_kinds):
                return "is_none"
            if isinstance(test_expr.op, ast.Or) and any(k == "is_not_none" for k in sub_kinds):
                return "is_not_none"
            return None

        if isinstance(test_expr, ast.Compare) and len(test_expr.ops) == 1 and len(test_expr.comparators) == 1:
            op = test_expr.ops[0]
            if not isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
                return None
            lhs_syms = self._eval_sym_expr(test_expr.left, env=env.clone(), record_issues=False)
            rhs_syms = self._eval_sym_expr(test_expr.comparators[0], env=env.clone(), record_issues=False)
            lhs_is_none = len(lhs_syms) == 1 and isinstance(lhs_syms[0], _ConstSym) and lhs_syms[0].value is None
            rhs_is_none = len(rhs_syms) == 1 and isinstance(rhs_syms[0], _ConstSym) and rhs_syms[0].value is None
            if lhs_is_none == rhs_is_none:
                return None
            other_syms = rhs_syms if lhs_is_none else lhs_syms
            if other_syms and all(isinstance(s, _AffineTerm) and s.is_identity for s in other_syms):
                return "is_none" if isinstance(op, (ast.Is, ast.Eq)) else "is_not_none"

        return None

    def _resolve_call_target(
        self,
        func_expr: ast.AST,
        *,
        env: _SymEnv,
    ) -> tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, Callable[..., Any] | None] | None:
        if isinstance(func_expr, ast.Name):
            callee_name = func_expr.id
            if callee_name in env.containers or callee_name in env.bindings:
                return None
            if callee_name not in self.helpers and callee_name in self.runtime_helpers:
                h_fn = self.runtime_helpers[callee_name]
                if _is_codebase_function(h_fn, self.same_file_path):
                    lazy_ast = _parse_single_function_ast(h_fn)
                    if lazy_ast is not None:
                        self.helpers[callee_name] = lazy_ast
            if callee_name in self.helpers:
                return callee_name, self.helpers[callee_name], self.runtime_helpers.get(callee_name)
            return None

        if isinstance(func_expr, ast.Attribute):
            shadowed = set(env.containers) | set(env.bindings.keys())
            ok_ns, qual_name, ns_val = _resolve_namespace_attr(
                func_expr,
                self.runtime_namespaces,
                shadowed,
            )
            if not ok_ns or not _is_codebase_function(ns_val, self.same_file_path):
                return None
            live_callee = inspect.unwrap(ns_val)
            if qual_name not in self.helpers:
                parsed = _parse_single_function_ast(live_callee)
                if parsed is None:
                    return None
                self.helpers[qual_name] = parsed
                self.runtime_helpers[qual_name] = live_callee
            return qual_name, self.helpers[qual_name], self.runtime_helpers.get(qual_name, live_callee)

        return None

    def _invoke_symbolic_helper(
        self,
        callee_key: str,
        callee_node: ast.FunctionDef | ast.AsyncFunctionDef,
        callee_live: Callable[..., Any] | None,
        call_node: ast.Call,
        *,
        env: _SymEnv,
    ) -> tuple[_SymItem, ...]:
        callee_params = _param_entries(callee_node)
        bound_bindings: dict[str, tuple[_SymItem, ...]] = {}
        bound_containers: set[str] = set()
        bound_consts: dict[str, Any] = dict(env.constants)

        saved_rt_helpers = dict(self.runtime_helpers)
        saved_rt_namespaces = dict(self.runtime_namespaces)
        if callee_live is not None:
            g_dict = getattr(callee_live, "__globals__", None)
            if isinstance(g_dict, dict):
                for k_name, k_val in g_dict.items():
                    if k_name.startswith("__") and k_name.endswith("__"):
                        continue
                    if _is_literal_value(k_val):
                        bound_consts[k_name] = _normalize_runtime_constant(k_val)
                    elif inspect.isfunction(k_val):
                        self.runtime_helpers.setdefault(k_name, k_val)
                    elif _is_namespace_candidate(k_val):
                        self.runtime_namespaces.setdefault(k_name, k_val)
            try:
                c_vars = inspect.getclosurevars(callee_live)
                for k_name, k_val in {**c_vars.globals, **c_vars.nonlocals}.items():
                    if _is_literal_value(k_val):
                        bound_consts[k_name] = _normalize_runtime_constant(k_val)
                    elif inspect.isfunction(k_val):
                        self.runtime_helpers[k_name] = k_val
                    elif _is_namespace_candidate(k_val):
                        self.runtime_namespaces[k_name] = k_val
            except TypeError:
                pass

        arg_expr_by_param: dict[str, ast.AST] = {}
        for idx, arg_expr in enumerate(call_node.args):
            if idx < len(callee_params):
                arg_expr_by_param[callee_params[idx][0]] = arg_expr
        for kw in call_node.keywords:
            if kw.arg is not None:
                arg_expr_by_param[kw.arg] = kw.value

        sig_tokens: list[tuple[str, str]] = []
        for p_name, p_ann, p_default in callee_params:
            bound_consts.pop(p_name, None)
            if p_name in arg_expr_by_param:
                a_expr = arg_expr_by_param[p_name]
                if isinstance(a_expr, ast.Name) and a_expr.id in env.containers:
                    bound_containers.add(p_name)
                    sig_tokens.append((p_name, "CONTAINER"))
                else:
                    arg_syms = self._eval_sym_expr(a_expr, env=env)
                    for s_item in arg_syms:
                        if isinstance(s_item, _AffineTerm) and s_item.is_identity:
                            self.ensure_axis(s_item.feature).add_hint_from_annotation(_annotation_base_name(p_ann))
                    if len(arg_syms) == 1 and isinstance(arg_syms[0], _ConstSym):
                        bound_consts[p_name] = arg_syms[0].value
                        sig_tokens.append((p_name, f"LIT:{arg_syms[0].value!r}"))
                    else:
                        bound_bindings[p_name] = arg_syms
                        sig_tokens.append((p_name, repr(tuple(_sym_item_key(s) for s in arg_syms))))
            elif p_default is not None:
                ok_def, def_val = _eval_ast_literal(p_default, bound_consts, self.runtime_namespaces)
                if ok_def:
                    bound_consts[p_name] = def_val
                    sig_tokens.append((p_name, f"LIT:{def_val!r}"))
                else:
                    bound_bindings[p_name] = (_UnknownExternalSym(_unparse_compact(p_default)),)
                    sig_tokens.append((p_name, "UNK_DEFAULT"))

        visit_key = (callee_key, tuple(sig_tokens))
        if visit_key in self.call_return_cache:
            self.runtime_helpers = saved_rt_helpers
            self.runtime_namespaces = saved_rt_namespaces
            return self.call_return_cache[visit_key]
        if visit_key in self.active_calls:
            self.runtime_helpers = saved_rt_helpers
            self.runtime_namespaces = saved_rt_namespaces
            return (_UnknownExternalSym(f"recursive:{callee_key}"),)

        self.visited_calls.add(visit_key)
        self.visited_helper_names.add(callee_key)
        self.active_calls.add(visit_key)

        prev_fn = self._current_fn_name
        self._current_fn_name = callee_node.name
        try:
            callee_single, callee_multi = _collect_function_constants(
                callee_node.body,
                bound_consts,
                self.runtime_namespaces,
            )
            for p_name, _, _ in callee_params:
                if p_name not in bound_consts:
                    callee_single.pop(p_name, None)
                    callee_multi.pop(p_name, None)

            callee_env = _SymEnv(
                constants=callee_single,
                multi_constants=callee_multi,
                bindings=bound_bindings,
                containers=bound_containers,
            )
            saved_exc_stack = getattr(self, "_exc_env_stack", [])
            self._exc_env_stack = []
            try:
                _, ret_syms = self._walk_block(callee_node.body, env=callee_env, is_root_policy=False)
            finally:
                self._exc_env_stack = saved_exc_stack
            result_syms = ret_syms if ret_syms else (_ConstSym(None),)
            self.call_return_cache[visit_key] = result_syms
            return result_syms
        finally:
            self._current_fn_name = prev_fn
            self.active_calls.discard(visit_key)
            self.runtime_helpers = saved_rt_helpers
            self.runtime_namespaces = saved_rt_namespaces

    def _eval_sym_expr(
        self,
        expr: ast.AST | None,
        *,
        env: _SymEnv,
        record_issues: bool = True,
    ) -> tuple[_SymItem, ...]:
        if expr is None:
            return (_ConstSym(None),)
        if not hasattr(self, "_visited_expr_ids"):
            self._visited_expr_ids: set[int] = set()
        self._visited_expr_ids.add(id(expr))

        if isinstance(expr, ast.Constant):
            ok, val = _eval_ast_literal(expr, {}, None)
            if ok:
                return (_ConstSym(val),)
            return (_UnknownExternalSym(_unparse_compact(expr)),)

        if isinstance(expr, ast.NamedExpr):
            val_syms = self._eval_sym_expr(expr.value, env=env, record_issues=record_issues)
            if isinstance(expr.target, ast.Name):
                if isinstance(expr.value, ast.Name) and expr.value.id in env.containers:
                    env.containers.add(expr.target.id)
                    env.bindings.pop(expr.target.id, None)
                else:
                    env.containers.discard(expr.target.id)
                    env.bindings[expr.target.id] = val_syms
                self._record_exc_env(env)
            return val_syms

        if isinstance(expr, ast.Name):
            found = env.lookup_name(expr.id)
            if found is not None:
                return found
            if expr.id in env.containers:
                return (_TaintedSym(frozenset({"<container>"}), expr.id),)
            return (_UnknownExternalSym(expr.id),)

        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            elt_lists = [self._eval_sym_expr(e, env=env, record_issues=record_issues) for e in expr.elts]
            if all(len(lst) == 1 and isinstance(lst[0], _ConstSym) for lst in elt_lists):
                vals = [lst[0].value for lst in elt_lists]  # type: ignore[union-attr]
                if isinstance(expr, ast.Set):
                    vals.sort(key=lambda x: (str(type(x).__name__), repr(x)))
                return (_ConstSym(tuple(vals)),)
            dep_feats: set[str] = set()
            for lst in elt_lists:
                dep_feats.update(_features_in_syms(lst))
            if dep_feats:
                return (_TaintedSym(frozenset(dep_feats), _unparse_compact(expr)),)
            return (_UnknownExternalSym(_unparse_compact(expr)),)

        if isinstance(expr, ast.Subscript):
            if isinstance(expr.value, ast.Name) and expr.value.id in env.containers:
                slice_syms = self._eval_sym_expr(expr.slice, env=env, record_issues=record_issues)
                out_sub: list[_SymItem] = []
                for s_item in slice_syms:
                    if isinstance(s_item, _ConstSym) and type(s_item.value) is str and s_item.value.strip():
                        self.ensure_axis(s_item.value)
                        out_sub.append(_AffineTerm(feature=s_item.value))
                    else:
                        out_sub.append(_TaintedSym(frozenset({"<container>"}), _unparse_compact(expr)))
                return _dedupe_syms(out_sub)

            val_syms = self._eval_sym_expr(expr.value, env=env, record_issues=record_issues)
            slc_syms = self._eval_sym_expr(expr.slice, env=env, record_issues=record_issues)
            dep_sub = _features_in_syms(val_syms) | _features_in_syms(slc_syms)
            if dep_sub:
                return (_TaintedSym(dep_sub, _unparse_compact(expr)),)
            return (_UnknownExternalSym(_unparse_compact(expr)),)

        if isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id in env.containers:
                if expr.attr not in ("get", "keys", "values", "items", "copy"):
                    self.ensure_axis(expr.attr)
                    return (_AffineTerm(feature=expr.attr),)
            shadowed = set(env.containers) | set(env.bindings.keys())
            ok_ns, _, ns_val = _resolve_namespace_attr(expr, self.runtime_namespaces, shadowed)
            if ok_ns and _is_literal_value(ns_val):
                return (_ConstSym(_normalize_runtime_constant(ns_val)),)
            base_syms = self._eval_sym_expr(expr.value, env=env, record_issues=record_issues)
            dep_attr = _features_in_syms(base_syms)
            if dep_attr:
                return (_TaintedSym(dep_attr, _unparse_compact(expr)),)
            return (_UnknownExternalSym(_unparse_compact(expr)),)

        if isinstance(expr, ast.UnaryOp):
            if isinstance(expr.op, ast.Not):
                if record_issues:
                    ok_cond = self._walk_condition(expr.operand, env=env)
                    if ok_cond:
                        return (_HarvestedBoolSym(),)
                    op_syms = self._eval_sym_expr(expr.operand, env=env.clone(), record_issues=False)
                    return (_TaintedSym(_features_in_syms(op_syms) or frozenset({"<cond>"}), _unparse_compact(expr)),)
                op_syms = self._eval_sym_expr(expr.operand, env=env, record_issues=False)
                dep_n = _features_in_syms(op_syms)
                return (_TaintedSym(dep_n, _unparse_compact(expr)),) if dep_n else (_HarvestedBoolSym(),)

            op_syms = self._eval_sym_expr(expr.operand, env=env, record_issues=record_issues)
            out_un: list[_SymItem] = []
            for item in op_syms:
                if isinstance(expr.op, (ast.UAdd, ast.USub)):
                    if isinstance(item, _ConstSym) and _is_finite_number(item.value):
                        res = -item.value if isinstance(expr.op, ast.USub) else +item.value
                        if _is_finite_number(res):
                            out_un.append(_ConstSym(res))
                            continue
                    if isinstance(item, _AffineTerm):
                        self.ensure_axis(item.feature).add_hint_from_annotation("float")
                        out_un.append(_affine_negate(item) if isinstance(expr.op, ast.USub) else item)
                        continue
                if isinstance(item, (_AffineTerm, _TaintedSym)):
                    feats = frozenset({item.feature}) if isinstance(item, _AffineTerm) else item.features
                    out_un.append(_TaintedSym(feats, _unparse_compact(expr)))
                else:
                    out_un.append(_UnknownExternalSym(_unparse_compact(expr)))
            return _dedupe_syms(out_un)

        if isinstance(expr, ast.BinOp):
            left_syms = self._eval_sym_expr(expr.left, env=env, record_issues=record_issues)
            right_syms = self._eval_sym_expr(expr.right, env=env, record_issues=record_issues)
            has_str_const = any(
                isinstance(s, _ConstSym) and type(s.value) is str
                for s in (*left_syms, *right_syms)
            )
            if not has_str_const:
                for s in (*left_syms, *right_syms):
                    if isinstance(s, _AffineTerm):
                        self.ensure_axis(s.feature).add_hint_from_annotation("float")

            if len(left_syms) * len(right_syms) > 32:
                dep_many = _features_in_syms(left_syms) | _features_in_syms(right_syms)
                if dep_many:
                    return (_TaintedSym(dep_many, _unparse_compact(expr)),)
                return (_UnknownExternalSym(_unparse_compact(expr)),)

            out_bin: list[_SymItem] = []
            for ls in left_syms:
                for rs in right_syms:
                    if isinstance(ls, _ConstSym) and isinstance(rs, _ConstSym):
                        ok_c, val_c = _eval_binary_arith(expr.op, ls.value, rs.value)
                        if ok_c:
                            out_bin.append(_ConstSym(val_c))
                            continue
                    if isinstance(ls, _AffineTerm) and isinstance(rs, _ConstSym) and _is_finite_number(rs.value):
                        c_val = rs.value
                        if isinstance(expr.op, ast.Add):
                            out_bin.append(_affine_add_const(ls, c_val))
                            continue
                        if isinstance(expr.op, ast.Sub):
                            out_bin.append(_affine_add_const(ls, -c_val))
                            continue
                        if isinstance(expr.op, ast.Mult):
                            if c_val == 0:
                                out_bin.append(_ConstSym(0.0 if type(c_val) is float or ls.force_float else 0))
                            else:
                                out_bin.append(_affine_mul_const(ls, c_val))
                            continue
                        if isinstance(expr.op, ast.Div) and c_val != 0:
                            out_bin.append(_affine_div_const(ls, c_val))
                            continue
                    if isinstance(ls, _ConstSym) and _is_finite_number(ls.value) and isinstance(rs, _AffineTerm):
                        c_val = ls.value
                        if isinstance(expr.op, ast.Add):
                            out_bin.append(_affine_add_const(rs, c_val, const_on_left=True))
                            continue
                        if isinstance(expr.op, ast.Sub):
                            neg_r = _affine_negate(rs)
                            out_bin.append(_affine_add_const(neg_r, c_val, const_on_left=True))
                            continue
                        if isinstance(expr.op, ast.Mult):
                            if c_val == 0:
                                out_bin.append(_ConstSym(0.0 if type(c_val) is float or rs.force_float else 0))
                            else:
                                out_bin.append(_affine_mul_const(rs, c_val, const_on_left=True))
                            continue
                    if (
                        isinstance(ls, _AffineTerm)
                        and isinstance(rs, _AffineTerm)
                        and ls.feature == rs.feature
                        and ls.wrap == "none"
                        and rs.wrap == "none"
                        and isinstance(expr.op, (ast.Add, ast.Sub))
                    ):
                        comb_scale = ls.scale + rs.scale if isinstance(expr.op, ast.Add) else ls.scale - rs.scale
                        comb_off = ls.offset + rs.offset if isinstance(expr.op, ast.Add) else ls.offset - rs.offset
                        is_flt = ls.force_float or rs.force_float
                        if comb_scale == 0:
                            out_bin.append(_TaintedSym(frozenset({ls.feature}), _unparse_compact(expr)))
                        else:
                            lf, rf = ls.eval_fn, rs.eval_fn
                            comb_fn = (
                                (lambda v, a=lf, b=rf: a(v) + b(v))
                                if isinstance(expr.op, ast.Add)
                                else (lambda v, a=lf, b=rf: a(v) - b(v))
                            )
                            comb_mag = (
                                ls.extra_mag
                                + rs.extra_mag
                                + abs(float(ls.offset))
                                + abs(float(rs.offset))
                            )
                            comb_max_scale = (
                                max(ls.max_abs_scale, abs(float(ls.scale)))
                                + max(rs.max_abs_scale, abs(float(rs.scale)))
                            )
                            out_bin.append(
                                _AffineTerm(
                                    feature=ls.feature,
                                    scale=comb_scale,
                                    offset=comb_off,
                                    wrap="none",
                                    force_float=is_flt or abs(comb_scale) != 1,
                                    is_compound=True,
                                    extra_mag=comb_mag,
                                    max_abs_scale=comb_max_scale,
                                    eval_fn=comb_fn,
                                )
                            )
                        continue

                    pair_feats = _features_in_syms((ls, rs))
                    if pair_feats:
                        out_bin.append(_TaintedSym(pair_feats, _unparse_compact(expr)))
                    else:
                        out_bin.append(_UnknownExternalSym(_unparse_compact(expr)))
            return _dedupe_syms(out_bin)

        if isinstance(expr, ast.Compare):
            if record_issues:
                ok_cmp = self._eval_compare_condition(expr, env=env)
                if ok_cmp:
                    return (_HarvestedBoolSym(),)
                operands = [expr.left, *expr.comparators]
                dep_c: set[str] = set()
                for opnd in operands:
                    dep_c.update(_features_in_syms(self._eval_sym_expr(opnd, env=env.clone(), record_issues=False)))
                return (_TaintedSym(frozenset(dep_c) or frozenset({"<compare>"}), _unparse_compact(expr)),)
            return (_HarvestedBoolSym(),)

        if isinstance(expr, ast.BoolOp):
            is_or = isinstance(expr.op, ast.Or)
            all_ok = True
            dep_b: set[str] = set()
            collected_b: list[_SymItem] = []
            last_idx = len(expr.values) - 1
            for idx_v, val in enumerate(expr.values):
                sub_env = env if idx_v == 0 else env.clone()
                if record_issues and idx_v < last_idx:
                    if not self._walk_condition(val, env=sub_env.clone()):
                        all_ok = False
                v_syms = self._eval_sym_expr(val, env=sub_env, record_issues=record_issues)
                if any(isinstance(s, _TaintedSym) for s in v_syms):
                    dep_b.update(_features_in_syms(v_syms))
                if idx_v > 0:
                    merged_b = env.merge_from(sub_env)
                    env.bindings = merged_b.bindings
                    env.containers = merged_b.containers
                if len(v_syms) == 1 and isinstance(v_syms[0], _ConstSym):
                    c_truth = bool(v_syms[0].value)
                    if (is_or and c_truth) or ((not is_or) and (not c_truth)):
                        collected_b.append(v_syms[0])
                        for rem_val in expr.values[idx_v + 1 :]:
                            self._eval_sym_expr(rem_val, env=env.clone(), record_issues=False)
                        break
                    if idx_v == last_idx:
                        collected_b.append(v_syms[0])
                    continue
                collected_b.extend(v_syms)
            self._record_exc_env(env)
            if record_issues and not all_ok:
                for val in expr.values:
                    dep_b.update(_features_in_syms(self._eval_sym_expr(val, env=env.clone(), record_issues=False)))
                return (_TaintedSym(frozenset(dep_b) or frozenset({"<boolop>"}), _unparse_compact(expr)),)
            return _dedupe_syms(collected_b) if collected_b else (_HarvestedBoolSym(),)

        if isinstance(expr, ast.IfExp):
            test_syms = self._eval_sym_expr(expr.test, env=env.clone(), record_issues=False)
            if record_issues:
                cond_ok = self._walk_condition(expr.test, env=env)
            else:
                self._eval_sym_expr(expr.test, env=env, record_issues=False)
                cond_ok = True
            body_env = env.clone()
            else_env = env.clone()
            body_syms = self._eval_sym_expr(expr.body, env=body_env, record_issues=record_issues)
            else_syms = self._eval_sym_expr(expr.orelse, env=else_env, record_issues=record_issues)
            if len(test_syms) == 1 and isinstance(test_syms[0], _ConstSym):
                chosen_env = body_env if bool(test_syms[0].value) else else_env
                chosen_syms = body_syms if bool(test_syms[0].value) else else_syms
                env.bindings = chosen_env.bindings
                env.containers = chosen_env.containers
                self._record_exc_env(env)
                return chosen_syms
            merged_if = body_env.merge_from(else_env)
            env.bindings = merged_if.bindings
            env.containers = merged_if.containers
            self._record_exc_env(env)
            if not cond_ok:
                test_feats = _features_in_syms(test_syms)
                all_feats = test_feats | _features_in_syms(body_syms) | _features_in_syms(else_syms)
                return (_TaintedSym(all_feats or frozenset({"<ifexp>"}), _unparse_compact(expr)),)
            return _dedupe_syms([*body_syms, *else_syms])

        if isinstance(expr, ast.Call):
            return self._eval_call_expr(expr, env=env, record_issues=record_issues)

        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            return self._eval_comprehension_expr(expr, env=env, record_issues=record_issues)

        dep_any: set[str] = set()
        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.expr):
                dep_any.update(_features_in_syms(self._eval_sym_expr(child, env=env, record_issues=record_issues)))
        if dep_any:
            return (_TaintedSym(frozenset(dep_any), _unparse_compact(expr)),)
        return (_UnknownExternalSym(_unparse_compact(expr)),)

    def _eval_comprehension_expr(
        self,
        expr: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp,
        *,
        env: _SymEnv,
        record_issues: bool = True,
    ) -> tuple[_SymItem, ...]:
        comp_targets = {t_name for gen in expr.generators for t_name in _extract_target_names(gen.target)}
        first_iter_syms: tuple[_SymItem, ...] | None = None
        if expr.generators:
            first_iter_syms = self._eval_sym_expr(expr.generators[0].iter, env=env, record_issues=record_issues)
        comp_env = env.clone()
        comp_ok = True
        dep_comp: set[str] = set()
        for g_idx, gen in enumerate(expr.generators):
            iter_syms = (
                first_iter_syms
                if g_idx == 0 and first_iter_syms is not None
                else self._eval_sym_expr(gen.iter, env=comp_env, record_issues=record_issues)
            )
            iter_feats = _features_in_syms(iter_syms)
            dep_comp.update(iter_feats)

            bound_const = False
            if (
                len(iter_syms) == 1
                and isinstance(iter_syms[0], _ConstSym)
                and isinstance(iter_syms[0].value, (tuple, list, set, frozenset))
                and 0 < len(iter_syms[0].value) <= 64
            ):
                seq_items = list(iter_syms[0].value)
                if isinstance(gen.target, ast.Name) and all(_is_literal_value(v) for v in seq_items):
                    comp_env.bindings[gen.target.id] = _dedupe_syms([_ConstSym(v) for v in seq_items])
                    bound_const = True
                elif isinstance(gen.target, (ast.Tuple, ast.List)) and all(
                    isinstance(el, ast.Name) for el in gen.target.elts
                ):
                    arity = len(gen.target.elts)
                    if all(
                        isinstance(row, (tuple, list))
                        and len(row) == arity
                        and all(_is_literal_value(cell) for cell in row)
                        for row in seq_items
                    ):
                        for col_idx, el_node in enumerate(gen.target.elts):
                            assert isinstance(el_node, ast.Name)
                            comp_env.bindings[el_node.id] = _dedupe_syms(
                                [_ConstSym(row[col_idx]) for row in seq_items]
                            )
                        bound_const = True

            if not bound_const:
                for t_name in _extract_target_names(gen.target):
                    comp_env.bindings[t_name] = (
                        (_TaintedSym(iter_feats, t_name),)
                        if iter_feats
                        else (_UnknownExternalSym(t_name),)
                    )

            for if_clause in gen.ifs:
                if record_issues and not self._walk_condition(if_clause, env=comp_env):
                    comp_ok = False
                dep_comp.update(_features_in_syms(self._eval_sym_expr(if_clause, env=comp_env.clone(), record_issues=False)))

        elt_feats: set[str] = set()
        if isinstance(expr, ast.DictComp):
            k_syms = self._eval_sym_expr(expr.key, env=comp_env, record_issues=record_issues)
            v_syms = self._eval_sym_expr(expr.value, env=comp_env, record_issues=record_issues)
            elt_feats.update(_features_in_syms(k_syms))
            elt_feats.update(_features_in_syms(v_syms))
        else:
            e_syms = self._eval_sym_expr(expr.elt, env=comp_env, record_issues=record_issues)
            elt_feats.update(_features_in_syms(e_syms))
        dep_comp.update(elt_feats)

        # Propagate PEP 572 walrus assignments inside comprehensions out to the enclosing scope.
        walrus_nodes = [
            sub_node
            for sub_node in ast.walk(expr)
            if isinstance(sub_node, ast.NamedExpr) and isinstance(sub_node.target, ast.Name)
        ]
        if walrus_nodes:
            unrolled_ok = False
            const_seqs: list[tuple[ast.AST, list[Any]]] = []
            total_iters = 1
            can_unroll = True
            for g_idx, gen in enumerate(expr.generators):
                if gen.ifs:
                    can_unroll = False
                    break
                g_syms = (
                    first_iter_syms
                    if g_idx == 0 and first_iter_syms is not None
                    else self._eval_sym_expr(gen.iter, env=env.clone(), record_issues=False)
                )
                if (
                    len(g_syms) == 1
                    and isinstance(g_syms[0], _ConstSym)
                    and isinstance(g_syms[0].value, (tuple, list))
                    and 0 < len(g_syms[0].value) <= 32
                    and all(_is_literal_value(v) for v in g_syms[0].value)
                ):
                    seq_v = list(g_syms[0].value)
                    total_iters *= len(seq_v)
                    if total_iters > 32:
                        can_unroll = False
                        break
                    const_seqs.append((gen.target, seq_v))
                else:
                    can_unroll = False
                    break

            if can_unroll and const_seqs:
                run_env = env.clone()

                def _bind_const_target(tgt: ast.AST, val: Any) -> bool:
                    if isinstance(tgt, ast.Name):
                        run_env.bindings[tgt.id] = (_ConstSym(val),)
                        return True
                    if (
                        isinstance(tgt, (ast.Tuple, ast.List))
                        and isinstance(val, (tuple, list))
                        and len(tgt.elts) == len(val)
                    ):
                        return all(_bind_const_target(e_t, e_v) for e_t, e_v in zip(tgt.elts, val))
                    return False

                def _step_gen(level: int) -> bool:
                    if level == len(const_seqs):
                        if isinstance(expr, ast.DictComp):
                            self._eval_sym_expr(expr.key, env=run_env, record_issues=record_issues)
                            self._eval_sym_expr(expr.value, env=run_env, record_issues=record_issues)
                        else:
                            self._eval_sym_expr(expr.elt, env=run_env, record_issues=record_issues)
                        return True
                    tgt_node, items = const_seqs[level]
                    for item_v in items:
                        if not _bind_const_target(tgt_node, item_v):
                            return False
                        if not _step_gen(level + 1):
                            return False
                    return True

                if not isinstance(expr, ast.GeneratorExp) and _step_gen(0):
                    unrolled_ok = True
                    for w_n in walrus_nodes:
                        w_name = w_n.target.id  # type: ignore[union-attr]
                        if w_name in comp_targets:
                            continue
                        if w_name in run_env.containers:
                            env.containers.add(w_name)
                        if w_name in run_env.bindings:
                            env.bindings[w_name] = run_env.bindings[w_name]

            if not unrolled_ok:
                for sub_node in walrus_nodes:
                    w_name = sub_node.target.id  # type: ignore[union-attr]
                    if w_name in comp_targets:
                        continue
                    reads_self = any(
                        isinstance(ld, ast.Name) and ld.id == w_name and isinstance(ld.ctx, ast.Load)
                        for ld in ast.walk(sub_node.value)
                    )
                    if reads_self:
                        prev_feats = _features_in_syms(env.lookup_name(w_name) or ())
                        t_feats = frozenset(dep_comp) | prev_feats or frozenset({"<comprehension>"})
                        env.bindings[w_name] = (_TaintedSym(t_feats, w_name),)
                        continue
                    if w_name in comp_env.containers:
                        env.containers.add(w_name)
                    if w_name in comp_env.bindings:
                        prev_outer = env.lookup_name(w_name)
                        env.bindings[w_name] = (
                            _dedupe_syms([*prev_outer, *comp_env.bindings[w_name]])
                            if prev_outer is not None
                            else comp_env.bindings[w_name]
                        )
        self._record_exc_env(env)

        has_iter_or_elt_feats = bool(elt_feats) or any(
            _features_in_syms(self._eval_sym_expr(g.iter, env=env.clone(), record_issues=False))
            for g in expr.generators
        )
        if (not comp_ok) or has_iter_or_elt_feats:
            return (_TaintedSym(frozenset(dep_comp) or frozenset({"<comprehension>"}), _unparse_compact(expr)),)
        return (_UnknownExternalSym(_unparse_compact(expr)),)

    def _eval_call_expr(
        self,
        expr: ast.Call,
        *,
        env: _SymEnv,
        record_issues: bool = True,
    ) -> tuple[_SymItem, ...]:
        # 1. Container `.get("key", default)`
        if (
            isinstance(expr.func, ast.Attribute)
            and isinstance(expr.func.value, ast.Name)
            and expr.func.value.id in env.containers
            and expr.func.attr == "get"
            and len(expr.args) >= 1
            and not expr.keywords
        ):
            key_syms = self._eval_sym_expr(expr.args[0], env=env, record_issues=record_issues)
            def_syms = (
                self._eval_sym_expr(expr.args[1], env=env, record_issues=record_issues)
                if len(expr.args) >= 2
                else ()
            )
            out_get: list[_SymItem] = []
            for k_sym in key_syms:
                if isinstance(k_sym, _ConstSym) and type(k_sym.value) is str and k_sym.value.strip():
                    acc = self.ensure_axis(k_sym.value)
                    for d_sym in def_syms:
                        if isinstance(d_sym, _ConstSym):
                            acc.add_hint_from_literal(d_sym.value)
                    out_get.append(_AffineTerm(feature=k_sym.value))
                else:
                    out_get.append(_TaintedSym(frozenset({"<container>"}), _unparse_compact(expr)))
            return _dedupe_syms(out_get)

        # 2. String passthrough `.lower()`, `.upper()`, `.strip()`, etc.
        if (
            isinstance(expr.func, ast.Attribute)
            and expr.func.attr in _STRING_PASSTHROUGH_METHODS
            and not expr.args
            and not expr.keywords
        ):
            recv_syms = self._eval_sym_expr(expr.func.value, env=env, record_issues=record_issues)
            out_str: list[_SymItem] = []
            for r_sym in recv_syms:
                if isinstance(r_sym, _AffineTerm) and r_sym.is_identity:
                    self.ensure_axis(r_sym.feature).add_hint_from_annotation("str")
                    out_str.append(r_sym)
                elif isinstance(r_sym, _ConstSym) and type(r_sym.value) is str:
                    out_str.append(_ConstSym(getattr(r_sym.value, expr.func.attr)()))
                elif isinstance(r_sym, (_AffineTerm, _TaintedSym)):
                    feats = frozenset({r_sym.feature}) if isinstance(r_sym, _AffineTerm) else r_sym.features
                    out_str.append(_TaintedSym(feats, _unparse_compact(expr)))
                else:
                    out_str.append(_UnknownExternalSym(_unparse_compact(expr)))
            return _dedupe_syms(out_str)

        # 3. Builtin scalar conversions & `abs`
        if (
            isinstance(expr.func, ast.Name)
            and expr.func.id in ("bool", "int", "float", "str", "abs", "tuple", "list", "set", "frozenset")
            and len(expr.args) == 1
            and not expr.keywords
            and expr.func.id not in env.bindings
        ):
            fn_id = expr.func.id
            if fn_id in ("tuple", "list", "set", "frozenset"):
                ok_lit, lit_val = _eval_ast_literal(expr, env.constants, self.runtime_namespaces)
                if ok_lit:
                    return (_ConstSym(lit_val),)

            arg_syms = self._eval_sym_expr(expr.args[0], env=env, record_issues=record_issues)
            out_cast: list[_SymItem] = []
            for a_sym in arg_syms:
                if fn_id == "abs":
                    if isinstance(a_sym, _ConstSym) and _is_finite_number(a_sym.value):
                        out_cast.append(_ConstSym(abs(a_sym.value)))
                        continue
                    if isinstance(a_sym, _AffineTerm) and a_sym.wrap in ("none", "abs") and a_sym.outer_scale == 1 and a_sym.outer_offset == 0:
                        self.ensure_axis(a_sym.feature).add_hint_from_annotation("float")
                        fn_prev = a_sym.eval_fn
                        out_cast.append(
                            _AffineTerm(
                                feature=a_sym.feature,
                                scale=a_sym.scale,
                                offset=a_sym.offset,
                                wrap="abs",
                                force_float=a_sym.force_float,
                                is_compound=a_sym.is_compound,
                                extra_mag=a_sym.extra_mag,
                                max_abs_scale=a_sym.max_abs_scale,
                                eval_fn=lambda v, f=fn_prev: abs(f(v)),
                            )
                        )
                        continue
                elif fn_id == "int":
                    if isinstance(a_sym, _ConstSym) and _is_finite_number(a_sym.value):
                        out_cast.append(_ConstSym(int(a_sym.value)))
                        continue
                    if isinstance(a_sym, _AffineTerm) and a_sym.wrap in ("none", "int") and a_sym.outer_scale == 1 and a_sym.outer_offset == 0:
                        self.ensure_axis(a_sym.feature).add_hint_from_annotation("int")
                        fn_prev = a_sym.eval_fn
                        out_cast.append(
                            _AffineTerm(
                                feature=a_sym.feature,
                                scale=a_sym.scale,
                                offset=a_sym.offset,
                                wrap="int",
                                force_float=a_sym.force_float,
                                is_compound=a_sym.is_compound,
                                extra_mag=a_sym.extra_mag,
                                max_abs_scale=a_sym.max_abs_scale,
                                eval_fn=lambda v, f=fn_prev: int(f(v)),
                            )
                        )
                        continue
                elif fn_id == "float":
                    if isinstance(a_sym, _ConstSym) and _is_finite_number(a_sym.value):
                        f_res = float(a_sym.value)
                        if math.isfinite(f_res):
                            out_cast.append(_ConstSym(f_res))
                            continue
                    if isinstance(a_sym, _AffineTerm):
                        self.ensure_axis(a_sym.feature).add_hint_from_annotation("float")
                        fn_prev = a_sym.eval_fn
                        out_cast.append(
                            _AffineTerm(
                                feature=a_sym.feature,
                                scale=a_sym.scale,
                                offset=a_sym.offset,
                                wrap=a_sym.wrap,
                                outer_scale=a_sym.outer_scale,
                                outer_offset=a_sym.outer_offset,
                                force_float=True,
                                is_compound=a_sym.is_compound,
                                extra_mag=a_sym.extra_mag,
                                max_abs_scale=a_sym.max_abs_scale,
                                eval_fn=lambda v, f=fn_prev: float(f(v)),
                            )
                        )
                        continue
                elif fn_id == "bool":
                    if isinstance(a_sym, _ConstSym):
                        out_cast.append(_ConstSym(bool(a_sym.value)))
                        continue
                    if isinstance(a_sym, _HarvestedBoolSym):
                        out_cast.append(a_sym)
                        continue
                    if isinstance(a_sym, _AffineTerm):
                        if a_sym.is_identity:
                            self.ensure_axis(a_sym.feature).boolean_seen = True
                            out_cast.append(a_sym)
                            continue
                        b_roots = _solve_affine_thresholds(a_sym, 0)
                        if b_roots:
                            acc_b = self.ensure_axis(a_sym.feature)
                            acc_b.affine_probes.append((a_sym.eval_fn, 0))
                            for r_val in b_roots:
                                acc_b.add_value(r_val)
                            out_cast.append(_HarvestedBoolSym())
                            continue
                elif fn_id == "str":
                    if isinstance(a_sym, _ConstSym) and type(a_sym.value) in (str, int, float, bool):
                        out_cast.append(_ConstSym(str(a_sym.value)))
                        continue
                    if isinstance(a_sym, _AffineTerm) and a_sym.is_identity:
                        self.ensure_axis(a_sym.feature).add_hint_from_annotation("str")
                        out_cast.append(a_sym)
                        continue

                feats = _features_in_syms((a_sym,))
                if feats:
                    out_cast.append(_TaintedSym(feats, _unparse_compact(expr)))
                else:
                    out_cast.append(_UnknownExternalSym(_unparse_compact(expr)))
            return _dedupe_syms(out_cast)

        # 4. Known helper call (`helper(...)` or `mod.helper(...)`)
        resolved_target = self._resolve_call_target(expr.func, env=env)
        if resolved_target is not None:
            callee_key, callee_node, callee_live = resolved_target
            return self._invoke_symbolic_helper(callee_key, callee_node, callee_live, expr, env=env)

        # 5. Unknown external/method call
        dep_call: set[str] = set()
        if isinstance(expr.func, ast.Attribute):
            if isinstance(expr.func.value, ast.Name) and expr.func.value.id in env.containers:
                if expr.func.attr not in ("keys", "values", "items", "copy"):
                    dep_call.add("<container>")
            else:
                dep_call.update(
                    _features_in_syms(self._eval_sym_expr(expr.func.value, env=env, record_issues=record_issues))
                )
        for arg in expr.args:
            if isinstance(arg, ast.Name) and arg.id in env.containers:
                dep_call.add("<container>")
            else:
                dep_call.update(_features_in_syms(self._eval_sym_expr(arg, env=env, record_issues=record_issues)))
        for kw in expr.keywords:
            if isinstance(kw.value, ast.Name) and kw.value.id in env.containers:
                dep_call.add("<container>")
            else:
                dep_call.update(_features_in_syms(self._eval_sym_expr(kw.value, env=env, record_issues=record_issues)))

        if dep_call:
            return (_TaintedSym(frozenset(dep_call), _unparse_compact(expr)),)
        return (_UnknownExternalSym(_unparse_compact(expr)),)

    def _walk_condition(self, test_expr: ast.AST, *, env: _SymEnv) -> bool:
        """Harvest thresholds from a boolean condition; return False and log if unharvested."""
        if isinstance(test_expr, ast.UnaryOp) and isinstance(test_expr.op, ast.Not):
            return self._walk_condition(test_expr.operand, env=env)

        if isinstance(test_expr, ast.BoolOp):
            all_ok = True
            for idx_v, val in enumerate(test_expr.values):
                sub_env = env if idx_v == 0 else env.clone()
                if not self._walk_condition(val, env=sub_env):
                    all_ok = False
                if idx_v > 0:
                    merged_b = env.merge_from(sub_env)
                    env.bindings = merged_b.bindings
                    env.containers = merged_b.containers
            return all_ok

        if isinstance(test_expr, ast.Compare):
            return self._eval_compare_condition(test_expr, env=env)

        if isinstance(test_expr, ast.IfExp):
            t_syms = self._eval_sym_expr(test_expr.test, env=env.clone(), record_issues=False)
            c_ok = self._walk_condition(test_expr.test, env=env)
            b_env = env.clone()
            e_env = env.clone()
            b_ok = self._walk_condition(test_expr.body, env=b_env)
            e_ok = self._walk_condition(test_expr.orelse, env=e_env)
            if len(t_syms) == 1 and isinstance(t_syms[0], _ConstSym):
                chosen_env = b_env if bool(t_syms[0].value) else e_env
                env.bindings = chosen_env.bindings
                env.containers = chosen_env.containers
            else:
                merged_ie = b_env.merge_from(e_env)
                env.bindings = merged_ie.bindings
                env.containers = merged_ie.containers
            return c_ok and b_ok and e_ok

        syms = self._eval_sym_expr(test_expr, env=env, record_issues=True)
        cond_ok = True
        for item in syms:
            if isinstance(item, (_ConstSym, _HarvestedBoolSym, _NonFeatureOutputSym, _UnknownExternalSym)):
                continue
            if isinstance(item, _AffineTerm):
                if item.is_identity:
                    self.ensure_axis(item.feature).boolean_seen = True
                else:
                    c_roots = _solve_affine_thresholds(item, 0)
                    if not c_roots:
                        cond_ok = False
                        self.record_unharvested(_unparse_compact(test_expr))
                    else:
                        acc_c = self.ensure_axis(item.feature)
                        acc_c.affine_probes.append((item.eval_fn, 0))
                        for root in c_roots:
                            acc_c.add_value(root)
                continue
            if isinstance(item, _TaintedSym):
                cond_ok = False
                self.record_unharvested(_unparse_compact(test_expr))
        return cond_ok

    def _eval_compare_condition(self, cmp_node: ast.Compare, *, env: _SymEnv) -> bool:
        if not hasattr(self, "_visited_compare_ids"):
            self._visited_compare_ids: set[int] = set()
        self._visited_compare_ids.add(id(cmp_node))
        operands = [cmp_node.left, *cmp_node.comparators]
        all_ok = True
        prev_node = operands[0]
        prev_syms = self._eval_sym_expr(prev_node, env=env)
        chain_env = env
        for idx_op, (op, rhs_node) in enumerate(zip(cmp_node.ops, operands[1:])):
            step_env = env if idx_op == 0 else chain_env.clone()
            is_ctx_in = (
                isinstance(op, (ast.In, ast.NotIn))
                and isinstance(rhs_node, ast.Name)
                and rhs_node.id in step_env.containers
            )
            rhs_syms = () if is_ctx_in else self._eval_sym_expr(rhs_node, env=step_env)
            if not self._record_comparison_pair(
                prev_node,
                op,
                rhs_node,
                env=step_env,
                pre_lhs_syms=prev_syms,
                pre_rhs_syms=None if is_ctx_in else rhs_syms,
            ):
                all_ok = False
            if idx_op > 0:
                merged_c = env.merge_from(step_env)
                env.bindings = merged_c.bindings
                env.containers = merged_c.containers
                chain_env = step_env
            else:
                chain_env = env
            prev_node = rhs_node
            prev_syms = rhs_syms
        return all_ok

    def _record_comparison_pair(
        self,
        lhs: ast.AST,
        op: ast.cmpop,
        rhs: ast.AST,
        *,
        env: _SymEnv,
        pre_lhs_syms: tuple[_SymItem, ...] | None = None,
        pre_rhs_syms: tuple[_SymItem, ...] | None = None,
    ) -> bool:
        pair_desc = f"{_unparse_compact(lhs)} {self._cmp_op_symbol(op)} {_unparse_compact(rhs)}"

        # 1. `"key" in ctx` membership check on container dict.
        if isinstance(op, (ast.In, ast.NotIn)) and isinstance(rhs, ast.Name) and rhs.id in env.containers:
            lhs_syms = pre_lhs_syms if pre_lhs_syms is not None else self._eval_sym_expr(lhs, env=env)
            ok_in_ctx = True
            for k_sym in lhs_syms:
                if isinstance(k_sym, _ConstSym) and type(k_sym.value) is str and k_sym.value.strip():
                    self.ensure_axis(k_sym.value)
                elif isinstance(k_sym, (_AffineTerm, _TaintedSym)):
                    ok_in_ctx = False
            if not ok_in_ctx:
                self.record_unharvested(pair_desc)
            return ok_in_ctx

        lhs_syms = pre_lhs_syms if pre_lhs_syms is not None else self._eval_sym_expr(lhs, env=env)
        rhs_syms = pre_rhs_syms if pre_rhs_syms is not None else self._eval_sym_expr(rhs, env=env)

        # If neither side touches any policy feature, nothing to harvest and no unharvested feature split.
        if not (_features_in_syms(lhs_syms) or _features_in_syms(rhs_syms)):
            return True

        # If either side is already tainted, fail closed immediately.
        if any(isinstance(s, _TaintedSym) for s in (*lhs_syms, *rhs_syms)):
            self.record_unharvested(pair_desc)
            return False

        # Add numeric hints for ordering comparisons between two features before flagging multi-feature split.
        if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            for s in (*lhs_syms, *rhs_syms):
                if isinstance(s, _AffineTerm):
                    self.ensure_axis(s.feature).add_hint_from_annotation("float")

        for ls in lhs_syms:
            for rs in rhs_syms:
                if not self._harvest_single_sym_pair(ls, op, rs):
                    self.record_unharvested(pair_desc)
                    return False
        return True

    def _harvest_single_sym_pair(self, ls: _SymItem, op: ast.cmpop, rs: _SymItem) -> bool:
        if not (_features_in_syms((ls,)) or _features_in_syms((rs,))):
            return True
        if isinstance(ls, _TaintedSym) or isinstance(rs, _TaintedSym):
            return False
        if isinstance(ls, (_UnknownExternalSym, _HarvestedBoolSym)) or isinstance(
            rs, (_UnknownExternalSym, _HarvestedBoolSym)
        ):
            return False

        # Membership: `term in const_collection`
        if isinstance(op, (ast.In, ast.NotIn)):
            if isinstance(ls, _ConstSym) and not isinstance(rs, _ConstSym):
                return False
            if isinstance(ls, _AffineTerm) and isinstance(rs, _ConstSym):
                if not isinstance(rs.value, (tuple, list, set, frozenset)):
                    return False
                for member in rs.value:
                    if not self._apply_affine_vs_scalar(ls, ast.Eq(), member):
                        return False
                return True
            return False

        # Affine vs Constant
        if isinstance(ls, _AffineTerm) and isinstance(rs, _ConstSym):
            return self._apply_affine_vs_scalar(ls, op, rs.value)
        if isinstance(ls, _ConstSym) and isinstance(rs, _AffineTerm):
            return self._apply_affine_vs_scalar(rs, self._flip_cmp_op(op), ls.value)

        # Affine vs Affine on the SAME feature (`2 * x > x + 5`)
        if isinstance(ls, _AffineTerm) and isinstance(rs, _AffineTerm):
            if ls.feature != rs.feature:
                return False
            if ls.wrap != "none" or rs.wrap != "none":
                return False
            if not (_is_numerically_affine(ls) and _is_numerically_affine(rs)):
                return False
            diff_scale = ls.scale - rs.scale
            diff_offset = ls.offset - rs.offset
            diff_mag = (
                ls.extra_mag
                + rs.extra_mag
                + abs(float(ls.offset))
                + abs(float(rs.offset))
            )
            diff_max_scale = (
                max(ls.max_abs_scale, abs(float(ls.scale)))
                + max(rs.max_abs_scale, abs(float(rs.scale)))
            )
            diff_term = _AffineTerm(
                feature=ls.feature,
                scale=diff_scale,
                offset=diff_offset,
                wrap="none",
                force_float=ls.force_float or rs.force_float or abs(diff_scale) != 1,
                is_compound=True,
                extra_mag=diff_mag,
                max_abs_scale=diff_max_scale,
                eval_fn=lambda v, a=ls.eval_fn, b=rs.eval_fn: a(v) - b(v),
            )
            if not _is_numerically_affine(diff_term):
                return False
            if diff_scale == 0:
                return False
            diff_roots = _solve_affine_thresholds(diff_term, 0)
            if not diff_roots:
                return False
            acc_d = self.ensure_axis(ls.feature)
            acc_d.affine_probes.append((diff_term.eval_fn, 0))
            for root in diff_roots:
                acc_d.add_value(root)
            return True

        return False

    def _apply_affine_vs_scalar(self, term: _AffineTerm, op: ast.cmpop, scalar: Any) -> bool:
        if scalar is None:
            if term.is_identity and isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
                self.ensure_axis(term.feature)
                return True
            return False

        if type(scalar) is bool:
            if term.is_identity and isinstance(op, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)):
                self.ensure_axis(term.feature).boolean_seen = True
                return True
            return False

        if type(scalar) is str:
            if term.is_identity and isinstance(op, (ast.Eq, ast.NotEq)):
                self.ensure_axis(term.feature).add_value(scalar)
                return True
            return False

        if _is_finite_number(scalar):
            if isinstance(op, (ast.Is, ast.IsNot)):
                return False
            acc = self.ensure_axis(term.feature)
            acc.add_hint_from_annotation("float" if type(scalar) is float else "int")
            acc.affine_probes.append((term.eval_fn, scalar))
            roots = _solve_affine_thresholds(term, scalar)
            for root in roots:
                acc.add_value(root)
            return bool(roots)

        return False

    @staticmethod
    def _flip_cmp_op(op: ast.cmpop) -> ast.cmpop:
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
    def _cmp_op_symbol(op: ast.cmpop) -> str:
        mapping = {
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
        return mapping.get(type(op), "?")

    def _assign_target_in_env(self, target: ast.AST, value_expr: ast.AST, *, env: _SymEnv) -> None:
        if isinstance(target, ast.Name):
            if isinstance(value_expr, ast.Name) and value_expr.id in env.containers:
                env.containers.add(target.id)
                env.bindings.pop(target.id, None)
                return
            env.containers.discard(target.id)
            val_syms = self._eval_sym_expr(value_expr, env=env)
            env.bindings[target.id] = val_syms
            return

        if (
            isinstance(target, (ast.Tuple, ast.List))
            and isinstance(value_expr, (ast.Tuple, ast.List))
            and len(target.elts) == len(value_expr.elts)
            and not any(isinstance(e, ast.Starred) for e in target.elts)
            and not any(isinstance(e, ast.Starred) for e in value_expr.elts)
        ):
            for t_elt, v_elt in zip(target.elts, value_expr.elts):
                self._assign_target_in_env(t_elt, v_elt, env=env)
            return

        val_syms = self._eval_sym_expr(value_expr, env=env)
        dep_feats = _features_in_syms(val_syms)
        sym_out: _SymItem = (
            _TaintedSym(dep_feats, _unparse_compact(value_expr))
            if dep_feats
            else _UnknownExternalSym(_unparse_compact(value_expr))
        )
        for name in _extract_target_names(target):
            env.containers.discard(name)
            env.bindings[name] = (sym_out,)

    def _record_exc_env(self, env: _SymEnv) -> None:
        stack = getattr(self, "_exc_env_stack", None)
        if not stack:
            return
        for idx in range(len(stack)):
            stack[idx] = stack[idx].merge_from(env)

    def _walk_block(
        self,
        stmts: Sequence[ast.stmt],
        *,
        env: _SymEnv,
        is_root_policy: bool = False,
    ) -> tuple[_SymEnv, tuple[_SymItem, ...]]:
        curr_env = env
        self._record_exc_env(curr_env)
        returns: list[_SymItem] = []

        for stmt in stmts:
            self._record_exc_env(curr_env)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.helpers.setdefault(stmt.name, stmt)
                continue

            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    self._assign_target_in_env(target, stmt.value, env=curr_env)
                self._record_exc_env(curr_env)
                continue

            if isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    self._assign_target_in_env(stmt.target, stmt.value, env=curr_env)
                    if isinstance(stmt.target, ast.Name):
                        ann_name = _annotation_base_name(stmt.annotation)
                        for s_item in curr_env.bindings.get(stmt.target.id, ()):
                            if isinstance(s_item, _AffineTerm) and s_item.is_identity:
                                self.ensure_axis(s_item.feature).add_hint_from_annotation(ann_name)
                    self._record_exc_env(curr_env)
                continue

            if isinstance(stmt, ast.AugAssign):
                rhs_syms = self._eval_sym_expr(stmt.value, env=curr_env)
                for name in _extract_target_names(stmt.target):
                    prev_syms = curr_env.lookup_name(name) or (_UnknownExternalSym(name),)
                    bin_expr = ast.BinOp(left=ast.Name(id=name, ctx=ast.Load()), op=stmt.op, right=stmt.value)
                    temp_env = curr_env.clone()
                    temp_env.bindings[name] = prev_syms
                    new_syms = self._eval_sym_expr(bin_expr, env=temp_env)
                    if not new_syms:
                        dep = _features_in_syms(prev_syms) | _features_in_syms(rhs_syms)
                        new_syms = (
                            (_TaintedSym(dep, _unparse_compact(stmt)),)
                            if dep
                            else (_UnknownExternalSym(_unparse_compact(stmt)),)
                        )
                    curr_env.bindings[name] = new_syms
                self._record_exc_env(curr_env)
                continue

            if isinstance(stmt, ast.If):
                site = (self._current_fn_name, stmt.lineno, stmt.col_offset)
                none_kind = self._classify_none_guard(stmt.test, env=curr_env.clone())
                if none_kind == "is_none":
                    self.none_guard_true_sites.add(site)
                elif none_kind == "is_not_none":
                    self.none_guard_false_sites.add(site)

                cond_ok = self._walk_condition(stmt.test, env=curr_env)
                if not cond_ok:
                    self.unharvested_branch_sites.add(site)

                true_env, true_rets = self._walk_block(
                    stmt.body,
                    env=curr_env.clone(),
                    is_root_policy=is_root_policy,
                )
                false_env, false_rets = self._walk_block(
                    stmt.orelse,
                    env=curr_env.clone(),
                    is_root_policy=is_root_policy,
                )
                returns.extend(true_rets)
                returns.extend(false_rets)

                true_term = _block_always_terminates(stmt.body)
                false_term = bool(stmt.orelse) and _block_always_terminates(stmt.orelse)
                if true_term and not false_term:
                    curr_env = false_env
                elif false_term and not true_term:
                    curr_env = true_env
                elif not (true_term and false_term):
                    curr_env = true_env.merge_from(false_env)
                continue

            if isinstance(stmt, ast.Match):
                m_site = (self._current_fn_name, stmt.lineno, stmt.col_offset)
                subj_syms = self._eval_sym_expr(stmt.subject, env=curr_env)
                subj_feats: list[str] = []
                subj_ok = True
                for s_item in subj_syms:
                    if isinstance(s_item, _AffineTerm) and s_item.is_identity:
                        subj_feats.append(s_item.feature)
                    elif isinstance(s_item, (_AffineTerm, _TaintedSym)):
                        subj_ok = False
                if not subj_ok:
                    self.record_unharvested(f"match {_unparse_compact(stmt.subject)}")
                    self.unharvested_branch_sites.add(m_site)

                merged_match_env: _SymEnv | None = None
                has_wildcard = False
                for case in stmt.cases:
                    if isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None and case.guard is None:
                        has_wildcard = True
                    for feat_name in subj_feats:
                        if not self._extract_match_pattern_literals(feat_name, case.pattern, curr_env):
                            self.record_unharvested(f"match {_unparse_compact(stmt.subject)}")
                            self.unharvested_branch_sites.add(m_site)
                    case_env = curr_env.clone()
                    for cap_name in _extract_pattern_names(case.pattern):
                        case_env.bindings[cap_name] = subj_syms
                    if case.guard is not None:
                        if not self._walk_condition(case.guard, env=case_env):
                            self.unharvested_branch_sites.add(m_site)
                    out_case_env, case_rets = self._walk_block(
                        case.body,
                        env=case_env,
                        is_root_policy=is_root_policy,
                    )
                    returns.extend(case_rets)
                    if not _block_always_terminates(case.body):
                        merged_match_env = (
                            out_case_env
                            if merged_match_env is None
                            else merged_match_env.merge_from(out_case_env)
                        )
                if merged_match_env is not None:
                    curr_env = merged_match_env if has_wildcard else curr_env.merge_from(merged_match_env)
                continue

            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                iter_syms = self._eval_sym_expr(stmt.iter, env=curr_env)
                loop_env = curr_env.clone()
                if (
                    len(iter_syms) == 1
                    and isinstance(iter_syms[0], _ConstSym)
                    and isinstance(iter_syms[0].value, tuple)
                    and len(iter_syms[0].value) <= 32
                    and isinstance(stmt.target, ast.Name)
                ):
                    elem_syms = tuple(_ConstSym(v) for v in iter_syms[0].value)
                    if elem_syms:
                        loop_env.bindings[stmt.target.id] = _dedupe_syms(elem_syms)
                else:
                    dep_iter = _features_in_syms(iter_syms)
                    t_sym: _SymItem = (
                        _TaintedSym(dep_iter, _unparse_compact(stmt.iter))
                        if dep_iter
                        else _UnknownExternalSym(_unparse_compact(stmt.iter))
                    )
                    for t_name in _extract_target_names(stmt.target):
                        loop_env.bindings[t_name] = (t_sym,)
                # Mark variables mutated in loop body before walking body so conditions don't assume pre-loop constant.
                _, body_multi = _collect_function_constants(stmt.body, {}, self.runtime_namespaces)
                for mut_node in ast.walk(ast.Module(body=list(stmt.body), type_ignores=[])):
                    if isinstance(mut_node, ast.AugAssign):
                        for m_name in _extract_target_names(mut_node.target):
                            prev_m = loop_env.lookup_name(m_name) or ()
                            dep_m = _features_in_syms(prev_m)
                            loop_env.bindings[m_name] = (
                                (_TaintedSym(dep_m, m_name),) if dep_m else (_UnknownExternalSym(m_name),)
                            )
                    elif isinstance(mut_node, ast.Assign):
                        for tgt in mut_node.targets:
                            for m_name in _extract_target_names(tgt):
                                if m_name in body_multi:
                                    loop_env.bindings[m_name] = tuple(_ConstSym(v) for v in body_multi[m_name])
                out_loop_env, loop_rets = self._walk_block(
                    stmt.body,
                    env=loop_env,
                    is_root_policy=is_root_policy,
                )
                _, orelse_rets = self._walk_block(
                    stmt.orelse,
                    env=curr_env.clone(),
                    is_root_policy=is_root_policy,
                )
                returns.extend(loop_rets)
                returns.extend(orelse_rets)
                curr_env = curr_env.merge_from(out_loop_env)
                continue

            if isinstance(stmt, ast.While):
                w_site = (self._current_fn_name, stmt.lineno, stmt.col_offset)
                w_env = curr_env.clone()
                for mut_node in ast.walk(ast.Module(body=list(stmt.body), type_ignores=[])):
                    if isinstance(mut_node, (ast.Assign, ast.AugAssign)):
                        targets = mut_node.targets if isinstance(mut_node, ast.Assign) else [mut_node.target]
                        for tgt in targets:
                            for m_name in _extract_target_names(tgt):
                                prev_m = w_env.lookup_name(m_name) or ()
                                dep_m = _features_in_syms(prev_m)
                                w_env.bindings[m_name] = (
                                    (_TaintedSym(dep_m, m_name),) if dep_m else (_UnknownExternalSym(m_name),)
                                )
                if not self._walk_condition(stmt.test, env=w_env):
                    self.unharvested_branch_sites.add(w_site)
                out_w_env, w_rets = self._walk_block(
                    stmt.body,
                    env=w_env,
                    is_root_policy=is_root_policy,
                )
                _, wo_rets = self._walk_block(
                    stmt.orelse,
                    env=curr_env.clone(),
                    is_root_policy=is_root_policy,
                )
                returns.extend(w_rets)
                returns.extend(wo_rets)
                curr_env = curr_env.merge_from(out_w_env)
                continue

            if isinstance(stmt, ast.Return):
                ret_vals = self._eval_sym_expr(stmt.value, env=curr_env)
                returns.extend(ret_vals)
                continue

            if isinstance(stmt, ast.Expr):
                self._eval_sym_expr(stmt.value, env=curr_env)
                continue

            try_types: tuple[type, ...] = (ast.Try, *((ast.TryStar,) if hasattr(ast, "TryStar") else ()))
            if isinstance(stmt, try_types):
                if not hasattr(self, "_exc_env_stack"):
                    self._exc_env_stack: list[_SymEnv] = []
                self._exc_env_stack.append(curr_env.clone())
                try:
                    try_env, sub_rets = self._walk_block(
                        stmt.body,
                        env=curr_env.clone(),
                        is_root_policy=is_root_policy,
                    )
                    returns.extend(sub_rets)
                    self._record_exc_env(try_env)
                finally:
                    mid_try_env = self._exc_env_stack.pop()
                merged_try = mid_try_env.clone()
                if stmt.finalbody:
                    self._exc_env_stack.append(mid_try_env.clone())
                try:
                    for handler in stmt.handlers:
                        h_env = mid_try_env.clone()
                        if handler.type is not None:
                            self._eval_sym_expr(handler.type, env=h_env)
                        if isinstance(handler.name, str) and handler.name:
                            h_env.bindings[handler.name] = (_UnknownExternalSym(handler.name),)
                        h_out, h_rets = self._walk_block(
                            handler.body,
                            env=h_env,
                            is_root_policy=is_root_policy,
                        )
                        returns.extend(h_rets)
                        merged_try = merged_try.merge_from(h_out)
                    if stmt.orelse:
                        o_out, o_rets = self._walk_block(
                            stmt.orelse,
                            env=try_env.clone(),
                            is_root_policy=is_root_policy,
                        )
                        returns.extend(o_rets)
                        merged_try = merged_try.merge_from(o_out)
                finally:
                    if stmt.finalbody:
                        post_handler_exc_env = self._exc_env_stack.pop()
                        merged_try = merged_try.merge_from(post_handler_exc_env)
                if stmt.finalbody:
                    f_out, f_rets = self._walk_block(
                        stmt.finalbody,
                        env=merged_try.clone(),
                        is_root_policy=is_root_policy,
                    )
                    returns.extend(f_rets)
                    merged_try = merged_try.merge_from(f_out)
                curr_env = merged_try
                continue

            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.stmt):
                    sub_env, sub_rets = self._walk_block(
                        [child],
                        env=curr_env.clone(),
                        is_root_policy=is_root_policy,
                    )
                    returns.extend(sub_rets)
                    curr_env = curr_env.merge_from(sub_env)
                elif isinstance(child, ast.expr):
                    self._eval_sym_expr(child, env=curr_env)

        return curr_env, _dedupe_syms(returns)

    def _extract_match_pattern_literals(
        self,
        feat: str,
        pattern: ast.pattern,
        env: _SymEnv,
    ) -> bool:
        if isinstance(pattern, ast.MatchValue):
            ok, vals = _eval_ast_literal_set(
                pattern.value,
                env.constants,
                env.multi_constants,
                self.runtime_namespaces,
            )
            if ok:
                for val in vals:
                    self.ensure_axis(feat).add_value(val)
                return True
            return False
        if isinstance(pattern, ast.MatchSingleton):
            self.ensure_axis(feat).add_value(pattern.value)
            return True
        if isinstance(pattern, ast.MatchOr):
            return all(self._extract_match_pattern_literals(feat, sub, env) for sub in pattern.patterns)
        if isinstance(pattern, ast.MatchAs):
            if pattern.pattern is None:
                return True
            return self._extract_match_pattern_literals(feat, pattern.pattern, env)
        return False


def harvest_python_cell_space(
    fn_or_source: Callable[..., Any] | str,
    *,
    fn_name: str | None = None,
    extra_axes: Sequence[FeatureAxis] = (),
    max_cells: int = 100_000,
) -> tuple[CellSpace, tuple[HarvestedAxis, ...]]:
    """Harvest a complete finite CellSpace from a Python decision function or source string."""
    if type(max_cells) is not int or max_cells < 1:
        raise ValueError("max_cells must be a positive integer")

    target_node, scope_consts, helper_asts, runtime_helpers, runtime_namespaces, src_path = _locate_callable_context(
        fn_or_source,
        fn_name,
    )
    harvester = _PythonFeatureHarvester(helper_asts, runtime_helpers, src_path, runtime_namespaces)
    harvester.harvest_root(target_node, scope_consts)
    return _build_axes_from_accumulators(
        harvester.ordered_names,
        harvester.accumulators,
        extra_axes,
        max_cells,
    )


def _strip_c_style_comments(source: str) -> str:
    """Remove // and /* ... */ comments while preserving string literals."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch in ('"', "'", "`"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = source[i]
                out.append(c)
                if c == "\\" and quote != "`" and i + 1 < n:
                    i += 1
                    out.append(source[i])
                elif c == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_polyglot_for_headers(source: str, *, norm_lang: str) -> tuple[str, set[str]]:
    """Remove C-style and range `for` loop headers and return loop counter variable names."""
    loop_vars: set[str] = set()
    for inc_m in re.finditer(r"\b([A-Za-z_]\w*)\s*(?:\+\+|--)|(?:\+\+|--)\s*([A-Za-z_]\w*)\b", source):
        var_tok = inc_m.group(1) or inc_m.group(2)
        if var_tok and var_tok not in _JS_GO_KEYWORDS:
            loop_vars.add(var_tok)

    out: list[str] = []
    i = 0
    n = len(source)
    for_re = re.compile(r"\bfor\b")

    while i < n:
        m = for_re.search(source, i)
        if m is None:
            out.append(source[i:])
            break
        start = m.start()
        # Ensure `for` is not inside a string literal by scanning quotes from `i` to `start`.
        in_quote: str | None = None
        k = i
        while k < start:
            ch = source[k]
            if in_quote is not None:
                if ch == "\\" and in_quote != "`" and k + 1 < start:
                    k += 2
                    continue
                if ch == in_quote:
                    in_quote = None
            elif ch in ('"', "'", "`"):
                in_quote = ch
            k += 1
        if in_quote is not None:
            out.append(source[i : m.end()])
            i = m.end()
            continue

        out.append(source[i:start])
        j = m.end()
        while j < n and source[j].isspace():
            if source[j] == "\n":
                out.append("\n")
            j += 1

        if norm_lang == "js" and j < n and source[j] == "(":
            depth = 1
            j += 1
            header_chars: list[str] = []
            q_char: str | None = None
            while j < n and depth > 0:
                c = source[j]
                if c == "\n":
                    out.append("\n")
                header_chars.append(c)
                if q_char is not None:
                    if c == "\\" and q_char != "`" and j + 1 < n:
                        j += 1
                        header_chars.append(source[j])
                    elif c == q_char:
                        q_char = None
                else:
                    if c in ('"', "'", "`"):
                        q_char = c
                    elif c == "(":
                        depth += 1
                    elif c == ")":
                        depth -= 1
                j += 1
            header = "".join(header_chars[:-1]) if header_chars else ""
            for vm in re.finditer(r"\b(?:let|var|const)\s+([A-Za-z_]\w*)", header):
                loop_vars.add(vm.group(1))
            for vm in re.finditer(r"(?:^|[,;])\s*([A-Za-z_]\w*)\s*(?:=|\bin\b|\bof\b)", header):
                if vm.group(1) not in _JS_GO_KEYWORDS:
                    loop_vars.add(vm.group(1))
            out.append(" ")
            i = j
            continue

        if norm_lang == "go":
            header_chars = []
            q_char = None
            paren_depth = 0
            while j < n:
                c = source[j]
                if q_char is not None:
                    header_chars.append(c)
                    if c == "\\" and q_char != "`" and j + 1 < n:
                        j += 1
                        header_chars.append(source[j])
                    elif c == q_char:
                        q_char = None
                else:
                    if c in ('"', "'", "`"):
                        q_char = c
                        header_chars.append(c)
                    elif c == "(":
                        paren_depth += 1
                        header_chars.append(c)
                    elif c == ")":
                        paren_depth = max(0, paren_depth - 1)
                        header_chars.append(c)
                    elif c == "{" and paren_depth == 0:
                        break
                    else:
                        if c == "\n":
                            out.append("\n")
                        header_chars.append(c)
                j += 1
            header = "".join(header_chars)
            init_part = header.split(";", 1)[0] if ";" in header else header
            if ":=" in init_part or "range" in init_part or ";" in header:
                lhs_part = init_part.split(":=", 1)[0].split("=", 1)[0]
                for vm in re.finditer(r"\b([A-Za-z_]\w*)\b", lhs_part):
                    tok = vm.group(1)
                    if tok != "_" and tok not in _JS_GO_KEYWORDS:
                        loop_vars.add(tok)
            out.append(" ")
            i = j
            continue

        out.append("for ")
        i = j

    return "".join(out), loop_vars


def _parse_polyglot_scalar(token: str, const_map: Mapping[str, Any]) -> tuple[bool, Any]:
    tok = token.strip()
    if not tok:
        return False, None
    if tok in ("true", "false"):
        return True, tok == "true"
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'", "`"):
        return True, tok[1:-1]
    if re.fullmatch(r"[+-]?\d(?:_?\d)*", tok):
        return True, int(tok.replace("_", ""))
    if re.fullmatch(
        r"[+-]?(?:\d(?:_?\d)*\.(?:\d(?:_?\d)*)?|\.\d(?:_?\d)*)(?:[eE][+-]?\d(?:_?\d)*)?|[+-]?\d(?:_?\d)*[eE][+-]?\d(?:_?\d)*",
        tok,
    ):
        fval = float(tok.replace("_", ""))
        if math.isfinite(fval):
            return True, fval
    if tok in const_map:
        return True, const_map[tok]
    return False, None


def _eval_polyglot_const_expr(raw_expr: str, const_map: Mapping[str, Any]) -> tuple[bool, Any]:
    """Evaluate a Go/JS literal or compile-time constant arithmetic expression safely."""
    expr = raw_expr.strip()
    if not expr:
        return False, None

    ok_s, val_s = _parse_polyglot_scalar(expr, const_map)
    if ok_s:
        return True, val_s

    # Reject function calls, indexing, member access, or unsupported operators.
    if "//" in expr or "**" in expr or "[" in expr or "]" in expr:
        return False, None

    try:
        parsed = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False, None

    def _eval_node(node: ast.AST) -> tuple[bool, Any]:
        if isinstance(node, ast.Constant):
            if type(node.value) in (int, float) and _is_finite_number(node.value):
                return True, node.value
            if type(node.value) in (str, bool):
                return True, node.value
            return False, None
        if isinstance(node, ast.Name):
            if node.id in ("true", "false"):
                return True, node.id == "true"
            if node.id in const_map:
                return True, const_map[node.id]
            return False, None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            ok_u, val_u = _eval_node(node.operand)
            if ok_u and _is_finite_number(val_u):
                res_u = -val_u if isinstance(node.op, ast.USub) else +val_u
                if _is_finite_number(res_u):
                    return True, res_u
            return False, None
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod)):
            ok_l, left = _eval_node(node.left)
            if not ok_l or not _is_finite_number(left):
                return False, None
            ok_r, right = _eval_node(node.right)
            if not ok_r or not _is_finite_number(right):
                return False, None
            if isinstance(node.op, ast.Div):
                if right == 0:
                    return False, None
                if type(left) is int and type(right) is int and left % right == 0:
                    return True, left // right
                res_d = left / right
                return (True, res_d) if _is_finite_number(res_d) else (False, None)
            return _eval_binary_arith(node.op, left, right)
        return False, None

    return _eval_node(parsed.body)


def _normalize_polyglot_feature(
    raw_expr: str,
    *,
    container_names: set[str],
    aliases: Mapping[str, str],
    excluded_identifiers: set[str],
) -> str | None:
    expr = raw_expr.strip()
    while expr.startswith("(") and expr.endswith(")"):
        inner = expr[1:-1].strip()
        # Only strip outer parens if they stay balanced throughout `inner`.
        depth = 0
        balanced = True
        for ch in inner:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth < 0:
                    balanced = False
                    break
        if not balanced or depth != 0:
            break
        expr = inner

    # Strip common JS/Go zero-arg string helper methods like `.toLowerCase()`, `.trim()`.
    expr = re.sub(r"\.(?:toLowerCase|toUpperCase|trim)\(\s*\)$", "", expr).strip()

    # Never accept function or method call expressions as feature names.
    if "(" in expr or ")" in expr:
        return None

    # Subscript form: ctx["urgency"] or ctx['urgency']
    sub_match = re.fullmatch(r"([A-Za-z_]\w*)\[\s*([\"'`])([^\"'`]+)\2\s*\]", expr)
    if sub_match:
        container_names.add(sub_match.group(1))
        return sub_match.group(3)

    # Attribute form: req.Urgency or ctx.urgency
    attr_match = re.fullmatch(r"([A-Za-z_]\w*)\.([A-Za-z_]\w*)", expr)
    if attr_match:
        base, field_name = attr_match.group(1), attr_match.group(2)
        if field_name not in ("length", "len"):
            container_names.add(base)
            return field_name

    # Plain identifier
    if re.fullmatch(r"[A-Za-z_]\w*", expr) and expr not in _JS_GO_KEYWORDS:
        if expr in container_names or expr in excluded_identifiers:
            return None
        return aliases.get(expr, expr)

    return None


def _iter_polyglot_comparisons(source: str) -> list[tuple[str, str, str]]:
    """Extract `(lhs, op, rhs)` comparison triples preserving full arithmetic/call RHS & LHS spans."""
    results: list[tuple[str, str, str]] = []
    op_re = re.compile(r"===|!==|==|!=|<=|>=|<|>")
    n = len(source)

    # Mask string literals with spaces of identical length so operators inside quotes are skipped.
    masked_chars = list(source)
    idx = 0
    while idx < n:
        ch = source[idx]
        if ch in ('"', "'", "`"):
            quote = ch
            idx += 1
            while idx < n:
                c = source[idx]
                if c == "\\" and quote != "`" and idx + 1 < n:
                    masked_chars[idx] = " "
                    masked_chars[idx + 1] = " "
                    idx += 2
                    continue
                if c == quote:
                    idx += 1
                    break
                if c != "\n":
                    masked_chars[idx] = " "
                idx += 1
            continue
        idx += 1
    masked = "".join(masked_chars)

    for m in op_re.finditer(masked):
        op_start, op_end = m.start(), m.end()
        op_tok = source[op_start:op_end]
        # Skip JS arrow `=>`, Go channel `<-`, bitshifts `<<` / `>>`.
        if op_tok == ">" and op_start > 0 and source[op_start - 1] in ("=", "-"):
            continue
        if op_tok == "<" and op_end < n and source[op_end] in ("-", "<"):
            continue
        if op_tok == "<" and op_start > 0 and source[op_start - 1] == "<":
            continue
        if op_tok == ">" and (
            (op_start > 0 and source[op_start - 1] == ">") or (op_end < n and source[op_end] == ">")
        ):
            continue

        # Scan LHS backward up to clause boundary.
        p_depth = 0
        b_depth = 0
        l_pos = op_start - 1
        while l_pos >= 0:
            mc = masked[l_pos]
            if mc in (")", "]"):
                if mc == ")":
                    p_depth += 1
                else:
                    b_depth += 1
                l_pos -= 1
                continue
            if mc in ("(", "["):
                if mc == "(":
                    if p_depth == 0:
                        break
                    p_depth -= 1
                else:
                    if b_depth == 0:
                        break
                    b_depth -= 1
                l_pos -= 1
                continue
            if p_depth == 0 and b_depth == 0:
                if mc in (";", "{", "}", ",", "?", ":", "\n", "="):
                    break
                if mc == "!" and not (l_pos + 1 < op_start and masked[l_pos + 1] == "="):
                    break
                if mc in ("&", "|") and l_pos > 0 and masked[l_pos - 1] == mc:
                    break
            l_pos -= 1
        lhs_raw = source[l_pos + 1 : op_start].strip()
        lhs_raw = re.sub(r"^(?:return|if|case|else)\b\s*", "", lhs_raw).strip()

        # Scan RHS forward up to clause boundary at paren/bracket depth 0.
        p_depth = 0
        b_depth = 0
        r_pos = op_end
        while r_pos < n:
            mc = masked[r_pos]
            if mc == "(":
                p_depth += 1
                r_pos += 1
                continue
            if mc == "[":
                b_depth += 1
                r_pos += 1
                continue
            if mc == ")":
                if p_depth == 0:
                    break
                p_depth -= 1
                r_pos += 1
                continue
            if mc == "]":
                if b_depth == 0:
                    break
                b_depth -= 1
                r_pos += 1
                continue
            if p_depth == 0 and b_depth == 0:
                if mc in (";", "{", "}", ",", "?", ":", "\n"):
                    break
                if mc in ("&", "|") and r_pos + 1 < n and masked[r_pos + 1] == mc:
                    break
                if op_re.match(masked, r_pos):
                    break
            r_pos += 1
        rhs_raw = source[op_end:r_pos].strip()

        if lhs_raw and rhs_raw:
            results.append((lhs_raw, op_tok, rhs_raw))

    return results


def harvest_polyglot_thresholds(
    source: str,
    *,
    language: str,
    max_cells: int = 100_000,
) -> tuple[CellSpace, tuple[HarvestedAxis, ...]]:
    """Zero-dependency lexer/parser harvester for Go and JavaScript/TypeScript policies."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string")
    if type(max_cells) is not int or max_cells < 1:
        raise ValueError("max_cells must be a positive integer")
    if not isinstance(language, str):
        raise ValueError("language must be 'go' or 'js'")

    lang = language.strip().lower()
    if lang in ("go", "golang"):
        norm_lang = "go"
    elif lang in ("js", "javascript", "ts", "typescript"):
        norm_lang = "js"
    else:
        raise ValueError(f"unsupported language {language!r}; expected 'go' or 'js'")

    clean_no_comments = _strip_c_style_comments(source)
    clean, loop_vars = _strip_polyglot_for_headers(clean_no_comments, norm_lang=norm_lang)

    accumulators: dict[str, _AxisAccumulator] = {}
    ordered_names: list[str] = []
    container_names: set[str] = set()
    const_map: dict[str, Any] = {}
    aliases: dict[str, str] = {}
    declared_params: set[str] = set()
    non_feature_locals: set[str] = set(loop_vars)

    def ensure(name: str) -> _AxisAccumulator:
        if name not in accumulators:
            accumulators[name] = _AxisAccumulator(name)
            ordered_names.append(name)
        return accumulators[name]

    # 1. Extract literal and constant-arithmetic declarations.
    if norm_lang == "go":
        for m in re.finditer(
            r"\bconst\s+([A-Za-z_]\w*)\s*(?:[A-Za-z_]\w*\s*)?=\s*([^\n;]+)",
            clean,
        ):
            ok, val = _eval_polyglot_const_expr(m.group(2), const_map)
            if ok:
                const_map[m.group(1)] = val
        for block_m in re.finditer(r"\bconst\s*\(([^)]*)\)", clean, re.DOTALL):
            for line_m in re.finditer(
                r"^\s*([A-Za-z_]\w*)\s*(?:[A-Za-z_]\w*\s*)?=\s*([^\n;]+)",
                block_m.group(1),
                re.MULTILINE,
            ):
                ok, val = _eval_polyglot_const_expr(line_m.group(2), const_map)
                if ok:
                    const_map[line_m.group(1)] = val
    else:
        for m in re.finditer(
            r"\b(?:const|let|var)\s+([A-Za-z_]\w*)\s*(?::\s*[^=\n]+)?=\s*([^;\n]+)",
            clean,
        ):
            name_tok, val_tok = m.group(1), m.group(2).strip()
            ok, val = _eval_polyglot_const_expr(val_tok, const_map)
            if ok:
                const_map[name_tok] = val

    # 2. Pre-scan container prefixes (`req.Field`, `ctx["field"]`) and local aliases (`u := req.Urgency`).
    for m in re.finditer(r"([A-Za-z_]\w*)\[\s*([\"'`])([^\"'`]+)\2\s*\]", clean):
        container_names.add(m.group(1))
    for m in re.finditer(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)(?!\s*\()", clean):
        if m.group(2) not in ("includes", "toLowerCase", "toUpperCase", "trim", "length"):
            container_names.add(m.group(1))

    # 3. Inspect function parameter declarations for typed scalars before filtering locals.
    if norm_lang == "go":
        sig_match = re.search(r"\bfunc\s+(?:\([^)]*\)\s*)?[A-Za-z_]\w*\s*\(([^)]*)\)", clean)
        if sig_match:
            for part in sig_match.group(1).split(","):
                tokens = part.strip().split()
                if len(tokens) >= 2:
                    p_name, p_type = tokens[0], tokens[-1]
                    declared_params.add(p_name)
                    if p_name not in container_names and not p_type.startswith("map["):
                        if p_type == "bool":
                            ensure(p_name).boolean_seen = True
                        elif p_type in ("int", "int32", "int64", "float32", "float64", "uint"):
                            ensure(p_name).add_hint_from_annotation("float" if "float" in p_type else "int")
                        elif p_type == "string":
                            ensure(p_name).add_hint_from_annotation("str")
        for idiom_name in ("ok", "err"):
            if idiom_name not in declared_params:
                non_feature_locals.add(idiom_name)
    else:
        sig_match = re.search(r"\bfunction\s+[A-Za-z_]\w*\s*\(([^)]*)\)|\(([^)]*)\)\s*=>", clean)
        if sig_match:
            raw_params = (sig_match.group(1) or sig_match.group(2) or "").strip()
            if raw_params.startswith("{") and raw_params.endswith("}"):
                raw_params = raw_params[1:-1]
            for part in raw_params.split(","):
                seg = part.strip()
                if not seg:
                    continue
                name_m = re.match(r"^([A-Za-z_]\w*)", seg)
                if name_m:
                    declared_params.add(name_m.group(1))
                ts_match = re.match(r"^([A-Za-z_]\w*)\s*(?:\?:\s*|:\s*)(number|string|boolean)", seg)
                if ts_match and ts_match.group(1) not in container_names:
                    p_name, p_ts = ts_match.group(1), ts_match.group(2)
                    ann = {"number": "float", "string": "str", "boolean": "bool"}[p_ts]
                    if ann == "bool":
                        ensure(p_name).boolean_seen = True
                    else:
                        ensure(p_name).add_hint_from_annotation(ann)
                def_match = re.match(r"^([A-Za-z_]\w*)\s*=\s*(true|false)\b", seg)
                if def_match and def_match.group(1) not in container_names:
                    ensure(def_match.group(1)).boolean_seen = True

    if norm_lang == "go":
        # Multi-value short declarations (`val, ok := ...`, `res, err := ...`) are local bindings, not input axes.
        for multi_m in re.finditer(r"\b([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)+)\s*:=", clean):
            for tok in multi_m.group(1).split(","):
                t_clean = tok.strip()
                if t_clean and t_clean != "_" and t_clean not in declared_params:
                    non_feature_locals.add(t_clean)

        for assign_m in re.finditer(r"(?<![,\w])\b([A-Za-z_]\w*)\s*:=\s*([^\n;]+)", clean):
            local_var, rhs_expr = assign_m.group(1), assign_m.group(2).strip()
            if local_var in non_feature_locals:
                continue
            ok_c, val_c = _eval_polyglot_const_expr(rhs_expr, const_map)
            if ok_c:
                const_map[local_var] = val_c
                continue
            feat = _normalize_polyglot_feature(
                rhs_expr,
                container_names=container_names,
                aliases={},
                excluded_identifiers=non_feature_locals,
            )
            if feat is not None and (rhs_expr != feat or feat in declared_params):
                aliases[local_var] = feat
            elif local_var not in declared_params:
                non_feature_locals.add(local_var)
    else:
        for assign_m in re.finditer(r"\b(?:const|let|var)\s+([A-Za-z_]\w*)\s*(?::\s*[^=\n]+)?=\s*([^;\n]+)", clean):
            local_var, rhs_expr = assign_m.group(1), assign_m.group(2).strip()
            if local_var in const_map or local_var in non_feature_locals:
                continue
            feat = _normalize_polyglot_feature(
                rhs_expr,
                container_names=container_names,
                aliases={},
                excluded_identifiers=non_feature_locals,
            )
            if feat is not None and (rhs_expr != feat or feat in declared_params):
                aliases[local_var] = feat
            elif local_var not in declared_params:
                non_feature_locals.add(local_var)

    # 4. JS array `.includes(feature)` pattern: `["gold", "platinum"].includes(ctx.tier)`.
    if norm_lang == "js":
        for m in re.finditer(r"\[([^\]]+)\]\.includes\(\s*([^)]+?)\s*\)", clean):
            arr_body, target_expr = m.group(1), m.group(2)
            feat = _normalize_polyglot_feature(
                target_expr,
                container_names=container_names,
                aliases=aliases,
                excluded_identifiers=non_feature_locals,
            )
            if feat is not None:
                acc = ensure(feat)
                for item_tok in re.findall(
                    r"\"[^\"]*\"|'[^']*'|`[^`]*`|[+-]?\d(?:_?\d)*(?:\.\d(?:_?\d)*)?|[A-Za-z_]\w*",
                    arr_body,
                ):
                    ok, val = _parse_polyglot_scalar(item_tok, const_map)
                    if ok:
                        acc.add_value(val)

    # 5. Switch / case blocks in Go and JS/TS.
    switch_pat = (
        r"\bswitch\s+([^{]+?)\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}"
        if norm_lang == "go"
        else r"\bswitch\s*\(([^)]+)\)\s*\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}"
    )
    for m in re.finditer(switch_pat, clean, re.DOTALL):
        subj_raw, body_raw = m.group(1).strip(), m.group(2)
        if norm_lang == "go" and ";" in subj_raw:
            subj_raw = subj_raw.rsplit(";", 1)[-1].strip()
        feat = _normalize_polyglot_feature(
            subj_raw,
            container_names=container_names,
            aliases=aliases,
            excluded_identifiers=non_feature_locals,
        )
        if feat is None:
            continue
        acc = ensure(feat)
        for case_m in re.finditer(r"\bcase\s+([^:]+):", body_raw):
            case_exprs = case_m.group(1)
            for part_expr in case_exprs.split(","):
                ok, val = _eval_polyglot_const_expr(part_expr, const_map)
                if ok:
                    acc.add_value(val)

    # 6. Binary comparisons (`feat OP const_expr` and `const_expr OP feat`).
    for lhs_raw, _op_tok, rhs_raw in _iter_polyglot_comparisons(clean):
        ok_l_const, val_l = _eval_polyglot_const_expr(lhs_raw, const_map)
        ok_r_const, val_r = _eval_polyglot_const_expr(rhs_raw, const_map)

        if ok_r_const and not ok_l_const:
            feat = _normalize_polyglot_feature(
                lhs_raw,
                container_names=container_names,
                aliases=aliases,
                excluded_identifiers=non_feature_locals,
            )
            if feat is not None and feat != rhs_raw:
                ensure(feat).add_value(val_r)
        elif ok_l_const and not ok_r_const:
            feat = _normalize_polyglot_feature(
                rhs_raw,
                container_names=container_names,
                aliases=aliases,
                excluded_identifiers=non_feature_locals,
            )
            if feat is not None and feat != lhs_raw:
                ensure(feat).add_value(val_l)

    # 7. Boolean flag checks (`!flag`, `if (flag)`, `if flag {`, `&& flag`, `|| !ctx.flag`, `flag ? a : b`).
    expr_atom = (
        r"(?:[A-Za-z_]\w*(?:\[\s*[\"'`][^\"'`]+[\"'`]\s*\]"
        r"|\.(?:toLowerCase|toUpperCase|trim)\(\s*\)"
        r"|\.[A-Za-z_]\w*(?!\s*\())*)(?!\s*\()"
    )

    for m in re.finditer(rf"!\s*({expr_atom})", clean):
        feat = _normalize_polyglot_feature(
            m.group(1),
            container_names=container_names,
            aliases=aliases,
            excluded_identifiers=non_feature_locals,
        )
        if feat is not None and feat not in const_map:
            ensure(feat).boolean_seen = True

    if norm_lang == "js":
        bool_patterns = (
            rf"\bif\s*\(\s*!?\s*({expr_atom})\s*\)",
            rf"(?:\(\s*|&&\s*|\|\|\s*)!?\s*({expr_atom})\s*(?=\s*(?:\)|&&|\|\||\?))",
            rf"(?:^|[=(,:])\s*!?\s*({expr_atom})\s*\?",
        )
    else:
        bool_patterns = (
            rf"\bif\s+!?\s*({expr_atom})\s*\{{",
            rf"(?:\bif\s+|\(\s*|&&\s*|\|\|\s*)!?\s*({expr_atom})\s*(?=\s*(?:\{{|\)|&&|\|\|))",
        )

    for pat in bool_patterns:
        for m in re.finditer(pat, clean, re.MULTILINE):
            feat = _normalize_polyglot_feature(
                m.group(1),
                container_names=container_names,
                aliases=aliases,
                excluded_identifiers=non_feature_locals,
            )
            if feat is not None and feat not in const_map:
                ensure(feat).boolean_seen = True

    return _build_axes_from_accumulators(ordered_names, accumulators, (), max_cells)


def _collect_branch_body_lines(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    unharvested_sites: set[tuple[str, int, int]] | None = None,
    none_true_sites: set[tuple[str, int, int]] | None = None,
    none_false_sites: set[tuple[str, int, int]] | None = None,
) -> set[int]:
    """Fallback collector of branch body line numbers excluding unharvested and None-guard arms."""
    lines: set[int] = set()
    unharv = unharvested_sites or set()
    n_true = none_true_sites or set()
    n_false = none_false_sites or set()

    def _visit_stmts(stmts: Sequence[ast.stmt], curr_fn: str) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                site = (curr_fn, stmt.lineno, stmt.col_offset)
                if site in unharv:
                    continue
                if stmt.body and site not in n_true:
                    lines.add(stmt.body[0].lineno)
                    _visit_stmts(stmt.body, curr_fn)
                if stmt.orelse and site not in n_false:
                    if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
                        _visit_stmts(stmt.orelse, curr_fn)
                    else:
                        lines.add(stmt.orelse[0].lineno)
                        _visit_stmts(stmt.orelse, curr_fn)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _visit_stmts(stmt.body, stmt.name)
            elif isinstance(stmt, ast.Match):
                m_site = (curr_fn, stmt.lineno, stmt.col_offset)
                if m_site in unharv:
                    continue
                for case in stmt.cases:
                    if isinstance(case.pattern, ast.MatchSingleton) and case.pattern.value is None:
                        continue
                    if case.body:
                        lines.add(case.body[0].lineno)
                    _visit_stmts(case.body, curr_fn)
            else:
                for child in ast.iter_child_nodes(stmt):
                    if isinstance(child, ast.stmt):
                        _visit_stmts([child], curr_fn)

    _visit_stmts(fn_node.body, fn_node.name)
    return lines


class _NamespaceProxy:
    """Read-only attribute proxy routing instrumented helper methods on a namespace/module."""

    def __init__(self, target: Any, overrides: Mapping[str, Any]) -> None:
        self._target = target
        self._overrides = dict(overrides)

    def __getattr__(self, name: str) -> Any:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._target, name)


def _build_branch_instrumented_callable(
    live_fn: Callable[..., Any],
    target_node: ast.FunctionDef | ast.AsyncFunctionDef,
    same_file_helpers: Sequence[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, Callable[..., Any]]],
    *,
    runtime_namespaces: Mapping[str, Any],
    unharvested_sites: set[tuple[str, int, int]],
    none_true_sites: set[tuple[str, int, int]],
    none_false_sites: set[tuple[str, int, int]],
    src_path: Path | None,
) -> tuple[Callable[..., Any] | None, dict[int, int], set[int]]:
    """Compile an in-memory AST copy that records exact branch-body entries (including one-liners)."""
    if isinstance(target_node, ast.AsyncFunctionDef):
        return None, {}, set()

    branch_sites: dict[int, int] = {}
    entered_branches: set[int] = set()
    next_id = 0
    rec_name = "__xray_record_branch__"

    def _make_record_stmt(bid: int, ref_node: ast.stmt) -> ast.stmt:
        call_stmt = ast.Expr(
            value=ast.Call(
                func=ast.Name(id=rec_name, ctx=ast.Load()),
                args=[ast.Constant(value=bid)],
                keywords=[],
            )
        )
        return ast.copy_location(call_stmt, ref_node)

    def _instrument_block(stmts: list[ast.stmt], curr_fn: str, *, active: bool) -> list[ast.stmt]:
        nonlocal next_id
        out_stmts: list[ast.stmt] = []
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                site = (curr_fn, stmt.lineno, stmt.col_offset)
                sub_active = active and (site not in unharvested_sites)

                true_active = sub_active and (site not in none_true_sites)
                new_body = _instrument_block(stmt.body, curr_fn, active=true_active)
                if true_active and stmt.body:
                    bid = next_id
                    next_id += 1
                    branch_sites[bid] = stmt.body[0].lineno
                    new_body = [_make_record_stmt(bid, stmt.body[0]), *new_body]

                false_active = sub_active and (site not in none_false_sites)
                if stmt.orelse:
                    if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
                        new_orelse = _instrument_block(stmt.orelse, curr_fn, active=false_active)
                    else:
                        new_orelse = _instrument_block(stmt.orelse, curr_fn, active=false_active)
                        if false_active:
                            bid = next_id
                            next_id += 1
                            branch_sites[bid] = stmt.orelse[0].lineno
                            new_orelse = [_make_record_stmt(bid, stmt.orelse[0]), *new_orelse]
                else:
                    new_orelse = []

                stmt.body = new_body
                stmt.orelse = new_orelse
                out_stmts.append(stmt)
                continue

            if isinstance(stmt, ast.Match):
                m_site = (curr_fn, stmt.lineno, stmt.col_offset)
                m_active = active and (m_site not in unharvested_sites)
                for case in stmt.cases:
                    is_none_case = isinstance(case.pattern, ast.MatchSingleton) and case.pattern.value is None
                    c_active = m_active and not is_none_case
                    new_c_body = _instrument_block(case.body, curr_fn, active=c_active)
                    if c_active and case.body:
                        bid = next_id
                        next_id += 1
                        branch_sites[bid] = case.body[0].lineno
                        new_c_body = [_make_record_stmt(bid, case.body[0]), *new_c_body]
                    case.body = new_c_body
                out_stmts.append(stmt)
                continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stmt.body = _instrument_block(stmt.body, stmt.name, active=active)
                out_stmts.append(stmt)
                continue

            for field_name, field_val in ast.iter_fields(stmt):
                if isinstance(field_val, list) and field_val and all(isinstance(x, ast.stmt) for x in field_val):
                    setattr(stmt, field_name, _instrument_block(field_val, curr_fn, active=active))
                elif field_name == "handlers" and isinstance(field_val, list):
                    for h in field_val:
                        if isinstance(h, ast.ExceptHandler):
                            h.body = _instrument_block(h.body, curr_fn, active=active)
            out_stmts.append(stmt)
        return out_stmts

    def _strip_fn_annotations(fn_def: ast.FunctionDef) -> None:
        fn_def.decorator_list = []
        fn_def.returns = None
        for arg_group in (
            fn_def.args.posonlyargs,
            fn_def.args.args,
            fn_def.args.kwonlyargs,
        ):
            for a in arg_group:
                a.annotation = None
        if fn_def.args.vararg is not None:
            fn_def.args.vararg.annotation = None
        if fn_def.args.kwarg is not None:
            fn_def.args.kwarg.annotation = None

    instrumented_defs: list[ast.FunctionDef] = []
    redefined_names: set[str] = {target_node.name}
    ns_proxy_specs: dict[str, list[tuple[str, str]]] = {}
    for h_key, h_ast, _ in same_file_helpers:
        if not isinstance(h_ast, ast.FunctionDef):
            continue
        if "." not in h_key:
            if h_ast.name not in redefined_names:
                redefined_names.add(h_ast.name)
                h_copy = copy.deepcopy(h_ast)
                _strip_fn_annotations(h_copy)
                h_copy.body = _instrument_block(h_copy.body, h_ast.name, active=True)
                instrumented_defs.append(h_copy)
        else:
            parts = h_key.split(".")
            if len(parts) == 2 and parts[0] in runtime_namespaces:
                ns_root, attr_name = parts[0], parts[1]
                synth_name = f"__xray_ns_{ns_root}_{attr_name}__"
                if synth_name not in redefined_names:
                    redefined_names.add(synth_name)
                    h_copy = copy.deepcopy(h_ast)
                    orig_fn_name = h_copy.name
                    h_copy.name = synth_name
                    _strip_fn_annotations(h_copy)
                    h_copy.body = _instrument_block(h_copy.body, orig_fn_name, active=True)
                    instrumented_defs.append(h_copy)
                    ns_proxy_specs.setdefault(ns_root, []).append((attr_name, synth_name))

    target_copy = copy.deepcopy(target_node)
    _strip_fn_annotations(target_copy)
    target_copy.body = _instrument_block(target_copy.body, target_copy.name, active=True)
    instrumented_defs.append(target_copy)

    if not branch_sites:
        return None, {}, entered_branches

    exec_globals: dict[str, Any] = {"__xray_ns_proxy_cls__": _NamespaceProxy}
    g_dict = getattr(live_fn, "__globals__", None)
    if isinstance(g_dict, dict):
        exec_globals.update(g_dict)
    exec_globals["__xray_ns_proxy_cls__"] = _NamespaceProxy

    nonlocal_bindings: dict[str, Any] = {}
    for fn_item in [live_fn, *(h_live for _, _, h_live in same_file_helpers)]:
        try:
            cv = inspect.getclosurevars(fn_item)
            for k, v in cv.globals.items():
                exec_globals.setdefault(k, v)
            for k, v in cv.nonlocals.items():
                if k not in redefined_names and k not in ns_proxy_specs:
                    nonlocal_bindings[k] = v
        except TypeError:
            pass

    proxy_assign_stmts: list[ast.stmt] = []
    proxy_raw_args: dict[str, Any] = {}
    for ns_root, overrides in sorted(ns_proxy_specs.items()):
        raw_param = f"__xray_raw_ns_{ns_root}__"
        proxy_raw_args[raw_param] = runtime_namespaces[ns_root]
        redefined_names.add(ns_root)
        proxy_assign_stmts.append(
            ast.Assign(
                targets=[ast.Name(id=ns_root, ctx=ast.Store())],
                value=ast.Call(
                    func=ast.Name(id="__xray_ns_proxy_cls__", ctx=ast.Load()),
                    args=[
                        ast.Name(id=raw_param, ctx=ast.Load()),
                        ast.Dict(
                            keys=[ast.Constant(value=attr_n) for attr_n, _ in overrides],
                            values=[ast.Name(id=synth_n, ctx=ast.Load()) for _, synth_n in overrides],
                        ),
                    ],
                    keywords=[],
                ),
            )
        )

    nl_names = sorted(nonlocal_bindings.keys())
    raw_ns_names = sorted(proxy_raw_args.keys())
    factory_name = "__xray_factory__"
    factory_args = [
        ast.arg(arg=rec_name),
        *(ast.arg(arg=nm) for nm in nl_names),
        *(ast.arg(arg=nm) for nm in raw_ns_names),
    ]
    factory_def = ast.FunctionDef(
        name=factory_name,
        args=ast.arguments(
            posonlyargs=[],
            args=factory_args,
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[
            *instrumented_defs[:-1],
            *proxy_assign_stmts,
            instrumented_defs[-1],
            ast.Return(value=ast.Name(id=target_copy.name, ctx=ast.Load())),
        ],
        decorator_list=[],
        returns=None,
    )
    wrapper_mod = ast.Module(body=[factory_def], type_ignores=[])
    ast.fix_missing_locations(wrapper_mod)

    try:
        filename = str(src_path) if src_path is not None else "<xray_instrumented>"
        compiled = compile(
            wrapper_mod,
            filename,
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        )
        local_ns: dict[str, Any] = {}
        exec(compiled, exec_globals, local_ns)
        factory_fn = local_ns[factory_name]
        inst_fn = factory_fn(
            entered_branches.add,
            *(nonlocal_bindings[nm] for nm in nl_names),
            *(proxy_raw_args[nm] for nm in raw_ns_names),
        )
        return inst_fn, branch_sites, entered_branches
    except Exception:
        return None, {}, set()


def _collect_code_objects(code: CodeType) -> set[CodeType]:
    found = {code}
    for const in code.co_consts:
        if isinstance(const, CodeType):
            found.update(_collect_code_objects(const))
    return found


def _make_cell_adapter(
    fn: Callable[..., Any],
    *,
    axis_names: set[str],
    container_params: set[str],
) -> Callable[[Cell], Any]:
    """Adapt either `fn(cell_dict)` or `fn(**cell_dict)` to a unary `Cell` callback."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    pos_only = [p for p in params if p.kind == inspect.Parameter.POSITIONAL_ONLY]
    named = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ]
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)

    named_set = {p.name for p in named}
    required_named = {
        p.name
        for p in named
        if p.default is inspect.Parameter.empty
    }

    use_mapping_arg = False
    if len(pos_only) == 1 and not required_named:
        use_mapping_arg = True
    elif (
        len(named) == 1
        and not pos_only
        and (named[0].name in container_params or (named[0].name not in axis_names and not has_var_kw))
    ):
        use_mapping_arg = True
    elif not named and not has_var_kw and has_var_pos:
        use_mapping_arg = True

    if use_mapping_arg:
        def _call_mapping(cell: Cell) -> Any:
            return fn(_AttrCell(cell))

        return _call_mapping

    def _call_kwargs(cell: Cell) -> Any:
        if has_var_kw:
            return fn(**dict(cell))
        filtered = {k: v for k, v in cell.items() if k in named_set}
        return fn(**filtered)

    return _call_kwargs


def xray_policy_function(
    fn: Callable[..., Any],
    *,
    action_order: Sequence[str],
    monotone_specs: Sequence[MonotoneSpec] = (),
    tier0_invariant: Callable[..., Any] | None = None,
    tier0_safe_fallback: Callable[..., Any] | None = None,
    extra_axes: Sequence[FeatureAxis] = (),
    repair: bool = True,
    max_cells: int = 100_000,
) -> PolicyXRayReport:
    """Harvest finite cells, trace dead branches, prove properties, and synthesize CEGIS repair."""
    if not callable(fn):
        raise TypeError("fn must be callable")
    if type(repair) is not bool:
        raise ValueError("repair must be a bool")
    if type(max_cells) is not int or max_cells < 1:
        raise ValueError("max_cells must be a positive integer")

    live_fn = inspect.unwrap(fn)
    fn_name = getattr(live_fn, "__name__", None) or getattr(fn, "__name__", "<callable>")

    target_node, scope_consts, helper_asts, runtime_helpers, runtime_namespaces, src_path = _locate_callable_context(
        live_fn,
        None,
    )
    harvester = _PythonFeatureHarvester(helper_asts, runtime_helpers, src_path, runtime_namespaces)
    container_params = harvester.harvest_root(target_node, scope_consts)

    # Also harvest thresholds used inside `tier0_invariant` on known features or container keys.
    if tier0_invariant is not None and callable(tier0_invariant):
        try:
            inv_node, inv_consts, inv_helpers, inv_rt_helpers, inv_ns, inv_path = _locate_callable_context(
                tier0_invariant,
                None,
            )
            inv_harvester = _PythonFeatureHarvester(inv_helpers, inv_rt_helpers, inv_path, inv_ns)
            inv_harvester.harvest_root(inv_node, inv_consts, only_first_param_container=True)
            for inv_unh in inv_harvester.unharvested_conditions:
                harvester.record_unharvested(f"tier0_invariant: {inv_unh}")
            allow_new_keys = bool(container_params)
            for feat_name, inv_acc in inv_harvester.accumulators.items():
                if feat_name in harvester.accumulators or allow_new_keys:
                    dst = harvester.ensure_axis(feat_name)
                    for num in inv_acc.numeric_thresholds:
                        dst.add_value(num)
                    for s_val in inv_acc.string_values:
                        dst.add_value(s_val)
                    if inv_acc.boolean_seen:
                        dst.boolean_seen = True
                else:
                    harvester.record_unharvested(f"tier0_invariant unmodeled feature: {feat_name}")
        except (OSError, TypeError, ValueError, SyntaxError):
            harvester.record_unharvested("tier0_invariant: <uninspectable_source>")

    cell_space, harvested_axes = _build_axes_from_accumulators(
        harvester.ordered_names,
        harvester.accumulators,
        extra_axes,
        max_cells,
    )
    axis_names = {axis.name for axis in cell_space.axes}

    adapted_policy = _make_cell_adapter(
        fn,
        axis_names=axis_names,
        container_params=container_params,
    )

    adapted_fallback: Callable[[Cell], str] | None = None
    if tier0_safe_fallback is not None:
        if not callable(tier0_safe_fallback):
            raise TypeError("tier0_safe_fallback must be callable")
        fb_containers: set[str] = set()
        try:
            fb_node, _, fb_helpers, _, fb_ns, fb_path = _locate_callable_context(tier0_safe_fallback, None)
            fb_containers = _detect_container_params(fb_node, fb_helpers, fb_ns, fb_path)
        except (OSError, TypeError, ValueError, SyntaxError):
            pass
        adapted_fallback = _make_cell_adapter(
            tier0_safe_fallback,
            axis_names=axis_names,
            container_params=fb_containers,
        )

    same_file_helpers: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, Callable[..., Any]]] = []
    for h_name in sorted(harvester.visited_helper_names):
        h_live = harvester.runtime_helpers.get(h_name) or runtime_helpers.get(h_name)
        h_ast = harvester.helpers.get(h_name)
        if h_ast is None or h_live is None:
            continue
        h_file = inspect.getsourcefile(h_live)
        if src_path is not None and h_file is not None and Path(h_file).resolve() != src_path:
            continue
        same_file_helpers.append((h_name, h_ast, h_live))

    inst_fn, branch_sites, entered_branches = _build_branch_instrumented_callable(
        live_fn,
        target_node,
        same_file_helpers,
        runtime_namespaces=harvester.runtime_namespaces,
        unharvested_sites=harvester.unharvested_branch_sites,
        none_true_sites=harvester.none_guard_true_sites,
        none_false_sites=harvester.none_guard_false_sites,
        src_path=src_path,
    )
    adapted_instrumented: Callable[[Cell], Any] | None = None
    if inst_fn is not None:
        adapted_instrumented = _make_cell_adapter(
            inst_fn,
            axis_names=axis_names,
            container_params=container_params,
        )

    # Fallback line tracer only when AST branch instrumentation is unavailable.
    candidate_branch_lines: set[int] = set()
    target_codes: set[CodeType] = set()
    if adapted_instrumented is None and not branch_sites:
        candidate_branch_lines = set(
            _collect_branch_body_lines(
                target_node,
                unharvested_sites=harvester.unharvested_branch_sites,
                none_true_sites=harvester.none_guard_true_sites,
                none_false_sites=harvester.none_guard_false_sites,
            )
        )
        fn_code = getattr(live_fn, "__code__", None)
        if isinstance(fn_code, CodeType) and candidate_branch_lines:
            target_codes.update(_collect_code_objects(fn_code))
            for _, h_ast, h_live in same_file_helpers:
                h_code = getattr(h_live, "__code__", None)
                if isinstance(h_code, CodeType):
                    target_codes.update(_collect_code_objects(h_code))
                    candidate_branch_lines.update(
                        _collect_branch_body_lines(
                            h_ast,
                            unharvested_sites=harvester.unharvested_branch_sites,
                            none_true_sites=harvester.none_guard_true_sites,
                            none_false_sites=harvester.none_guard_false_sites,
                        )
                    )

    executed_lines: set[int] = set()
    initial_actions: list[Any] = []

    def _observed_policy(cell: Cell) -> str:
        if adapted_instrumented is not None:
            try:
                adapted_instrumented(cell)
            except Exception:
                pass
        result = adapted_policy(cell)
        initial_actions.append(result)
        return result

    previous_trace = sys.gettrace()

    def _line_tracer(frame: Any, event: str, arg: Any) -> Any:
        if event == "line" and frame.f_code in target_codes:
            executed_lines.add(frame.f_lineno)
        if previous_trace is not None:
            previous_trace(frame, event, arg)
        return _line_tracer

    def _global_tracer(frame: Any, event: str, arg: Any) -> Any:
        if previous_trace is not None:
            previous_trace(frame, event, arg)
        if frame.f_code in target_codes:
            executed_lines.add(frame.f_lineno)
            return _line_tracer
        return None

    use_line_trace = bool(target_codes) and adapted_instrumented is None
    if use_line_trace:
        sys.settrace(_global_tracer)
    try:
        initial_certificate = prove_policy(
            _observed_policy,
            cell_space,
            action_order=action_order,
            monotone_specs=monotone_specs,
            tier0_invariant=tier0_invariant,
        )
    finally:
        if use_line_trace:
            sys.settrace(previous_trace)

    if adapted_instrumented is not None:
        dead_branch_lines = tuple(
            sorted({lineno for bid, lineno in branch_sites.items() if bid not in entered_branches})
        )
    elif use_line_trace:
        dead_branch_lines = tuple(sorted(candidate_branch_lines - executed_lines))
    else:
        dead_branch_lines = ()

    unharvested_tuple = tuple(harvester.unharvested_conditions)
    if unharvested_tuple:
        sample_cell = cell_space.cell_at(0)
        sample_act = (
            initial_actions[0]
            if initial_actions and type(initial_actions[0]) is str
            else None
        )
        unharvested_cxs = tuple(
            Counterexample(
                kind="unharvested_condition",
                x=dict(sample_cell),
                action=sample_act,
                clause=desc,
            )
            for desc in unharvested_tuple
        )
        initial_certificate = PolicyProofCertificate(
            verified=False,
            cells_checked=initial_certificate.cells_checked,
            totality_ok=False,
            monotonicity_ok=initial_certificate.monotonicity_ok and not bool(monotone_specs),
            tier0_ok=initial_certificate.tier0_ok and (tier0_invariant is None),
            counterexamples=(*initial_certificate.counterexamples, *unharvested_cxs),
            order_sensitive_pairs=initial_certificate.order_sensitive_pairs,
            action_order=initial_certificate.action_order,
            monotone_specs=initial_certificate.monotone_specs,
            tier0_checked=initial_certificate.tier0_checked,
            rules=initial_certificate.rules,
            table_sha256=initial_certificate.table_sha256,
        )

    non_monotone_cliffs: list[dict[str, Any]] = []
    invariant_violations: list[dict[str, Any]] = []
    for cx in initial_certificate.counterexamples:
        if cx.kind == "monotonicity":
            non_monotone_cliffs.append(
                {
                    "kind": "monotonicity",
                    "feature": cx.feature,
                    "direction": cx.clause,
                    "clause": cx.clause,
                    "x": dict(cx.x),
                    "x_low": dict(cx.x),
                    "x_high": dict(cx.x_high) if cx.x_high is not None else None,
                    "low_value": cx.x.get(cx.feature) if cx.feature is not None else None,
                    "high_value": (
                        cx.x_high.get(cx.feature)
                        if cx.x_high is not None and cx.feature is not None
                        else None
                    ),
                    "action": cx.action,
                    "action_low": cx.action,
                    "action_high": cx.action_high,
                }
            )
        elif cx.kind == "tier0":
            invariant_violations.append(
                {
                    "kind": "tier0",
                    "clause": cx.clause,
                    "x": dict(cx.x),
                    "action": cx.action,
                }
            )

    repaired_result: CEGISResult | None = None
    changed_cell_count = 0
    if (
        repair
        and not unharvested_tuple
        and not initial_certificate.verified
        and initial_certificate.totality_ok
    ):
        repaired_result = cegis_repair_policy(
            adapted_policy,
            (),
            cell_space,
            action_order=action_order,
            monotone_specs=monotone_specs,
            tier0_invariant=tier0_invariant,
            tier0_safe_fallback=adapted_fallback,
        )
        if repaired_result.edge_policy is not None:
            edge = repaired_result.edge_policy
            changed_cell_count = sum(
                1
                for idx, cell in enumerate(cell_space)
                if edge.evaluate(cell) != initial_actions[idx]
            )

    verified_policy: VerifiedEdgePolicy | None = None
    if repaired_result is not None and repaired_result.edge_policy is not None:
        verified_policy = repaired_result.edge_policy
    elif initial_certificate.verified and not unharvested_tuple:
        rank_by_act = {act: idx for idx, act in enumerate(initial_certificate.action_order)}
        base_ranks = tuple(rank_by_act[act] for act in initial_actions)
        verified_policy = VerifiedEdgePolicy(cell_space, base_ranks, (), initial_certificate)

    return PolicyXRayReport(
        function_name=fn_name,
        cell_space=cell_space,
        harvested_axes=harvested_axes,
        initial_certificate=initial_certificate,
        non_monotone_cliffs=tuple(non_monotone_cliffs),
        invariant_violations=tuple(invariant_violations),
        dead_branch_lines=dead_branch_lines,
        repaired_result=repaired_result,
        changed_cell_count=changed_cell_count,
        unharvested_conditions=unharvested_tuple,
        verified_policy=verified_policy,
    )


__all__ = [
    "HarvestedAxis",
    "PolicyXRayReport",
    "VerifiedEdgePolicy",
    "harvest_polyglot_thresholds",
    "harvest_python_cell_space",
    "xray_policy_function",
]
