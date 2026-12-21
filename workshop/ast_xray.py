"""Static AST feature harvesting, finite-cell policy X-ray, and CEGIS repair."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import inspect
import math
from pathlib import Path
import re
import sys
import textwrap
from types import CodeType
from typing import Any, Callable, Mapping, Sequence

from .cegis_repair import CEGISResult, VerifiedEdgePolicy, cegis_repair_policy
from .rule_prover import (
    Cell,
    CellSpace,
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
        }


class _AxisAccumulator:
    """Mutable collector of comparisons and type hints for one feature."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.numeric_thresholds: list[Number] = []
        self.string_values: set[str] = set()
        self.boolean_seen: bool = False
        self.hint_kind: str | None = None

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
        if self.boolean_seen:
            return "boolean"
        if self.hint_kind is not None:
            return self.hint_kind
        return "boolean"


def _is_literal_value(value: Any) -> bool:
    if value is None or type(value) in (bool, str):
        return True
    if type(value) in (int, float):
        return math.isfinite(value)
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


def _collect_transitive_runtime_bindings(
    root_fn: Callable[..., Any],
) -> tuple[dict[str, Any], dict[str, Callable[..., Any]]]:
    """Collect module globals and transitive closure bindings across multi-hop helper chains."""
    consts: dict[str, Any] = {}
    helpers: dict[str, Callable[..., Any]] = {}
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
                if _is_literal_value(val):
                    consts.setdefault(key, _normalize_runtime_constant(val))
                elif inspect.isfunction(val):
                    helpers.setdefault(key, val)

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

    return consts, helpers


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


def _eval_ast_literal(node: ast.AST, constants: Mapping[str, Any]) -> tuple[bool, Any]:
    """Resolve an AST expression to a compile-time literal if possible."""
    if isinstance(node, ast.Constant):
        val = node.value
        if type(val) is float and not math.isfinite(val):
            return False, None
        if val is None or type(val) in (bool, int, float, str):
            return True, val
        return False, None

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        ok, operand = _eval_ast_literal(node.operand, constants)
        if ok and type(operand) in (int, float):
            res = -operand if isinstance(node.op, ast.USub) else +operand
            if math.isfinite(res):
                return True, res
        return False, None

    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        items: list[Any] = []
        for elt in node.elts:
            ok, val = _eval_ast_literal(elt, constants)
            if not ok:
                return False, None
            items.append(val)
        if isinstance(node, ast.Set):
            items.sort(key=lambda x: (str(type(x).__name__), repr(x)))
        return True, tuple(items)

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("tuple", "list", "set", "frozenset")
        and len(node.args) == 1
        and not node.keywords
    ):
        return _eval_ast_literal(node.args[0], constants)

    if isinstance(node, ast.Name) and node.id in constants:
        return True, constants[node.id]

    return False, None


def _collect_scope_constants(
    stmts: Sequence[ast.stmt],
    base_constants: Mapping[str, Any],
) -> dict[str, Any]:
    """Collect single-assignment literal bindings within a block of statements."""
    assign_counts: dict[str, int] = {}
    candidates: list[tuple[ast.AST, ast.AST]] = []

    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    assign_counts[target.id] = assign_counts.get(target.id, 0) + 1
                    candidates.append((target, stmt.value))
                elif isinstance(target, ast.Tuple) and isinstance(stmt.value, ast.Tuple):
                    if len(target.elts) == len(stmt.value.elts):
                        for t_elt, v_elt in zip(target.elts, stmt.value.elts):
                            if isinstance(t_elt, ast.Name):
                                assign_counts[t_elt.id] = assign_counts.get(t_elt.id, 0) + 1
                                candidates.append((t_elt, v_elt))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            assign_counts[stmt.target.id] = assign_counts.get(stmt.target.id, 0) + 1
            candidates.append((stmt.target, stmt.value))
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            assign_counts[stmt.target.id] = assign_counts.get(stmt.target.id, 0) + 2

    resolved = dict(base_constants)
    for target, val_node in candidates:
        if isinstance(target, ast.Name) and assign_counts.get(target.id, 0) == 1:
            ok, lit = _eval_ast_literal(val_node, resolved)
            if ok:
                resolved[target.id] = lit
            elif target.id in resolved:
                del resolved[target.id]
    return resolved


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
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            callee_name = node.func.id
            if callee_name in helpers and callee_name not in _visited:
                callee = helpers[callee_name]
                callee_containers = _detect_container_params(
                    callee,
                    helpers,
                    _visited | {callee_name},
                )
                callee_params = [n for n, _, _ in _param_entries(callee)]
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
    Path | None,
]:
    """Locate target AST node, visible constants, and sibling/closure helpers."""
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

        return target_node, module_consts, top_fns, {}, None

    if not callable(fn_or_source):
        raise TypeError("fn_or_source must be a Python callable or source string")

    live_fn = inspect.unwrap(fn_or_source)
    target_name = fn_name or getattr(live_fn, "__name__", "")
    runtime_consts, runtime_helpers = _collect_transitive_runtime_bindings(live_fn)

    src_file_raw = inspect.getsourcefile(live_fn)
    src_path = Path(src_file_raw).resolve() if src_file_raw else None

    helper_asts: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    scope_consts = dict(runtime_consts)
    target_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None

    if src_path is not None and src_path.is_file():
        try:
            full_source = src_path.read_text(encoding="utf-8")
            module_tree = ast.parse(full_source, filename=str(src_path))
            scope_consts.update(_collect_scope_constants(module_tree.body, scope_consts))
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
                local_consts = _collect_scope_constants(stmts, inherited_consts)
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
                        scope_consts = local_consts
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

    # Parse ASTs for same-module/closure helper functions not yet in helper_asts.
    root_module = getattr(live_fn, "__module__", None)
    for h_name, h_fn in list(runtime_helpers.items()):
        if h_name in helper_asts:
            continue
        if root_module is not None and getattr(h_fn, "__module__", None) != root_module:
            continue
        parsed_h = _parse_single_function_ast(h_fn)
        if parsed_h is not None:
            helper_asts[h_name] = parsed_h

    return target_node, scope_consts, helper_asts, runtime_helpers, src_path


class _PythonFeatureHarvester:
    """Symbolic AST walker resolving aliases, constants, and transitive helper calls."""

    def __init__(
        self,
        helpers: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef],
        runtime_helpers: Mapping[str, Callable[..., Any]],
        same_file_path: Path | None,
    ) -> None:
        self.helpers = dict(helpers)
        self.runtime_helpers = dict(runtime_helpers)
        self.same_file_path = same_file_path
        self.accumulators: dict[str, _AxisAccumulator] = {}
        self.ordered_names: list[str] = []
        self.visited_calls: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
        self.visited_helper_names: set[str] = set()

    def ensure_axis(self, name: str) -> _AxisAccumulator:
        if name not in self.accumulators:
            self.accumulators[name] = _AxisAccumulator(name)
            self.ordered_names.append(name)
        return self.accumulators[name]

    def harvest_root(
        self,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        base_constants: Mapping[str, Any],
        *,
        only_first_param_container: bool = False,
    ) -> set[str]:
        param_entries = _param_entries(fn_node)
        if only_first_param_container:
            containers = {param_entries[0][0]} if param_entries else set()
            feature_aliases: dict[str, str] = {}
        else:
            containers = _detect_container_params(fn_node, self.helpers)
            feature_aliases = {}
            for p_name, p_ann, p_default in param_entries:
                if p_name not in containers:
                    feature_aliases[p_name] = p_name
                    acc = self.ensure_axis(p_name)
                    acc.add_hint_from_annotation(_annotation_base_name(p_ann))
                    if p_default is not None:
                        ok, def_val = _eval_ast_literal(p_default, base_constants)
                        if ok:
                            acc.add_hint_from_literal(def_val)

        local_consts = _collect_scope_constants(fn_node.body, base_constants)
        # Ensure parameter names are never shadowed by outer module constants of the same name.
        for p_name, _, _ in param_entries:
            local_consts.pop(p_name, None)

        self._walk_block(
            fn_node.body,
            constants=local_consts,
            feature_aliases=feature_aliases,
            containers=set(containers),
        )
        return containers

    def _extract_feature(
        self,
        expr: ast.AST,
        *,
        constants: Mapping[str, Any],
        feature_aliases: Mapping[str, str],
        containers: set[str],
    ) -> str | None:
        if isinstance(expr, ast.Name):
            return feature_aliases.get(expr.id)

        if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) and expr.value.id in containers:
            ok, key = _eval_ast_literal(expr.slice, constants)
            if ok and type(key) is str and key.strip():
                self.ensure_axis(key)
                return key

        if isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id in containers:
                if expr.attr not in ("get", "keys", "values", "items", "copy"):
                    self.ensure_axis(expr.attr)
                    return expr.attr

        if isinstance(expr, ast.Call):
            if (
                isinstance(expr.func, ast.Attribute)
                and isinstance(expr.func.value, ast.Name)
                and expr.func.value.id in containers
                and expr.func.attr == "get"
                and len(expr.args) >= 1
            ):
                ok, key = _eval_ast_literal(expr.args[0], constants)
                if ok and type(key) is str and key.strip():
                    acc = self.ensure_axis(key)
                    if len(expr.args) >= 2:
                        ok_def, def_val = _eval_ast_literal(expr.args[1], constants)
                        if ok_def:
                            acc.add_hint_from_literal(def_val)
                    return key

            if isinstance(expr.func, ast.Attribute) and expr.func.attr in _STRING_PASSTHROUGH_METHODS and not expr.args:
                feat = self._extract_feature(
                    expr.func.value,
                    constants=constants,
                    feature_aliases=feature_aliases,
                    containers=containers,
                )
                if feat is not None:
                    self.ensure_axis(feat).add_hint_from_annotation("str")
                    return feat

            if isinstance(expr.func, ast.Name) and expr.func.id in ("bool", "int", "float", "str") and len(expr.args) == 1:
                feat = self._extract_feature(
                    expr.args[0],
                    constants=constants,
                    feature_aliases=feature_aliases,
                    containers=containers,
                )
                if feat is not None:
                    self.ensure_axis(feat).add_hint_from_annotation(expr.func.id)
                    return feat

        return None

    def _walk_condition(
        self,
        test_expr: ast.AST,
        *,
        constants: Mapping[str, Any],
        feature_aliases: Mapping[str, str],
        containers: set[str],
    ) -> None:
        if isinstance(test_expr, ast.UnaryOp) and isinstance(test_expr.op, ast.Not):
            self._walk_condition(
                test_expr.operand,
                constants=constants,
                feature_aliases=feature_aliases,
                containers=containers,
            )
            return

        if isinstance(test_expr, ast.BoolOp):
            for val in test_expr.values:
                self._walk_condition(
                    val,
                    constants=constants,
                    feature_aliases=feature_aliases,
                    containers=containers,
                )
            return

        feat = self._extract_feature(
            test_expr,
            constants=constants,
            feature_aliases=feature_aliases,
            containers=containers,
        )
        if feat is not None:
            self.ensure_axis(feat).boolean_seen = True
            return

        self._walk_expr(
            test_expr,
            constants=constants,
            feature_aliases=feature_aliases,
            containers=containers,
        )

    def _record_comparison_pair(
        self,
        lhs: ast.AST,
        op: ast.cmpop,
        rhs: ast.AST,
        *,
        constants: Mapping[str, Any],
        feature_aliases: Mapping[str, str],
        containers: set[str],
    ) -> None:
        # Handle `"paused" in ctx` membership check on container dict.
        if isinstance(op, (ast.In, ast.NotIn)) and isinstance(rhs, ast.Name) and rhs.id in containers:
            ok, key = _eval_ast_literal(lhs, constants)
            if ok and type(key) is str and key.strip():
                self.ensure_axis(key)
            return

        lhs_feat = self._extract_feature(
            lhs,
            constants=constants,
            feature_aliases=feature_aliases,
            containers=containers,
        )
        rhs_feat = self._extract_feature(
            rhs,
            constants=constants,
            feature_aliases=feature_aliases,
            containers=containers,
        )

        # Unwrap `abs(feat) > threshold` to record +/- threshold.
        if (
            lhs_feat is None
            and isinstance(lhs, ast.Call)
            and isinstance(lhs.func, ast.Name)
            and lhs.func.id == "abs"
            and len(lhs.args) == 1
        ):
            abs_feat = self._extract_feature(
                lhs.args[0],
                constants=constants,
                feature_aliases=feature_aliases,
                containers=containers,
            )
            ok_r, lit_r = _eval_ast_literal(rhs, constants)
            if abs_feat is not None and ok_r and type(lit_r) in (int, float):
                acc = self.ensure_axis(abs_feat)
                acc.add_value(lit_r)
                acc.add_value(-lit_r)
                return

        if lhs_feat is not None:
            ok_r, lit_r = _eval_ast_literal(rhs, constants)
            if ok_r:
                self.ensure_axis(lhs_feat).add_value(lit_r)
                return

        if rhs_feat is not None and not isinstance(op, (ast.In, ast.NotIn)):
            ok_l, lit_l = _eval_ast_literal(lhs, constants)
            if ok_l:
                self.ensure_axis(rhs_feat).add_value(lit_l)
                return

        if lhs_feat is not None and rhs_feat is not None and isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            self.ensure_axis(lhs_feat).add_hint_from_annotation("float")
            self.ensure_axis(rhs_feat).add_hint_from_annotation("float")

    def _walk_call(
        self,
        call_node: ast.Call,
        *,
        constants: Mapping[str, Any],
        feature_aliases: Mapping[str, str],
        containers: set[str],
    ) -> None:
        for arg in call_node.args:
            self._walk_expr(
                arg,
                constants=constants,
                feature_aliases=feature_aliases,
                containers=containers,
            )
        for kw in call_node.keywords:
            self._walk_expr(
                kw.value,
                constants=constants,
                feature_aliases=feature_aliases,
                containers=containers,
            )

        if not isinstance(call_node.func, ast.Name):
            self._walk_expr(
                call_node.func,
                constants=constants,
                feature_aliases=feature_aliases,
                containers=containers,
            )
            return

        callee_name = call_node.func.id
        if callee_name not in self.helpers and callee_name in self.runtime_helpers:
            lazy_ast = _parse_single_function_ast(self.runtime_helpers[callee_name])
            if lazy_ast is not None:
                self.helpers[callee_name] = lazy_ast
        if callee_name not in self.helpers:
            return

        callee_node = self.helpers[callee_name]
        callee_params = _param_entries(callee_node)
        bound_aliases: dict[str, str] = {}
        bound_containers: set[str] = set()
        bound_consts: dict[str, Any] = dict(constants)
        callee_live = self.runtime_helpers.get(callee_name)
        if callee_live is not None:
            try:
                c_vars = inspect.getclosurevars(callee_live)
                for k_name, k_val in {**c_vars.globals, **c_vars.nonlocals}.items():
                    if _is_literal_value(k_val):
                        bound_consts.setdefault(k_name, _normalize_runtime_constant(k_val))
            except TypeError:
                pass

        # Map positional arguments.
        arg_expr_by_param: dict[str, ast.AST] = {}
        for idx, arg_expr in enumerate(call_node.args):
            if idx < len(callee_params):
                arg_expr_by_param[callee_params[idx][0]] = arg_expr
        for kw in call_node.keywords:
            if kw.arg is not None:
                arg_expr_by_param[kw.arg] = kw.value

        sig_tokens: list[tuple[str, str]] = []
        for p_name, _, p_default in callee_params:
            bound_consts.pop(p_name, None)
            if p_name in arg_expr_by_param:
                a_expr = arg_expr_by_param[p_name]
                if isinstance(a_expr, ast.Name) and a_expr.id in containers:
                    bound_containers.add(p_name)
                    sig_tokens.append((p_name, "CONTAINER"))
                else:
                    feat = self._extract_feature(
                        a_expr,
                        constants=constants,
                        feature_aliases=feature_aliases,
                        containers=containers,
                    )
                    if feat is not None:
                        bound_aliases[p_name] = feat
                        sig_tokens.append((p_name, f"FEAT:{feat}"))
                    else:
                        ok_lit, lit_val = _eval_ast_literal(a_expr, constants)
                        if ok_lit:
                            bound_consts[p_name] = lit_val
                            sig_tokens.append((p_name, f"LIT:{lit_val!r}"))
            elif p_default is not None:
                ok_def, def_val = _eval_ast_literal(p_default, constants)
                if ok_def:
                    bound_consts[p_name] = def_val
                    sig_tokens.append((p_name, f"LIT:{def_val!r}"))

        visit_key = (callee_name, tuple(sig_tokens))
        if visit_key in self.visited_calls:
            return
        self.visited_calls.add(visit_key)
        self.visited_helper_names.add(callee_name)

        callee_local_consts = _collect_scope_constants(callee_node.body, bound_consts)
        for p_name, _, _ in callee_params:
            if p_name not in bound_consts:
                callee_local_consts.pop(p_name, None)

        self._walk_block(
            callee_node.body,
            constants=callee_local_consts,
            feature_aliases=bound_aliases,
            containers=bound_containers,
        )

    def _walk_expr(
        self,
        expr: ast.AST | None,
        *,
        constants: Mapping[str, Any],
        feature_aliases: Mapping[str, str],
        containers: set[str],
    ) -> None:
        if expr is None:
            return

        if isinstance(expr, ast.Compare):
            operands = [expr.left, *expr.comparators]
            for lhs, op, rhs in zip(operands[:-1], expr.ops, operands[1:]):
                self._record_comparison_pair(
                    lhs,
                    op,
                    rhs,
                    constants=constants,
                    feature_aliases=feature_aliases,
                    containers=containers,
                )
                self._walk_expr(lhs, constants=constants, feature_aliases=feature_aliases, containers=containers)
                self._walk_expr(rhs, constants=constants, feature_aliases=feature_aliases, containers=containers)
            return

        if isinstance(expr, ast.IfExp):
            self._walk_condition(expr.test, constants=constants, feature_aliases=feature_aliases, containers=containers)
            self._walk_expr(expr.body, constants=constants, feature_aliases=feature_aliases, containers=containers)
            self._walk_expr(expr.orelse, constants=constants, feature_aliases=feature_aliases, containers=containers)
            return

        if isinstance(expr, ast.BoolOp):
            for val in expr.values:
                self._walk_expr(val, constants=constants, feature_aliases=feature_aliases, containers=containers)
            return

        if isinstance(expr, ast.Call):
            self._extract_feature(expr, constants=constants, feature_aliases=feature_aliases, containers=containers)
            self._walk_call(expr, constants=constants, feature_aliases=feature_aliases, containers=containers)
            return

        if isinstance(expr, (ast.Subscript, ast.Attribute)):
            self._extract_feature(expr, constants=constants, feature_aliases=feature_aliases, containers=containers)
            for child in ast.iter_child_nodes(expr):
                self._walk_expr(child, constants=constants, feature_aliases=feature_aliases, containers=containers)
            return

        for child in ast.iter_child_nodes(expr):
            self._walk_expr(child, constants=constants, feature_aliases=feature_aliases, containers=containers)

    def _walk_block(
        self,
        stmts: Sequence[ast.stmt],
        *,
        constants: dict[str, Any],
        feature_aliases: dict[str, str],
        containers: set[str],
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Register nested local helper definitions for transitive calls in this scope.
                self.helpers.setdefault(stmt.name, stmt)
                continue

            if isinstance(stmt, ast.Assign):
                self._walk_expr(stmt.value, constants=constants, feature_aliases=feature_aliases, containers=containers)
                feat = self._extract_feature(
                    stmt.value,
                    constants=constants,
                    feature_aliases=feature_aliases,
                    containers=containers,
                )
                is_container_alias = isinstance(stmt.value, ast.Name) and stmt.value.id in containers
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        if is_container_alias:
                            containers.add(target.id)
                        elif feat is not None:
                            feature_aliases[target.id] = feat
                continue

            if isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    self._walk_expr(
                        stmt.value,
                        constants=constants,
                        feature_aliases=feature_aliases,
                        containers=containers,
                    )
                    if isinstance(stmt.target, ast.Name):
                        feat = self._extract_feature(
                            stmt.value,
                            constants=constants,
                            feature_aliases=feature_aliases,
                            containers=containers,
                        )
                        if isinstance(stmt.value, ast.Name) and stmt.value.id in containers:
                            containers.add(stmt.target.id)
                        elif feat is not None:
                            feature_aliases[stmt.target.id] = feat
                            self.ensure_axis(feat).add_hint_from_annotation(_annotation_base_name(stmt.annotation))
                continue

            if isinstance(stmt, ast.If):
                self._walk_condition(
                    stmt.test,
                    constants=constants,
                    feature_aliases=feature_aliases,
                    containers=containers,
                )
                self._walk_block(
                    stmt.body,
                    constants=dict(constants),
                    feature_aliases=dict(feature_aliases),
                    containers=set(containers),
                )
                self._walk_block(
                    stmt.orelse,
                    constants=dict(constants),
                    feature_aliases=dict(feature_aliases),
                    containers=set(containers),
                )
                continue

            if isinstance(stmt, ast.Match):
                subject_feat = self._extract_feature(
                    stmt.subject,
                    constants=constants,
                    feature_aliases=feature_aliases,
                    containers=containers,
                )
                self._walk_expr(stmt.subject, constants=constants, feature_aliases=feature_aliases, containers=containers)
                for case in stmt.cases:
                    if subject_feat is not None:
                        self._extract_match_pattern_literals(subject_feat, case.pattern, constants)
                    if case.guard is not None:
                        self._walk_condition(
                            case.guard,
                            constants=constants,
                            feature_aliases=feature_aliases,
                            containers=containers,
                        )
                    self._walk_block(
                        case.body,
                        constants=dict(constants),
                        feature_aliases=dict(feature_aliases),
                        containers=set(containers),
                    )
                continue

            if isinstance(stmt, ast.Return):
                self._walk_expr(stmt.value, constants=constants, feature_aliases=feature_aliases, containers=containers)
                continue

            if isinstance(stmt, ast.Expr):
                self._walk_expr(stmt.value, constants=constants, feature_aliases=feature_aliases, containers=containers)
                continue

            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.stmt):
                    self._walk_block(
                        [child],
                        constants=dict(constants),
                        feature_aliases=dict(feature_aliases),
                        containers=set(containers),
                    )
                elif isinstance(child, ast.expr):
                    self._walk_expr(child, constants=constants, feature_aliases=feature_aliases, containers=containers)

    def _extract_match_pattern_literals(
        self,
        feat: str,
        pattern: ast.pattern,
        constants: Mapping[str, Any],
    ) -> None:
        if isinstance(pattern, ast.MatchValue):
            ok, val = _eval_ast_literal(pattern.value, constants)
            if ok:
                self.ensure_axis(feat).add_value(val)
        elif isinstance(pattern, ast.MatchSingleton):
            self.ensure_axis(feat).add_value(pattern.value)
        elif isinstance(pattern, ast.MatchOr):
            for sub in pattern.patterns:
                self._extract_match_pattern_literals(feat, sub, constants)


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

    target_node, scope_consts, helper_asts, runtime_helpers, src_path = _locate_callable_context(
        fn_or_source,
        fn_name,
    )
    harvester = _PythonFeatureHarvester(helper_asts, runtime_helpers, src_path)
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


def _parse_polyglot_scalar(token: str, const_map: Mapping[str, Any]) -> tuple[bool, Any]:
    tok = token.strip()
    if not tok:
        return False, None
    if tok in ("true", "false"):
        return True, tok == "true"
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'", "`"):
        return True, tok[1:-1]
    if re.fullmatch(r"[+-]?\d+", tok):
        return True, int(tok)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+", tok):
        fval = float(tok)
        if math.isfinite(fval):
            return True, fval
    if tok in const_map:
        return True, const_map[tok]
    return False, None


def _normalize_polyglot_feature(
    raw_expr: str,
    *,
    container_names: set[str],
    aliases: Mapping[str, str],
) -> str | None:
    expr = raw_expr.strip()
    while expr.startswith("(") and expr.endswith(")"):
        expr = expr[1:-1].strip()

    # Strip common JS/Go string helper methods like `.toLowerCase()`, `.trim()`.
    expr = re.sub(r"\.(?:toLowerCase|toUpperCase|trim)\(\s*\)$", "", expr).strip()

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
        if expr in container_names:
            return None
        return aliases.get(expr, expr)

    return None


def harvest_polyglot_thresholds(
    source: str,
    *,
    language: str,
    max_cells: int = 100_000,
) -> tuple[CellSpace, tuple[HarvestedAxis, ...]]:
    """Zero-dependency lexer/regex harvester for Go and JavaScript/TypeScript policies."""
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

    clean = _strip_c_style_comments(source)
    accumulators: dict[str, _AxisAccumulator] = {}
    ordered_names: list[str] = []
    container_names: set[str] = set()
    const_map: dict[str, Any] = {}
    aliases: dict[str, str] = {}

    def ensure(name: str) -> _AxisAccumulator:
        if name not in accumulators:
            accumulators[name] = _AxisAccumulator(name)
            ordered_names.append(name)
        return accumulators[name]

    # 1. Extract literal constants.
    if norm_lang == "go":
        go_lit = r"([+-]?(?:\d+(?:\.\d+)?|\.\d+)|true|false|\"[^\"]*\"|`[^`]*`)"
        for m in re.finditer(
            rf"\bconst\s+([A-Za-z_]\w*)\s*(?:[A-Za-z_]\w*\s*)?=\s*{go_lit}",
            clean,
        ):
            ok, val = _parse_polyglot_scalar(m.group(2), const_map)
            if ok:
                const_map[m.group(1)] = val
        for block_m in re.finditer(r"\bconst\s*\(([^)]*)\)", clean, re.DOTALL):
            for line_m in re.finditer(
                rf"^\s*([A-Za-z_]\w*)\s*(?:[A-Za-z_]\w*\s*)?=\s*{go_lit}",
                block_m.group(1),
                re.MULTILINE,
            ):
                ok, val = _parse_polyglot_scalar(line_m.group(2), const_map)
                if ok:
                    const_map[line_m.group(1)] = val
    else:
        for m in re.finditer(
            r"\b(?:const|let|var)\s+([A-Za-z_]\w*)\s*(?::\s*[^=]+)?=\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+)|true|false|\"[^\"]*\"|'[^']*'|`[^`]*`)\s*(?:;|$)",
            clean,
            re.MULTILINE,
        ):
            name_tok, val_tok = m.group(1), m.group(2)
            ok, val = _parse_polyglot_scalar(val_tok, const_map)
            if ok:
                const_map[name_tok] = val

    # 2. Pre-scan container prefixes (`req.Field`, `ctx["field"]`) and local aliases (`u := req.Urgency`).
    for m in re.finditer(r"([A-Za-z_]\w*)\[\s*([\"'`])([^\"'`]+)\2\s*\]", clean):
        container_names.add(m.group(1))
    for m in re.finditer(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)", clean):
        if m.group(2) not in ("includes", "toLowerCase", "toUpperCase", "trim", "length"):
            container_names.add(m.group(1))

    alias_pat = (
        r"\b([A-Za-z_]\w*)\s*:=\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*|\[\s*[\"'`][^\"'`]+[\"'`]\s*\]))"
        if norm_lang == "go"
        else r"\b(?:const|let|var)\s+([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*|\[\s*[\"'`][^\"'`]+[\"'`]\s*\]))"
    )
    for m in re.finditer(alias_pat, clean):
        local_var, rhs_expr = m.group(1), m.group(2)
        feat = _normalize_polyglot_feature(rhs_expr, container_names=container_names, aliases={})
        if feat is not None:
            aliases[local_var] = feat

    # 3. Inspect function parameter declarations for typed scalars.
    if norm_lang == "go":
        sig_match = re.search(r"\bfunc\s+(?:\([^)]*\)\s*)?[A-Za-z_]\w*\s*\(([^)]*)\)", clean)
        if sig_match:
            for part in sig_match.group(1).split(","):
                tokens = part.strip().split()
                if len(tokens) >= 2:
                    p_name, p_type = tokens[0], tokens[-1]
                    if p_name not in container_names and not p_type.startswith("map["):
                        if p_type == "bool":
                            ensure(p_name).boolean_seen = True
                        elif p_type in ("int", "int32", "int64", "float32", "float64", "uint"):
                            ensure(p_name).add_hint_from_annotation("float" if "float" in p_type else "int")
                        elif p_type == "string":
                            ensure(p_name).add_hint_from_annotation("str")
    else:
        # Destructured JS parameter `function decide({ urgency, tier, paused = false })` or TS typed params.
        sig_match = re.search(r"\bfunction\s+[A-Za-z_]\w*\s*\(([^)]*)\)|\(([^)]*)\)\s*=>", clean)
        if sig_match:
            raw_params = (sig_match.group(1) or sig_match.group(2) or "").strip()
            if raw_params.startswith("{") and raw_params.endswith("}"):
                raw_params = raw_params[1:-1]
            for part in raw_params.split(","):
                seg = part.strip()
                if not seg:
                    continue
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

    # 4. JS array `.includes(feature)` pattern: `["gold", "platinum"].includes(ctx.tier)`.
    if norm_lang == "js":
        for m in re.finditer(r"\[([^\]]+)\]\.includes\(\s*([^)]+?)\s*\)", clean):
            arr_body, target_expr = m.group(1), m.group(2)
            feat = _normalize_polyglot_feature(
                target_expr,
                container_names=container_names,
                aliases=aliases,
            )
            if feat is not None:
                acc = ensure(feat)
                for item_tok in re.findall(r"\"[^\"]*\"|'[^']*'|`[^`]*`|[+-]?\d+(?:\.\d+)?|[A-Za-z_]\w*", arr_body):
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
        )
        if feat is None:
            continue
        acc = ensure(feat)
        for case_m in re.finditer(r"\bcase\s+([^:]+):", body_raw):
            case_exprs = case_m.group(1)
            for tok in re.findall(r"\"[^\"]*\"|'[^']*'|`[^`]*`|[+-]?(?:\d+\.\d+|\d+)|true|false|[A-Za-z_]\w*", case_exprs):
                ok, val = _parse_polyglot_scalar(tok, const_map)
                if ok:
                    acc.add_value(val)

    # 6. Binary comparisons (`feat OP value` and `value OP feat`).
    expr_atom = r"(?:[A-Za-z_]\w*(?:\[\s*[\"'`][^\"'`]+[\"'`]\s*\]|\.[A-Za-z_]\w*(?:\(\s*\))?)*)"
    lit_atom = r"(?:\"[^\"]*\"|'[^']*'|`[^`]*`|[+-]?(?:\d+\.\d+|\.\d+|\d+)(?:[eE][+-]?\d+)?|true|false|[A-Za-z_]\w*)"
    op_atom = r"(?:===|!==|==|!=|<=|>=|<|>)"

    for m in re.finditer(rf"({expr_atom})\s*({op_atom})\s*({lit_atom})", clean):
        lhs_raw, rhs_raw = m.group(1), m.group(3)
        if lhs_raw in const_map and rhs_raw not in const_map:
            feat = _normalize_polyglot_feature(rhs_raw, container_names=container_names, aliases=aliases)
            ok, val = _parse_polyglot_scalar(lhs_raw, const_map)
        else:
            feat = _normalize_polyglot_feature(lhs_raw, container_names=container_names, aliases=aliases)
            ok, val = _parse_polyglot_scalar(rhs_raw, const_map)
        if feat is not None and ok and feat != rhs_raw:
            ensure(feat).add_value(val)

    for m in re.finditer(rf"({lit_atom})\s*({op_atom})\s*({expr_atom})", clean):
        lhs_raw, rhs_raw = m.group(1), m.group(3)
        ok, val = _parse_polyglot_scalar(lhs_raw, const_map)
        if not ok:
            continue
        feat = _normalize_polyglot_feature(rhs_raw, container_names=container_names, aliases=aliases)
        if feat is not None and feat != lhs_raw:
            ensure(feat).add_value(val)

    # 7. Boolean flag checks (`!flag`, `if (flag)`, `if flag {`, `&& flag`, `|| !ctx.flag`, `flag ? a : b`).
    for m in re.finditer(rf"!\s*({expr_atom})", clean):
        feat = _normalize_polyglot_feature(m.group(1), container_names=container_names, aliases=aliases)
        if feat is not None and feat not in const_map:
            ensure(feat).boolean_seen = True

    if norm_lang == "js":
        bool_patterns = (
            rf"\bif\s*\(\s*!?\s*({expr_atom})\s*\)",
            rf"(?:\(\s*|&&\s*|\|\|\s*)!?\s*({expr_atom})\s*(?=\)|&&|\|\||\?)",
            rf"(?:^|[=(,:])\s*!?\s*({expr_atom})\s*\?",
        )
    else:
        bool_patterns = (
            rf"\bif\s+!?\s*({expr_atom})\s*\{{",
            rf"(?:\bif\s+|\(\s*|&&\s*|\|\|\s*)!?\s*({expr_atom})\s*(?=\{{|\)|&&|\|\|)",
        )

    for pat in bool_patterns:
        for m in re.finditer(pat, clean, re.MULTILINE):
            feat = _normalize_polyglot_feature(m.group(1), container_names=container_names, aliases=aliases)
            if feat is not None and feat not in const_map:
                ensure(feat).boolean_seen = True

    return _build_axes_from_accumulators(ordered_names, accumulators, (), max_cells)


def _collect_branch_body_lines(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[int]:
    """Collect start line numbers of every `if`, `elif`, and `else` branch body."""
    lines: set[int] = set()

    def _visit_stmts(stmts: Sequence[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.If):
                if stmt.body:
                    lines.add(stmt.body[0].lineno)
                _visit_stmts(stmt.body)
                if stmt.orelse:
                    if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If):
                        _visit_stmts(stmt.orelse)
                    else:
                        lines.add(stmt.orelse[0].lineno)
                        _visit_stmts(stmt.orelse)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _visit_stmts(stmt.body)
            elif isinstance(stmt, ast.Match):
                for case in stmt.cases:
                    if case.body:
                        lines.add(case.body[0].lineno)
                    _visit_stmts(case.body)
            else:
                for child in ast.iter_child_nodes(stmt):
                    if isinstance(child, ast.stmt):
                        _visit_stmts([child])

    _visit_stmts(fn_node.body)
    return lines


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

    target_node, scope_consts, helper_asts, runtime_helpers, src_path = _locate_callable_context(
        live_fn,
        None,
    )
    harvester = _PythonFeatureHarvester(helper_asts, runtime_helpers, src_path)
    container_params = harvester.harvest_root(target_node, scope_consts)

    # Also harvest any thresholds used inside `tier0_invariant` on already-known features
    # (or new container keys when `fn` takes a single mapping parameter) so CEGIS sees every split.
    if tier0_invariant is not None and callable(tier0_invariant):
        try:
            inv_node, inv_consts, inv_helpers, inv_rt_helpers, inv_path = _locate_callable_context(
                tier0_invariant,
                None,
            )
            inv_harvester = _PythonFeatureHarvester(inv_helpers, inv_rt_helpers, inv_path)
            inv_harvester.harvest_root(inv_node, inv_consts, only_first_param_container=True)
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
        except (OSError, TypeError, ValueError, SyntaxError):
            pass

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
            fb_node, _, fb_helpers, _, _ = _locate_callable_context(tier0_safe_fallback, None)
            fb_containers = _detect_container_params(fb_node, fb_helpers)
        except (OSError, TypeError, ValueError, SyntaxError):
            pass
        adapted_fallback = _make_cell_adapter(
            tier0_safe_fallback,
            axis_names=axis_names,
            container_params=fb_containers,
        )

    # Collect candidate branch lines and code objects for `fn` and same-file helpers it calls.
    candidate_branch_lines = set(_collect_branch_body_lines(target_node))
    target_codes: set[CodeType] = set()
    fn_code = getattr(live_fn, "__code__", None)
    if isinstance(fn_code, CodeType):
        target_codes.update(_collect_code_objects(fn_code))

    for h_name in harvester.visited_helper_names:
        h_live = runtime_helpers.get(h_name)
        h_ast = harvester.helpers.get(h_name)
        if h_ast is None or h_live is None:
            continue
        h_file = inspect.getsourcefile(h_live)
        if src_path is not None and h_file is not None and Path(h_file).resolve() != src_path:
            continue
        h_code = getattr(h_live, "__code__", None)
        if isinstance(h_code, CodeType):
            target_codes.update(_collect_code_objects(h_code))
            candidate_branch_lines.update(_collect_branch_body_lines(h_ast))

    executed_lines: set[int] = set()
    initial_actions: list[Any] = []

    def _observed_policy(cell: Cell) -> str:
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

    if target_codes:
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
        if target_codes:
            sys.settrace(previous_trace)

    dead_branch_lines = (
        tuple(sorted(candidate_branch_lines - executed_lines))
        if target_codes
        else ()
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
    if repair and not initial_certificate.verified and initial_certificate.totality_ok:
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
    )


__all__ = [
    "HarvestedAxis",
    "PolicyXRayReport",
    "VerifiedEdgePolicy",
    "harvest_polyglot_thresholds",
    "harvest_python_cell_space",
    "xray_policy_function",
]
