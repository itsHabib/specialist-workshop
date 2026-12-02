"""Zero-server edge compiler: compile ThreeTierCascade to standalone JS, C99, and Python."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

from workshop.cascade import (
    ConstraintGuard,
    ThreeTierCascade,
    Tier0LookupTree,
    Tier1LocalSpecialist,
    Tier2TeacherOracle,
    _canonical_digest,
)
from workshop.listwise_gbdt import MultiValidListwiseBoostedRanker
from workshop.multimodal import PATCH_DESCRIPTOR_NAMES
from workshop.verifier_train import VerifierSpecialist


MAX_EDGE_BYTES = 50_000


_C99_KEYWORDS = frozenset({
    "auto", "break", "case", "char", "const", "continue", "default", "do",
    "double", "else", "enum", "extern", "float", "for", "goto", "if", "inline",
    "int", "long", "register", "restrict", "return", "short", "signed", "sizeof",
    "static", "struct", "switch", "typedef", "union", "unsigned", "void",
    "volatile", "while", "_Bool", "_Complex", "_Imaginary",
})


def _c_ident(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    if not cleaned or cleaned[0].isdigit() or cleaned in _C99_KEYWORDS:
        cleaned = f"f_{cleaned}"
    return cleaned


def _c_str(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _fmt_float(val: float) -> str:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"non-finite float in edge export: {val!r}")
    s = repr(fval)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _is_listwise_gbdt(spec: Any) -> bool:
    return isinstance(spec, MultiValidListwiseBoostedRanker) or (
        getattr(spec, "MODEL_FAMILY", None) == MultiValidListwiseBoostedRanker.MODEL_FAMILY
    )


def specialist_from_dict(payload: dict[str, Any] | None) -> Any:
    """Deserialize either a VerifierSpecialist or MultiValidListwiseBoostedRanker."""
    if payload is None:
        return None
    if payload.get("model_family") == MultiValidListwiseBoostedRanker.MODEL_FAMILY:
        return MultiValidListwiseBoostedRanker.from_dict(payload)
    return VerifierSpecialist.from_dict(payload)


def cascade_from_dict(
    payload: dict[str, Any],
    *,
    post_verifier: Any = None,
    oracle_fn: Any = None,
) -> ThreeTierCascade:
    """Deserialize ThreeTierCascade supporting both VerifierSpecialist and listwise_gbdt Tier 1."""
    if payload.get("format") != ThreeTierCascade.FORMAT:
        raise ValueError(f"unsupported cascade format: {payload.get('format')!r}")
    body = {k: v for k, v in payload.items() if k != "sha256"}
    if payload.get("sha256") != _canonical_digest(body):
        raise ValueError("cascade SHA-256 digest mismatch")
    t1_payload = payload["tier1"]
    spec = specialist_from_dict(t1_payload.get("specialist"))
    tier1 = Tier1LocalSpecialist(
        specialist=spec,
        min_confidence=t1_payload.get("min_confidence", 0.55),
    )
    return ThreeTierCascade(
        labels=list(payload["labels"]),
        guard=ConstraintGuard.from_dict(payload["guard"], post_verifier=post_verifier),
        tier0=Tier0LookupTree.from_dict(payload["tier0"]),
        tier1=tier1,
        tier2=Tier2TeacherOracle(outcome_fn=oracle_fn),
        metadata=dict(payload.get("metadata", {})),
    )


def _merge_guard_schema(
    guard: ConstraintGuard | None,
    numeric_specs: list[dict[str, Any]],
    categorical_specs: list[dict[str, Any]],
) -> None:
    if guard is None:
        return
    known_num = {s["name"] for s in numeric_specs}
    known_cat = {s["name"]: s for s in categorical_specs}
    for rule in list(guard.rules) + list(guard.post_invariants):
        for clause in list(rule.all_of) + list(rule.any_of):
            fname = clause["field"]
            val = clause["value"]
            if fname in known_num or fname in known_cat:
                if fname in known_cat:
                    vals = val if clause["op"] == "in" else [val]
                    for v in vals:
                        if isinstance(v, str) and v not in known_cat[fname]["categories"]:
                            known_cat[fname]["categories"].append(v)
                continue
            if isinstance(val, bool):
                numeric_specs.append({"name": fname, "mean": 0.0, "std": 1.0, "is_bool": True})
                known_num.add(fname)
            elif isinstance(val, (int, float)):
                numeric_specs.append({"name": fname, "mean": 0.0, "std": 1.0, "is_bool": False})
                known_num.add(fname)
            elif isinstance(val, str):
                entry = {"name": fname, "categories": [val]}
                categorical_specs.append(entry)
                known_cat[fname] = entry
            elif isinstance(val, (list, tuple, set)):
                vals_list = list(val)
                if vals_list and all(isinstance(v, bool) for v in vals_list):
                    numeric_specs.append({"name": fname, "mean": 0.0, "std": 1.0, "is_bool": True})
                    known_num.add(fname)
                elif vals_list and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals_list):
                    numeric_specs.append({"name": fname, "mean": 0.0, "std": 1.0, "is_bool": False})
                    known_num.add(fname)
                elif all(isinstance(v, str) for v in vals_list):
                    entry = {"name": fname, "categories": sorted(set(vals_list))}
                    categorical_specs.append(entry)
                    known_cat[fname] = entry


def _collect_schema(cascade: ThreeTierCascade) -> dict[str, Any]:
    """Extract unified feature/action/rule schema from a trained ThreeTierCascade."""
    labels = list(cascade.labels)
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}

    spec = cascade.tier1.specialist
    t0 = cascade.tier0

    numeric_specs: list[dict[str, Any]] = []
    categorical_specs: list[dict[str, Any]] = []

    if spec is not None:
        numeric_specs = [dict(s) for s in spec.encoder.numeric_specs]
        categorical_specs = [
            {"name": s["name"], "categories": list(s["categories"])}
            for s in spec.encoder.categorical_specs
        ]
    else:
        for name, kind in sorted(t0.features.items()):
            if kind in ("number", "boolean"):
                numeric_specs.append({"name": name, "mean": 0.0, "std": 1.0, "is_bool": kind == "boolean"})
            elif kind == "category":
                categorical_specs.append({
                    "name": name,
                    "categories": list(t0.seen_categories.get(name, [])),
                })

    known_num = {s["name"] for s in numeric_specs}
    known_cat = {s["name"]: s for s in categorical_specs}

    for name, kind in sorted(t0.features.items()):
        if kind in ("number", "boolean") and name not in known_num:
            numeric_specs.append({"name": name, "mean": 0.0, "std": 1.0, "is_bool": kind == "boolean"})
            known_num.add(name)
        elif kind == "category" and name not in known_cat:
            cats = list(t0.seen_categories.get(name, []))
            entry = {"name": name, "categories": cats}
            categorical_specs.append(entry)
            known_cat[name] = entry

    _merge_guard_schema(cascade.guard, numeric_specs, categorical_specs)

    return {
        "labels": labels,
        "label_to_idx": label_to_idx,
        "numeric_specs": numeric_specs,
        "categorical_specs": categorical_specs,
    }


def _collect_gbdt_schema(
    ranker: MultiValidListwiseBoostedRanker,
    guard: ConstraintGuard | None = None,
) -> dict[str, Any]:
    """Extract schema from a MultiValidListwiseBoostedRanker and optional ConstraintGuard."""
    labels = list(ranker.labels)
    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    numeric_specs = [dict(s) for s in ranker.encoder.numeric_specs]
    categorical_specs = [
        {"name": s["name"], "categories": list(s["categories"])}
        for s in ranker.encoder.categorical_specs
    ]
    _merge_guard_schema(guard, numeric_specs, categorical_specs)
    return {
        "labels": labels,
        "label_to_idx": label_to_idx,
        "numeric_specs": numeric_specs,
        "categorical_specs": categorical_specs,
    }


def _flatten_gbdt_trees(
    ranker: MultiValidListwiseBoostedRanker,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Flatten GBDT trees into compact index tables for JS, Python, and zero-malloc C99."""
    num_specs = schema["numeric_specs"]
    cat_specs = schema["categorical_specs"]
    all_feats = [s["name"] for s in num_specs] + [s["name"] for s in cat_specs]
    feat_to_idx = {fname: i for i, fname in enumerate(all_feats)}
    num_is_bool = {s["name"]: bool(s.get("is_bool", False)) for s in num_specs}

    nodes: list[dict[str, Any]] = []
    leaves: list[list[float]] = []
    tree_roots: list[int] = []

    def visit(node: dict[str, Any]) -> int:
        if "values" in node:
            leaf_idx = len(leaves)
            leaves.append([float(v) for v in node["values"]])
            node_idx = len(nodes)
            nodes.append({
                "feat_idx": -1,
                "feat_name": "",
                "is_cat": 0,
                "is_bool": 0,
                "thr": 0.0,
                "cat_str": "",
                "left": -1,
                "right": -1,
                "leaf": leaf_idx,
            })
            return node_idx
        left_idx = visit(node["left"])
        right_idx = visit(node["right"])
        fname = str(node["feature"])
        f_idx = feat_to_idx[fname]
        is_cat = 1 if node["op"] == "==" else 0
        is_bool = 1 if (not is_cat and num_is_bool.get(fname, False)) else 0
        thr = 0.0 if is_cat else float(node["value"])
        cat_str = str(node["value"]) if is_cat else ""
        node_idx = len(nodes)
        nodes.append({
            "feat_idx": f_idx,
            "feat_name": fname,
            "is_cat": is_cat,
            "is_bool": is_bool,
            "thr": thr,
            "cat_str": cat_str,
            "left": left_idx,
            "right": right_idx,
            "leaf": -1,
        })
        return node_idx

    for tree in ranker.trees:
        tree_roots.append(visit(tree))

    return {
        "all_feats": all_feats,
        "num_feats": [s["name"] for s in num_specs],
        "cat_feats": [s["name"] for s in cat_specs],
        "num_is_bool": num_is_bool,
        "base_scores": [float(v) for v in ranker.base_scores],
        "nodes": nodes,
        "leaves": leaves,
        "tree_roots": tree_roots,
    }


def _emit_js_gbdt_block(
    ranker: MultiValidListwiseBoostedRanker,
    schema: dict[str, Any],
    *,
    prefix: str = "T1_GBDT_",
    fn_name: str = "gbdtLogits",
) -> list[str]:
    flat = _flatten_gbdt_trees(ranker, schema)
    js_nodes = ",".join(
        f"[{n['feat_idx']},{n['is_cat']},{n['is_bool']},"
        f"{json.dumps(n['cat_str']) if n['is_cat'] else _fmt_float(n['thr'])},"
        f"{n['left']},{n['right']},{n['leaf']}]"
        for n in flat["nodes"]
    )
    js_base = ",".join(_fmt_float(v) for v in flat["base_scores"])
    js_leaves = ",".join("[" + ",".join(_fmt_float(v) for v in row) + "]" for row in flat["leaves"])
    return [
        f"\nconst {prefix}FEATS = {json.dumps(flat['all_feats'], separators=(',', ':'))};",
        f"const {prefix}BASE = [{js_base}];",
        f"const {prefix}ROOTS = {json.dumps(flat['tree_roots'], separators=(',', ':'))};",
        f"const {prefix}NODES = [{js_nodes}];",
        f"const {prefix}LEAVES = [{js_leaves}];",
        f"""
function {fn_name}(state) {{
  const logits = {prefix}BASE.slice();
  for (const root of {prefix}ROOTS) {{
    let cur = root;
    while ({prefix}NODES[cur][6] < 0) {{
      const nd = {prefix}NODES[cur];
      const fname = {prefix}FEATS[nd[0]];
      let goLeft = false;
      if (nd[1] === 1) {{
        goLeft = (state[fname] === nd[3]);
      }} else {{
        const v = nd[2] === 1 ? (state[fname] ? 1.0 : 0.0) : Number(state[fname] ?? 0.0);
        goLeft = (v <= nd[3]);
      }}
      cur = goLeft ? nd[4] : nd[5];
    }}
    const leafVals = {prefix}LEAVES[{prefix}NODES[cur][6]];
    for (let c = 0; c < logits.length; c++) logits[c] += leafVals[c];
  }}
  return logits;
}}""",
    ]


def _emit_py_gbdt_block(
    ranker: MultiValidListwiseBoostedRanker,
    schema: dict[str, Any],
    *,
    prefix: str = "T1_GBDT_",
    fn_name: str = "_gbdt_logits",
) -> list[str]:
    flat = _flatten_gbdt_trees(ranker, schema)
    py_nodes = ", ".join(
        f"({n['feat_idx']}, {n['is_cat']}, {n['is_bool']}, "
        f"{repr(n['cat_str']) if n['is_cat'] else _fmt_float(n['thr'])}, "
        f"{n['left']}, {n['right']}, {n['leaf']})"
        for n in flat["nodes"]
    )
    py_base = ", ".join(_fmt_float(v) for v in flat["base_scores"])
    py_leaves = ", ".join("(" + ", ".join(_fmt_float(v) for v in row) + ",)" for row in flat["leaves"])
    if len(flat["base_scores"]) == 1:
        py_base += ","
    if len(flat["nodes"]) == 1:
        py_nodes += ","
    if len(flat["leaves"]) == 1:
        py_leaves += ","
    return [
        f"{prefix}FEATS = {repr(tuple(flat['all_feats']))}",
        f"{prefix}BASE = ({py_base})",
        f"{prefix}ROOTS = {repr(tuple(flat['tree_roots']))}",
        f"{prefix}NODES = ({py_nodes})",
        f"{prefix}LEAVES = ({py_leaves})",
        f"""
def {fn_name}(state):
    logits = list({prefix}BASE)
    for root in {prefix}ROOTS:
        cur = root
        while {prefix}NODES[cur][6] < 0:
            nd = {prefix}NODES[cur]
            fname = {prefix}FEATS[nd[0]]
            if nd[1] == 1:
                go_left = (state.get(fname) == nd[3])
            else:
                v = (1.0 if state.get(fname) else 0.0) if nd[2] == 1 else float(state.get(fname, 0.0))
                go_left = (v <= nd[3])
            cur = nd[4] if go_left else nd[5]
        leaf_vals = {prefix}LEAVES[{prefix}NODES[cur][6]]
        for c in range(len(logits)):
            logits[c] += leaf_vals[c]
    return logits
""",
    ]


def _emit_c_gbdt_block(
    ranker: MultiValidListwiseBoostedRanker,
    schema: dict[str, Any],
    *,
    prefix: str = "T1_GBDT_",
    fn_name: str = "workshop_gbdt_logits",
) -> list[str]:
    flat = _flatten_gbdt_trees(ranker, schema)
    n_actions = len(schema["labels"])
    all_feats = flat["all_feats"]
    num_set = set(flat["num_feats"])
    cat_set = set(flat["cat_feats"])
    num_is_bool = flat["num_is_bool"]
    nodes = flat["nodes"]
    leaves = flat["leaves"]
    roots = flat["tree_roots"]

    lines: list[str] = [
        f"static const double {prefix}BASE[{n_actions}] = {{{','.join(_fmt_float(v) for v in flat['base_scores'])}}};",
        "static inline double workshop_gbdt_num_val(const WorkshopState *state, int f) {",
    ]
    num_cases = [
        (i, fn) for i, fn in enumerate(all_feats) if fn in num_set
    ]
    if not num_cases:
        lines.append("    (void)state; (void)f; return 0.0;")
    else:
        lines.append("    switch (f) {")
        for i, fn in num_cases:
            cf = _c_ident(fn)
            if num_is_bool.get(fn, False):
                lines.append(f"        case {i}: return (state->{cf} != 0.0) ? 1.0 : 0.0;")
            else:
                lines.append(f"        case {i}: return state->{cf};")
        lines.append("        default: return 0.0;")
        lines.append("    }")
    lines.append("}")

    lines.append("static inline const char *workshop_gbdt_cat_val(const WorkshopState *state, int f) {")
    cat_cases = [
        (i, fn) for i, fn in enumerate(all_feats) if fn in cat_set
    ]
    if not cat_cases:
        lines.append("    (void)state; (void)f; return NULL;")
    else:
        lines.append("    switch (f) {")
        for i, fn in cat_cases:
            lines.append(f"        case {i}: return state->{_c_ident(fn)};")
        lines.append("        default: return NULL;")
        lines.append("    }")
    lines.append("}")

    if not roots or not nodes or not leaves:
        lines.extend([
            f"static inline void {fn_name}(const WorkshopState *state, double out_logits[{n_actions}]) {{",
            "    (void)state;",
            f"    for (int c = 0; c < {n_actions}; c++) out_logits[c] = {prefix}BASE[c];",
            "}",
        ])
        return lines

    lines.extend([
        f"#define {prefix}NUM_TREES {len(roots)}",
        f"static const int {prefix}ROOTS[{len(roots)}] = {{{','.join(str(r) for r in roots)}}};",
        f"static const int {prefix}N_FEAT[{len(nodes)}] = {{{','.join(str(n['feat_idx']) for n in nodes)}}};",
        f"static const int {prefix}N_CAT[{len(nodes)}] = {{{','.join(str(n['is_cat']) for n in nodes)}}};",
        f"static const double {prefix}N_THR[{len(nodes)}] = {{{','.join(_fmt_float(n['thr']) for n in nodes)}}};",
        f"static const char * const {prefix}N_CSTR[{len(nodes)}] = {{{','.join(_c_str(n['cat_str']) for n in nodes)}}};",
        f"static const int {prefix}N_LEFT[{len(nodes)}] = {{{','.join(str(n['left']) for n in nodes)}}};",
        f"static const int {prefix}N_RIGHT[{len(nodes)}] = {{{','.join(str(n['right']) for n in nodes)}}};",
        f"static const int {prefix}N_LEAF[{len(nodes)}] = {{{','.join(str(n['leaf']) for n in nodes)}}};",
        f"static const double {prefix}LEAVES[{len(leaves)}][{n_actions}] = {{",
    ])
    for row in leaves:
        lines.append(f"    {{{','.join(_fmt_float(v) for v in row)}}},")
    lines.append("};")
    lines.append(f"""static inline void {fn_name}(const WorkshopState *state, double out_logits[{n_actions}]) {{
    for (int c = 0; c < {n_actions}; c++) out_logits[c] = {prefix}BASE[c];
    for (int t = 0; t < {prefix}NUM_TREES; t++) {{
        int cur = {prefix}ROOTS[t];
        while ({prefix}N_LEAF[cur] < 0) {{
            int f = {prefix}N_FEAT[cur];
            int go_left = 0;
            if ({prefix}N_CAT[cur]) {{
                const char *sv = workshop_gbdt_cat_val(state, f);
                go_left = (sv != NULL && strcmp(sv, {prefix}N_CSTR[cur]) == 0);
            }} else {{
                go_left = (workshop_gbdt_num_val(state, f) <= {prefix}N_THR[cur]);
            }}
            cur = go_left ? {prefix}N_LEFT[cur] : {prefix}N_RIGHT[cur];
        }}
        int lf = {prefix}N_LEAF[cur];
        for (int c = 0; c < {n_actions}; c++) out_logits[c] += {prefix}LEAVES[lf][c];
    }}
}}""")
    return lines


def _parse_bucket_entries(cascade: ThreeTierCascade, schema: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse Tier0 bucket keys into structured integer tuples for zero-malloc C99 parity."""
    t0 = cascade.tier0
    labels = schema["labels"]
    t0_features = sorted(t0.features.keys())
    entries: list[dict[str, Any]] = []
    for key_str, counts in sorted(t0.buckets.items()):
        parts = key_str.split("|") if key_str else []
        kv: dict[str, str] = {}
        for part in parts:
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k] = v
        parsed_fields: list[tuple[str, str, Any]] = []
        for fname in t0_features:
            kind = t0.features[fname]
            raw_v = kv.get(fname, "")
            if kind == "number":
                parsed_fields.append((fname, "number", int(raw_v)))
            elif kind == "boolean":
                parsed_fields.append((fname, "boolean", int(raw_v)))
            elif kind == "category":
                parsed_fields.append((fname, "category", raw_v))
        count_vec = [int(counts.get(lbl, 0)) for lbl in labels]
        entries.append({"fields": parsed_fields, "counts": count_vec, "key": key_str})
    return entries


# ---------------------------------------------------------------------------
# JavaScript (.mjs) Compiler
# ---------------------------------------------------------------------------

def _js_clause(clause: dict[str, Any]) -> str:
    f = json.dumps(clause["field"])
    op = clause["op"]
    val = clause["value"]
    if op == "in":
        arr = json.dumps(list(val))
        return f"({arr}.includes(state[{f}]))"
    v_lit = json.dumps(val)
    js_op = "===" if op == "==" else ("!==" if op == "!=" else op)
    return f"(state[{f}] {js_op} {v_lit})"


def _js_rule_expr(rule: Any) -> str:
    parts: list[str] = []
    if rule.all_of:
        parts.append("(" + " && ".join(_js_clause(c) for c in rule.all_of) + ")")
    if rule.any_of:
        parts.append("(" + " || ".join(_js_clause(c) for c in rule.any_of) + ")")
    return " && ".join(parts) if parts else "false"


def _js_tree_code(node: dict[str, Any] | None, labels: list[str], indent: str = "  ") -> str:
    if node is None:
        return f"{indent}return [{', '.join('0' for _ in labels)}];"
    if "counts" in node:
        vec = [str(int(node["counts"].get(lbl, 0))) for lbl in labels]
        return f"{indent}return [{', '.join(vec)}];"
    feat = json.dumps(node["feature"])
    op = node["op"]
    val = node["value"]
    if op == "<=":
        cond = f"state[{feat}] <= {_fmt_float(val)}"
    else:
        cond = f"state[{feat}] === {json.dumps(val)}"
    left_code = _js_tree_code(node["left"], labels, indent + "  ")
    right_code = _js_tree_code(node["right"], labels, indent + "  ")
    return f"{indent}if ({cond}) {{\n{left_code}\n{indent}}} else {{\n{right_code}\n{indent}}}"


def compile_js(cascade: ThreeTierCascade, *, include_patch_extractor: bool = False) -> str:
    """Compile a ThreeTierCascade into a zero-dependency ES module (< 50 KB)."""
    schema = _collect_schema(cascade)
    labels = schema["labels"]
    t0 = cascade.tier0
    t1 = cascade.tier1
    spec = t1.specialist

    lines: list[str] = [
        "// Generated by workshop.edge_export — standalone zero-dependency ES module",
        f"export const ACTIONS = {json.dumps(labels)};",
        f"export const TIER0_CFG = {json.dumps({'min_support': t0.min_support, 'min_bucket_support': t0.min_bucket_support, 'min_margin': t0.min_margin, 'max_entropy': t0.max_entropy, 'quant_steps': t0.quant_steps, 'features': t0.features, 'seen_categories': t0.seen_categories})};",
        f"export const TIER0_BUCKETS = {json.dumps(t0.buckets)};",
        f"export const TIER1_MIN_CONFIDENCE = {_fmt_float(t1.min_confidence)};",
    ]

    if include_patch_extractor:
        lines.append("""
export function extractPatchDescriptors(patch) {
  const n = patch.length;
  if (n !== 16 && n !== 32) throw new Error("patch must be 16x16 or 32x32");
  const half = n >> 1, band = n >> 2;
  let total = 0, totalSq = 0, maxVal = patch[0][0], peakR = 0, peakC = 0;
  let nw = 0, ne = 0, sw = 0, se = 0;
  let north = 0, south = 0, west = 0, east = 0, center = 0;
  let massSum = 0, massR = 0, massC = 0, gradX = 0, gradY = 0;
  for (let r = 0; r < n; r++) {
    const row = patch[r];
    for (let c = 0; c < n; c++) {
      const v = Number(row[c]);
      total += v; totalSq += v * v;
      if (v > maxVal) { maxVal = v; peakR = r; peakC = c; }
      if (r < half) { if (c < half) nw += v; else ne += v; }
      else { if (c < half) sw += v; else se += v; }
      if (r < band) north += v;
      if (r >= n - band) south += v;
      if (c < band) west += v;
      if (c >= n - band) east += v;
      if (r >= band && r < n - band && c >= band && c < n - band) center += v;
      if (v > 0) { massSum += v; massR += v * r; massC += v * c; }
      if (c + 1 < n) gradX += Math.abs(Number(row[c + 1]) - v);
      if (r + 1 < n) gradY += Math.abs(Number(patch[r + 1][c]) - v);
    }
  }
  const cnt = n * n, qCnt = half * half, bCnt = band * n, cCnt = (2 * band) * (2 * band), denom = n - 1;
  const meanVal = total / cnt;
  const stdVal = Math.sqrt(Math.max(0, totalSq / cnt - meanVal * meanVal));
  return {
    patch_mean: meanVal, patch_std: stdVal, patch_max: maxVal,
    quad_nw: nw / qCnt, quad_ne: ne / qCnt, quad_sw: sw / qCnt, quad_se: se / qCnt,
    corridor_north: north / bCnt, corridor_south: south / bCnt,
    corridor_east: east / bCnt, corridor_west: west / bCnt, corridor_center: center / cCnt,
    grad_x_mean: gradX / (n * (n - 1)), grad_y_mean: gradY / ((n - 1) * n),
    com_x: massSum > 0 ? (massC / massSum) / denom : 0.5,
    com_y: massSum > 0 ? (massR / massSum) / denom : 0.5,
    peak_row_norm: peakR / denom, peak_col_norm: peakC / denom,
  };
}""")

    # Guard admissibility mask
    lines.append("\nexport function admissibilityMask(state, candidates = ACTIONS) {")
    lines.append("  const forbidden = new Set();")
    lines.append("  const triggered = [];")
    for rule in cascade.guard.rules:
        expr = _js_rule_expr(rule)
        forbids = json.dumps(rule.forbid_actions)
        lines.append(f"  if ({expr}) {{ triggered.push({json.dumps(rule.name)}); for (const a of {forbids}) forbidden.add(a); }}")
    lines.append("  const legal = [], masked = [];")
    lines.append("  for (const a of candidates) { if (forbidden.has(a)) masked.push(a); else legal.push(a); }")
    lines.append("  return { legal, masked, triggered_rules: triggered, abstain: legal.length === 0 };")
    lines.append("}")
    lines.append("\nexport function maskLegalActions(state, candidates = ACTIONS) {")
    lines.append("  return admissibilityMask(state, candidates).legal;")
    lines.append("}")

    # Post invariants check
    lines.append("\nfunction checkPostInvariants(state, action) {")
    for inv in cascade.guard.post_invariants:
        expr = _js_rule_expr(inv)
        forbids = json.dumps(inv.forbid_actions)
        lines.append(f"  if ({forbids}.includes(action) && ({expr})) return false;")
    lines.append("  return true;")
    lines.append("}")

    # Tier 0 bucket key & tree
    lines.append("\nfunction tier0BucketKey(state) {")
    t0_feats = sorted(t0.features.keys())
    key_parts: list[str] = []
    for fname in t0_feats:
        kind = t0.features[fname]
        f_lit = json.dumps(fname)
        if kind == "number":
            step = t0.quant_steps.get(fname, 0.25)
            q_expr = f"Math.floor(Number(state[{f_lit}]) / {_fmt_float(step)} + 0.5)" if step > 0 else f"Math.floor(Number(state[{f_lit}]) + 0.5)"
            key_parts.append(f"`{fname}=${{{q_expr}}}`")
        elif kind == "boolean":
            key_parts.append(f"`{fname}=${{state[{f_lit}] ? 1 : 0}}`")
        elif kind == "category":
            key_parts.append(f"`{fname}=${{state[{f_lit}]}}`")
    lines.append(f"  return [{', '.join(key_parts)}].join('|');")
    lines.append("}")

    lines.append("\nfunction tier0TreeCounts(state) {")
    lines.append(_js_tree_code(t0.tree, labels, "  "))
    lines.append("}")

    lines.append("""
function evalCounts(countsArr, legal, reqSupport) {
  const idxMap = new Map();
  for (let i = 0; i < ACTIONS.length; i++) idxMap.set(ACTIONS[i], i);
  let support = 0;
  for (const a of legal) support += countsArr[idxMap.get(a)] || 0;
  if (support === 0) return { abstained: true, action: null, confidence: 0, margin: 0 };
  const probs = legal.map(a => (countsArr[idxMap.get(a)] || 0) / support);
  const order = legal.map((a, i) => ({ a, p: probs[i], ai: idxMap.get(a) ?? 999 })).sort((x, y) => (y.p - x.p) || (x.ai - y.ai));
  const p1 = order[0].p;
  const p2 = order.length > 1 ? order[1].p : 0;
  const margin = Math.max(0, p1 - p2);
  let normH = 0;
  if (legal.length > 1) {
    let rawH = 0;
    for (const p of probs) if (p > 0) rawH -= p * Math.log(p);
    normH = rawH / Math.log(legal.length);
  }
  const ok = support >= reqSupport && margin >= TIER0_CFG.min_margin && normH <= TIER0_CFG.max_entropy;
  return { abstained: !ok, action: ok ? order[0].a : null, confidence: p1, margin };
}

function tier0Predict(state, legal) {
  if (!TIER0_CFG.features || Object.keys(TIER0_CFG.features).length === 0) return { abstained: true };
  for (const [feat, allowed] of Object.entries(TIER0_CFG.seen_categories || {})) {
    if (!allowed.includes(String(state[feat]))) return { abstained: true };
  }
  const bKey = tier0BucketKey(state);
  const bucket = TIER0_BUCKETS[bKey];
  if (bucket) {
    const bArr = ACTIONS.map(a => bucket[a] || 0);
    const bRes = evalCounts(bArr, legal, TIER0_CFG.min_bucket_support);
    if (!bRes.abstained) return bRes;
  }
  return evalCounts(tier0TreeCounts(state), legal, TIER0_CFG.min_support);
}""")

    # Tier 1 PolicyHead or Listwise GBDT
    if spec is not None and _is_listwise_gbdt(spec):
        lines.extend(_emit_js_gbdt_block(spec, schema, prefix="T1_GBDT_", fn_name="gbdtTier1Logits"))
        lines.append("""
function tier1Predict(state, legal) {
  const logits = gbdtTier1Logits(state);
  const allowed = new Set(legal);
  let maxL = -Infinity;
  for (let i = 0; i < ACTIONS.length; i++) {
    if (allowed.has(ACTIONS[i]) && logits[i] > maxL) maxL = logits[i];
  }
  const exps = new Array(ACTIONS.length).fill(0);
  let sumExp = 0;
  for (let i = 0; i < ACTIONS.length; i++) {
    if (allowed.has(ACTIONS[i])) {
      const e = Math.exp(logits[i] - maxL);
      exps[i] = e;
      sumExp += e;
    }
  }
  const order = legal.map((a) => {
    const ai = ACTIONS.indexOf(a);
    return { a, p: sumExp > 0 ? exps[ai] / sumExp : 0, ai: ai >= 0 ? ai : 999 };
  }).sort((u, v) => (v.p - u.p) || (u.ai - v.ai));
  const p1 = order[0].p;
  const p2 = order.length > 1 ? order[1].p : 0;
  if (p1 < TIER1_MIN_CONFIDENCE || !checkPostInvariants(state, order[0].a)) {
    return { abstained: true, action: null, confidence: p1, margin: Math.max(0, p1 - p2) };
  }
  return { abstained: false, action: order[0].a, confidence: p1, margin: Math.max(0, p1 - p2) };
}""")
    elif spec is not None:
        lines.append(f"\nconst T1_NUM_SPECS = {json.dumps(spec.encoder.numeric_specs)};")
        lines.append(f"const T1_CAT_SPECS = {json.dumps(spec.encoder.categorical_specs)};")
        lines.append(f"const T1_POLICY = {json.dumps(spec.policy_head.to_dict())};")
        lines.append("""
function encodeTier1State(state) {
  const x = [];
  for (const s of T1_NUM_SPECS) {
    const raw = s.is_bool ? (state[s.name] ? 1.0 : 0.0) : Number(state[s.name] ?? 0.0);
    x.push((raw - s.mean) / s.std);
  }
  for (const s of T1_CAT_SPECS) {
    const val = state[s.name];
    for (const cat of s.categories) x.push(val === cat ? 1.0 : 0.0);
  }
  return x;
}

function forwardHead(head, x) {
  const dIn = head.input_dim;
  if (head.model_type === "linear") {
    const out = new Array(head.num_classes).fill(0);
    for (let c = 0; c < head.num_classes; c++) {
      let s = head.b1[c];
      for (let i = 0; i < dIn; i++) s += x[i] * head.w1[i][c];
      out[c] = s;
    }
    return out;
  }
  const hDim = head.hidden_dim;
  const h = new Array(hDim);
  for (let j = 0; j < hDim; j++) {
    let s = head.b1[j];
    for (let i = 0; i < dIn; i++) s += x[i] * head.w1[i][j];
    h[j] = s > 0 ? s : 0;
  }
  const out = new Array(head.num_classes).fill(0);
  for (let c = 0; c < head.num_classes; c++) {
    let s = head.b2[c];
    for (let j = 0; j < hDim; j++) s += h[j] * head.w2[j][c];
    out[c] = s;
  }
  return out;
}

function tier1Predict(state, legal) {
  const x = encodeTier1State(state);
  const logits = forwardHead(T1_POLICY, x);
  const allowed = new Set(legal);
  let maxL = -Infinity;
  for (let i = 0; i < ACTIONS.length; i++) {
    if (allowed.has(ACTIONS[i]) && logits[i] > maxL) maxL = logits[i];
  }
  const exps = new Array(ACTIONS.length).fill(0);
  let sumExp = 0;
  for (let i = 0; i < ACTIONS.length; i++) {
    if (allowed.has(ACTIONS[i])) {
      const e = Math.exp(logits[i] - maxL);
      exps[i] = e;
      sumExp += e;
    }
  }
  const order = legal.map((a) => {
    const ai = ACTIONS.indexOf(a);
    return { a, p: sumExp > 0 ? exps[ai] / sumExp : 0, ai: ai >= 0 ? ai : 999 };
  }).sort((u, v) => (v.p - u.p) || (u.ai - v.ai));
  const p1 = order[0].p;
  const p2 = order.length > 1 ? order[1].p : 0;
  if (p1 < TIER1_MIN_CONFIDENCE || !checkPostInvariants(state, order[0].a)) {
    return { abstained: true, action: null, confidence: p1, margin: Math.max(0, p1 - p2) };
  }
  return { abstained: false, action: order[0].a, confidence: p1, margin: Math.max(0, p1 - p2) };
}""")
    else:
        lines.append("\nfunction tier1Predict() { return { abstained: true }; }")

    lines.append("""
export function decide(rawState, candidates = ACTIONS) {
  const state = (rawState && rawState.patch && typeof extractPatchDescriptors === "function")
    ? Object.assign({}, rawState, extractPatchDescriptors(rawState.patch))
    : rawState;
  const mask = admissibilityMask(state, candidates);
  if (mask.legal.length === 0) {
    return {
      action: "abstain_no_legal_action",
      tier_used: "guard",
      repaired: false,
      attempt_count: 0,
      masked_actions: mask.masked,
      guard_verified: true,
      confidence: 1.0,
      margin: 1.0,
    };
  }
  const t0 = tier0Predict(state, mask.legal);
  if (!t0.abstained && checkPostInvariants(state, t0.action)) {
    return {
      action: t0.action,
      tier_used: "tier0",
      repaired: false,
      attempt_count: 1,
      masked_actions: mask.masked,
      guard_verified: true,
      confidence: t0.confidence,
      margin: t0.margin,
    };
  }
  const t1 = tier1Predict(state, mask.legal);
  if (!t1.abstained) {
    return {
      action: t1.action,
      tier_used: "tier1",
      repaired: false,
      attempt_count: 1,
      masked_actions: mask.masked,
      guard_verified: true,
      confidence: t1.confidence,
      margin: t1.margin,
    };
  }
  return {
    action: null,
    tier_used: "tier2",
    repaired: false,
    attempt_count: 2,
    masked_actions: mask.masked,
    guard_verified: false,
    confidence: 0.0,
    margin: 0.0,
  };
}
""")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Python (.py) Compiler
# ---------------------------------------------------------------------------

def _py_clause(clause: dict[str, Any]) -> str:
    f = repr(clause["field"])
    op = clause["op"]
    val = clause["value"]
    if op == "in":
        return f"(state.get({f}) in {repr(tuple(val))})"
    return f"({f} in state and state[{f}] {op} {repr(val)})"


def _py_rule_expr(rule: Any) -> str:
    parts: list[str] = []
    if rule.all_of:
        parts.append("(" + " and ".join(_py_clause(c) for c in rule.all_of) + ")")
    if rule.any_of:
        parts.append("(" + " or ".join(_py_clause(c) for c in rule.any_of) + ")")
    return " and ".join(parts) if parts else "False"


def _py_tree_code(node: dict[str, Any] | None, labels: list[str], indent: str = "    ") -> str:
    if node is None:
        return f"{indent}return [{', '.join('0' for _ in labels)}]"
    if "counts" in node:
        vec = [str(int(node["counts"].get(lbl, 0))) for lbl in labels]
        return f"{indent}return [{', '.join(vec)}]"
    feat = repr(node["feature"])
    op = node["op"]
    val = node["value"]
    cond = f"state[{feat}] <= {_fmt_float(val)}" if op == "<=" else f"state[{feat}] == {repr(val)}"
    left_code = _py_tree_code(node["left"], labels, indent + "    ")
    right_code = _py_tree_code(node["right"], labels, indent + "    ")
    return f"{indent}if {cond}:\n{left_code}\n{indent}else:\n{right_code}"


def compile_py(cascade: ThreeTierCascade, *, include_patch_extractor: bool = False) -> str:
    """Compile a ThreeTierCascade into a pure-stdlib Python module (imports only math, < 50 KB)."""
    schema = _collect_schema(cascade)
    labels = schema["labels"]
    t0 = cascade.tier0
    t1 = cascade.tier1
    spec = t1.specialist

    lines: list[str] = [
        '"""Generated by workshop.edge_export — standalone pure-stdlib edge router."""',
        "import math",
        "",
        f"ACTIONS = {repr(tuple(labels))}",
        f"TIER0_MIN_SUPPORT = {t0.min_support}",
        f"TIER0_MIN_BUCKET_SUPPORT = {t0.min_bucket_support}",
        f"TIER0_MIN_MARGIN = {_fmt_float(t0.min_margin)}",
        f"TIER0_MAX_ENTROPY = {_fmt_float(t0.max_entropy)}",
        f"TIER0_FEATURES = {repr(t0.features)}",
        f"TIER0_QUANT_STEPS = {repr(t0.quant_steps)}",
        f"TIER0_SEEN_CATEGORIES = {repr(t0.seen_categories)}",
        f"TIER0_BUCKETS = {repr(t0.buckets)}",
        f"TIER1_MIN_CONFIDENCE = {_fmt_float(t1.min_confidence)}",
    ]

    if include_patch_extractor:
        lines.append('''
def extract_patch_descriptors(patch):
    n = len(patch)
    if n not in (16, 32):
        raise ValueError("patch must be 16x16 or 32x32")
    half = n // 2
    band = n // 4
    total = total_sq = 0.0
    max_val = float(patch[0][0])
    peak_r = peak_c = 0
    nw = ne = sw = se = 0.0
    north = south = west = east = center = 0.0
    mass_sum = mass_r = mass_c = grad_x = grad_y = 0.0
    for r in range(n):
        row = patch[r]
        for c in range(n):
            v = float(row[c])
            total += v
            total_sq += v * v
            if v > max_val:
                max_val = v; peak_r = r; peak_c = c
            if r < half:
                if c < half: nw += v
                else: ne += v
            else:
                if c < half: sw += v
                else: se += v
            if r < band: north += v
            if r >= n - band: south += v
            if c < band: west += v
            if c >= n - band: east += v
            if band <= r < n - band and band <= c < n - band: center += v
            if v > 0.0:
                mass_sum += v; mass_r += v * r; mass_c += v * c
            if c + 1 < n: grad_x += abs(float(row[c + 1]) - v)
            if r + 1 < n: grad_y += abs(float(patch[r + 1][c]) - v)
    cnt = n * n; q_cnt = half * half; b_cnt = band * n; c_cnt = (2 * band) * (2 * band); denom = float(n - 1)
    mean_val = total / cnt
    std_val = math.sqrt(max(0.0, total_sq / cnt - mean_val * mean_val))
    return {
        "patch_mean": mean_val, "patch_std": std_val, "patch_max": max_val,
        "quad_nw": nw / q_cnt, "quad_ne": ne / q_cnt, "quad_sw": sw / q_cnt, "quad_se": se / q_cnt,
        "corridor_north": north / b_cnt, "corridor_south": south / b_cnt,
        "corridor_east": east / b_cnt, "corridor_west": west / b_cnt, "corridor_center": center / c_cnt,
        "grad_x_mean": grad_x / (n * (n - 1)), "grad_y_mean": grad_y / ((n - 1) * n),
        "com_x": (mass_c / mass_sum) / denom if mass_sum > 0.0 else 0.5,
        "com_y": (mass_r / mass_sum) / denom if mass_sum > 0.0 else 0.5,
        "peak_row_norm": peak_r / denom, "peak_col_norm": peak_c / denom,
    }
''')

    lines.append("\ndef admissibility_mask(state, candidates=None):")
    lines.append("    pool = list(ACTIONS) if candidates is None else list(candidates)")
    lines.append("    forbidden = set()")
    lines.append("    triggered = []")
    for rule in cascade.guard.rules:
        expr = _py_rule_expr(rule)
        lines.append(f"    if {expr}:")
        lines.append(f"        triggered.append({repr(rule.name)})")
        lines.append(f"        forbidden.update({repr(tuple(rule.forbid_actions))})")
    lines.append("    legal = [a for a in pool if a not in forbidden]")
    lines.append("    masked = [a for a in pool if a in forbidden]")
    lines.append("    return {'legal': legal, 'masked': masked, 'triggered_rules': triggered, 'abstain': len(legal) == 0}")

    lines.append("\ndef mask_legal_actions(state, candidates=None):")
    lines.append("    return admissibility_mask(state, candidates)['legal']")

    lines.append("\ndef _check_post_invariants(state, action):")
    for inv in cascade.guard.post_invariants:
        expr = _py_rule_expr(inv)
        lines.append(f"    if action in {repr(tuple(inv.forbid_actions))} and ({expr}):")
        lines.append("        return False")
    lines.append("    return True")

    lines.append("\ndef _tier0_bucket_key(state):")
    parts: list[str] = []
    for fname in sorted(t0.features.keys()):
        kind = t0.features[fname]
        if kind == "number":
            step = t0.quant_steps.get(fname, 0.25)
            if step > 0:
                parts.append(f"'{fname}=' + str(int(math.floor(float(state[{repr(fname)}]) / {_fmt_float(step)} + 0.5)))")
            else:
                parts.append(f"'{fname}=' + str(int(math.floor(float(state[{repr(fname)}]) + 0.5)))")
        elif kind == "boolean":
            parts.append(f"'{fname}=' + ('1' if state[{repr(fname)}] else '0')")
        elif kind == "category":
            parts.append(f"'{fname}=' + str(state[{repr(fname)}])")
    lines.append(f"    return '|'.join([{', '.join(parts)}])")

    lines.append("\ndef _tier0_tree_counts(state):")
    lines.append(_py_tree_code(t0.tree, labels, "    "))

    lines.append("""
_ACTION_IDX = {a: i for i, a in enumerate(ACTIONS)}

def _eval_counts(counts_arr, legal, req_support):
    support = sum(counts_arr[_ACTION_IDX[a]] for a in legal)
    if support == 0:
        return {"abstained": True, "action": None, "confidence": 0.0, "margin": 0.0}
    probs = {a: counts_arr[_ACTION_IDX[a]] / support for a in legal}
    ranked = sorted(legal, key=lambda a: (-probs[a], _ACTION_IDX.get(a, 999)))
    p1 = probs[ranked[0]]
    p2 = probs[ranked[1]] if len(ranked) > 1 else 0.0
    margin = max(0.0, p1 - p2)
    norm_h = 0.0 if len(legal) <= 1 else (-sum(p * math.log(p) for p in probs.values() if p > 0.0) / math.log(len(legal)))
    ok = support >= req_support and margin >= TIER0_MIN_MARGIN and norm_h <= TIER0_MAX_ENTROPY
    return {"abstained": not ok, "action": ranked[0] if ok else None, "confidence": p1, "margin": margin}

def _tier0_predict(state, legal):
    if not TIER0_FEATURES:
        return {"abstained": True}
    for feat, allowed in TIER0_SEEN_CATEGORIES.items():
        if str(state.get(feat)) not in allowed:
            return {"abstained": True}
    b_key = _tier0_bucket_key(state)
    bucket = TIER0_BUCKETS.get(b_key)
    if bucket is not None:
        b_arr = [int(bucket.get(a, 0)) for a in ACTIONS]
        res = _eval_counts(b_arr, legal, TIER0_MIN_BUCKET_SUPPORT)
        if not res["abstained"]:
            return res
    return _eval_counts(_tier0_tree_counts(state), legal, TIER0_MIN_SUPPORT)
""")

    if spec is not None and _is_listwise_gbdt(spec):
        lines.extend(_emit_py_gbdt_block(spec, schema, prefix="T1_GBDT_", fn_name="_gbdt_tier1_logits"))
        lines.append("""
def _tier1_predict(state, legal):
    logits = _gbdt_tier1_logits(state)
    allowed = set(legal)
    max_l = max(logits[_ACTION_IDX[a]] for a in legal)
    exps = [math.exp(logits[i] - max_l) if ACTIONS[i] in allowed else 0.0 for i in range(len(ACTIONS))]
    sum_exp = sum(exps)
    probs = {a: (exps[_ACTION_IDX[a]] / sum_exp if sum_exp > 0.0 else 0.0) for a in legal}
    ranked = sorted(legal, key=lambda a: (-probs[a], _ACTION_IDX.get(a, 999)))
    p1 = probs[ranked[0]]
    p2 = probs[ranked[1]] if len(ranked) > 1 else 0.0
    if p1 < TIER1_MIN_CONFIDENCE or not _check_post_invariants(state, ranked[0]):
        return {"abstained": True, "action": None, "confidence": p1, "margin": max(0.0, p1 - p2)}
    return {"abstained": False, "action": ranked[0], "confidence": p1, "margin": max(0.0, p1 - p2)}
""")
    elif spec is not None:
        lines.append(f"T1_NUM_SPECS = {repr(spec.encoder.numeric_specs)}")
        lines.append(f"T1_CAT_SPECS = {repr(spec.encoder.categorical_specs)}")
        lines.append(f"T1_POLICY = {repr(spec.policy_head.to_dict())}")
        lines.append("""
def _encode_tier1(state):
    x = []
    for s in T1_NUM_SPECS:
        raw = (1.0 if state.get(s["name"]) else 0.0) if s["is_bool"] else float(state.get(s["name"], 0.0))
        x.append((raw - s["mean"]) / s["std"])
    for s in T1_CAT_SPECS:
        val = state.get(s["name"])
        for cat in s["categories"]:
            x.append(1.0 if val == cat else 0.0)
    return x

def _forward_head(head, x):
    d_in = head["input_dim"]
    if head["model_type"] == "linear":
        return [head["b1"][c] + sum(x[i] * head["w1"][i][c] for i in range(d_in)) for c in range(head["num_classes"])]
    h = [max(0.0, head["b1"][j] + sum(x[i] * head["w1"][i][j] for i in range(d_in))) for j in range(head["hidden_dim"])]
    return [head["b2"][c] + sum(h[j] * head["w2"][j][c] for j in range(head["hidden_dim"])) for c in range(head["num_classes"])]

def _tier1_predict(state, legal):
    x = _encode_tier1(state)
    logits = _forward_head(T1_POLICY, x)
    allowed = set(legal)
    max_l = max(logits[_ACTION_IDX[a]] for a in legal)
    exps = [math.exp(logits[i] - max_l) if ACTIONS[i] in allowed else 0.0 for i in range(len(ACTIONS))]
    sum_exp = sum(exps)
    probs = {a: (exps[_ACTION_IDX[a]] / sum_exp if sum_exp > 0.0 else 0.0) for a in legal}
    ranked = sorted(legal, key=lambda a: (-probs[a], _ACTION_IDX.get(a, 999)))
    p1 = probs[ranked[0]]
    p2 = probs[ranked[1]] if len(ranked) > 1 else 0.0
    if p1 < TIER1_MIN_CONFIDENCE or not _check_post_invariants(state, ranked[0]):
        return {"abstained": True, "action": None, "confidence": p1, "margin": max(0.0, p1 - p2)}
    return {"abstained": False, "action": ranked[0], "confidence": p1, "margin": max(0.0, p1 - p2)}
""")
    else:
        lines.append("def _tier1_predict(state, legal):\n    return {'abstained': True}\n")

    lines.append("""
def decide(raw_state, candidates=None):
    state = raw_state
    if isinstance(raw_state, dict) and "patch" in raw_state and "extract_patch_descriptors" in globals():
        state = dict(raw_state)
        state.update(extract_patch_descriptors(raw_state["patch"]))
    mask = admissibility_mask(state, candidates)
    legal = mask["legal"]
    masked = mask["masked"]
    if not legal:
        return {
            "action": "abstain_no_legal_action",
            "tier_used": "guard",
            "repaired": False,
            "attempt_count": 0,
            "masked_actions": masked,
            "guard_verified": True,
            "confidence": 1.0,
            "margin": 1.0,
        }
    t0 = _tier0_predict(state, legal)
    if not t0["abstained"] and _check_post_invariants(state, t0["action"]):
        return {
            "action": t0["action"],
            "tier_used": "tier0",
            "repaired": False,
            "attempt_count": 1,
            "masked_actions": masked,
            "guard_verified": True,
            "confidence": t0["confidence"],
            "margin": t0["margin"],
        }
    t1 = _tier1_predict(state, legal)
    if not t1["abstained"]:
        return {
            "action": t1["action"],
            "tier_used": "tier1",
            "repaired": False,
            "attempt_count": 1,
            "masked_actions": masked,
            "guard_verified": True,
            "confidence": t1["confidence"],
            "margin": t1["margin"],
        }
    return {
        "action": None,
        "tier_used": "tier2",
        "repaired": False,
        "attempt_count": 2,
        "masked_actions": masked,
        "guard_verified": False,
        "confidence": 0.0,
        "margin": 0.0,
    }
""")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# C99 (.h) Compiler
# ---------------------------------------------------------------------------

def _c_clause(clause: dict[str, Any], cat_fields: set[str]) -> str:
    fname = _c_ident(clause["field"])
    op = clause["op"]
    val = clause["value"]
    if clause["field"] in cat_fields or isinstance(val, str) or (op == "in" and isinstance(val, (list, tuple, set)) and all(isinstance(v, str) for v in val)):
        if op == "in":
            parts = [f"(state->{fname} != NULL && strcmp(state->{fname}, {_c_str(str(v))}) == 0)" for v in val]
            return "(" + " || ".join(parts) + ")" if parts else "0"
        if op == "==":
            return f"(state->{fname} != NULL && strcmp(state->{fname}, {_c_str(str(val))}) == 0)"
        if op == "!=":
            return f"(state->{fname} == NULL || strcmp(state->{fname}, {_c_str(str(val))}) != 0)"
        raise ValueError(f"unsupported C string operator {op!r}")
    if op == "in":
        parts = [f"(state->{fname} == {_fmt_float(float(v))})" for v in val]
        return "(" + " || ".join(parts) + ")" if parts else "0"
    num_val = (1.0 if val else 0.0) if isinstance(val, bool) else float(val)
    return f"(state->{fname} {op} {_fmt_float(num_val)})"


def _c_rule_expr(rule: Any, cat_fields: set[str]) -> str:
    parts: list[str] = []
    if rule.all_of:
        parts.append("(" + " && ".join(_c_clause(c, cat_fields) for c in rule.all_of) + ")")
    if rule.any_of:
        parts.append("(" + " || ".join(_c_clause(c, cat_fields) for c in rule.any_of) + ")")
    return " && ".join(parts) if parts else "0"


def _c_tree_code(node: dict[str, Any] | None, labels: list[str], cat_fields: set[str], indent: str = "    ") -> str:
    if node is None:
        return f"{indent}for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) out_counts[i] = 0;"
    if "counts" in node:
        assigns = [f"out_counts[{i}] = {int(node['counts'].get(lbl, 0))};" for i, lbl in enumerate(labels)]
        return f"{indent}{' '.join(assigns)}"
    fname = _c_ident(node["feature"])
    op = node["op"]
    val = node["value"]
    if op == "<=":
        cond = f"state->{fname} <= {_fmt_float(float(val))}"
    elif node["feature"] in cat_fields or isinstance(val, str):
        cond = f"(state->{fname} != NULL && strcmp(state->{fname}, {_c_str(str(val))}) == 0)"
    else:
        num_val = 1.0 if val is True else (0.0 if val is False else float(val))
        cond = f"state->{fname} == {_fmt_float(num_val)}"
    left_code = _c_tree_code(node["left"], labels, cat_fields, indent + "    ")
    right_code = _c_tree_code(node["right"], labels, cat_fields, indent + "    ")
    return f"{indent}if ({cond}) {{\n{left_code}\n{indent}}} else {{\n{right_code}\n{indent}}}"


def _format_c_array_1d(vals: list[float], indent: str = "    ") -> str:
    return indent + ", ".join(_fmt_float(v) for v in vals)


def _format_c_array_2d(mat: list[list[float]], indent: str = "    ") -> str:
    rows = [f"{indent}{{{', '.join(_fmt_float(v) for v in row)}}}" for row in mat]
    return ",\n".join(rows)


def compile_c(cascade: ThreeTierCascade, *, include_patch_extractor: bool = False) -> str:
    """Compile a ThreeTierCascade into a zero-malloc standalone C99 header (< 50 KB)."""
    schema = _collect_schema(cascade)
    labels = schema["labels"]
    label_to_idx = schema["label_to_idx"]
    num_specs = schema["numeric_specs"]
    cat_specs = schema["categorical_specs"]
    cat_fields = {s["name"] for s in cat_specs}
    t0 = cascade.tier0
    t1 = cascade.tier1
    spec = t1.specialist

    n_actions = len(labels)
    lines: list[str] = [
        "/* Generated by workshop.edge_export — standalone zero-malloc C99 header */",
        "#ifndef WORKSHOP_EDGE_CASCADE_H",
        "#define WORKSHOP_EDGE_CASCADE_H",
        "",
        "#include <math.h>",
        "#include <stddef.h>",
        "#include <string.h>",
        "",
        f"#define WORKSHOP_NUM_ACTIONS {n_actions}",
        f"#define WORKSHOP_TIER0_MIN_SUPPORT {t0.min_support}",
        f"#define WORKSHOP_TIER0_MIN_BUCKET_SUPPORT {t0.min_bucket_support}",
        f"#define WORKSHOP_TIER0_MIN_MARGIN {_fmt_float(t0.min_margin)}",
        f"#define WORKSHOP_TIER0_MAX_ENTROPY {_fmt_float(t0.max_entropy)}",
        f"#define WORKSHOP_TIER1_MIN_CONFIDENCE {_fmt_float(t1.min_confidence)}",
        "",
        f"static const char * const WORKSHOP_ACTIONS[{n_actions}] = {{",
        "    " + ", ".join(_c_str(lbl) for lbl in labels),
        "};",
        "",
        "typedef struct {",
    ]
    for s in num_specs:
        lines.append(f"    double {_c_ident(s['name'])};")
    for s in cat_specs:
        lines.append(f"    const char *{_c_ident(s['name'])};")
    if include_patch_extractor:
        lines.append("    double patch[32][32];")
        lines.append("    int patch_size;")
    if not num_specs and not cat_specs and not include_patch_extractor:
        lines.append("    int _unused;")
    lines.extend([
        "} WorkshopState;",
        "",
        "typedef struct {",
        "    int action_index;",
        "    const char *action;",
        "    const char *tier_used;",
        f"    int legal_mask[{n_actions}];",
        "    int legal_count;",
        "    int guard_verified;",
        "    double confidence;",
        "    double margin;",
        "} WorkshopDecision;",
        "",
    ])

    if include_patch_extractor:
        # Map descriptor fields cleanly if present in WorkshopState
        struct_num_set = {s["name"] for s in num_specs}
        assign_lines = []
        for desc_name in PATCH_DESCRIPTOR_NAMES:
            if desc_name in struct_num_set:
                assign_lines.append(f"    state->{_c_ident(desc_name)} = {desc_name};")
        lines.append("static inline void workshop_extract_patch_descriptors(const double patch_flat[32][32], int n, WorkshopState *state) {")
        lines.append("    if (n != 16 && n != 32) return;")
        lines.append("    int half = n / 2, band = n / 4;")
        lines.append("    double total = 0.0, total_sq = 0.0, max_val = patch_flat[0][0];")
        lines.append("    int peak_r = 0, peak_c = 0;")
        lines.append("    double nw = 0.0, ne = 0.0, sw = 0.0, se = 0.0;")
        lines.append("    double north = 0.0, south = 0.0, west = 0.0, east = 0.0, center = 0.0;")
        lines.append("    double mass_sum = 0.0, mass_r = 0.0, mass_c = 0.0, grad_x = 0.0, grad_y = 0.0;")
        lines.append("    for (int r = 0; r < n; r++) {")
        lines.append("        for (int c = 0; c < n; c++) {")
        lines.append("            double v = patch_flat[r][c];")
        lines.append("            total += v; total_sq += v * v;")
        lines.append("            if (v > max_val) { max_val = v; peak_r = r; peak_c = c; }")
        lines.append("            if (r < half) { if (c < half) nw += v; else ne += v; } else { if (c < half) sw += v; else se += v; }")
        lines.append("            if (r < band) north += v; if (r >= n - band) south += v;")
        lines.append("            if (c < band) west += v; if (c >= n - band) east += v;")
        lines.append("            if (r >= band && r < n - band && c >= band && c < n - band) center += v;")
        lines.append("            if (v > 0.0) { mass_sum += v; mass_r += v * r; mass_c += v * c; }")
        lines.append("            if (c + 1 < n) grad_x += fabs(patch_flat[r][c + 1] - v);")
        lines.append("            if (r + 1 < n) grad_y += fabs(patch_flat[r + 1][c] - v);")
        lines.append("        }")
        lines.append("    }")
        lines.append("    double cnt = (double)(n * n), q_cnt = (double)(half * half), b_cnt = (double)(band * n), c_cnt = (double)(4 * band * band), denom = (double)(n - 1);")
        lines.append("    double patch_mean = total / cnt;")
        lines.append("    double vdiff = total_sq / cnt - patch_mean * patch_mean;")
        lines.append("    double patch_std = sqrt(vdiff > 0.0 ? vdiff : 0.0);")
        lines.append("    double patch_max = max_val;")
        lines.append("    double quad_nw = nw / q_cnt, quad_ne = ne / q_cnt, quad_sw = sw / q_cnt, quad_se = se / q_cnt;")
        lines.append("    double corridor_north = north / b_cnt, corridor_south = south / b_cnt, corridor_east = east / b_cnt, corridor_west = west / b_cnt, corridor_center = center / c_cnt;")
        lines.append("    double grad_x_mean = grad_x / (double)(n * (n - 1)), grad_y_mean = grad_y / (double)((n - 1) * n);")
        lines.append("    double com_x = mass_sum > 0.0 ? (mass_c / mass_sum) / denom : 0.5;")
        lines.append("    double com_y = mass_sum > 0.0 ? (mass_r / mass_sum) / denom : 0.5;")
        lines.append("    double peak_row_norm = (double)peak_r / denom, peak_col_norm = (double)peak_c / denom;")
        if assign_lines:
            lines.extend(assign_lines)
        else:
            lines.extend([
                "    (void)state; (void)patch_std; (void)patch_max; (void)quad_nw; (void)quad_ne;",
                "    (void)quad_sw; (void)quad_se; (void)corridor_north; (void)corridor_south;",
                "    (void)corridor_east; (void)corridor_west; (void)corridor_center;",
                "    (void)grad_x_mean; (void)grad_y_mean; (void)com_x; (void)com_y;",
                "    (void)peak_row_norm; (void)peak_col_norm;",
            ])
        lines.append("}")
        lines.append("")

    # Mask function
    lines.append(f"static inline int workshop_mask_actions(const WorkshopState *state, int out_legal[{n_actions}]) {{")
    lines.append(f"    for (int i = 0; i < {n_actions}; i++) out_legal[i] = 1;")
    if not cascade.guard.rules:
        lines.append("    (void)state;")
    for rule in cascade.guard.rules:
        expr = _c_rule_expr(rule, cat_fields)
        forbid_assigns = " ".join(
            f"out_legal[{label_to_idx[a]}] = 0;"
            for a in rule.forbid_actions if a in label_to_idx
        )
        lines.append(f"    if ({expr}) {{ {forbid_assigns} }}")
    lines.append("    int count = 0;")
    lines.append(f"    for (int i = 0; i < {n_actions}; i++) if (out_legal[i]) count++;")
    lines.append("    return count;")
    lines.append("}")
    lines.append("")

    # Post invariants check
    lines.append("static inline int workshop_check_post_invariants(const WorkshopState *state, int action_idx) {")
    if not cascade.guard.post_invariants:
        lines.append("    (void)state; (void)action_idx;")
    else:
        for inv in cascade.guard.post_invariants:
            expr = _c_rule_expr(inv, cat_fields)
            action_checks = " || ".join(f"action_idx == {label_to_idx[a]}" for a in inv.forbid_actions if a in label_to_idx)
            if action_checks:
                lines.append(f"    if (({action_checks}) && ({expr})) return 0;")
    lines.append("    return 1;")
    lines.append("}")
    lines.append("")

    # Tier 0 category guard, buckets, tree
    lines.append("static inline int workshop_tier0_categories_seen(const WorkshopState *state) {")
    seen_cats = t0.seen_categories
    if not seen_cats:
        lines.append("    (void)state;")
    else:
        for fname, allowed in sorted(seen_cats.items()):
            if not allowed:
                lines.append("    (void)state;")
                lines.append("    return 0;")
                break
            cfield = _c_ident(fname)
            checks = " || ".join(f"(state->{cfield} != NULL && strcmp(state->{cfield}, {_c_str(v)}) == 0)" for v in allowed)
            lines.append(f"    if (!({checks})) return 0;")
    lines.append("    return 1;")
    lines.append("}")
    lines.append("")

    bucket_entries = _parse_bucket_entries(cascade, schema)
    t0_feats = sorted(t0.features.keys())
    t0_num_feats = [f for f in t0_feats if t0.features[f] in ("number", "boolean")]
    t0_cat_feats = [f for f in t0_feats if t0.features[f] == "category"]

    lines.append("static inline int workshop_tier0_bucket_lookup(const WorkshopState *state, int out_counts[WORKSHOP_NUM_ACTIONS]) {")
    if not bucket_entries:
        lines.append("    (void)state; (void)out_counts;")
        lines.append("    return 0;")
    else:
        # Compute quantized ints and compare against static table
        for idx, fn in enumerate(t0_num_feats):
            if t0.features[fn] == "number":
                step = t0.quant_steps.get(fn, 0.25)
                if step > 0:
                    lines.append(f"    long long qn_{idx} = (long long)floor(state->{_c_ident(fn)} / {_fmt_float(step)} + 0.5);")
                else:
                    lines.append(f"    long long qn_{idx} = (long long)floor(state->{_c_ident(fn)} + 0.5);")
            else:
                lines.append(f"    long long qn_{idx} = state->{_c_ident(fn)} ? 1 : 0;")

        lines.append(f"    static const long long BUCKET_NUMS[{len(bucket_entries)}][{max(1, len(t0_num_feats))}] = {{")
        for b in bucket_entries:
            fmap = {fn: val for fn, _, val in b["fields"]}
            vals = [str(int(fmap[fn])) for fn in t0_num_feats] or ["0"]
            lines.append(f"        {{{', '.join(vals)}}},")
        lines.append("    };")

        if t0_cat_feats:
            lines.append(f"    static const char * const BUCKET_CATS[{len(bucket_entries)}][{len(t0_cat_feats)}] = {{")
            for b in bucket_entries:
                fmap = {fn: val for fn, _, val in b["fields"]}
                vals = [_c_str(str(fmap[fn])) for fn in t0_cat_feats]
                lines.append(f"        {{{', '.join(vals)}}},")
            lines.append("    };")

        lines.append(f"    static const int BUCKET_COUNTS[{len(bucket_entries)}][{n_actions}] = {{")
        for b in bucket_entries:
            lines.append(f"        {{{', '.join(str(c) for c in b['counts'])}}},")
        lines.append("    };")

        lines.append(f"    for (int b = 0; b < {len(bucket_entries)}; b++) {{")
        conds: list[str] = []
        for idx in range(len(t0_num_feats)):
            conds.append(f"BUCKET_NUMS[b][{idx}] == qn_{idx}")
        for idx, fn in enumerate(t0_cat_feats):
            cf = _c_ident(fn)
            conds.append(f"(state->{cf} != NULL && strcmp(state->{cf}, BUCKET_CATS[b][{idx}]) == 0)")
        lines.append(f"        if ({' && '.join(conds)}) {{")
        lines.append(f"            for (int k = 0; k < {n_actions}; k++) out_counts[k] = BUCKET_COUNTS[b][k];")
        lines.append("            return 1;")
        lines.append("        }")
        lines.append("    }")
        lines.append("    return 0;")
    lines.append("}")
    lines.append("")

    lines.append("static inline void workshop_tier0_tree_counts(const WorkshopState *state, int out_counts[WORKSHOP_NUM_ACTIONS]) {")
    if t0.tree is None or "counts" in t0.tree:
        lines.append("    (void)state;")
    lines.append(_c_tree_code(t0.tree, labels, cat_fields, "    "))
    lines.append("}")
    lines.append("")

    lines.append("""static inline int workshop_eval_counts(
    const int counts[WORKSHOP_NUM_ACTIONS],
    const int legal_mask[WORKSHOP_NUM_ACTIONS],
    int legal_count,
    int req_support,
    int *out_idx,
    double *out_conf,
    double *out_margin
) {
    int support = 0;
    for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {
        if (legal_mask[i]) support += counts[i];
    }
    if (support == 0) return 0;
    int best_idx = -1, second_idx = -1;
    double best_p = -1.0, second_p = 0.0;
    double raw_h = 0.0;
    for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {
        if (!legal_mask[i]) continue;
        double p = (double)counts[i] / (double)support;
        if (p > 0.0) raw_h -= p * log(p);
        if (p > best_p) {
            second_p = best_p; second_idx = best_idx;
            best_p = p; best_idx = i;
        } else if (p > second_p) {
            second_p = p; second_idx = i;
        }
    }
    (void)second_idx;
    if (second_p < 0.0) second_p = 0.0;
    double margin = best_p - second_p;
    if (margin < 0.0) margin = 0.0;
    double norm_h = (legal_count <= 1) ? 0.0 : (raw_h / log((double)legal_count));
    if (support < req_support || margin < WORKSHOP_TIER0_MIN_MARGIN || norm_h > WORKSHOP_TIER0_MAX_ENTROPY) {
        return 0;
    }
    *out_idx = best_idx;
    *out_conf = best_p;
    *out_margin = margin;
    return 1;
}
""")

    # Tier 1 PolicyHead or Listwise GBDT in C99
    if spec is not None and _is_listwise_gbdt(spec):
        lines.extend(_emit_c_gbdt_block(spec, schema, prefix="T1_GBDT_", fn_name="workshop_gbdt_tier1_logits"))
        lines.append("""static inline int workshop_tier1_predict(
    const WorkshopState *state,
    const int legal_mask[WORKSHOP_NUM_ACTIONS],
    int *out_idx,
    double *out_conf,
    double *out_margin
) {
    double logits[WORKSHOP_NUM_ACTIONS];
    workshop_gbdt_tier1_logits(state, logits);
    double max_l = -1e300;
    for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {
        if (legal_mask[i] && logits[i] > max_l) max_l = logits[i];
    }
    double exps[WORKSHOP_NUM_ACTIONS];
    double sum_exp = 0.0;
    for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {
        if (legal_mask[i]) {
            exps[i] = exp(logits[i] - max_l);
            sum_exp += exps[i];
        } else {
            exps[i] = 0.0;
        }
    }
    int best_idx = -1;
    double p1 = -1.0, p2 = 0.0;
    for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {
        if (!legal_mask[i]) continue;
        double p = sum_exp > 0.0 ? (exps[i] / sum_exp) : 0.0;
        if (p > p1) { p2 = p1; p1 = p; best_idx = i; }
        else if (p > p2) { p2 = p; }
    }
    if (p2 < 0.0) p2 = 0.0;
    double margin = p1 - p2;
    if (margin < 0.0) margin = 0.0;
    *out_idx = best_idx;
    *out_conf = p1;
    *out_margin = margin;
    if (p1 < WORKSHOP_TIER1_MIN_CONFIDENCE || !workshop_check_post_invariants(state, best_idx)) {
        return 0;
    }
    return 1;
}""")
    elif spec is not None:
        head = spec.policy_head
        d_in = head.input_dim
        lines.append(f"#define WORKSHOP_T1_DIM {d_in}")
        if head.model_type == "linear":
            lines.append(f"static const double T1_W1[{d_in}][{n_actions}] = {{")
            lines.append(_format_c_array_2d(head.w1.tolist()))
            lines.append("};")
            lines.append(f"static const double T1_B1[{n_actions}] = {{")
            lines.append(_format_c_array_1d(head.b1.tolist()))
            lines.append("};")
        else:
            h_dim = head.hidden_dim
            lines.append(f"#define WORKSHOP_T1_HIDDEN {h_dim}")
            lines.append(f"static const double T1_W1[{d_in}][{h_dim}] = {{")
            lines.append(_format_c_array_2d(head.w1.tolist()))
            lines.append("};")
            lines.append(f"static const double T1_B1[{h_dim}] = {{")
            lines.append(_format_c_array_1d(head.b1.tolist()))
            lines.append("};")
            lines.append(f"static const double T1_W2[{h_dim}][{n_actions}] = {{")
            lines.append(_format_c_array_2d(head.w2.tolist()))
            lines.append("};")
            lines.append(f"static const double T1_B2[{n_actions}] = {{")
            lines.append(_format_c_array_1d(head.b2.tolist()))
            lines.append("};")

        lines.append("")
        lines.append("static inline void workshop_encode_tier1(const WorkshopState *state, double x[WORKSHOP_T1_DIM]) {")
        idx = 0
        for s in spec.encoder.numeric_specs:
            cf = _c_ident(s["name"])
            if s["is_bool"]:
                lines.append(f"    x[{idx}] = ((state->{cf} != 0.0 ? 1.0 : 0.0) - {_fmt_float(s['mean'])}) / {_fmt_float(s['std'])};")
            else:
                lines.append(f"    x[{idx}] = (state->{cf} - {_fmt_float(s['mean'])}) / {_fmt_float(s['std'])};")
            idx += 1
        for s in spec.encoder.categorical_specs:
            cf = _c_ident(s["name"])
            for cat in s["categories"]:
                lines.append(f"    x[{idx}] = (state->{cf} != NULL && strcmp(state->{cf}, {_c_str(cat)}) == 0) ? 1.0 : 0.0;")
                idx += 1
        lines.append("}")
        lines.append("")

        lines.append("""static inline int workshop_tier1_predict(
    const WorkshopState *state,
    const int legal_mask[WORKSHOP_NUM_ACTIONS],
    int *out_idx,
    double *out_conf,
    double *out_margin
) {
    double x[WORKSHOP_T1_DIM];
    workshop_encode_tier1(state, x);
    double logits[WORKSHOP_NUM_ACTIONS];""")
        if head.model_type == "linear":
            lines.append("""    for (int c = 0; c < WORKSHOP_NUM_ACTIONS; c++) {
        double s = T1_B1[c];
        for (int i = 0; i < WORKSHOP_T1_DIM; i++) s += x[i] * T1_W1[i][c];
        logits[c] = s;
    }""")
        else:
            lines.append("""    double h[WORKSHOP_T1_HIDDEN];
    for (int j = 0; j < WORKSHOP_T1_HIDDEN; j++) {
        double s = T1_B1[j];
        for (int i = 0; i < WORKSHOP_T1_DIM; i++) s += x[i] * T1_W1[i][j];
        h[j] = s > 0.0 ? s : 0.0;
    }
    for (int c = 0; c < WORKSHOP_NUM_ACTIONS; c++) {
        double s = T1_B2[c];
        for (int j = 0; j < WORKSHOP_T1_HIDDEN; j++) s += h[j] * T1_W2[j][c];
        logits[c] = s;
    }""")
        lines.append("""    double max_l = -1e300;
    for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {
        if (legal_mask[i] && logits[i] > max_l) max_l = logits[i];
    }
    double exps[WORKSHOP_NUM_ACTIONS];
    double sum_exp = 0.0;
    for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {
        if (legal_mask[i]) {
            exps[i] = exp(logits[i] - max_l);
            sum_exp += exps[i];
        } else {
            exps[i] = 0.0;
        }
    }
    int best_idx = -1;
    double p1 = -1.0, p2 = 0.0;
    for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {
        if (!legal_mask[i]) continue;
        double p = sum_exp > 0.0 ? (exps[i] / sum_exp) : 0.0;
        if (p > p1) { p2 = p1; p1 = p; best_idx = i; }
        else if (p > p2) { p2 = p; }
    }
    if (p2 < 0.0) p2 = 0.0;
    double margin = p1 - p2;
    if (margin < 0.0) margin = 0.0;
    *out_idx = best_idx;
    *out_conf = p1;
    *out_margin = margin;
    if (p1 < WORKSHOP_TIER1_MIN_CONFIDENCE || !workshop_check_post_invariants(state, best_idx)) {
        return 0;
    }
    return 1;
}""")
    else:
        lines.append("""static inline int workshop_tier1_predict(
    const WorkshopState *state, const int legal_mask[WORKSHOP_NUM_ACTIONS],
    int *out_idx, double *out_conf, double *out_margin
) {
    (void)state; (void)legal_mask; *out_idx = -1; *out_conf = 0.0; *out_margin = 0.0;
    return 0;
}""")

    lines.append("")
    lines.append("static inline WorkshopDecision workshop_decide(const WorkshopState *state) {")
    lines.append("    WorkshopDecision dec;")
    lines.append("    dec.action_index = -1;")
    lines.append("    dec.action = NULL;")
    lines.append("    dec.tier_used = \"tier2\";")
    lines.append("    dec.legal_count = workshop_mask_actions(state, dec.legal_mask);")
    lines.append("    dec.guard_verified = 0;")
    lines.append("    dec.confidence = 0.0;")
    lines.append("    dec.margin = 0.0;")
    lines.append("    if (dec.legal_count == 0) {")
    lines.append("        dec.action = \"abstain_no_legal_action\";")
    lines.append("        dec.tier_used = \"guard\";")
    lines.append("        dec.guard_verified = 1;")
    lines.append("        dec.confidence = 1.0;")
    lines.append("        dec.margin = 1.0;")
    lines.append("        return dec;")
    lines.append("    }")
    lines.append("    if (workshop_tier0_categories_seen(state)) {")
    lines.append("        int counts[WORKSHOP_NUM_ACTIONS];")
    lines.append("        int t0_idx = -1; double t0_conf = 0.0, t0_margin = 0.0;")
    if t0.tree is not None:
        lines.append("        if (workshop_tier0_bucket_lookup(state, counts) &&")
        lines.append("            workshop_eval_counts(counts, dec.legal_mask, dec.legal_count, WORKSHOP_TIER0_MIN_BUCKET_SUPPORT, &t0_idx, &t0_conf, &t0_margin) &&")
        lines.append("            workshop_check_post_invariants(state, t0_idx)) {")
        lines.append("            dec.action_index = t0_idx; dec.action = WORKSHOP_ACTIONS[t0_idx]; dec.tier_used = \"tier0\";")
        lines.append("            dec.guard_verified = 1; dec.confidence = t0_conf; dec.margin = t0_margin; return dec;")
        lines.append("        }")
        lines.append("        workshop_tier0_tree_counts(state, counts);")
        lines.append("        if (workshop_eval_counts(counts, dec.legal_mask, dec.legal_count, WORKSHOP_TIER0_MIN_SUPPORT, &t0_idx, &t0_conf, &t0_margin) &&")
        lines.append("            workshop_check_post_invariants(state, t0_idx)) {")
        lines.append("            dec.action_index = t0_idx; dec.action = WORKSHOP_ACTIONS[t0_idx]; dec.tier_used = \"tier0\";")
        lines.append("            dec.guard_verified = 1; dec.confidence = t0_conf; dec.margin = t0_margin; return dec;")
        lines.append("        }")
    else:
        lines.append("        (void)counts; (void)t0_idx; (void)t0_conf; (void)t0_margin;")
    lines.append("    }")
    lines.append("    int t1_idx = -1; double t1_conf = 0.0, t1_margin = 0.0;")
    lines.append("    if (workshop_tier1_predict(state, dec.legal_mask, &t1_idx, &t1_conf, &t1_margin)) {")
    lines.append("        dec.action_index = t1_idx; dec.action = WORKSHOP_ACTIONS[t1_idx]; dec.tier_used = \"tier1\";")
    lines.append("        dec.guard_verified = 1; dec.confidence = t1_conf; dec.margin = t1_margin; return dec;")
    lines.append("    }")
    lines.append("    return dec;")
    lines.append("}")
    lines.append("")
    lines.append("#endif /* WORKSHOP_EDGE_CASCADE_H */")
    lines.append("")
    return "\n".join(lines)


def compile_cascade(
    cascade: ThreeTierCascade,
    *,
    target: str,
    include_patch_extractor: bool = False,
) -> str:
    """Compile a ThreeTierCascade to 'js', 'c', or 'py'."""
    if target == "js":
        return compile_js(cascade, include_patch_extractor=include_patch_extractor)
    if target == "c":
        return compile_c(cascade, include_patch_extractor=include_patch_extractor)
    if target == "py":
        return compile_py(cascade, include_patch_extractor=include_patch_extractor)
    raise ValueError(f"unsupported edge target: {target!r} (expected 'js', 'c', or 'py')")


def verify_edge_parity(
    cascade: ThreeTierCascade,
    states: list[dict[str, Any]],
    *,
    include_patch_extractor: bool = False,
    max_bytes: int = MAX_EDGE_BYTES,
) -> dict[str, Any]:
    """Compile cascade to JS, C99, and Py, assert <50KB each, and verify 100% parity across states."""
    if not states:
        raise ValueError("states must be non-empty")

    schema = _collect_schema(cascade)
    js_src = compile_js(cascade, include_patch_extractor=include_patch_extractor)
    c_src = compile_c(cascade, include_patch_extractor=include_patch_extractor)
    py_src = compile_py(cascade, include_patch_extractor=include_patch_extractor)

    js_bytes = len(js_src.encode("utf-8"))
    c_bytes = len(c_src.encode("utf-8"))
    py_bytes = len(py_src.encode("utf-8"))

    for label, sz in (("js", js_bytes), ("c", c_bytes), ("py", py_bytes)):
        if sz >= max_bytes:
            raise AssertionError(f"compiled {label} artifact size {sz} >= {max_bytes} bytes")

    node_bin = shutil.which("node")
    clang_bin = shutil.which("xcrun") or shutil.which("clang")
    if node_bin is None:
        raise RuntimeError("node executable not found for JS parity verification")
    if clang_bin is None:
        raise RuntimeError("clang executable not found for C99 parity verification")

    # Python baseline predictions
    py_baseline = []
    for st in states:
        res = cascade.decide(st, list(cascade.labels))
        py_baseline.append({
            "action": res["action"] if res["tier_used"] != "tier2" else None,
            "tier_used": res["tier_used"],
            "masked_actions": res["masked_actions"],
            "confidence": float(res["confidence"]) if res["tier_used"] != "tier2" else 0.0,
        })

    with tempfile.TemporaryDirectory(prefix="edge-parity-") as tmp:
        tmp_dir = Path(tmp)
        js_path = tmp_dir / "cascade_edge.mjs"
        c_hdr_path = tmp_dir / "cascade_edge.h"
        py_path = tmp_dir / "cascade_edge.py"
        states_path = tmp_dir / "states.json"

        js_path.write_text(js_src, encoding="utf-8")
        c_hdr_path.write_text(c_src, encoding="utf-8")
        py_path.write_text(py_src, encoding="utf-8")
        states_path.write_text(json.dumps(states), encoding="utf-8")

        # 1. Execute compiled Python module in isolated subprocess
        py_runner = tmp_dir / "run_py.py"
        py_runner.write_text(
            "import json, sys\n"
            f"sys.path.insert(0, {repr(str(tmp_dir))})\n"
            "import cascade_edge\n"
            "states = json.loads(open(sys.argv[1]).read())\n"
            "out = []\n"
            "for st in states:\n"
            "    d = cascade_edge.decide(st)\n"
            "    out.append({'action': d['action'], 'tier_used': d['tier_used'], 'masked_actions': d['masked_actions'], 'confidence': float(d['confidence'])})\n"
            "print(json.dumps(out))\n",
            encoding="utf-8",
        )
        py_proc = subprocess.run(
            [sys.executable, str(py_runner), str(states_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        compiled_py_out = json.loads(py_proc.stdout)

        # 2. Execute compiled ES module in bare Node
        js_runner = tmp_dir / "run_js.mjs"
        js_runner.write_text(
            "import fs from 'node:fs';\n"
            "import { decide } from './cascade_edge.mjs';\n"
            "const states = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
            "const out = states.map(st => {\n"
            "  const d = decide(st);\n"
            "  return { action: d.action, tier_used: d.tier_used, masked_actions: d.masked_actions, confidence: Number(d.confidence) };\n"
            "});\n"
            "process.stdout.write(JSON.stringify(out));\n",
            encoding="utf-8",
        )
        js_proc = subprocess.run(
            [node_bin, str(js_runner), str(states_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        compiled_js_out = json.loads(js_proc.stdout)

        # 3. Compile & execute C99 test binary with -std=c99 -O2 -Wall -Wextra -Werror
        c_driver = tmp_dir / "run_c.c"
        c_bin = tmp_dir / "run_c"
        num_specs = schema["numeric_specs"]
        cat_specs = schema["categorical_specs"]

        c_lines = [
            '#include <stdio.h>',
            '#include "cascade_edge.h"',
            "int main(void) {",
            "    WorkshopState st;",
        ]
        for idx, st in enumerate(states):
            c_lines.append("    {")
            for s in num_specs:
                cf = _c_ident(s["name"])
                raw = st.get(s["name"], 0.0)
                val = (1.0 if raw else 0.0) if s["is_bool"] else float(raw)
                c_lines.append(f"        st.{cf} = {_fmt_float(val)};")
            for s in cat_specs:
                cf = _c_ident(s["name"])
                val = str(st.get(s["name"], ""))
                c_lines.append(f"        st.{cf} = {_c_str(val)};")
            c_lines.extend([
                "        WorkshopDecision d = workshop_decide(&st);",
                "        printf(\"%s|%s|%.17g|\", d.tier_used, d.action ? d.action : \"NULL\", d.confidence);",
                "        int first = 1;",
                "        for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {",
                "            if (!d.legal_mask[i]) {",
                "                if (!first) printf(\",\");",
                "                printf(\"%s\", WORKSHOP_ACTIONS[i]);",
                "                first = 0;",
                "            }",
                "        }",
                "        printf(\"\\n\");",
                "    }",
            ])
        c_lines.extend(["    return 0;", "}"])
        c_driver.write_text("\n".join(c_lines), encoding="utf-8")

        compile_cmd = (
            ["xcrun", "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_driver), "-lm", "-o", str(c_bin)]
            if Path(clang_bin).name == "xcrun"
            else [clang_bin, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_driver), "-lm", "-o", str(c_bin)]
        )
        subprocess.run(compile_cmd, capture_output=True, text=True, check=True)
        c_proc = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True)
        compiled_c_out = []
        for line in c_proc.stdout.strip().splitlines():
            tier_u, act_s, conf_s, masked_s = line.split("|", 3)
            compiled_c_out.append({
                "tier_used": tier_u,
                "action": None if act_s == "NULL" else act_s,
                "confidence": float(conf_s),
                "masked_actions": masked_s.split(",") if masked_s else [],
            })

    if not (len(py_baseline) == len(compiled_py_out) == len(compiled_js_out) == len(compiled_c_out)):
        raise AssertionError("output length mismatch across edge parity targets")

    for idx, base in enumerate(py_baseline):
        for target_name, row in (("py", compiled_py_out[idx]), ("js", compiled_js_out[idx]), ("c", compiled_c_out[idx])):
            if (
                row["action"] != base["action"]
                or row["tier_used"] != base["tier_used"]
                or row["masked_actions"] != base["masked_actions"]
                or abs(float(row["confidence"]) - float(base["confidence"])) > 1e-9
            ):
                raise AssertionError(
                    f"edge parity mismatch at state {idx} for target={target_name}: expected {base}, got {row}"
                )

    return {
        "states_tested": len(states),
        "js_bytes": js_bytes,
        "c_bytes": c_bytes,
        "py_bytes": py_bytes,
        "max_bytes_limit": max_bytes,
        "parity_ok": True,
    }


def _compile_gbdt_json(
    ranker: MultiValidListwiseBoostedRanker,
    guard: ConstraintGuard | None = None,
) -> str:
    payload: dict[str, Any] = {
        "format": "specialist-workshop/gbdt-edge-v1",
        "ranker": ranker.to_dict(),
    }
    if guard is not None:
        payload["guard"] = guard.to_dict()
    return json.dumps(payload, separators=(",", ":"), allow_nan=False)


def _compile_gbdt_js(
    ranker: MultiValidListwiseBoostedRanker,
    guard: ConstraintGuard | None = None,
) -> str:
    schema = _collect_gbdt_schema(ranker, guard)
    labels = schema["labels"]
    lines: list[str] = [
        "// Generated by workshop.edge_export — standalone listwise GBDT ES module",
        f"export const ACTIONS = {json.dumps(labels, separators=(',', ':'))};",
    ]
    lines.append("\nexport function admissibilityMask(state, candidates = ACTIONS) {")
    lines.append("  const forbidden = new Set();")
    lines.append("  const triggered = [];")
    if guard is not None:
        for rule in guard.rules:
            expr = _js_rule_expr(rule)
            forbids = json.dumps(rule.forbid_actions, separators=(",", ":"))
            lines.append(f"  if ({expr}) {{ triggered.push({json.dumps(rule.name)}); for (const a of {forbids}) forbidden.add(a); }}")
    lines.append("  const legal = [], masked = [];")
    lines.append("  for (const a of candidates) { if (forbidden.has(a)) masked.push(a); else legal.push(a); }")
    lines.append("  return { legal, masked, triggered_rules: triggered, abstain: legal.length === 0 };")
    lines.append("}")
    lines.append("\nexport function maskLegalActions(state, candidates = ACTIONS) {")
    lines.append("  return admissibilityMask(state, candidates).legal;")
    lines.append("}")
    lines.extend(_emit_js_gbdt_block(ranker, schema, prefix="GBDT_", fn_name="gbdtLogits"))
    lines.append("""
export function predict(state, legalActions = null) {
  const rawLogits = gbdtLogits(state);
  const logits = {};
  for (let i = 0; i < ACTIONS.length; i++) logits[ACTIONS[i]] = rawLogits[i];
  const pool = legalActions === null ? ACTIONS.slice() : legalActions.slice();
  if (pool.length === 0) {
    const zProbs = {};
    for (const a of ACTIONS) zProbs[a] = 0.0;
    return { action: null, confidence: 0.0, margin: 0.0, probs: zProbs, logits };
  }
  const allowed = new Set(pool);
  let maxL = -Infinity;
  for (let i = 0; i < ACTIONS.length; i++) {
    if (allowed.has(ACTIONS[i]) && rawLogits[i] > maxL) maxL = rawLogits[i];
  }
  const exps = new Array(ACTIONS.length).fill(0.0);
  let sumExp = 0.0;
  for (let i = 0; i < ACTIONS.length; i++) {
    if (allowed.has(ACTIONS[i])) {
      const e = Math.exp(rawLogits[i] - maxL);
      exps[i] = e;
      sumExp += e;
    }
  }
  const probs = {};
  for (let i = 0; i < ACTIONS.length; i++) {
    probs[ACTIONS[i]] = (allowed.has(ACTIONS[i]) && sumExp > 0.0) ? (exps[i] / sumExp) : 0.0;
  }
  const order = pool.map((a, idx) => ({ a, p: probs[a] || 0.0, ai: ACTIONS.indexOf(a), idx }))
    .sort((u, v) => (v.p - u.p) || ((u.ai >= 0 ? u.ai : 999) - (v.ai >= 0 ? v.ai : 999)));
  const p1 = order[0].p;
  const p2 = order.length > 1 ? order[1].p : 0.0;
  return { action: order[0].a, confidence: p1, margin: Math.max(0.0, p1 - p2), probs, logits };
}

export function decide(state, candidates = ACTIONS) {
  const mask = admissibilityMask(state, candidates);
  if (mask.legal.length === 0) {
    const zProbs = {};
    for (const a of ACTIONS) zProbs[a] = 0.0;
    return {
      action: "abstain_no_legal_action",
      legal_actions: [],
      masked_actions: mask.masked,
      guard_verified: true,
      confidence: 1.0,
      margin: 1.0,
      probs: zProbs,
    };
  }
  const pred = predict(state, mask.legal);
  return {
    action: pred.action,
    legal_actions: mask.legal,
    masked_actions: mask.masked,
    guard_verified: true,
    confidence: pred.confidence,
    margin: pred.margin,
    probs: pred.probs,
  };
}
""")
    return "\n".join(lines)


def _compile_gbdt_py(
    ranker: MultiValidListwiseBoostedRanker,
    guard: ConstraintGuard | None = None,
) -> str:
    schema = _collect_gbdt_schema(ranker, guard)
    labels = schema["labels"]
    lines: list[str] = [
        '"""Generated by workshop.edge_export — standalone pure-stdlib listwise GBDT router."""',
        "import math",
        "",
        f"ACTIONS = {repr(tuple(labels))}",
        "_ACTION_IDX = {a: i for i, a in enumerate(ACTIONS)}",
        "",
        "def admissibility_mask(state, candidates=None):",
        "    pool = list(ACTIONS) if candidates is None else list(candidates)",
        "    forbidden = set()",
        "    triggered = []",
    ]
    if guard is not None:
        for rule in guard.rules:
            expr = _py_rule_expr(rule)
            lines.append(f"    if {expr}:")
            lines.append(f"        triggered.append({repr(rule.name)})")
            lines.append(f"        forbidden.update({repr(tuple(rule.forbid_actions))})")
    lines.extend([
        "    legal = [a for a in pool if a not in forbidden]",
        "    masked = [a for a in pool if a in forbidden]",
        "    return {'legal': legal, 'masked': masked, 'triggered_rules': triggered, 'abstain': len(legal) == 0}",
        "",
        "def mask_legal_actions(state, candidates=None):",
        "    return admissibility_mask(state, candidates)['legal']",
        "",
    ])
    lines.extend(_emit_py_gbdt_block(ranker, schema, prefix="GBDT_", fn_name="_gbdt_logits"))
    lines.append("""
def predict(state, legal_actions=None):
    raw_logits = _gbdt_logits(state)
    logits = {ACTIONS[i]: float(raw_logits[i]) for i in range(len(ACTIONS))}
    pool = list(ACTIONS) if legal_actions is None else list(legal_actions)
    if not pool:
        return {
            "action": None,
            "confidence": 0.0,
            "margin": 0.0,
            "probs": {a: 0.0 for a in ACTIONS},
            "logits": logits,
        }
    allowed = set(pool)
    active = [a for a in ACTIONS if a in allowed]
    if not active:
        probs = {a: 0.0 for a in ACTIONS}
    else:
        max_l = max(logits[a] for a in active)
        exps = {a: (math.exp(logits[a] - max_l) if a in allowed else 0.0) for a in ACTIONS}
        total = sum(exps.values())
        probs = {a: (exps[a] / total if total > 0.0 else 0.0) for a in ACTIONS}
    ranked = sorted(pool, key=lambda a: (-probs.get(a, 0.0), _ACTION_IDX.get(a, 999)))
    p1 = float(probs.get(ranked[0], 0.0))
    p2 = float(probs.get(ranked[1], 0.0)) if len(ranked) > 1 else 0.0
    return {
        "action": ranked[0],
        "confidence": p1,
        "margin": max(0.0, p1 - p2),
        "probs": probs,
        "logits": logits,
    }

def decide(state, candidates=None):
    mask = admissibility_mask(state, candidates)
    legal = mask["legal"]
    masked = mask["masked"]
    if not legal:
        return {
            "action": "abstain_no_legal_action",
            "legal_actions": [],
            "masked_actions": masked,
            "guard_verified": True,
            "confidence": 1.0,
            "margin": 1.0,
            "probs": {a: 0.0 for a in ACTIONS},
        }
    pred = predict(state, legal)
    return {
        "action": pred["action"],
        "legal_actions": legal,
        "masked_actions": masked,
        "guard_verified": True,
        "confidence": pred["confidence"],
        "margin": pred["margin"],
        "probs": pred["probs"],
    }
""")
    return "\n".join(lines)


def _compile_gbdt_c(
    ranker: MultiValidListwiseBoostedRanker,
    guard: ConstraintGuard | None = None,
) -> str:
    schema = _collect_gbdt_schema(ranker, guard)
    labels = schema["labels"]
    label_to_idx = schema["label_to_idx"]
    num_specs = schema["numeric_specs"]
    cat_specs = schema["categorical_specs"]
    cat_fields = {s["name"] for s in cat_specs}
    n_actions = len(labels)

    lines: list[str] = [
        "/* Generated by workshop.edge_export — standalone zero-malloc C99 listwise GBDT header */",
        "#ifndef WORKSHOP_GBDT_EDGE_H",
        "#define WORKSHOP_GBDT_EDGE_H",
        "",
        "#include <math.h>",
        "#include <stddef.h>",
        "#include <string.h>",
        "",
        f"#define WORKSHOP_NUM_ACTIONS {n_actions}",
        f"static const char * const WORKSHOP_ACTIONS[{n_actions}] = {{",
        "    " + ", ".join(_c_str(lbl) for lbl in labels),
        "};",
        "",
        "typedef struct {",
    ]
    for s in num_specs:
        lines.append(f"    double {_c_ident(s['name'])};")
    for s in cat_specs:
        lines.append(f"    const char *{_c_ident(s['name'])};")
    if not num_specs and not cat_specs:
        lines.append("    int _unused;")
    lines.extend([
        "} WorkshopState;",
        "",
        "typedef struct {",
        "    int action_index;",
        "    const char *action;",
        f"    int legal_mask[{n_actions}];",
        "    int legal_count;",
        "    int guard_verified;",
        "    double confidence;",
        "    double margin;",
        f"    double probs[{n_actions}];",
        f"    double logits[{n_actions}];",
        "} WorkshopGbdtDecision;",
        "",
        f"static inline int workshop_mask_actions(const WorkshopState *state, int out_legal[{n_actions}]) {{",
        f"    for (int i = 0; i < {n_actions}; i++) out_legal[i] = 1;",
    ])
    if guard is None or not guard.rules:
        lines.append("    (void)state;")
    else:
        for rule in guard.rules:
            expr = _c_rule_expr(rule, cat_fields)
            forbid_assigns = " ".join(
                f"out_legal[{label_to_idx[a]}] = 0;"
                for a in rule.forbid_actions if a in label_to_idx
            )
            lines.append(f"    if ({expr}) {{ {forbid_assigns} }}")
    lines.extend([
        "    int count = 0;",
        f"    for (int i = 0; i < {n_actions}; i++) if (out_legal[i]) count++;",
        "    return count;",
        "}",
        "",
    ])
    lines.extend(_emit_c_gbdt_block(ranker, schema, prefix="GBDT_", fn_name="workshop_gbdt_logits"))
    lines.append("""
static inline WorkshopGbdtDecision workshop_decide(const WorkshopState *state) {
    WorkshopGbdtDecision dec;
    dec.action_index = -1;
    dec.action = NULL;
    dec.legal_count = workshop_mask_actions(state, dec.legal_mask);
    dec.guard_verified = 1;
    dec.confidence = 0.0;
    dec.margin = 0.0;
    workshop_gbdt_logits(state, dec.logits);
    if (dec.legal_count == 0) {
        dec.action = "abstain_no_legal_action";
        dec.confidence = 1.0;
        dec.margin = 1.0;
        for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) dec.probs[i] = 0.0;
        return dec;
    }
    double max_l = -1e300;
    for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {
        if (dec.legal_mask[i] && dec.logits[i] > max_l) max_l = dec.logits[i];
    }
    double exps[WORKSHOP_NUM_ACTIONS];
    double sum_exp = 0.0;
    for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {
        if (dec.legal_mask[i]) {
            exps[i] = exp(dec.logits[i] - max_l);
            sum_exp += exps[i];
        } else {
            exps[i] = 0.0;
        }
    }
    int best_idx = -1;
    double p1 = -1.0, p2 = 0.0;
    for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {
        if (!dec.legal_mask[i]) {
            dec.probs[i] = 0.0;
            continue;
        }
        double p = sum_exp > 0.0 ? (exps[i] / sum_exp) : 0.0;
        dec.probs[i] = p;
        if (p > p1) { p2 = p1; p1 = p; best_idx = i; }
        else if (p > p2) { p2 = p; }
    }
    if (p2 < 0.0) p2 = 0.0;
    double margin = p1 - p2;
    if (margin < 0.0) margin = 0.0;
    dec.action_index = best_idx;
    dec.action = best_idx >= 0 ? WORKSHOP_ACTIONS[best_idx] : NULL;
    dec.confidence = p1;
    dec.margin = margin;
    return dec;
}

#endif /* WORKSHOP_GBDT_EDGE_H */
""")
    return "\n".join(lines)


def compile_gbdt_edge(
    ranker: MultiValidListwiseBoostedRanker,
    *,
    target: str,
    guard: ConstraintGuard | None = None,
) -> str:
    """Compile a MultiValidListwiseBoostedRanker to standalone 'json', 'py', 'js'/'mjs', or 'c'/'h'."""
    t = target.lower()
    if t == "json":
        return _compile_gbdt_json(ranker, guard)
    if t in ("js", "mjs"):
        return _compile_gbdt_js(ranker, guard)
    if t == "py":
        return _compile_gbdt_py(ranker, guard)
    if t in ("c", "h"):
        return _compile_gbdt_c(ranker, guard)
    raise ValueError(f"unsupported GBDT edge target: {target!r} (expected 'json', 'py', 'js'/'mjs', or 'c'/'h')")


def verify_gbdt_edge_parity(
    ranker: MultiValidListwiseBoostedRanker,
    states: list[dict[str, Any]],
    *,
    guard: ConstraintGuard | None = None,
    max_bytes: int = MAX_EDGE_BYTES,
    prob_tol: float = 1e-9,
) -> dict[str, Any]:
    """Compile GBDT ranker to JSON, Py, JS, and C99, assert <50KB, and verify 100% parity."""
    if not states:
        raise ValueError("states must be non-empty")

    schema = _collect_gbdt_schema(ranker, guard)
    labels = schema["labels"]

    json_src = compile_gbdt_edge(ranker, target="json", guard=guard)
    py_src = compile_gbdt_edge(ranker, target="py", guard=guard)
    js_src = compile_gbdt_edge(ranker, target="js", guard=guard)
    c_src = compile_gbdt_edge(ranker, target="c", guard=guard)

    json_bytes = len(json_src.encode("utf-8"))
    py_bytes = len(py_src.encode("utf-8"))
    js_bytes = len(js_src.encode("utf-8"))
    c_bytes = len(c_src.encode("utf-8"))

    for lbl, sz in (("json", json_bytes), ("py", py_bytes), ("js", js_bytes), ("c", c_bytes)):
        if sz >= max_bytes:
            raise AssertionError(f"compiled GBDT {lbl} artifact size {sz} >= {max_bytes} bytes")

    node_bin = shutil.which("node")
    clang_bin = shutil.which("xcrun") or shutil.which("clang")
    if node_bin is None:
        raise RuntimeError("node executable not found for GBDT JS parity verification")
    if clang_bin is None:
        raise RuntimeError("clang executable not found for GBDT C99 parity verification")

    # Baseline in-memory Python
    py_baseline: list[dict[str, Any]] = []
    for st in states:
        if guard is not None:
            mask = guard.admissibility_mask(st, labels)
            legal = mask["legal"]
            masked = mask["masked"]
        else:
            legal = list(labels)
            masked = []
        if not legal:
            py_baseline.append({
                "action": "abstain_no_legal_action",
                "masked_actions": masked,
                "confidence": 1.0,
                "margin": 1.0,
                "probs": {a: 0.0 for a in labels},
            })
        else:
            pred = ranker.predict(st, legal)
            py_baseline.append({
                "action": pred["action"],
                "masked_actions": masked,
                "confidence": float(pred["confidence"]),
                "margin": float(pred["margin"]),
                "probs": {a: float(pred["probs"][a]) for a in labels},
            })

    # Verify JSON reload parity
    json_payload = json.loads(json_src)
    reloaded = MultiValidListwiseBoostedRanker.from_dict(json_payload["ranker"])
    reloaded_guard = ConstraintGuard.from_dict(json_payload["guard"]) if json_payload.get("guard") else None
    json_out: list[dict[str, Any]] = []
    for st in states:
        if reloaded_guard is not None:
            m = reloaded_guard.admissibility_mask(st, list(reloaded.labels))
            leg, msk = m["legal"], m["masked"]
        else:
            leg, msk = list(reloaded.labels), []
        if not leg:
            json_out.append({
                "action": "abstain_no_legal_action",
                "masked_actions": msk,
                "confidence": 1.0,
                "margin": 1.0,
                "probs": {a: 0.0 for a in labels},
            })
        else:
            pr = reloaded.predict(st, leg)
            json_out.append({
                "action": pr["action"],
                "masked_actions": msk,
                "confidence": float(pr["confidence"]),
                "margin": float(pr["margin"]),
                "probs": {a: float(pr["probs"][a]) for a in labels},
            })

    with tempfile.TemporaryDirectory(prefix="gbdt-edge-parity-") as tmp:
        tmp_dir = Path(tmp)
        py_path = tmp_dir / "gbdt_edge.py"
        js_path = tmp_dir / "gbdt_edge.mjs"
        c_hdr_path = tmp_dir / "gbdt_edge.h"
        states_path = tmp_dir / "states.json"

        py_path.write_text(py_src, encoding="utf-8")
        js_path.write_text(js_src, encoding="utf-8")
        c_hdr_path.write_text(c_src, encoding="utf-8")
        states_path.write_text(json.dumps(states), encoding="utf-8")

        # 1. Execute compiled Python module
        py_runner = tmp_dir / "run_py.py"
        py_runner.write_text(
            "import json, sys\n"
            f"sys.path.insert(0, {repr(str(tmp_dir))})\n"
            "import gbdt_edge\n"
            "states = json.loads(open(sys.argv[1]).read())\n"
            "out = [gbdt_edge.decide(st) for st in states]\n"
            "print(json.dumps(out))\n",
            encoding="utf-8",
        )
        py_proc = subprocess.run(
            [sys.executable, str(py_runner), str(states_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        compiled_py_out = json.loads(py_proc.stdout)

        # 2. Execute compiled ES module in Node.js
        js_runner = tmp_dir / "run_js.mjs"
        js_runner.write_text(
            "import fs from 'node:fs';\n"
            "import { decide } from './gbdt_edge.mjs';\n"
            "const states = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));\n"
            "const out = states.map(st => decide(st));\n"
            "process.stdout.write(JSON.stringify(out));\n",
            encoding="utf-8",
        )
        js_proc = subprocess.run(
            [node_bin, str(js_runner), str(states_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        compiled_js_out = json.loads(js_proc.stdout)

        # 3. Compile & execute C99 binary with -std=c99 -O2 -Wall -Wextra -Werror
        c_driver = tmp_dir / "run_c.c"
        c_bin = tmp_dir / "run_c"
        num_specs = schema["numeric_specs"]
        cat_specs = schema["categorical_specs"]

        c_lines = [
            "#include <stdio.h>",
            '#include "gbdt_edge.h"',
            "int main(void) {",
            "    WorkshopState st;",
        ]
        for st in states:
            c_lines.append("    {")
            for s in num_specs:
                cf = _c_ident(s["name"])
                raw = st.get(s["name"], 0.0)
                val = (1.0 if raw else 0.0) if s["is_bool"] else float(raw)
                c_lines.append(f"        st.{cf} = {_fmt_float(val)};")
            for s in cat_specs:
                cf = _c_ident(s["name"])
                val = str(st.get(s["name"], ""))
                c_lines.append(f"        st.{cf} = {_c_str(val)};")
            c_lines.extend([
                "        WorkshopGbdtDecision d = workshop_decide(&st);",
                '        printf("%s|%.17g|%.17g|", d.action ? d.action : "NULL", d.confidence, d.margin);',
                "        int first = 1;",
                "        for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {",
                "            if (!d.legal_mask[i]) {",
                '                if (!first) printf(",");',
                '                printf("%s", WORKSHOP_ACTIONS[i]);',
                "                first = 0;",
                "            }",
                "        }",
                '        printf("|");',
                "        for (int i = 0; i < WORKSHOP_NUM_ACTIONS; i++) {",
                '            if (i > 0) printf(",");',
                '            printf("%.17g", d.probs[i]);',
                "        }",
                '        printf("\\n");',
                "    }",
            ])
        c_lines.extend(["    return 0;", "}"])
        c_driver.write_text("\n".join(c_lines), encoding="utf-8")

        compile_cmd = (
            ["xcrun", "clang", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_driver), "-lm", "-o", str(c_bin)]
            if Path(clang_bin).name == "xcrun"
            else [clang_bin, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(c_driver), "-lm", "-o", str(c_bin)]
        )
        subprocess.run(compile_cmd, capture_output=True, text=True, check=True)
        c_proc = subprocess.run([str(c_bin)], capture_output=True, text=True, check=True)
        compiled_c_out: list[dict[str, Any]] = []
        for line in c_proc.stdout.strip().splitlines():
            act_s, conf_s, marg_s, masked_s, probs_s = line.split("|", 4)
            prob_vals = [float(x) for x in probs_s.split(",")]
            compiled_c_out.append({
                "action": None if act_s == "NULL" else act_s,
                "confidence": float(conf_s),
                "margin": float(marg_s),
                "masked_actions": masked_s.split(",") if masked_s else [],
                "probs": {labels[i]: prob_vals[i] for i in range(len(labels))},
            })

    max_prob_diff = 0.0
    for idx, base in enumerate(py_baseline):
        for target_name, row in (
            ("json", json_out[idx]),
            ("py", compiled_py_out[idx]),
            ("js", compiled_js_out[idx]),
            ("c", compiled_c_out[idx]),
        ):
            if row["action"] != base["action"] or row["masked_actions"] != base["masked_actions"]:
                raise AssertionError(
                    f"GBDT edge parity mismatch at state {idx} target={target_name}: "
                    f"expected action={base['action']} masked={base['masked_actions']}, "
                    f"got action={row['action']} masked={row['masked_actions']}"
                )
            for lbl in labels:
                diff = abs(float(row["probs"][lbl]) - float(base["probs"][lbl]))
                if diff > max_prob_diff:
                    max_prob_diff = diff
                if diff > prob_tol:
                    raise AssertionError(
                        f"GBDT prob parity mismatch at state {idx} target={target_name} label={lbl}: "
                        f"diff={diff} > {prob_tol}"
                    )
            if abs(float(row["confidence"]) - float(base["confidence"])) > prob_tol:
                raise AssertionError(f"GBDT confidence mismatch at state {idx} target={target_name}")
            if abs(float(row["margin"]) - float(base["margin"])) > prob_tol:
                raise AssertionError(f"GBDT margin mismatch at state {idx} target={target_name}")

    return {
        "states_tested": len(states),
        "json_bytes": json_bytes,
        "py_bytes": py_bytes,
        "js_bytes": js_bytes,
        "c_bytes": c_bytes,
        "max_bytes_limit": max_bytes,
        "max_prob_diff": max_prob_diff,
        "parity_ok": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile a serialized ThreeTierCascade to JS, C99, or Python.")
    parser.add_argument("--cascade", required=True, help="Path to serialized ThreeTierCascade JSON file.")
    parser.add_argument("--target", required=True, choices=("js", "c", "py"), help="Compilation target.")
    parser.add_argument("--out", required=True, help="Output file path (.mjs, .h, or .py).")
    parser.add_argument("--verify-cases", default=None, help="Optional JSON file of states/cases for parity verification.")
    parser.add_argument("--include-patch-extractor", action="store_true", help="Include 16x16/32x32 patch descriptor extraction.")
    args = parser.parse_args(argv)

    payload = json.loads(Path(args.cascade).read_text(encoding="utf-8"))
    cascade = cascade_from_dict(payload)
    compiled = compile_cascade(
        cascade,
        target=args.target,
        include_patch_extractor=args.include_patch_extractor,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(compiled, encoding="utf-8")
    byte_len = len(compiled.encode("utf-8"))
    if byte_len >= MAX_EDGE_BYTES:
        raise SystemExit(f"Error: compiled artifact {out_path} is {byte_len} bytes (>= {MAX_EDGE_BYTES})")

    result: dict[str, Any] = {"target": args.target, "out": str(out_path), "bytes": byte_len}
    if args.verify_cases:
        raw_cases = json.loads(Path(args.verify_cases).read_text(encoding="utf-8"))
        states = [c["state"] if isinstance(c, dict) and "state" in c else c for c in raw_cases]
        result["parity"] = verify_edge_parity(
            cascade,
            states,
            include_patch_extractor=args.include_patch_extractor,
        )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
