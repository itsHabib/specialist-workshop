"""Four-target proof-carrying edge compiler for verified finite-cell policies.

Compiles a ``VerifiedEdgePolicy`` into standalone zero-dependency deployment
modules across Python (``.py``), ECMAScript modules (``.mjs``), Go (``.go``),
and zero-malloc ISO C99 headers (``.h``), each embedding:
1. Exact ``CellSpace`` bucket lookup with out-of-domain (``ood_alert``)
   detection and clamped safe fallback indexing.
2. Reproducible ``PolicyProofCertificate`` SHA-256 digest binding and standalone
   ``certificate.json`` verification.
3. Zero-dependency rolling drift canary using ``lgamma`` exact hypergeometric
   upper-tail step-change tests with ``reset`` support.
4. Sealed ``workshop.contract_lock`` all-target artifact hash locking, property
   and planted-mutant verification, and four-language execution parity checks.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

from .cegis_repair import VerifiedEdgePolicy
from .contract_lock import (
    ContractTamperError,
    _digest as _contract_digest,
    _generated as _contract_generated,
    _spec as _load_contract_spec,
    seal_contract,
    verify_contract,
)
from .rule_prover import CellSpace, FeatureAxis, PolicyProofCertificate


MAX_PROOF_EDGE_BYTES = 25_000
MAX_PROOF_ACTION_COUNT = 65_535
_SUPPORTED_TARGETS = ("py", "mjs", "go", "c")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_GO_MODULE_RE = re.compile(r"^[A-Za-z0-9._~-]+(?:/[A-Za-z0-9._~-]+)*$")

_GO_RESERVED_KEYWORDS = frozenset({
    "break",
    "case",
    "chan",
    "const",
    "continue",
    "default",
    "defer",
    "else",
    "fallthrough",
    "for",
    "func",
    "go",
    "goto",
    "if",
    "import",
    "interface",
    "map",
    "package",
    "range",
    "return",
    "select",
    "struct",
    "switch",
    "type",
    "var",
})

_GO_BUILD_TAG_SUFFIXES = (
    "_linux",
    "_darwin",
    "_windows",
    "_freebsd",
    "_openbsd",
    "_netbsd",
    "_dragonfly",
    "_solaris",
    "_illumos",
    "_aix",
    "_android",
    "_ios",
    "_plan9",
    "_zos",
    "_js",
    "_wasip1",
    "_amd64",
    "_arm64",
    "_386",
    "_arm",
    "_wasm",
    "_ppc64",
    "_ppc64le",
    "_mips",
    "_mipsle",
    "_mips64",
    "_mips64le",
    "_riscv64",
    "_s390x",
    "_loong64",
)


@dataclass(frozen=True)
class ProofCarryingBundleReport:
    """Manifest emitted after compiling and sealing a multi-target edge bundle."""

    out_dir: str
    certificate_sha256: str
    contract_lock_sha256: str
    targets_emitted: dict[str, str]
    byte_sizes: dict[str, int]
    contract_path: str
    lock_path: str
    certificate_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = {
            "out_dir": self.out_dir,
            "certificate_sha256": self.certificate_sha256,
            "contract_lock_sha256": self.contract_lock_sha256,
            "targets_emitted": dict(self.targets_emitted),
            "byte_sizes": dict(self.byte_sizes),
            "contract_path": self.contract_path,
            "lock_path": self.lock_path,
        }
        if self.certificate_path:
            out["certificate_path"] = self.certificate_path
        return out


def _fmt_float(value: int | float) -> str:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"expected finite float literal, got {value!r}")
    if fval == 0.0:
        fval = 0.0
    text = repr(fval)
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text


def _c_string(value: str) -> str:
    raw = value.encode("utf-8")
    parts: list[str] = []
    for i, b in enumerate(raw):
        if b == 0x5C:
            parts.append("\\\\")
        elif b == 0x22:
            parts.append('\\"')
        elif b == 0x0A:
            parts.append("\\n")
        elif b == 0x0D:
            parts.append("\\r")
        elif b == 0x09:
            parts.append("\\t")
        elif b == 0x3F and (
            (i > 0 and raw[i - 1] == 0x3F) or (i + 1 < len(raw) and raw[i + 1] == 0x3F)
        ):
            parts.append("\\?")
        elif b < 0x20 or b >= 0x7F:
            parts.append(f"\\{b:03o}")
        else:
            parts.append(chr(b))
    return '"' + "".join(parts) + '"'


def _go_string(value: str) -> str:
    parts: list[str] = []
    for ch in value:
        code = ord(ch)
        if ch == "\\":
            parts.append("\\\\")
        elif ch == '"':
            parts.append('\\"')
        elif ch == "\n":
            parts.append("\\n")
        elif ch == "\r":
            parts.append("\\r")
        elif ch == "\t":
            parts.append("\\t")
        elif code > 0xFFFF:
            parts.append(f"\\U{code:08x}")
        elif code < 0x20 or code >= 0x7F:
            parts.append(f"\\u{code:04x}")
        else:
            parts.append(ch)
    return '"' + "".join(parts) + '"'


def _c_field_names(axes: Sequence[FeatureAxis]) -> tuple[str, ...]:
    used: set[str] = set()
    names: list[str] = []
    for idx, axis in enumerate(axes):
        cleaned = re.sub(r"[^A-Za-z0-9_]", "_", axis.name)
        base = f"f_{cleaned}" if cleaned else f"f_{idx}"
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        names.append(candidate)
    return tuple(names)


def _validate_clean_text(value: str, label: str) -> None:
    if "\x00" in value:
        raise ValueError(f"{label} must not contain NUL bytes")
    for ch in value:
        if 0xD800 <= ord(ch) <= 0xDFFF:
            raise ValueError(f"{label} must not contain unpaired UTF-16 surrogates")


def _validate_go_module(go_module: str) -> str:
    if not isinstance(go_module, str) or not _GO_MODULE_RE.fullmatch(go_module):
        raise ValueError(
            f"go_module must be a clean module path without whitespace, quotes, or control chars, got {go_module!r}"
        )
    segments = go_module.split("/")
    if any(seg in {".", ".."} for seg in segments):
        raise ValueError(f"go_module must not contain dot path segments, got {go_module!r}")
    return go_module


def _validate_go_package_name(package_name: str) -> None:
    if not isinstance(package_name, str) or not _IDENT_RE.fullmatch(package_name):
        raise ValueError(f"package_name must be a valid identifier, got {package_name!r}")
    if package_name == "_" or package_name in _GO_RESERVED_KEYWORDS:
        raise ValueError(
            f"package_name must not be '_' or a Go reserved keyword, got {package_name!r}"
        )


def _validate_bundle_stem(stem: str) -> None:
    if not isinstance(stem, str) or not _IDENT_RE.fullmatch(stem):
        raise ValueError(f"stem must be a valid identifier, got {stem!r}")
    if stem == "_" or stem in _GO_RESERVED_KEYWORDS:
        raise ValueError(f"stem must not be '_' or a Go reserved keyword, got {stem!r}")
    if stem == "contract":
        raise ValueError("stem must not be 'contract' because bundle emits contract.py")
    if stem.endswith("_test"):
        raise ValueError(
            f"stem must not end with '_test' (Go test-only file suffix), got {stem!r}"
        )
    for suffix in _GO_BUILD_TAG_SUFFIXES:
        if stem.endswith(suffix):
            raise ValueError(
                f"stem must not end with Go OS/arch build-tag suffix {suffix!r}, got {stem!r}"
            )


def _validate_numeric_axis_float64(axis: FeatureAxis) -> tuple[tuple[float, ...], tuple[int, ...]]:
    """Verify every numeric axis point is finite, exact for ints, and strictly ordered in IEEE-754 float64."""
    if axis.lo is None or axis.hi is None:
        raise ValueError(f"numeric axis {axis.name!r} is missing bounds")

    raw_declared = (axis.lo, *axis.thresholds, axis.hi)
    for point in (*raw_declared, *axis.values):
        if isinstance(point, bool) or not isinstance(point, (int, float)):
            raise ValueError(f"numeric axis {axis.name!r} contains non-numeric point {point!r}")
        try:
            fp = float(point)
        except OverflowError as exc:
            raise ValueError(
                f"numeric axis {axis.name!r} point {point!r} overflows IEEE-754 float64"
            ) from exc
        if not math.isfinite(fp):
            raise ValueError(
                f"numeric axis {axis.name!r} point {point!r} is not finite in IEEE-754 float64"
            )
        if type(point) is int and (abs(point) > (1 << 53) - 1 or int(fp) != point):
            raise ValueError(
                f"numeric axis {axis.name!r} integer point {point!r} exceeds exact IEEE-754 "
                "float64 safe-integer precision and is not distinctly representable across "
                "cross-language targets"
            )

    float_values = tuple(float(v) for v in axis.values)
    for idx in range(len(float_values) - 1):
        if not (float_values[idx] < float_values[idx + 1]):
            raise ValueError(
                f"numeric axis {axis.name!r} points {axis.values[idx]!r} and "
                f"{axis.values[idx + 1]!r} collapse and are not distinctly representable in "
                "IEEE-754 float64 across cross-language targets"
            )

    boundaries = (
        (float(axis.lo),)
        if axis.lo == axis.hi
        else tuple(float(x) for x in (axis.lo, *axis.thresholds, axis.hi))
    )
    for idx in range(len(boundaries) - 1):
        if not (boundaries[idx] < boundaries[idx + 1]):
            raise ValueError(
                f"numeric axis {axis.name!r} boundaries collapse in IEEE-754 float64 across "
                "cross-language targets"
            )

    val_to_pos = {fv: idx for idx, fv in enumerate(float_values)}
    if len(val_to_pos) != len(axis.values):
        raise ValueError(
            f"numeric axis {axis.name!r} representative values are not distinct in IEEE-754 float64"
        )
    boundary_pos = tuple(val_to_pos[b] for b in boundaries)
    return boundaries, boundary_pos


def _validate_compile_inputs(
    policy: VerifiedEdgePolicy,
    *,
    package_name: str,
    drift_p_threshold: float,
    max_target_bytes: int = MAX_PROOF_EDGE_BYTES,
) -> None:
    if not isinstance(policy, VerifiedEdgePolicy):
        raise TypeError(f"policy must be a VerifiedEdgePolicy, got {type(policy).__name__}")
    _validate_go_package_name(package_name)
    if (
        isinstance(drift_p_threshold, bool)
        or not isinstance(drift_p_threshold, (int, float))
        or not math.isfinite(float(drift_p_threshold))
        or not (0.0 < float(drift_p_threshold) < 1.0)
    ):
        raise ValueError(f"drift_p_threshold must be in (0, 1), got {drift_p_threshold!r}")
    if isinstance(max_target_bytes, bool) or not isinstance(max_target_bytes, int) or max_target_bytes < 1:
        raise ValueError(f"max_target_bytes must be a positive integer, got {max_target_bytes!r}")
    n_actions = len(policy.certificate.action_order)
    if n_actions > MAX_PROOF_ACTION_COUNT:
        raise ValueError(
            f"action_order length {n_actions} exceeds MAX_PROOF_ACTION_COUNT={MAX_PROOF_ACTION_COUNT}"
        )
    for idx, act in enumerate(policy.certificate.action_order):
        _validate_clean_text(act, f"action_order[{idx}]")
    for axis in policy.cell_space.axes:
        _validate_clean_text(axis.name, f"axis.name {axis.name!r}")
        if axis.kind == "numeric":
            _validate_numeric_axis_float64(axis)
        elif axis.kind == "categorical":
            if not all(type(v) is str for v in axis.values):
                raise ValueError(
                    f"categorical axis {axis.name!r} must use string labels for portable compilation"
                )
            for v_idx, cat_val in enumerate(axis.values):
                _validate_clean_text(cat_val, f"axis {axis.name!r} value[{v_idx}]")
        elif axis.kind != "boolean":
            raise ValueError(f"unsupported axis kind: {axis.kind!r}")


def _validate_policy_and_params(
    policy: VerifiedEdgePolicy,
    *,
    package_name: str,
    drift_p_threshold: float,
    max_target_bytes: int = MAX_PROOF_EDGE_BYTES,
) -> None:
    _validate_compile_inputs(
        policy,
        package_name=package_name,
        drift_p_threshold=drift_p_threshold,
        max_target_bytes=max_target_bytes,
    )


def _extract_policy_ir(policy: VerifiedEdgePolicy) -> dict[str, Any]:
    space = policy.cell_space
    action_order = tuple(policy.certificate.action_order)
    rank_by_action = {act: idx for idx, act in enumerate(action_order)}
    effective_actions = [policy.evaluate(space.cell_at(i)) for i in range(space.cell_count)]
    effective_ranks = [rank_by_action[act] for act in effective_actions]

    axes_ir: list[dict[str, Any]] = []
    for axis in space.axes:
        if axis.kind == "numeric":
            boundaries, boundary_pos = _validate_numeric_axis_float64(axis)
            axes_ir.append({
                "name": axis.name,
                "kind": "numeric",
                "size": len(axis.values),
                "boundaries": boundaries,
                "boundary_pos": boundary_pos,
            })
        elif axis.kind == "categorical":
            cats = tuple(str(v) for v in axis.values)
            other_idx = cats.index("__other__") if "__other__" in cats else -1
            axes_ir.append({
                "name": axis.name,
                "kind": "categorical",
                "size": len(cats),
                "values": cats,
                "other_idx": other_idx,
            })
        elif axis.kind == "boolean":
            axes_ir.append({
                "name": axis.name,
                "kind": "boolean",
                "size": 2,
            })
        else:
            raise ValueError(f"unsupported axis kind: {axis.kind!r}")

    return {
        "certificate_sha256": policy.certificate.certificate_sha256,
        "action_order": action_order,
        "ranks": effective_ranks,
        "cell_count": space.cell_count,
        "axes": axes_ir,
        "monotone_specs": tuple(
            (spec.feature, spec.direction) for spec in policy.certificate.monotone_specs
        ),
    }


def classify_cell_state(cell_space: CellSpace, state: Any) -> tuple[int, bool]:
    """Compute ``(clamped_cell_index, ood_alert)`` matching all 4 compiled edge targets."""
    numeric_meta: dict[str, tuple[tuple[float, ...], tuple[int, ...]]] = {}
    for axis in cell_space.axes:
        if axis.kind == "numeric":
            numeric_meta[axis.name] = _validate_numeric_axis_float64(axis)

    if not isinstance(state, Mapping):
        idx = 0
        for axis in cell_space.axes:
            fallback = 0
            if axis.kind == "categorical" and "__other__" in axis.values:
                fallback = axis.values.index("__other__")
            idx = idx * len(axis.values) + fallback
        return idx, True

    ood_alert = False
    cell_index = 0
    for axis in cell_space.axes:
        size = len(axis.values)
        present = axis.name in state
        raw = state.get(axis.name) if present else None

        if axis.kind == "numeric":
            boundaries, boundary_pos = numeric_meta[axis.name]
            lo_f = boundaries[0]
            hi_f = boundaries[-1]
            if (not present) or isinstance(raw, bool) or not isinstance(raw, (int, float)):
                ood_alert = True
                bucket = 0
            else:
                if type(raw) is float and math.isnan(raw):
                    ood_alert = True
                    bucket = 0
                elif raw < lo_f:
                    ood_alert = True
                    bucket = 0
                elif raw > hi_f:
                    ood_alert = True
                    bucket = size - 1
                else:
                    lo_i = 0
                    hi_i = len(boundaries) - 1
                    while lo_i < hi_i:
                        mid = (lo_i + hi_i) >> 1
                        if boundaries[mid] < raw:
                            lo_i = mid + 1
                        else:
                            hi_i = mid
                    if boundaries[lo_i] == raw:
                        bucket = boundary_pos[lo_i]
                    else:
                        bucket = boundary_pos[lo_i] - 1
        elif axis.kind == "categorical":
            other_idx = axis.values.index("__other__") if "__other__" in axis.values else -1
            if present and type(raw) is str and raw in axis.values:
                bucket = axis.values.index(raw)
            else:
                ood_alert = True
                bucket = other_idx if other_idx >= 0 else 0
        elif axis.kind == "boolean":
            if present and type(raw) is bool:
                bucket = 1 if raw else 0
            else:
                ood_alert = True
                bucket = 0
        else:
            raise ValueError(f"unsupported axis kind: {axis.kind!r}")

        cell_index = cell_index * size + bucket

    return cell_index, ood_alert


def evaluate_policy_reference(
    policy: VerifiedEdgePolicy,
    state: Mapping[str, Any],
) -> dict[str, Any]:
    """Reference evaluation returning ``action``, ``cell_index``, ``ood_alert``, and digest."""
    cell_index, ood_alert = classify_cell_state(policy.cell_space, state)
    rep_cell = policy.cell_space.cell_at(cell_index)
    action = policy.evaluate(rep_cell)
    return {
        "action": action,
        "cell_index": cell_index,
        "ood_alert": ood_alert,
        "certificate_sha256": policy.certificate.certificate_sha256,
    }


def _emit_python_target(ir: dict[str, Any], drift_p_threshold: float) -> str:
    cert_lit = repr(ir["certificate_sha256"])
    actions_lit = repr(ir["action_order"])
    if len(ir["action_order"]) <= 256:
        ranks_expr = f"bytes.fromhex({bytes(ir['ranks']).hex()!r})"
    else:
        ranks_expr = "(" + ",".join(str(r) for r in ir["ranks"]) + (",)" if len(ir["ranks"]) == 1 else ")")
    axes_lit = repr(ir["axes"])
    p_lit = _fmt_float(drift_p_threshold)

    return f'''"""Standalone zero-dependency verified edge policy generated by workshop.proof_carrying_edge."""

from __future__ import annotations

import json
import math
import sys

CERTIFICATE_SHA256 = {cert_lit}
ACTION_ORDER = {actions_lit}
_AXES = {axes_lit}
_RANKS = {ranks_expr}


def _axis_bucket(axis: dict, state: object) -> tuple[int, bool]:
    if not isinstance(state, dict) or axis["name"] not in state:
        if axis["kind"] == "categorical" and axis["other_idx"] >= 0:
            return axis["other_idx"], True
        return 0, True
    val = state[axis["name"]]
    kind = axis["kind"]
    if kind == "numeric":
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return 0, True
        bounds = axis["boundaries"]
        bpos = axis["boundary_pos"]
        if type(val) is float and math.isnan(val):
            return 0, True
        if val < bounds[0]:
            return 0, True
        if val > bounds[-1]:
            return axis["size"] - 1, True
        lo_i = 0
        hi_i = len(bounds) - 1
        while lo_i < hi_i:
            mid = (lo_i + hi_i) >> 1
            if bounds[mid] < val:
                lo_i = mid + 1
            else:
                hi_i = mid
        if bounds[lo_i] == val:
            return bpos[lo_i], False
        return bpos[lo_i] - 1, False
    if kind == "categorical":
        if type(val) is str and val in axis["values"]:
            return axis["values"].index(val), False
        fallback = axis["other_idx"] if axis["other_idx"] >= 0 else 0
        return fallback, True
    if type(val) is bool:
        return (1 if val else 0), False
    return 0, True


def decide(state: dict) -> dict:
    idx = 0
    ood = not isinstance(state, dict)
    for axis in _AXES:
        b, axis_ood = _axis_bucket(axis, state)
        if axis_ood:
            ood = True
        idx = idx * axis["size"] + b
    return {{
        "action": ACTION_ORDER[_RANKS[idx]],
        "cell_index": idx,
        "ood_alert": ood,
        "certificate_sha256": CERTIFICATE_SHA256,
    }}


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _fisher_upper_p(n0: int, a0: int, n1: int, a1: int) -> float:
    if n0 <= 0 or n1 <= 0 or a0 < 0 or a0 > n0 or a1 < 0 or a1 > n1:
        return 1.0
    nt = n0 + n1
    ms = a0 + a1
    if ms <= 0 or ms >= nt:
        return 1.0
    k_min = max(0, n1 - (nt - ms))
    k_max = min(ms, n1)
    if a1 <= k_min or k_min >= k_max:
        return 1.0
    logs = [
        _log_comb(ms, k) + _log_comb(nt - ms, n1 - k) - _log_comb(nt, n1)
        for k in range(a1, k_max + 1)
    ]
    peak = max(logs)
    total = peak + math.log(sum(math.exp(v - peak) for v in logs))
    return min(1.0, max(0.0, math.exp(total)))


class RollingDriftCanary:
    def __init__(self, window_size: int = 20, p_threshold: float = {p_lit}) -> None:
        if type(window_size) is not int or window_size < 2:
            raise ValueError("window_size must be an int >= 2")
        if isinstance(p_threshold, bool) or not isinstance(p_threshold, (int, float)):
            raise ValueError("p_threshold must be a finite float in (0, 1)")
        pt = float(p_threshold)
        if not (pt > 0.0 and pt < 1.0):
            raise ValueError("p_threshold must be in (0, 1)")
        self.window_size = window_size
        self.p_threshold = pt
        self._history: list[int] = []
        self.fallback_to_teacher = False

    def reset(self) -> None:
        self._history.clear()
        self.fallback_to_teacher = False

    def observe(self, ood_alert: bool) -> dict:
        self._history.append(1 if bool(ood_alert) else 0)
        cap = self.window_size * 2
        if len(self._history) > cap:
            self._history = self._history[-cap:]
        n_hist = len(self._history)
        min_recent = max(4, self.window_size >> 1)
        if n_hist < self.window_size + min_recent:
            return {{
                "step_change_alert": False,
                "p_value": 1.0,
                "fallback_to_teacher": self.fallback_to_teacher,
            }}
        base = self._history[: self.window_size]
        recent = self._history[self.window_size :]
        n0 = len(base)
        a0 = sum(base)
        n1 = len(recent)
        a1 = sum(recent)
        r0 = a0 / n0
        r1 = a1 / n1
        p_val = _fisher_upper_p(n0, a0, n1, a1) if r1 > r0 else 1.0
        alert = (r1 > r0) and (p_val <= self.p_threshold)
        if alert:
            self.fallback_to_teacher = True
        return {{
            "step_change_alert": alert,
            "p_value": p_val,
            "fallback_to_teacher": self.fallback_to_teacher,
        }}


if __name__ == "__main__":
    _payload = json.loads(sys.stdin.read())
    _res = decide(_payload["case"])
    sys.stdout.write(
        json.dumps({{"output": _res}}, separators=(",", ":"), allow_nan=False) + "\\n"
    )
'''


def _emit_mjs_target(ir: dict[str, Any], drift_p_threshold: float) -> str:
    cert_js = json.dumps(ir["certificate_sha256"])
    actions_js = json.dumps(list(ir["action_order"]), separators=(",", ":"))
    ranks_js = "[" + ",".join(str(r) for r in ir["ranks"]) + "]"
    axes_payload = []
    for axis in ir["axes"]:
        if axis["kind"] == "numeric":
            axes_payload.append({
                "name": axis["name"],
                "kind": "numeric",
                "size": axis["size"],
                "boundaries": list(axis["boundaries"]),
                "boundary_pos": list(axis["boundary_pos"]),
            })
        elif axis["kind"] == "categorical":
            axes_payload.append({
                "name": axis["name"],
                "kind": "categorical",
                "size": axis["size"],
                "values": list(axis["values"]),
                "other_idx": axis["other_idx"],
            })
        else:
            axes_payload.append({
                "name": axis["name"],
                "kind": "boolean",
                "size": 2,
            })
    axes_js = json.dumps(axes_payload, separators=(",", ":"))
    p_js = _fmt_float(drift_p_threshold)

    ranks_array_ctor = "Uint8Array" if len(ir["action_order"]) <= 256 else "Uint16Array"
    return f"""// Standalone zero-dependency verified edge policy generated by workshop.proof_carrying_edge
export const CERTIFICATE_SHA256 = {cert_js};
export const ACTION_ORDER = Object.freeze({actions_js});
const _AXES = {axes_js};
const _RANKS = {ranks_array_ctor}.from({ranks_js});

function _axisBucket(axis, state) {{
  const okObj = state !== null && typeof state === "object" && !Array.isArray(state);
  if (!okObj || !Object.prototype.hasOwnProperty.call(state, axis.name)) {{
    if (axis.kind === "categorical" && axis.other_idx >= 0) return [axis.other_idx, true];
    return [0, true];
  }}
  const val = state[axis.name];
  if (axis.kind === "numeric") {{
    if (typeof val !== "number" || Number.isNaN(val)) return [0, true];
    const bounds = axis.boundaries;
    const bpos = axis.boundary_pos;
    if (val < bounds[0]) return [0, true];
    if (val > bounds[bounds.length - 1]) return [axis.size - 1, true];
    let lo = 0;
    let hi = bounds.length - 1;
    while (lo < hi) {{
      const mid = (lo + hi) >> 1;
      if (bounds[mid] < val) lo = mid + 1;
      else hi = mid;
    }}
    if (bounds[lo] === val) return [bpos[lo], false];
    return [bpos[lo] - 1, false];
  }}
  if (axis.kind === "categorical") {{
    if (typeof val === "string") {{
      const pos = axis.values.indexOf(val);
      if (pos >= 0) return [pos, false];
    }}
    return [axis.other_idx >= 0 ? axis.other_idx : 0, true];
  }}
  if (typeof val === "boolean") return [val ? 1 : 0, false];
  return [0, true];
}}

export function decide(state) {{
  const okObj = state !== null && typeof state === "object" && !Array.isArray(state);
  let idx = 0;
  let ood = !okObj;
  for (let i = 0; i < _AXES.length; i += 1) {{
    const axis = _AXES[i];
    const [b, axisOod] = _axisBucket(axis, state);
    if (axisOod) ood = true;
    idx = idx * axis.size + b;
  }}
  return {{
    action: ACTION_ORDER[_RANKS[idx]],
    cell_index: idx,
    ood_alert: ood,
    certificate_sha256: CERTIFICATE_SHA256,
  }};
}}

const _LANCZOS = [
  0.99999999999980993,
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
];

function _lgamma(z) {{
  let x = _LANCZOS[0];
  const zz = z - 1.0;
  for (let i = 1; i < _LANCZOS.length; i += 1) {{
    x += _LANCZOS[i] / (zz + i);
  }}
  const t = zz + 7.5;
  return 0.5 * Math.log(2.0 * Math.PI) + (zz + 0.5) * Math.log(t) - t + Math.log(x);
}}

function _logComb(n, k) {{
  if (k < 0 || k > n) return -Infinity;
  return _lgamma(n + 1) - _lgamma(k + 1) - _lgamma(n - k + 1);
}}

function _fisherUpperP(n0, a0, n1, a1) {{
  if (n0 <= 0 || n1 <= 0 || a0 < 0 || a0 > n0 || a1 < 0 || a1 > n1) return 1.0;
  const nt = n0 + n1;
  const ms = a0 + a1;
  if (ms <= 0 || ms >= nt) return 1.0;
  const kMin = Math.max(0, n1 - (nt - ms));
  const kMax = Math.min(ms, n1);
  if (a1 <= kMin || kMin >= kMax) return 1.0;
  const logs = [];
  let peak = -Infinity;
  for (let k = a1; k <= kMax; k += 1) {{
    const lp = _logComb(ms, k) + _logComb(nt - ms, n1 - k) - _logComb(nt, n1);
    logs.push(lp);
    if (lp > peak) peak = lp;
  }}
  let sumExp = 0.0;
  for (let i = 0; i < logs.length; i += 1) sumExp += Math.exp(logs[i] - peak);
  return Math.min(1.0, Math.max(0.0, Math.exp(peak + Math.log(sumExp))));
}}

export class RollingDriftCanary {{
  constructor(windowSize = 20, pThreshold = {p_js}) {{
    if (!Number.isInteger(windowSize) || windowSize < 2) {{
      throw new RangeError("windowSize must be an integer >= 2");
    }}
    if (typeof pThreshold !== "number" || !(pThreshold > 0.0 && pThreshold < 1.0)) {{
      throw new RangeError("pThreshold must be a finite number in (0, 1)");
    }}
    this.windowSize = windowSize;
    this.pThreshold = pThreshold;
    this._history = [];
    this.fallbackToTeacher = false;
  }}

  reset() {{
    this._history = [];
    this.fallbackToTeacher = false;
  }}

  observe(oodAlert) {{
    this._history.push(oodAlert ? 1 : 0);
    const cap = this.windowSize * 2;
    if (this._history.length > cap) {{
      this._history = this._history.slice(this._history.length - cap);
    }}
    const minRecent = Math.max(4, this.windowSize >> 1);
    if (this._history.length < this.windowSize + minRecent) {{
      return {{
        step_change_alert: false,
        p_value: 1.0,
        fallback_to_teacher: this.fallbackToTeacher,
      }};
    }}
    let a0 = 0;
    for (let i = 0; i < this.windowSize; i += 1) a0 += this._history[i];
    const n0 = this.windowSize;
    const n1 = this._history.length - this.windowSize;
    let a1 = 0;
    for (let i = this.windowSize; i < this._history.length; i += 1) a1 += this._history[i];
    const r0 = a0 / n0;
    const r1 = a1 / n1;
    const pVal = r1 > r0 ? _fisherUpperP(n0, a0, n1, a1) : 1.0;
    const alert = r1 > r0 && pVal <= this.pThreshold;
    if (alert) this.fallbackToTeacher = true;
    return {{
      step_change_alert: alert,
      p_value: pVal,
      fallback_to_teacher: this.fallbackToTeacher,
    }};
  }}
}}
"""


def _emit_go_target_raw(ir: dict[str, Any], package_name: str, drift_p_threshold: float) -> str:
    _ = drift_p_threshold
    cert_go = _go_string(ir["certificate_sha256"])
    actions_go = ", ".join(_go_string(a) for a in ir["action_order"])
    ranks_go = ", ".join(str(r) for r in ir["ranks"])

    axis_lines: list[str] = []
    for i, axis in enumerate(ir["axes"]):
        name_go = _go_string(axis["name"])
        size = axis["size"]
        if axis["kind"] == "numeric":
            b_lit = ", ".join(_fmt_float(b) for b in axis["boundaries"])
            p_lit = ", ".join(str(p) for p in axis["boundary_pos"])
            axis_lines.append(
                f"\tb{i}, ood{i} := numericBucket(state, {name_go}, {size}, "
                f"[]float64{{{b_lit}}}, []int{{{p_lit}}})"
            )
        elif axis["kind"] == "categorical":
            v_lit = ", ".join(_go_string(v) for v in axis["values"])
            axis_lines.append(
                f"\tb{i}, ood{i} := categoricalBucket(state, {name_go}, "
                f"[]string{{{v_lit}}}, {axis['other_idx']})"
            )
        else:
            axis_lines.append(f"\tb{i}, ood{i} := booleanBucket(state, {name_go})")
        axis_lines.append(f"\tif ood{i} {{")
        axis_lines.append("\t\tood = true")
        axis_lines.append("\t}")
        axis_lines.append(f"\tidx = idx*{size} + b{i}")

    axis_body = "\n".join(axis_lines)

    go_rank_type = "uint8" if len(ir["action_order"]) <= 256 else "uint16"
    return f"""// Code generated by workshop.proof_carrying_edge; DO NOT EDIT.
package {package_name}

import (
	"encoding/json"
	"errors"
	"math"
)

const CertificateSHA256 = {cert_go}

var ActionOrder = []string{{{actions_go}}}

var policyRanks = []{go_rank_type}{{{ranks_go}}}

type Decision struct {{
	Action            string
	CellIndex         int
	OODAlert          bool
	CertificateSHA256 string
}}

func toFloat64(raw any) (float64, bool) {{
	switch v := raw.(type) {{
	case float64:
		return v, true
	case float32:
		return float64(v), true
	case int:
		return float64(v), true
	case int64:
		return float64(v), true
	case int32:
		return float64(v), true
	case int16:
		return float64(v), true
	case int8:
		return float64(v), true
	case uint:
		return float64(v), true
	case uint64:
		return float64(v), true
	case uint32:
		return float64(v), true
	case uint16:
		return float64(v), true
	case uint8:
		return float64(v), true
	case json.Number:
		fv, err := v.Float64()
		if err != nil && !math.IsInf(fv, 0) {{
			return 0, false
		}}
		return fv, true
	}}
	return 0, false
}}

func numericBucket(state map[string]any, key string, size int, bounds []float64, bpos []int) (int, bool) {{
	if state == nil {{
		return 0, true
	}}
	raw, exists := state[key]
	if !exists {{
		return 0, true
	}}
	fv, ok := toFloat64(raw)
	if !ok || math.IsNaN(fv) || fv < bounds[0] {{
		return 0, true
	}}
	if fv > bounds[len(bounds)-1] {{
		return size - 1, true
	}}
	lo := 0
	hi := len(bounds) - 1
	for lo < hi {{
		mid := (lo + hi) >> 1
		if bounds[mid] < fv {{
			lo = mid + 1
			continue
		}}
		hi = mid
	}}
	if bounds[lo] == fv {{
		return bpos[lo], false
	}}
	return bpos[lo] - 1, false
}}

func categoricalBucket(state map[string]any, key string, allowed []string, otherIdx int) (int, bool) {{
	fallback := 0
	if otherIdx >= 0 {{
		fallback = otherIdx
	}}
	if state == nil {{
		return fallback, true
	}}
	raw, exists := state[key]
	if !exists {{
		return fallback, true
	}}
	sv, ok := raw.(string)
	if !ok {{
		return fallback, true
	}}
	for i, item := range allowed {{
		if item == sv {{
			return i, false
		}}
	}}
	return fallback, true
}}

func booleanBucket(state map[string]any, key string) (int, bool) {{
	if state == nil {{
		return 0, true
	}}
	raw, exists := state[key]
	if !exists {{
		return 0, true
	}}
	bv, ok := raw.(bool)
	if !ok {{
		return 0, true
	}}
	if bv {{
		return 1, false
	}}
	return 0, false
}}

func Decide(state map[string]any) Decision {{
	idx := 0
	ood := state == nil
{axis_body}
	return Decision{{
		Action:            ActionOrder[policyRanks[idx]],
		CellIndex:         idx,
		OODAlert:          ood,
		CertificateSHA256: CertificateSHA256,
	}}
}}

func logComb(n int, k int) float64 {{
	if k < 0 || k > n {{
		return math.Inf(-1)
	}}
	ln, _ := math.Lgamma(float64(n + 1))
	lk, _ := math.Lgamma(float64(k + 1))
	lnk, _ := math.Lgamma(float64(n - k + 1))
	return ln - lk - lnk
}}

func fisherUpperP(n0 int, a0 int, n1 int, a1 int) float64 {{
	if n0 <= 0 || n1 <= 0 || a0 < 0 || a0 > n0 || a1 < 0 || a1 > n1 {{
		return 1.0
	}}
	nt := n0 + n1
	ms := a0 + a1
	if ms <= 0 || ms >= nt {{
		return 1.0
	}}
	kMin := n1 - (nt - ms)
	if kMin < 0 {{
		kMin = 0
	}}
	kMax := ms
	if n1 < kMax {{
		kMax = n1
	}}
	if a1 <= kMin || kMin >= kMax {{
		return 1.0
	}}
	logs := make([]float64, 0, kMax-a1+1)
	peak := math.Inf(-1)
	for k := a1; k <= kMax; k++ {{
		lp := logComb(ms, k) + logComb(nt-ms, n1-k) - logComb(nt, n1)
		logs = append(logs, lp)
		if lp > peak {{
			peak = lp
		}}
	}}
	sumExp := 0.0
	for _, lp := range logs {{
		sumExp += math.Exp(lp - peak)
	}}
	p := math.Exp(peak + math.Log(sumExp))
	if p > 1.0 {{
		return 1.0
	}}
	if p < 0.0 {{
		return 0.0
	}}
	return p
}}

type DriftCanary struct {{
	windowSize        int
	pThreshold        float64
	FallbackToTeacher bool
	history           []int
}}

func NewDriftCanaryChecked(windowSize int, pThreshold float64) (*DriftCanary, error) {{
	if windowSize < 2 {{
		return nil, errors.New("windowSize must be >= 2")
	}}
	if math.IsInf(pThreshold, 0) || !(pThreshold > 0.0 && pThreshold < 1.0) {{
		return nil, errors.New("pThreshold must be finite and in (0, 1)")
	}}
	return &DriftCanary{{
		windowSize: windowSize,
		pThreshold: pThreshold,
		history:    make([]int, 0, windowSize*2),
	}}, nil
}}

func NewDriftCanary(windowSize int, pThreshold float64) *DriftCanary {{
	c, err := NewDriftCanaryChecked(windowSize, pThreshold)
	if err != nil {{
		panic(err)
	}}
	return c
}}

func (c *DriftCanary) Validate() error {{
	if c == nil || c.windowSize < 2 {{
		return errors.New("invalid DriftCanary windowSize")
	}}
	if math.IsInf(c.pThreshold, 0) || !(c.pThreshold > 0.0 && c.pThreshold < 1.0) {{
		return errors.New("invalid DriftCanary pThreshold")
	}}
	return nil
}}

func (c *DriftCanary) Reset() {{
	if c == nil {{
		return
	}}
	c.history = c.history[:0]
	c.FallbackToTeacher = false
}}

func (c *DriftCanary) Observe(oodAlert bool) (stepChange bool, pValue float64) {{
	if c.Validate() != nil {{
		return false, 1.0
	}}
	flag := 0
	if oodAlert {{
		flag = 1
	}}
	c.history = append(c.history, flag)
	capLen := c.windowSize * 2
	if len(c.history) > capLen {{
		c.history = c.history[len(c.history)-capLen:]
	}}
	minRecent := c.windowSize >> 1
	if minRecent < 4 {{
		minRecent = 4
	}}
	if len(c.history) < c.windowSize+minRecent {{
		return false, 1.0
	}}
	a0 := 0
	for i := 0; i < c.windowSize; i++ {{
		a0 += c.history[i]
	}}
	n0 := c.windowSize
	n1 := len(c.history) - c.windowSize
	a1 := 0
	for i := c.windowSize; i < len(c.history); i++ {{
		a1 += c.history[i]
	}}
	r0 := float64(a0) / float64(n0)
	r1 := float64(a1) / float64(n1)
	if r1 <= r0 {{
		return false, 1.0
	}}
	pVal := fisherUpperP(n0, a0, n1, a1)
	alert := pVal <= c.pThreshold
	if alert {{
		c.FallbackToTeacher = true
	}}
	return alert, pVal
}}
"""


def _emit_go_target(ir: dict[str, Any], package_name: str, drift_p_threshold: float) -> str:
    return _maybe_gofmt(_emit_go_target_raw(ir, package_name, drift_p_threshold))


def _maybe_gofmt(src: str) -> str:
    gofmt_bin = shutil.which("gofmt")
    if gofmt_bin is None:
        return src
    proc = subprocess.run(
        [gofmt_bin],
        input=src,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def _emit_c99_target(
    policy: VerifiedEdgePolicy,
    ir: dict[str, Any],
    drift_p_threshold: float,
) -> str:
    _ = drift_p_threshold
    field_names = _c_field_names(policy.cell_space.axes)
    cert_c = _c_string(ir["certificate_sha256"])
    actions_c = ", ".join(_c_string(a) for a in ir["action_order"])
    ranks_c = ", ".join(str(r) for r in ir["ranks"])

    struct_fields: list[str] = []
    const_arrays: list[str] = []
    decide_steps: list[str] = []

    for i, (axis, fname) in enumerate(zip(ir["axes"], field_names)):
        kind = axis["kind"]
        size = axis["size"]
        if kind == "numeric":
            struct_fields.append(f"  double {fname};")
            nb = len(axis["boundaries"])
            b_vals = ", ".join(_fmt_float(b) for b in axis["boundaries"])
            p_vals = ", ".join(str(p) for p in axis["boundary_pos"])
            const_arrays.append(f"static const double _workshop_b_{i}[{nb}] = {{{b_vals}}};")
            const_arrays.append(f"static const int _workshop_p_{i}[{nb}] = {{{p_vals}}};")
            decide_steps.append(
                f"  {{\n"
                f"    int axis_ood = 0;\n"
                f"    int b = _workshop_num_bucket(st->{fname}, {size}, _workshop_b_{i}, _workshop_p_{i}, {nb}, &axis_ood);\n"
                f"    if (axis_ood) ood = 1;\n"
                f"    idx = idx * {size} + b;\n"
                f"  }}"
            )
        elif kind == "categorical":
            struct_fields.append(f"  const char *{fname};")
            nc = len(axis["values"])
            c_vals = ", ".join(_c_string(v) for v in axis["values"])
            const_arrays.append(f"static const char *const _workshop_c_{i}[{nc}] = {{{c_vals}}};")
            decide_steps.append(
                f"  {{\n"
                f"    int axis_ood = 0;\n"
                f"    int b = _workshop_cat_bucket(st->{fname}, _workshop_c_{i}, {nc}, {axis['other_idx']}, &axis_ood);\n"
                f"    if (axis_ood) ood = 1;\n"
                f"    idx = idx * {size} + b;\n"
                f"  }}"
            )
        else:
            struct_fields.append(f"  int {fname};")
            decide_steps.append(
                f"  {{\n"
                f"    int axis_ood = 0;\n"
                f"    int b = _workshop_bool_bucket(st->{fname}, &axis_ood);\n"
                f"    if (axis_ood) ood = 1;\n"
                f"    idx = idx * 2 + b;\n"
                f"  }}"
            )

    null_fallback_idx = 0
    for axis in ir["axes"]:
        fb = axis["other_idx"] if (axis["kind"] == "categorical" and axis["other_idx"] >= 0) else 0
        null_fallback_idx = null_fallback_idx * axis["size"] + fb

    fields_block = "\n".join(struct_fields)
    arrays_block = "\n".join(const_arrays)
    steps_block = "\n".join(decide_steps)
    n_actions = len(ir["action_order"])
    n_cells = ir["cell_count"]

    c_rank_type = "uint8_t" if n_actions <= 256 else "uint16_t"
    return f"""/* Standalone zero-malloc ISO C99 verified edge policy generated by workshop.proof_carrying_edge */
#ifndef WORKSHOP_PROOF_EDGE_H
#define WORKSHOP_PROOF_EDGE_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define WORKSHOP_CERTIFICATE_SHA256 {cert_c}
#define WORKSHOP_ACTION_COUNT {n_actions}
#define WORKSHOP_CELL_COUNT {n_cells}
#define WORKSHOP_CANARY_MAX_WINDOW 256

typedef struct {{
{fields_block}
}} WorkshopEdgeState;

typedef struct {{
  const char *action;
  int cell_index;
  int ood_alert;
  const char *certificate_sha256;
}} WorkshopEdgeDecision;

typedef struct {{
  int window_size;
  double p_threshold;
  uint32_t count;
  int fallback_to_teacher;
  unsigned char history[WORKSHOP_CANARY_MAX_WINDOW * 2];
}} WorkshopDriftCanary;

static const char *const _workshop_actions[WORKSHOP_ACTION_COUNT] = {{{actions_c}}};
static const {c_rank_type} _workshop_ranks[WORKSHOP_CELL_COUNT] = {{{ranks_c}}};
{arrays_block}

static inline int _workshop_num_bucket(
    double v,
    int size,
    const double *bounds,
    const int *bpos,
    int n_bounds,
    int *out_ood
) {{
  int lo = 0;
  int hi = n_bounds - 1;
  if (isnan(v) || v < bounds[0]) {{
    *out_ood = 1;
    return 0;
  }}
  if (v > bounds[n_bounds - 1]) {{
    *out_ood = 1;
    return size - 1;
  }}
  *out_ood = 0;
  while (lo < hi) {{
    int mid = (lo + hi) >> 1;
    if (bounds[mid] < v) {{
      lo = mid + 1;
    }} else {{
      hi = mid;
    }}
  }}
  if (!(v < bounds[lo] || v > bounds[lo])) {{
    return bpos[lo];
  }}
  return bpos[lo] - 1;
}}

static inline int _workshop_cat_bucket(
    const char *v,
    const char *const *allowed,
    int n_allowed,
    int other_idx,
    int *out_ood
) {{
  int i;
  int fallback = (other_idx >= 0) ? other_idx : 0;
  if (v == NULL) {{
    *out_ood = 1;
    return fallback;
  }}
  for (i = 0; i < n_allowed; i++) {{
    if (strcmp(v, allowed[i]) == 0) {{
      *out_ood = 0;
      return i;
    }}
  }}
  *out_ood = 1;
  return fallback;
}}

static inline int _workshop_bool_bucket(int v, int *out_ood) {{
  if (v == 0 || v == 1) {{
    *out_ood = 0;
    return v;
  }}
  *out_ood = 1;
  return 0;
}}

static inline WorkshopEdgeDecision workshop_edge_decide(const WorkshopEdgeState *st) {{
  WorkshopEdgeDecision dec;
  int idx = 0;
  int ood = 0;
  (void)_workshop_num_bucket;
  (void)_workshop_cat_bucket;
  (void)_workshop_bool_bucket;
  if (st == NULL) {{
    dec.action = _workshop_actions[_workshop_ranks[{null_fallback_idx}]];
    dec.cell_index = {null_fallback_idx};
    dec.ood_alert = 1;
    dec.certificate_sha256 = WORKSHOP_CERTIFICATE_SHA256;
    return dec;
  }}
{steps_block}
  dec.action = _workshop_actions[_workshop_ranks[idx]];
  dec.cell_index = idx;
  dec.ood_alert = ood;
  dec.certificate_sha256 = WORKSHOP_CERTIFICATE_SHA256;
  return dec;
}}

static inline double _workshop_log_comb(int n, int k) {{
  if (k < 0 || k > n) {{
    return -INFINITY;
  }}
  return lgamma((double)(n + 1)) - lgamma((double)(k + 1)) - lgamma((double)(n - k + 1));
}}

static inline double _workshop_fisher_upper_p(int n0, int a0, int n1, int a1) {{
  int nt = n0 + n1;
  int ms = a0 + a1;
  int k_min;
  int k_max;
  int k;
  double peak = -INFINITY;
  double sum_exp = 0.0;
  double p_val;
  if (n0 <= 0 || n1 <= 0 || a0 < 0 || a0 > n0 || a1 < 0 || a1 > n1 || ms <= 0 || ms >= nt) {{
    return 1.0;
  }}
  k_min = n1 - (nt - ms);
  if (k_min < 0) k_min = 0;
  k_max = (ms < n1) ? ms : n1;
  if (a1 <= k_min || k_min >= k_max) {{
    return 1.0;
  }}
  for (k = a1; k <= k_max; k++) {{
    double lp = _workshop_log_comb(ms, k) + _workshop_log_comb(nt - ms, n1 - k) - _workshop_log_comb(nt, n1);
    if (lp > peak) peak = lp;
  }}
  for (k = a1; k <= k_max; k++) {{
    double lp = _workshop_log_comb(ms, k) + _workshop_log_comb(nt - ms, n1 - k) - _workshop_log_comb(nt, n1);
    sum_exp += exp(lp - peak);
  }}
  p_val = exp(peak + log(sum_exp));
  if (p_val > 1.0) return 1.0;
  if (p_val < 0.0) return 0.0;
  return p_val;
}}

static inline bool workshop_canary_init(WorkshopDriftCanary *c, int window_size, double p_threshold) {{
  if (c == NULL) {{
    return false;
  }}
  if (
      window_size < 2
      || window_size > WORKSHOP_CANARY_MAX_WINDOW
      || isinf(p_threshold)
      || !(p_threshold > 0.0 && p_threshold < 1.0)
  ) {{
    c->window_size = 0;
    c->p_threshold = 0.0;
    c->count = 0U;
    c->fallback_to_teacher = 0;
    return false;
  }}
  c->window_size = window_size;
  c->p_threshold = p_threshold;
  c->count = 0U;
  c->fallback_to_teacher = 0;
  memset(c->history, 0, sizeof(c->history));
  return true;
}}

static inline bool workshop_canary_reset(WorkshopDriftCanary *c) {{
  if (
      !c
      || c->window_size < 2
      || c->window_size > WORKSHOP_CANARY_MAX_WINDOW
      || isinf(c->p_threshold)
      || !(c->p_threshold > 0.0 && c->p_threshold < 1.0)
  ) {{
    return false;
  }}
  c->count = 0U;
  c->fallback_to_teacher = 0;
  memset(c->history, 0, sizeof(c->history));
  return true;
}}

static inline bool workshop_canary_observe(WorkshopDriftCanary *c, int ood_alert, double *out_p_value) {{
  uint32_t cap;
  uint32_t min_recent;
  int a0 = 0;
  int a1 = 0;
  uint32_t n0;
  uint32_t n1;
  uint32_t i;
  double r0;
  double r1;
  double p_val = 1.0;
  bool alert = false;
  if (
      !c
      || c->window_size < 2
      || c->window_size > WORKSHOP_CANARY_MAX_WINDOW
      || isinf(c->p_threshold)
      || !(c->p_threshold > 0.0 && c->p_threshold < 1.0)
      || c->count > (uint32_t)(c->window_size * 2)
  ) {{
    if (out_p_value != NULL) *out_p_value = 1.0;
    return false;
  }}
  cap = (uint32_t)(c->window_size * 2);
  if (c->count < cap) {{
    c->history[c->count] = (unsigned char)(ood_alert ? 1 : 0);
    c->count += 1U;
  }} else {{
    memmove(c->history, c->history + 1, (size_t)(cap - 1U));
    c->history[cap - 1U] = (unsigned char)(ood_alert ? 1 : 0);
  }}
  min_recent = (uint32_t)(c->window_size >> 1);
  if (min_recent < 4U) min_recent = 4U;
  if (c->count < (uint32_t)c->window_size + min_recent) {{
    if (out_p_value != NULL) *out_p_value = 1.0;
    return false;
  }}
  n0 = (uint32_t)c->window_size;
  n1 = c->count - n0;
  for (i = 0U; i < n0; i++) a0 += (int)c->history[i];
  for (i = n0; i < c->count; i++) a1 += (int)c->history[i];
  r0 = (double)a0 / (double)n0;
  r1 = (double)a1 / (double)n1;
  if (r1 > r0) {{
    p_val = _workshop_fisher_upper_p((int)n0, a0, (int)n1, a1);
    if (p_val <= c->p_threshold) {{
      alert = true;
      c->fallback_to_teacher = 1;
    }}
  }}
  if (out_p_value != NULL) *out_p_value = p_val;
  return alert;
}}

#endif
"""


def compile_verified_policy_target(
    policy: VerifiedEdgePolicy,
    *,
    target: str,
    package_name: str = "edgepolicy",
    drift_p_threshold: float = 0.01,
    max_target_bytes: int = MAX_PROOF_EDGE_BYTES,
) -> str:
    """Compile ``policy`` into a standalone zero-dependency ``py``, ``mjs``, ``go``, or ``c`` module."""
    _validate_compile_inputs(
        policy,
        package_name=package_name,
        drift_p_threshold=drift_p_threshold,
        max_target_bytes=max_target_bytes,
    )
    norm_target = target.strip().lower() if isinstance(target, str) else ""
    if norm_target not in _SUPPORTED_TARGETS:
        raise ValueError(f"target must be one of {_SUPPORTED_TARGETS}, got {target!r}")

    ir = _extract_policy_ir(policy)
    if norm_target == "py":
        src = _emit_python_target(ir, float(drift_p_threshold))
    elif norm_target == "mjs":
        src = _emit_mjs_target(ir, float(drift_p_threshold))
    elif norm_target == "go":
        src = _emit_go_target(ir, package_name, float(drift_p_threshold))
    else:
        src = _emit_c99_target(policy, ir, float(drift_p_threshold))

    size = len(src.encode("utf-8"))
    if size >= max_target_bytes:
        raise ValueError(
            f"compiled {norm_target} target size {size} exceeds max_target_bytes={max_target_bytes}"
        )
    return src


def _emit_bundle_contract_py(policy: VerifiedEdgePolicy, ir: dict[str, Any]) -> str:
    space = policy.cell_space
    axes_spec = []
    for axis in space.axes:
        if axis.kind == "numeric":
            boundaries, boundary_pos = _validate_numeric_axis_float64(axis)
            axes_spec.append({
                "name": axis.name,
                "kind": "numeric",
                "values": tuple(float(v) for v in axis.values),
                "boundaries": boundaries,
                "boundary_pos": boundary_pos,
            })
        elif axis.kind == "categorical":
            cats = tuple(str(v) for v in axis.values)
            other_idx = cats.index("__other__") if "__other__" in cats else -1
            axes_spec.append({
                "name": axis.name,
                "kind": "categorical",
                "values": cats,
                "other_idx": other_idx,
            })
        else:
            axes_spec.append({
                "name": axis.name,
                "kind": "boolean",
                "values": (False, True),
            })

    cell_count = space.cell_count
    cases_count = max(72, cell_count + 24)
    min_witnesses = 50
    if len(ir["action_order"]) <= 256:
        certified_ranks_expr = f"tuple(bytes.fromhex({bytes(ir['ranks']).hex()!r}))"
    else:
        certified_ranks_expr = (
            "(" + ",".join(str(r) for r in ir["ranks"]) + (",)" if len(ir["ranks"]) == 1 else ")")
        )

    return f'''"""Sealed proof-carrying policy contract generated by workshop.proof_carrying_edge."""

import math

CONTRACT_ID = "verified-edge-policy-v12"
SEED = 12012
CASES = {cases_count}
MIN_WITNESSES = {min_witnesses}
UNPACK_ARGS = False

CERTIFICATE_SHA256 = {ir["certificate_sha256"]!r}
ACTION_ORDER = {ir["action_order"]!r}
ACTION_RANK = {{name: idx for idx, name in enumerate(ACTION_ORDER)}}
MONOTONE_SPECS = {ir["monotone_specs"]!r}
AXES = {tuple(axes_spec)!r}
CELL_COUNT = {cell_count}
CERTIFIED_RANKS = {certified_ranks_expr}

_STRIDES = {{}}
_s = 1
for _ax in reversed(AXES):
    _STRIDES[_ax["name"]] = (len(_ax["values"]), _s)
    _s *= len(_ax["values"])


def _cell_at(index: int) -> dict:
    rem = index
    out = {{}}
    for ax in reversed(AXES):
        vals = ax["values"]
        rem, pos = divmod(rem, len(vals))
        out[ax["name"]] = vals[pos]
    return {{ax["name"]: out[ax["name"]] for ax in AXES}}


def _classify_case(case: object) -> tuple[int, bool]:
    if not isinstance(case, dict):
        idx = 0
        for ax in AXES:
            fb = ax["other_idx"] if (ax["kind"] == "categorical" and ax["other_idx"] >= 0) else 0
            idx = idx * len(ax["values"]) + fb
        return idx, True

    idx = 0
    ood = False
    for ax in AXES:
        name = ax["name"]
        vals = ax["values"]
        size = len(vals)
        if name not in case:
            ood = True
            fb = ax["other_idx"] if (ax["kind"] == "categorical" and ax["other_idx"] >= 0) else 0
            idx = idx * size + fb
            continue
        val = case[name]
        kind = ax["kind"]
        if kind == "numeric":
            bounds = ax["boundaries"]
            bpos = ax["boundary_pos"]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                ood = True
                pos = 0
            elif type(val) is float and math.isnan(val):
                ood = True
                pos = 0
            elif val < bounds[0]:
                ood = True
                pos = 0
            elif val > bounds[-1]:
                ood = True
                pos = size - 1
            else:
                lo_i = 0
                hi_i = len(bounds) - 1
                while lo_i < hi_i:
                    mid = (lo_i + hi_i) >> 1
                    if bounds[mid] < val:
                        lo_i = mid + 1
                    else:
                        hi_i = mid
                pos = bpos[lo_i] if bounds[lo_i] == val else bpos[lo_i] - 1
        elif kind == "categorical":
            if type(val) is str and val in vals:
                pos = vals.index(val)
            else:
                ood = True
                pos = ax["other_idx"] if ax["other_idx"] >= 0 else 0
        else:
            if type(val) is bool:
                pos = 1 if val else 0
            else:
                ood = True
                pos = 0
        idx = idx * size + pos
    return idx, ood


def _reference_decision(case: dict) -> dict:
    idx, ood = _classify_case(case)
    return {{
        "action": ACTION_ORDER[CERTIFIED_RANKS[idx]],
        "cell_index": idx,
        "ood_alert": ood,
        "certificate_sha256": CERTIFICATE_SHA256,
    }}


def requires(case: object) -> bool:
    return isinstance(case, dict)


def ensures(case: dict, output: object):
    if not isinstance(output, dict):
        return (False, "decision_envelope_dict")
    if output.get("certificate_sha256") != CERTIFICATE_SHA256:
        return (False, "certificate_sha256_integrity")
    act = output.get("action")
    if type(act) is not str or act not in ACTION_RANK:
        return (False, "totality_action_order")
    c_idx = output.get("cell_index")
    if type(c_idx) is not int or not (0 <= c_idx < CELL_COUNT):
        return (False, "cell_index_bounds")
    ood_flag = output.get("ood_alert")
    if type(ood_flag) is not bool:
        return (False, "ood_alert_type")

    expected_idx, expected_ood = _classify_case(case)
    if ood_flag != expected_ood:
        return (False, "ood_envelope_detection")
    if c_idx != expected_idx:
        return (False, "clamped_cell_index")

    obs_rank = ACTION_RANK[act]
    for feat, direction in MONOTONE_SPECS:
        size, stride = _STRIDES[feat]
        coord = (expected_idx // stride) % size
        if coord > 0:
            prev_rank = CERTIFIED_RANKS[expected_idx - stride]
            if direction == "non_decreasing" and obs_rank < prev_rank:
                return (False, f"monotonicity_non_decreasing:{{feat}}")
            if direction == "non_increasing" and obs_rank > prev_rank:
                return (False, f"monotonicity_non_increasing:{{feat}}")
        if coord + 1 < size:
            next_rank = CERTIFIED_RANKS[expected_idx + stride]
            if direction == "non_decreasing" and obs_rank > next_rank:
                return (False, f"monotonicity_non_decreasing:{{feat}}")
            if direction == "non_increasing" and obs_rank < next_rank:
                return (False, f"monotonicity_non_increasing:{{feat}}")
    if obs_rank != CERTIFIED_RANKS[expected_idx]:
        return (False, "golden_cell_vector_parity")
    return True


def _ood_probe(index: int) -> dict:
    probe = _cell_at(index % CELL_COUNT)
    ax = AXES[index % len(AXES)]
    mode = index % 3
    if mode == 0:
        probe.pop(ax["name"], None)
        return probe
    if ax["kind"] == "numeric":
        bounds = ax["boundaries"]
        span = max(1.0, abs(bounds[-1] - bounds[0]))
        probe[ax["name"]] = (bounds[0] - span) if mode == 1 else (bounds[-1] + span)
    elif ax["kind"] == "categorical":
        probe[ax["name"]] = "__UNDECLARED_OOD_CATEGORY__" if mode == 1 else 999
    else:
        probe[ax["name"]] = 2 if mode == 1 else "not_a_bool"
    return probe


def generate_case(rng, index: int):
    if index < CELL_COUNT:
        return _cell_at(index)
    if index < CELL_COUNT + 8 or index % 7 == 0:
        return _ood_probe(index)
    base = _cell_at(rng.below(CELL_COUNT))
    for ax in AXES:
        if ax["kind"] == "numeric" and len(ax["boundaries"]) >= 2 and rng.below(2) == 1:
            seg = rng.below(len(ax["boundaries"]) - 1)
            a = ax["boundaries"][seg]
            b = ax["boundaries"][seg + 1]
            frac = (1 + rng.below(7)) / 8.0
            base[ax["name"]] = a + (b - a) * frac
    return base


def _mutant_action_bounds(case: dict) -> dict:
    dec = _reference_decision(case)
    if dec["cell_index"] == 0:
        dec["action"] = "__UNDECLARED_ACTION__"
    return dec


def _mutant_monotone_inversion(case: dict) -> dict:
    dec = _reference_decision(case)
    if len(ACTION_ORDER) < 2:
        dec["action"] = "__INVERTED_SINGLE_ACTION__"
        return dec
    r = CERTIFIED_RANKS[dec["cell_index"]]
    inv = (len(ACTION_ORDER) - 1) - r
    if inv == r:
        inv = (r + 1) % len(ACTION_ORDER)
    dec["action"] = ACTION_ORDER[inv]
    return dec


def _mutant_silent_ood_miss(case: dict) -> dict:
    dec = _reference_decision(case)
    dec["ood_alert"] = False
    return dec


def _mutant_tampered_certificate(case: dict) -> dict:
    dec = _reference_decision(case)
    dec["certificate_sha256"] = "0" * 64
    return dec


def _mutant_golden_vector_drift(case: dict) -> dict:
    dec = _reference_decision(case)
    idx = dec["cell_index"]
    if idx == CELL_COUNT - 1:
        if len(ACTION_ORDER) >= 2:
            r = CERTIFIED_RANKS[idx]
            dec["action"] = ACTION_ORDER[(r + len(ACTION_ORDER) - 1) % len(ACTION_ORDER)]
        else:
            dec["cell_index"] = CELL_COUNT
    return dec


MUTANTS = {{
    "undeclared_action_bounds": _mutant_action_bounds,
    "monotone_rank_inversion": _mutant_monotone_inversion,
    "silent_ood_envelope_miss": _mutant_silent_ood_miss,
    "tampered_certificate_digest": _mutant_tampered_certificate,
    "golden_cell_vector_drift": _mutant_golden_vector_drift,
}}
'''


def _emit_go_lock_test_raw(
    policy: VerifiedEdgePolicy,
    ir: dict[str, Any],
    *,
    package_name: str,
    go_module: str,
    go_filename: str,
    contract_lock_sha256: str,
) -> str:
    space = policy.cell_space
    expected_ranks_go = ", ".join(str(r) for r in ir["ranks"])

    strides_by_name: dict[str, tuple[int, int]] = {}
    running_stride = 1
    for axis in reversed(space.axes):
        sz = len(axis.values)
        strides_by_name[axis.name] = (sz, running_stride)
        running_stride *= sz

    monotone_entries: list[str] = []
    for feat, direction in ir["monotone_specs"]:
        sz, st = strides_by_name[feat]
        dir_code = 1 if direction == "non_decreasing" else -1
        monotone_entries.append(f"\t{{size: {sz}, stride: {st}, direction: {dir_code}}},")
    if monotone_entries:
        monotone_decl = "var declaredMonotoneSpecs = []monotoneAxisSpec{\n" + "\n".join(monotone_entries) + "\n}"
    else:
        monotone_decl = "var declaredMonotoneSpecs = []monotoneAxisSpec{}"

    cell_builders: list[str] = []
    for i in range(space.cell_count):
        cell = space.cell_at(i)
        entries: list[str] = []
        for axis in space.axes:
            v = cell[axis.name]
            k_lit = _go_string(axis.name)
            if axis.kind == "numeric":
                entries.append(f"{k_lit}: {_fmt_float(v)}")
            elif axis.kind == "categorical":
                entries.append(f"{k_lit}: {_go_string(str(v))}")
            else:
                entries.append(f"{k_lit}: {'true' if v else 'false'}")
        cell_builders.append("\t\t{" + ", ".join(entries) + "},")
    cells_literal = "\n".join(cell_builders)

    first_axis = space.axes[0]
    first_key = _go_string(first_axis.name)
    if first_axis.kind == "numeric":
        lo_val = float(first_axis.lo)  # type: ignore[arg-type]
        hi_val = float(first_axis.hi)  # type: ignore[arg-type]
        span = max(1.0, abs(hi_val - lo_val))
        ood_val_a = _fmt_float(lo_val - span)
        ood_val_b = _fmt_float(hi_val + span)
    elif first_axis.kind == "categorical":
        ood_val_a = _go_string("__UNDECLARED_OOD_LABEL__")
        ood_val_b = "999"
    else:
        ood_val_a = "2"
        ood_val_b = _go_string("not_bool")

    return f"""// Code generated by workshop.proof_carrying_edge; DO NOT EDIT.
package {package_name}_test

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"

	target {_go_string(go_module)}
)

const pinnedCertificateSHA256 = {_go_string(ir["certificate_sha256"])}
const pinnedContractLockSHA256 = {_go_string(contract_lock_sha256)}
const targetSourceFile = {_go_string(go_filename)}

type monotoneAxisSpec struct {{
	size      int
	stride    int
	direction int
}}

var expectedCellRanks = []int{{{expected_ranks_go}}}

{monotone_decl}

func allRepresentativeCells() []map[string]any {{
	return []map[string]any{{
{cells_literal}
	}}
}}

func sampleOODProbes() []map[string]any {{
	cells := allRepresentativeCells()
	p1 := map[string]any{{}}
	p2 := map[string]any{{}}
	p3 := map[string]any{{}}
	for k, v := range cells[0] {{
		p2[k] = v
		p3[k] = v
	}}
	p2[{first_key}] = {ood_val_a}
	p3[{first_key}] = {ood_val_b}
	return []map[string]any{{p1, p2, p3}}
}}

func rankOfAction(action string) int {{
	for i, candidate := range target.ActionOrder {{
		if candidate == action {{
			return i
		}}
	}}
	return -1
}}

func evaluateSpecification(decideFn func(map[string]any) target.Decision) error {{
	cells := allRepresentativeCells()
	observedRanks := make([]int, len(cells))
	for idx, cell := range cells {{
		got := decideFn(cell)
		if got.CertificateSHA256 != pinnedCertificateSHA256 {{
			return errors.New("certificate_sha256_integrity")
		}}
		rank := rankOfAction(got.Action)
		if rank < 0 {{
			return errors.New("totality_action_order")
		}}
		if got.CellIndex != idx {{
			return errors.New("cell_index_mismatch")
		}}
		if got.OODAlert {{
			return errors.New("false_positive_ood_on_in_domain_cell")
		}}
		observedRanks[idx] = rank
	}}
	for _, spec := range declaredMonotoneSpecs {{
		for idx := 0; idx < len(cells); idx++ {{
			coord := (idx / spec.stride) % spec.size
			if coord+1 >= spec.size {{
				continue
			}}
			rLo := observedRanks[idx]
			rHi := observedRanks[idx+spec.stride]
			if spec.direction > 0 && rLo > rHi {{
				return errors.New("monotonicity_non_decreasing")
			}}
			if spec.direction < 0 && rLo < rHi {{
				return errors.New("monotonicity_non_increasing")
			}}
		}}
	}}
	for idx, rank := range observedRanks {{
		if rank != expectedCellRanks[idx] {{
			return errors.New("golden_cell_vector_parity")
		}}
	}}
	for _, probe := range sampleOODProbes() {{
		got := decideFn(probe)
		if !got.OODAlert {{
			return errors.New("ood_envelope_detection")
		}}
		if rankOfAction(got.Action) < 0 {{
			return errors.New("ood_totality_action_order")
		}}
		if got.CertificateSHA256 != pinnedCertificateSHA256 {{
			return errors.New("ood_certificate_sha256_integrity")
		}}
	}}
	return nil
}}

func verifyLockedFileHashes(lockDoc map[string]any) error {{
	rawMap, ok := lockDoc["file_hashes"].(map[string]any)
	if !ok || len(rawMap) == 0 {{
		return errors.New("missing file_hashes in .contract-lock.json")
	}}
	for relPath, wantRaw := range rawMap {{
		wantHex, okStr := wantRaw.(string)
		if !okStr {{
			return fmt.Errorf("non-string hash for %s", relPath)
		}}
		content, err := os.ReadFile(relPath)
		if err != nil {{
			return fmt.Errorf("missing locked artifact %s: %w", relPath, err)
		}}
		sum := sha256.Sum256(content)
		gotHex := hex.EncodeToString(sum[:])
		if gotHex != wantHex {{
			return fmt.Errorf("TAMPERED_TARGET_ARTIFACT: %s", relPath)
		}}
	}}
	return nil
}}

func TestMain(m *testing.M) {{
	if target.CertificateSHA256 != pinnedCertificateSHA256 {{
		fmt.Fprintf(os.Stderr, "certificate digest mismatch: got %s\\n", target.CertificateSHA256)
		os.Exit(2)
	}}
	certRaw, err := os.ReadFile("certificate.json")
	if err != nil {{
		fmt.Fprintf(os.Stderr, "missing certificate.json: %v\\n", err)
		os.Exit(2)
	}}
	var certDoc map[string]any
	if err := json.Unmarshal(certRaw, &certDoc); err != nil {{
		fmt.Fprintf(os.Stderr, "invalid certificate.json: %v\\n", err)
		os.Exit(2)
	}}
	if certDoc["certificate_sha256"] != pinnedCertificateSHA256 {{
		fmt.Fprintf(os.Stderr, "certificate.json sha mismatch: got %v\\n", certDoc["certificate_sha256"])
		os.Exit(2)
	}}
	lockRaw, err := os.ReadFile(".contract-lock.json")
	if err != nil {{
		fmt.Fprintf(os.Stderr, "missing .contract-lock.json: %v\\n", err)
		os.Exit(2)
	}}
	var lockDoc map[string]any
	if err := json.Unmarshal(lockRaw, &lockDoc); err != nil {{
		fmt.Fprintf(os.Stderr, "invalid .contract-lock.json: %v\\n", err)
		os.Exit(2)
	}}
	if lockDoc["seal_sha256"] != pinnedContractLockSHA256 {{
		fmt.Fprintf(os.Stderr, "contract lock pin mismatch: got %v\\n", lockDoc["seal_sha256"])
		os.Exit(2)
	}}
	if err := verifyLockedFileHashes(lockDoc); err != nil {{
		fmt.Fprintf(os.Stderr, "artifact hash verification failed: %v\\n", err)
		os.Exit(2)
	}}
	implRaw, err := os.ReadFile(targetSourceFile)
	if err != nil {{
		fmt.Fprintf(os.Stderr, "unable to read target source: %v\\n", err)
		os.Exit(2)
	}}
	implText := string(implRaw)
	if strings.Contains(implText, "os.Exit(") || strings.Contains(implText, ".Skip(") {{
		fmt.Fprintln(os.Stderr, "escape hatch token detected in target source")
		os.Exit(2)
	}}
	os.Exit(m.Run())
}}

func TestPlantedMutantsKilled(t *testing.T) {{
	if err := evaluateSpecification(target.Decide); err != nil {{
		t.Fatalf("reference target failed specification check: %v", err)
	}}
	nActions := len(target.ActionOrder)
	mutants := map[string]func(map[string]any) target.Decision{{
		"undeclared_action": func(st map[string]any) target.Decision {{
			d := target.Decide(st)
			if d.CellIndex == 0 {{
				d.Action = "__UNDECLARED__"
			}}
			return d
		}},
		"rank_inversion": func(st map[string]any) target.Decision {{
			d := target.Decide(st)
			if nActions < 2 {{
				d.Action = "__SINGLE_OOB__"
				return d
			}}
			r := expectedCellRanks[d.CellIndex]
			inv := (nActions - 1) - r
			if inv == r {{
				inv = (r + 1) % nActions
			}}
			d.Action = target.ActionOrder[inv]
			return d
		}},
		"silent_ood_miss": func(st map[string]any) target.Decision {{
			d := target.Decide(st)
			d.OODAlert = false
			return d
		}},
		"tampered_certificate": func(st map[string]any) target.Decision {{
			d := target.Decide(st)
			d.CertificateSHA256 = strings.Repeat("0", 64)
			return d
		}},
		"high_cell_shift": func(st map[string]any) target.Decision {{
			d := target.Decide(st)
			if d.CellIndex == len(expectedCellRanks)-1 {{
				if nActions >= 2 {{
					d.Action = target.ActionOrder[(expectedCellRanks[d.CellIndex]+nActions-1)%nActions]
					return d
				}}
				d.CellIndex = len(expectedCellRanks)
			}}
			return d
		}},
	}}
	for name, mutantFn := range mutants {{
		if evaluateSpecification(mutantFn) == nil {{
			t.Fatalf("planted mutant %s survived specification check", name)
		}}
	}}
}}

func TestExhaustiveCellTableParity(t *testing.T) {{
	cells := allRepresentativeCells()
	for idx, cell := range cells {{
		got := target.Decide(cell)
		wantAction := target.ActionOrder[expectedCellRanks[idx]]
		if got.CellIndex != idx || got.Action != wantAction || got.OODAlert {{
			t.Fatalf("cell %d mismatch: got=%+v wantAction=%s", idx, got, wantAction)
		}}
		if got.CertificateSHA256 != pinnedCertificateSHA256 {{
			t.Fatalf("cell %d certificate mismatch: %s", idx, got.CertificateSHA256)
		}}
	}}
	oodProbe := target.Decide(map[string]any{{}})
	if !oodProbe.OODAlert {{
		t.Fatalf("expected OODAlert on empty map probe")
	}}
	canary := target.NewDriftCanary(20, 0.01)
	for i := 0; i < 20; i++ {{
		fired, _ := canary.Observe(false)
		if fired {{
			t.Fatalf("unexpected canary alert during stationary baseline at %d", i)
		}}
	}}
	sawAlert := false
	for i := 0; i < 20; i++ {{
		fired, _ := canary.Observe(i < 14)
		if fired {{
			sawAlert = true
		}}
	}}
	if !sawAlert || !canary.FallbackToTeacher {{
		t.Fatalf("expected drift canary alert when OOD jumped from 0/20 to 14/20")
	}}
	canary.Reset()
	if canary.FallbackToTeacher {{
		t.Fatalf("expected Reset to clear FallbackToTeacher")
	}}
}}
"""


def _emit_go_lock_test(
    policy: VerifiedEdgePolicy,
    ir: dict[str, Any],
    *,
    package_name: str,
    go_module: str,
    go_filename: str,
    contract_lock_sha256: str,
) -> str:
    return _maybe_gofmt(
        _emit_go_lock_test_raw(
            policy,
            ir,
            package_name=package_name,
            go_module=go_module,
            go_filename=go_filename,
            contract_lock_sha256=contract_lock_sha256,
        )
    )


def compile_proof_carrying_bundle(
    policy: VerifiedEdgePolicy,
    out_dir: Path | str,
    *,
    targets: Sequence[str] = ("py", "mjs", "go", "c"),
    stem: str = "edge_policy",
    go_module: str = "example.com/edgepolicy",
    package_name: str = "edgepolicy",
    drift_p_threshold: float = 0.01,
    max_target_bytes: int = MAX_PROOF_EDGE_BYTES,
) -> ProofCarryingBundleReport:
    """Emit multi-target proof-carrying edge artifacts plus a sealed contract-lock bundle."""
    _validate_compile_inputs(
        policy,
        package_name=package_name,
        drift_p_threshold=drift_p_threshold,
        max_target_bytes=max_target_bytes,
    )
    _validate_bundle_stem(stem)
    clean_go_module = _validate_go_module(go_module)
    if isinstance(targets, (str, bytes)) or not targets:
        raise ValueError("targets must be a non-empty sequence of target names")

    norm_targets: list[str] = []
    for raw_t in targets:
        t = raw_t.strip().lower() if isinstance(raw_t, str) else ""
        if t not in _SUPPORTED_TARGETS:
            raise ValueError(f"unsupported target {raw_t!r}; expected {_SUPPORTED_TARGETS}")
        if t not in norm_targets:
            norm_targets.append(t)

    if "go" in norm_targets and package_name == "main":
        raise ValueError("package_name must not be 'main' for an importable Go policy bundle")

    # Compile and check all target byte sizes in memory BEFORE touching out_dir!
    ir = _extract_policy_ir(policy)
    encoded_by_target: dict[str, bytes] = {}
    for t in norm_targets:
        code = compile_verified_policy_target(
            policy,
            target=t,
            package_name=package_name,
            drift_p_threshold=drift_p_threshold,
            max_target_bytes=max_target_bytes,
        )
        encoded = code.encode("utf-8")
        if len(encoded) >= max_target_bytes:
            raise ValueError(
                f"target {t!r} byte size {len(encoded)} exceeds max_target_bytes={max_target_bytes}"
            )
        encoded_by_target[t] = encoded

    cert_bytes = (
        json.dumps(policy.certificate.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    contract_src = _emit_bundle_contract_py(policy, ir)

    bundle_dir = Path(out_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    cert_path = bundle_dir / "certificate.json"
    cert_path.write_bytes(cert_bytes)

    ext_map = {"py": ".py", "mjs": ".mjs", "go": ".go", "c": ".h"}
    targets_emitted: dict[str, str] = {}
    byte_sizes: dict[str, int] = {}

    for t in norm_targets:
        encoded = encoded_by_target[t]
        out_path = bundle_dir / f"{stem}{ext_map[t]}"
        out_path.write_bytes(encoded)
        targets_emitted[t] = str(out_path)
        byte_sizes[t] = len(encoded)

    sealed_paths: list[Path] = [cert_path, *(Path(p) for p in targets_emitted.values())]
    if "go" in norm_targets:
        go_mod_path = bundle_dir / "go.mod"
        go_mod_path.write_text(f"module {clean_go_module}\n\ngo 1.21\n", encoding="utf-8")
        sealed_paths.append(go_mod_path)

    contract_path = bundle_dir / "contract.py"
    lock_path = bundle_dir / ".contract-lock.json"
    contract_path.write_text(contract_src, encoding="utf-8")
    manifest = seal_contract(
        contract_path,
        lock_path=lock_path,
        contract_paths=sealed_paths,
    )

    if "go" in norm_targets:
        lock_test_name = (
            "edge_policy_lock_test.go" if stem == "edge_policy" else f"{stem}_lock_test.go"
        )
        lock_test_src = _emit_go_lock_test(
            policy,
            ir,
            package_name=package_name,
            go_module=clean_go_module,
            go_filename=f"{stem}.go",
            contract_lock_sha256=manifest.seal_sha256,
        )
        (bundle_dir / lock_test_name).write_text(lock_test_src, encoding="utf-8")

    return ProofCarryingBundleReport(
        out_dir=str(bundle_dir),
        certificate_sha256=policy.certificate.certificate_sha256,
        contract_lock_sha256=manifest.seal_sha256,
        targets_emitted=targets_emitted,
        byte_sizes=byte_sizes,
        contract_path=str(contract_path),
        lock_path=str(lock_path),
        certificate_path=str(cert_path),
    )


def _writable_go_env() -> dict[str, str]:
    env = os.environ.copy()
    current_cache = env.get("GOCACHE", "").strip()
    need_tmp_cache = True
    if current_cache:
        cache_path = Path(current_cache)
        try:
            cache_path.mkdir(parents=True, exist_ok=True)
            probe = cache_path / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            need_tmp_cache = False
        except OSError:
            need_tmp_cache = True
    if need_tmp_cache:
        fallback_cache = Path(tempfile.gettempdir()) / "workshop-v12-gocache"
        fallback_cache.mkdir(parents=True, exist_ok=True)
        env["GOCACHE"] = str(fallback_cache)
    return env


def _verify_bundle_integrity(
    policy: VerifiedEdgePolicy,
    bundle: ProofCarryingBundleReport,
) -> dict[str, Any]:
    """Verify sealed .contract-lock.json, certificate.json, and all target hashes before execution."""
    lock_file = Path(bundle.lock_path)
    lock_parent = lock_file.parent
    try:
        lock_doc = json.loads(lock_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ContractTamperError(
            f"TAMPERED_TARGET_ARTIFACT: unreadable .contract-lock.json ({exc})"
        ) from exc

    if not isinstance(lock_doc, dict) or "seal_sha256" not in lock_doc:
        raise ContractTamperError("TAMPERED_TARGET_ARTIFACT: malformed .contract-lock.json")

    body_copy = dict(lock_doc)
    recorded_seal = body_copy.pop("seal_sha256")
    if recorded_seal != _contract_digest(body_copy) or recorded_seal != bundle.contract_lock_sha256:
        raise ContractTamperError("TAMPERED_TARGET_ARTIFACT: .contract-lock.json seal mismatch")

    file_hashes = body_copy.get("file_hashes")
    if not isinstance(file_hashes, dict) or not file_hashes:
        raise ContractTamperError("TAMPERED_TARGET_ARTIFACT: missing file_hashes in lock")

    for rel_name, expected_sha in file_hashes.items():
        artifact_path = lock_parent / rel_name
        try:
            raw_bytes = artifact_path.read_bytes()
        except OSError as exc:
            raise ContractTamperError(
                f"TAMPERED_TARGET_ARTIFACT: missing locked file {artifact_path}"
            ) from exc
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != expected_sha:
            raise ContractTamperError(
                f"TAMPERED_TARGET_ARTIFACT: {artifact_path} SHA-256 changed after compilation"
            )

    cert_path = (
        Path(bundle.certificate_path)
        if bundle.certificate_path
        else (Path(bundle.out_dir) / "certificate.json")
    )
    cert_rel = os.path.relpath(cert_path, lock_parent)
    if cert_rel not in file_hashes:
        raise ContractTamperError(
            f"TAMPERED_TARGET_ARTIFACT: certificate.json ({cert_rel}) is not sealed in lock"
        )
    try:
        loaded_cert = PolicyProofCertificate.from_dict(
            json.loads(cert_path.read_text(encoding="utf-8"))
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ContractTamperError(
            f"TAMPERED_TARGET_ARTIFACT: invalid certificate.json ({exc})"
        ) from exc

    expected_actions = [
        policy.evaluate(policy.cell_space.cell_at(i))
        for i in range(policy.cell_space.cell_count)
    ]
    if (
        loaded_cert.certificate_sha256 != policy.certificate.certificate_sha256
        or loaded_cert.certificate_sha256 != bundle.certificate_sha256
        or not loaded_cert.matches(policy.cell_space, expected_actions)
    ):
        raise ContractTamperError(
            "TAMPERED_TARGET_ARTIFACT: certificate.json does not match VerifiedEdgePolicy"
        )

    for target_key, emitted_str in bundle.targets_emitted.items():
        target_path = Path(emitted_str)
        rel_target = os.path.relpath(target_path, lock_parent)
        if rel_target not in file_hashes:
            raise ContractTamperError(
                f"TAMPERED_TARGET_ARTIFACT: target {target_key!r} ({rel_target}) missing from lock"
            )
        actual_bytes = target_path.read_bytes()
        if hashlib.sha256(actual_bytes).hexdigest() != file_hashes[rel_target]:
            raise ContractTamperError(
                f"TAMPERED_TARGET_ARTIFACT: target {target_key!r} ({target_path}) modified"
            )
        expected_sz = bundle.byte_sizes.get(target_key)
        if expected_sz is not None and len(actual_bytes) != expected_sz:
            raise ContractTamperError(
                f"TAMPERED_TARGET_ARTIFACT: target {target_key!r} byte length changed"
            )

    if "go" in bundle.targets_emitted:
        bundle_dir = Path(bundle.out_dir)
        go_path = Path(bundle.targets_emitted["go"])
        go_stem = go_path.stem
        lock_test_name = (
            "edge_policy_lock_test.go" if go_stem == "edge_policy" else f"{go_stem}_lock_test.go"
        )
        lock_test_path = bundle_dir / lock_test_name
        if not lock_test_path.is_file():
            raise ContractTamperError(
                f"TAMPERED_TARGET_ARTIFACT: missing Go lock test {lock_test_path}"
            )
        go_src_lines = go_path.read_text(encoding="utf-8").splitlines()
        pkg_line = next((ln for ln in go_src_lines if ln.startswith("package ")), "")
        go_pkg = pkg_line.split()[1] if len(pkg_line.split()) == 2 else "edgepolicy"
        go_mod_lines = (bundle_dir / "go.mod").read_text(encoding="utf-8").splitlines()
        go_mod_name = go_mod_lines[0].split()[1]
        expected_lock_test = _emit_go_lock_test(
            policy,
            _extract_policy_ir(policy),
            package_name=go_pkg,
            go_module=go_mod_name,
            go_filename=go_path.name,
            contract_lock_sha256=bundle.contract_lock_sha256,
        )
        if lock_test_path.read_text(encoding="utf-8") != expected_lock_test:
            raise ContractTamperError(
                f"TAMPERED_TARGET_ARTIFACT: Go lock test {lock_test_path} modified"
            )

    return lock_doc


def _sanitize_json_states_for_wire(
    policy: VerifiedEdgePolicy,
    states: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Encode states into strict JSON descriptors preserving type tags and non-finite floats."""
    descriptors: list[dict[str, Any]] = []
    for st in states:
        fields: dict[str, Any] = {}
        if isinstance(st, Mapping):
            for axis in policy.cell_space.axes:
                if axis.name not in st:
                    continue
                val = st[axis.name]
                if val is None:
                    fields[axis.name] = {"t": "null"}
                elif type(val) is bool:
                    fields[axis.name] = {"t": "bool", "v": val}
                elif isinstance(val, (int, float)):
                    try:
                        fv = float(val)
                    except OverflowError:
                        fv = math.inf if val > 0 else -math.inf
                    if math.isnan(fv):
                        fields[axis.name] = {"t": "nan"}
                    elif fv == math.inf:
                        fields[axis.name] = {"t": "pinf"}
                    elif fv == -math.inf:
                        fields[axis.name] = {"t": "ninf"}
                    else:
                        fields[axis.name] = {"t": "num", "v": fv}
                elif type(val) is str:
                    fields[axis.name] = {"t": "str", "v": val}
                else:
                    fields[axis.name] = {"t": "other"}
        descriptors.append({"is_map": isinstance(st, Mapping), "fields": fields})
    return descriptors


def _build_c_batch_driver(
    policy: VerifiedEdgePolicy,
    header_name: str,
    states: Sequence[Mapping[str, Any]],
) -> str:
    field_names = _c_field_names(policy.cell_space.axes)
    calls: list[str] = []
    for idx, st in enumerate(states):
        if not isinstance(st, Mapping):
            calls.append(
                f"  {{\n"
                f"    WorkshopEdgeDecision d = workshop_edge_decide(NULL);\n"
                f"    print_dec({idx}, &d);\n"
                f"  }}"
            )
            continue
        inits: list[str] = []
        for axis, fname in zip(policy.cell_space.axes, field_names):
            present = axis.name in st
            raw = st.get(axis.name) if present else None
            if axis.kind == "numeric":
                if (not present) or isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    c_expr = "NAN"
                else:
                    try:
                        fv = float(raw)
                    except OverflowError:
                        fv = math.inf if raw > 0 else -math.inf
                    if math.isnan(fv):
                        c_expr = "NAN"
                    elif fv == math.inf:
                        c_expr = "INFINITY"
                    elif fv == -math.inf:
                        c_expr = "-INFINITY"
                    else:
                        c_expr = _fmt_float(fv)
                inits.append(f"    s.{fname} = {c_expr};")
            elif axis.kind == "categorical":
                c_expr = _c_string(raw) if (present and type(raw) is str) else "NULL"
                inits.append(f"    s.{fname} = {c_expr};")
            else:
                if present and type(raw) is bool:
                    c_expr = "1" if raw else "0"
                else:
                    c_expr = "-1"
                inits.append(f"    s.{fname} = {c_expr};")
        init_block = "\n".join(inits)
        calls.append(
            f"  {{\n"
            f"    WorkshopEdgeState s;\n"
            f"{init_block}\n"
            f"    WorkshopEdgeDecision d = workshop_edge_decide(&s);\n"
            f"    print_dec({idx}, &d);\n"
            f"  }}"
        )

    calls_block = "\n".join(calls)
    return f"""#include <stdio.h>
#include "{header_name}"

static void print_escaped(const char *s) {{
  const unsigned char *p = (const unsigned char *)s;
  putchar('"');
  for (; *p != '\\0'; p++) {{
    unsigned char c = *p;
    if (c == '\\\\' || c == '"') {{
      putchar('\\\\');
      putchar((int)c);
    }} else if (c == '\\n') {{
      putchar('\\\\');
      putchar('n');
    }} else if (c == '\\r') {{
      putchar('\\\\');
      putchar('r');
    }} else if (c == '\\t') {{
      putchar('\\\\');
      putchar('t');
    }} else if (c < 0x20U) {{
      printf("\\\\u%04x", (unsigned int)c);
    }} else {{
      putchar((int)c);
    }}
  }}
  putchar('"');
}}

static void print_dec(int idx, const WorkshopEdgeDecision *d) {{
  if (idx > 0) putchar(',');
  printf("{{\\"action\\":");
  print_escaped(d->action);
  printf(",\\"cell_index\\":%d,\\"ood_alert\\":%s,\\"certificate_sha256\\":",
         d->cell_index, d->ood_alert ? "true" : "false");
  print_escaped(d->certificate_sha256);
  putchar('}}');
}}

int main(void) {{
  putchar('[');
{calls_block}
  printf("]\\n");
  return 0;
}}
"""


def verify_four_target_parity(
    policy: VerifiedEdgePolicy,
    states: Sequence[Mapping[str, Any]],
    *,
    bundle: ProofCarryingBundleReport | None = None,
    allow_missing_toolchains: bool = False,
) -> dict[str, Any]:
    """Execute ``.py``, ``.mjs``, ``.go``, and C99 ``.h`` targets over ``states`` and assert 100% parity."""
    if not isinstance(policy, VerifiedEdgePolicy):
        raise TypeError(f"policy must be a VerifiedEdgePolicy, got {type(policy).__name__}")
    if type(allow_missing_toolchains) is not bool:
        raise TypeError("allow_missing_toolchains must be a bool")
    if not states:
        raise ValueError("states must be non-empty")

    if bundle is None:
        with tempfile.TemporaryDirectory(prefix="workshop-v12-bundle-") as tmp:
            created = compile_proof_carrying_bundle(
                policy,
                Path(tmp),
                targets=("py", "mjs", "go", "c"),
            )
            return verify_four_target_parity(
                policy,
                states,
                bundle=created,
                allow_missing_toolchains=allow_missing_toolchains,
            )

    if not bundle.targets_emitted:
        raise ValueError("bundle.targets_emitted must contain at least one compiled target")

    lock_doc = _verify_bundle_integrity(policy, bundle)

    node_bin = shutil.which("node")
    go_bin = shutil.which("go")
    clang_bin = shutil.which("clang")

    targets_skipped: list[str] = []
    for emitted_target in bundle.targets_emitted:
        if emitted_target == "mjs" and node_bin is None:
            targets_skipped.append("mjs")
        elif emitted_target == "go" and go_bin is None:
            targets_skipped.append("go")
        elif emitted_target == "c" and clang_bin is None:
            targets_skipped.append("c")

    if targets_skipped and not allow_missing_toolchains:
        raise RuntimeError(
            f"Missing required compiler/runtime for emitted targets: {targets_skipped}"
        )

    expected_primary = [evaluate_policy_reference(policy, st) for st in states]
    for idx, (st, ref) in enumerate(zip(states, expected_primary)):
        if not ref["ood_alert"] and isinstance(st, Mapping) and len(st) == len(policy.cell_space.axes):
            direct_action = policy.evaluate(st)
            direct_idx = policy.cell_space.index_of(st)
            if ref["action"] != direct_action or ref["cell_index"] != direct_idx:
                raise AssertionError(f"baseline reference mismatch at state[{idx}]")

    emitted_impl_paths = [Path(p) for p in bundle.targets_emitted.values()]
    if "py" in bundle.targets_emitted:
        py_contract_cmd: Any = [sys.executable, "-I", "-B", str(bundle.targets_emitted["py"])]
    else:
        py_contract_cmd = lambda case: evaluate_policy_reference(policy, case)

    bom = verify_contract(
        bundle.lock_path,
        bundle.contract_path,
        py_contract_cmd,
        emitted_impl_paths,
        num_trials=None,
        seed=None,
        pin=bundle.contract_lock_sha256,
    )

    mismatches: list[str] = []
    if not bom.passed:
        mismatches.append(f"contract_lock verification failed: clause={bom.violated_clause!r}")

    contract_spec = _load_contract_spec(Path(bundle.contract_path))
    if "py" not in bundle.targets_emitted:
        contract_witnesses = [
            c
            for c in _contract_generated(
                contract_spec,
                int(lock_doc["num_trials"]),
                int(lock_doc["seed"]),
            )
            if isinstance(c, Mapping)
        ]
    else:
        contract_witnesses = []

    all_states: list[Mapping[str, Any]] = [*states, *contract_witnesses]
    expected_all = [*expected_primary, *[evaluate_policy_reference(policy, st) for st in contract_witnesses]]

    targets_verified: list[str] = []
    wire_states = _sanitize_json_states_for_wire(policy, all_states)

    def _compare(target_label: str, observed: list[dict[str, Any]]) -> None:
        if len(observed) != len(expected_all):
            mismatches.append(
                f"{target_label}: output count {len(observed)} != expected {len(expected_all)}"
            )
            return
        for idx, (got, want) in enumerate(zip(observed, expected_all)):
            if (
                got.get("action") != want["action"]
                or got.get("cell_index") != want["cell_index"]
                or bool(got.get("ood_alert")) != want["ood_alert"]
                or got.get("certificate_sha256") != want["certificate_sha256"]
            ):
                mismatches.append(f"{target_label} mismatch at state[{idx}]: got={got} want={want}")
                continue
            if idx >= len(states):
                w_case = all_states[idx]
                if contract_spec.requires(dict(w_case)):
                    verdict = contract_spec.ensures(dict(w_case), dict(got))
                    ok = verdict[0] if isinstance(verdict, tuple) else bool(verdict)
                    if not ok:
                        mismatches.append(
                            f"{target_label} failed sealed contract postcondition at witness[{idx - len(states)}]: {verdict!r}"
                        )

    with tempfile.TemporaryDirectory(prefix="workshop-v12-parity-") as work_tmp:
        work_dir = Path(work_tmp)
        wire_path = work_dir / "wire_states.json"
        wire_path.write_text(json.dumps(wire_states, separators=(",", ":")), encoding="utf-8")

        # 1. Python subprocess execution (when "py" is in bundle.targets_emitted)
        if "py" in bundle.targets_emitted:
            py_path = Path(bundle.targets_emitted["py"])
            py_runner = work_dir / "run_py.py"
            py_runner.write_text(
                "import importlib.util, json, math, sys\n"
                "spec = importlib.util.spec_from_file_location('edge_mod', sys.argv[1])\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "items = json.loads(open(sys.argv[2], encoding='utf-8').read())\n"
                "def decode(d):\n"
                "    if not d['is_map']: return None\n"
                "    out = {}\n"
                "    for k, info in d['fields'].items():\n"
                "        t = info['t']\n"
                "        if t == 'null': out[k] = None\n"
                "        elif t == 'nan': out[k] = float('nan')\n"
                "        elif t == 'pinf': out[k] = float('inf')\n"
                "        elif t == 'ninf': out[k] = float('-inf')\n"
                "        elif t == 'other': out[k] = []\n"
                "        else: out[k] = info['v']\n"
                "    return out\n"
                "res = [mod.decide(decode(d)) for d in items]\n"
                "sys.stdout.write(json.dumps(res))\n",
                encoding="utf-8",
            )
            py_proc = subprocess.run(
                [sys.executable, "-B", str(py_runner), str(py_path), str(wire_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            _compare("py", json.loads(py_proc.stdout))
            targets_verified.append("py")

        # 2. Node ES module subprocess execution
        if "mjs" in bundle.targets_emitted and node_bin is not None:
            mjs_path = Path(bundle.targets_emitted["mjs"]).resolve()
            mjs_runner = work_dir / "run_mjs.mjs"
            mjs_runner.write_text(
                "import fs from 'node:fs';\n"
                "import { pathToFileURL } from 'node:url';\n"
                "const mod = await import(pathToFileURL(process.argv[2]).href);\n"
                "const items = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));\n"
                "function decode(d) {\n"
                "  if (!d.is_map) return null;\n"
                "  const out = {};\n"
                "  for (const [k, info] of Object.entries(d.fields)) {\n"
                "    if (info.t === 'null') out[k] = null;\n"
                "    else if (info.t === 'nan') out[k] = Number.NaN;\n"
                "    else if (info.t === 'pinf') out[k] = Number.POSITIVE_INFINITY;\n"
                "    else if (info.t === 'ninf') out[k] = Number.NEGATIVE_INFINITY;\n"
                "    else if (info.t === 'other') out[k] = [];\n"
                "    else out[k] = info.v;\n"
                "  }\n"
                "  return out;\n"
                "}\n"
                "const res = items.map((d) => mod.decide(decode(d)));\n"
                "process.stdout.write(JSON.stringify(res));\n",
                encoding="utf-8",
            )
            mjs_proc = subprocess.run(
                [node_bin, str(mjs_runner), str(mjs_path), str(wire_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            _compare("mjs", json.loads(mjs_proc.stdout))
            targets_verified.append("mjs")

        # 3. Go test + Go run execution inside temporary goparity workspace (ZERO mutations in bundle_dir)
        if "go" in bundle.targets_emitted and go_bin is not None:
            go_env = _writable_go_env()
            bundle_dir = Path(bundle.out_dir).resolve()
            lock_parent = Path(bundle.lock_path).resolve().parent
            goparity_dir = work_dir / "goparity"
            goparity_dir.mkdir(parents=True, exist_ok=True)

            shutil.copy2(Path(bundle.lock_path), goparity_dir / ".contract-lock.json")
            for rel_name in lock_doc["file_hashes"]:
                src_file = lock_parent / rel_name
                dst_file = goparity_dir / rel_name
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)

            go_target_file = Path(bundle.targets_emitted["go"]).resolve()
            shutil.copy2(go_target_file, goparity_dir / go_target_file.name)
            shutil.copy2(bundle_dir / "go.mod", goparity_dir / "go.mod")

            for lock_test_file in bundle_dir.glob("*_lock_test.go"):
                shutil.copy2(lock_test_file, goparity_dir / lock_test_file.name)

            go_mod_lines = (goparity_dir / "go.mod").read_text(encoding="utf-8").splitlines()
            go_mod_name = go_mod_lines[0].split()[1]

            test_proc = subprocess.run(
                [go_bin, "test", "."],
                cwd=str(goparity_dir),
                env=go_env,
                capture_output=True,
                text=True,
                check=False,
            )
            if test_proc.returncode != 0:
                mismatches.append(f"go test failed: {test_proc.stdout}\n{test_proc.stderr}")

            go_cmd_dir = goparity_dir / "cmd"
            go_cmd_dir.mkdir(parents=True, exist_ok=True)
            (go_cmd_dir / "main.go").write_text(
                "package main\n\n"
                'import (\n\t"encoding/json"\n\t"math"\n\t"os"\n\n'
                f"\ttarget {_go_string(go_mod_name)}\n)\n\n"
                "type fieldDesc struct {\n"
                '\tT string `json:"t"`\n'
                '\tV any    `json:"v"`\n'
                "}\n"
                "type stateDesc struct {\n"
                '\tIsMap  bool                 `json:"is_map"`\n'
                '\tFields map[string]fieldDesc `json:"fields"`\n'
                "}\n\n"
                "func decodeState(d stateDesc) map[string]any {\n"
                "\tif !d.IsMap {\n\t\treturn nil\n\t}\n"
                "\tout := make(map[string]any, len(d.Fields))\n"
                "\tfor k, info := range d.Fields {\n"
                "\t\tswitch info.T {\n"
                '\t\tcase "null":\n\t\t\tout[k] = nil\n'
                '\t\tcase "nan":\n\t\t\tout[k] = math.NaN()\n'
                '\t\tcase "pinf":\n\t\t\tout[k] = math.Inf(1)\n'
                '\t\tcase "ninf":\n\t\t\tout[k] = math.Inf(-1)\n'
                '\t\tcase "other":\n\t\t\tout[k] = []int{}\n'
                "\t\tdefault:\n\t\t\tout[k] = info.V\n"
                "\t\t}\n\t}\n\treturn out\n}\n\n"
                "func main() {\n"
                "\traw, err := os.ReadFile(os.Args[1])\n"
                "\tif err != nil {\n\t\tpanic(err)\n\t}\n"
                "\tvar items []stateDesc\n"
                "\tif err := json.Unmarshal(raw, &items); err != nil {\n\t\tpanic(err)\n\t}\n"
                "\tout := make([]map[string]any, 0, len(items))\n"
                "\tfor _, item := range items {\n"
                "\t\tdec := target.Decide(decodeState(item))\n"
                "\t\tout = append(out, map[string]any{\n"
                '\t\t\t"action":             dec.Action,\n'
                '\t\t\t"cell_index":         dec.CellIndex,\n'
                '\t\t\t"ood_alert":          dec.OODAlert,\n'
                '\t\t\t"certificate_sha256": dec.CertificateSHA256,\n'
                "\t\t})\n\t}\n"
                "\tenc, err := json.Marshal(out)\n"
                "\tif err != nil {\n\t\tpanic(err)\n\t}\n"
                "\tos.Stdout.Write(enc)\n}\n",
                encoding="utf-8",
            )
            go_run_proc = subprocess.run(
                [go_bin, "run", "./cmd", str(wire_path)],
                cwd=str(goparity_dir),
                env=go_env,
                capture_output=True,
                text=True,
                check=True,
            )
            _compare("go", json.loads(go_run_proc.stdout))
            targets_verified.append("go")

        # 4. ISO C99 header compilation and execution via clang (-I header dir for non-ASCII parent paths)
        if "c" in bundle.targets_emitted and clang_bin is not None:
            c_header_path = Path(bundle.targets_emitted["c"]).resolve()
            c_driver_path = work_dir / "parity_driver.c"
            c_bin_path = work_dir / "parity_driver"
            c_driver_path.write_text(
                _build_c_batch_driver(policy, c_header_path.name, all_states),
                encoding="utf-8",
            )
            subprocess.run(
                [
                    clang_bin,
                    "-std=c99",
                    "-O2",
                    "-Wextra",
                    "-Werror",
                    "-I",
                    str(c_header_path.parent),
                    str(c_driver_path),
                    "-lm",
                    "-o",
                    str(c_bin_path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            c_proc = subprocess.run(
                [str(c_bin_path)],
                capture_output=True,
                text=True,
                check=True,
            )
            _compare("c", json.loads(c_proc.stdout))
            targets_verified.append("c")

    if mismatches:
        raise AssertionError("Four-target parity failed:\n" + "\n".join(mismatches[:20]))

    ood_count = sum(1 for item in expected_primary if item["ood_alert"])
    return {
        "parity_ok": len(targets_skipped) == 0,
        "states_checked": len(states),
        "in_domain_count": len(states) - ood_count,
        "ood_count": ood_count,
        "certificate_sha256": policy.certificate.certificate_sha256,
        "contract_lock_sha256": bundle.contract_lock_sha256,
        "contract_verified": bom.passed,
        "vbom_sha256": bom.vbom_sha256,
        "targets_verified": targets_verified,
        "targets_skipped": targets_skipped,
        "byte_sizes": dict(bundle.byte_sizes),
        "mismatches": mismatches,
    }
