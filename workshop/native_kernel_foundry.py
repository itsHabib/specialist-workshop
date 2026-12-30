"""Native C11/Accelerate & Portable C99 Inference Kernel Foundry for Specialist Workshop.

Compiles compact distilled specialist MLPs and permutation-invariant entity Set-Attention
Transformers (from JSON or zero-dependency stdlib `.safetensors` weights) into 64-byte
cache-line-aligned C11 + Apple Accelerate / ARM64 NEON (or portable ISO C99) `.dylib`/`.so`
shared libraries with:
  1. Zero-dependency stdlib `.safetensors` binary reader/writer (`F64` and `F32`)
  2. 64-byte `posix_memalign` immutable weight arena + thread-local scratch arenas
  3. Strict `<= 1e-12` float64 parity gates across `B = 1, 2, 8, 16` and multi-threaded
     `ThreadPoolExecutor` concurrency stress (`verify_native_parity`)
  4. Hardened `ctypes` FFI wrapper generator & adversarial bounds auditor (`audit_ffi_bounds_safety`)
     with `<PREFIX>_DISABLE_NATIVE=1` pure-Python fallback
  5. AddressSanitizer + UndefinedBehaviorSanitizer compile-and-test runner (`run_asan_ubsan_check`)
  6. Microsecond `p50`/`p95`/`p99` latency & CPU speedup benchmark (`benchmark_native_kernel`)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

SUPPORTED_KERNEL_ARCHITECTURES: tuple[str, ...] = (
    "specialist_mlp",
    "multi_head_mlp",
    "set_attention_transformer",
)
SUPPORTED_KERNEL_BACKENDS: tuple[str, ...] = (
    "auto",
    "accelerate_c11",
    "portable_c99",
)
SUPPORTED_ACTIVATIONS: tuple[str, ...] = (
    "gelu_tanh",
    "tanh",
    "relu",
    "silu",
)
SUPPORTED_POOLING_MODES: tuple[str, ...] = (
    "mean",
    "mean_max",
)

CACHE_LINE_ALIGNMENT_BYTES: int = 64
MAX_SAFE_BATCH_SIZE: int = 65_536
MAX_SAFETENSORS_HEADER_BYTES: int = 16 * 1024 * 1024
DEFAULT_PARITY_ATOL: float = 1e-12
_LAYERNORM_EPS: float = 1e-5
_GELU_SQRT_2_OVER_PI: float = 0.7978845608028654  # math.sqrt(2.0 / math.pi)
_GELU_CUBIC_COEFF: float = 0.044715
_C_IDENTIFIER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,47}$")


# ---------------------------------------------------------------------------
# Dataclasses & Reports
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SafetensorEntry:
    name: str
    dtype: str
    shape: tuple[int, ...]
    values: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "num_elements": len(self.values),
        }


@dataclass(frozen=True)
class CompiledNativeKernel:
    prefix: str
    architecture: str
    backend: str
    c_source_path: str
    header_path: str
    shared_lib_path: str
    wrapper_path: str
    input_stride: int
    output_stride: int
    expected_weight_doubles: int
    source_sha256: str
    binary_sha256: str
    compiler: str
    compile_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "prefix": self.prefix,
            "architecture": self.architecture,
            "backend": self.backend,
            "c_source_path": self.c_source_path,
            "header_path": self.header_path,
            "shared_lib_path": self.shared_lib_path,
            "wrapper_path": self.wrapper_path,
            "input_stride": self.input_stride,
            "output_stride": self.output_stride,
            "expected_weight_doubles": self.expected_weight_doubles,
            "source_sha256": self.source_sha256,
            "binary_sha256": self.binary_sha256,
            "compiler": self.compiler,
            "compile_flags": list(self.compile_flags),
        }


@dataclass(frozen=True)
class NativeParityReport:
    passed: bool
    architecture: str
    backend: str
    max_abs_diff: float
    atol: float
    batch_max_diffs: dict[int, float]
    weights_aligned_64: bool
    scratch_aligned_64: bool
    thread_pool_passed: bool
    thread_pool_workers: int
    thread_pool_calls: int
    thread_pool_max_diff: float
    fallback_env_passed: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "architecture": self.architecture,
            "backend": self.backend,
            "max_abs_diff": self.max_abs_diff,
            "atol": self.atol,
            "batch_max_diffs": {str(k): v for k, v in sorted(self.batch_max_diffs.items())},
            "weights_aligned_64": self.weights_aligned_64,
            "scratch_aligned_64": self.scratch_aligned_64,
            "thread_pool_passed": self.thread_pool_passed,
            "thread_pool_workers": self.thread_pool_workers,
            "thread_pool_calls": self.thread_pool_calls,
            "thread_pool_max_diff": self.thread_pool_max_diff,
            "fallback_env_passed": self.fallback_env_passed,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class FFIBoundsAuditReport:
    passed: bool
    prefix: str
    checks_run: int
    checks_passed: int
    rejected_cases: dict[str, str]
    disable_native_fallback_verified: bool
    c_abi_direct_guards_verified: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "prefix": self.prefix,
            "checks_run": self.checks_run,
            "checks_passed": self.checks_passed,
            "rejected_cases": dict(sorted(self.rejected_cases.items())),
            "disable_native_fallback_verified": self.disable_native_fallback_verified,
            "c_abi_direct_guards_verified": self.c_abi_direct_guards_verified,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class SanitizerAuditReport:
    passed: bool
    sanitizer_supported: bool
    compiler: str
    backend: str
    sanitizer_flags: tuple[str, ...]
    cases_executed: int
    returncode: int
    stderr_excerpt: str
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "sanitizer_supported": self.sanitizer_supported,
            "compiler": self.compiler,
            "backend": self.backend,
            "sanitizer_flags": list(self.sanitizer_flags),
            "cases_executed": self.cases_executed,
            "returncode": self.returncode,
            "stderr_excerpt": self.stderr_excerpt,
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class NativeBenchmarkReport:
    architecture: str
    backend: str
    batch_size: int
    iterations: int
    warmup: int
    native_p50_us: float
    native_p95_us: float
    native_p99_us: float
    python_p50_us: float
    python_p95_us: float
    python_p99_us: float
    speedup_p50: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "backend": self.backend,
            "batch_size": self.batch_size,
            "iterations": self.iterations,
            "warmup": self.warmup,
            "native_p50_us": round(self.native_p50_us, 3),
            "native_p95_us": round(self.native_p95_us, 3),
            "native_p99_us": round(self.native_p99_us, 3),
            "python_p50_us": round(self.python_p50_us, 3),
            "python_p95_us": round(self.python_p95_us, 3),
            "python_p99_us": round(self.python_p99_us, 3),
            "speedup_p50": round(self.speedup_p50, 2),
        }


# ---------------------------------------------------------------------------
# Helpers & Zero-Dependency Stdlib `.safetensors` Reader/Writer
# ---------------------------------------------------------------------------


def _is_exact_int(val: Any) -> bool:
    return type(val) is int


def _require_finite_float(val: Any, context: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{context}: expected finite int/float, got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{context}: non-finite float {val!r} rejected")
    return fval


def _flatten_numeric_nested(obj: Any, context: str) -> tuple[list[float], tuple[int, ...]]:
    """Flatten a 1D/2D/3D nested numeric sequence or flat list and infer shape."""
    if isinstance(obj, (bytes, bytearray, str, Mapping)) or not isinstance(obj, Sequence):
        raise TypeError(f"{context}: expected numeric sequence")
    if len(obj) == 0:
        raise ValueError(f"{context}: tensor cannot be empty")
    if not isinstance(obj[0], Sequence) or isinstance(obj[0], (bytes, bytearray, str)):
        vals = [_require_finite_float(v, context) for v in obj]
        return vals, (len(vals),)
    out: list[float] = []
    sub_shape: tuple[int, ...] | None = None
    for idx, sub in enumerate(obj):
        sub_vals, s_shape = _flatten_numeric_nested(sub, f"{context}[{idx}]")
        if sub_shape is None:
            sub_shape = s_shape
        elif s_shape != sub_shape:
            raise ValueError(f"{context}: ragged tensor shape {s_shape} != {sub_shape}")
        out.extend(sub_vals)
    assert sub_shape is not None
    return out, (len(obj), *sub_shape)


def _prod(shape: Sequence[int]) -> int:
    acc = 1
    for dim in shape:
        if not _is_exact_int(dim) or dim <= 0:
            raise ValueError(f"invalid tensor dimension {dim!r}")
        acc *= dim
    return acc


def _reject_json_nonfinite(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token!r} rejected")


def write_safetensors_bytes(
    tensors: Mapping[str, Any],
    *,
    dtype: str = "F64",
    shapes: Mapping[str, Sequence[int]] | None = None,
    metadata: Mapping[str, str] | None = None,
) -> bytes:
    """Serialize named float tensors to standard `.safetensors` binary format using Python stdlib."""
    default_dtype = dtype.upper()
    if default_dtype not in ("F64", "F32"):
        raise ValueError(f"unsupported safetensors dtype {dtype!r}; expected 'F64' or 'F32'")
    if not isinstance(tensors, Mapping) or len(tensors) == 0:
        raise ValueError("tensors must be a non-empty mapping")

    header_obj: dict[str, Any] = {}
    if metadata is not None:
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a string-to-string mapping")
        clean_meta: dict[str, str] = {}
        for mk, mv in metadata.items():
            if not isinstance(mk, str) or not isinstance(mv, str):
                raise TypeError("safetensors __metadata__ keys and values must be strings")
            clean_meta[mk] = mv
        header_obj["__metadata__"] = clean_meta

    data_chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise ValueError(f"invalid tensor name {name!r}")
        raw_entry = tensors[name]
        t_dtype = default_dtype
        explicit_shape: tuple[int, ...] | None = None
        if isinstance(raw_entry, SafetensorEntry):
            t_dtype = raw_entry.dtype.upper()
            explicit_shape = tuple(raw_entry.shape)
            flat_vals = [_require_finite_float(v, name) for v in raw_entry.values]
        elif isinstance(raw_entry, Mapping):
            t_dtype = str(raw_entry.get("dtype", default_dtype)).upper()
            raw_vals = raw_entry.get("values", raw_entry.get("data"))
            flat_vals, inferred = _flatten_numeric_nested(raw_vals, name)
            if "shape" in raw_entry and raw_entry["shape"] is not None:
                explicit_shape = tuple(int(d) for d in raw_entry["shape"])
            else:
                explicit_shape = inferred
        else:
            flat_vals, inferred = _flatten_numeric_nested(raw_entry, name)
            if shapes is not None and name in shapes:
                explicit_shape = tuple(int(d) for d in shapes[name])
            else:
                explicit_shape = inferred

        if t_dtype not in ("F64", "F32"):
            raise ValueError(f"tensor {name!r}: unsupported dtype {t_dtype!r}")
        assert explicit_shape is not None
        expected_elems = _prod(explicit_shape)
        if len(flat_vals) != expected_elems:
            raise ValueError(
                f"tensor {name!r}: shape {explicit_shape} expects {expected_elems} elements, got {len(flat_vals)}"
            )

        if t_dtype == "F64":
            packed = struct.pack(f"<{expected_elems}d", *flat_vals)
        else:
            packed = struct.pack(f"<{expected_elems}f", *flat_vals)

        begin = offset
        end = begin + len(packed)
        header_obj[name] = {
            "dtype": t_dtype,
            "shape": list(explicit_shape),
            "data_offsets": [begin, end],
        }
        data_chunks.append(packed)
        offset = end

    header_raw = json.dumps(header_obj, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")
    pad_len = (8 - (len(header_raw) % 8)) % 8
    header_padded = header_raw + (b" " * pad_len)
    prefix_len = struct.pack("<Q", len(header_padded))
    return prefix_len + header_padded + b"".join(data_chunks)


def read_safetensors_bytes(
    blob: bytes | bytearray | memoryview,
) -> tuple[dict[str, SafetensorEntry], dict[str, str]]:
    """Parse and validate a `.safetensors` binary payload using only Python stdlib."""
    mv = memoryview(blob)
    total_len = len(mv)
    if total_len < 8:
        raise ValueError("truncated safetensors buffer (< 8 bytes)")
    (header_len,) = struct.unpack_from("<Q", mv, 0)
    if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"invalid safetensors header length: {header_len}")
    if 8 + header_len > total_len:
        raise ValueError("truncated safetensors buffer: header exceeds file length")

    try:
        header_str = bytes(mv[8 : 8 + header_len]).decode("utf-8")
        header = json.loads(header_str, parse_constant=_reject_json_nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"corrupt safetensors JSON header: {exc}") from exc

    if not isinstance(header, dict):
        raise ValueError("safetensors header must decode to a JSON object")

    metadata: dict[str, str] = {}
    if "__metadata__" in header:
        raw_meta = header["__metadata__"]
        if not isinstance(raw_meta, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()
        ):
            raise ValueError("safetensors __metadata__ must be a string-to-string object")
        metadata = dict(raw_meta)

    data_offset_base = 8 + header_len
    data_region_len = total_len - data_offset_base
    spans: list[tuple[int, int, str]] = []
    entries: dict[str, SafetensorEntry] = {}

    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"tensor {name!r} header entry must be an object")
        t_dtype = info.get("dtype")
        if t_dtype not in ("F64", "F32"):
            raise ValueError(f"tensor {name!r}: unsupported dtype {t_dtype!r}; expected 'F64' or 'F32'")
        raw_shape = info.get("shape")
        if not isinstance(raw_shape, list) or len(raw_shape) == 0 or not all(_is_exact_int(d) and d > 0 for d in raw_shape):
            raise ValueError(f"tensor {name!r}: invalid shape {raw_shape!r}")
        shape = tuple(raw_shape)
        count = _prod(shape)

        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not _is_exact_int(offsets[0])
            or not _is_exact_int(offsets[1])
        ):
            raise ValueError(f"tensor {name!r}: invalid data_offsets {offsets!r}")
        begin, end = offsets
        if begin < 0 or end < begin or end > data_region_len:
            raise ValueError(f"tensor {name!r}: out-of-bounds data_offsets [{begin}, {end}]")

        itemsize = 8 if t_dtype == "F64" else 4
        expected_bytes = count * itemsize
        if (end - begin) != expected_bytes:
            raise ValueError(
                f"tensor {name!r}: byte span {end - begin} != expected {expected_bytes} for {t_dtype} {shape}"
            )
        spans.append((begin, end, name))

        fmt = f"<{count}{'d' if t_dtype == 'F64' else 'f'}"
        vals = struct.unpack_from(fmt, mv, data_offset_base + begin)
        fvals = tuple(float(v) for v in vals)
        if not all(math.isfinite(v) for v in fvals):
            raise ValueError(f"tensor {name!r} contains non-finite NaN/Inf weights")
        entries[name] = SafetensorEntry(name=name, dtype=t_dtype, shape=shape, values=fvals)

    spans.sort(key=lambda item: (item[0], item[1]))
    for idx in range(1, len(spans)):
        prev_end = spans[idx - 1][1]
        curr_begin = spans[idx][0]
        if curr_begin < prev_end:
            raise ValueError(
                f"overlapping safetensors data_offsets between {spans[idx - 1][2]!r} and {spans[idx][2]!r}"
            )

    return entries, metadata


def save_safetensors(
    path: Path | str,
    tensors: Mapping[str, Any],
    *,
    dtype: str = "F64",
    shapes: Mapping[str, Sequence[int]] | None = None,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    dest = Path(path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(write_safetensors_bytes(tensors, dtype=dtype, shapes=shapes, metadata=metadata))
    return dest


def load_safetensors(path: Path | str) -> tuple[dict[str, SafetensorEntry], dict[str, str]]:
    src = Path(path).resolve()
    return read_safetensors_bytes(src.read_bytes())


# ---------------------------------------------------------------------------
# Spec Validation, Demo Builders & Weight Layout
# ---------------------------------------------------------------------------


def _expected_tensor_shapes(spec: Mapping[str, Any]) -> list[tuple[str, tuple[int, ...]]]:
    arch = str(spec.get("architecture", ""))
    cfg = spec.get("config", {})
    if not isinstance(cfg, Mapping):
        raise ValueError("spec.config must be a mapping")

    layout: list[tuple[str, tuple[int, ...]]] = []
    if arch in ("specialist_mlp", "multi_head_mlp"):
        in_dim = int(cfg["in_dim"])
        hidden_dims = [int(h) for h in cfg["hidden_dims"]]
        out_dim = int(cfg["out_dim"])
        use_ln = bool(cfg.get("layer_norm", True))
        dims = [in_dim, *hidden_dims, out_dim]
        num_layers = len(dims) - 1
        for i in range(num_layers):
            d_in, d_out = dims[i], dims[i + 1]
            layout.append((f"layers.{i}.weight", (d_out, d_in)))
            layout.append((f"layers.{i}.bias", (d_out,)))
            if use_ln and i < num_layers - 1:
                layout.append((f"layers.{i}.ln_gamma", (d_out,)))
                layout.append((f"layers.{i}.ln_beta", (d_out,)))
        if arch == "multi_head_mlp":
            head_dims = [int(h) for h in cfg["head_dims"]]
            layout.append(("head_log_scales", (len(head_dims),)))
        return layout

    if arch == "set_attention_transformer":
        in_dim = int(cfg["in_dim"])
        d_model = int(cfg["d_model"])
        ffn_dim = int(cfg["ffn_dim"])
        num_layers = int(cfg["num_layers"])
        out_dim = int(cfg["out_dim"])
        pooling = str(cfg.get("pooling", "mean_max"))
        pool_dim = d_model * 2 if pooling == "mean_max" else d_model

        layout.append(("in_proj.weight", (d_model, in_dim)))
        layout.append(("in_proj.bias", (d_model,)))
        for l_idx in range(num_layers):
            p = f"blocks.{l_idx}"
            layout.extend(
                [
                    (f"{p}.ln1_gamma", (d_model,)),
                    (f"{p}.ln1_beta", (d_model,)),
                    (f"{p}.qkv_weight", (3 * d_model, d_model)),
                    (f"{p}.qkv_bias", (3 * d_model,)),
                    (f"{p}.out_weight", (d_model, d_model)),
                    (f"{p}.out_bias", (d_model,)),
                    (f"{p}.ln2_gamma", (d_model,)),
                    (f"{p}.ln2_beta", (d_model,)),
                    (f"{p}.ffn1_weight", (ffn_dim, d_model)),
                    (f"{p}.ffn1_bias", (ffn_dim,)),
                    (f"{p}.ffn2_weight", (d_model, ffn_dim)),
                    (f"{p}.ffn2_bias", (d_model,)),
                ]
            )
        layout.append(("final_ln.gamma", (d_model,)))
        layout.append(("final_ln.beta", (d_model,)))
        layout.append(("head.weight", (out_dim, pool_dim)))
        layout.append(("head.bias", (out_dim,)))
        return layout

    raise ValueError(f"unsupported architecture {arch!r}; expected one of {SUPPORTED_KERNEL_ARCHITECTURES}")


def validate_kernel_spec(spec: Mapping[str, Any]) -> list[str]:
    """Validate a declarative specialist kernel specification and return any contract violations."""
    errors: list[str] = []
    if not isinstance(spec, Mapping):
        return ["spec must be a mapping"]

    arch = spec.get("architecture")
    if arch not in SUPPORTED_KERNEL_ARCHITECTURES:
        errors.append(f"architecture {arch!r} not in {SUPPORTED_KERNEL_ARCHITECTURES}")
        return errors

    prefix = str(spec.get("prefix", "specialist_kernel"))
    if not _C_IDENTIFIER_RE.match(prefix):
        errors.append(f"invalid C symbol prefix {prefix!r}")

    cfg = spec.get("config")
    if not isinstance(cfg, Mapping):
        errors.append("config must be a mapping")
        return errors

    act = cfg.get("activation", "gelu_tanh")
    if act not in SUPPORTED_ACTIVATIONS:
        errors.append(f"activation {act!r} not in {SUPPORTED_ACTIVATIONS}")

    if arch in ("specialist_mlp", "multi_head_mlp"):
        for k in ("in_dim", "out_dim"):
            v = cfg.get(k)
            if not _is_exact_int(v) or v <= 0 or v > 4096:
                errors.append(f"config.{k} must be an int in [1, 4096], got {v!r}")
        hdims = cfg.get("hidden_dims")
        if (
            not isinstance(hdims, Sequence)
            or isinstance(hdims, (str, bytes))
            or len(hdims) == 0
            or len(hdims) > 16
            or not all(_is_exact_int(h) and 0 < h <= 4096 for h in hdims)
        ):
            errors.append("config.hidden_dims must be a non-empty sequence of ints in [1, 4096]")
        if arch == "multi_head_mlp":
            head_dims = cfg.get("head_dims")
            if (
                not isinstance(head_dims, Sequence)
                or isinstance(head_dims, (str, bytes))
                or len(head_dims) == 0
                or len(head_dims) > 64
                or not all(_is_exact_int(h) and 2 <= h <= 4096 for h in head_dims)
            ):
                errors.append("config.head_dims must be a non-empty sequence of ints in [2, 4096]")
            elif _is_exact_int(cfg.get("out_dim")) and sum(int(h) for h in head_dims) != int(cfg["out_dim"]):
                errors.append(
                    f"sum(config.head_dims)={sum(int(h) for h in head_dims)} != config.out_dim={cfg['out_dim']}"
                )
            pm = cfg.get("pre_mask_input", False)
            if not isinstance(pm, bool):
                errors.append("config.pre_mask_input must be a boolean")
    else:
        for k in ("num_entities", "in_dim", "d_model", "num_heads", "ffn_dim", "num_layers", "out_dim"):
            v = cfg.get(k)
            if not _is_exact_int(v) or v <= 0 or v > 2048:
                errors.append(f"config.{k} must be an int in [1, 2048], got {v!r}")
        if not errors:
            d_model = int(cfg["d_model"])
            num_heads = int(cfg["num_heads"])
            if d_model % num_heads != 0:
                errors.append(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        pooling = cfg.get("pooling", "mean_max")
        if pooling not in SUPPORTED_POOLING_MODES:
            errors.append(f"pooling {pooling!r} not in {SUPPORTED_POOLING_MODES}")

    if errors:
        return errors

    tensors = spec.get("tensors")
    if not isinstance(tensors, Mapping):
        errors.append("tensors must be a mapping of parameter arrays")
        return errors

    for t_name, want_shape in _expected_tensor_shapes(spec):
        if t_name not in tensors:
            errors.append(f"missing required weight tensor {t_name!r}")
            continue
        raw_t = tensors[t_name]
        try:
            if isinstance(raw_t, SafetensorEntry):
                flat_vals = list(raw_t.values)
                got_shape = raw_t.shape
                for v in flat_vals:
                    _require_finite_float(v, t_name)
            else:
                flat_vals, got_shape = _flatten_numeric_nested(raw_t, t_name)
            want_elems = _prod(want_shape)
            if len(flat_vals) != want_elems or (len(got_shape) > 1 and got_shape != want_shape):
                errors.append(
                    f"tensor {t_name!r} shape/count mismatch: got shape={got_shape} ({len(flat_vals)} elems), "
                    f"expected {want_shape} ({want_elems} elems)"
                )
        except (TypeError, ValueError) as exc:
            errors.append(str(exc))

    return errors


def _init_weight_vec(rng: random.Random, count: int, scale: float) -> list[float]:
    return [round(rng.gauss(0.0, scale), 7) for _ in range(count)]


def build_demo_mlp_spec(
    *,
    prefix: str = "specialist_mlp",
    in_dim: int = 32,
    hidden_dims: Sequence[int] = (64, 64),
    out_dim: int = 8,
    activation: str = "gelu_tanh",
    layer_norm: bool = True,
    seed: int = 17,
) -> dict[str, Any]:
    """Build a 100% domain-neutral distilled Specialist MLP specification."""
    rng = random.Random(seed)
    h_list = [int(h) for h in hidden_dims]
    dims = [int(in_dim), *h_list, int(out_dim)]
    tensors: dict[str, list[float]] = {}
    shapes: dict[str, list[int]] = {}
    num_layers = len(dims) - 1
    for i in range(num_layers):
        d_in, d_out = dims[i], dims[i + 1]
        scale = math.sqrt(2.0 / (d_in + d_out))
        tensors[f"layers.{i}.weight"] = _init_weight_vec(rng, d_out * d_in, scale)
        shapes[f"layers.{i}.weight"] = [d_out, d_in]
        tensors[f"layers.{i}.bias"] = _init_weight_vec(rng, d_out, 0.05)
        shapes[f"layers.{i}.bias"] = [d_out]
        if layer_norm and i < num_layers - 1:
            tensors[f"layers.{i}.ln_gamma"] = [round(1.0 + rng.uniform(-0.08, 0.08), 7) for _ in range(d_out)]
            shapes[f"layers.{i}.ln_gamma"] = [d_out]
            tensors[f"layers.{i}.ln_beta"] = _init_weight_vec(rng, d_out, 0.03)
            shapes[f"layers.{i}.ln_beta"] = [d_out]

    return {
        "schema": "workshop-native-kernel/v1",
        "prefix": prefix,
        "architecture": "specialist_mlp",
        "config": {
            "in_dim": int(in_dim),
            "hidden_dims": h_list,
            "out_dim": int(out_dim),
            "activation": activation,
            "layer_norm": bool(layer_norm),
        },
        "tensor_shapes": shapes,
        "tensors": tensors,
    }


def head_temperatures_to_log_scales(temperatures: Sequence[float]) -> list[float]:
    """Convert positive per-head temperatures ``T_h > 0`` to ``s_h = -log(T_h)``."""
    if not isinstance(temperatures, Sequence) or isinstance(temperatures, (str, bytes)) or not temperatures:
        raise ValueError("temperatures must be a non-empty sequence of positive floats")
    out: list[float] = []
    for idx, t in enumerate(temperatures):
        tv = _require_finite_float(t, f"temperatures[{idx}]")
        if tv <= 0.0:
            raise ValueError(f"temperatures[{idx}] must be > 0, got {tv!r}")
        out.append(max(-6.0, min(6.0, -math.log(tv))))
    return out


def build_demo_multi_head_mlp_spec(
    *,
    prefix: str = "multi_head_mlp",
    in_dim: int = 24,
    hidden_dims: Sequence[int] = (64, 64),
    head_dims: Sequence[int] = (4, 4, 6, 4, 5),
    head_temperatures: Sequence[float] | None = None,
    pre_mask_input: bool = True,
    activation: str = "gelu_tanh",
    layer_norm: bool = True,
    seed: int = 31,
) -> dict[str, Any]:
    """Build a 100% domain-neutral coupled Multi-Head MLP spec with partitioned softmax & temperatures."""
    h_dims = [int(h) for h in head_dims]
    out_dim = sum(h_dims)
    base = build_demo_mlp_spec(
        prefix=prefix,
        in_dim=in_dim,
        hidden_dims=hidden_dims,
        out_dim=out_dim,
        activation=activation,
        layer_norm=layer_norm,
        seed=seed,
    )
    temps = list(head_temperatures) if head_temperatures is not None else [1.0] * len(h_dims)
    if len(temps) != len(h_dims):
        raise ValueError(f"head_temperatures length {len(temps)} != len(head_dims) {len(h_dims)}")
    tensors = dict(base["tensors"])
    shapes = dict(base["tensor_shapes"])
    tensors["head_log_scales"] = head_temperatures_to_log_scales(temps)
    shapes["head_log_scales"] = [len(h_dims)]
    return {
        "schema": "workshop-native-kernel/v1",
        "prefix": prefix,
        "architecture": "multi_head_mlp",
        "config": {
            **base["config"],
            "head_dims": h_dims,
            "pre_mask_input": bool(pre_mask_input),
        },
        "tensor_shapes": shapes,
        "tensors": tensors,
    }


def build_demo_set_transformer_spec(
    *,
    prefix: str = "entity_set_attn",
    num_entities: int = 16,
    in_dim: int = 16,
    d_model: int = 32,
    num_heads: int = 4,
    ffn_dim: int = 64,
    num_layers: int = 2,
    out_dim: int = 8,
    activation: str = "gelu_tanh",
    pooling: str = "mean_max",
    seed: int = 29,
) -> dict[str, Any]:
    """Build a 100% domain-neutral permutation-invariant Entity Set-Attention Transformer spec."""
    rng = random.Random(seed)
    tensors: dict[str, list[float]] = {}
    shapes: dict[str, list[int]] = {}

    def add_mat(name: str, rows: int, cols: int) -> None:
        tensors[name] = _init_weight_vec(rng, rows * cols, math.sqrt(2.0 / (rows + cols)))
        shapes[name] = [rows, cols]

    def add_vec(name: str, dim: int, *, ones: bool = False) -> None:
        if ones:
            tensors[name] = [round(1.0 + rng.uniform(-0.08, 0.08), 7) for _ in range(dim)]
        else:
            tensors[name] = _init_weight_vec(rng, dim, 0.04)
        shapes[name] = [dim]

    add_mat("in_proj.weight", d_model, in_dim)
    add_vec("in_proj.bias", d_model)
    for l_idx in range(num_layers):
        p = f"blocks.{l_idx}"
        add_vec(f"{p}.ln1_gamma", d_model, ones=True)
        add_vec(f"{p}.ln1_beta", d_model)
        add_mat(f"{p}.qkv_weight", 3 * d_model, d_model)
        add_vec(f"{p}.qkv_bias", 3 * d_model)
        add_mat(f"{p}.out_weight", d_model, d_model)
        add_vec(f"{p}.out_bias", d_model)
        add_vec(f"{p}.ln2_gamma", d_model, ones=True)
        add_vec(f"{p}.ln2_beta", d_model)
        add_mat(f"{p}.ffn1_weight", ffn_dim, d_model)
        add_vec(f"{p}.ffn1_bias", ffn_dim)
        add_mat(f"{p}.ffn2_weight", d_model, ffn_dim)
        add_vec(f"{p}.ffn2_bias", d_model)

    add_vec("final_ln.gamma", d_model, ones=True)
    add_vec("final_ln.beta", d_model)
    pool_dim = d_model * 2 if pooling == "mean_max" else d_model
    add_mat("head.weight", out_dim, pool_dim)
    add_vec("head.bias", out_dim)

    return {
        "schema": "workshop-native-kernel/v1",
        "prefix": prefix,
        "architecture": "set_attention_transformer",
        "config": {
            "num_entities": int(num_entities),
            "in_dim": int(in_dim),
            "d_model": int(d_model),
            "num_heads": int(num_heads),
            "ffn_dim": int(ffn_dim),
            "num_layers": int(num_layers),
            "out_dim": int(out_dim),
            "activation": activation,
            "pooling": pooling,
        },
        "tensor_shapes": shapes,
        "tensors": tensors,
    }


def export_spec_to_safetensors(
    spec: Mapping[str, Any],
    path: Path | str,
    *,
    dtype: str = "F64",
) -> Path:
    """Export a validated kernel spec into a self-describing `.safetensors` binary file."""
    errs = validate_kernel_spec(spec)
    if errs:
        raise ValueError("Invalid kernel spec: " + "; ".join(errs))
    expected_shapes = dict(_expected_tensor_shapes(spec))
    meta = {
        "schema": "workshop-native-kernel/v1",
        "prefix": str(spec.get("prefix", "specialist_kernel")),
        "architecture": str(spec["architecture"]),
        "workshop_kernel_config": json.dumps(spec["config"], sort_keys=True, separators=(",", ":")),
    }
    return save_safetensors(path, spec["tensors"], dtype=dtype, shapes=expected_shapes, metadata=meta)


def load_kernel_spec(
    weights_path: Path | str,
    *,
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load a kernel spec from either a `.safetensors` binary file or a `.json` weights file."""
    wp = Path(weights_path).resolve()
    ext_cfg: dict[str, Any] = {}
    if config_path:
        ext_cfg = json.loads(Path(config_path).resolve().read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite)

    if wp.suffix.lower() == ".safetensors":
        entries, meta = load_safetensors(wp)
        arch = ext_cfg.get("architecture") or meta.get("architecture")
        prefix = ext_cfg.get("prefix") or meta.get("prefix", "specialist_kernel")
        cfg = ext_cfg.get("config")
        if cfg is None and "workshop_kernel_config" in meta:
            cfg = json.loads(meta["workshop_kernel_config"], parse_constant=_reject_json_nonfinite)
        if not arch or not isinstance(cfg, Mapping):
            raise ValueError(
                f"safetensors {wp.name} lacks embedded workshop_kernel_config metadata; supply --config <spec.json>"
            )
        spec = {
            "schema": "workshop-native-kernel/v1",
            "prefix": str(prefix),
            "architecture": str(arch),
            "config": dict(cfg),
            "tensor_shapes": {k: list(v.shape) for k, v in entries.items()},
            "tensors": {k: list(v.values) for k, v in entries.items()},
        }
    else:
        spec = json.loads(wp.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite)
        if ext_cfg:
            spec = {**spec, **ext_cfg}

    errs = validate_kernel_spec(spec)
    if errs:
        raise ValueError("Invalid loaded kernel spec: " + "; ".join(errs))
    return spec


def kernel_io_strides(spec: Mapping[str, Any]) -> tuple[int, int]:
    """Return `(input_stride, output_stride)` per single item (`B=1`)."""
    arch = str(spec["architecture"])
    cfg = spec["config"]
    if arch == "specialist_mlp":
        return int(cfg["in_dim"]), int(cfg["out_dim"])
    if arch == "multi_head_mlp":
        base_in = int(cfg["in_dim"])
        out_d = int(cfg["out_dim"])
        return (base_in + out_d if bool(cfg.get("pre_mask_input", False)) else base_in), out_d
    return int(cfg["num_entities"]) * int(cfg["in_dim"]), int(cfg["out_dim"])


def flatten_spec_weights(spec: Mapping[str, Any]) -> tuple[list[float], list[dict[str, Any]]]:
    """Pack all model tensors in canonical ABI order into a contiguous float64 vector + offset manifest."""
    errs = validate_kernel_spec(spec)
    if errs:
        raise ValueError("Invalid kernel spec: " + "; ".join(errs))

    flat_weights: list[float] = []
    manifest: list[dict[str, Any]] = []
    tensors = spec["tensors"]
    for name, shape in _expected_tensor_shapes(spec):
        raw_t = tensors[name]
        if isinstance(raw_t, SafetensorEntry):
            vals = [float(v) for v in raw_t.values]
        else:
            vals, _ = _flatten_numeric_nested(raw_t, name)
        offset = len(flat_weights)
        flat_weights.extend(vals)
        manifest.append(
            {
                "name": name,
                "offset": offset,
                "length": len(vals),
                "shape": list(shape),
            }
        )
    return flat_weights, manifest


# ---------------------------------------------------------------------------
# Pure-Python Op-by-Op Reference Implementation (float64)
# ---------------------------------------------------------------------------


def _apply_activation_scalar(x: float, kind: str) -> float:
    if kind == "relu":
        return x if x > 0.0 else 0.0
    if kind == "tanh":
        return math.tanh(x)
    if kind == "silu":
        return x / (1.0 + math.exp(-x))
    if kind == "gelu_tanh":
        inner = _GELU_SQRT_2_OVER_PI * (x + _GELU_CUBIC_COEFF * x * x * x)
        return 0.5 * x * (1.0 + math.tanh(inner))
    raise ValueError(f"unknown activation {kind!r}")


def _layernorm_1d(vec: Sequence[float], gamma: Sequence[float], beta: Sequence[float]) -> list[float]:
    d = len(vec)
    mean = sum(vec) / float(d)
    var = sum((x - mean) * (x - mean) for x in vec) / float(d)
    inv_std = 1.0 / math.sqrt(var + _LAYERNORM_EPS)
    return [((vec[i] - mean) * inv_std) * gamma[i] + beta[i] for i in range(d)]


def _linear_1d(vec: Sequence[float], weight: Sequence[float], bias: Sequence[float], d_out: int, d_in: int) -> list[float]:
    out = [0.0] * d_out
    for o in range(d_out):
        base = o * d_in
        acc = 0.0
        for k in range(d_in):
            acc += vec[k] * weight[base + k]
        out[o] = acc + bias[o]
    return out


def _normalize_batch_input(
    batch_inputs: Sequence[Any],
    input_stride: int,
    batch_size: int | None = None,
) -> tuple[list[float], int]:
    if batch_size is not None:
        if not _is_exact_int(batch_size):
            raise TypeError(f"batch_size B must be an exact int (got {type(batch_size).__name__})")
        if batch_size <= 0 or batch_size > MAX_SAFE_BATCH_SIZE:
            raise ValueError(f"batch_size B={batch_size} outside allowed bounds [1, {MAX_SAFE_BATCH_SIZE}]")

    if isinstance(batch_inputs, (str, bytes, bytearray)) or not isinstance(batch_inputs, Sequence):
        raise TypeError("batch_inputs must be a sequence")
    if len(batch_inputs) == 0:
        raise ValueError("batch_inputs cannot be empty")

    if isinstance(batch_inputs[0], Sequence) and not isinstance(batch_inputs[0], (str, bytes, bytearray)):
        inferred_b = len(batch_inputs)
        if batch_size is not None and batch_size != inferred_b:
            raise ValueError(f"batch_size={batch_size} != outer sequence length {inferred_b}")
        b = inferred_b
        if b <= 0 or b > MAX_SAFE_BATCH_SIZE:
            raise ValueError(f"batch_size B={b} outside allowed bounds [1, {MAX_SAFE_BATCH_SIZE}]")
        flat: list[float] = []
        for idx, item in enumerate(batch_inputs):
            vals, _ = _flatten_numeric_nested(item, f"batch_inputs[{idx}]")
            if len(vals) != input_stride:
                raise ValueError(f"batch_inputs[{idx}] has {len(vals)} floats, expected input_stride={input_stride}")
            flat.extend(vals)
        return flat, b

    flat = [_require_finite_float(v, f"batch_inputs[{i}]") for i, v in enumerate(batch_inputs)]
    if batch_size is None:
        if len(flat) % input_stride != 0:
            raise ValueError(f"flat input length {len(flat)} not divisible by input_stride={input_stride}")
        b = len(flat) // input_stride
    else:
        b = batch_size
        if len(flat) != b * input_stride:
            raise ValueError(f"flat input length {len(flat)} != B * input_stride ({b * input_stride})")
    if b <= 0 or b > MAX_SAFE_BATCH_SIZE:
        raise ValueError(f"batch_size B={b} outside allowed bounds [1, {MAX_SAFE_BATCH_SIZE}]")
    return flat, b


def reference_forward_batch(
    spec: Mapping[str, Any],
    batch_inputs: Sequence[Any],
    batch_size: int | None = None,
) -> list[list[float]]:
    """Pure-Python op-by-op float64 reference forward pass for parity & fallback execution."""
    flat_weights, manifest = flatten_spec_weights(spec)
    offsets = {entry["name"]: (entry["offset"], entry["length"]) for entry in manifest}

    def w_slice(name: str) -> list[float]:
        off, ln = offsets[name]
        return flat_weights[off : off + ln]

    in_stride, _ = kernel_io_strides(spec)
    flat_in, b_count = _normalize_batch_input(batch_inputs, in_stride, batch_size)
    arch = str(spec["architecture"])
    cfg = spec["config"]
    act = str(cfg.get("activation", "gelu_tanh"))

    results: list[list[float]] = []
    if arch in ("specialist_mlp", "multi_head_mlp"):
        base_in = int(cfg["in_dim"])
        out_dim = int(cfg["out_dim"])
        dims = [base_in, *[int(h) for h in cfg["hidden_dims"]], out_dim]
        use_ln = bool(cfg.get("layer_norm", True))
        num_layers = len(dims) - 1
        layer_params = []
        for i in range(num_layers):
            w = w_slice(f"layers.{i}.weight")
            b_vec = w_slice(f"layers.{i}.bias")
            g = w_slice(f"layers.{i}.ln_gamma") if (use_ln and i < num_layers - 1) else None
            bt = w_slice(f"layers.{i}.ln_beta") if (use_ln and i < num_layers - 1) else None
            layer_params.append((dims[i], dims[i + 1], w, b_vec, g, bt))

        head_dims = [int(h) for h in cfg["head_dims"]] if arch == "multi_head_mlp" else None
        log_scales = w_slice("head_log_scales") if arch == "multi_head_mlp" else None
        has_mask = bool(cfg.get("pre_mask_input", False)) if arch == "multi_head_mlp" else False

        for b_idx in range(b_count):
            sample = flat_in[b_idx * in_stride : (b_idx + 1) * in_stride]
            cur = sample[:base_in]
            for i, (d_in, d_out, w, b_vec, g, bt) in enumerate(layer_params):
                cur = _linear_1d(cur, w, b_vec, d_out, d_in)
                if i < num_layers - 1:
                    if g is not None and bt is not None:
                        cur = _layernorm_1d(cur, g, bt)
                    cur = [_apply_activation_scalar(x, act) for x in cur]
            if arch == "multi_head_mlp":
                assert head_dims is not None and log_scales is not None
                mask_vec = sample[base_in : base_in + out_dim] if has_mask else None
                probs_out = [0.0] * out_dim
                off = 0
                for h_idx, h_dim in enumerate(head_dims):
                    s_val = max(-6.0, min(6.0, log_scales[h_idx]))
                    inv_temp = math.exp(s_val)
                    z_slice = [0.0] * h_dim
                    max_z = -float("inf")
                    for j in range(h_dim):
                        m_off = max(-60.0, min(60.0, mask_vec[off + j])) if mask_vec is not None else 0.0
                        zv = max(-1.0e100, min(1.0e100, (cur[off + j] + m_off) * inv_temp))
                        z_slice[j] = zv
                        if zv > max_z:
                            max_z = zv
                    exps = [math.exp(zv - max_z) for zv in z_slice]
                    inv_sum = 1.0 / sum(exps)
                    for j in range(h_dim):
                        probs_out[off + j] = exps[j] * inv_sum
                    off += h_dim
                cur = probs_out
            results.append(cur)
        return results

    # Set-Attention Transformer
    n_ent = int(cfg["num_entities"])
    in_dim = int(cfg["in_dim"])
    d_model = int(cfg["d_model"])
    n_heads = int(cfg["num_heads"])
    head_dim = d_model // n_heads
    attn_scale = 1.0 / math.sqrt(float(head_dim))
    ffn_dim = int(cfg["ffn_dim"])
    num_layers = int(cfg["num_layers"])
    out_dim = int(cfg["out_dim"])
    pooling = str(cfg.get("pooling", "mean_max"))
    pool_dim = d_model * 2 if pooling == "mean_max" else d_model

    in_w = w_slice("in_proj.weight")
    in_b = w_slice("in_proj.bias")
    blocks = []
    for l_idx in range(num_layers):
        p = f"blocks.{l_idx}"
        blocks.append(
            {
                "ln1_g": w_slice(f"{p}.ln1_gamma"),
                "ln1_b": w_slice(f"{p}.ln1_beta"),
                "qkv_w": w_slice(f"{p}.qkv_weight"),
                "qkv_b": w_slice(f"{p}.qkv_bias"),
                "out_w": w_slice(f"{p}.out_weight"),
                "out_b": w_slice(f"{p}.out_bias"),
                "ln2_g": w_slice(f"{p}.ln2_gamma"),
                "ln2_b": w_slice(f"{p}.ln2_beta"),
                "ffn1_w": w_slice(f"{p}.ffn1_weight"),
                "ffn1_b": w_slice(f"{p}.ffn1_bias"),
                "ffn2_w": w_slice(f"{p}.ffn2_weight"),
                "ffn2_b": w_slice(f"{p}.ffn2_bias"),
            }
        )
    fin_g = w_slice("final_ln.gamma")
    fin_b = w_slice("final_ln.beta")
    head_w = w_slice("head.weight")
    head_b = w_slice("head.bias")

    for b_idx in range(b_count):
        sample = flat_in[b_idx * in_stride : (b_idx + 1) * in_stride]
        tokens = [
            _linear_1d(sample[e * in_dim : (e + 1) * in_dim], in_w, in_b, d_model, in_dim)
            for e in range(n_ent)
        ]
        for blk in blocks:
            norm1 = [_layernorm_1d(tok, blk["ln1_g"], blk["ln1_b"]) for tok in tokens]
            qkv = [_linear_1d(tok, blk["qkv_w"], blk["qkv_b"], 3 * d_model, d_model) for tok in norm1]
            attn_concat = [[0.0] * d_model for _ in range(n_ent)]
            for h in range(n_heads):
                h_off = h * head_dim
                for i in range(n_ent):
                    qi = qkv[i][h_off : h_off + head_dim]
                    scores = [0.0] * n_ent
                    max_s = -float("inf")
                    for j in range(n_ent):
                        kj = qkv[j][d_model + h_off : d_model + h_off + head_dim]
                        dot = 0.0
                        for d_k in range(head_dim):
                            dot += qi[d_k] * kj[d_k]
                        s_ij = dot * attn_scale
                        scores[j] = s_ij
                        if s_ij > max_s:
                            max_s = s_ij
                    exps = [math.exp(s - max_s) for s in scores]
                    denom = sum(exps)
                    probs = [ev / denom for ev in exps]
                    for d_k in range(head_dim):
                        acc = 0.0
                        for j in range(n_ent):
                            vj = qkv[j][2 * d_model + h_off + d_k]
                            acc += probs[j] * vj
                        attn_concat[i][h_off + d_k] = acc

            for i in range(n_ent):
                proj = _linear_1d(attn_concat[i], blk["out_w"], blk["out_b"], d_model, d_model)
                tokens[i] = [tokens[i][d] + proj[d] for d in range(d_model)]

            norm2 = [_layernorm_1d(tok, blk["ln2_g"], blk["ln2_b"]) for tok in tokens]
            for i in range(n_ent):
                h1 = _linear_1d(norm2[i], blk["ffn1_w"], blk["ffn1_b"], ffn_dim, d_model)
                h1_act = [_apply_activation_scalar(x, act) for x in h1]
                h2 = _linear_1d(h1_act, blk["ffn2_w"], blk["ffn2_b"], d_model, ffn_dim)
                tokens[i] = [tokens[i][d] + h2[d] for d in range(d_model)]

        final_toks = [_layernorm_1d(tok, fin_g, fin_b) for tok in tokens]
        mean_vec = [sum(final_toks[e][d] for e in range(n_ent)) / float(n_ent) for d in range(d_model)]
        if pooling == "mean_max":
            max_vec = [max(final_toks[e][d] for e in range(n_ent)) for d in range(d_model)]
            pooled = mean_vec + max_vec
        else:
            pooled = mean_vec
        results.append(_linear_1d(pooled, head_w, head_b, out_dim, pool_dim))

    return results


# ---------------------------------------------------------------------------
# C11 / Apple Accelerate / ARM64 NEON & Portable C99 Kernel Emitter
# ---------------------------------------------------------------------------


def resolve_kernel_backend(backend: str = "auto") -> str:
    if backend not in SUPPORTED_KERNEL_BACKENDS:
        raise ValueError(f"backend {backend!r} not in {SUPPORTED_KERNEL_BACKENDS}")
    if backend != "auto":
        return backend
    return "accelerate_c11" if sys.platform == "darwin" else "portable_c99"


def _activation_id(kind: str) -> int:
    return {"relu": 0, "tanh": 1, "gelu_tanh": 2, "silu": 3}[kind]


def emit_native_kernel_sources(
    spec: Mapping[str, Any],
    *,
    backend: str = "auto",
) -> dict[str, Any]:
    """Emit header (`.h`), 64-byte-aligned C kernel (`.c`), and hardened `ctypes` FFI wrapper (`.py`)."""
    flat_weights, manifest = flatten_spec_weights(spec)
    resolved_backend = resolve_kernel_backend(backend)
    prefix = str(spec.get("prefix", "specialist_kernel"))
    upper = prefix.upper()
    in_stride, out_stride = kernel_io_strides(spec)
    total_w = len(flat_weights)
    arch = str(spec["architecture"])
    cfg = spec["config"]
    act_id = _activation_id(str(cfg.get("activation", "gelu_tanh")))

    offsets_map = {m["name"]: m["offset"] for m in manifest}

    header_code = f"""#ifndef {upper}_KERNEL_H
#define {upper}_KERNEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define {upper}_CACHE_ALIGN 64
#define {upper}_MAX_SAFE_BATCH {MAX_SAFE_BATCH_SIZE}
#define {upper}_EXPECTED_WEIGHT_DOUBLES {total_w}LL
#define {upper}_INPUT_STRIDE {in_stride}
#define {upper}_OUTPUT_STRIDE {out_stride}

typedef struct {prefix}_context {prefix}_context_t;
typedef struct {prefix}_scratch {prefix}_scratch_t;

int64_t {prefix}_expected_weight_doubles(void);
int {prefix}_input_stride(void);
int {prefix}_output_stride(void);

{prefix}_context_t* {prefix}_init(const double* weights, int64_t num_doubles);
void {prefix}_free({prefix}_context_t* ctx);

{prefix}_scratch_t* {prefix}_alloc_scratch(int max_batch);
void {prefix}_free_scratch({prefix}_scratch_t* scratch);

uintptr_t {prefix}_weights_alignment_mod64(const {prefix}_context_t* ctx);
uintptr_t {prefix}_scratch_alignment_mod64(const {prefix}_scratch_t* scratch);

int {prefix}_forward_batch(
    const {prefix}_context_t* ctx,
    {prefix}_scratch_t* scratch,
    const double* input,
    double* output,
    int batch_size
);

#ifdef __cplusplus
}}
#endif

#endif /* {upper}_KERNEL_H */
"""

    use_accel = 1 if resolved_backend == "accelerate_c11" else 0

    if arch in ("specialist_mlp", "multi_head_mlp"):
        base_in = int(cfg["in_dim"])
        out_dim = int(cfg["out_dim"])
        dims = [base_in, *[int(h) for h in cfg["hidden_dims"]], out_dim]
        num_layers = len(dims) - 1
        use_ln = 1 if bool(cfg.get("layer_norm", True)) else 0
        is_mh = 1 if arch == "multi_head_mlp" else 0
        has_mask = 1 if (is_mh and bool(cfg.get("pre_mask_input", False))) else 0
        head_dims = [int(h) for h in cfg["head_dims"]] if is_mh else [out_dim]
        num_heads = len(head_dims)
        log_scale_off = offsets_map.get("head_log_scales", 0)
        max_dim = max(dims)
        # Per-sample scratch: ping buffer + pong buffer + temp vector + contiguous feat_in buffer
        per_batch_doubles = max_dim * 4
        w_offs = [offsets_map[f"layers.{i}.weight"] for i in range(num_layers)]
        b_offs = [offsets_map[f"layers.{i}.bias"] for i in range(num_layers)]
        g_offs = [offsets_map.get(f"layers.{i}.ln_gamma", 0) for i in range(num_layers)]
        bt_offs = [offsets_map.get(f"layers.{i}.ln_beta", 0) for i in range(num_layers)]

        arch_c_body = f"""
#define {upper}_NUM_LAYERS {num_layers}
#define {upper}_BASE_IN_DIM {base_in}
#define {upper}_OUT_DIM {out_dim}
#define {upper}_USE_LN {use_ln}
#define {upper}_IS_MULTI_HEAD {is_mh}
#define {upper}_HAS_PRE_MASK {has_mask}
#define {upper}_NUM_HEADS {num_heads}
#define {upper}_LOG_SCALE_OFF {log_scale_off}ULL
#define {upper}_ACT_ID {act_id}
#define {upper}_MAX_DIM {max_dim}
#define {upper}_SCRATCH_DOUBLES_PER_SAMPLE {per_batch_doubles}

static const int {prefix}_DIMS[{num_layers + 1}] = {{ {", ".join(str(d) for d in dims)} }};
static const int {prefix}_HEAD_DIMS[{num_heads}] = {{ {", ".join(str(h) for h in head_dims)} }};
static const size_t {prefix}_W_OFF[{num_layers}] = {{ {", ".join(f"{o}ULL" for o in w_offs)} }};
static const size_t {prefix}_B_OFF[{num_layers}] = {{ {", ".join(f"{o}ULL" for o in b_offs)} }};
static const size_t {prefix}_G_OFF[{num_layers}] = {{ {", ".join(f"{o}ULL" for o in g_offs)} }};
static const size_t {prefix}_BT_OFF[{num_layers}] = {{ {", ".join(f"{o}ULL" for o in bt_offs)} }};

static void {prefix}_run_core(
    const double* SW_RESTRICT w_arena,
    double* SW_RESTRICT scratch_buf,
    const double* SW_RESTRICT input,
    double* SW_RESTRICT output,
    int B
) {{
    const size_t stride_max = (size_t)B * (size_t){upper}_MAX_DIM;
    double* buf_a   = scratch_buf;
    double* buf_b   = scratch_buf + stride_max;
    double* vtmp    = scratch_buf + (2ULL * stride_max);
    double* feat_in = scratch_buf + (3ULL * stride_max);

    const double* cur_in = input;
    if ({upper}_HAS_PRE_MASK) {{
        for (int b = 0; b < B; ++b) {{
            memcpy(
                feat_in + ((size_t)b * (size_t){upper}_BASE_IN_DIM),
                input + ((size_t)b * (size_t){upper}_INPUT_STRIDE),
                (size_t){upper}_BASE_IN_DIM * sizeof(double)
            );
        }}
        cur_in = feat_in;
    }}

    for (int l = 0; l < {upper}_NUM_LAYERS; ++l) {{
        const int d_in = {prefix}_DIMS[l];
        const int d_out = {prefix}_DIMS[l + 1];
        const int is_last = (l == ({upper}_NUM_LAYERS - 1));
        double* cur_out = is_last ? output : ((l % 2 == 0) ? buf_a : buf_b);

        const double* W = w_arena + {prefix}_W_OFF[l];
        const double* bias = w_arena + {prefix}_B_OFF[l];
        sw_linear_batch(cur_in, W, bias, cur_out, B, d_in, d_out);

        if (!is_last) {{
            if ({upper}_USE_LN) {{
                const double* gamma = w_arena + {prefix}_G_OFF[l];
                const double* beta  = w_arena + {prefix}_BT_OFF[l];
                for (int b = 0; b < B; ++b) {{
                    sw_layernorm_inplace(cur_out + ((size_t)b * (size_t)d_out), gamma, beta, d_out);
                }}
            }}
            sw_activate_inplace(cur_out, vtmp, (size_t)B * (size_t)d_out, {upper}_ACT_ID);
            cur_in = cur_out;
        }}
    }}

    if ({upper}_IS_MULTI_HEAD) {{
        const double* log_scales = w_arena + {upper}_LOG_SCALE_OFF;
        for (int b = 0; b < B; ++b) {{
            double* out_b = output + ((size_t)b * (size_t){upper}_OUT_DIM);
            const double* mask_b = {upper}_HAS_PRE_MASK
                ? (input + ((size_t)b * (size_t){upper}_INPUT_STRIDE) + {upper}_BASE_IN_DIM)
                : NULL;
            int off = 0;
            for (int h = 0; h < {upper}_NUM_HEADS; ++h) {{
                const int hd = {prefix}_HEAD_DIMS[h];
                double s_val = log_scales[h];
                if (s_val < -6.0) s_val = -6.0;
                if (s_val > 6.0) s_val = 6.0;
                const double inv_temp = exp(s_val);
                double max_z = -HUGE_VAL;
                for (int j = 0; j < hd; ++j) {{
                    double m_off = 0.0;
                    if (mask_b != NULL) {{
                        m_off = mask_b[off + j];
                        if (m_off < -60.0) m_off = -60.0;
                        if (m_off > 60.0) m_off = 60.0;
                    }}
                    double zv = (out_b[off + j] + m_off) * inv_temp;
                    if (zv < -1.0e100) zv = -1.0e100;
                    if (zv > 1.0e100) zv = 1.0e100;
                    out_b[off + j] = zv;
                    if (zv > max_z) {{
                        max_z = zv;
                    }}
                }}
                sw_softmax_row_inplace(out_b + off, vtmp, hd, max_z);
                off += hd;
            }}
        }}
    }}
}}
"""
    else:
        n_ent = int(cfg["num_entities"])
        in_dim = int(cfg["in_dim"])
        d_model = int(cfg["d_model"])
        n_heads = int(cfg["num_heads"])
        head_dim = d_model // n_heads
        ffn_dim = int(cfg["ffn_dim"])
        num_layers = int(cfg["num_layers"])
        out_dim = int(cfg["out_dim"])
        pooling = str(cfg.get("pooling", "mean_max"))
        use_mean_max = 1 if pooling == "mean_max" else 0
        pool_dim = d_model * 2 if use_mean_max else d_model
        attn_scale = 1.0 / math.sqrt(float(head_dim))

        # Per-sample scratch allocation for Set-Attention Transformer:
        # tokens [N*D], norm [N*D], qkv [N*3*D], attn_cat [N*D], proj [N*D],
        # ffn_h [N*F], vtmp [max(N*F, N*N)], scores [N*N], pooled [pool_dim]
        vtmp_len = max(n_ent * ffn_dim, n_ent * n_ent, 3 * n_ent * d_model)
        per_batch_doubles = (
            (n_ent * d_model)       # tokens
            + (n_ent * d_model)     # norm
            + (n_ent * 3 * d_model) # qkv
            + (n_ent * d_model)     # attn_cat
            + (n_ent * d_model)     # proj
            + (n_ent * ffn_dim)     # ffn_h
            + vtmp_len              # vtmp
            + (n_ent * n_ent)       # scores
            + pool_dim              # pooled
        )

        def blk_arr(suffix: str) -> str:
            return ", ".join(f"{offsets_map[f'blocks.{i}.{suffix}']}ULL" for i in range(num_layers))

        arch_c_body = f"""
#define {upper}_NUM_ENTITIES {n_ent}
#define {upper}_IN_DIM {in_dim}
#define {upper}_D_MODEL {d_model}
#define {upper}_NUM_HEADS {n_heads}
#define {upper}_HEAD_DIM {head_dim}
#define {upper}_FFN_DIM {ffn_dim}
#define {upper}_NUM_LAYERS {num_layers}
#define {upper}_OUT_DIM {out_dim}
#define {upper}_POOL_DIM {pool_dim}
#define {upper}_USE_MEAN_MAX {use_mean_max}
#define {upper}_ACT_ID {act_id}
#define {upper}_VTMP_LEN {vtmp_len}
#define {upper}_SCRATCH_DOUBLES_PER_SAMPLE {per_batch_doubles}

static const double {prefix}_ATTN_SCALE = {attn_scale:.17g};
static const size_t {prefix}_IN_W_OFF = {offsets_map['in_proj.weight']}ULL;
static const size_t {prefix}_IN_B_OFF = {offsets_map['in_proj.bias']}ULL;
static const size_t {prefix}_LN1_G_OFF[{num_layers}] = {{ {blk_arr('ln1_gamma')} }};
static const size_t {prefix}_LN1_B_OFF[{num_layers}] = {{ {blk_arr('ln1_beta')} }};
static const size_t {prefix}_QKV_W_OFF[{num_layers}] = {{ {blk_arr('qkv_weight')} }};
static const size_t {prefix}_QKV_B_OFF[{num_layers}] = {{ {blk_arr('qkv_bias')} }};
static const size_t {prefix}_OUT_W_OFF[{num_layers}] = {{ {blk_arr('out_weight')} }};
static const size_t {prefix}_OUT_B_OFF[{num_layers}] = {{ {blk_arr('out_bias')} }};
static const size_t {prefix}_LN2_G_OFF[{num_layers}] = {{ {blk_arr('ln2_gamma')} }};
static const size_t {prefix}_LN2_B_OFF[{num_layers}] = {{ {blk_arr('ln2_beta')} }};
static const size_t {prefix}_FFN1_W_OFF[{num_layers}] = {{ {blk_arr('ffn1_weight')} }};
static const size_t {prefix}_FFN1_B_OFF[{num_layers}] = {{ {blk_arr('ffn1_bias')} }};
static const size_t {prefix}_FFN2_W_OFF[{num_layers}] = {{ {blk_arr('ffn2_weight')} }};
static const size_t {prefix}_FFN2_B_OFF[{num_layers}] = {{ {blk_arr('ffn2_bias')} }};
static const size_t {prefix}_FIN_G_OFF = {offsets_map['final_ln.gamma']}ULL;
static const size_t {prefix}_FIN_B_OFF = {offsets_map['final_ln.beta']}ULL;
static const size_t {prefix}_HEAD_W_OFF = {offsets_map['head.weight']}ULL;
static const size_t {prefix}_HEAD_B_OFF = {offsets_map['head.bias']}ULL;

static inline void sw_pool_accum(double* SW_RESTRICT pool_b, const double* SW_RESTRICT tok_i, int D, int use_mean_max) {{
    int d = 0;
#if SW_HAS_ARM64_NEON
    for (; d + 2 <= D; d += 2) {{
        float64x2_t vsum = vld1q_f64(pool_b + d);
        float64x2_t vtok = vld1q_f64(tok_i + d);
        vst1q_f64(pool_b + d, vaddq_f64(vsum, vtok));
        if (use_mean_max) {{
            float64x2_t vmax = vld1q_f64(pool_b + D + d);
            vst1q_f64(pool_b + D + d, vmaxq_f64(vmax, vtok));
        }}
    }}
#endif
    for (; d < D; ++d) {{
        pool_b[d] += tok_i[d];
        if (use_mean_max && tok_i[d] > pool_b[D + d]) {{
            pool_b[D + d] = tok_i[d];
        }}
    }}
}}

static void {prefix}_run_core(
    const double* SW_RESTRICT w_arena,
    double* SW_RESTRICT scratch_buf,
    const double* SW_RESTRICT input,
    double* SW_RESTRICT output,
    int B
) {{
    const int N = {upper}_NUM_ENTITIES;
    const int D = {upper}_D_MODEL;
    const int H = {upper}_NUM_HEADS;
    const int Dh = {upper}_HEAD_DIM;
    const int F = {upper}_FFN_DIM;
    const int BN = B * N;

    double* tokens   = scratch_buf;
    double* norm_buf = tokens   + ((size_t)BN * (size_t)D);
    double* qkv_buf  = norm_buf + ((size_t)BN * (size_t)D);
    double* attn_cat = qkv_buf  + ((size_t)BN * (size_t)(3 * D));
    double* proj_buf = attn_cat + ((size_t)BN * (size_t)D);
    double* ffn_buf  = proj_buf + ((size_t)BN * (size_t)D);
    double* vtmp     = ffn_buf  + ((size_t)BN * (size_t)F);
    double* scores   = vtmp     + ((size_t)B  * (size_t){upper}_VTMP_LEN);
    double* pooled   = scores   + ((size_t)B  * (size_t)(N * N));

    /* 1. Batched entity input projection across all B * N tokens at once */
    sw_linear_batch(
        input,
        w_arena + {prefix}_IN_W_OFF,
        w_arena + {prefix}_IN_B_OFF,
        tokens,
        BN,
        {upper}_IN_DIM,
        D
    );

    for (int l = 0; l < {upper}_NUM_LAYERS; ++l) {{
        const double* ln1_g = w_arena + {prefix}_LN1_G_OFF[l];
        const double* ln1_b = w_arena + {prefix}_LN1_B_OFF[l];
        for (int t = 0; t < BN; ++t) {{
            const double* src_tok = tokens + ((size_t)t * (size_t)D);
            double* dst_tok = norm_buf + ((size_t)t * (size_t)D);
            memcpy(dst_tok, src_tok, (size_t)D * sizeof(double));
            sw_layernorm_inplace(dst_tok, ln1_g, ln1_b, D);
        }}

        /* Batched QKV projection [B*N, D] -> [B*N, 3*D] */
        sw_linear_batch(
            norm_buf,
            w_arena + {prefix}_QKV_W_OFF[l],
            w_arena + {prefix}_QKV_B_OFF[l],
            qkv_buf,
            BN,
            D,
            3 * D
        );

        /* Multi-head scaled dot-product entity attention per sample */
        for (int b = 0; b < B; ++b) {{
            const double* qkv_b = qkv_buf + ((size_t)b * (size_t)N * (size_t)(3 * D));
            double* cat_b = attn_cat + ((size_t)b * (size_t)N * (size_t)D);
            for (int h = 0; h < H; ++h) {{
                const int h_off = h * Dh;
                for (int i = 0; i < N; ++i) {{
                    const double* qi = qkv_b + ((size_t)i * (size_t)(3 * D)) + h_off;
                    double* s_row = scores + ((size_t)i * (size_t)N);
                    double max_s = -1.0e308;
                    for (int j = 0; j < N; ++j) {{
                        const double* kj = qkv_b + ((size_t)j * (size_t)(3 * D)) + D + h_off;
                        double dot = 0.0;
                        for (int k = 0; k < Dh; ++k) {{
                            dot += qi[k] * kj[k];
                        }}
                        const double sv = dot * {prefix}_ATTN_SCALE;
                        s_row[j] = sv;
                        if (sv > max_s) {{
                            max_s = sv;
                        }}
                    }}
                    sw_softmax_row_inplace(s_row, vtmp, N, max_s);

                    double* out_ih = cat_b + ((size_t)i * (size_t)D) + h_off;
                    for (int k = 0; k < Dh; ++k) {{
                        out_ih[k] = 0.0;
                    }}
                    for (int j = 0; j < N; ++j) {{
                        const double p_ij = s_row[j];
                        const double* vj = qkv_b + ((size_t)j * (size_t)(3 * D)) + (2 * D) + h_off;
                        for (int k = 0; k < Dh; ++k) {{
                            out_ih[k] += p_ij * vj[k];
                        }}
                    }}
                }}
            }}
        }}

        /* Batched attention output projection + residual */
        sw_linear_batch(
            attn_cat,
            w_arena + {prefix}_OUT_W_OFF[l],
            w_arena + {prefix}_OUT_B_OFF[l],
            proj_buf,
            BN,
            D,
            D
        );
        sw_vec_add_inplace(tokens, proj_buf, (size_t)BN * (size_t)D);

        /* Pre-LN2 + batched FFN */
        const double* ln2_g = w_arena + {prefix}_LN2_G_OFF[l];
        const double* ln2_b = w_arena + {prefix}_LN2_B_OFF[l];
        for (int t = 0; t < BN; ++t) {{
            const double* src_tok = tokens + ((size_t)t * (size_t)D);
            double* dst_tok = norm_buf + ((size_t)t * (size_t)D);
            memcpy(dst_tok, src_tok, (size_t)D * sizeof(double));
            sw_layernorm_inplace(dst_tok, ln2_g, ln2_b, D);
        }}

        sw_linear_batch(
            norm_buf,
            w_arena + {prefix}_FFN1_W_OFF[l],
            w_arena + {prefix}_FFN1_B_OFF[l],
            ffn_buf,
            BN,
            D,
            F
        );
        sw_activate_inplace(ffn_buf, vtmp, (size_t)BN * (size_t)F, {upper}_ACT_ID);

        sw_linear_batch(
            ffn_buf,
            w_arena + {prefix}_FFN2_W_OFF[l],
            w_arena + {prefix}_FFN2_B_OFF[l],
            proj_buf,
            BN,
            F,
            D
        );
        sw_vec_add_inplace(tokens, proj_buf, (size_t)BN * (size_t)D);
    }}

    /* Final LayerNorm + permutation-invariant pooling + readout head */
    const double* fin_g = w_arena + {prefix}_FIN_G_OFF;
    const double* fin_b = w_arena + {prefix}_FIN_B_OFF;
    for (int t = 0; t < BN; ++t) {{
        sw_layernorm_inplace(tokens + ((size_t)t * (size_t)D), fin_g, fin_b, D);
    }}

    const double inv_n = 1.0 / (double)N;
    for (int b = 0; b < B; ++b) {{
        const double* sample_toks = tokens + ((size_t)b * (size_t)N * (size_t)D);
        double* pool_b = pooled + ((size_t)b * (size_t){upper}_POOL_DIM);
        for (int d = 0; d < D; ++d) {{
            pool_b[d] = sample_toks[d];
            if ({upper}_USE_MEAN_MAX) {{
                pool_b[D + d] = sample_toks[d];
            }}
        }}
        for (int i = 1; i < N; ++i) {{
            const double* tok_i = sample_toks + ((size_t)i * (size_t)D);
            sw_pool_accum(pool_b, tok_i, D, {upper}_USE_MEAN_MAX);
        }}
        for (int d = 0; d < D; ++d) {{
            pool_b[d] *= inv_n;
        }}
    }}

    sw_linear_batch(
        pooled,
        w_arena + {prefix}_HEAD_W_OFF,
        w_arena + {prefix}_HEAD_B_OFF,
        output,
        B,
        {upper}_POOL_DIM,
        {upper}_OUT_DIM
    );
}}
"""

    c_code = f"""#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200112L
#endif

#include "{prefix}_kernel.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define SW_USE_ACCELERATE {use_accel}
#if SW_USE_ACCELERATE
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#define SW_HAS_ARM64_NEON 1
#else
#define SW_HAS_ARM64_NEON 0
#endif
#else
#define SW_HAS_ARM64_NEON 0
#endif

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 199901L)
#define SW_RESTRICT restrict
#else
#define SW_RESTRICT
#endif

struct {prefix}_context {{
    double* weights;
    int64_t num_doubles;
}};

struct {prefix}_scratch {{
    double* data;
    size_t num_doubles;
    int max_batch;
}};

static void* sw_aligned_alloc_64(size_t num_bytes) {{
    const size_t align = 64ULL;
    size_t padded = num_bytes;
    if (padded == 0ULL) {{
        padded = align;
    }}
    const size_t rem = padded % align;
    if (rem != 0ULL) {{
        if (padded > (SIZE_MAX - (align - rem))) {{
            return NULL;
        }}
        padded += (align - rem);
    }}
    void* ptr = NULL;
    if (posix_memalign(&ptr, align, padded) != 0 || ptr == NULL) {{
        return NULL;
    }}
    memset(ptr, 0, padded);
    return ptr;
}}

static inline void sw_vec_add_inplace(double* SW_RESTRICT dst, const double* SW_RESTRICT src, size_t n) {{
    size_t i = 0;
#if SW_HAS_ARM64_NEON
    for (; i + 2 <= n; i += 2) {{
        float64x2_t va = vld1q_f64(dst + i);
        float64x2_t vb = vld1q_f64(src + i);
        vst1q_f64(dst + i, vaddq_f64(va, vb));
    }}
#endif
    for (; i < n; ++i) {{
        dst[i] += src[i];
    }}
}}

static inline void sw_layernorm_inplace(
    double* SW_RESTRICT x,
    const double* SW_RESTRICT gamma,
    const double* SW_RESTRICT beta,
    int D
) {{
    double sum = 0.0;
    for (int i = 0; i < D; ++i) {{
        sum += x[i];
    }}
    const double mean = sum / (double)D;
    double var_sum = 0.0;
    for (int i = 0; i < D; ++i) {{
        const double diff = x[i] - mean;
        var_sum += diff * diff;
    }}
    const double inv_std = 1.0 / sqrt((var_sum / (double)D) + 1.0e-5);

    int i = 0;
#if SW_HAS_ARM64_NEON
    const float64x2_t vmean = vdupq_n_f64(mean);
    const float64x2_t vinv  = vdupq_n_f64(inv_std);
    for (; i + 2 <= D; i += 2) {{
        float64x2_t vx = vld1q_f64(x + i);
        float64x2_t vg = vld1q_f64(gamma + i);
        float64x2_t vb = vld1q_f64(beta + i);
        float64x2_t vnorm = vmulq_f64(vsubq_f64(vx, vmean), vinv);
        vst1q_f64(x + i, vfmaq_f64(vb, vnorm, vg));
    }}
#endif
    for (; i < D; ++i) {{
        x[i] = ((x[i] - mean) * inv_std) * gamma[i] + beta[i];
    }}
}}

static inline void sw_linear_batch(
    const double* SW_RESTRICT X,
    const double* SW_RESTRICT W,
    const double* SW_RESTRICT bias,
    double* SW_RESTRICT Y,
    int M,
    int K,
    int N_out
) {{
#if SW_USE_ACCELERATE
    cblas_dgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasTrans,
        M,
        N_out,
        K,
        1.0,
        X,
        K,
        W,
        K,
        0.0,
        Y,
        N_out
    );
    for (int m = 0; m < M; ++m) {{
        sw_vec_add_inplace(Y + ((size_t)m * (size_t)N_out), bias, (size_t)N_out);
    }}
#else
    for (int m = 0; m < M; ++m) {{
        const double* xm = X + ((size_t)m * (size_t)K);
        double* ym = Y + ((size_t)m * (size_t)N_out);
        for (int o = 0; o < N_out; ++o) {{
            const double* wo = W + ((size_t)o * (size_t)K);
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {{
                acc += xm[k] * wo[k];
            }}
            ym[o] = acc;
        }}
        sw_vec_add_inplace(ym, bias, (size_t)N_out);
    }}
#endif
}}

static inline void sw_activate_inplace(double* SW_RESTRICT x, double* SW_RESTRICT tmp, size_t n, int act_id) {{
    (void)tmp;
    if (act_id == 0) {{ /* relu */
        for (size_t i = 0; i < n; ++i) {{
            if (x[i] < 0.0) {{
                x[i] = 0.0;
            }}
        }}
        return;
    }}
    if (act_id == 1) {{ /* tanh */
#if SW_USE_ACCELERATE
        size_t off = 0;
        while (off < n) {{
            size_t chunk = (n - off > 16384ULL) ? 16384ULL : (n - off);
            int ic = (int)chunk;
            vvtanh(x + off, x + off, &ic);
            off += chunk;
        }}
#else
        for (size_t i = 0; i < n; ++i) {{
            x[i] = tanh(x[i]);
        }}
#endif
        return;
    }}
    if (act_id == 2) {{ /* gelu_tanh */
        const double c0 = 0.7978845608028654;
        const double c3 = 0.044715;
#if SW_USE_ACCELERATE
        size_t off = 0;
        while (off < n) {{
            size_t chunk = (n - off > 16384ULL) ? 16384ULL : (n - off);
            for (size_t i = 0; i < chunk; ++i) {{
                const double v = x[off + i];
                tmp[i] = c0 * (v + c3 * v * v * v);
            }}
            int ic = (int)chunk;
            vvtanh(tmp, tmp, &ic);
            for (size_t i = 0; i < chunk; ++i) {{
                x[off + i] = 0.5 * x[off + i] * (1.0 + tmp[i]);
            }}
            off += chunk;
        }}
#else
        for (size_t i = 0; i < n; ++i) {{
            const double v = x[i];
            const double inner = c0 * (v + c3 * v * v * v);
            x[i] = 0.5 * v * (1.0 + tanh(inner));
        }}
#endif
        return;
    }}
    /* act_id == 3: silu */
#if SW_USE_ACCELERATE
    size_t off = 0;
    while (off < n) {{
        size_t chunk = (n - off > 16384ULL) ? 16384ULL : (n - off);
        for (size_t i = 0; i < chunk; ++i) {{
            tmp[i] = -x[off + i];
        }}
        int ic = (int)chunk;
        vvexp(tmp, tmp, &ic);
        for (size_t i = 0; i < chunk; ++i) {{
            x[off + i] = x[off + i] / (1.0 + tmp[i]);
        }}
        off += chunk;
    }}
#else
    for (size_t i = 0; i < n; ++i) {{
        x[i] = x[i] / (1.0 + exp(-x[i]));
    }}
#endif
}}

static inline void sw_softmax_row_inplace(double* SW_RESTRICT row, double* SW_RESTRICT tmp, int N, double max_s) {{
    for (int j = 0; j < N; ++j) {{
        tmp[j] = row[j] - max_s;
    }}
#if SW_USE_ACCELERATE
    int cnt = N;
    vvexp(row, tmp, &cnt);
#else
    for (int j = 0; j < N; ++j) {{
        row[j] = exp(tmp[j]);
    }}
#endif
    double sum = 0.0;
    for (int j = 0; j < N; ++j) {{
        sum += row[j];
    }}
    const double inv_sum = 1.0 / sum;
    for (int j = 0; j < N; ++j) {{
        row[j] *= inv_sum;
    }}
}}

{arch_c_body}

int64_t {prefix}_expected_weight_doubles(void) {{
    return (int64_t){upper}_EXPECTED_WEIGHT_DOUBLES;
}}

int {prefix}_input_stride(void) {{
    return {upper}_INPUT_STRIDE;
}}

int {prefix}_output_stride(void) {{
    return {upper}_OUTPUT_STRIDE;
}}

{prefix}_context_t* {prefix}_init(const double* weights, int64_t num_doubles) {{
    if (weights == NULL || num_doubles != (int64_t){upper}_EXPECTED_WEIGHT_DOUBLES) {{
        return NULL;
    }}
    for (int64_t i = 0; i < num_doubles; ++i) {{
        if (!isfinite(weights[i])) {{
            return NULL;
        }}
    }}
    {prefix}_context_t* ctx = ({prefix}_context_t*)malloc(sizeof({prefix}_context_t));
    if (ctx == NULL) {{
        return NULL;
    }}
    const size_t nbytes = (size_t)num_doubles * sizeof(double);
    ctx->weights = (double*)sw_aligned_alloc_64(nbytes);
    if (ctx->weights == NULL) {{
        free(ctx);
        return NULL;
    }}
    memcpy(ctx->weights, weights, nbytes);
    ctx->num_doubles = num_doubles;
    return ctx;
}}

void {prefix}_free({prefix}_context_t* ctx) {{
    if (ctx != NULL) {{
        free(ctx->weights);
        ctx->weights = NULL;
        ctx->num_doubles = 0;
        free(ctx);
    }}
}}

{prefix}_scratch_t* {prefix}_alloc_scratch(int max_batch) {{
    if (max_batch <= 0 || max_batch > {upper}_MAX_SAFE_BATCH) {{
        return NULL;
    }}
    const size_t per_sample = (size_t){upper}_SCRATCH_DOUBLES_PER_SAMPLE;
    if ((size_t)max_batch > (SIZE_MAX / (per_sample * sizeof(double)))) {{
        return NULL;
    }}
    const size_t total_doubles = (size_t)max_batch * per_sample;
    {prefix}_scratch_t* sc = ({prefix}_scratch_t*)malloc(sizeof({prefix}_scratch_t));
    if (sc == NULL) {{
        return NULL;
    }}
    sc->data = (double*)sw_aligned_alloc_64(total_doubles * sizeof(double));
    if (sc->data == NULL) {{
        free(sc);
        return NULL;
    }}
    sc->num_doubles = total_doubles;
    sc->max_batch = max_batch;
    return sc;
}}

void {prefix}_free_scratch({prefix}_scratch_t* scratch) {{
    if (scratch != NULL) {{
        free(scratch->data);
        scratch->data = NULL;
        scratch->num_doubles = 0;
        scratch->max_batch = 0;
        free(scratch);
    }}
}}

uintptr_t {prefix}_weights_alignment_mod64(const {prefix}_context_t* ctx) {{
    if (ctx == NULL || ctx->weights == NULL) {{
        return (uintptr_t)63U;
    }}
    return ((uintptr_t)ctx->weights) % 64ULL;
}}

uintptr_t {prefix}_scratch_alignment_mod64(const {prefix}_scratch_t* scratch) {{
    if (scratch == NULL || scratch->data == NULL) {{
        return (uintptr_t)63U;
    }}
    return ((uintptr_t)scratch->data) % 64ULL;
}}

int {prefix}_forward_batch(
    const {prefix}_context_t* ctx,
    {prefix}_scratch_t* scratch,
    const double* input,
    double* output,
    int batch_size
) {{
    if (ctx == NULL || ctx->weights == NULL) {{
        return -1;
    }}
    if (scratch == NULL || scratch->data == NULL) {{
        return -2;
    }}
    if (input == NULL || output == NULL) {{
        return -3;
    }}
    if (batch_size <= 0 || batch_size > scratch->max_batch || batch_size > {upper}_MAX_SAFE_BATCH) {{
        return -4;
    }}
    const size_t total_in = (size_t)batch_size * (size_t){upper}_INPUT_STRIDE;
    for (size_t i = 0; i < total_in; ++i) {{
        if (!isfinite(input[i])) {{
            return -5;
        }}
    }}
    {prefix}_run_core(ctx->weights, scratch->data, input, output, batch_size);
    return 0;
}}
"""

    wrapper_code = f'''"""Auto-generated hardened ctypes FFI wrapper for `{prefix}` native inference kernel."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import threading
from typing import Any, Callable, Mapping, Sequence

PREFIX = {prefix!r}
DISABLE_ENV_VAR = "{upper}_DISABLE_NATIVE"
EXPECTED_WEIGHT_DOUBLES = {total_w}
INPUT_STRIDE = {in_stride}
OUTPUT_STRIDE = {out_stride}
MAX_SAFE_BATCH_SIZE = {MAX_SAFE_BATCH_SIZE}
C_INT32_MAX = 2_147_483_647


def _validate_exact_batch_size(batch_size: Any) -> int:
    if type(batch_size) is not int:
        raise TypeError(
            f"batch_size B must be an exact int (bool/float rejected), got {{type(batch_size).__name__}}"
        )
    if batch_size <= 0:
        raise ValueError(f"batch_size B={{batch_size}} must be >= 1")
    if batch_size > C_INT32_MAX:
        raise ValueError(f"batch_size B={{batch_size}} exceeds 32-bit c_int limit ({{C_INT32_MAX}})")
    if batch_size > MAX_SAFE_BATCH_SIZE:
        raise ValueError(f"batch_size B={{batch_size}} exceeds MAX_SAFE_BATCH_SIZE={{MAX_SAFE_BATCH_SIZE}}")
    return batch_size


def _validate_finite_doubles(values: Sequence[Any], expected_len: int, label: str) -> list[float]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError(f"{{label}} must be a numeric sequence")
    if len(values) != expected_len:
        raise ValueError(f"{{label}} double-count mismatch: got {{len(values)}}, expected {{expected_len}}")
    out: list[float] = [0.0] * expected_len
    for idx, val in enumerate(values):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"{{label}}[{{idx}}] must be int/float (bool rejected), got {{type(val).__name__}}")
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"{{label}}[{{idx}}] contains non-finite float {{val!r}}")
        out[idx] = fv
    return out


class NativeKernelRunner:
    """Thread-safe ctypes FFI runner with 64-byte thread-local scratch arenas and pure-Python fallback."""

    def __init__(
        self,
        shared_lib_path: Path | str,
        flat_weights: Sequence[float],
        *,
        python_fallback_fn: Callable[[list[float], int], list[list[float]]] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._closed = True
        self._lock = threading.Lock()
        self._tls = threading.local()
        self._allocated_scratches: list[ctypes.c_void_p] = []
        self._lib: Any = None
        self._ctx = ctypes.c_void_p(None)
        self._python_fallback_fn = python_fallback_fn
        self._weights = _validate_finite_doubles(flat_weights, EXPECTED_WEIGHT_DOUBLES, "weights")

        active_env = os.environ if env is None else env
        disable_flag = str(active_env.get(DISABLE_ENV_VAR, "")).strip().lower()
        self.using_native = disable_flag not in {{"1", "true", "yes", "on"}}

        if not self.using_native:
            if self._python_fallback_fn is None:
                raise RuntimeError(f"{{DISABLE_ENV_VAR}}=1 set, but no python_fallback_fn was supplied")
            self._closed = False
            return

        lib = ctypes.CDLL(str(Path(shared_lib_path).resolve()))
        lib.{prefix}_expected_weight_doubles.argtypes = []
        lib.{prefix}_expected_weight_doubles.restype = ctypes.c_int64
        lib.{prefix}_input_stride.argtypes = []
        lib.{prefix}_input_stride.restype = ctypes.c_int
        lib.{prefix}_output_stride.argtypes = []
        lib.{prefix}_output_stride.restype = ctypes.c_int
        lib.{prefix}_init.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
        lib.{prefix}_init.restype = ctypes.c_void_p
        lib.{prefix}_free.argtypes = [ctypes.c_void_p]
        lib.{prefix}_free.restype = None
        lib.{prefix}_alloc_scratch.argtypes = [ctypes.c_int]
        lib.{prefix}_alloc_scratch.restype = ctypes.c_void_p
        lib.{prefix}_free_scratch.argtypes = [ctypes.c_void_p]
        lib.{prefix}_free_scratch.restype = None
        lib.{prefix}_weights_alignment_mod64.argtypes = [ctypes.c_void_p]
        lib.{prefix}_weights_alignment_mod64.restype = ctypes.c_size_t
        lib.{prefix}_scratch_alignment_mod64.argtypes = [ctypes.c_void_p]
        lib.{prefix}_scratch_alignment_mod64.restype = ctypes.c_size_t
        lib.{prefix}_forward_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
        ]
        lib.{prefix}_forward_batch.restype = ctypes.c_int

        abi_expected = int(lib.{prefix}_expected_weight_doubles())
        if abi_expected != EXPECTED_WEIGHT_DOUBLES or len(self._weights) != abi_expected:
            raise ValueError(
                f"ABI weight double-count mismatch: wrapper={{EXPECTED_WEIGHT_DOUBLES}}, "
                f"dylib={{abi_expected}}, given={{len(self._weights)}}"
            )
        if int(lib.{prefix}_input_stride()) != INPUT_STRIDE or int(lib.{prefix}_output_stride()) != OUTPUT_STRIDE:
            raise ValueError("ABI input/output stride mismatch")

        w_arr = (ctypes.c_double * EXPECTED_WEIGHT_DOUBLES)(*self._weights)
        ctx_ptr = lib.{prefix}_init(w_arr, ctypes.c_int64(EXPECTED_WEIGHT_DOUBLES))
        if not ctx_ptr:
            raise RuntimeError("{prefix}_init refused weight arena initialization")
        self._lib = lib
        self._ctx = ctypes.c_void_p(ctx_ptr)
        self._closed = False

    def _get_thread_scratch(self, batch_size: int) -> ctypes.c_void_p:
        cur_ptr = getattr(self._tls, "scratch_ptr", None)
        cur_cap = getattr(self._tls, "scratch_cap", 0)
        if cur_ptr is not None and cur_cap >= batch_size:
            return cur_ptr
        new_cap = max(batch_size, 16)
        raw_sc = self._lib.{prefix}_alloc_scratch(ctypes.c_int(new_cap))
        if not raw_sc:
            raise MemoryError(f"{prefix}_alloc_scratch failed for capacity {{new_cap}}")
        sc_void = ctypes.c_void_p(raw_sc)
        with self._lock:
            self._allocated_scratches.append(sc_void)
        self._tls.scratch_ptr = sc_void
        self._tls.scratch_cap = new_cap
        return sc_void

    def alignment_report(self) -> dict[str, int]:
        if not self.using_native:
            return {{"weights_mod64": 0, "scratch_mod64": 0}}
        sc = self._get_thread_scratch(1)
        return {{
            "weights_mod64": int(self._lib.{prefix}_weights_alignment_mod64(self._ctx)),
            "scratch_mod64": int(self._lib.{prefix}_scratch_alignment_mod64(sc)),
        }}

    def forward_batch(self, flat_or_nested_inputs: Sequence[Any], batch_size: Any) -> list[list[float]]:
        if self._closed:
            raise RuntimeError("NativeKernelRunner is closed")
        b = _validate_exact_batch_size(batch_size)
        if (
            isinstance(flat_or_nested_inputs, Sequence)
            and not isinstance(flat_or_nested_inputs, (str, bytes, bytearray))
            and len(flat_or_nested_inputs) > 0
            and isinstance(flat_or_nested_inputs[0], Sequence)
            and not isinstance(flat_or_nested_inputs[0], (str, bytes, bytearray))
        ):
            if len(flat_or_nested_inputs) != b:
                raise ValueError(f"outer batch length {{len(flat_or_nested_inputs)}} != batch_size {{b}}")
            flat_list: list[Any] = []
            for row in flat_or_nested_inputs:
                if isinstance(row, Sequence) and len(row) > 0 and isinstance(row[0], Sequence):
                    for sub in row:
                        flat_list.extend(sub)
                else:
                    flat_list.extend(row)
        else:
            flat_list = list(flat_or_nested_inputs) if isinstance(flat_or_nested_inputs, Sequence) else flat_or_nested_inputs  # type: ignore[assignment]

        clean_in = _validate_finite_doubles(flat_list, b * INPUT_STRIDE, "input")
        if not self.using_native:
            assert self._python_fallback_fn is not None
            return self._python_fallback_fn(clean_in, b)

        sc = self._get_thread_scratch(b)
        in_buf = (ctypes.c_double * (b * INPUT_STRIDE))(*clean_in)
        out_buf = (ctypes.c_double * (b * OUTPUT_STRIDE))()
        rc = int(self._lib.{prefix}_forward_batch(self._ctx, sc, in_buf, out_buf, ctypes.c_int(b)))
        if rc != 0:
            raise RuntimeError(f"{prefix}_forward_batch failed with error code {{rc}}")

        out_rows: list[list[float]] = []
        for idx in range(b):
            start = idx * OUTPUT_STRIDE
            out_rows.append([float(out_buf[start + j]) for j in range(OUTPUT_STRIDE)])
        return out_rows

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._lib is not None:
                for sc in self._allocated_scratches:
                    if sc:
                        self._lib.{prefix}_free_scratch(sc)
                self._allocated_scratches.clear()
                if self._ctx:
                    self._lib.{prefix}_free(self._ctx)
                    self._ctx = ctypes.c_void_p(None)

    def __enter__(self) -> "NativeKernelRunner":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        if not getattr(self, "_closed", True):
            self.close()
'''

    return {
        "prefix": prefix,
        "architecture": arch,
        "backend": resolved_backend,
        "input_stride": in_stride,
        "output_stride": out_stride,
        "expected_weight_doubles": total_w,
        "header_code": header_code,
        "c_code": c_code,
        "wrapper_code": wrapper_code,
        "flat_weights": flat_weights,
        "weight_manifest": manifest,
    }


def _find_c_compiler(preferred: str | None = None) -> str:
    candidates = [preferred] if preferred else ["clang", "cc", "gcc"]
    for cand in candidates:
        if cand and shutil.which(cand):
            return cand
    raise RuntimeError("No C compiler (clang/cc/gcc) found on PATH")


def compile_native_kernel(
    spec: Mapping[str, Any],
    out_dir: Path | str,
    *,
    backend: str = "auto",
    compiler: str | None = None,
    opt_level: str = "-O3",
) -> CompiledNativeKernel:
    """Emit C11/C99 sources + hardened ctypes wrapper and compile the `.dylib`/`.so` shared library."""
    emitted = emit_native_kernel_sources(spec, backend=backend)
    prefix = emitted["prefix"]
    resolved_backend = emitted["backend"]
    dest = Path(out_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    header_path = dest / f"{prefix}_kernel.h"
    c_path = dest / f"{prefix}_kernel.c"
    wrapper_path = dest / f"{prefix}_wrapper.py"
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = dest / f"lib{prefix}_kernel{ext}"

    header_path.write_text(emitted["header_code"], encoding="utf-8")
    c_path.write_text(emitted["c_code"], encoding="utf-8")
    wrapper_path.write_text(emitted["wrapper_code"], encoding="utf-8")

    cc_bin = _find_c_compiler(compiler)
    flags: list[str] = [opt_level, "-fPIC", "-Wall", "-Wextra", "-Werror"]
    if resolved_backend == "accelerate_c11":
        if sys.platform != "darwin":
            raise RuntimeError("accelerate_c11 backend requires macOS (Apple Accelerate framework)")
        flags.extend(["-std=c11", "-shared", "-framework", "Accelerate"])
    else:
        flags.extend(["-std=c99", "-shared"])

    cmd = [cc_bin, *flags, str(c_path), "-lm", "-o", str(lib_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Native C kernel compilation failed ({' '.join(cmd)}):\n{proc.stdout}\n{proc.stderr}"
        )

    src_sha = hashlib.sha256(c_path.read_bytes()).hexdigest()
    bin_sha = hashlib.sha256(lib_path.read_bytes()).hexdigest()
    return CompiledNativeKernel(
        prefix=prefix,
        architecture=emitted["architecture"],
        backend=resolved_backend,
        c_source_path=str(c_path),
        header_path=str(header_path),
        shared_lib_path=str(lib_path),
        wrapper_path=str(wrapper_path),
        input_stride=emitted["input_stride"],
        output_stride=emitted["output_stride"],
        expected_weight_doubles=emitted["expected_weight_doubles"],
        source_sha256=src_sha,
        binary_sha256=bin_sha,
        compiler=cc_bin,
        compile_flags=tuple(flags),
    )


def load_compiled_kernel_runner(
    compiled: CompiledNativeKernel,
    spec: Mapping[str, Any],
    *,
    flat_weights: Sequence[float] | None = None,
    env: Mapping[str, str] | None = None,
) -> Any:
    """Dynamically load the generated `<prefix>_wrapper.py` module and instantiate `NativeKernelRunner`."""
    wrapper_file = Path(compiled.wrapper_path).resolve()
    mod_name = f"_workshop_native_wrapper_{compiled.prefix}_{compiled.source_sha256[:12]}"
    mod_spec = importlib.util.spec_from_file_location(mod_name, str(wrapper_file))
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"Unable to load generated wrapper from {wrapper_file}")
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_name] = module
    mod_spec.loader.exec_module(module)

    weights = list(flat_weights) if flat_weights is not None else flatten_spec_weights(spec)[0]

    def _py_fallback(clean_flat_in: list[float], b_size: int) -> list[list[float]]:
        return reference_forward_batch(spec, clean_flat_in, batch_size=b_size)

    return module.NativeKernelRunner(
        compiled.shared_lib_path,
        weights,
        python_fallback_fn=_py_fallback,
        env=env,
    )


# ---------------------------------------------------------------------------
# Verification Gates: Float64 Parity, Multi-Thread Stress, FFI Bounds, ASan/UBSan & Benchmark
# ---------------------------------------------------------------------------


def _make_random_flat_batch(rng: random.Random, batch_size: int, input_stride: int) -> list[float]:
    return [rng.uniform(-1.75, 1.75) for _ in range(batch_size * input_stride)]


def _max_matrix_abs_diff(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    if len(a) != len(b):
        return float("inf")
    worst = 0.0
    for row_a, row_b in zip(a, b):
        if len(row_a) != len(row_b):
            return float("inf")
        for va, vb in zip(row_a, row_b):
            d = abs(va - vb)
            if math.isnan(d) or d > worst:
                worst = float("inf") if math.isnan(d) else d
    return worst


def verify_native_parity(
    spec: Mapping[str, Any],
    compiled: CompiledNativeKernel,
    *,
    batch_sizes: Sequence[int] = (1, 2, 8, 16),
    atol: float = DEFAULT_PARITY_ATOL,
    thread_workers: int = 6,
    thread_calls: int = 36,
    seed: int = 101,
) -> NativeParityReport:
    """Verify `<= 1e-12` float64 parity across single/batched runs, 64B alignment, multi-threading, and fallback."""
    rng = random.Random(seed)
    in_stride, _ = kernel_io_strides(spec)
    violations: list[str] = []
    batch_diffs: dict[int, float] = {}
    overall_max = 0.0

    with load_compiled_kernel_runner(compiled, spec) as runner:
        align = runner.alignment_report()
        w_aligned = align["weights_mod64"] == 0
        s_aligned = align["scratch_mod64"] == 0
        if not w_aligned:
            violations.append(f"WEIGHT_ARENA_UNALIGNED:mod64={align['weights_mod64']}")
        if not s_aligned:
            violations.append(f"SCRATCH_ARENA_UNALIGNED:mod64={align['scratch_mod64']}")

        for b_size in batch_sizes:
            flat_in = _make_random_flat_batch(rng, int(b_size), in_stride)
            ref_out = reference_forward_batch(spec, flat_in, batch_size=int(b_size))
            nat_out = runner.forward_batch(flat_in, int(b_size))
            diff = _max_matrix_abs_diff(ref_out, nat_out)
            batch_diffs[int(b_size)] = diff
            if diff > overall_max:
                overall_max = diff
            if diff > atol:
                violations.append(f"PARITY_EXCEEDED_B{b_size}:diff={diff:.3e}>atol={atol:.3e}")

        # Pre-compute independent thread workloads with mixed batch sizes to stress thread-local scratch arenas
        workloads: list[tuple[int, list[float], list[list[float]]]] = []
        choices = tuple(int(b) for b in batch_sizes)
        for idx in range(thread_calls):
            b_pick = choices[idx % len(choices)]
            f_in = _make_random_flat_batch(rng, b_pick, in_stride)
            r_out = reference_forward_batch(spec, f_in, batch_size=b_pick)
            workloads.append((b_pick, f_in, r_out))

        def _worker(job: tuple[int, list[float], list[list[float]]]) -> tuple[float, int]:
            b_sz, f_in, expected = job
            got = runner.forward_batch(f_in, b_sz)
            sc_mod = runner.alignment_report()["scratch_mod64"]
            return _max_matrix_abs_diff(expected, got), sc_mod

        thread_max_diff = 0.0
        thread_ok = True
        with ThreadPoolExecutor(max_workers=thread_workers) as pool:
            for diff_val, sc_mod in pool.map(_worker, workloads):
                if sc_mod != 0:
                    thread_ok = False
                    violations.append(f"THREAD_SCRATCH_UNALIGNED:mod64={sc_mod}")
                if diff_val > thread_max_diff:
                    thread_max_diff = diff_val
                if diff_val > atol:
                    thread_ok = False
        if thread_max_diff > overall_max:
            overall_max = thread_max_diff
        if not thread_ok:
            violations.append(f"THREAD_POOL_PARITY_FAILED:max_diff={thread_max_diff:.3e}")

    # Verify `<UPPER>_DISABLE_NATIVE=1` graceful pure-Python fallback
    disable_key = f"{compiled.prefix.upper()}_DISABLE_NATIVE"
    fallback_ok = False
    with load_compiled_kernel_runner(compiled, spec, env={disable_key: "1"}) as fb_runner:
        if fb_runner.using_native is False:
            fb_in = _make_random_flat_batch(rng, 3, in_stride)
            fb_out = fb_runner.forward_batch(fb_in, 3)
            ref_fb = reference_forward_batch(spec, fb_in, batch_size=3)
            if _max_matrix_abs_diff(fb_out, ref_fb) == 0.0:
                fallback_ok = True
    if not fallback_ok:
        violations.append("DISABLE_NATIVE_FALLBACK_FAILED")

    return NativeParityReport(
        passed=len(violations) == 0,
        architecture=compiled.architecture,
        backend=compiled.backend,
        max_abs_diff=overall_max,
        atol=atol,
        batch_max_diffs=batch_diffs,
        weights_aligned_64=w_aligned,
        scratch_aligned_64=s_aligned,
        thread_pool_passed=thread_ok,
        thread_pool_workers=thread_workers,
        thread_pool_calls=thread_calls,
        thread_pool_max_diff=thread_max_diff,
        fallback_env_passed=fallback_ok,
        violations=tuple(violations),
    )


def audit_ffi_bounds_safety(
    spec: Mapping[str, Any],
    compiled: CompiledNativeKernel,
) -> FFIBoundsAuditReport:
    """Adversarially attack the generated ctypes FFI wrapper and C ABI boundary checks."""
    import ctypes

    in_stride, out_stride = kernel_io_strides(spec)
    flat_weights, _ = flatten_spec_weights(spec)
    valid_b1 = [0.25] * in_stride
    valid_b2 = [0.25] * (2 * in_stride)

    checks_run = 0
    checks_passed = 0
    rejected: dict[str, str] = {}
    violations: list[str] = []

    def expect_exc(name: str, exc_types: tuple[type[BaseException], ...], fn: Any) -> None:
        nonlocal checks_run, checks_passed
        checks_run += 1
        try:
            fn()
        except exc_types as exc:
            checks_passed += 1
            rejected[name] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # pragma: no cover
            violations.append(f"{name}: unexpected {type(exc).__name__}: {exc}")
        else:
            violations.append(f"{name}: FAILED_TO_REJECT")

    with load_compiled_kernel_runner(compiled, spec) as runner:
        expect_exc("bool_batch_true", (TypeError,), lambda: runner.forward_batch(valid_b1, True))
        expect_exc("bool_batch_false", (TypeError,), lambda: runner.forward_batch([], False))
        expect_exc("float_batch", (TypeError,), lambda: runner.forward_batch(valid_b2, 2.0))
        expect_exc("string_batch", (TypeError,), lambda: runner.forward_batch(valid_b1, "1"))
        expect_exc("zero_batch", (ValueError,), lambda: runner.forward_batch([], 0))
        expect_exc("negative_batch", (ValueError,), lambda: runner.forward_batch(valid_b1, -1))
        expect_exc("int32_overflow_wrap_2pow31", (ValueError,), lambda: runner.forward_batch(valid_b1, 1 << 31))
        expect_exc("int32_wraparound_2pow32_plus_1", (ValueError,), lambda: runner.forward_batch(valid_b1, (1 << 32) + 1))
        expect_exc(
            "exceed_max_safe_batch",
            (ValueError,),
            lambda: runner.forward_batch(valid_b1, MAX_SAFE_BATCH_SIZE + 1),
        )
        expect_exc(
            "nan_input_element",
            (ValueError,),
            lambda: runner.forward_batch([float("nan"), *valid_b1[1:]], 1),
        )
        expect_exc(
            "pos_inf_input_element",
            (ValueError,),
            lambda: runner.forward_batch([float("inf"), *valid_b1[1:]], 1),
        )
        expect_exc(
            "neg_inf_input_element",
            (ValueError,),
            lambda: runner.forward_batch([float("-inf"), *valid_b1[1:]], 1),
        )
        expect_exc(
            "bool_input_element",
            (TypeError,),
            lambda: runner.forward_batch([True, *valid_b1[1:]], 1),
        )
        expect_exc(
            "short_input_buffer",
            (ValueError,),
            lambda: runner.forward_batch(valid_b1[:-1], 1),
        )
        expect_exc(
            "overlong_input_buffer",
            (ValueError,),
            lambda: runner.forward_batch([*valid_b1, 0.5], 1),
        )

    # Weight arena ABI checks before copying into C
    expect_exc(
        "truncated_weights",
        (ValueError,),
        lambda: load_compiled_kernel_runner(compiled, spec, flat_weights=flat_weights[:-1]),
    )
    expect_exc(
        "extra_weights",
        (ValueError,),
        lambda: load_compiled_kernel_runner(compiled, spec, flat_weights=[*flat_weights, 0.0]),
    )
    expect_exc(
        "nan_weight_element",
        (ValueError,),
        lambda: load_compiled_kernel_runner(compiled, spec, flat_weights=[float("nan"), *flat_weights[1:]]),
    )

    # Direct C ABI guard verification (ensuring C library itself also refuses invalid calls if called directly)
    c_abi_ok = True
    checks_run += 1
    lib = ctypes.CDLL(compiled.shared_lib_path)
    p = compiled.prefix
    init_fn = getattr(lib, f"{p}_init")
    init_fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    init_fn.restype = ctypes.c_void_p
    alloc_fn = getattr(lib, f"{p}_alloc_scratch")
    alloc_fn.argtypes = [ctypes.c_int]
    alloc_fn.restype = ctypes.c_void_p
    fwd_fn = getattr(lib, f"{p}_forward_batch")
    fwd_fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
    ]
    fwd_fn.restype = ctypes.c_int

    w_arr = (ctypes.c_double * len(flat_weights))(*flat_weights)
    if init_fn(w_arr, ctypes.c_int64(len(flat_weights) - 1)) is not None:
        c_abi_ok = False
        violations.append("C_ABI_INIT_ACCEPTED_WRONG_DOUBLE_COUNT")
    if alloc_fn(ctypes.c_int(0)) is not None or alloc_fn(ctypes.c_int(-5)) is not None:
        c_abi_ok = False
        violations.append("C_ABI_SCRATCH_ACCEPTED_NONPOSITIVE_BATCH")
    if alloc_fn(ctypes.c_int(MAX_SAFE_BATCH_SIZE + 10)) is not None:
        c_abi_ok = False
        violations.append("C_ABI_SCRATCH_ACCEPTED_HUGE_BATCH")
    dummy_in = (ctypes.c_double * in_stride)(*valid_b1)
    dummy_out = (ctypes.c_double * out_stride)()
    if int(fwd_fn(ctypes.c_void_p(None), ctypes.c_void_p(None), dummy_in, dummy_out, ctypes.c_int(1))) >= 0:
        c_abi_ok = False
        violations.append("C_ABI_FORWARD_ACCEPTED_NULL_CTX")
    if c_abi_ok:
        checks_passed += 1
        rejected["c_abi_direct_null_and_bounds"] = "C ABI returned NULL / negative error codes as specified"

    # Environment variable native-disable fallback verification
    checks_run += 1
    disable_key = f"{compiled.prefix.upper()}_DISABLE_NATIVE"
    fb_verified = False
    with load_compiled_kernel_runner(compiled, spec, env={disable_key: "1"}) as fb_runner:
        out_rows = fb_runner.forward_batch(valid_b1, 1)
        if not fb_runner.using_native and len(out_rows) == 1 and len(out_rows[0]) == out_stride:
            fb_verified = True
            checks_passed += 1
            rejected["disable_native_env_fallback"] = f"{disable_key}=1 cleanly routed to pure-Python reference"
        else:
            violations.append("DISABLE_NATIVE_ENV_FALLBACK_NOT_ENGAGED")

    return FFIBoundsAuditReport(
        passed=len(violations) == 0 and checks_passed == checks_run,
        prefix=compiled.prefix,
        checks_run=checks_run,
        checks_passed=checks_passed,
        rejected_cases=rejected,
        disable_native_fallback_verified=fb_verified,
        c_abi_direct_guards_verified=c_abi_ok,
        violations=tuple(violations),
    )


def detect_compiler_sanitizer_support(
    compiler: str | None = None,
) -> tuple[bool, str, tuple[str, ...]]:
    """Probe whether the local C compiler + linker supports `-fsanitize=address,undefined`."""
    cc_bin = _find_c_compiler(compiler)
    san_flags = ("-fsanitize=address,undefined", "-fno-omit-frame-pointer")
    with tempfile.TemporaryDirectory(prefix="sw-san-probe-") as td:
        probe_c = Path(td) / "probe.c"
        probe_bin = Path(td) / "probe_bin"
        probe_c.write_text("int main(void) { volatile int x = 1; return x - 1; }\n", encoding="utf-8")
        proc = subprocess.run(
            [cc_bin, "-O1", "-g", *san_flags, str(probe_c), "-o", str(probe_bin)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            return False, cc_bin, ()
        env = {
            **os.environ,
            "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1",
            "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
        }
        run_proc = subprocess.run([str(probe_bin)], env=env, capture_output=True, text=True, timeout=30, check=False)
        return run_proc.returncode == 0, cc_bin, san_flags


def run_asan_ubsan_check(
    spec: Mapping[str, Any],
    *,
    backend: str = "auto",
    compiler: str | None = None,
    work_dir: Path | str | None = None,
) -> SanitizerAuditReport:
    """Compile the emitted C kernel under ASan + UBSan and execute valid + adversarial boundary tests."""
    supported, cc_bin, san_flags = detect_compiler_sanitizer_support(compiler)
    resolved_backend = resolve_kernel_backend(backend)
    if not supported:
        return SanitizerAuditReport(
            passed=True,
            sanitizer_supported=False,
            compiler=cc_bin,
            backend=resolved_backend,
            sanitizer_flags=(),
            cases_executed=0,
            returncode=0,
            stderr_excerpt="compiler sanitizer runtime unavailable; skipped cleanly",
            violations=(),
        )

    emitted = emit_native_kernel_sources(spec, backend=resolved_backend)
    prefix = emitted["prefix"]
    upper = prefix.upper()
    flat_weights = emitted["flat_weights"]

    harness_c = f"""#include "{prefix}_kernel.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {{
    const int64_t nw = {prefix}_expected_weight_doubles();
    const int in_s = {prefix}_input_stride();
    const int out_s = {prefix}_output_stride();
    if (nw != {upper}_EXPECTED_WEIGHT_DOUBLES || in_s != {upper}_INPUT_STRIDE || out_s != {upper}_OUTPUT_STRIDE) {{
        return 10;
    }}

    double* weights = (double*)malloc((size_t)nw * sizeof(double));
    if (!weights) return 11;
    for (int64_t i = 0; i < nw; ++i) {{
        weights[i] = 0.02 * (double)((i % 19) - 9);
    }}

    /* Adversarial init bounds */
    if ({prefix}_init(NULL, nw) != NULL) return 12;
    if ({prefix}_init(weights, nw - 1) != NULL) return 13;
    if ({prefix}_init(weights, nw + 1) != NULL) return 14;
    weights[0] = NAN;
    if ({prefix}_init(weights, nw) != NULL) return 15;
    weights[0] = 0.01;

    {prefix}_context_t* ctx = {prefix}_init(weights, nw);
    free(weights);
    if (ctx == NULL) return 16;
    if ({prefix}_weights_alignment_mod64(ctx) != 0ULL) return 17;

    /* Adversarial scratch bounds */
    if ({prefix}_alloc_scratch(0) != NULL) return 18;
    if ({prefix}_alloc_scratch(-8) != NULL) return 19;
    if ({prefix}_alloc_scratch({upper}_MAX_SAFE_BATCH + 1) != NULL) return 20;

    {prefix}_scratch_t* sc = {prefix}_alloc_scratch(16);
    if (sc == NULL) return 21;
    if ({prefix}_scratch_alignment_mod64(sc) != 0ULL) return 22;

    const int max_b = 16;
    double* in_buf = (double*)malloc((size_t)(max_b * in_s) * sizeof(double));
    double* out_buf = (double*)malloc((size_t)(max_b * out_s) * sizeof(double));
    if (!in_buf || !out_buf) return 23;
    for (int i = 0; i < max_b * in_s; ++i) {{
        in_buf[i] = 0.05 * (double)((i % 23) - 11);
    }}

    /* Valid batch sweeps under ASan/UBSan */
    const int batches[4] = {{1, 2, 8, 16}};
    for (int bi = 0; bi < 4; ++bi) {{
        const int b = batches[bi];
        if ({prefix}_forward_batch(ctx, sc, in_buf, out_buf, b) != 0) return 30 + bi;
        for (int j = 0; j < b * out_s; ++j) {{
            if (!isfinite(out_buf[j])) return 40 + bi;
        }}
    }}

    /* Adversarial forward bounds */
    if ({prefix}_forward_batch(NULL, sc, in_buf, out_buf, 1) >= 0) return 50;
    if ({prefix}_forward_batch(ctx, NULL, in_buf, out_buf, 1) >= 0) return 51;
    if ({prefix}_forward_batch(ctx, sc, NULL, out_buf, 1) >= 0) return 52;
    if ({prefix}_forward_batch(ctx, sc, in_buf, NULL, 1) >= 0) return 53;
    if ({prefix}_forward_batch(ctx, sc, in_buf, out_buf, 0) >= 0) return 54;
    if ({prefix}_forward_batch(ctx, sc, in_buf, out_buf, -3) >= 0) return 55;
    if ({prefix}_forward_batch(ctx, sc, in_buf, out_buf, 17) >= 0) return 56;

    in_buf[0] = INFINITY;
    if ({prefix}_forward_batch(ctx, sc, in_buf, out_buf, 1) >= 0) return 57;

    free(in_buf);
    free(out_buf);
    {prefix}_free_scratch(sc);
    {prefix}_free(ctx);
    return 0;
}}
"""

    tmp_ctx = tempfile.TemporaryDirectory(prefix="sw-asan-kernel-") if work_dir is None else None
    try:
        root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{prefix}_kernel.h").write_text(emitted["header_code"], encoding="utf-8")
        c_file = root / f"{prefix}_kernel.c"
        c_file.write_text(emitted["c_code"], encoding="utf-8")
        h_file = root / "asan_harness.c"
        h_file.write_text(harness_c, encoding="utf-8")
        bin_file = root / "asan_runner"

        std_flag = "-std=c11" if resolved_backend == "accelerate_c11" else "-std=c99"
        extra_link = ["-framework", "Accelerate"] if resolved_backend == "accelerate_c11" else []
        compile_cmd = [
            cc_bin,
            std_flag,
            "-O1",
            "-g",
            "-Wall",
            "-Wextra",
            "-Werror",
            *san_flags,
            str(c_file),
            str(h_file),
            *extra_link,
            "-lm",
            "-o",
            str(bin_file),
        ]
        c_proc = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=120, check=False)
        if c_proc.returncode != 0:
            return SanitizerAuditReport(
                passed=False,
                sanitizer_supported=True,
                compiler=cc_bin,
                backend=resolved_backend,
                sanitizer_flags=san_flags,
                cases_executed=0,
                returncode=c_proc.returncode,
                stderr_excerpt=(c_proc.stdout + "\n" + c_proc.stderr).strip()[:600],
                violations=("SANITIZER_COMPILE_FAILED",),
            )

        # Also validate using real model weights once via file if desired, harness already exercises 19 paths
        _ = len(flat_weights)
        run_env = {
            **os.environ,
            "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1",
            "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
        }
        r_proc = subprocess.run([str(bin_file)], env=run_env, capture_output=True, text=True, timeout=60, check=False)
        stderr_txt = (r_proc.stderr or "").strip()
        violations: list[str] = []
        if r_proc.returncode != 0:
            violations.append(f"SANITIZER_HARNESS_EXIT_{r_proc.returncode}")
        if "ERROR: AddressSanitizer" in stderr_txt or "runtime error:" in stderr_txt:
            violations.append("SANITIZER_RUNTIME_ERROR_DETECTED")

        return SanitizerAuditReport(
            passed=len(violations) == 0,
            sanitizer_supported=True,
            compiler=cc_bin,
            backend=resolved_backend,
            sanitizer_flags=san_flags,
            cases_executed=19,
            returncode=r_proc.returncode,
            stderr_excerpt=stderr_txt[:600],
            violations=tuple(violations),
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _percentile_us(samples_ns: Sequence[int], q: float) -> float:
    ordered = sorted(samples_ns)
    if not ordered:
        return 0.0
    pos = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return ordered[pos] / 1000.0


def benchmark_native_kernel(
    spec: Mapping[str, Any],
    compiled: CompiledNativeKernel,
    *,
    batch_size: int = 8,
    iterations: int = 80,
    warmup: int = 10,
    python_iterations: int = 16,
    seed: int = 7,
) -> NativeBenchmarkReport:
    """Measure microsecond `p50`/`p95`/`p99` latency for native C kernel vs pure-Python reference."""
    if not _is_exact_int(batch_size) or batch_size <= 0:
        raise ValueError("batch_size must be a positive int")
    rng = random.Random(seed)
    in_stride, _ = kernel_io_strides(spec)
    flat_in = _make_random_flat_batch(rng, batch_size, in_stride)

    native_ns: list[int] = []
    with load_compiled_kernel_runner(compiled, spec) as runner:
        for _ in range(max(1, warmup)):
            runner.forward_batch(flat_in, batch_size)
        # Benchmark the pre-validated hot C call via ctypes buffer as well as full FFI dispatch
        for _ in range(max(1, iterations)):
            t0 = time.perf_counter_ns()
            runner.forward_batch(flat_in, batch_size)
            native_ns.append(time.perf_counter_ns() - t0)

    python_ns: list[int] = []
    reference_forward_batch(spec, flat_in, batch_size=batch_size)
    for _ in range(max(1, python_iterations)):
        t0 = time.perf_counter_ns()
        reference_forward_batch(spec, flat_in, batch_size=batch_size)
        python_ns.append(time.perf_counter_ns() - t0)

    nat_p50 = _percentile_us(native_ns, 0.50)
    nat_p95 = _percentile_us(native_ns, 0.95)
    nat_p99 = _percentile_us(native_ns, 0.99)
    py_p50 = _percentile_us(python_ns, 0.50)
    py_p95 = _percentile_us(python_ns, 0.95)
    py_p99 = _percentile_us(python_ns, 0.99)
    speedup = py_p50 / max(nat_p50, 1e-6)

    return NativeBenchmarkReport(
        architecture=compiled.architecture,
        backend=compiled.backend,
        batch_size=batch_size,
        iterations=iterations,
        warmup=warmup,
        native_p50_us=nat_p50,
        native_p95_us=nat_p95,
        native_p99_us=nat_p99,
        python_p50_us=py_p50,
        python_p95_us=py_p95,
        python_p99_us=py_p99,
        speedup_p50=speedup,
    )
