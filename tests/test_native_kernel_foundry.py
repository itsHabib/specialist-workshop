"""Comprehensive test suite for Workshop 14.1 Native C11/Accelerate & C99 Kernel Foundry."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import struct
import subprocess
import sys

import pytest

import workshop
from workshop.__main__ import main as workshop_cli_main
from workshop.native_kernel_foundry import (
    CACHE_LINE_ALIGNMENT_BYTES,
    DEFAULT_PARITY_ATOL,
    MAX_SAFE_BATCH_SIZE,
    audit_ffi_bounds_safety,
    benchmark_native_kernel,
    build_demo_mlp_spec,
    build_demo_set_transformer_spec,
    compile_native_kernel,
    detect_compiler_sanitizer_support,
    emit_native_kernel_sources,
    export_spec_to_safetensors,
    flatten_spec_weights,
    kernel_io_strides,
    load_compiled_kernel_runner,
    load_kernel_spec,
    load_safetensors,
    read_safetensors_bytes,
    reference_forward_batch,
    resolve_kernel_backend,
    run_asan_ubsan_check,
    save_safetensors,
    validate_kernel_spec,
    verify_native_parity,
    write_safetensors_bytes,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNEL_GATE_SCRIPT = REPO_ROOT / "skills" / "native-c-kernel-foundry" / "scripts" / "foundry_kernel_gate.py"


# ---------------------------------------------------------------------------
# 1. Zero-Dependency Stdlib `.safetensors` Binary Reader & Writer
# ---------------------------------------------------------------------------


def test_safetensors_f64_and_f32_roundtrip_and_alignment(tmp_path: Path):
    tensors = {
        "layer.weight": {"dtype": "F64", "shape": [2, 3], "data": [[0.25, -1.5, 3.125], [2.0, 0.0, -0.75]]},
        "layer.bias": {"dtype": "F32", "shape": [2], "data": [0.5, -0.25]},
    }
    blob = write_safetensors_bytes(tensors, metadata={"author": "workshop", "format": "v1"})
    (header_len,) = struct.unpack_from("<Q", blob, 0)
    assert header_len % 8 == 0

    entries, meta = read_safetensors_bytes(blob)
    assert meta == {"author": "workshop", "format": "v1"}
    assert entries["layer.weight"].dtype == "F64"
    assert entries["layer.weight"].shape == (2, 3)
    assert entries["layer.weight"].values == pytest.approx((0.25, -1.5, 3.125, 2.0, 0.0, -0.75))
    assert entries["layer.bias"].dtype == "F32"
    assert entries["layer.bias"].shape == (2,)
    assert entries["layer.bias"].values == pytest.approx((0.5, -0.25))

    st_file = save_safetensors(tmp_path / "weights.safetensors", tensors, metadata={"unit": "test"})
    loaded_entries, loaded_meta = load_safetensors(st_file)
    assert loaded_meta["unit"] == "test"
    assert loaded_entries["layer.weight"].values == entries["layer.weight"].values


@pytest.mark.parametrize(
    "corrupt_kind",
    [
        "short_buffer",
        "truncated_header",
        "invalid_json",
        "bad_dtype",
        "out_of_bounds_offset",
        "overlapping_offsets",
        "byte_span_mismatch",
        "nan_payload",
    ],
)
def test_safetensors_rejects_malformed_and_nonfinite_binaries(corrupt_kind: str):
    if corrupt_kind == "short_buffer":
        with pytest.raises(ValueError, match="truncated"):
            read_safetensors_bytes(b"short")
        return

    if corrupt_kind == "truncated_header":
        bad = struct.pack("<Q", 64) + b"{}"
        with pytest.raises(ValueError, match="exceeds file length"):
            read_safetensors_bytes(bad)
        return

    if corrupt_kind == "invalid_json":
        bad = struct.pack("<Q", 8) + b"{broken!"
        with pytest.raises(ValueError, match="corrupt safetensors JSON"):
            read_safetensors_bytes(bad)
        return

    if corrupt_kind == "bad_dtype":
        hdr = json.dumps({"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
        bad = struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 4
        with pytest.raises(ValueError, match="unsupported dtype"):
            read_safetensors_bytes(bad)
        return

    if corrupt_kind == "out_of_bounds_offset":
        hdr = json.dumps({"w": {"dtype": "F64", "shape": [2], "data_offsets": [0, 16]}}).encode("utf-8")
        bad = struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8
        with pytest.raises(ValueError, match="out-of-bounds"):
            read_safetensors_bytes(bad)
        return

    if corrupt_kind == "overlapping_offsets":
        hdr = json.dumps(
            {
                "a": {"dtype": "F64", "shape": [2], "data_offsets": [0, 16]},
                "b": {"dtype": "F64", "shape": [2], "data_offsets": [8, 24]},
            }
        ).encode("utf-8")
        bad = struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * 24)
        with pytest.raises(ValueError, match="overlapping"):
            read_safetensors_bytes(bad)
        return

    if corrupt_kind == "byte_span_mismatch":
        hdr = json.dumps({"w": {"dtype": "F64", "shape": [2], "data_offsets": [0, 8]}}).encode("utf-8")
        bad = struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * 16)
        with pytest.raises(ValueError, match="byte span"):
            read_safetensors_bytes(bad)
        return

    if corrupt_kind == "nan_payload":
        hdr = json.dumps({"w": {"dtype": "F64", "shape": [1], "data_offsets": [0, 8]}}).encode("utf-8")
        bad = struct.pack("<Q", len(hdr)) + hdr + struct.pack("<d", float("nan"))
        with pytest.raises(ValueError, match="non-finite"):
            read_safetensors_bytes(bad)


def test_write_safetensors_rejects_bool_nan_and_shape_mismatch():
    with pytest.raises(TypeError):
        write_safetensors_bytes({"w": [True, False]})
    with pytest.raises(ValueError, match="non-finite"):
        write_safetensors_bytes({"w": [1.0, float("inf")]})
    with pytest.raises(ValueError, match="shape"):
        write_safetensors_bytes({"w": [1.0, 2.0, 3.0]}, shapes={"w": [2, 2]})


# ---------------------------------------------------------------------------
# 2. Spec Validation, Export/Load & Permutation Invariance
# ---------------------------------------------------------------------------


def test_validate_kernel_spec_catches_invalid_configs_and_missing_tensors():
    mlp = build_demo_mlp_spec()
    assert validate_kernel_spec(mlp) == []

    bad_prefix = {**mlp, "prefix": "99-invalid-c-ident"}
    assert any("prefix" in e for e in validate_kernel_spec(bad_prefix))

    bad_arch = {**mlp, "architecture": "conv3d_unet"}
    assert any("architecture" in e for e in validate_kernel_spec(bad_arch))

    st = build_demo_set_transformer_spec()
    assert validate_kernel_spec(st) == []

    bad_heads = {**st, "config": {**st["config"], "d_model": 30, "num_heads": 4}}
    assert any("divisible" in e for e in validate_kernel_spec(bad_heads))

    missing_w = {**mlp, "tensors": {k: v for k, v in mlp["tensors"].items() if k != "layers.0.weight"}}
    assert any("layers.0.weight" in e for e in validate_kernel_spec(missing_w))


@pytest.mark.parametrize("pooling", ["mean", "mean_max"])
def test_set_attention_transformer_is_permutation_invariant_across_entities(pooling: str):
    spec = build_demo_set_transformer_spec(
        num_entities=10,
        in_dim=8,
        d_model=16,
        num_heads=4,
        ffn_dim=32,
        num_layers=2,
        out_dim=5,
        pooling=pooling,
    )
    rng = random.Random(42)
    entities = [[rng.uniform(-1.2, 1.2) for _ in range(8)] for _ in range(10)]
    permuted = list(entities)
    rng.shuffle(permuted)
    assert permuted != entities

    out_orig = reference_forward_batch(spec, [entities], batch_size=1)[0]
    out_perm = reference_forward_batch(spec, [permuted], batch_size=1)[0]
    max_diff = max(abs(a - b) for a, b in zip(out_orig, out_perm))
    assert max_diff <= 1e-14


# ---------------------------------------------------------------------------
# 3. Native C Compilation, 64-Byte Alignment & <= 1e-12 Float64 Parity
# ---------------------------------------------------------------------------


def _available_backends() -> list[str]:
    backends = ["portable_c99"]
    if sys.platform == "darwin":
        backends.insert(0, "accelerate_c11")
    return backends


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("activation", ["gelu_tanh", "tanh", "relu", "silu"])
def test_specialist_mlp_native_parity_all_activations_and_layernorm(
    tmp_path: Path,
    backend: str,
    activation: str,
):
    use_ln = activation in ("gelu_tanh", "silu")
    spec = build_demo_mlp_spec(
        prefix=f"mlp_{activation}",
        in_dim=20,
        hidden_dims=(32, 24),
        out_dim=6,
        activation=activation,
        layer_norm=use_ln,
    )
    st_path = export_spec_to_safetensors(spec, tmp_path / "mlp.safetensors", dtype="F64")
    loaded = load_kernel_spec(st_path)

    compiled = compile_native_kernel(loaded, tmp_path / "build", backend=backend)
    assert Path(compiled.shared_lib_path).is_file()
    assert CACHE_LINE_ALIGNMENT_BYTES == 64

    parity = verify_native_parity(
        loaded,
        compiled,
        batch_sizes=(1, 2, 8, 16),
        atol=DEFAULT_PARITY_ATOL,
        thread_workers=6,
        thread_calls=24,
    )
    assert parity.passed is True, parity.violations
    assert parity.weights_aligned_64 is True
    assert parity.scratch_aligned_64 is True
    assert parity.thread_pool_passed is True
    assert parity.fallback_env_passed is True
    assert parity.max_abs_diff <= 1e-12


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("pooling", ["mean", "mean_max"])
def test_set_attention_transformer_native_parity_and_multithreaded_stress(
    tmp_path: Path,
    backend: str,
    pooling: str,
):
    spec = build_demo_set_transformer_spec(
        prefix=f"set_attn_{pooling}",
        num_entities=12,
        in_dim=12,
        d_model=24,
        num_heads=4,
        ffn_dim=48,
        num_layers=2,
        out_dim=6,
        pooling=pooling,
    )
    # Also test F32 safetensors weight loading promoted cleanly to float64 kernel
    dtype = "F32" if pooling == "mean" else "F64"
    st_path = export_spec_to_safetensors(spec, tmp_path / "set_tx.safetensors", dtype=dtype)
    loaded = load_kernel_spec(st_path)

    compiled = compile_native_kernel(loaded, tmp_path / "build", backend=backend)
    parity = verify_native_parity(
        loaded,
        compiled,
        batch_sizes=(1, 2, 8, 16),
        atol=DEFAULT_PARITY_ATOL,
        thread_workers=8,
        thread_calls=32,
    )
    assert parity.passed is True, parity.violations
    assert parity.max_abs_diff <= 1e-12
    assert parity.thread_pool_max_diff <= 1e-12

    # Verify nested [B][N][in_dim] input convenience forwarding matches flat forwarding
    nested_b2 = [
        [[0.1 * ((b + e + d) % 7 - 3) for d in range(12)] for e in range(12)]
        for b in range(2)
    ]
    with load_compiled_kernel_runner(compiled, loaded) as runner:
        got_nested = runner.forward_batch(nested_b2, 2)
    ref_nested = reference_forward_batch(loaded, nested_b2, batch_size=2)
    for row_g, row_r in zip(got_nested, ref_nested):
        assert row_g == pytest.approx(row_r, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Hardened `ctypes` FFI Bounds Safety, Fallback & ASan/UBSan Sanitizer Gate
# ---------------------------------------------------------------------------


def test_ffi_bounds_auditor_blocks_all_20_adversarial_traps(tmp_path: Path):
    spec = build_demo_mlp_spec(prefix="ffi_guard_mlp", in_dim=16, hidden_dims=(24,), out_dim=4)
    compiled = compile_native_kernel(spec, tmp_path / "ffi_build", backend="auto")

    ffi_report = audit_ffi_bounds_safety(spec, compiled)
    assert ffi_report.passed is True, ffi_report.violations
    assert ffi_report.checks_run == 20
    assert ffi_report.checks_passed == 20
    assert ffi_report.disable_native_fallback_verified is True
    assert ffi_report.c_abi_direct_guards_verified is True

    in_stride, _ = kernel_io_strides(spec)
    valid_in = [0.1] * in_stride
    with load_compiled_kernel_runner(compiled, spec) as runner:
        with pytest.raises(TypeError, match="exact int"):
            runner.forward_batch(valid_in, True)
        with pytest.raises(TypeError, match="exact int"):
            runner.forward_batch(valid_in, 1.0)
        with pytest.raises(ValueError, match="32-bit c_int"):
            runner.forward_batch(valid_in, (1 << 32) + 1)
        with pytest.raises(ValueError, match="MAX_SAFE_BATCH_SIZE"):
            runner.forward_batch(valid_in, MAX_SAFE_BATCH_SIZE + 1)
        with pytest.raises(ValueError, match="non-finite"):
            runner.forward_batch([math.nan, *valid_in[1:]], 1)
    with pytest.raises(RuntimeError, match="closed"):
        runner.forward_batch(valid_in, 1)


@pytest.mark.parametrize("arch", ["specialist_mlp", "set_attention_transformer"])
def test_asan_ubsan_compile_and_adversarial_c_harness(arch: str):
    spec = (
        build_demo_mlp_spec(in_dim=16, hidden_dims=(24, 16), out_dim=4)
        if arch == "specialist_mlp"
        else build_demo_set_transformer_spec(num_entities=8, in_dim=8, d_model=16, num_heads=4, ffn_dim=32, num_layers=1, out_dim=4)
    )
    supported, cc_bin, flags = detect_compiler_sanitizer_support()
    assert cc_bin
    rep = run_asan_ubsan_check(spec, backend="auto")
    assert rep.passed is True, rep.violations
    if supported:
        assert rep.sanitizer_supported is True
        assert "-fsanitize=address,undefined" in rep.sanitizer_flags
        assert rep.cases_executed == 19
        assert rep.returncode == 0


def test_benchmark_native_kernel_reports_microseconds_and_speedup(tmp_path: Path):
    spec = build_demo_set_transformer_spec(
        num_entities=12,
        in_dim=12,
        d_model=24,
        num_heads=4,
        ffn_dim=48,
        num_layers=1,
        out_dim=4,
    )
    compiled = compile_native_kernel(spec, tmp_path / "bench_build", backend="auto")
    bench = benchmark_native_kernel(spec, compiled, batch_size=8, iterations=25, warmup=5, python_iterations=6)
    assert bench.native_p50_us > 0.0
    assert bench.native_p95_us >= bench.native_p50_us
    assert bench.native_p99_us >= bench.native_p95_us
    assert bench.python_p50_us > bench.native_p50_us
    assert bench.speedup_p50 > 5.0


# ---------------------------------------------------------------------------
# 5. CLI (`python3 -m workshop native-foundry`), Skill Gate Script & Exports
# ---------------------------------------------------------------------------


def test_workshop_cli_native_foundry_and_skill_gate_script(tmp_path: Path):
    # Top-level lazy exports check
    assert workshop.compile_native_kernel is compile_native_kernel
    assert workshop.verify_native_parity is verify_native_parity
    assert workshop.audit_ffi_bounds_safety is audit_ffi_bounds_safety
    assert resolve_kernel_backend("portable_c99") == "portable_c99"

    spec = build_demo_mlp_spec(in_dim=16, hidden_dims=(24,), out_dim=4)
    json_weights = tmp_path / "mlp_spec.json"
    json_weights.write_text(json.dumps(spec), encoding="utf-8")
    flat_w, manifest = flatten_spec_weights(spec)
    assert len(flat_w) == sum(m["length"] for m in manifest)
    emitted = emit_native_kernel_sources(spec, backend="portable_c99")
    assert "posix_memalign" in emitted["c_code"]

    build_dir = tmp_path / "cli_kernel"
    assert workshop_cli_main(["native-foundry", "compile", str(json_weights), "--out-dir", str(build_dir), "--verify"]) == 0
    assert workshop_cli_main(["native-foundry", "verify", str(json_weights), "--kernel-dir", str(build_dir), "--skip-asan"]) == 0
    assert workshop_cli_main(["native-foundry", "benchmark", str(json_weights), "--kernel-dir", str(build_dir), "--iterations", "12"]) == 0

    gate_report = tmp_path / "gate_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(KERNEL_GATE_SCRIPT),
            "--weights",
            str(json_weights),
            "--out",
            str(gate_report),
            "--benchmark",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    parsed = json.loads(gate_report.read_text(encoding="utf-8"))
    assert parsed["passed"] is True
    assert parsed["ffi_bounds"]["checks_passed"] == 20


def test_bare_safetensors_without_metadata_loads_with_external_config(tmp_path: Path):
    spec = build_demo_mlp_spec(in_dim=8, hidden_dims=(12,), out_dim=3)
    bare_st = save_safetensors(
        tmp_path / "bare.safetensors",
        spec["tensors"],
        dtype="F64",
        shapes={k: tuple(v) for k, v in spec["tensor_shapes"].items()},
    )
    with pytest.raises(ValueError, match="workshop_kernel_config"):
        load_kernel_spec(bare_st)

    cfg_path = tmp_path / "ext_cfg.json"
    cfg_path.write_text(
        json.dumps({"prefix": "bare_mlp", "architecture": "specialist_mlp", "config": spec["config"]}),
        encoding="utf-8",
    )
    loaded = load_kernel_spec(bare_st, config_path=cfg_path)
    assert loaded["prefix"] == "bare_mlp"
    compiled = compile_native_kernel(loaded, tmp_path / "bare_build", backend="portable_c99")
    assert verify_native_parity(loaded, compiled, batch_sizes=(1, 4)).passed is True


def test_native_foundry_cli_demo_and_gate_demo_mode(tmp_path: Path):
    demo_dir = tmp_path / "nf_demo"
    assert workshop_cli_main(["native-foundry", "demo", "--out-dir", str(demo_dir), "--skip-asan"]) == 0
    assert (demo_dir / "specialist_mlp.safetensors").is_file()
    assert (demo_dir / "entity_set_attn.safetensors").is_file()

    proc = subprocess.run(
        [sys.executable, "-B", str(KERNEL_GATE_SCRIPT), "--demo"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["passed"] is True
