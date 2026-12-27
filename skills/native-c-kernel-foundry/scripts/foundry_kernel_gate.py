#!/usr/bin/env python3
"""Standalone fail-closed verifier gate for Native C11/Accelerate & C99 specialist kernels.

Compiles a `.safetensors` or `.json` specialist kernel specification (or built-in MLP +
Set-Attention Transformer self-tests) and enforces:
  1. 64-byte cache-line alignment (`weights_mod64 == 0` and `scratch_mod64 == 0`)
  2. `<= 1e-12` float64 parity across `B = 1, 2, 8, 16` + multi-threaded `ThreadPoolExecutor` stress
  3. 20-point hardened `ctypes` FFI & C ABI bounds audit + `<PREFIX>_DISABLE_NATIVE=1` fallback
  4. AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`) 0-error check
  5. Optional microsecond `p50`/`p95`/`p99` latency benchmark

Exits 0 when every gate passes; exits 2 on any safety, parity, alignment, or sanitizer violation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping

_REPO_CANDIDATE = Path(__file__).resolve().parents[3]
if (_REPO_CANDIDATE / "workshop" / "native_kernel_foundry.py").is_file():
    if str(_REPO_CANDIDATE) not in sys.path:
        sys.path.insert(0, str(_REPO_CANDIDATE))

from workshop.native_kernel_foundry import (  # noqa: E402
    DEFAULT_PARITY_ATOL,
    SUPPORTED_KERNEL_BACKENDS,
    audit_ffi_bounds_safety,
    benchmark_native_kernel,
    build_demo_mlp_spec,
    build_demo_set_transformer_spec,
    compile_native_kernel,
    export_spec_to_safetensors,
    load_kernel_spec,
    run_asan_ubsan_check,
    verify_native_parity,
)


def evaluate_kernel_foundry_gate(
    spec: Mapping[str, Any],
    *,
    out_dir: Path | str | None = None,
    backend: str = "auto",
    atol: float = DEFAULT_PARITY_ATOL,
    run_sanitizers: bool = True,
    run_benchmark: bool = True,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Compile and run all Native Kernel Foundry safety, parity, FFI, and sanitizer gates."""
    tmp_ctx = tempfile.TemporaryDirectory(prefix="sw-kernel-gate-") if out_dir is None else None
    try:
        build_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out_dir).resolve()
        build_dir.mkdir(parents=True, exist_ok=True)

        compiled = compile_native_kernel(spec, build_dir, backend=backend)
        parity = verify_native_parity(spec, compiled, atol=atol)
        ffi = audit_ffi_bounds_safety(spec, compiled)
        asan = (
            run_asan_ubsan_check(spec, backend=compiled.backend)
            if run_sanitizers
            else None
        )
        bench = (
            benchmark_native_kernel(
                spec,
                compiled,
                batch_size=batch_size,
                iterations=40,
                warmup=6,
                python_iterations=10,
            )
            if run_benchmark
            else None
        )

        violations: list[str] = []
        violations.extend(parity.violations)
        violations.extend(ffi.violations)
        if asan is not None and not asan.passed:
            violations.extend(asan.violations)

        passed = parity.passed and ffi.passed and (asan.passed if asan is not None else True)
        return {
            "passed": passed,
            "violations": violations,
            "compiled": compiled.to_dict(),
            "parity": parity.to_dict(),
            "ffi_bounds": ffi.to_dict(),
            "sanitizer": asan.to_dict() if asan is not None else None,
            "benchmark": bench.to_dict() if bench is not None else None,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _run_demo_and_self_test(*, self_test: bool = False) -> int:
    with tempfile.TemporaryDirectory(prefix="sw-kernel-demo-") as td:
        root = Path(td)
        mlp_spec = build_demo_mlp_spec()
        st_spec = build_demo_set_transformer_spec()

        mlp_st_path = export_spec_to_safetensors(mlp_spec, root / "mlp.safetensors", dtype="F64")
        st_st_path = export_spec_to_safetensors(st_spec, root / "set_tx.safetensors", dtype="F64")

        mlp_loaded = load_kernel_spec(mlp_st_path)
        st_loaded = load_kernel_spec(st_st_path)

        mlp_report = evaluate_kernel_foundry_gate(
            mlp_loaded,
            out_dir=root / "mlp_build",
            backend="auto",
            run_sanitizers=True,
            run_benchmark=True,
        )
        st_report = evaluate_kernel_foundry_gate(
            st_loaded,
            out_dir=root / "set_tx_build",
            backend="auto",
            run_sanitizers=True,
            run_benchmark=True,
        )

        portable_ok = True
        if self_test:
            port_rep = evaluate_kernel_foundry_gate(
                mlp_loaded,
                out_dir=root / "mlp_c99_build",
                backend="portable_c99",
                run_sanitizers=True,
                run_benchmark=False,
            )
            portable_ok = bool(port_rep["passed"])

        all_passed = bool(mlp_report["passed"] and st_report["passed"] and portable_ok)
        summary = {
            "passed": all_passed,
            "mode": "self_test" if self_test else "demo",
            "specialist_mlp": {
                "passed": mlp_report["passed"],
                "backend": mlp_report["compiled"]["backend"],
                "max_abs_diff": mlp_report["parity"]["max_abs_diff"],
                "ffi_checks": f"{mlp_report['ffi_bounds']['checks_passed']}/{mlp_report['ffi_bounds']['checks_run']}",
                "sanitizer_passed": mlp_report["sanitizer"]["passed"],
                "speedup_p50": mlp_report["benchmark"]["speedup_p50"],
            },
            "set_attention_transformer": {
                "passed": st_report["passed"],
                "backend": st_report["compiled"]["backend"],
                "max_abs_diff": st_report["parity"]["max_abs_diff"],
                "ffi_checks": f"{st_report['ffi_bounds']['checks_passed']}/{st_report['ffi_bounds']['checks_run']}",
                "sanitizer_passed": st_report["sanitizer"]["passed"],
                "speedup_p50": st_report["benchmark"]["speedup_p50"],
            },
            "portable_c99_verified": portable_ok,
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if all_passed else 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fail-closed Native C11/Accelerate & C99 Kernel Foundry gate (exits 2 on any parity/FFI/ASan violation)."
    )
    p.add_argument("--weights", default="", help="Path to .safetensors or .json specialist kernel spec")
    p.add_argument("--config", default="", help="Optional external kernel config JSON when .safetensors has no header config")
    p.add_argument("--backend", choices=SUPPORTED_KERNEL_BACKENDS, default="auto", help="C codegen backend")
    p.add_argument("--out-dir", default="", help="Optional output directory to persist compiled C/dylib/wrapper bundle")
    p.add_argument("--atol", type=float, default=DEFAULT_PARITY_ATOL, help="Maximum allowed float64 abs error")
    p.add_argument("--batch-size", type=int, default=8, help="Batch size for latency benchmark")
    p.add_argument("--skip-asan", action="store_true", help="Skip ASan/UBSan sanitizer compile-and-run check")
    p.add_argument("--benchmark", action="store_true", help="Include microsecond latency & speedup benchmark")
    p.add_argument("--out", default="", help="Optional path to write full JSON gate report")
    p.add_argument("--demo", action="store_true", help="Run built-in MLP + Set-Attention Transformer verification demo")
    p.add_argument("--self-test", action="store_true", help="Run exhaustive native + portable C99 + ASan self-test suite")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.demo or args.self_test:
        return _run_demo_and_self_test(self_test=bool(args.self_test))
    if not args.weights:
        raise SystemExit("error: pass --weights <model.safetensors|spec.json> or --demo / --self-test")

    spec = load_kernel_spec(args.weights, config_path=args.config or None)
    report = evaluate_kernel_foundry_gate(
        spec,
        out_dir=args.out_dir or None,
        backend=args.backend,
        atol=args.atol,
        run_sanitizers=not args.skip_asan,
        run_benchmark=bool(args.benchmark),
        batch_size=args.batch_size,
    )
    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
