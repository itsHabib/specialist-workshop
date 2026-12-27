---
name: native-c-kernel-foundry
argument-hint: "[weights.safetensors | kernel_spec.json] [--backend accelerate_c11|portable_c99]"
user_invocable: true
description: Compile distilled specialist MLPs and permutation-invariant Entity Set-Attention Transformers (from JSON or zero-dep stdlib .safetensors) into 64-byte cache-aligned C11 + Apple Accelerate/NEON or portable ISO C99 shared libraries with <= 1e-12 float64 parity, hardened ctypes FFI bounds checks, ASan/UBSan verification, and 35x-150x CPU speedups.
---

# Distil small specialist networks into verified `< 1 ms` C11/Accelerate & C99 inference kernels

Once a narrow specialist MLP or compact entity Set-Attention Transformer clears post-training quality gates, running inference inside Python or dragging full PyTorch/CUDA runtimes into edge tools wastes `40x–150x` CPU latency and bloats deployment footprints. At the same time, hand-rolled C/FFI kernels routinely introduce silent precision drift (`float32` fast-math divergence), thread-unsafe static scratch buffers, 32-bit `c_int` batch wraparound bugs, or unaligned memory faults.

Always compile and verify native inference kernels through `workshop.native_kernel_foundry` and gate them with `foundry_kernel_gate.py`.

## 1. Run the Executable Native Kernel Gate (`exit 2` on any parity, FFI, or ASan defect)

```sh
# Built-in end-to-end self-test across Specialist MLP + Entity Set-Attention Transformer
python3 skills/native-c-kernel-foundry/scripts/foundry_kernel_gate.py --demo
python3 skills/native-c-kernel-foundry/scripts/foundry_kernel_gate.py --self-test

# Compile, verify <= 1e-12 parity, audit 20 FFI bounds, run ASan/UBSan, and benchmark a .safetensors model
python3 skills/native-c-kernel-foundry/scripts/foundry_kernel_gate.py \
  --weights path/to/specialist.safetensors \
  --backend auto \
  --atol 1e-12 \
  --benchmark \
  --out-dir build/native_kernel
```

`foundry_kernel_gate.py` fails closed (`exit 2`) on:
1. **`PARITY_EXCEEDED_B*` / `THREAD_POOL_PARITY_FAILED`:** Any `float64` absolute discrepancy `> 1e-12` against the pure-Python op-by-op reference across `B = 1, 2, 8, 16` or concurrent `ThreadPoolExecutor` multi-thread calls.
2. **`WEIGHT_ARENA_UNALIGNED` / `SCRATCH_ARENA_UNALIGNED`:** Any C weight or thread-local scratch arena pointer whose address modulo `64` is non-zero (`posix_memalign(&ptr, 64, ...)`).
3. **`FFI_BOUNDS_AUDIT_FAILED`:** Any failure to reject `bool` batch sizes (`True`/`False`), `float` batch sizes, `B <= 0`, `B > 65536`, 32-bit `c_int` wraparound (`(1 << 32) + 1`), `NaN`/`Inf` inputs or weights, mismatched flat buffer lengths, or ABI weight double-count mismatches.
4. **`DISABLE_NATIVE_FALLBACK_FAILED`:** Failure of `<PREFIX>_DISABLE_NATIVE=1` to route seamlessly back to pure-Python reference math with `0.0` drift.
5. **`SANITIZER_COMPILE_FAILED` / `SANITIZER_RUNTIME_ERROR_DETECTED`:** Any AddressSanitizer or UndefinedBehaviorSanitizer (`-fsanitize=address,undefined -fno-omit-frame-pointer`) error across valid and adversarial C ABI calls.

## 2. Closed-Loop CLI Workflow (`python3 -m workshop native-foundry`)

```sh
# 1. Run the built-in MLP & Set-Attention Transformer native foundry demo
python3 -m workshop native-foundry demo --out-dir native_demo/ --backend auto

# 2. Compile a .safetensors or JSON specialist spec into .h + .c + .dylib/.so + hardened ctypes wrapper
python3 -m workshop native-foundry compile model.safetensors --out-dir dist_kernel/ --backend auto

# 3. Run full float64 parity + ThreadPool stress + 20-case FFI bounds + ASan/UBSan audit
python3 -m workshop native-foundry verify model.safetensors --kernel-dir dist_kernel/ --atol 1e-12

# 4. Measure p50 / p95 / p99 microsecond latency and speedup vs pure Python
python3 -m workshop native-foundry benchmark model.safetensors --kernel-dir dist_kernel/ --batch-size 8
```

## 3. Non-Negotiable Kernel Engineering Rules

1. **Zero external weight-loader dependencies:** Use `write_safetensors_bytes` / `read_safetensors_bytes` (`struct.unpack("<Q", ...)` + strict non-overlapping `data_offsets` & finiteness validation) so `.safetensors` artifacts load in pure Python stdlib without PyTorch installed.
2. **Immutable 64-byte weight arena + thread-local 64-byte scratch arenas:** Allocate read-only weights once at `<prefix>_init` via `posix_memalign(&ptr, 64, ...)`, and keep mutable activation buffers inside per-thread `<prefix>_scratch_t*` handles managed via `threading.local()`. Never use global/static mutable C arrays.
3. **Identical closed-form transcendental math:** Keep `gelu_tanh`, `tanh`, `silu`, `relu`, row-max-shifted `softmax`, and `LayerNorm` ($\epsilon = 10^{-5}$) closed-form identical across Python reference, Apple `Accelerate` (`cblas_dgemm` + `vForce` `vvexp`/`vvtanh` + ARM64 NEON `vfmaq_f64`), and portable `-std=c99` so `float64` drift stays around `~10^-15` (`<= 1e-12`).
4. **Hardened `ctypes` FFI boundary:** Enforce `type(B) is int` (`isinstance(True, int)` is `True` in Python—reject `bool` explicitly!), check `1 <= B <= 65536` before `ctypes.c_int(B)` conversion, verify `len(weights) == lib.<prefix>_expected_weight_doubles()`, reject `NaN`/`Inf`, and always wire `<PREFIX>_DISABLE_NATIVE=1` fallback.
