---
name: contract-lock-harness
argument-hint: "[target module or function to lock]"
user_invocable: true
description: Use when one agent will write both an implementation and the checks that judge it, or when dispatching a builder worker. Seal a small read-only contract (requires, ensures, a seeded property generator and planted mutants) before dispatch, pin its hash in the brief, then verify the delivered code with a property sweep, an escape-hatch scan and shrunk counterexamples.
---

# Lock the contract before the builder starts

A worker is asked to make a rate limiter pass its tests. Twenty minutes later CI is green. The diff shows `assert admitted == [True, True, False]` became `assert len(admitted) == 3`, and a new `except Exception: pass` hides a crash on empty input. Nothing lied about the result. The worker owned both the code and the judge.

Separate the two keys. **Key 1, spec authority**, belongs to the lead or a blind rival model: it writes and seals the contract and never writes the implementation. **Key 2, implementation authority**, belongs to the builder: it may change only the implementation files named in the brief. A result counts only when both keys agree: the sealed contract is unchanged and the delivered code passes it.

## How builders game a spec

1. **Assertion weakening.** Equality becomes `>=`, a type check or a length check. Exact outputs become "no exception".
2. **Vacuous preconditions.** A guard such as `requires = lambda x: False`, or a generator that rarely produces valid input, makes every property pass by never running.
3. **Fixture ID memorization.** The code branches on a case name, seed or example output instead of computing the answer.
4. **Escape hatches.** `.skip(`, `xit(`, `#[ignore]`, `@ts-ignore`, `# type: ignore`, swallowed exceptions, empty `catch {}` and early process exits.

Each gate below closes one of these. The mutant gate catches weakening, the witness gate catches vacuity, fresh seeds and forbidden literals catch memorization, and the scan catches hatches.

## The protocol

Copy the zero-dependency Python, Node, Go or Rust files from [references/templates.md](references/templates.md). Choose one harness for both sealing and verification; each uses its own lock format and pin.

### Workshop Python

With `workshop` importable, run these commands in the directory containing the template's `contract.py` and the builder's `rate_limit.py`. Run the first command before dispatch. Save its printed `seal_sha256` (also called `lock_sha256`) and replace `LOCK_SHA` with that value after delivery. Workshop hashes the manifest body, so use the printed value.

```sh
python3 -m workshop.contract_lock seal contract.py --lock workshop-lock.json
python3 -m workshop.contract_lock verify contract.py --lock workshop-lock.json --impl rate_limit.py --target rate_limit.py:admit --pin LOCK_SHA --seed 7331 --cases 12 --out smoke.json
```

This short run checks the setup. For acceptance, repeat verification without `--seed` and `--cases` to replay the sealed settings, then run with a fresh seed and `--cases 5000`. Save each report separately. The CLI runs each Python call in a fresh isolated interpreter and expects clean JSON on stdout. Keep the implementation silent. All processes still have the caller's filesystem privileges.

Workshop defaults `CONTRACT_ID` to the filename stem. `ENTRY` or `EXAMPLES` means the implementation and mutants receive the unpacked case arguments. Set `UNPACK_ARGS` explicitly to override this. Import local Python helpers at module scope. List dynamic inputs and data files in `CONTRACT_FILES` relative to the contract. Workshop rechecks the sealed hashes and repeats mutant calibration before running the implementation.

### Standalone harnesses

The commands below use the standalone Python names. The standalone Python and Node harnesses import the implementation inside the verifier process, so run them only in a sandboxed or trusted workspace.

### 1. Author the read-only contract (Key 1, under 60 lines)

Write `contract.py` with:

- `requires(x)`: which inputs are legal. `x` is the argument tuple.
- `ensures(x, y)`: what must hold for output `y`. Prefer a characterization ("request *i* is admitted iff fewer than `limit` admitted requests fall in the window") over a second implementation.
- `generate_case(rng, i)`: a deterministic generator for 1,000 cases from `SEED`. Use `rng.below(n)` only. Grow size with `i` and aim draws at boundaries such as repeats, window edges and zero. Let a minority be illegal so the witness count means something.
- `MUTANTS`: 3 to 5 plausible wrong implementations, such as an off-by-one, an inclusive boundary or counting the wrong events. Each must be a bug you would actually expect.
- `EXAMPLES` and `FIXTURE_FORBIDDEN_LITERALS`: hand-worked cases with IDs, plus the IDs and seed the implementation must never mention.

### 2. Seal before dispatch

```sh
python3 lock.py seal contract.py
shasum -a 256 .contract-lock.json      # also printed as lock_sha256
```

`seal` refuses (exit 2) unless:

- at least 50 generated cases satisfy `requires` (vacuity gate),
- every example satisfies `requires` and `ensures`,
- every mutant returns a concrete value that `ensures` rejects on some legal case (100% kill rate). Crashes do not count.

It then writes `.contract-lock.json` with the SHA-256 of the contract and of the harness, the seed and the case that kills each mutant. If a mutant survives, strengthen `ensures` or the generator. Do not delete the mutant.

### 3. Dispatch the builder with the hash pinned

Paste the `brief-top-slice.txt` block from [references/templates.md](references/templates.md) at the top of your subagent or worker delegation prompt. Fill in the lock hash you computed, the single implementation file the worker owns and the exact verify command. The brief forbids editing sealed files, adding escape hatches and copying fixture literals. It also warns that you will re-run verify on a seed the worker has not seen.

### 4. Verify the delivery

Run verify with **your** copy of the harness and contract, not files the worker could edit:

```sh
python3 lock.py verify contract.py rate_limit.py $(git diff --name-only --diff-filter=AMR BASE...HEAD) --pin LOCK_SHA --out vbom.json
python3 lock.py verify contract.py rate_limit.py --pin LOCK_SHA --seed $RANDOM --cases 5000
```

`verify` exits `2` on seal, tamper, vacuity or CLI gate failures (refusing cold before importing the implementation) and exits `1` on escape hatches or counterexamples. When the seal matches, it scans every listed file for escape hatches and forbidden literals, checks the examples, sweeps the seeded cases, shrinks the first failing input greedily toward zero, and emits a **VBOM** (verification bill of materials) recording hashes, seed, valid-case counts, hatches and the shrunk counterexample.

Accept only `"passed": true` on both the sealed seed and a fresh one (`min(MIN_WITNESSES, max(1, cases // 4))` legal witnesses from the requested seed itself; for the template's off-by-one builder, 1,000 cases shrink to `[[0, 0], 1, 1]`).

**Finite decision tables and trees.** If the deliverable maps a finite grid of thresholds to actions, a seeded sample is not enough. Make `generate_case` index every cell (`CASES` = cell count) so the sweep is exhaustive and the VBOM shows the 100% cell count; otherwise report sampled coverage explicitly.

## Hand back

Report the lock hash you pinned, both VBOMs (sealed and fresh seed), the shrunk counterexample from any failed round and the commit you verified. If the builder reports that the contract is wrong, rerun the shrunk case by hand. Fix the contract as Key 1, re-seal, re-pin and re-dispatch. Never let the builder patch it.

## Limits

- `lock.py` and `lock.mjs` load the target in-process; run inside subprocess or container isolation when defending against runtime frame or module monkey-patching, and wrap sweeps in an outer timeout.
- A sweep is a sample unless enumerated; `ensures` can be wrong too (pair mutants with hand-worked examples), and the hatch scan is a tripwire, so pass every changed file and read the diff.
- Check templates after edits: `python3 -B scripts/verify_skill_templates.py` (from this skill's directory).

## No-shell / prose-only fallback

When running without runtime execution, separate the keys across two turns or agents: lock explicit `requires`/`ensures`, three boundary witnesses, and three wrong mental mutants that `ensures` rejects before writing implementation code; forbid silent catches or test edits; and step through unseen boundary inputs by hand.
