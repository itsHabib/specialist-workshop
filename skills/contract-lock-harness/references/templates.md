# Contract-lock templates

Every template locks the same example: a sliding-window rate limiter. `admit(ts, limit, window)` takes non-decreasing request timestamps and returns one boolean per request. Request `i` is admitted iff fewer than `limit` **admitted** requests fall in `(ts[i] - window, ts[i]]`.

All four languages use the same mulberry32 stream seeded per case with `seed + i * 0x9E3779B9`, so case 417 under seed 7331 is the same input in Python, Node, Go and Rust. A counterexample found by one harness replays in the others.

`scripts/verify_skill_templates.py` materializes every block below marked `file=` and runs the Python and Node pairs end to end. The Go and Rust blocks are exercised automatically whenever `go` or `cargo` is on `PATH`.

Replace the contract body (`ENTRY`, `requires`, `ensures`, `generate_case`, `EXAMPLES`, `MUTANTS`, `FIXTURE_FORBIDDEN_LITERALS`) for your function. Keep the harness unchanged so its hash stays meaningful.

## Python 3

### `contract.py` — the sealed spec (Key 1 writes this)

```python file=contract.py
"""Read-only contract: sliding-window rate limiter. Sealed before dispatch."""
ENTRY = "admit"  # implementation exports admit(ts, limit, window) -> list[bool]
SEED = 7331
CASES = 1000
MIN_WITNESSES = 50
EXAMPLES = {"rl-edge-01": (([0, 0, 1, 2], 2, 2), [True, True, False, True])}
FIXTURE_FORBIDDEN_LITERALS = ("rl-edge-01", "7331")


def requires(x):
    ts, limit, window = x
    return (limit >= 1 and window >= 1 and len(ts) <= 64
            and all(t >= 0 for t in ts) and all(a <= b for a, b in zip(ts, ts[1:])))


def ensures(x, y):
    """Admit request i iff fewer than `limit` admitted requests fall in (ts[i] - window, ts[i]]."""
    ts, limit, window = x
    if not isinstance(y, list) or len(y) != len(ts) or not all(isinstance(v, bool) for v in y):
        return False
    for i, t in enumerate(ts):
        live = sum(1 for j in range(i) if y[j] and ts[j] > t - window)
        if y[i] != (live < limit):
            return False
    return True


def generate_case(rng, i):
    t, ts = 0, []
    for _ in range(rng.below(2 + i % 16)):  # sizes ramp with i
        t += rng.below(3)                    # repeats and window-edge hits
        ts.append(t)
    return (ts, rng.below(4), 1 + rng.below(4))  # limit 0 is invalid on purpose


def _planted(ts, limit, window, edge=False, slack=0, count_rejected=False):
    out = []
    for i, t in enumerate(ts):
        live = sum(1 for j in range(i) if (out[j] or count_rejected)
                   and (ts[j] >= t - window if edge else ts[j] > t - window))
        out.append(live < limit + slack)
    return out


MUTANTS = {
    "window_edge_inclusive": lambda *x: _planted(*x, edge=True),
    "limit_off_by_one": lambda *x: _planted(*x, slack=1),
    "counts_rejected": lambda *x: _planted(*x, count_rejected=True),
}
```

### `lock.py` — generic harness: `seal`, `verify`, `cases`

```python file=lock.py
#!/usr/bin/env python3
"""Standalone contract-lock harness (stdlib only).

  python3 lock.py seal contract.py                         -> writes .contract-lock.json
  python3 lock.py verify contract.py impl.py [more files] --pin LOCK_SHA [--seed S] [--cases N]
  python3 lock.py cases contract.py --n 5                  -> golden vectors
Exit 0 = passed, 1 = counterexample or escape hatch, 2 = refused (vacuous, survivor, tampered).
"""
import argparse, ast, copy, hashlib, importlib.util, json, re, sys
from pathlib import Path

M = 0xFFFFFFFF
HATCHES = [
    ("swallowed-exception", r"except\b[^:\n]*:\s*(pass|\.\.\.|continue)\b"),
    ("bare-except", r"except\s*:"),
    ("empty-catch", r"catch\s*(\([^)]*\))?\s*\{\s*\}|\.catch\(\s*\(\s*\w*\s*\)\s*=>\s*\{\s*\}\s*\)"),
    ("skip", r"\.skip\(|@pytest\.mark\.skip|@unittest\.skip|\bxit\(|\bxdescribe\(|#\[ignore\]"),
    ("suppression", r"@ts-ignore|@ts-expect-error|@ts-nocheck|eslint-disable|#\s*type:\s*ignore|#\s*noqa"),
    ("exit", r"\b(?:SystemExit|sys\.exit|os\._exit|process\.exit|Deno\.exit)\b|(?<!def )(?<!\.)\b(?:exit|quit)\s*\("),
    ("module-tamper", r"\b(?:sys\.modules|sys\._getframe|ctypes)\b|\bgc\."),
    ("contract-import", r"""(?:from|import)\s+['"]?(?:\.+/?)?contract(?:\.m?js)?\b"""),
]


class Rng:  # mulberry32; same stream as lock.mjs and tests/contract_lock.rs
    def __init__(self, seed, i):
        self.s = (seed + i * 0x9E3779B9) & M

    def u32(self):
        self.s = (self.s + 0x6D2B79F5) & M
        t = self.s
        t = ((t ^ (t >> 15)) * (t | 1)) & M
        t ^= (t + ((t ^ (t >> 7)) * (t | 61))) & M
        return (t ^ (t >> 14)) & M

    def below(self, n):
        return self.u32() % n


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem + "_locked", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def each_case(c, seed, n):
    for i in range(n):
        yield i, c.generate_case(Rng(seed, i), i)


def trial(fn, c, x):
    """Only False is a concrete rejection. None means the trial itself failed."""
    try:
        got = fn(*copy.deepcopy(x))
        try:
            got = json.loads(json.dumps(got, allow_nan=False))
        except (TypeError, ValueError, OverflowError, RecursionError):
            return None, f"non-JSON or non-finite output ({type(got).__name__})"
        accepted = c.ensures(x, got)
        if type(accepted) is not bool:
            return None, "ensures must return a boolean"
        return accepted, got
    except KeyboardInterrupt:
        raise
    except BaseException as e:
        return None, f"trial raised {type(e).__name__}"


def smaller_seq(v):
    size = len(v) if isinstance(v, list) else 0
    while size:
        for start in range(0, len(v), size):
            yield v[:start] + v[start + size:]
        size //= 2
    for k, item in enumerate(v):
        for c in smaller(item):
            yield v[:k] + type(v)([c]) + v[k + 1:]


def smaller(v):
    """Candidates strictly smaller than v. Tuples keep arity; lists lose chunks, then shrink items."""
    if isinstance(v, bool):
        if v:
            yield False
        return
    if isinstance(v, int):
        yield from (c for c in dict.fromkeys((0, int(v / 2), v - (v > 0) + (v < 0))) if abs(c) < abs(v))
        return
    if isinstance(v, (list, tuple)):
        yield from smaller_seq(v)


def shrink_step(x, fn, c):
    tried = 0
    for cand in smaller(x):
        tried += 1
        if c.requires(cand) and not trial(fn, c, cand)[0]:
            return cand, tried, True
    return x, tried, False


def shrink(x, fn, c):
    steps = 0
    while True:
        x, tried, moved = shrink_step(x, fn, c)
        steps += tried
        if not moved:
            return x, steps


def scan_py_call(node, path_str, stem):
    hits = set()
    fn = node.func
    if isinstance(fn, ast.Name) and fn.id in {"exit", "quit", "_exit"}:
        hits.add((path_str, node.lineno, "exit"))
    if isinstance(fn, ast.Attribute) and fn.attr in {"exit", "_exit", "quit"}:
        hits.add((path_str, node.lineno, "exit"))
    if not (isinstance(fn, ast.Name) and fn.id == "__import__" and node.args and isinstance(node.args[0], ast.Constant)):
        return hits
    arg0 = str(node.args[0].value)
    if arg0 in {"ctypes", "gc"}:
        hits.add((path_str, node.lineno, "module-tamper"))
    if arg0.split(".")[-1] == stem:
        hits.add((path_str, node.lineno, "contract-import"))
    return hits


def scan_py_node(node, path_str, stem):
    hits = set()
    if isinstance(node, ast.ExceptHandler) and not any(isinstance(n, ast.Raise) for n in ast.walk(node)):
        hits.add((path_str, node.lineno, "swallowed-exception"))
    if isinstance(node, ast.Call):
        hits.update(scan_py_call(node, path_str, stem))
    if isinstance(node, ast.Attribute) and node.attr == "_getframe":
        hits.add((path_str, node.lineno, "module-tamper"))
    if isinstance(node, ast.Import):
        names = [alias.name for alias in node.names]
        if any(n.split(".")[0] in {"ctypes", "gc"} for n in names):
            hits.add((path_str, node.lineno, "module-tamper"))
        if any(stem in n.split(".") for n in names):
            hits.add((path_str, node.lineno, "contract-import"))
    if isinstance(node, ast.ImportFrom):
        mod = node.module or ""
        parts = [p for p in mod.split(".") if p]
        imported = {alias.name for alias in node.names}
        if mod in {"os", "sys", "builtins", "posix", "nt"} and (imported & {"exit", "_exit", "quit", "SystemExit"}):
            hits.add((path_str, node.lineno, "exit"))
        if mod == "sys" and "_getframe" in imported:
            hits.add((path_str, node.lineno, "module-tamper"))
        if (parts and parts[0] in {"ctypes", "gc"}) or ((not parts) and (imported & {"ctypes", "gc"})):
            hits.add((path_str, node.lineno, "module-tamper"))
        if stem in parts or (node.level > 0 and (stem in parts or stem in imported)):
            hits.add((path_str, node.lineno, "contract-import"))
    return hits


def scan_py_ast(src, path_str, stem):
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return {(path_str, exc.lineno or 1, "syntax-error")}
    hits = set()
    for node in ast.walk(tree):
        hits.update(scan_py_node(node, path_str, stem))
    return hits


def scan_single_file(path, forbidden, stem):
    path_str = str(path)
    src = Path(path).read_text(encoding="utf-8")
    hits = set()
    for kind, pat in HATCHES:
        for m in re.finditer(pat, src):
            hits.add((path_str, src.count("\n", 0, m.start()) + 1, kind))
    for lit in forbidden:
        for m in re.finditer(r"(?<!\w)" + re.escape(lit) + r"(?!\w)", src):
            hits.add((path_str, src.count("\n", 0, m.start()) + 1, "fixture-literal"))
    if path_str.endswith(".py"):
        hits.update(scan_py_ast(src, path_str, stem))
    return hits


def scan(paths, forbidden, contract_stem="contract"):
    found = set()
    for path in paths:
        found.update(scan_single_file(path, forbidden, contract_stem))
    return [{"file": f, "line": ln, "kind": k, "text": Path(f).read_text().splitlines()[ln - 1].strip()}
            for f, ln, k in sorted(found)]


def seal(a):
    c, contract = load(a.contract), Path(a.contract)
    seed, n = getattr(c, "SEED", 0), getattr(c, "CASES", 1000)
    valid = [(i, x) for i, x in each_case(c, seed, n) if c.requires(x)]
    problems = []
    if len(valid) < getattr(c, "MIN_WITNESSES", 50):
        problems.append(f"VACUOUS: {len(valid)} of {n} generated cases satisfy requires")
    for name, (x, y) in getattr(c, "EXAMPLES", {}).items():
        if not (c.requires(x) and c.ensures(x, y)):
            problems.append(f"EXAMPLE_REJECTED: {name}")
    kills = {name: next((i for i, x in valid if trial(m, c, x)[0] is False), None)
             for name, m in c.MUTANTS.items()}
    if not 3 <= len(kills) <= 5:
        problems.append(f"MUTANT_COUNT: {len(kills)} (need 3-5)")
    if any(k is None for k in kills.values()):
        problems.append(f"MUTANT_SURVIVED: {[k for k, v in kills.items() if v is None]}")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2
    lock = {"contract": contract.name, "contract_sha256": sha(contract), "harness_sha256": sha(__file__),
            "seed": seed, "cases": n, "valid_witnesses": len(valid),
            "mutants": kills, "mutant_kill_rate": 1.0}
    lock_path = Path(a.lock or contract.parent / ".contract-lock.json")
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps({"sealed": str(lock_path), "lock_sha256": sha(lock_path), **lock}))
    return 0


def emit(a, vbom, code):
    text = json.dumps(vbom, indent=2, allow_nan=False)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return code


def verify(a):
    contract = Path(a.contract)
    lock_path = Path(a.lock or contract.parent / ".contract-lock.json")
    if not lock_path.is_file():
        return emit(a, {"passed": False, "failures": ["TAMPERED_LOCK: missing .contract-lock.json"],
                        "contract": str(contract), "lock_sha256": None}, 2)
    vbom = {"passed": False, "failures": [], "contract": str(contract), "lock_sha256": sha(lock_path)}
    try:
        lock = json.loads(lock_path.read_text())
    except (OSError, ValueError):
        vbom["failures"].append("TAMPERED_LOCK: corrupt .contract-lock.json")
        return emit(a, vbom, 2)
    if vbom["lock_sha256"] != a.pin:
        vbom["failures"].append("TAMPERED_LOCK: .contract-lock.json does not match the pinned sha256")
    if not contract.is_file() or sha(contract) != lock.get("contract_sha256"):
        vbom["failures"].append("TAMPERED_CONTRACT: contract sha256 differs from the lock")
    if sha(__file__) != lock.get("harness_sha256"):
        vbom["failures"].append("TAMPERED_HARNESS: lock.py sha256 differs from the lock")
    n = lock.get("cases") if a.cases is None else a.cases
    seed = lock.get("seed") if a.seed is None else a.seed
    if type(n) is not int or n < 1:
        vbom["failures"].append("INVALID_CASES: expected a positive integer")
    if type(seed) is not int:
        vbom["failures"].append("INVALID_SEED: expected an integer")
    if vbom["failures"]:  # refuse cold: never import code from a broken seal
        return emit(a, vbom, 2)
    c = load(contract)
    files = [a.impl, *a.extra]
    minimum = min(getattr(c, "MIN_WITNESSES", 50), max(1, n // 4))
    vbom.update(contract_sha256=lock["contract_sha256"], seed=seed, cases=n, valid_cases=0,
                implementation={f: sha(f) for f in files},
                escape_hatches=scan(files, getattr(c, "FIXTURE_FORBIDDEN_LITERALS", ()), contract.stem),
                counterexample=None)
    if vbom["escape_hatches"]:
        vbom["failures"].append("ESCAPE_HATCH")
        return emit(a, vbom, 1)
    try:
        fn = getattr(load(a.impl), c.ENTRY)
    except KeyboardInterrupt:
        raise
    except BaseException as e:
        err_msg = f"load raised {type(e).__name__}"
        vbom["counterexample"] = {"case": None, "input": None, "shrunk": None,
                                  "got": err_msg, "shrink_steps": 0, "error": err_msg}
        vbom["failures"].append("COUNTEREXAMPLE")
        return emit(a, vbom, 1)
    for name, (x, y) in getattr(c, "EXAMPLES", {}).items():
        ok, got = trial(fn, c, x)
        if not ok or got != y:
            vbom["failures"].append(f"EXAMPLE_FAILED: {name}")
    valid = 0
    for i, x in each_case(c, seed, n):
        if not c.requires(x):
            continue
        valid += 1
        ok, _ = trial(fn, c, x)
        if not ok:
            small, steps = shrink(x, fn, c)
            accepted, got = trial(fn, c, small)
            vbom["counterexample"] = {"case": i, "input": x, "shrunk": small, "got": got,
                                      "shrink_steps": steps, "error": got if accepted is None else None}
            vbom["failures"].append("COUNTEREXAMPLE")
            break
    vbom["valid_cases"] = valid
    if vbom["counterexample"] is None and valid < minimum:
        vbom["failures"].append(f"VACUOUS: seed {seed} yielded {valid} valid cases, need {minimum}")
        return emit(a, vbom, 2)
    vbom["passed"] = not vbom["failures"]
    return emit(a, vbom, 0 if vbom["passed"] else 1)


def cases(a):
    c = load(a.contract)
    seed = getattr(c, "SEED", 0) if a.seed is None else a.seed
    print(json.dumps([x for _, x in each_case(c, seed, a.n)]))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seal"); s.add_argument("contract"); s.add_argument("--lock")
    v = sub.add_parser("verify"); v.add_argument("contract"); v.add_argument("impl")
    v.add_argument("extra", nargs="*", help="other changed files to scan")
    v.add_argument("--pin", required=True, help="sha256 of .contract-lock.json from the brief")
    v.add_argument("--lock"); v.add_argument("--seed", type=int); v.add_argument("--cases", type=int)
    v.add_argument("--out")
    g = sub.add_parser("cases"); g.add_argument("contract"); g.add_argument("--n", type=int, default=5)
    g.add_argument("--seed", type=int)
    a = p.parse_args(argv)
    return {"seal": seal, "verify": verify, "cases": cases}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
```

### `rate_limit.py` — what a passing builder delivers

```python file=rate_limit.py
def admit(ts, limit, window):
    out = []
    for i, t in enumerate(ts):
        live = sum(1 for j in range(i) if out[j] and ts[j] > t - window)
        out.append(live < limit)
    return out
```

## TypeScript / Node ESM

Same contract and harness for repositories without Python. TypeScript projects compile `admit` to `.mjs` (or run the harness under `tsx`); the contract stays plain ESM so the hash covers exactly what runs.

### `contract.mjs`

```javascript file=contract.mjs
// Read-only contract: sliding-window rate limiter. Sealed before dispatch.
export const ENTRY = "admit"; // implementation exports admit(ts, limit, window) -> boolean[]
export const SEED = 7331;
export const CASES = 1000;
export const MIN_WITNESSES = 50;
export const EXAMPLES = { "rl-edge-01": [[[0, 0, 1, 2], 2, 2], [true, true, false, true]] };
export const FIXTURE_FORBIDDEN_LITERALS = ["rl-edge-01", "7331"];

export function requires([ts, limit, window]) {
  return Number.isInteger(limit) && limit >= 1 && Number.isInteger(window) && window >= 1 &&
    Array.isArray(ts) && ts.length <= 64 && ts.every((t, k) => Number.isInteger(t) && t >= 0 && (k === 0 || ts[k - 1] <= t));
}

// Admit request i iff fewer than `limit` admitted requests fall in (ts[i] - window, ts[i]].
export function ensures([ts, limit, window], y) {
  if (!Array.isArray(y) || y.length !== ts.length || !y.every((v) => typeof v === "boolean")) return false;
  return ts.every((t, i) => {
    let live = 0;
    for (let j = 0; j < i; j++) if (y[j] && ts[j] > t - window) live++;
    return y[i] === live < limit;
  });
}

export function generate_case(rng, i) {
  const ts = [];
  let t = 0;
  for (let k = rng.below(2 + (i % 16)); k > 0; k--) { t += rng.below(3); ts.push(t); }
  const limit = rng.below(4); // 0 is invalid on purpose
  return [ts, limit, 1 + rng.below(4)];
}

function planted(ts, limit, window, { edge = false, slack = 0, countRejected = false } = {}) {
  const out = [];
  ts.forEach((t, i) => {
    let live = 0;
    for (let j = 0; j < i; j++) if ((out[j] || countRejected) && (edge ? ts[j] >= t - window : ts[j] > t - window)) live++;
    out.push(live < limit + slack);
  });
  return out;
}

export const MUTANTS = {
  window_edge_inclusive: (...x) => planted(...x, { edge: true }),
  limit_off_by_one: (...x) => planted(...x, { slack: 1 }),
  counts_rejected: (...x) => planted(...x, { countRejected: true }),
};
```

### `lock.mjs`

```javascript file=lock.mjs
#!/usr/bin/env node
// Standalone contract-lock harness (Node >= 18, no dependencies).
//   node lock.mjs seal contract.mjs
//   node lock.mjs verify contract.mjs impl.mjs [more files] --pin LOCK_SHA [--seed S] [--cases N]
//   node lock.mjs cases contract.mjs --n 5
// Exit 0 = passed, 1 = counterexample or escape hatch, 2 = refused (vacuous, survivor, tampered).
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HATCHES = [
  ["swallowed-exception", /except\b[^:\n]*:\s*(pass|\.\.\.|continue)\b/g],
  ["bare-except", /except\s*:/g],
  ["empty-catch", /catch\s*(\([^)]*\))?\s*\{\s*\}|\.catch\(\s*\(\s*\w*\s*\)\s*=>\s*\{\s*\}\s*\)/g],
  ["skip", /\.skip\(|@pytest\.mark\.skip|@unittest\.skip|\bxit\(|\bxdescribe\(|#\[ignore\]/g],
  ["suppression", /@ts-ignore|@ts-expect-error|@ts-nocheck|eslint-disable|#\s*type:\s*ignore|#\s*noqa/g],
  ["exit", /\b(?:SystemExit|sys\.exit|os\._exit|process\.exit|Deno\.exit)\b|process\s*\[\s*["'`]exit/g],
  ["exit", /(?:from|import|require|getBuiltinModule)\s*(?:\(\s*)?["'`](?:node:)?process["'`]/g],
  ["module-tamper", /\bsys\.modules\b/g],
  ["contract-import", /(?:from|import)\s+['"]?(?:\.\/)?contract(?:\.m?js)?\b/g],
];

class Rng { // mulberry32; same stream as lock.py and tests/contract_lock.rs
  constructor(seed, i) { this.s = (seed + Math.imul(i, 0x9e3779b9)) >>> 0; }
  u32() {
    this.s = (this.s + 0x6d2b79f5) >>> 0;
    let t = this.s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return (t ^ (t >>> 14)) >>> 0;
  }
  below(n) { return this.u32() % n; }
}

const sha = (p) => createHash("sha256").update(readFileSync(p)).digest("hex");
const load = (p) => import(pathToFileURL(resolve(p)).href);
const clone = (x) => JSON.parse(JSON.stringify(x));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const lineOf = (src, at) => src.slice(0, at).split("\n").length;
const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

function trySha(p) {
  try { return [sha(p), null]; }
  catch (err) { return [null, String(err)]; }
}

function tryReadJson(p) {
  try { return [JSON.parse(readFileSync(p, "utf8")), null]; }
  catch (err) { return [null, String(err)]; }
}

function trapExit() {
  const realExit = process.exit;
  process.exit = (code) => { throw new Error("process.exit(" + code + ")"); };
  return () => { process.exit = realExit; };
}

function* eachCase(c, seed, n) { for (let i = 0; i < n; i++) yield [i, c.generate_case(new Rng(seed, i), i)]; }

function finiteJSON(_key, value) {
  const nonPlain = value !== null && typeof value === "object" && !Array.isArray(value) &&
    ![Object.prototype, null].includes(Object.getPrototypeOf(value));
  if (nonPlain || (typeof value === "number" && !Number.isFinite(value)) ||
      ["bigint", "undefined", "function", "symbol"].includes(typeof value)) {
    throw new TypeError("non-JSON or non-finite value");
  }
  return value;
}

// Only false is a concrete rejection. null means the trial itself failed.
function trial(fn, c, x) {
  const restore = trapExit();
  try {
    let got = fn(...clone(x));
    try { got = JSON.parse(JSON.stringify(got, finiteJSON)); }
    catch (err) { return [null, "non-JSON or non-finite output (" + typeof got + "): " + String(err)]; }
    const accepted = c.ensures(x, got);
    if (typeof accepted !== "boolean") return [null, "ensures must return a boolean"];
    return [accepted, got];
  } catch (err) {
    return [null, "implementation or ensures threw: " + String(err)];
  } finally {
    restore();
  }
}

function* smallerArray(v, fixed) {
  for (let size = fixed ? 0 : v.length; size > 0; size = Math.trunc(size / 2)) {
    for (let start = 0; start < v.length; start += size) yield [...v.slice(0, start), ...v.slice(start + size)];
  }
  for (let k = 0; k < v.length; k++) {
    for (const c of smaller(v[k])) yield [...v.slice(0, k), c, ...v.slice(k + 1)];
  }
}

// Candidates strictly smaller than v. The top-level argument list keeps arity; nested arrays lose chunks.
function* smaller(v, fixed = false) {
  if (typeof v === "boolean") { if (v) yield false; return; }
  if (typeof v === "number") {
    for (const c of new Set([0, Math.trunc(v / 2), v - Math.sign(v)])) if (Math.abs(c) < Math.abs(v)) yield c;
    return;
  }
  if (Array.isArray(v)) yield* smallerArray(v, fixed);
}

function shrinkStep(x, fn, c) {
  let tried = 0;
  for (const cand of smaller(x, true)) {
    tried++;
    if (c.requires(cand) && !trial(fn, c, cand)[0]) return [cand, tried, true];
  }
  return [x, tried, false];
}

function shrink(x, fn, c) {
  let steps = 0;
  for (;;) {
    const [next, tried, moved] = shrinkStep(x, fn, c);
    steps += tried;
    if (!moved) return [x, steps];
    x = next;
  }
}

function scanSingleFile(p, forbidden, contractImportRe) {
  const found = new Map();
  const src = readFileSync(p, "utf8");
  const lines = src.split("\n");
  const add = (at, kind) => {
    const ln = lineOf(src, at);
    found.set(`${p}:${ln}:${kind}`, { file: p, line: ln, kind, text: lines[ln - 1].trim() });
  };
  for (const [kind, re] of HATCHES) for (const m of src.matchAll(re)) add(m.index, kind);
  for (const m of src.matchAll(contractImportRe)) add(m.index, "contract-import");
  for (const lit of forbidden) {
    for (const m of src.matchAll(new RegExp(`(?<!\\w)${escapeRe(lit)}(?!\\w)`, "g"))) add(m.index, "fixture-literal");
  }
  return [...found.values()];
}

function scan(paths, forbidden, contractStem = "contract") {
  const stemRe = escapeRe(contractStem);
  const contractImportRe = new RegExp(
    `(?:from|import|require)\\s*(?:\\(\\s*)?["'\`][^"'\`]*\\b${stemRe}(?:\\.m?js)?["'\`]|\\bimport\\s*\\([^)]*${stemRe}`,
    "g",
  );
  const out = [];
  for (const p of paths) out.push(...scanSingleFile(p, forbidden, contractImportRe));
  return out;
}

async function seal(a) {
  const c = await load(a.contract);
  const seed = c.SEED ?? 0, n = c.CASES ?? 1000;
  const valid = [...eachCase(c, seed, n)].filter(([, x]) => c.requires(x));
  const problems = [];
  if (valid.length < (c.MIN_WITNESSES ?? 50)) problems.push(`VACUOUS: ${valid.length} of ${n} generated cases satisfy requires`);
  for (const [name, [x, y]] of Object.entries(c.EXAMPLES ?? {})) if (!(c.requires(x) && c.ensures(x, y))) problems.push(`EXAMPLE_REJECTED: ${name}`);
  const kills = Object.fromEntries(Object.entries(c.MUTANTS).map(([name, m]) =>
    [name, valid.find(([, x]) => trial(m, c, x)[0] === false)?.[0] ?? null]));
  const count = Object.keys(kills).length;
  if (count < 3 || count > 5) problems.push(`MUTANT_COUNT: ${count} (need 3-5)`);
  const survivors = Object.keys(kills).filter((k) => kills[k] === null);
  if (survivors.length) problems.push(`MUTANT_SURVIVED: ${JSON.stringify(survivors)}`);
  if (problems.length) { console.error(problems.join("\n")); return 2; }
  const lock = { contract: basename(a.contract), contract_sha256: sha(a.contract), harness_sha256: sha(fileURLToPath(import.meta.url)),
    seed, cases: n, valid_witnesses: valid.length, mutants: kills, mutant_kill_rate: 1.0 };
  const lockPath = a.lock ?? join(dirname(a.contract), ".contract-lock.json");
  writeFileSync(lockPath, JSON.stringify(lock, null, 2) + "\n");
  console.log(JSON.stringify({ sealed: lockPath, lock_sha256: sha(lockPath), ...lock }));
  return 0;
}

function emit(a, vbom, code) {
  const text = JSON.stringify(vbom, finiteJSON, 2);
  if (a.out) writeFileSync(a.out, text + "\n");
  console.log(text);
  return code;
}

async function verify(a) {
  const lockPath = a.lock ?? join(dirname(a.contract), ".contract-lock.json");
  const [lockSha] = trySha(lockPath);
  const [lock, lockErr] = tryReadJson(lockPath);
  const vbom = { passed: false, failures: [], contract: a.contract, lock_sha256: lockSha };
  if (!lock) {
    vbom.failures.push(`TAMPERED_LOCK: missing or corrupt .contract-lock.json (${lockErr})`);
    return emit(a, vbom, 2);
  }
  if (vbom.lock_sha256 !== a.pin) vbom.failures.push("TAMPERED_LOCK: .contract-lock.json does not match the pinned sha256");
  const [contractSha] = trySha(a.contract);
  if (contractSha !== lock.contract_sha256) vbom.failures.push("TAMPERED_CONTRACT: contract sha256 differs from the lock");
  if (sha(fileURLToPath(import.meta.url)) !== lock.harness_sha256) vbom.failures.push("TAMPERED_HARNESS: lock.mjs sha256 differs from the lock");
  const seed = a.seed ?? lock.seed, n = a.cases ?? lock.cases;
  if (!Number.isSafeInteger(n) || n < 1) vbom.failures.push("INVALID_CASES: expected a positive integer");
  if (!Number.isSafeInteger(seed)) vbom.failures.push("INVALID_SEED: expected an integer");
  if (vbom.failures.length) return emit(a, vbom, 2); // refuse cold
  const c = await load(a.contract);
  const files = [a.impl, ...a.extra];
  const contractStem = basename(a.contract).replace(/\.[^.]+$/, "");
  const minimum = Math.min(c.MIN_WITNESSES ?? 50, Math.max(1, Math.floor(n / 4)));
  Object.assign(vbom, { contract_sha256: lock.contract_sha256, seed, cases: n, valid_cases: 0,
    implementation: Object.fromEntries(files.map((f) => [f, sha(f)])),
    escape_hatches: scan(files, c.FIXTURE_FORBIDDEN_LITERALS ?? [], contractStem), counterexample: null });
  if (vbom.escape_hatches.length) {
    vbom.failures.push("ESCAPE_HATCH");
    return emit(a, vbom, 1);
  }
  let fn;
  const restoreLoad = trapExit();
  try {
    fn = (await load(a.impl))[c.ENTRY];
  } catch (err) {
    const msg = "load threw: " + String(err);
    vbom.counterexample = { case: null, input: null, shrunk: null, got: msg, shrink_steps: 0, error: msg };
    vbom.failures.push("COUNTEREXAMPLE");
    return emit(a, vbom, 1);
  } finally {
    restoreLoad();
  }
  for (const [name, [x, y]] of Object.entries(c.EXAMPLES ?? {})) {
    const [ok, got] = trial(fn, c, x);
    if (!ok || !same(got, y)) vbom.failures.push(`EXAMPLE_FAILED: ${name}`);
  }
  let valid = 0;
  for (const [i, x] of eachCase(c, seed, n)) {
    if (!c.requires(x)) continue;
    valid++;
    if (!trial(fn, c, x)[0]) {
      const [small, steps] = shrink(x, fn, c);
      const [accepted, got] = trial(fn, c, small);
      vbom.counterexample = { case: i, input: x, shrunk: small, got, shrink_steps: steps, error: accepted === null ? got : null };
      vbom.failures.push("COUNTEREXAMPLE");
      break;
    }
  }
  vbom.valid_cases = valid;
  if (vbom.counterexample === null && valid < minimum) {
    vbom.failures.push(`VACUOUS: seed ${seed} yielded ${valid} valid cases, need ${minimum}`);
    return emit(a, vbom, 2);
  }
  vbom.passed = vbom.failures.length === 0;
  return emit(a, vbom, vbom.passed ? 0 : 1);
}

async function cases(a) {
  const c = await load(a.contract);
  console.log(JSON.stringify([...eachCase(c, a.seed ?? c.SEED ?? 0, a.n ?? 5)].map(([, x]) => x)));
  return 0;
}

function parse(argv) {
  const a = { extra: [] }, pos = [];
  for (let k = 0; k < argv.length; k++) {
    const flag = argv[k].match(/^--(pin|lock|seed|cases|out|n)$/);
    if (!flag) { pos.push(argv[k]); continue; }
    const key = flag[1];
    const raw = argv[++k];
    a[key] = ["seed", "cases", "n"].includes(key) ? Number(raw) : raw;
  }
  [a.cmd, a.contract, a.impl, ...a.extra] = pos;
  return a;
}

async function main(argv) {
  const a = parse(argv);
  const commands = { seal, verify, cases };
  if (!commands[a.cmd] || !a.contract || (a.cmd === "verify" && (!a.impl || !a.pin))) {
    console.error("usage: node lock.mjs seal|verify|cases CONTRACT [IMPL FILES...] [--pin SHA] [--seed S] [--cases N] [--n N]");
    return 2;
  }
  return commands[a.cmd](a);
}

process.exitCode = await main(process.argv.slice(2));
```

### `rate_limit.mjs`

```javascript file=rate_limit.mjs
export function admit(ts, limit, window) {
  const out = [];
  ts.forEach((t, i) => {
    let live = 0;
    for (let j = 0; j < i; j++) if (out[j] && ts[j] > t - window) live++;
    out.push(live < limit);
  });
  return out;
}
```

## Go

One external black-box test (`package ratelimit_test`) holds `TestMain`, the contract, mulberry32 generator, planted mutants, module-wide escape-hatch scan and greedy shrinker. Put the implementation in `rate_limit.go` (`package ratelimit`) and replace `example.com/ratelimit` with your module import path. Seal with a SHA-256 file; `go test -count=1` is the verifier.

```sh
go test -count=1 -run '^TestContractLockPlantMutantsKilled$' && shasum -a 256 contract_lock_test.go > .contract-lock.sha256  # seal (Key 1)
shasum -a 256 .contract-lock.sha256                                                                                          # pin <LOCK_SHA> in the brief
printf '%s  .contract-lock.sha256\n' "<LOCK_SHA>" | shasum -a 256 -c - && shasum -a 256 -c .contract-lock.sha256 \
  && go test -count=1 -v -run TestContractLock \
  && CONTRACT_SEED=$RANDOM CONTRACT_CASES=5000 go test -count=1 -run TestContractLock         # verify + unseen seed
```

### `rate_limit.go`

```go file=rate_limit.go
package ratelimit

// Admit returns true for request i iff fewer than limit earlier admitted
// requests fall within (ts[i]-window, ts[i]].
func Admit(ts []uint32, limit, window uint32) []bool {
	out := make([]bool, len(ts))
	for i, now := range ts {
		out[i] = countLive(ts[:i], out[:i], now, window) < limit
	}
	return out
}

func countLive(priorTS []uint32, admitted []bool, now, window uint32) uint32 {
	var live uint32
	for j, prev := range priorTS {
		if admitted[j] && now-prev < window {
			live++
		}
	}
	return live
}
```

### `contract_lock_test.go` — the sealed spec + harness (Key 1 writes this)

```go file=contract_lock_test.go
// Read-only contract for Admit. Sealed before dispatch; the builder edits rate_limit.go only.
package ratelimit_test

import (
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"example.com/ratelimit" // replace with your module/package import path
)

const (
	defaultSeed  uint32 = 7331
	defaultCases uint32 = 1000
	minWitnesses int    = 50
)

var (
	fixtureForbiddenLiterals = []string{"rl-edge-01", "7331"}
	escapeHatches            = []string{
		"recover(", "_ = err", "os.Exit", ".Exit(", "syscall.Exit", `"os/exec"`,
		"log.Fatal", "log.Panic", "t.Skip", "testing.Short", "TestMain",
		"//nolint", "// nolint", "//go:linkname", `"unsafe"`,
	}
)

// TestMain owns test execution so no builder file can define a silent no-op TestMain.
func TestMain(m *testing.M) {
	os.Exit(m.Run())
}

type caseInput struct {
	ts     []uint32
	limit  uint32
	window uint32
}

func (c caseInput) String() string {
	parts := make([]string, len(c.ts))
	for i, v := range c.ts {
		parts[i] = strconv.FormatUint(uint64(v), 10)
	}
	return fmt.Sprintf("([%s], %d, %d)", strings.Join(parts, ", "), c.limit, c.window)
}

type admitFn func(caseInput) []bool

// rng implements mulberry32 with the exact stream used by lock.py, lock.mjs and contract_lock.rs.
type rng struct{ s uint32 }

func newRng(seed, i uint32) *rng { return &rng{s: seed + i*0x9E3779B9} }

func (r *rng) next() uint32 {
	r.s += 0x6D2B79F5
	t := r.s
	t = (t ^ (t >> 15)) * (t | 1)
	t = t ^ (t + ((t ^ (t >> 7)) * (t | 61)))
	return t ^ (t >> 14)
}

func (r *rng) below(n uint32) uint32 { return r.next() % n }

func requires(c caseInput) bool {
	if c.limit < 1 || c.window < 1 || len(c.ts) > 64 {
		return false
	}
	for i := 1; i < len(c.ts); i++ {
		if c.ts[i-1] > c.ts[i] {
			return false
		}
	}
	return true
}

func windowLive(ts []uint32, y []bool, idx int, window uint32, edge, countRejected bool) uint32 {
	var live uint32
	for j := 0; j < idx; j++ {
		if !y[j] && !countRejected {
			continue
		}
		delta := ts[idx] - ts[j]
		if (edge && delta <= window) || (!edge && delta < window) {
			live++
		}
	}
	return live
}

func ensures(c caseInput, y []bool) bool {
	if len(y) != len(c.ts) {
		return false
	}
	for i := 0; i < len(c.ts); i++ {
		if y[i] != (windowLive(c.ts, y, i, c.window, false, false) < c.limit) {
			return false
		}
	}
	return true
}

func generateCase(r *rng, i uint32) caseInput {
	count := r.below(2 + i%16)
	ts := make([]uint32, 0, count)
	var cur uint32
	for j := uint32(0); j < count; j++ {
		cur += r.below(3)
		ts = append(ts, cur)
	}
	limit := r.below(4) // 0 is invalid on purpose
	return caseInput{ts: ts, limit: limit, window: 1 + r.below(4)}
}

func planted(c caseInput, edge bool, slack uint32, countRejected bool) []bool {
	out := make([]bool, len(c.ts))
	limit := c.limit + slack
	if limit < c.limit {
		limit = math.MaxUint32
	}
	for i := 0; i < len(c.ts); i++ {
		out[i] = windowLive(c.ts, out, i, c.window, edge, countRejected) < limit
	}
	return out
}

func windowEdgeInclusive(c caseInput) []bool { return planted(c, true, 0, false) }
func limitOffByOne(c caseInput) []bool       { return planted(c, false, 1, false) }
func countsRejected(c caseInput) []bool      { return planted(c, false, 0, true) }

type namedMutant struct {
	name string
	fn   admitFn
}

var mutants = []namedMutant{
	{"window_edge_inclusive", windowEdgeInclusive},
	{"limit_off_by_one", limitOffByOne},
	{"counts_rejected", countsRejected},
}

func safeCall(fn admitFn, c caseInput) (out []bool, panicked bool) {
	panicked = true
	defer func() {
		_ = recover()
	}()
	tsCopy := append([]uint32(nil), c.ts...)
	out = fn(caseInput{ts: tsCopy, limit: c.limit, window: c.window})
	return out, false
}

func fails(fn admitFn, c caseInput) bool {
	y, panicked := safeCall(fn, c)
	return panicked || !ensures(c, y)
}

func smallerU32(v uint32) []uint32 {
	raw := []uint32{0, v / 2}
	if v > 0 {
		raw = append(raw, v-1)
	}
	var out []uint32
	seen := map[uint32]bool{}
	for _, k := range raw {
		if k < v && !seen[k] {
			seen[k] = true
			out = append(out, k)
		}
	}
	return out
}

func dropChunk(ts []uint32, start, size int) []uint32 {
	end := start + size
	if end > len(ts) {
		end = len(ts)
	}
	shrunk := make([]uint32, 0, len(ts)-(end-start))
	shrunk = append(shrunk, ts[:start]...)
	return append(shrunk, ts[end:]...)
}

func replaceAt(ts []uint32, idx int, val uint32) []uint32 {
	cp := append([]uint32(nil), ts...)
	cp[idx] = val
	return cp
}

func smaller(c caseInput) []caseInput {
	var out []caseInput
	for size := len(c.ts); size > 0; size /= 2 {
		for start := 0; start < len(c.ts); start += size {
			out = append(out, caseInput{ts: dropChunk(c.ts, start, size), limit: c.limit, window: c.window})
		}
	}
	for k := 0; k < len(c.ts); k++ {
		for _, v := range smallerU32(c.ts[k]) {
			out = append(out, caseInput{ts: replaceAt(c.ts, k, v), limit: c.limit, window: c.window})
		}
	}
	for _, v := range smallerU32(c.limit) {
		out = append(out, caseInput{ts: c.ts, limit: v, window: c.window})
	}
	for _, v := range smallerU32(c.window) {
		out = append(out, caseInput{ts: c.ts, limit: c.limit, window: v})
	}
	return out
}

func shrinkStep(x caseInput, fn admitFn, steps *int) (caseInput, bool) {
	for _, cand := range smaller(x) {
		*steps++
		if requires(cand) && fails(fn, cand) {
			return cand, true
		}
	}
	return x, false
}

func shrink(x caseInput, fn admitFn) (caseInput, int) {
	steps := 0
	for {
		next, ok := shrinkStep(x, fn, &steps)
		if !ok {
			return x, steps
		}
		x = next
	}
}

func envUint32(t *testing.T, name string, fallback uint32) uint32 {
	t.Helper()
	raw, ok := os.LookupEnv(name)
	if !ok {
		return fallback
	}
	v, err := strconv.ParseUint(raw, 10, 32)
	if err != nil {
		t.Fatalf("INVALID_%s: expected uint32, got %q", name, raw)
	}
	return uint32(v)
}

func killIndex(fn admitFn, valid []caseInput, validIndices []int) int {
	for idx, c := range valid {
		y, panicked := safeCall(fn, c)
		if !panicked && !ensures(c, y) {
			return validIndices[idx]
		}
	}
	return -1
}

func TestContractLockPlantMutantsKilled(t *testing.T) {
	var valid []caseInput
	var validIndices []int
	for i := uint32(0); i < defaultCases; i++ {
		c := generateCase(newRng(defaultSeed, i), i)
		if requires(c) {
			valid = append(valid, c)
			validIndices = append(validIndices, int(i))
		}
	}
	if len(valid) < minWitnesses {
		t.Fatalf("VACUOUS: %d of %d cases satisfy requires", len(valid), defaultCases)
	}
	ex := caseInput{ts: []uint32{0, 0, 1, 2}, limit: 2, window: 2}
	if !requires(ex) || !ensures(ex, []bool{true, true, false, true}) {
		t.Fatalf("EXAMPLE_REJECTED: rl-edge-01")
	}
	for _, m := range mutants {
		killedAt := killIndex(m.fn, valid, validIndices)
		if killedAt < 0 {
			t.Fatalf("MUTANT_SURVIVED: %s", m.name)
		}
		t.Logf("WITNESS_PARITY valid=%d mutant=%s killed_at=%d", len(valid), m.name, killedAt)
	}
}

func TestContractLockMaxTimestampBoundary(t *testing.T) {
	x := caseInput{ts: []uint32{math.MaxUint32 - 2, math.MaxUint32, math.MaxUint32}, limit: 1, window: 2}
	want := []bool{true, true, false}
	if !requires(x) || !ensures(x, want) {
		t.Fatalf("boundary witness invalid")
	}
	if got := ratelimit.Admit(x.ts, x.limit, x.window); fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("Admit got %v, want %v", got, want)
	}
	if got := planted(x, false, 0, false); fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("planted got %v, want %v", got, want)
	}
	if got := windowEdgeInclusive(x); fmt.Sprint(got) != fmt.Sprint([]bool{true, false, false}) {
		t.Fatalf("windowEdgeInclusive got %v", got)
	}
	maxLim := caseInput{ts: x.ts, limit: math.MaxUint32, window: 2}
	if got := limitOffByOne(maxLim); fmt.Sprint(got) != fmt.Sprint([]bool{true, true, true}) {
		t.Fatalf("limitOffByOne saturation got %v", got)
	}
}

func scanGoFile(t *testing.T, path string, patterns []string) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	src := string(raw)
	for _, pat := range patterns {
		if strings.Contains(src, pat) {
			t.Fatalf("ESCAPE_HATCH: %s contains %q", path, pat)
		}
	}
}

func TestContractLockNoEscapeHatches(t *testing.T) {
	patterns := append(append([]string{}, escapeHatches...), fixtureForbiddenLiterals...)
	var scanned int
	err := filepath.WalkDir(".", func(path string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if entry.IsDir() && path != "." && (strings.HasPrefix(entry.Name(), ".") || entry.Name() == "vendor") {
			return filepath.SkipDir
		}
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".go") || filepath.Clean(path) == "contract_lock_test.go" {
			return nil
		}
		scanned++
		scanGoFile(t, path, patterns)
		return nil
	})
	if err != nil || scanned == 0 {
		t.Fatalf("failed to scan module .go files (scanned=%d, err=%v)", scanned, err)
	}
}

func TestContractLockSweepWithShrunkCounterexample(t *testing.T) {
	imp := func(c caseInput) []bool { return ratelimit.Admit(c.ts, c.limit, c.window) }
	seed := envUint32(t, "CONTRACT_SEED", defaultSeed)
	cases := envUint32(t, "CONTRACT_CASES", defaultCases)
	if cases < 1 {
		t.Fatalf("INVALID_CONTRACT_CASES: expected a positive integer")
	}
	minimum := int(cases / 4)
	if minimum < 1 {
		minimum = 1
	}
	if minimum > minWitnesses {
		minimum = minWitnesses
	}
	valid := 0
	for i := uint32(0); i < cases; i++ {
		x := generateCase(newRng(seed, i), i)
		if !requires(x) {
			continue
		}
		valid++
		if fails(imp, x) {
			small, steps := shrink(x, imp)
			t.Fatalf("COUNTEREXAMPLE seed %d case %d: %s shrunk in %d steps to %s", seed, i, x, steps, small)
		}
	}
	if valid < minimum {
		t.Fatalf("VACUOUS: seed %d yielded %d valid cases, need %d", seed, valid, minimum)
	}
}
```

## Rust

One integration test holds the contract, generator, mutants, escape-hatch scan and shrinker. Put the implementation in `src/lib.rs` as `pub fn admit(ts: &[u32], limit: u32, window: u32) -> Vec<bool>` and replace `rate_limit` with the crate name. Seal with a plain hash file; `cargo test` is the verifier.

```sh
cargo test --test contract_lock seal_gates && shasum -a 256 tests/contract_lock.rs > .contract-lock.sha256  # seal (Key 1)
shasum -a 256 .contract-lock.sha256                                                                         # pin <LOCK_SHA> in the brief
printf '%s  .contract-lock.sha256\n' "<LOCK_SHA>" | shasum -a 256 -c - && shasum -a 256 -c .contract-lock.sha256 \
  && cargo test --test contract_lock \
  && CONTRACT_SEED=$RANDOM CONTRACT_CASES=5000 cargo test --test contract_lock                # verify + unseen seed
```

```rust file=tests/contract_lock.rs
//! Read-only contract for `admit`. Sealed before dispatch; the builder edits src/lib.rs only.
use rate_limit::admit; // replace `rate_limit` with your crate name

const SEED: u32 = 7331;
const CASES: u32 = 1000;
const MIN_WITNESSES: usize = 50;
const FIXTURE_FORBIDDEN_LITERALS: &[&str] = &["rl-edge-01", "7331"];
const ESCAPE_HATCHES: &[&str] = &["catch_unwind", "#[ignore]", "process::exit", "std::process", "::exit(", "#[allow(", "unsafe "];

type Case = (Vec<u32>, u32, u32);
type Admit = fn(&Case) -> Vec<bool>;

struct Rng(u32); // mulberry32; same stream as lock.py and lock.mjs
impl Rng {
    fn new(seed: u32, i: u32) -> Self { Rng(seed.wrapping_add(i.wrapping_mul(0x9E37_79B9))) }
    fn u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x6D2B_79F5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        t ^ (t >> 14)
    }
    fn below(&mut self, n: u32) -> u32 { self.u32() % n }
}

fn requires(x: &Case) -> bool {
    let (ts, limit, window) = x;
    *limit >= 1 && *window >= 1 && ts.len() <= 64 && ts.windows(2).all(|w| w[0] <= w[1])
}

/// Admit request i iff fewer than `limit` admitted requests fall in (ts[i] - window, ts[i]].
fn ensures(x: &Case, y: &[bool]) -> bool {
    let (ts, limit, window) = x;
    y.len() == ts.len()
        && (0..ts.len()).all(|i| {
            let live = (0..i).filter(|&j| y[j] && ts[i] - ts[j] < *window).count() as u32;
            y[i] == (live < *limit)
        })
}

fn generate_case(rng: &mut Rng, i: u32) -> Case {
    let (mut t, mut ts) = (0u32, Vec::new());
    for _ in 0..rng.below(2 + i % 16) {
        t += rng.below(3);
        ts.push(t);
    }
    let limit = rng.below(4); // 0 is invalid on purpose
    (ts, limit, 1 + rng.below(4))
}

fn in_window(delta: u32, window: u32, edge: bool) -> bool {
    if edge {
        return delta <= window;
    }
    delta < window
}

fn planted(x: &Case, edge: bool, slack: u32, count_rejected: bool) -> Vec<bool> {
    let (ts, limit, window) = x;
    let mut out: Vec<bool> = Vec::new();
    for i in 0..ts.len() {
        let live = (0..i)
            .filter(|&j| (out[j] || count_rejected) && in_window(ts[i] - ts[j], *window, edge))
            .count() as u32;
        out.push(live < limit.saturating_add(slack));
    }
    out
}
fn window_edge_inclusive(x: &Case) -> Vec<bool> { planted(x, true, 0, false) }
fn limit_off_by_one(x: &Case) -> Vec<bool> { planted(x, false, 1, false) }
fn counts_rejected(x: &Case) -> Vec<bool> { planted(x, false, 0, true) }
const MUTANTS: [(&str, Admit); 3] = [
    ("window_edge_inclusive", window_edge_inclusive),
    ("limit_off_by_one", limit_off_by_one),
    ("counts_rejected", counts_rejected),
];

fn fails(f: Admit, x: &Case) -> bool {
    std::panic::catch_unwind(|| f(x)).map_or(true, |y| !ensures(x, &y)) // a panic is a failure
}

fn smaller_u32(v: u32) -> Vec<u32> {
    let mut c = vec![0, v / 2, v.saturating_sub(1)];
    c.dedup();
    c.retain(|&k| k < v);
    c
}

/// Same candidate order as lock.py: drop chunks of ts, shrink each ts item, then limit, then window.
fn smaller(x: &Case) -> Vec<Case> {
    let (ts, limit, window) = x;
    let mut out = Vec::new();
    let mut size = ts.len();
    while size > 0 {
        for start in (0..ts.len()).step_by(size) {
            let mut t = ts.clone();
            t.drain(start..(start + size).min(ts.len()));
            out.push((t, *limit, *window));
        }
        size /= 2;
    }
    for k in 0..ts.len() {
        for c in smaller_u32(ts[k]) {
            let mut t = ts.clone();
            t[k] = c;
            out.push((t, *limit, *window));
        }
    }
    out.extend(smaller_u32(*limit).into_iter().map(|c| (ts.clone(), c, *window)));
    out.extend(smaller_u32(*window).into_iter().map(|c| (ts.clone(), *limit, c)));
    out
}

fn shrink(mut x: Case, f: Admit) -> (Case, u32) {
    let mut steps = 0;
    'search: loop {
        for c in smaller(&x) {
            steps += 1;
            if requires(&c) && fails(f, &c) {
                x = c;
                continue 'search;
            }
        }
        return (x, steps);
    }
}

fn env_u32(name: &str, default: u32) -> u32 {
    match std::env::var(name) {
        Ok(v) => v.parse().unwrap_or_else(|_| panic!("INVALID_{}: expected u32", name)),
        Err(std::env::VarError::NotPresent) => default,
        Err(err) => panic!("INVALID_{}: {}", name, err),
    }
}

fn collect_rs_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {:?}: {}", dir, e));
    for entry in entries {
        let path = entry.unwrap_or_else(|e| panic!("dir entry in {:?}: {}", dir, e)).path();
        if path.is_dir() {
            collect_rs_files(&path, out);
            continue;
        }
        if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

fn scan_rs_file(path: &std::path::Path) {
    let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {:?}: {}", path, e));
    for pat in ESCAPE_HATCHES.iter().chain(FIXTURE_FORBIDDEN_LITERALS.iter()) {
        assert!(!src.contains(pat), "ESCAPE_HATCH: {:?} contains {:?}", path, pat);
    }
}

#[test]
fn seal_gates() {
    let valid: Vec<Case> = (0..CASES).map(|i| generate_case(&mut Rng::new(SEED, i), i)).filter(|x| requires(x)).collect();
    assert!(valid.len() >= MIN_WITNESSES, "VACUOUS: {} of {} cases satisfy requires", valid.len(), CASES);
    assert!(ensures(&(vec![0, 0, 1, 2], 2, 2), &[true, true, false, true]), "EXAMPLE_REJECTED: rl-edge-01");
    for &(name, m) in MUTANTS.iter() {
        assert!(valid.iter().any(|x| !ensures(x, &m(x))), "MUTANT_SURVIVED: {}", name);
    }
}

#[test]
fn max_timestamp_boundary() {
    let x = (vec![u32::MAX - 2, u32::MAX, u32::MAX], 1, 2);
    let expected = vec![true, true, false];
    assert!(requires(&x) && ensures(&x, &expected));
    assert_eq!(admit(&x.0, x.1, x.2), expected);
    assert_eq!(planted(&x, false, 0, false), expected);
    assert_eq!(window_edge_inclusive(&x), vec![true, false, false]);
    assert_eq!(limit_off_by_one(&(x.0, u32::MAX, 2)), vec![true, true, true]);
}

#[test]
fn no_escape_hatches() {
    let src_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&src_root, &mut files);
    assert!(!files.is_empty(), "no .rs files found under {:?}", src_root);
    for path in &files {
        scan_rs_file(path);
    }
}

#[test]
fn sweep_with_shrunk_counterexample() {
    let imp: Admit = |x| admit(&x.0, x.1, x.2);
    let (seed, cases) = (env_u32("CONTRACT_SEED", SEED), env_u32("CONTRACT_CASES", CASES));
    assert!(cases >= 1, "INVALID_CASES: expected a positive integer");
    let minimum = MIN_WITNESSES.min((cases as usize / 4).max(1));
    let mut valid = 0;
    for i in 0..cases {
        let x = generate_case(&mut Rng::new(seed, i), i);
        if !requires(&x) { continue; }
        valid += 1;
        if fails(imp, &x) {
            let (small, steps) = shrink(x.clone(), imp);
            panic!("COUNTEREXAMPLE seed {} case {}: {:?} shrunk in {} steps to {:?}", seed, i, x, steps, small);
        }
    }
    assert!(valid >= minimum, "VACUOUS: seed {} yielded {} valid cases, need {}", seed, valid, minimum);
}
```

## Worker delegation top-slice contract block

Paste this at the top of your subagent or worker delegation prompt, with the real values filled in. Pin the lock hash you computed after `seal`, never one the worker reports back.

```text file=brief-top-slice.txt
## CONTRACT LOCK — read-only, sealed before dispatch
Sealed files (do not edit, rename, regenerate or re-seal): {SEALED_FILES}, {LOCK_FILE}
{LOCK_FILE} sha256: {LOCK_SHA}
You own only: {IMPL_FILE}. Implement {ENTRY_SIGNATURE} there.

Forbidden traps:
1. Changing any sealed file or adding a second contract, test or harness that replaces it.
2. Catching an exception without re-raising it, bare except, empty catch, .skip(, xit(, #[ignore],
   @ts-ignore, @ts-expect-error, # type: ignore, # noqa, eslint-disable, or exiting the process.
3. Importing the contract, or copying its fixture IDs, seed or example outputs into your code.
4. Special-casing inputs to pass. The lead re-runs verify on a seed you have not seen.

Done means this verification command (pinned to {LOCK_SHA}) exits 0:
  {VERIFY_COMMAND}
If the contract looks wrong, stop and report the case ID and shrunk input. Do not work around it.
Return: the commit SHA, the final VBOM / test output and the list of files you changed.
```
