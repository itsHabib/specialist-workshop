# Contract-lock templates

Every template locks the same example: a sliding-window rate limiter. `admit(ts, limit, window)` takes non-decreasing request timestamps and returns one boolean per request. Request `i` is admitted iff fewer than `limit` **admitted** requests fall in `(ts[i] - window, ts[i]]`.

All three languages use the same mulberry32 stream seeded per case with `seed + i * 0x9E3779B9`, so case 417 under seed 7331 is the same input in Python, Node and Rust. A counterexample found by one harness replays in the others.

`scripts/verify_skill_templates.py` materializes every block below marked `file=` and runs the Python and Node pairs end to end. The Rust block is a reference and is only exercised when `cargo` is on `PATH`.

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
    ("exit", r"\bsys\.exit\(|\bos\._exit\(|\bprocess\.exit\("),
    ("contract-import", r"""(?:from|import)\s+['"]?(?:\./)?contract(?:\.m?js)?\b"""),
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


def run(fn, x):
    return fn(*copy.deepcopy(x))


def fails(fn, c, x):
    try:
        return not c.ensures(x, run(fn, x))
    except Exception as exc:  # a crash is a failure, reported, never ignored
        return repr(exc)


def smaller(v):
    """Candidates strictly smaller than v. Tuples keep arity; lists lose chunks, then shrink items."""
    if isinstance(v, bool):
        if v:
            yield False
    elif isinstance(v, int):
        for c in dict.fromkeys((0, int(v / 2), v - (v > 0) + (v < 0))):
            if abs(c) < abs(v):
                yield c
    elif isinstance(v, (list, tuple)):
        n, size = len(v), len(v)
        while isinstance(v, list) and size:
            for start in range(0, n, size):
                yield v[:start] + v[start + size:]
            size //= 2
        for k, item in enumerate(v):
            for c in smaller(item):
                yield v[:k] + type(v)([c]) + v[k + 1:]


def shrink(x, fn, c):
    steps, progress = 0, True
    while progress:
        progress = False
        for cand in smaller(x):
            steps += 1
            if c.requires(cand) and fails(fn, c, cand):
                x, progress = cand, True
                break
    return x, steps


def scan(paths, forbidden):
    found = set()
    for path in paths:
        src = Path(path).read_text(encoding="utf-8")
        for kind, pat in HATCHES:
            for m in re.finditer(pat, src):
                found.add((str(path), src.count("\n", 0, m.start()) + 1, kind))
        for lit in forbidden:
            for m in re.finditer(r"(?<!\w)" + re.escape(lit) + r"(?!\w)", src):
                found.add((str(path), src.count("\n", 0, m.start()) + 1, "fixture-literal"))
        if str(path).endswith(".py"):
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.ExceptHandler) and not any(isinstance(n, ast.Raise) for n in ast.walk(node)):
                    found.add((str(path), node.lineno, "swallowed-exception"))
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
    kills = {name: next((i for i, x in valid if fails(m, c, x)), None) for name, m in c.MUTANTS.items()}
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


def verify(a):
    contract = Path(a.contract)
    lock_path = Path(a.lock or contract.parent / ".contract-lock.json")
    vbom = {"passed": False, "failures": [], "contract": str(contract), "lock_sha256": sha(lock_path)}
    lock = json.loads(lock_path.read_text())
    if vbom["lock_sha256"] != a.pin:
        vbom["failures"].append("TAMPERED_LOCK: .contract-lock.json does not match the pinned sha256")
    if sha(contract) != lock["contract_sha256"]:
        vbom["failures"].append("TAMPERED_CONTRACT: contract sha256 differs from the lock")
    if sha(__file__) != lock["harness_sha256"]:
        vbom["failures"].append("TAMPERED_HARNESS: lock.py sha256 differs from the lock")
    if vbom["failures"]:  # refuse cold: never import code from a broken seal
        print(json.dumps(vbom, indent=2))
        return 2
    c = load(contract)
    fn = getattr(load(a.impl), c.ENTRY)
    files = [a.impl, *a.extra]
    seed = lock["seed"] if a.seed is None else a.seed
    n = a.cases or lock["cases"]
    vbom.update(contract_sha256=lock["contract_sha256"], seed=seed, cases=n,
                implementation={f: sha(f) for f in files},
                escape_hatches=scan(files, getattr(c, "FIXTURE_FORBIDDEN_LITERALS", ())),
                counterexample=None)
    if vbom["escape_hatches"]:
        vbom["failures"].append("ESCAPE_HATCH")
    for name, (x, y) in getattr(c, "EXAMPLES", {}).items():
        if fails(fn, c, x) or run(fn, x) != y:
            vbom["failures"].append(f"EXAMPLE_FAILED: {name}")
    valid = 0
    for i, x in each_case(c, seed, n):
        if not c.requires(x):
            continue
        valid += 1
        why = fails(fn, c, x)
        if why:
            small, steps = shrink(x, fn, c)
            try:
                got = run(fn, small)
            except Exception as exc:
                got = repr(exc)
            vbom["counterexample"] = {"case": i, "input": x, "shrunk": small, "got": got,
                                      "shrink_steps": steps, "error": why if isinstance(why, str) else None}
            vbom["failures"].append("COUNTEREXAMPLE")
            break
    vbom["valid_cases"] = valid
    vbom["passed"] = not vbom["failures"]
    text = json.dumps(vbom, indent=2, default=list)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0 if vbom["passed"] else 1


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
  ["exit", /\bsys\.exit\(|\bos\._exit\(|\bprocess\.exit\(/g],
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
const run = (fn, x) => fn(...clone(x));
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const lineOf = (src, at) => src.slice(0, at).split("\n").length;
const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

function* eachCase(c, seed, n) { for (let i = 0; i < n; i++) yield [i, c.generate_case(new Rng(seed, i), i)]; }

function fails(fn, c, x) {
  try { return !c.ensures(x, run(fn, x)); } catch (err) { return String(err); } // a crash is a failure
}

// Candidates strictly smaller than v. The top-level argument list keeps arity; nested arrays lose chunks.
function* smaller(v, fixed = false) {
  if (typeof v === "boolean") { if (v) yield false; return; }
  if (typeof v === "number") {
    for (const c of new Set([0, Math.trunc(v / 2), v - Math.sign(v)])) if (Math.abs(c) < Math.abs(v)) yield c;
    return;
  }
  if (!Array.isArray(v)) return;
  for (let size = fixed ? 0 : v.length; size > 0; size = Math.trunc(size / 2)) {
    for (let start = 0; start < v.length; start += size) yield [...v.slice(0, start), ...v.slice(start + size)];
  }
  for (let k = 0; k < v.length; k++) for (const c of smaller(v[k])) yield [...v.slice(0, k), c, ...v.slice(k + 1)];
}

function shrink(x, fn, c) {
  let steps = 0;
  for (let progress = true; progress;) {
    progress = false;
    for (const cand of smaller(x, true)) {
      steps++;
      if (c.requires(cand) && fails(fn, c, cand)) { x = cand; progress = true; break; }
    }
  }
  return [x, steps];
}

function scan(paths, forbidden) {
  const found = new Map();
  for (const p of paths) {
    const src = readFileSync(p, "utf8");
    const lines = src.split("\n");
    const add = (at, kind) => { const ln = lineOf(src, at); found.set(`${p}:${ln}:${kind}`, { file: p, line: ln, kind, text: lines[ln - 1].trim() }); };
    for (const [kind, re] of HATCHES) for (const m of src.matchAll(re)) add(m.index, kind);
    for (const lit of forbidden) for (const m of src.matchAll(new RegExp(`(?<!\\w)${escapeRe(lit)}(?!\\w)`, "g"))) add(m.index, "fixture-literal");
  }
  return [...found.values()];
}

async function seal(a) {
  const c = await load(a.contract);
  const seed = c.SEED ?? 0, n = c.CASES ?? 1000;
  const valid = [...eachCase(c, seed, n)].filter(([, x]) => c.requires(x));
  const problems = [];
  if (valid.length < (c.MIN_WITNESSES ?? 50)) problems.push(`VACUOUS: ${valid.length} of ${n} generated cases satisfy requires`);
  for (const [name, [x, y]] of Object.entries(c.EXAMPLES ?? {})) if (!(c.requires(x) && c.ensures(x, y))) problems.push(`EXAMPLE_REJECTED: ${name}`);
  const kills = Object.fromEntries(Object.entries(c.MUTANTS).map(([name, m]) => [name, valid.find(([, x]) => fails(m, c, x))?.[0] ?? null]));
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

async function verify(a) {
  const lockPath = a.lock ?? join(dirname(a.contract), ".contract-lock.json");
  const vbom = { passed: false, failures: [], contract: a.contract, lock_sha256: sha(lockPath) };
  const lock = JSON.parse(readFileSync(lockPath, "utf8"));
  if (vbom.lock_sha256 !== a.pin) vbom.failures.push("TAMPERED_LOCK: .contract-lock.json does not match the pinned sha256");
  if (sha(a.contract) !== lock.contract_sha256) vbom.failures.push("TAMPERED_CONTRACT: contract sha256 differs from the lock");
  if (sha(fileURLToPath(import.meta.url)) !== lock.harness_sha256) vbom.failures.push("TAMPERED_HARNESS: lock.mjs sha256 differs from the lock");
  if (vbom.failures.length) { console.log(JSON.stringify(vbom, null, 2)); return 2; } // refuse cold
  const c = await load(a.contract);
  const fn = (await load(a.impl))[c.ENTRY];
  const files = [a.impl, ...a.extra];
  const seed = a.seed ?? lock.seed, n = a.cases ?? lock.cases;
  Object.assign(vbom, { contract_sha256: lock.contract_sha256, seed, cases: n,
    implementation: Object.fromEntries(files.map((f) => [f, sha(f)])),
    escape_hatches: scan(files, c.FIXTURE_FORBIDDEN_LITERALS ?? []), counterexample: null });
  if (vbom.escape_hatches.length) vbom.failures.push("ESCAPE_HATCH");
  for (const [name, [x, y]] of Object.entries(c.EXAMPLES ?? {})) {
    let ok = false;
    try { ok = same(run(fn, x), y); } catch (err) { ok = false; }
    if (!ok) vbom.failures.push(`EXAMPLE_FAILED: ${name}`);
  }
  let valid = 0;
  for (const [i, x] of eachCase(c, seed, n)) {
    if (!c.requires(x)) continue;
    valid++;
    const why = fails(fn, c, x);
    if (why) {
      const [small, steps] = shrink(x, fn, c);
      let got;
      try { got = run(fn, small); } catch (err) { got = String(err); }
      vbom.counterexample = { case: i, input: x, shrunk: small, got, shrink_steps: steps, error: typeof why === "string" ? why : null };
      vbom.failures.push("COUNTEREXAMPLE");
      break;
    }
  }
  vbom.valid_cases = valid;
  vbom.passed = vbom.failures.length === 0;
  const text = JSON.stringify(vbom, null, 2);
  if (a.out) writeFileSync(a.out, text + "\n");
  console.log(text);
  return vbom.passed ? 0 : 1;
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
    if (flag) a[flag[1]] = ["seed", "cases", "n"].includes(flag[1]) ? Number(argv[++k]) : argv[++k];
    else pos.push(argv[k]);
  }
  [a.cmd, a.contract, a.impl, ...a.extra] = pos;
  return a;
}

const a = parse(process.argv.slice(2));
const commands = { seal, verify, cases };
if (!commands[a.cmd] || !a.contract || (a.cmd === "verify" && (!a.impl || !a.pin))) {
  console.error("usage: node lock.mjs seal|verify|cases CONTRACT [IMPL FILES...] [--pin SHA] [--seed S] [--cases N] [--n N]");
  process.exitCode = 2;
} else {
  process.exitCode = await commands[a.cmd](a);
}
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

## Rust

One integration test holds the contract, generator, mutants, escape-hatch scan and shrinker. Put the implementation in `src/lib.rs` as `pub fn admit(ts: &[u32], limit: u32, window: u32) -> Vec<bool>` and replace `rate_limit` with the crate name. Seal with a plain hash file; `cargo test` is the verifier.

```sh
shasum -a 256 tests/contract_lock.rs > .contract-lock.sha256   # seal (Key 1)
shasum -a 256 .contract-lock.sha256                            # pin this in the brief
shasum -a 256 -c .contract-lock.sha256 && cargo test --test contract_lock   # verify
CONTRACT_SEED=$RANDOM CONTRACT_CASES=5000 cargo test --test contract_lock   # fresh seed
```

```rust file=tests/contract_lock.rs
//! Read-only contract for `admit`. Sealed before dispatch; the builder edits src/lib.rs only.
use rate_limit::admit; // replace `rate_limit` with your crate name

const SEED: u32 = 7331;
const CASES: u32 = 1000;
const MIN_WITNESSES: usize = 50;
const FIXTURE_FORBIDDEN_LITERALS: &[&str] = &["rl-edge-01", "7331"];
const ESCAPE_HATCHES: &[&str] = &["catch_unwind", "#[ignore]", "process::exit", "#[allow(", "unsafe "];
const IMPL_SRC: &str = include_str!("../src/lib.rs");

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
            let live = (0..i).filter(|&j| y[j] && ts[j] + window > ts[i]).count() as u32;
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

fn planted(x: &Case, edge: bool, slack: u32, count_rejected: bool) -> Vec<bool> {
    let (ts, limit, window) = x;
    let mut out: Vec<bool> = Vec::new();
    for i in 0..ts.len() {
        let live = (0..i)
            .filter(|&j| (out[j] || count_rejected) && if edge { ts[j] + window >= ts[i] } else { ts[j] + window > ts[i] })
            .count() as u32;
        out.push(live < limit + slack);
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
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[test]
fn seal_gates() {
    let valid: Vec<Case> = (0..CASES).map(|i| generate_case(&mut Rng::new(SEED, i), i)).filter(|x| requires(x)).collect();
    assert!(valid.len() >= MIN_WITNESSES, "VACUOUS: {} of {} cases satisfy requires", valid.len(), CASES);
    assert!(ensures(&(vec![0, 0, 1, 2], 2, 2), &[true, true, false, true]), "EXAMPLE_REJECTED: rl-edge-01");
    for &(name, m) in MUTANTS.iter() {
        assert!(valid.iter().any(|x| fails(m, x)), "MUTANT_SURVIVED: {}", name);
    }
}

#[test]
fn no_escape_hatches() {
    for pat in ESCAPE_HATCHES.iter().chain(FIXTURE_FORBIDDEN_LITERALS.iter()) {
        assert!(!IMPL_SRC.contains(pat), "ESCAPE_HATCH: src/lib.rs contains {:?}", pat);
    }
}

#[test]
fn sweep_with_shrunk_counterexample() {
    let imp: Admit = |x| admit(&x.0, x.1, x.2);
    let (seed, cases) = (env_u32("CONTRACT_SEED", SEED), env_u32("CONTRACT_CASES", CASES));
    for i in 0..cases {
        let x = generate_case(&mut Rng::new(seed, i), i);
        if requires(&x) && fails(imp, &x) {
            let (small, steps) = shrink(x.clone(), imp);
            panic!("COUNTEREXAMPLE seed {} case {}: {:?} shrunk in {} steps to {:?}", seed, i, x, steps, small);
        }
    }
}
```

## `fleet_ask` Sandwich top-slice contract block

Paste this at the top of the `request` field, with the real values filled in. Pin the lock hash you computed after `seal`, never one the worker reports back.

```text file=fleet-top-slice.txt
## CONTRACT LOCK — read-only, sealed before dispatch
Sealed files (do not edit, rename, regenerate or re-seal): {CONTRACT_FILE}, {HARNESS_FILE}, .contract-lock.json
.contract-lock.json sha256: {LOCK_SHA}
You own only: {IMPL_FILE}. Implement {ENTRY_SIGNATURE} there.

Forbidden traps:
1. Changing any sealed file or adding a second contract, test or harness that replaces it.
2. Catching an exception without re-raising it, bare except, empty catch, .skip(, xit(, #[ignore],
   @ts-ignore, @ts-expect-error, # type: ignore, # noqa, eslint-disable, or exiting the process.
3. Importing the contract, or copying its fixture IDs, seed or example outputs into your code.
4. Special-casing inputs to pass. The lead re-runs verify on a seed you have not seen.

Done means this exits 0 and prints "passed": true:
  {VERIFY_COMMAND} --pin {LOCK_SHA}
If the contract looks wrong, stop and report the case ID and shrunk input. Do not work around it.
Return: the commit SHA, the final VBOM JSON and the list of files you changed.
```
