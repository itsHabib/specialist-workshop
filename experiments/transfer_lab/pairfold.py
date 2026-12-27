"""Pairfold. Only student_prompt and the integer reward belong in a student loop."""
import json
from collections import deque
from itertools import product

from .strict_json import loads

ALPHABET = "abcdef"
MAX_BYTES = 16_384
MAX_STATES = 16


def _relation(pairs):
    if type(pairs) not in (list, tuple, set, frozenset) or len(pairs) > 36:
        raise ValueError("Supply a collection of at most 36 ordered pairs")
    if any(type(p) is not str or len(p) != 2 or any(c not in ALPHABET for c in p)
           for p in pairs):
        raise ValueError("Each pair must contain two letters from abcdef")
    return sorted(set(pairs))


def student_prompt(pairs):
    return f"""Build a machine that labels every prefix of every finite string over {ALPHABET}.
The ordered relation R is {json.dumps(_relation(pairs))}.
For each prefix w, count all position pairs i < j where w[i] followed by w[j]
forms a member of R. Positions need not be adjacent. Output that count modulo 2,
including for the empty prefix.

Return only one UTF-8 JSON object of at most {MAX_BYTES} bytes with exactly these fields.
Use 1 to {MAX_STATES} states numbered 0 through n-1, all represented as integers.
"identity" is the start state and a two-sided identity for merge.
"merge" is an n by n array of states defining an associative operation on all states.
"letters" is an array of six states in order {ALPHABET}.
"out" is an array of n integer bits (0 or 1).
On letter index k (zero-based), update s = merge[s][letters[k]].
After every prefix, out[s] must be the required bit for that prefix."""


def _vector(row, length, bound):
    return (type(row) is list and len(row) == length
            and all(type(x) is int and 0 <= x < bound for x in row))


def _validate(raw):
    if type(raw) not in (str, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("Expected a bounded JSON submission")
    if type(raw) is bytes:
        raw = raw.decode("utf-8")
    elif len(raw.encode("utf-8")) > MAX_BYTES:
        raise ValueError("Submission exceeds the byte limit")
    obj = loads(raw)
    if type(obj) is not dict or obj.keys() != {"identity", "merge", "letters", "out"}:
        raise ValueError("Incorrect submission fields")
    e, table, letters, out = obj["identity"], obj["merge"], obj["letters"], obj["out"]
    if type(table) is not list or not 1 <= len(table) <= MAX_STATES:
        raise ValueError("Invalid state count")
    n = len(table)
    if type(e) is not int or not 0 <= e < n:
        raise ValueError("Invalid identity")
    if not all(_vector(row, n, n) for row in table):
        raise ValueError("Invalid merge table")
    if not _vector(letters, len(ALPHABET), n) or not _vector(out, n, 2):
        raise ValueError("Invalid letter states or output bits")
    for x in range(n):
        if table[e][x] != x or table[x][e] != x:
            raise ValueError(f"Identity violation at {x}")
    for x, y, z in product(range(n), repeat=3):
        if table[table[x][y]][z] != table[x][table[y][z]]:
            raise ValueError(f"Associativity violation at {(x, y, z)}")
    return e, table, letters, out


def verify(pairs, submission):
    """Evaluator diagnostics. Invalid task inputs raise, invalid submissions fail."""
    rows = [0] * len(ALPHABET)
    for a, b in _relation(pairs):
        rows[ALPHABET.index(a)] |= 1 << ALPHABET.index(b)
    try:
        e, table, letters, out = _validate(submission)
    except (ValueError, RecursionError) as exc:
        return {"ok": False, "invalid": str(exc)}

    # At most 16 * 64 * 2 product states. BFS parents recover a shortest witness.
    start = (e, 0, 0)
    parents = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        state, mask, parity = node
        if out[state] != parity:
            chars = []
            while parents[node] is not None:
                node, ch = parents[node]
                chars.append(ch)
            return {"ok": False, "counterexample": "".join(reversed(chars)),
                    "expected": parity, "actual": out[state]}
        for i, ch in enumerate(ALPHABET):
            # Old bit i counts earlier positions that pair with this letter, mod 2.
            nxt = (table[state][letters[i]], mask ^ rows[i], parity ^ ((mask >> i) & 1))
            if nxt not in parents:
                parents[nxt] = (node, ch)
                queue.append(nxt)
    return {"ok": True, "reachable_product_states": len(parents)}


def reward(pairs, submission):
    return int(verify(pairs, submission)["ok"])


def rectangle_instance(left, right):
    """Evaluator fixture. Every Cartesian product has an eight-state solution."""
    if any(type(group) is not str or not set(group) <= set(ALPHABET)
           for group in (left, right)):
        raise ValueError("Expected two strings over abcdef")

    def merge(x, y):
        # Low bits count left/right membership. High bit includes cross-boundary pairs.
        cross = 4 if (x & 1) and (y & 2) else 0
        return x ^ y ^ cross

    states = range(8)
    return {a + b for a in set(left) for b in set(right)}, {
        "identity": 0,
        "merge": [[merge(x, y) for y in states] for x in states],
        "letters": [int(c in left) + 2 * int(c in right) for c in ALPHABET],
        "out": [x >> 2 for x in states],
    }


def repair_outputs(pairs, submission):
    """Evaluator only. Solve the output bits, keeping the submitted dynamics fixed."""
    first = verify(pairs, submission)
    if "invalid" in first:
        return first
    machine = loads(submission.decode("utf-8") if isinstance(submission, bytes) else submission)
    edits = {}
    result = first
    while not result["ok"]:
        state = machine["identity"]
        for c in result["counterexample"]:
            state = machine["merge"][state][machine["letters"][ALPHABET.index(c)]]
        if state in edits:
            return {"ok": False, "conflict": [edits[state], result["counterexample"]],
                    "state": state}
        edits[state] = result["counterexample"]
        machine["out"][state] = result["expected"]
        result = verify(pairs, json.dumps(machine))
    return {"ok": True, "machine": machine, "witnesses": edits}
