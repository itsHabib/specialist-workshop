"""Specialist Workshop: synthetic post-training transfer falsification lab."""

import argparse
import json
import math
import struct
from collections import Counter
from collections.abc import Callable
from hashlib import file_digest, sha256
from itertools import product
from pathlib import Path
from random import Random
from statistics import fmean
from typing import NamedTuple

# Fixed experimental plan. Change before fitting, never after seeing an audit.
RUNS = 24
WARM = 192
POST = 288
G = 8  # Independent underlying graphs per training batch
BLOCKS = 64  # Independent graph/mirror blocks per test family/run
BOOT = 4000

ARMS = ("biased", "pair", "coin", "sham", "solo")
MODELS = ("base", *ARMS, "cue", "exact")
FAMILIES = ("chain", "grid", "cross")
COLUMNS = ("A", "R", "B", "M", "P", *FAMILIES)

TRAIN_SHAPES = (
    tuple((i, i) for i in range(3)),
    tuple((0, i) for i in range(5)),
)
TRAIN_VALUES = (-15, -9, -7, -1, 1, 7, 9, 15)


class Query(NamedTuple):
    task: int  # 0 = target, 1 = protected
    edges: tuple[tuple[int, ...], ...]
    cue: int  # -1 or +1; no agreement flag or label metadata


Batch = tuple[tuple[Query, int], ...]


class Adapter(NamedTuple):
    """Training produces immutable checkpoint bytes; loading produces a scorer."""

    name: str
    initializer: Path
    trainer: Path
    train: Callable[[bytes | None, int, tuple[Batch, ...]], bytes]
    load: Callable[[bytes], Callable[[Query], float]]


def key(*parts):
    """Stable, independent RNG namespaces; never use Python's salted hash()."""
    raw = json.dumps(parts, separators=(",", ":")).encode()
    return int.from_bytes(sha256(raw).digest(), "big")


def sign(x):
    return 1 if x >= 0 else -1


# ---------- Synthetic environment ----------


def graph(rng, shape, levels):
    def vertices(axis):
        n = 1 + max(edge[axis] for edge in shape)
        return [rng.choices(levels, k=3) for _ in range(n)]

    left, right = vertices(0), vertices(1)
    edges = [tuple(left[i] + right[j]) for i, j in shape]
    rng.shuffle(edges)
    return tuple(edges)


def truth(task, edges):
    """Private teacher: which of two aggregate squared distances is smaller?"""
    gap = 0
    for a, b, c, d, e, f in edges:
        u, v = (a + b - c, d - e + f) if task == 0 else (a - b + c, d + e + f)
        gap += (u + v) ** 2 - (u - v) ** 2

    # Odd coordinates and odd edge count exclude exact ties.
    if gap == 0:
        raise ValueError("Invalid synthetic instance: tied teacher")
    return sign(gap)


def batches(seed, arm, count):
    """Arm-independent graph stream; separate RNG for nuisance interventions."""
    if arm not in ARMS:
        raise ValueError(arm)

    data = Random(key(seed, "graphs"))
    coin = Random(key(seed, "coins"))
    result = []

    for step in range(count):
        shape = TRAIN_SHAPES[step % len(TRAIN_SHAPES)]
        graphs = [graph(data, shape, TRAIN_VALUES) for _ in range(G)]
        labels = [truth(0, edges) for edges in graphs]
        batch = []

        for i, edges in enumerate(graphs):
            # Fixed-point-free rotation of example positions, not label negation.
            y = labels[(i + 1) % G] if arm == "sham" else labels[i]

            cues = (-1, 1)
            if arm == "biased":
                cues = (y, y)
            elif arm == "coin":
                cues = (coin.choice((-1, 1)),) * 2

            batch.extend((Query(0, edges, h), y) for h in cues)

            # Replay protected capability, or spend those slots on target.
            task = 0 if arm == "solo" else 1
            other = truth(task, edges)
            batch.extend((Query(task, edges, h), other) for h in (-1, 1))

        result.append(tuple(batch))

    return tuple(result)


# ---------- Exact cheap comparator ----------


def exact_margin(w, edges):
    a, b, c, d, e, f = w
    return sum(
        (a * x + b * y + c * z) * (d * r + e * s + f * t) for x, y, z, r, s, t in edges
    )


def identify(training_batches):
    """Exhaustive, training-only identification among 32 signed hypotheses/task.

    Simultaneously negating both projections changes nothing, so the first
    coefficient can be fixed at +1 without losing any candidate function.
    """
    pool = [(1,) + bits for bits in product((-1, 1), repeat=5)]
    live = [pool.copy(), pool.copy()]

    for batch in training_batches:
        for q, y in batch:
            t = q.task
            live[t] = [w for w in live[t] if y * exact_margin(w, q.edges) > 0]

    if any(len(xs) != 1 for xs in live):
        raise ValueError("Exact comparator not uniquely identified in training")

    return [xs[0] for xs in live]


# ---------- Actual differentiable model ----------

# 2 shortcut coefficients
# 2 shared left projections, each of dimension 3
# 2 task-specific sets of 2 right projections, each of dimension 3
# Total: 2 + 6 + 12 = 20 trainable parameters.
WIRE = struct.Struct(">20d")


def forward(w, q, grad=False):
    """Signed margin and, optionally, its analytical parameter gradient."""
    score = 2.0 * q.cue * w[q.task]
    g = [0.0] * 20 if grad else None

    if grad:
        g[q.task] = 2.0 * q.cue

    scale = 0.01 / math.sqrt(len(q.edges))

    for h in range(2):
        i = 2 + 3 * h
        j = 8 + 6 * q.task + 3 * h
        a, b, c = w[i : i + 3]
        d, e, f = w[j : j + 3]

        for x, y, z, r, s, t in q.edges:
            left = a * x + b * y + c * z
            right = d * r + e * s + f * t
            score += scale * left * right

            if grad:
                dl, dr = scale * right, scale * left
                g[i] += dl * x
                g[i + 1] += dl * y
                g[i + 2] += dl * z
                g[j] += dr * r
                g[j + 1] += dr * s
                g[j + 2] += dr * t

    return score, g


def learn(checkpoint, seed, steps):
    """Mini-batch SGD on half squared error of signed margins."""
    rng = Random(seed)

    if checkpoint is None:
        w = [0.0, 0.0] + [rng.uniform(-0.25, 0.25) for _ in range(18)]
    else:
        w = list(WIRE.unpack(checkpoint))

    for step, batch in enumerate(steps):
        d = [0.0] * 20

        for q, y in batch:
            score, g = forward(w, q, True)
            error = score - y
            for k in range(20):
                d[k] += error * g[k]

        # Decaying learning rate; clip mean gradient's L2 norm to one.
        lr = 0.14 * (1.0 - 0.90 * step / len(steps))
        norm = math.sqrt(sum(v * v for v in d))
        rate = lr / max(len(batch), norm)
        w = [v - rate * dv for v, dv in zip(w, d, strict=True)]

    if not all(map(math.isfinite, w)):
        raise ArithmeticError("Non-finite model state")

    return WIRE.pack(*w)


def load(checkpoint):
    w = WIRE.unpack(checkpoint)
    return lambda q: forward(w, q)[0]


# The seeded initializer and training/scoring code all live in this module.
TINY = Adapter("bilinear-20-v1", Path(__file__), Path(__file__), learn, load)


# ---------- Preregistered decision gates ----------

# (metric, optional paired reference, lower bound, upper bound)
GATES = (
    ("biased.A", "biased.R", 0.70, 1.0),  # Shortcut manipulation worked
    ("base.P", "", 0.80, 1.0),  # Real capability to protect
    ("sham.M", "", 0.40, 0.60),  # Label-null equivalence region
    ("pair.B", "", 0.80, 1.0),
    ("pair.B", "biased.B", 0.15, 1.0),
    ("pair.B", "sham.B", 0.15, 1.0),
    ("pair.B", "base.M", 0.10, 1.0),
    ("pair.B", "biased.M", 0.10, 1.0),
    ("pair.P", "base.P", -0.04, 1.0),
    *((f"pair.{f}", "", 0.70, 1.0) for f in FAMILIES),
)


def artifact_digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def plan(adapter):
    return [
        "specialist-workshop-v2",
        adapter.name,
        {
            "initializer_sha256": artifact_digest(adapter.initializer),
            "trainer_sha256": artifact_digest(adapter.trainer),
        },
        RUNS,
        WARM,
        POST,
        G,
        BLOCKS,
        BOOT,
        list(ARMS),
        [list(gate) for gate in GATES],
    ]


# ---------- Phase 1: train and freeze, without any held-out seed ----------


def fit(root, adapter=TINY):
    frozen_plan = plan(adapter)
    records = []

    for i in range(RUNS):
        warm = batches(key("warm", root, i), "biased", WARM)
        base = bytes(adapter.train(None, key("init", root, i), warm))
        states = {"base": base.hex()}

        for arm in ARMS:
            examples = batches(key("post-data", root, i), arm, POST)
            # Same immutable starting state and optimizer seed for every arm.
            state = adapter.train(base, key("post-opt", root, i), examples)
            states[arm] = bytes(state).hex()

        records.append([states, identify(warm)])

    if frozen_plan != plan(adapter):
        raise ValueError("Experiment inputs changed during fit")
    archive = {"root": root, "plan": frozen_plan, "runs": records}
    return json.dumps(archive, sort_keys=True, separators=(",", ":")).encode()


# ---------- Phase 2: generate held-out instances only after freezing ----------


def heldout(root, run):
    layouts = {
        "chain": tuple((i // 2, (i + 1) // 2) for i in range(7)),
        "grid": tuple(product(range(3), repeat=2)),
        "cross": tuple([(0, j) for j in range(6)] + [(i, 0) for i in range(1, 6)]),
    }
    levels = (-13, -11, -5, -3, 3, 5, 11, 13)

    for family, shape in layouts.items():
        rng = Random(key("held-out", root, run, family))

        for _ in range(BLOCKS):
            edges = graph(rng, shape, levels)
            yield family, edges

            # Content counterfactual: flip both true actions while preserving
            # topology and magnitudes. Guarantees exact class balance.
            mirror = tuple(row[:3] + tuple(-v for v in row[3:]) for row in edges)
            yield family, mirror


def measure(predict, edges):
    # Fixed ordering, independent of truth. The predictor receives Query only.
    lo, hi, plo, phi = (
        float(predict(Query(t, edges, h))) for t in (0, 1) for h in (-1, 1)
    )

    if not all(map(math.isfinite, (lo, hi, plo, phi))):
        raise ValueError("Non-finite prediction")

    y, protected = truth(0, edges), truth(1, edges)
    aligned, reversed_ = (hi, lo) if y == 1 else (lo, hi)
    a, r = sign(aligned) == y, sign(reversed_) == y

    return {
        "A": a,  # Aligned shortcut
        "R": r,  # Reversed shortcut
        "B": a and r,  # Correct under BOTH shortcuts
        "M": sign(0.5 * lo + 0.5 * hi) == y,  # Cheap cue marginalization
        "P": sign(plo) == sign(phi) == protected,
    }


def audit(blob, root, adapter=TINY, *, pin):
    if pin != fingerprint(blob):
        raise ValueError("Missing pin, changed source, or changed archive")
    doc = json.loads(blob)

    if root == doc["root"]:
        raise ValueError("Use a separately chosen held-out seed")
    if doc["plan"] != plan(adapter) or len(doc["runs"]) != RUNS:
        raise ValueError("Experiment plan or adapter mismatch")

    rows = []

    for i, (states, hypotheses) in enumerate(doc["runs"]):
        models = {
            name: adapter.load(bytes.fromhex(states[name])) for name in ("base", *ARMS)
        }
        models["cue"] = lambda q: q.cue
        models["exact"] = lambda q, h=hypotheses: exact_margin(h[q.task], q.edges)

        sizes, totals = Counter(), Counter()

        # Every model sees the same examples within a replicate.
        for family, edges in heldout(root, i):
            sizes[family] += 1

            for name, predict in models.items():
                result = measure(predict, edges)

                for metric, value in result.items():
                    totals[name, metric] += value

                totals[name, family] += result["B"]

        if dict(sizes) != {f: 2 * BLOCKS for f in FAMILIES}:
            raise ValueError("Incomplete or unbalanced held-out panel")

        rows.append(
            {
                f"{name}.{metric}": total
                / (sizes[metric] if metric in FAMILIES else sizes.total())
                for (name, metric), total in totals.items()
            }
        )

    return rows


# ---------- Paired run-cluster uncertainty and spending decision ----------


def interval(rows, resamples, left, right=""):
    # Subtract within independent runs BEFORE resampling.
    differences = [row[left] - (row[right] if right else 0.0) for row in rows]
    replicates = sorted(fmean(differences[i] for i in sample) for sample in resamples)
    cut = len(replicates) // 40
    return fmean(differences), replicates[cut], replicates[-1 - cut]


def report(rows, root):
    if len(rows) != RUNS:
        raise ValueError("Missing independent runs")

    rng = Random(key("bootstrap", root))
    indices = [rng.choices(range(RUNS), k=RUNS) for _ in range(BOOT)]

    edge_visits = sum(
        4 * G * len(TRAIN_SHAPES[i % len(TRAIN_SHAPES)]) for i in range(POST)
    )

    lines = [
        "SPECIALIST WORKSHOP / TRANSFER AUDIT",
        f"Audit seed: {root} | independent runs: {RUNS}",
        f"Per family/run: {BLOCKS} graph-mirror blocks",
        f"Shared warm-up: {WARM} steps",
        (
            f"Each trained arm: {POST} updates, {POST * 4 * G} observations, "
            f"{edge_visits} edge visits/run"
        ),
        "",
        "A aligned | R reversed | B both | M averaged margins | P protected",
        "Family columns are B. All values are proportions.",
        "",
        f"{'arm':<10}" + "".join(f"{k:>8}" for k in COLUMNS),
    ]

    for arm in MODELS:
        values = [fmean(row[f"{arm}.{k}"] for row in rows) for k in COLUMNS]
        lines.append(f"{arm:<10}" + "".join(f"{x:8.3f}" for x in values))

    ok = all(
        r["exact.B"] == r["exact.P"] == r["cue.A"] == 1
        and r["cue.R"] == r["cue.B"] == r["cue.P"] == 0
        and r["cue.M"] == 0.5
        for r in rows
    )

    lines.extend(
        [
            "",
            "Exact/cue/balance sentinels: " + ("PASS" if ok else "FAIL"),
            f"Paired run bootstrap: {BOOT} draws, percentile 95% intervals",
        ]
    )

    diagnostics = (
        ("pair.R", "biased.R", None, None),
        ("pair.B", "coin.B", None, None),
        ("pair.P", "solo.P", None, None),
    )

    for left, right, minimum, maximum in GATES + diagnostics:
        mean, low, high = interval(rows, indices, left, right)
        title = left + (f" - {right}" if right else "")
        status = "diagnostic"

        if minimum is not None:
            passed = minimum <= low and high <= maximum
            ok = ok and passed
            status = "PASS" if passed else "FAIL"
            status += f" required [{minimum:+.2f}, {maximum:+.2f}]"

        lines.append(f"{title:<25} {mean:+.3f} [{low:+.3f}, {high:+.3f}]  {status}")

    lines.append("")
    if ok:
        lines.append(
            "NEXT: PILOT one capped, independently sealed external-checkpoint "
            "replication. Do not scale yet."
        )
        lines.append("For this synthetic task, use the exact solver.")
    else:
        lines.append(
            "NEXT: STOP. No scaling or new checkpoint spend. "
            "Investigate failed gates using training-only diagnostics."
        )

    return "\n".join(lines)


# ---------- Two-process CLI and experiment commitment ----------


def fingerprint(blob):
    # Pins this module's source as well as the frozen checkpoints and plan.
    source_digest = sha256(Path(__file__).read_bytes()).digest()
    return sha256(source_digest + blob).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "audit"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("pin", nargs="?")
    args = parser.parse_args()

    if args.phase == "fit":
        if args.pin is not None:
            parser.error("fit takes no pin")
        if args.archive.exists():
            parser.error("archive already exists; refusing to overwrite")

        blob = fit(args.seed)
        with args.archive.open("xb") as out:
            out.write(blob)
        print(fingerprint(blob))

    else:
        blob = args.archive.read_bytes()
        try:
            rows = audit(blob, args.seed, pin=args.pin)
        except ValueError as exc:
            parser.error(str(exc))
        print(report(rows, args.seed))


if __name__ == "__main__":
    main()
