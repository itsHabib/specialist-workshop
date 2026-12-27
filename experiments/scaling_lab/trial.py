"""A small, real update experiment. No model downloads or third-party packages."""

import math
import random


def world(seed, width, replay, *, watch=None, skip=None, trace=None):
    """Teach 24 keys one of four values, then revise the first six.

    Every key shares one linear softmax classifier. Nested random features
    ensure a wider model sees the same prefix. No composed labels in SGD.

    watch records the logits of one key at each update in trace.
    skip omits a single gradient step while leaving the schedule intact.
    """
    if type(width) is not int or not 1 <= width <= 64:
        raise ValueError("width must be an integer from 1 to 64")
    if skip is not None and (type(skip) is not int or not 1 <= skip <= 192):
        raise ValueError("skip must name an update from 1 to 192")
    if watch is not None and (
        type(watch) is not int or not 0 <= watch < 24 or trace is None
    ):
        raise ValueError("watch requires an entry from 0 to 23 and a trace list")
    rng = random.Random(seed)
    features = [[rng.choice((-1, 1)) for _ in range(64)] for _ in range(24)]
    old = list(range(4)) * 6
    rng.shuffle(old)
    new = [(v + rng.randint(1, 3)) % 4 if i < 6 else v for i, v in enumerate(old)]
    x = [[v / math.sqrt(width) for v in row[:width]] for row in features]
    weights = [[0.0] * width for _ in range(4)]

    def logits(i):
        return [sum(a * b for a, b in zip(row, x[i])) for row in weights]

    def learn(i, target):
        scores = logits(i)
        peak = max(scores)
        probs = [math.exp(s - peak) for s in scores]
        denom = sum(probs)
        for j, row in enumerate(weights):
            step = 0.8 * ((target == j) - probs[j] / denom)
            for k, value in enumerate(x[i]):
                row[k] += step * value

    def read(i):
        return max(enumerate(logits(i)), key=lambda kv: kv[1])[0]

    order = list(range(24))
    for _ in range(8):
        rng.shuffle(order)
        for i in order:
            learn(i, old[i])
    before = [read(i) for i in range(24)]
    edits, stable = [], []
    for _ in range(32):
        edits += rng.sample(range(6), 6)
        stable += rng.sample(range(6, 24), 18)
    for t in range(1, 193):
        if replay and t % 2 == 0:
            i = stable[t // 2 - 1]
        else:
            i = edits[(t - 1) // 2 if replay else t - 1]
        if watch is not None:
            prior = logits(watch)
        if t != skip:
            learn(i, new[i])
        if watch is not None:
            trace.append(
                {
                    "step": t,
                    "trained": i,
                    "label": new[i],
                    "overlap": sum(a * b for a, b in zip(x[i], x[watch])),
                    "before": prior,
                    "after": logits(watch),
                }
            )
        if t in (24, 48, 96, 192):
            after = [read(i) for i in range(24)]
            # Use the first answer to choose a second key. Test every offset.
            # A lucky final answer cannot excuse a wrong intermediate step.
            correct = 0
            for start in range(6):
                for offset in range(18):
                    picked = 6 + (after[start] + offset) % 18
                    wanted = 6 + (new[start] + offset) % 18
                    correct += picked == wanted and after[picked] == new[wanted]
            fixed = sum(a == b for a, b in zip(after[:6], new[:6]))
            kept = sum(a == b for a, b in zip(after[6:], new[6:]))
            lost = [i for i in range(6, 24) if before[i] == old[i] != after[i]]
            yield {
                "steps": t,
                "edited": fixed / 6,
                "stable": kept / 18,
                "joint": correct / 108,
                "lost": lost,
                "before": before,
                "after": after,
                "target": new,
                "original": old,
            }


def controls(rows):
    """Replay the queries with a frozen model and an updated exact lookup."""
    checkpoints = [r for r in rows if r["steps"] == 192]
    report = []
    for width in (12, 48):
        selected = [
            r for r in checkpoints if r["width"] == width and r["method"] == "replay"
        ]
        frozen = exact = original = 0
        for r in selected:
            table = r["original"].copy()
            table[:6] = r["target"][:6]
            for i in range(6):
                for offset in range(18):

                    def pair(model, i=i, offset=offset):
                        return model[i], model[6 + (model[i] + offset) % 18]

                    original += pair(r["before"]) == pair(r["original"])
                    frozen += pair(r["before"]) == pair(r["target"])
                    exact += pair(table) == pair(r["target"])
        total = len(selected) * 108
        edits = [
            r["joint"]
            for r in rows
            if r["method"] == "edits" and r["width"] == width and r["steps"] == 96
        ]
        report.append(
            {
                "width": width,
                "original": original / total,
                "frozen": frozen / total,
                "lookup": exact / total,
                "equal_edit_exposures": sum(edits) / len(edits),
            }
        )
    return report


def demo():
    rows = []
    for seed in range(20):
        for width in (12, 48):
            for replay in (False, True):
                for data in world(seed, width, replay):
                    rows.append(
                        dict(
                            group=str(seed),
                            width=width,
                            method="replay" if replay else "edits",
                            **data,
                        )
                    )
    return rows
