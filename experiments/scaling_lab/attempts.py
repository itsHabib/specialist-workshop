"""Sample eight times from a real before/after model with paired randomness."""

import json
import math
import random
from collections import Counter

from .trial import world


def sample(scores, draws, target, ranked=False):
    choices = []
    weights = [math.exp(v - max(scores)) for v in scores]
    for u in draws:
        x = u * sum(weights)
        for i, w in enumerate(weights):
            x -= w
            if x < 0:
                choices.append(i)
                break
    winner = (
        max(choices, key=scores.__getitem__)
        if ranked
        else Counter(choices).most_common(1)[0][0]
    )
    return {"grades": [v == target for v in choices], "chosen": choices.index(winner)}


def examples(replay, compare=False):
    for seed in range(20):
        for key in range(24):
            trace = []
            last = list(world(seed, 12, replay, watch=key, trace=trace))[-1]
            rng = random.Random(50000 + seed * 24 + key)
            draws = [rng.random() for _ in range(8)]
            target = last["target"][key]
            yield {
                "group": str(seed),
                "case": str(key),
                "slice": "edited" if key < 6 else "protected",
                "before": sample(
                    trace[-1]["after"] if compare else trace[0]["before"], draws, target
                ),
                "after": sample(trace[-1]["after"], draws, target, compare),
            }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare voting with highest logit on identical post-training samples",
    )
    args = parser.parse_args()
    for row in examples(args.replay, args.compare):
        print(json.dumps(row))
