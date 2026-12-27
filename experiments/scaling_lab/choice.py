"""Replay a selector switch with a fixed sample pool. No network or dependencies."""

import argparse
import json
import math
import random
from pathlib import Path

from .trial import world


def demo():
    for seed in range(20):
        for key in range(24):
            trace = []
            last = list(world(seed, 12, True, watch=key, trace=trace))[-1]
            scores = trace[-1]["after"]
            weights = [math.exp(v - max(scores)) for v in scores]
            rng = random.Random(50000 + seed * 24 + key)
            yield {
                "group": str(seed),
                "case": str(key),
                "bucket": "revised" if key < 6 else "unchanged",
                "draws": rng.choices(range(4), weights=weights, k=8),
                "scores": scores,
                "target": last["target"][key],
            }


def render(rows, synthetic=False):
    data = list(rows)
    seen = set()
    if not data:
        raise ValueError("Empty study")
    for row in data:
        if type(row) is not dict or set(row) != {
            "group",
            "case",
            "bucket",
            "draws",
            "scores",
            "target",
        }:
            raise ValueError("Expected exactly six fields")
        if any(
            type(row[k]) is not str or not row[k].strip()
            for k in ("case", "group", "bucket")
        ):
            raise ValueError("Invalid ID or slice")
        pair = (row["group"], row["case"])
        if pair in seen:
            raise ValueError("Duplicate case")
        seen.add(pair)
        scores = row["scores"]
        if (
            type(scores) is not list
            or len(scores) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in scores)
        ):
            raise ValueError("Require four finite scores")
        draws = row["draws"]
        if (
            type(draws) is not list
            or len(draws) != 8
            or any(
                type(i) is not int or not 0 <= i < 4 for i in [*draws, row["target"]]
            )
        ):
            raise ValueError("Require eight draws and a recorded target in 0..3")
    raw = json.dumps({"rows": data, "synthetic": synthetic}, allow_nan=False).replace(
        "<", r"\u003c"
    )
    return (
        Path(__file__)
        .with_name("choice.html")
        .read_text()
        .replace("<!--STATIC-->", static_case(data))
        .replace("/*EVIDENCE*/", raw)
    )


def static_case(data):
    # Provide a working prediction and reveal even in a script-blocking viewer.
    for row in data:
        draws = row["draws"]
        vote = max(draws, key=draws.count)
        score = max(draws, key=row["scores"].__getitem__)
        truth = row["target"]
        if vote == truth and score != vote:
            break
    letters = "ABCD"
    sample = "  ".join(letters[i] for i in draws)
    result = f"<p>Eight attempts</p><strong>{sample}</strong><p>Which rule picks the right answer?</p>"
    for label, i in [("Most votes", vote), ("Highest score", score)]:
        verdict = "Correct." if i == truth else "Miss."
        result += f"<details><summary>{label} · {letters[i]}</summary>{verdict} The correct answer is {letters[truth]}. It appeared {draws.count(truth)} times.</details>"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    html = render(
        json.loads(args.input.read_text()) if args.input else demo(), args.input is None
    )
    with args.out.open("x") as stream:
        stream.write(html)
