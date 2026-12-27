"""Synthetic route challenge. Private tracking files never enter this demo."""

import argparse
import json
import math
import random
from pathlib import Path
from statistics import mean

from workshop.forecast_gate import Row, Spec, fit


def games(start, count, reverse=False):
    for game in range(start, start + count):
        rng = random.Random(137 + game)
        bias = rng.uniform(-0.09, 0.09)
        for play in range(8):
            gap = rng.uniform(1, 7)
            side = rng.choice([-1, 1])
            speed = rng.uniform(5, 7)
            drift = rng.uniform(-1, 1)
            straight = (1.5 * speed, 1.5 * drift)
            cut = (straight[0] - 2, straight[1] + side * 4)
            # In the stress run only the future changes, never the observed prefix.
            likely = (gap < 4) != reverse
            center = (
                cut if rng.random() < ((0.85 if likely else 0.15) + bias) else straight
            )
            actual = (center[0] + rng.gauss(0, 0.65), center[1] + rng.gauss(0, 0.65))
            yield (
                game,
                play,
                Row(
                    game,
                    (gap, side, speed, drift),
                    {"Straight": straight, "Cut": cut},
                    actual,
                ),
            )


def evaluate(policy, reverse):
    rows = []
    for game, play, row in games(40, 12, reverse):
        index, points = policy.decide(row.x, row.fixed)
        misses = [math.dist(p, row.y) for p in points]
        rows.append(
            {
                "game": game,
                "play": play,
                "x": row.x,
                "paths": points,
                "actual": row.y,
                "pick": index,
                "errors": misses,
            }
        )
    return rows


def study():
    development = [r for _, _, r in games(0, 40)]
    policy = fit(development, (Spec(), Spec(0), Spec(2)), folds=4, seed=32)
    control = fit(
        development, (Spec(), Spec(0), Spec(2)), folds=4, seed=32, control_seed=73
    )
    out = {}
    for name, flip in [("Usual tendency", False), ("Reversed tendency", True)]:
        rows = evaluate(policy, flip)
        shuffled = evaluate(control, flip)

        def loss(batch, j=None):
            return mean(r["errors"][r["pick"] if j is None else j] for r in batch)

        out[name] = {
            "rows": rows,
            "summary": {
                "Straight": loss(rows, 0),
                "Cut": loss(rows, 1),
                "Learned": loss(rows),
                "Shuffled": loss(shuffled),
                "Best fixed in training": loss(rows, policy.constant),
            },
        }
    return out


def fallback(report):
    trial = report["Usual tendency"]["rows"][0]
    text = f"<strong>Game 41 · Play 1</strong><p>The defender is {trial['x'][0]:.2f} yards to one side. Which path ends closer?</p>"
    for index, name in enumerate(("Straight", "Cut")):
        text += f"<details><summary>{name}</summary><p>"
        for mode, batch in report.items():
            miss = batch["rows"][0]["errors"][index]
            text += f"{mode} · {miss:.2f} yards off<br>"
        text += "</p></details>"
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--scores",
        action="store_true",
        help="Print both scenarios after making your prediction",
    )
    args = parser.parse_args()
    report = study()
    page = (
        Path(__file__)
        .with_name("routes.html")
        .read_text()
        .replace("<!--PREVIEW-->", fallback(report))
        .replace("/*STUDY*/", json.dumps(report, allow_nan=False))
    )
    with args.out.open("x") as f:
        f.write(page)
    if args.scores:
        print(json.dumps({k: v["summary"] for k, v in report.items()}, indent=2))
