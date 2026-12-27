"""Repeat the teaching trial on the same 128 synthetic seeds for every reader."""

import argparse
import json
from pathlib import Path
from statistics import mean

from workshop.teaching_trial import run

FIRST = 734100
COUNT = 128


def sweep(first=FIRST, count=COUNT):
    """One vote per generated problem. Both cue settings reuse the same fit."""
    if type(count) is not int or not 1 <= count <= COUNT:
        raise ValueError("Choose between 1 and 128 independent seeds.")
    if type(first) is not int or first < 0 or first + count > 1000000:
        raise ValueError("Seeds must be in 0..999999.")
    runs = []
    for seed in range(first, first + count):
        trial = run(seed=seed, passes=12, share=100)
        entry = {"seed": seed, "checkpoint": trial["checkpoint"]}
        for key, panel in trial["panels"].items():
            entry[key] = {k: panel[k] for k in ("transfer", "changes", "checks")}
        runs.append(entry)
    summary = {}
    for key in ("stable", "reversed"):
        tests = [item[key] for item in runs]
        summary[key] = {
            "passes": sum(t["transfer"] for t in tests),
            "mean_gain": {
                c: mean(t["checks"][c]["saved"] for t in tests)
                for c in ("hard", "rotated")
            },
            "fewer_wrong": sum(
                t["changes"]["improved"] > t["changes"]["harmed"] for t in tests
            ),
            "more_wrong": sum(
                t["changes"]["improved"] < t["changes"]["harmed"] for t in tests
            ),
            "unchanged_calls": sum(
                t["changes"]["improved"] == t["changes"]["harmed"] == 0 for t in tests
            ),
        }
    return {
        "seeds": count,
        "passes": 12,
        "share": 100,
        "summary": summary,
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.out.open("x", encoding="utf-8") as f:
            report = sweep()
            json.dump(report, f, allow_nan=False, indent=2)
            f.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(report["seeds"], "synthetic runs per setting")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
