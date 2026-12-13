"""Compare the measurement queue with uniform sampling on generated messages."""

import argparse
import json
from itertools import count
from pathlib import Path
from random import Random
from statistics import median
from sys import version
from zlib import ZLIB_RUNTIME_VERSION

from decision_workshop import check, measure, search
from workshop import message_example as example


CONDITIONS = ("random_start", "longest_start")
EXTRA = 6


def messages(seed, split, size, seen):
    pairs = []
    for i in range(size):
        for attempt in count():
            batch = f"trial-{seed}-{split}-{attempt}"
            payload = example._message(batch, i)
            if payload not in seen:
                break
        seen.add(payload)
        pairs.append((example._case(batch, i, observed=split == "check"), payload))
    if split == "train":
        Random(f"order-{seed}").shuffle(pairs)
    inputs = {}
    rows = []
    for i, (row, payload) in enumerate(pairs):
        key = f"{seed}-{split}-{i:02d}"
        rows.append(dict(row, id=key, group=key, split=split))
        inputs[key] = payload
    return rows, inputs


def observe(project, inputs, key, trace, reasons):
    receipt = example._observe(inputs[key])
    trace.append(dict(id=key, reasons=reasons, **receipt))
    return measure.complete_case(project, key, {"gzip": receipt["saved"]})


def fit(seed, condition, project, inputs):
    keys = list(inputs)
    if condition == "longest_start":
        keys.sort(key=lambda key: -len(inputs[key]))
    initial = []
    for key in keys[:8]:
        project = observe(project, inputs, key, initial, [condition])

    rng = Random(f"uniform-{condition}-{seed}")
    arms = {}
    for arm in ("zero_extra", "uniform", "priority"):
        training = project
        trace = []
        for _ in range(0 if arm == "zero_extra" else EXTRA):
            if arm == "priority":
                request = measure.inspect_training(training, limit=1)["requests"][0]
                key, reasons = request["id"], request["reasons"]
            else:
                key = rng.choice([row["id"] for row in training["cases"]
                                  if row["values"]["gzip"] is None])
                reasons = ["Uniform sample without replacement"]
            training = observe(training, inputs, key, trace, reasons)
        result = search.search(training, budget=6)
        if result["complete"] != 8 + len(trace):
            raise ValueError("Training measurements did not match the budget.")
        arms[arm] = {"measurements": trace, "search": result}
    return {"initial": initial, "arms": arms}


def trial(seed):
    seen = set()
    rows, inputs = messages(seed, "train", 32, seen)
    project = {"task": example._task(), "unit": "bytes saved", "cases": rows}
    runs = {name: fit(seed, name, project, inputs) for name in CONDITIONS}
    # All choices are final before the first check message exists.
    cases, fresh = messages(seed, "check", 64, seen)
    for run in runs.values():
        scores = {}
        for arm, record in run["arms"].items():
            report = check.compare(project, cases, record["search"]["model"])
            if report["scored"] != len(cases) or report["groups"] != len(cases):
                raise ValueError("Every arm must score every fresh group.")
            record["check"] = report
            scores[arm] = report["net"]
            scores.update({item["action"]: item["net"] for item in report["fixed"]})
        run["net_bytes"] = scores
        run["priority_minus_uniform"] = scores["priority"] - scores["uniform"]
    return {"seed": seed, "runs": runs, "training_pool": project, "check_cases": cases,
            "messages": {key: data.decode() for key, data in (inputs | fresh).items()}}


def summarize(results, condition):
    scores = {r["seed"]: r["runs"][condition]["net_bytes"] for r in results}

    def paired(arm, control):
        diffs = {seed: row[arm] - row[control] for seed, row in scores.items()}
        values = diffs.values()
        return {"net_bytes": sum(values), "median_bytes": median(values),
                "wins": sum(d > 0 for d in values), "losses": sum(d < 0 for d in values),
                "ties": sum(d == 0 for d in values), "worst_bytes": min(values),
                "worst_seed": min(diffs, key=diffs.get)}

    totals = {arm: sum(row[arm] for row in scores.values()) for arm in next(iter(scores.values()))}
    return {"seeds": len(scores), "total_bytes_saved": totals,
            "priority_minus_uniform": paired("priority", "uniform"),
            "priority_minus_zero_extra": paired("priority", "zero_extra"),
            "uniform_minus_zero_extra": paired("uniform", "zero_extra"),
            "priority_minus_gzip": paired("priority", "gzip"),
            "priority_minus_plain": paired("priority", "plain")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=41000)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True, help="New file for the complete trace")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    results = [trial(seed) for seed in range(args.start, args.start + args.count)]
    summary = {name: summarize(results, name) for name in CONDITIONS}
    report = {"python": version, "zlib": ZLIB_RUNTIME_VERSION, "start": args.start,
              "extra_measurements": EXTRA, "summary": summary, "trials": results}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
