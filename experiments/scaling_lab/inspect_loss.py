"""Replay a loss between adjacent checkpoints and test one omitted update."""

import argparse
import json

from workshop.retention import retention

from .trial import world


def compare(a, b):
    """Restrict evaluation to unchanged entries, using the same directory."""
    if a["target"] != b["target"] or a["original"] != b["original"]:
        raise ValueError("Different directories")

    def unchanged(values):
        return {str(k): values[k] for k in range(6, 24)}

    return retention(
        unchanged(a["target"]), unchanged(a["after"]), unchanged(b["after"])
    )


def investigate(seed=1, width=12, replay=True, end=96, entry=13):
    """Find the first observed loss, then replay without its triggering update."""
    if end not in (48, 96, 192) or type(end) is not int:
        raise ValueError("Pick the end of a measured doubling")
    if type(entry) is not int or not 6 <= entry < 24:
        raise ValueError("Choose an unchanged entry from 6 to 23")
    trace = []
    runs = {r["steps"]: r for r in world(seed, width, replay, watch=entry, trace=trace)}
    start = end // 2
    prior, final = runs[start], runs[end]
    audit = compare(prior, final)
    out = {
        "seed": seed,
        "width": width,
        "method": "replay" if replay else "edits",
        "start": start,
        "end": end,
        "entry": entry,
        "audit": audit,
        "expected": final["target"][entry],
        "answer": final["after"][entry],
    }
    if str(entry) not in audit["lost"]:
        return {**out, "intervention": None}

    def winner(scores):
        return max(range(len(scores)), key=scores.__getitem__)

    flips = [r for r in trace[start:end] if winner(r["before"]) != winner(r["after"])]
    first = flips[0]
    alternative = next(
        r for r in world(seed, width, replay, skip=first["step"]) if r["steps"] == end
    )
    return {
        **out,
        "intervention": {
            "omitted": first,
            "switches": [[r["step"], winner(r["after"])] for r in flips],
            "alternative_answer": alternative["after"][entry],
            "alternative_audit": compare(prior, alternative),
            "joint": final["joint"],
            "alternative_joint": alternative["joint"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--width", type=int, choices=[12, 48], default=12)
    parser.add_argument("--method", choices=["edits", "replay"], default="replay")
    parser.add_argument("--end", type=int, choices=[48, 96, 192], default=96)
    parser.add_argument("--entry", type=int, choices=range(6, 24), default=13)
    a = parser.parse_args()
    print(
        json.dumps(
            investigate(a.seed, a.width, a.method == "replay", a.end, a.entry), indent=2
        )
    )


if __name__ == "__main__":
    main()
