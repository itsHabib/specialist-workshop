"""Paired scaling diagnostic. Scores are fractions, higher is better."""

import math
import random
from itertools import pairwise
from statistics import mean


def panel(rows):
    cells = {}
    for r in rows:
        if not isinstance(r, dict):
            raise TypeError("Expected JSON objects")
        for key in ("group", "method"):
            if not isinstance(r.get(key), str) or not r[key].strip():
                raise ValueError("Missing group or method")
        for key in ("steps", "width"):
            if type(r.get(key)) is not int or r[key] <= 0:
                raise ValueError("Need positive integer steps and width")
        for key in ("joint", "stable", "edited"):
            if type(r.get(key)) not in (float, int) or not 0 <= r[key] <= 1:
                raise ValueError("Scores must be fractions")
        key = (r["method"], r["width"], r["steps"], r["group"])
        if key in cells:
            raise ValueError("Duplicate observation")
        cells[key] = r
    if not cells:
        raise ValueError("Empty study")
    methods, widths, steps, groups = [sorted(set(x)) for x in zip(*cells)]
    if len(cells) != math.prod(map(len, (methods, widths, steps, groups))):
        raise ValueError("Unpaired or missing measurements")
    if len(steps) != 4 or any(b != 2 * a for a, b in pairwise(steps)):
        raise ValueError("Need four successive doublings")
    return cells, methods, widths, steps, groups


def interval(deltas):
    """Descriptive paired group bootstrap, not a population guarantee."""
    rng = random.Random(127)
    n = len(deltas)
    draws = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(1000))
    return {
        "delta": mean(deltas),
        "low": draws[24],
        "high": draws[974],
        "worse": sum(d < 0 for d in deltas),
    }


def forecast(first_three):
    if len(first_three) != 3:
        raise ValueError("Only three development scores allowed")
    a, _, c = first_three
    return min(1.0, max(0.0, c + (c - a) / 2))


def diagnose(rows):
    cells, methods, widths, steps, groups = panel(rows)
    curves = []
    for method in methods:
        for width in widths:
            series = [[cells[method, width, s, g] for g in groups] for s in steps]
            summary = [
                {k: mean(r[k] for r in batch) for k in ("joint", "stable", "edited")}
                for batch in series
            ]
            pred = [
                forecast([batch[i]["joint"] for batch in series[:3]])
                for i in range(len(groups))
            ]
            actual = [r["joint"] for r in series[-1]]
            flat = [r["joint"] for r in series[-2]]
            error = mean(abs(a - b) for a, b in zip(pred, actual))
            naive = mean(abs(a - b) for a, b in zip(flat, actual))
            effects = {
                key: interval([b[key] - a[key] for a, b in zip(*series[-2:])])
                for key in ("joint", "stable", "edited")
            }
            holds = []
            if effects["joint"]["worse"]:
                holds.append("Some groups regressed on the joint task")
            if len(groups) < 10:
                holds.append("Fewer than ten independent groups")
            if error >= naive - 1e-12:
                holds.append("Trend did not beat repeating the last score")
            if effects["joint"]["low"] <= 0:
                holds.append("No clear gain on the last doubling")
            if effects["stable"]["low"] < -0.02:
                holds.append("Retention risk exceeds two points")
            if any(
                b["stable"] - a["stable"] < -0.10 - 1e-12 for a, b in zip(*series[-2:])
            ):
                holds.append("At least one group lost over ten retention points")
            curves.append(
                {
                    "method": method,
                    "width": width,
                    "scores": summary,
                    "forecast": mean(pred),
                    "mae": error,
                    "flat_mae": naive,
                    "last_change": effects,
                    "holds": holds,
                    "decision": "hold" if holds else "replicate on fresh groups",
                }
            )
    comparisons = []
    for i, left in enumerate(curves):
        for right in curves[i + 1 :]:
            if left["method"] != right["method"] and left["width"] != right["width"]:
                continue

            def last(c, group):
                return cells[c["method"], c["width"], steps[-1], group]

            changes = {
                k: interval([last(right, g)[k] - last(left, g)[k] for g in groups])
                for k in ("joint", "stable", "edited")
            }
            comparisons.append(
                {
                    "left": [left["method"], left["width"]],
                    "right": [right["method"], right["width"]],
                    "changes": changes,
                }
            )
    return {
        "groups": len(groups),
        "steps": steps,
        "curves": curves,
        "comparisons": comparisons,
    }
