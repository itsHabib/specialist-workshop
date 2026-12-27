"""Compare judged attempts before and after training, paired by case."""

import json
from math import comb
from statistics import mean

from workshop.scaling import interval


def audit(rows):
    """Each case has two lists of boolean grades and chosen zero-based indices."""
    seen = set()
    buckets = {}
    n = None
    for row in rows:
        if type(row) is not dict or set(row) != {
            "group",
            "case",
            "slice",
            "before",
            "after",
        }:
            raise ValueError("Expected group, case, slice, before, after")
        group, case, label = (row[k] for k in ("group", "case", "slice"))
        if (
            any(type(x) is not str or not x.strip() for x in (group, case, label))
            or (group, case) in seen
        ):
            raise ValueError("Missing identifier or duplicate case within group")
        seen.add((group, case))
        pair = []
        for stage in ("before", "after"):
            arm = row[stage]
            if type(arm) is not dict or set(arm) != {"grades", "chosen"}:
                raise ValueError("Need grades and chosen")
            grades, i = arm["grades"], arm["chosen"]
            if (
                type(grades) is not list
                or not grades
                or any(type(x) is not bool for x in grades)
                or type(i) is not int
                or not 0 <= i < len(grades)
            ):
                raise ValueError("Need boolean grades and valid choice index")
            if n is None:
                n = len(grades)
            if len(grades) != n:
                raise ValueError("Unequal sampling budgets")
            hits = sum(grades)
            metrics = {
                "chosen": int(grades[i]),
                "covered": int(hits > 0),
                "missed_choice": int(hits > 0 and not grades[i]),
            }
            for k in sorted({1, n, *[k for k in (2, 4, 8, 16) if k < n]}):
                metrics[f"pass@{k}"] = 1 - comb(n - hits, k) / comb(n, k)
            pair.append(metrics)
        buckets.setdefault(label, {}).setdefault(group, []).append((case, *pair))
    if not seen:
        raise ValueError("Empty study")
    result = {}
    for label, groups in sorted(buckets.items()):
        batches = [[row[1:] for row in groups[g]] for g in sorted(groups)]
        metrics = {}
        for key in batches[0][0][0]:
            a, b = (
                [mean(pair[i][key] for pair in batch) for batch in batches]
                for i in (0, 1)
            )
            metrics[key] = {
                "before": mean(a),
                "after": mean(b),
                **interval([y - x for x, y in zip(a, b)]),
            }
        transitions = {key: 0 for key in ("lost", "gained", "kept", "neither")}
        lost_cases = {"no_correct_sample": [], "correct_skipped": []}
        for group in sorted(groups):
            for case, left, right in groups[group]:
                if left["chosen"] and not right["chosen"]:
                    lost_cases[
                        "correct_skipped" if right["covered"] else "no_correct_sample"
                    ].append([group, case])
            for _, left, right in groups[group]:
                transitions[
                    ("neither", "gained", "lost", "kept")[
                        2 * left["chosen"] + right["chosen"]
                    ]
                ] += 1
        result[label] = {
            "groups": len(groups),
            "lost_cases": lost_cases,
            "raw_chosen_counts": transitions,
            "metrics": metrics,
        }
    return {"attempts": n, "slices": result}


if __name__ == "__main__":
    import sys

    print(
        json.dumps(
            audit(json.loads(line) for line in sys.stdin), indent=2, allow_nan=False
        )
    )
