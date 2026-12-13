"""Time four complete bookmark lookups on local synthetic lists. See README.md."""

import argparse
from bisect import bisect_left
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import runpy
from statistics import median, quantiles
import sys
from time import get_clock_info, perf_counter_ns

HERE = Path(__file__).resolve().parent
ROUNDS, REPEATS, SEED = 16, 8, 1701
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
METHODS = ("original", "estimate", "export", "bisect")


# Direct versions of the generator's two searches, with no meter or callbacks.
def binary(saved, articles):
    hits = []
    for article in articles:
        lo, hi = 0, len(saved)
        while lo < hi:
            mid = (lo + hi) // 2
            current = saved[mid]
            if current == article:
                hits.append(article)
                break
            if current < article:
                lo = mid + 1
            else:
                hi = mid
    return hits


def merge(saved, articles):
    hits = []
    i = j = 0
    n, m = len(saved), len(articles)
    while i < n and j < m:
        current, article = saved[i], articles[j]
        if current == article:
            hits.append(current)
            i += 1
            j += 1
        elif current < article:
            i += 1
        else:
            j += 1
    return hits


def bisect(saved, articles, source):
    hits = []
    lo, n = 0, len(saved)
    for article in articles:
        lo = bisect_left(saved, article, lo)
        if lo == n:
            break
        if saved[lo] == article:
            hits.append(article)
            lo += 1
    return hits


def strategies(trial, export):
    original = trial["original"]
    estimate_choice, estimate = trial["estimate_choice"], trial["scan_estimate"]
    decide, actions = export["decide"], trial["ACTIONS"]
    searches = {"binary": binary, "merge": merge}

    def by_lengths(saved, articles, source):
        action = original(len(saved), len(articles))
        return searches[action](saved, articles)

    def by_estimate(saved, articles, source):
        action = estimate_choice(len(saved), len(articles), estimate(saved, articles))
        return searches[action](saved, articles)

    def by_rule(saved, articles, source):
        n, m = len(saved), len(articles)
        state = {"bookmarks": n, "articles": m, "source": source,
                 "scan_estimate": estimate(saved, articles)}
        action = decide(state, actions, original(n, m))["action"]
        return searches[action](saved, articles)

    return dict(zip(METHODS, (by_lengths, by_estimate, by_rule, bisect)))


class CountedID(int):
    """Untimed validation only. The endpoint estimate uses integer arithmetic."""
    tests = 0

    def __eq__(self, other):
        CountedID.tests += 1
        return int(self) == int(other)

    def __lt__(self, other):
        CountedID.tests += 1
        return int(self) < int(other)


def workload(panel):
    return "ordinary" if panel < 1108 else "longer"


def prepare(trial, export, methods):
    panels = {}
    observations = []
    for panel in range(1100, 1116):
        cases = panels[panel] = []
        for key, reader, state, saved, articles, _ in trial["requests"](panel, panel >= 1108):
            source = state["source"]
            cases.append((saved, articles, source))
            expected = sorted(set(saved).intersection(articles))
            n, m = len(saved), len(articles)
            prefix = trial["scan_estimate"](saved, articles)
            current = trial["original"](n, m)
            simple = trial["estimate_choice"](n, m, prefix)
            result = export["decide"]({**state, "scan_estimate": prefix}, trial["ACTIONS"], current)
            choices = dict(zip(METHODS, (current, simple, result["action"], "bisect")))
            actual = trial["measure"](saved, articles, current)
            row = dict(workload=workload(panel), panel=panel, reader=reader, request=key,
                       source=source, bookmarks=n, articles=m, scan_estimate=prefix,
                       matches=len(expected), fallback="|".join(result["reasons"]))
            for name, method in methods.items():
                CountedID.tests = 0
                hits = method(list(map(CountedID, saved)), list(map(CountedID, articles)), source)
                tests = CountedID.tests
                if list(map(int, hits)) != expected:
                    raise ValueError(f"Wrong result for {key} under {name}")
                if name != "bisect" and tests != -actual[choices[name]]:
                    raise ValueError(f"Search comparison mismatch for {key} under {name}")
                row[name + "_action"] = choices[name]
                row[name + "_tests"] = tests
            observations.append(row)
        if len(cases) != 48:
            raise ValueError("Unexpected panel size")
    return panels, observations


def verify(panels, methods):
    for cases in panels.values():
        for saved, articles, source in cases:
            expected = sorted(set(saved).intersection(articles))
            for name, method in methods.items():
                if method(saved, articles, source) != expected:
                    raise ValueError(f"Wrong result under {name}")


def time_blocks(panels, methods):
    rng = Random(SEED)
    order = list(panels)
    per_panel = {panel: list(METHODS) for panel in panels}
    rows = []
    for r in range(ROUNDS):
        rng.shuffle(order)
        for position, panel in enumerate(order):
            names = per_panel[panel]
            if r % 4 == 0:
                rng.shuffle(names)
            cases = list(panels[panel])
            rng.shuffle(cases)
            for slot, idx in enumerate(ORDERS[r % 4]):
                name = names[idx]
                method = methods[name]
                start = perf_counter_ns()
                for _ in range(REPEATS):
                    for saved, articles, source in cases:
                        method(saved, articles, source)
                elapsed = perf_counter_ns() - start
                rows.append(dict(workload=workload(panel), panel=panel, round=r+1,
                                 panel_position=position+1, slot=slot+1, method=name,
                                 calls=REPEATS * len(cases), elapsed_ns=elapsed))
    return rows


def summarize(rows, observations):
    summary = {}
    for kind in ("ordinary", "longer"):
        sample = [row for row in observations if row["workload"] == kind]
        times, calls = Counter(), Counter()
        for row in rows:
            if row["workload"] == kind:
                key = row["method"], row["round"]
                times[key] += row["elapsed_ns"]
                calls[key] += row["calls"]
        report = summary[kind] = {
            "requests": len(sample), "readers": len({r["reader"] for r in sample}),
            "fallbacks": sum(bool(r["fallback"]) for r in sample),
            "methods": {},
        }
        for name in METHODS:
            by_round = []
            changes = []
            for r in range(1, ROUNDS+1):
                if calls[name, r] != len(sample) * REPEATS:
                    raise ValueError("Incomplete timing round")
                by_round.append(times[name, r] / calls[name, r] / 1000)
                changes.append((times[name, r] / times["original", r] - 1) * 100)
            q1, mid, q3 = quantiles(by_round, n=4, method="inclusive")
            report["methods"][name] = dict(
                actions=Counter(row[name + "_action"] for row in sample),
                tests=sum(row[name + "_tests"] for row in sample),
                tests_per_call=sum(row[name + "_tests"] for row in sample) / len(sample),
                median_us=mid, q1_us=q1, q3_us=q3,
                median_paired_time_change_pct=median(changes),
                rounds_faster_than_original=sum(v < 0 for v in changes),
            )
    return summary


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", type=Path, default=HERE / "decision.py",
                        help="Your trusted version 3 export with the scan estimate")
    parser.add_argument("output", type=Path, help="New directory for measurements")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory.")
    generator = HERE / "bookmarks.py"
    if not generator.is_file() or not args.rule.is_file():
        parser.error("Provide bookmarks.py beside this script and a trusted version 3 decision.py.")
    trial = runpy.run_path(str(generator))
    export = runpy.run_path(str(args.rule))
    if set(export.get("FEATURES", {})) != {"bookmarks", "articles", "source", "scan_estimate"}:
        parser.error("Use the third bookmark export with the added scan estimate.")
    methods = strategies(trial, export)
    panels, observations = prepare(trial, export, methods)
    verify(panels, methods)  # Also warm the exact path on plain integer IDs.
    rows = time_blocks(panels, methods)
    verify(panels, methods)
    report = dict(
        python=sys.implementation.name + " " + sys.version.split()[0],
        platform=sys.platform, bisect_module=bisect_left.__module__,
        clock=get_clock_info("perf_counter").implementation,
        seed=SEED, rounds=ROUNDS, repeats_per_block=REPEATS,
        generator_sha256=sha256(generator.read_bytes()).hexdigest(),
        export_sha256=sha256(args.rule.read_bytes()).hexdigest(),
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        experiment=export["EXPERIMENT"], ranges=export["RANGES"],
        results=summarize(rows, observations),
    )
    args.output.mkdir()
    write_csv(args.output / "requests.csv", observations)
    write_csv(args.output / "blocks.csv", rows)
    output = json.dumps(report, indent=2)
    (args.output / "summary.json").write_text(output+"\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
