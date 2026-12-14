"""Compare two real ways of finding a reader's saved articles, with no dependencies.

Run train, then freeze a rule in Workshop before running check. Once you have
downloaded decision.py, run this script without arguments to exercise that rule.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from random import Random
import runpy
import sys


ACTIONS = ["binary", "merge"]
FIELDS = ["id", "group", "split", "current", "number:bookmarks", "number:articles",
          "category:source", "value:binary", "value:merge"]
SIZES = (4, 16, 48, 128)


class Meter:
    """Count the equality and ordering tests between article IDs."""

    def __init__(self):
        self.count = 0

    def compare(self, x, y):
        self.count += 1
        if x == y:
            return 0
        self.count += 1
        return -1 if x < y else 1


def binary(saved, requested, meter):
    hits = []
    for article in requested:
        low, high = 0, len(saved)
        while low < high:
            mid = (low + high) // 2
            order = meter.compare(saved[mid], article)
            if order == 0:
                hits.append(article)
                break
            if order < 0:
                low = mid + 1
            else:
                high = mid
    return hits


def merge(saved, requested, meter):
    hits = []
    i = j = 0
    while i < len(saved) and j < len(requested):
        order = meter.compare(saved[i], requested[j])
        if order == 0:
            hits.append(saved[i])
        if order <= 0:
            i += 1
        if order >= 0:
            j += 1
    return hits


def original(n, m):
    """Compare simple search bounds on the number of visits to a pair of IDs."""
    return "binary" if m * n.bit_length() <= n + m else "merge"


def requests(panel, longer=False):
    counts = (1024, 1536, 2048) if longer else (64, 192, 512)
    for k, count in enumerate(counts):
        for s, source in enumerate(("page", "selection")):
            for replica in range(2):
                reader = panel * 12 + (k * 2 + s) * 2 + replica
                group = f"reader-{reader:04d}"
                rng = Random(730000 + reader)
                catalog = range(reader * 4096, (reader + 1) * 4096)
                saved = sorted(rng.sample(catalog, count))
                if source == "page":
                    start = rng.randrange(len(catalog) - max(SIZES) + 1)
                    pool = catalog[start:start + max(SIZES)]
                else:
                    pool = rng.sample(catalog, max(SIZES))
                for i, size in enumerate(SIZES):
                    state = dict(bookmarks=count, articles=size, source=source)
                    hidden = i == (k + 2*s + replica + panel) % len(SIZES)
                    yield f"{group}-{i}", group, state, saved, sorted(pool[:size]), hidden


def scan_estimate(saved, requested):
    """Estimate how far a merge must walk from the three known endpoints."""
    span = saved[-1] - saved[0] + 1
    portion = min(span, max(0, requested[-1] - saved[0] + 1))
    return round(len(saved) * portion / span)


def estimate_choice(n, m, estimated_scan):
    """Replace the whole list length in the merge estimate with its likely prefix."""
    return "binary" if m * n.bit_length() <= estimated_scan + m else "merge"


def write_choices(output):
    """Reuse the check's inputs. Never look at outcomes to pick an action."""
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["id", "choice"])
    for panel in range(802, 812):
        for key, _, _, saved, requested, _ in requests(panel, panel >= 807):
            choice = estimate_choice(len(saved), len(requested), scan_estimate(saved, requested))
            writer.writerow([key, choice])


def write_inputs(output):
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["id", "number:scan_estimate"])
    for start in (516, 530):
        for i in range(4):
            for key, _, _, saved, requested, _ in requests(start + i):
                writer.writerow([key, scan_estimate(saved, requested)])


def measure(saved, requested, first):
    # Both algorithms must return exactly the right IDs. Measure the chosen one
    # first and run the other as a separate control, never as a feature.
    expected = sorted(set(saved).intersection(requested))
    values = {}
    for action in (first, *[a for a in ACTIONS if a != first]):
        meter = Meter()
        result = {"binary": binary, "merge": merge}[action](saved, requested, meter)
        if result != expected:
            raise ValueError(f"{action} returned incorrect articles")
        values[action] = -meter.count
    return values


def panel_rows(panel, longer, *, program=None, partial=False, estimate=False):
    for key, group, state, saved, requested, hidden in requests(panel, longer):
        current = original(len(saved), len(requested))
        if estimate or (program and "scan_estimate" in program["FEATURES"]):
            state["scan_estimate"] = scan_estimate(saved, requested)
        decision = program["decide"](state, ACTIONS, current) if program else None
        selected = decision["action"] if decision else current
        values = measure(saved, requested, selected)
        if partial and hidden:
            del values["merge" if current == "binary" else "binary"]
        yield key, group, state, current, values, decision


def write_sheet(stage, output):
    training = stage == "train"
    start = {"train": 516, "check": 520, "check2": 534, "check3": 802}[stage]
    enriched = stage == "check3"
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(FIELDS[:7] + (["number:scan_estimate"] if enriched else []) + FIELDS[7:])
    for i in range(4 if training else 10):
        for key, group, state, current, values, _ in panel_rows(
                start+i, i >= 5, partial=training, estimate=enriched):
            writer.writerow([key, group, "train" if training else "check", current, *state.values(),
                             *(values.get(action) for action in ACTIONS)])


def later(program, output):
    for i in range(530, 534):
        for key, group, state, current, values, _ in panel_rows(i, False, program=program, partial=True):
            record = program["observation"](key, group, state, ACTIONS, current, values)
            print(json.dumps(record, allow_nan=False), file=output)


def audit(program, start, longer, panels):
    totals, by_reader = Counter(), Counter()
    for i in range(start, start+panels):
        for _, group, state, current, values, decision in panel_rows(i, longer, program=program):
            action = decision["action"]
            totals["requests"] += 1
            totals["fallbacks"] += int(decision["proposed"] is None)
            totals["original"] -= values[current]
            totals["with_rule"] -= values[action]
            totals["binary"] -= values["binary"]
            totals["merge"] -= values["merge"]
            if "scan_estimate" in state:
                n, m = state["bookmarks"], state["articles"]
                simple = estimate_choice(n, m, state["scan_estimate"])
                totals["with_estimate_only"] -= values[simple]
            by_reader[group] += values[action] - values[current]
    total = sum(by_reader.values())
    totals.update(saved=total, readers=len(by_reader),
                  reader_wins=sum(d > 0 for d in by_reader.values()),
                  reader_losses=sum(d < 0 for d in by_reader.values()),
                  reader_ties=sum(d == 0 for d in by_reader.values()),
                  worst_reader=min(by_reader.values()),
                  without_best=total-max(by_reader.values()))
    if "with_estimate_only" in totals:
        totals["estimate_saves_over_rule"] = totals["with_rule"] - totals["with_estimate_only"]
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = ("demo", "train", "check", "later", "check2", "inputs", "check3", "estimate", "audit")
    parser.add_argument("stage", choices=stages, nargs="?", default="demo")
    parser.add_argument("--rule", type=Path, default=Path(__file__).with_name("decision.py"),
                        help="Your own trusted Python export")
    args = parser.parse_args()
    if args.stage == "estimate":
        return write_choices(sys.stdout)
    if args.stage == "inputs":
        return write_inputs(sys.stdout)
    if args.stage in ("train", "check", "check2", "check3"):
        return write_sheet(args.stage, sys.stdout)
    if not args.rule.is_file():
        parser.error("Save your checked Python rule beside this file as decision.py first.")
    program = runpy.run_path(str(args.rule))
    if args.stage == "later":
        return later(program, sys.stdout)
    if args.stage == "audit":
        start = 812 if "scan_estimate" in program["FEATURES"] else 544
        print(json.dumps({"ordinary": audit(program, start, False, 128),
                          "longer": audit(program, start+128, True, 128)}, indent=2))
        return
    print("Which articles on this page did the reader bookmark?")
    print("Each row checks two searches against the correct list of articles.")
    print("Lower counts mean fewer ID comparisons. Times are not measured.\n")
    enriched = "scan_estimate" in program["FEATURES"]
    if enriched:
        print("Estimate chooses using just the list sizes and where the page ends.")
    extra = f" {'Estimate':<9}" if enriched else ""
    print(f"{'Saved':>6} {'Requested':>10}  {'Original':<9} {'Rule':<8}{extra} {'Binary':>7} {'Merge':>7}  Why")
    for longer in (False, True):
        for _, _, state, current, v, d in list(panel_rows(800+int(longer), longer, program=program))[32:36]:
            n, m = state["bookmarks"], state["articles"]
            extra = f" {estimate_choice(n, m, state['scan_estimate']):<9}" if enriched else ""
            print(f"{n:>6} {m:>10}  {current:<9} {d['action']:<8}{extra} "
                  f"{-v['binary']:>7} {-v['merge']:>7}  {', '.join(d['reasons']) or 'trained rule'}")
    print("\nBinary searches for each ID separately. Merge walks both sorted lists once.")
    if program["RANGES"]:
        print("Outside the training ranges this rule keeps the original choice.")


if __name__ == "__main__":
    main()
