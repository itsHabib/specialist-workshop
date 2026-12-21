"""Compare four outcomes per case or bound how many cases changed from totals."""

import argparse
import csv
import io
import json
import sys


DEMO = """case,base,a,b,both
p,1,1,1,1
q,0,0,0,1
r,0,0,0,1
s,0,0,0,0
t,0,?,0,0
"""
HEADER = ["case", "base", "a", "b", "both"]


def compare(stream):
    rows = csv.reader(stream, strict=True)
    if next(rows, None) != HEADER:
        raise ValueError("expected header case,base,a,b,both")
    arms = {name: dict(paired=0, gains=0, regressions=0) for name in HEADER[2:]}
    seen = set()
    complete = beats_singles = joint_rescues = joint_breaks = cancelled = 0
    for row in rows:
        if len(row) != 5 or not row[0].strip() or any(x not in ("1", "0", "?") for x in row[1:]):
            raise ValueError(f"line {rows.line_num} needs a case and four values from 1, 0, ?")
        key = row[0].strip()
        if key in seen:
            raise ValueError(f"duplicate case on line {rows.line_num}")
        seen.add(key)
        base, a, b, both = row[1:]
        for counts, value in zip(arms.values(), (a, b, both)):
            if "?" not in (base, value):
                counts["paired"] += 1
                counts["gains"] += base == "0" and value == "1"
                counts["regressions"] += base == "1" and value == "0"
        if "?" in row[1:]:
            continue
        complete += 1
        if a == b == "0" and both == "1":
            beats_singles += 1
            joint_rescues += base == "0"
        joint_breaks += base == a == b == "1" and both == "0"
        cancelled += base == both == "0" and "1" in (a, b)
    if not seen:
        raise ValueError("expected at least one observation")
    if joint_breaks or cancelled:
        probe = ("Replay both orders from the same state on cases harmed by combining changes. "
                 "If reversing order restores success, trace the first overwritten decision. "
                 "If neither order works, test for a shared constraint.")
    elif any(arm["regressions"] for arm in arms.values()):
        probe = ("Repeat baseline on newly broken cases, then toggle the regressing change. "
                 "If baseline also flips, measure instability before attributing the loss.")
    elif joint_rescues:
        probe = ("Replay both orders on cases rescued only together. If order matters, "
                 "trace the handoff. Otherwise test for two independently required outcomes.")
    elif complete < len(seen):
        probe = "Recover missing comparisons on identical inputs before ruling out an interaction."
    elif any(arm["gains"] for arm in arms.values()):
        probe = ("Compare the smallest successful change with both on new groups. "
                 "If their gains coincide case by case, prefer the simpler version.")
    else:
        probe = ("Introduce one known success and one deliberate omission. If the evaluator "
                 "distinguishes them, inspect the first unchanged decision in a failed case.")
    return dict(cases=len(seen), complete=complete, incomplete=len(seen) - complete,
                arms=arms, beats_singles=beats_singles, joint_rescues=joint_rescues,
                joint_breaks=joint_breaks,
                cancelled_rescues=cancelled, next_test=probe)


def bounds(n, base, a, b, both):
    """Exact possible counts for one common cohort with complete binary grades."""
    if n < 1 or any(count < 0 or count > n for count in (base, a, b, both)):
        raise ValueError("need N > 0 and pass counts from 0 through N")

    def exclusive(target, *others):
        # Disjoint alternatives cover the most cases. Nested ones cover the fewest.
        return [max(0, target - sum(others)), min(target, n - max(others))]

    return dict(cases=n, beats_singles=exclusive(both, a, b),
                joint_rescues=exclusive(both, base, a, b),
                joint_breaks=exclusive(n - both, n - base, n - a, n - b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", help="case,base,a,b,both with 1, 0 or ? (use - for stdin)")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--demo-clean", action="store_true", help="Alias for --demo (exits 0)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--totals", type=int, nargs=5, metavar=("N", "BASE", "A", "B", "BOTH"),
                        help="pass counts for the same N fully graded cases in every version")
    args = parser.parse_args()
    is_demo = bool(args.demo or args.demo_clean)
    if sum([args.demo, args.demo_clean, args.csv is not None, args.totals is not None]) != 1:
        parser.error("supply exactly one of --demo, --demo-clean, --totals or a CSV file")
    if args.totals:
        try:
            report = bounds(*args.totals)
        except ValueError as error:
            parser.error(str(error))
        if args.json:
            print(json.dumps(dict(mode="bounds", **report), indent=2))
            return
        print(f"Possible counts assuming the same {report['cases']} fully graded cases.")
        for key, title in (("beats_singles", "Combined version passes where both single changes fail"),
                           ("joint_rescues", "Of those, baseline also fails"),
                           ("joint_breaks", "Only the combined version fails")):
            low, high = report[key]
            print(f"{low} to {high}  {title}")
        return
    try:
        if is_demo:
            result = compare(io.StringIO(DEMO))
        elif args.csv == "-":
            result = compare(sys.stdin)
        else:
            with open(args.csv, encoding="utf-8-sig", newline="") as stream:
                result = compare(stream)
    except (OSError, UnicodeDecodeError, RecursionError, csv.Error, ValueError) as error:
        parser.error(str(error))
    result["synthetic"] = is_demo
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print("Synthetic example" if is_demo else "Saved observations")
    print(f"{result['complete']}/{result['cases']} complete. "
          f"{result['incomplete']} incomplete. Compare each arm only on observed pairs.")
    for arm, counts in result["arms"].items():
        print(f"{arm:4}  {counts['paired']} paired, {counts['gains']} gained, "
              f"{counts['regressions']} regressed")
    print(f"Among complete cases, the combined version beats both singles on {result['beats_singles']}.")
    print(f"{result['joint_rescues']} rescued only together, "
          f"{result['joint_breaks']} broken only together, "
          f"{result['cancelled_rescues']} individual rescues lost together.")
    print(result["next_test"])


if __name__ == "__main__":
    main()
