"""Can a later clue teach a better early decision? Try a synthetic example, or compare your own paired probabilities."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
import sys

from workshop import decision_cost, forecast_distill, teaching_trial

if sys.version_info < (3, 10):
    # These two modules only pass finite sequences to zip. Keep the length
    # check on 3.9 without changing builtins or relaxing a single comparison.
    def checked_zip(*items, strict=False):
        if strict and len({len(item) for item in items}) > 1:
            raise ValueError("unequal lengths")
        return zip(*items)

    forecast_distill.zip = teaching_trial.zip = checked_zip


def count(rows, t):
    fixed = broken = 0
    gain = Fraction(0)
    example = None
    for i, (actual, before, after) in enumerate(rows, 1):
        old, new = before >= t, after >= t
        if old == new:
            continue
        if new == actual:
            fixed += 1
        else:
            broken += 1
            if example is None:
                example = {
                    "row": i,
                    "actual": actual,
                    "old_call": int(old),
                    "new_call": int(new),
                }
        gain += (old - new) * (t - actual)
    return {
        "fixed": fixed,
        "broken": broken,
        "net_saved_per_row": str(gain / len(rows)),
        "first_broken": example,
    }


def paired(args):
    if (args.seed, args.passes, args.share) != (None, None, None):
        raise ValueError("Training settings cannot be applied to existing scores.")
    rows = json.loads(args.pairs.read_text(encoding="utf-8"), parse_float=Fraction)
    low, high = (
        Fraction("1/4" if args.low is None else args.low),
        Fraction("3/4" if args.high is None else args.high),
    )
    bounds = decision_cost.window(rows, low, high)
    out = {
        "rows": len(rows),
        "low": str(low),
        "high": str(high),
        **{k: str(v) if v is not None else None for k, v in bounds.items()},
    }
    for name, t in (
        ("low_calls", low),
        ("high_calls", high),
        ("witness_calls", bounds["witness"]),
    ):
        if t is not None:
            out[name] = count(rows, t)
    if (
        "witness_calls" in out
        and out["witness_calls"]["net_saved_per_row"] != out["witness_gain"]
    ):
        raise ValueError("Replaying the loss gave a different score.")
    print(f"{len(rows)} paired decisions. Positive savings favor the new predictions.")
    print(f"Mean squared error saved per row  {out['gain']}")
    if "witness_calls" in out:
        c = out["witness_calls"]
        print(
            f"Loss at cutoff {out['witness']}  {c['fixed']} fixed, {c['broken']} broken."
        )
        print(
            f"Extra cost per row  {-bounds['witness_gain']}   First broken row  {c['first_broken']['row']}"
        )
    else:
        print(f"No added cost detected from {low} through {high} on these rows.")
    return out


def train(args):
    if args.low is not None or args.high is not None:
        raise ValueError("--low and --high require --pairs")
    settings = {
        k: v
        for k, v in vars(args).items()
        if k in {"seed", "passes", "share"} and v is not None
    }
    result = teaching_trial.run(**settings)
    c = result["config"]
    print("Will a moving point finish higher than it started?")
    print("Call it now. A missed rise costs three points and a false alarm costs one.")
    print("Only the teacher sees a later reading during practice.")
    print("Should we use its hints to train a student that must decide earlier?")
    print(
        f"\nSeed {c['seed']}   Passes {c['passes']}   Hints {c['share']}%   384 held points"
    )
    for k, p in result["panels"].items():
        d = p["decision"]
        print(
            "\nOriginal first cue"
            if k == "stable"
            else "\nFirst cue reversed on the same points"
        )
        print(
            f"Mean squared error (lower wins)   labels {d['baseline_brier']:.5f}   hints {d['candidate_brier']:.5f}"
        )
        print(
            f"Hints win in {p['soft_group_wins']['hard']}/24 groups against labels and {p['soft_group_wins']['rotated']}/24 against shuffled hints."
        )
        print(
            "Passes the probability test."
            if p["transfer"]
            else "Hold. Hints miss the probability test."
        )
        for point in d["points"]:
            print(
                f"  {point['threshold']:>4.0%} cutoff   {point['fixed']:3} fixed   {point['broken']:3} broken"
            )
        quarter = next(x for x in d["points"] if x["threshold"] == 0.25)
        difference = round(4 * quarter["gain"] * d["n"])
        price = (
            (
                f"save {difference}"
                if difference > 0
                else f"cost {abs(difference)} extra"
            )
            if difference
            else "change the cost by 0"
        )
        print(
            f"At 25% (miss 3, false alarm 1), hints {price} {'point' if abs(difference) == 1 else 'points'} across {d['n']} calls."
        )
        e = d["range"]["example"]
        if e:
            print(
                f"At {e['percent']}% hints fix {e['fixed']} calls and break {e['broken']}."
            )
            print(
                f"At {e['percent']}% (penalties sum to 1), added cost is {-100 * e['gain']:.6g} per 100 calls."
            )
        else:
            print("No higher cost found from 25% through 75% on these points.")
    print("\nAt 25%, one miss costs as much as three false alarms.")
    print(
        "On the normalized scale, cutoff t prices a false alarm at t and a miss at 1 minus t."
    )
    print(
        "Try --share 0 as a control. Use --out with a new path to inspect every call."
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--seed", type=int, help="0 to 999999 (default 261226)")
    p.add_argument(
        "--passes",
        type=int,
        choices=teaching_trial.PASSES,
        help="training passes (default 12)",
    )
    p.add_argument(
        "--share",
        type=int,
        choices=teaching_trial.SHARES,
        help="percentage of hints (default 100)",
    )
    p.add_argument(
        "--pairs",
        type=Path,
        help="instead, read JSON rows [answer, old probability, new probability]",
    )
    p.add_argument("--low", help="lower cutoff with --pairs (default 1/4)")
    p.add_argument("--high", help="upper cutoff with --pairs (default 3/4)")
    p.add_argument("--out", type=Path, help="write a new JSON file, never overwrite")
    args = p.parse_args()
    try:
        result = paired(args) if args.pairs else train(args)
        if args.out:
            raw = json.dumps(result, allow_nan=False, ensure_ascii=False)
            with args.out.open("x", encoding="utf-8") as f:
                f.write(raw + "\n")
            print("Saved", args.out)
    except (OSError, ValueError, ZeroDivisionError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
