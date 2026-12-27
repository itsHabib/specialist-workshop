"""Write one experiment receipt, including scoring rows, without a server."""

import argparse
import json
from pathlib import Path

from workshop.teaching_trial import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=261226)
    parser.add_argument("--passes", type=int, default=12)
    parser.add_argument("--share", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run(seed=args.seed, passes=args.passes, share=args.share)
        with args.out.open("x", encoding="utf-8") as receipt:
            json.dump(report, receipt, allow_nan=False)
            receipt.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(report["checkpoint"], args.out)
    for k, p in report["panels"].items():
        print(k, "transfer" if p["transfer"] else "hold", p["soft_group_wins"])


if __name__ == "__main__":
    main()
