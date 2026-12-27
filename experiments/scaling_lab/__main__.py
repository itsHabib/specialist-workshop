"""Run the synthetic trial or inspect a complete JSONL grid."""

import argparse
import json
from pathlib import Path

from workshop.scaling import diagnose

from .inspect_loss import investigate
from .trial import controls, demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, help="local JSONL, otherwise train the demo"
    )
    parser.add_argument("--html", type=Path, help="new standalone, offline report")
    parser.add_argument(
        "--rows", type=Path, help="new JSONL with replayable measurements"
    )
    args = parser.parse_args()
    try:
        rows = (
            [json.loads(line) for line in args.input.read_text().splitlines()]
            if args.input
            else demo()
        )
        report = diagnose(rows)
        report["source"] = "import" if args.input else "synthetic"
        if not args.input:
            report["controls"] = controls(rows)
        if args.html:
            page = Path(__file__).with_name("view.html").read_text()
            bundle = {"report": report, "examples": [] if args.input else rows}
            if not args.input:
                bundle["case"] = investigate()
            data = json.dumps(bundle, allow_nan=False).replace("<", r"\u003c")
            with args.html.open("x", encoding="utf-8") as f:
                f.write(page.replace("__BUNDLE__", data))
        if args.rows:
            with args.rows.open("x", encoding="utf-8") as f:
                for r in rows:
                    print(json.dumps(r, allow_nan=False), file=f)
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
