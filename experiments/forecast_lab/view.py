"""Render only the four bundled synthetic panels into an offline instrument."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path

from workshop.forecast_trial import digest
from . import worlds

HERE = Path(__file__).resolve().parent


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate report field")
    return obj


def _portable(report):
    # A replay file may hold answers. Never embed arbitrary external rows, HTML,
    # instructions or private context. Repeat the fixed synthetic calculation
    # only as a reproducibility check, using the same exposed synthetic seed.
    from .__main__ import run

    if report.get("schema") != "forecast-trial/v1":
        raise ValueError("unsupported report version")
    if [x["id"] for x in report["worlds"]] != list(worlds.TITLES):
        raise ValueError("only the four built-in simulations may be exported")
    if digest(report) != digest(run()):
        raise ValueError("report differs from this version of the synthetic trial")
    return [
        dict(
            id=w["id"],
            comparator=w["comparator"],
            interval=w["decision"]["interval"],
            status=w["decision"]["status"],
            stamp=w["receipt"]["predictions_sha256"],
            rows=[
                [
                    r["group"],
                    r["case"],
                    r["context"]["cue"],
                    r["baseline"],
                    r["outcome"],
                    r["choices"],
                ]
                for r in w["cases"]
            ],
        )
        for w in report["worlds"]
    ]


def render(report):
    data = json.dumps(_portable(report), separators=(",", ":"), allow_nan=False)

    def read(name):
        return (HERE / name).read_text(encoding="utf-8")

    style = read("view.css")
    script = read("view.js").replace("[]/* records */", data.replace("<", "\\u003c"))

    def pin(text):
        return base64.b64encode(sha256(text.encode("utf-8")).digest()).decode("ascii")

    return (
        read("view.html")
        .replace("/* stylesheet */", style)
        .replace("/* behavior */", script)
        .replace("SCRIPT_DIGEST", pin(script))
        .replace("STYLE_DIGEST", pin(style))
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    try:
        if args.report.stat().st_size > 2_000_000:
            raise ValueError("expected the small bundled report")
        report = json.loads(
            args.report.read_text(encoding="utf-8"), object_pairs_hook=_object
        )
        document = render(report)
        with args.out.open("x", encoding="utf-8") as f:
            f.write(document)
    except (
        OSError,
        TypeError,
        AttributeError,
        ValueError,
        KeyError,
        OverflowError,
        RecursionError,
    ) as exc:
        cli.error(str(exc))
    print(f"Offline forecast lab · {args.out}")


if __name__ == "__main__":
    main()
