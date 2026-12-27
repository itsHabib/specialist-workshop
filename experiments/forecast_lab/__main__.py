"""Run the fixed, local selector exercise and export one offline report."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from workshop.forecast_trial import config, digest, evaluate
from .worlds import TITLES, generate


def write(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def lines(path, rows):
    with path.open("x", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def prepare(world, folder=None):
    inputs, labels, split = generate(world)
    by_phase = {
        phase: [y for y in labels if y["group"] in groups]
        for phase, groups in split.items()
    }
    key = dict(
        seed=137, labels_sha256=digest(labels),
        generator_sha256=sha256(Path(__file__).with_name("worlds.py").read_bytes()).hexdigest(),
    )
    if folder:
        folder.mkdir(parents=True, exist_ok=False)
        write(folder / "config.json", config(inputs[0]))
        write(folder / "split.json", split)
        lines(folder / "inputs.jsonl", inputs)
        lines(folder / "labels.jsonl", labels)
    return inputs, by_phase.__getitem__, split, key


def run(*, evidence_dir=None, timings=None):
    panels = {
        name: prepare(name, evidence_dir / name if evidence_dir else None)
        for name in TITLES
    }
    results = []
    for name, (inputs, labels, split, key) in panels.items():
        def lock(plan):
            write(folder / "recipe.json", plan)

        def commit(forecasts, receipt):
            lines(folder / "forecasts.jsonl", forecasts)
            write(folder / "checkpoint.json", receipt)

        folder = evidence_dir / name if evidence_dir else None
        result = evaluate(
            inputs, labels, split, id=name, title=TITLES[name], key=key,
            timings=timings.setdefault(name, {}) if timings is not None else None,
            lock=lock if folder else None, commit=commit if folder else None,
        )
        results.append(result)
    return dict(schema="forecast-trial/v1", worlds=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="fresh result file")
    parser.add_argument("--evidence-dir", type=Path, help="fresh folder for independent scoring")
    parser.add_argument("--timings", type=Path, help="optional separate timing file")
    args = parser.parse_args()
    times = {} if args.timings else None
    result = run(evidence_dir=args.evidence_dir, timings=times)
    write(args.out, result)
    if times is not None:
        write(args.timings, times)
    for world in result["worlds"]:
        print(world["id"], world["decision"]["status"], world["comparator"])


if __name__ == "__main__":
    main()
