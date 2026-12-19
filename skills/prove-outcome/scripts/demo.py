"""Run an actual record transfer in memory. No model or network needed."""

import json
import subprocess
import sys
from pathlib import Path


SKILL = Path(__file__).resolve().parents[1]
GOAL = SKILL / "references/goal.json"


def transfer(items, key, order):
    exported = {item[key]: item for item in items}
    text = json.dumps(exported, sort_keys=order == "sorted")
    return list(json.loads(text).values())


def measure(items, received):
    """Independent comparison at the destination, keyed by stable identity."""
    left = {item["id"]: item for item in items}
    right = {item["id"]: item for item in received}

    def changed(field):
        return sum(left[k][field] != right[k][field] for k in left.keys() & right.keys())

    return {"identities": len(left.keys() ^ right.keys()),
            "labels": changed("label"), "values": changed("value"),
            "round_trip": int(items == received)}


def observe(form, examples, run):
    plans = json.loads(GOAL.read_text(encoding="utf-8"))["plans"]
    form["run"] = run
    for plan, cases in form["observations"].items():
        for case in cases:
            items = [dict(id=i, label=t, value=n) for i, t, n in examples[case]]
            cases[case] = measure(items, transfer(items, **plans[plan]["settings"]))
    return form


def main(destination):
    destination.mkdir(parents=True, exist_ok=False)

    def save(name, data):
        path = destination / name
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def run(mode, *args):
        cmd = [sys.executable, "-IS", str(SKILL / "scripts/outcome.py"), mode, str(GOAL), *args]
        return subprocess.check_output(cmd, text=True, encoding="utf-8")

    print("Synthetic trial. Ranks are illustrative.\n" + run("plan"))
    examples = {
        "short": [("a", "One", "read")],
        "same-label": [("a", "Spring", "first"), ("b", "Spring", "second")],
        "reordered": [("b", "Two", "later"), ("a", "One", "earlier")],
    }
    dev = save("development.json", observe(json.loads(run("plan", "--form")), examples, "try-1"))
    print(run("compare", dev))
    decision = save("decision.json", json.loads(run("compare", dev, "--json")))
    fresh = {"new-symbols": [("z", "水", "α"), ("a", "水", "β")], "empty": []}
    form = json.loads(run("compare", dev, "--form"))
    evidence = save("fresh.json", observe(form, fresh, "try-2"))
    result = json.loads(run("confirm", dev, decision, evidence, "--json"))
    save("result.json", result)
    print(f"Fresh cases for {result['pick']}: {result['state']}. Receipts in {destination}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 -IS scripts/demo.py NEW_DIRECTORY")
    try:
        main(Path(sys.argv[1]))
    except FileExistsError:
        sys.exit("Choose a new directory to preserve the previous run.")
