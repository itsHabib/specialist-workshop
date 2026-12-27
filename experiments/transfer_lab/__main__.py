"""Offline entry point. Submission data is never executed."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from .coach import DEMO, investigate, recommend
from .strict_json import loads


def read(path):
    return loads(Path(path).read_text(encoding="utf-8"))


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()


def packet(tasks):
    prompts = [dict(id=t["id"], problem=t["problem"], examples=t["examples"],
                    inputs=[c["input"] for c in t["cases"]]) for t in tasks]
    return {"exam": fingerprint(prompts), "tasks": prompts}


def grade(tasks, entries):
    from .scoring import score
    digest = packet(tasks)["exam"]
    for entry in entries.values():
        if not isinstance(entry, dict) or entry.get("exam") != digest:
            raise ValueError("submission is for a different exam")
    report = score(tasks, entries)
    report["exam"] = digest
    report["grading_key_sha256"] = fingerprint(tasks)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action")
    commands.add_parser("demo")
    pairfold = commands.add_parser("pairfold", help="check ordered-pair parity for all lengths")
    pairfold.add_argument("mode", choices=("prompt", "reward", "verify", "repair", "recipe"))
    pairfold.add_argument("pairs", nargs="*", help="ordered pairs such as aa ab")
    choose = commands.add_parser("select")
    choose.add_argument("index", type=int, choices=range(1,10))
    choose.add_argument("--pick", choices=tuple("ABCDEFGH"))
    probe = commands.add_parser("probe")
    probe.add_argument("path", nargs="?")
    probe.add_argument("--exact", action="store_true")
    commands.add_parser("diagnose").add_argument("path")
    commands.add_parser("find").add_argument("words")
    commands.add_parser("list")
    card = commands.add_parser("try")
    card.add_argument("id")
    card.add_argument("--reveal", action="store_true")
    for cmd in ["packet", "score"]:
        part = commands.add_parser(cmd)
        part.add_argument("--seed", required=True, type=int)
        if cmd == "score":
            part.add_argument("directory", type=Path)
    a = cli.parse_args()
    try:
        if a.action in (None, "demo"):
            print("A reviewer accepts a single result. Did this change help?")
            for row in DEMO:
                print("{id}  {view:7}  {base:6} -> {candidate:6}  needed {expected}".format(**row))
            r = investigate(DEMO)
            print(f"Both versions got {r['base']}/{r['total']}. The change fixed b and broke c.")
            print("Both looked identical. Check whether the result was verified before accepting it.")
            print("Next: run 'list' for practice or 'diagnose cases.json' on your own predictions.")
            return
        if a.action == "pairfold":
            from .pairfold import MAX_BYTES, reward, student_prompt, verify, repair_outputs
            if a.mode == "prompt":
                print(student_prompt(a.pairs))
                return
            from .recipe import check_recipe
            evaluate = {"reward": reward, "verify": verify, "repair": repair_outputs,
                        "recipe": check_recipe}[a.mode]
            result = evaluate(a.pairs, sys.stdin.buffer.read(MAX_BYTES + 1))
        elif a.action == "diagnose":
            result = investigate(read(a.path))
        elif a.action == "select":
            from .selection import MENU, BRIEFS, trial
            key = list(BRIEFS)[a.index - 1]
            result = trial(key, a.pick) if a.pick else {"question": BRIEFS[key], "rules": MENU}
        elif a.action == "probe":
            from .probe import DEMO as probes, exact_small, suggest
            result = (exact_small if a.exact else suggest)(read(a.path) if a.path else probes)
        elif a.action in ("packet", "score"):
            from .exam import tasks
            items = tasks(a.seed)
            if a.action == "packet":
                result = packet(items)
            else:
                result = grade(items, {arm: read(a.directory / (arm + ".json"))
                                       for arm in ("small", "current", "coached", "strong")})
        else:
            from .library import lessons
            cards = lessons()
            if a.action == "list":
                for item in cards:
                    print(item["id"], item["family"], item["problem"], sep=" | ")
                return
            if a.action == "find":
                result = recommend(cards, a.words)
                if not result:
                    cli.error("no matching words, use list to browse")
            else:
                match = next((c for c in cards if c["id"] == a.id), None)
                if not match:
                    cli.error("unknown lesson, use list")
                if a.reveal:
                    result = match
                else:
                    result = {k: match[k] for k in ("id", "problem", "input", "temptation")}
                    result["challenge"] = "Predict both outputs. Which fact does the shortcut lose?"
        print(json.dumps(result, allow_nan=False, indent=2))
    except (ValueError, OSError, RecursionError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
