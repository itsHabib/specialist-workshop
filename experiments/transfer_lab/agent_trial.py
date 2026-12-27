"""Generate a blind repair batch or independently check a submitted vector."""
import json
import random
import sys

from .pairfold import verify


def cases():
    for i in range(12):
        r = random.Random(5618 + i)
        letter = "abcdef"[i % 6]
        size = 16
        cycle = r.sample(range(size), size)
        states = range(size)
        idx = [cycle.index(x) for x in states]
        bad = 4 + (i * 7) % 12
        machine = {
            "identity": cycle[0],
            "letters": [cycle[int(c == letter)] for c in "abcdef"],
            "merge": [[cycle[(idx[a]+idx[b]) % size] for b in states] for a in states],
            "out": [int(idx[x] % 4 >= 2) for x in states],
        }
        machine["out"][cycle[bad]] ^= 1
        relation = [letter * 2]
        error = verify(relation, json.dumps(machine))
        witness = error["counterexample"]
        assert witness == letter * bad
        assert error["expected"] == (bad*(bad-1)//2) % 2
        yield relation, machine, cycle, witness


def prompt(mode):
    lines = [
        "Repair 12 independent counters. Each counts occurrences of its indicated letter.",
        "Each cycle lists state IDs in order, starting at count 0. Advance one position",
        "per occurrence, wrapping after 16. The bit string is indexed by state ID 0..15,",
        "NOT by cycle position. At count n the required bit is n*(n-1)/2 modulo 2.",
        "Exactly one state has a flipped bit per counter. Return its state ID.",
        "Return ONLY a JSON array of 12 integers, in row order. No explanation."
    ]
    for i, (_, m, cycle, w) in enumerate(cases()):
        bits = "".join(map(str, m["out"]))
        line = f"Row {i+1} letter {w[0]} cycle {cycle} bits {bits}"
        if mode == "witness":
            line += f" Shortest failing input: {w}"
        elif mode == "trace":
            line += f" Shortest failing input: {w}. Count: {len(w)} (zero-based cycle index)."
        elif mode != "blind":
            raise ValueError(mode)
        lines.append(line)
    return "\n".join(lines)


def grade(answers):
    if type(answers) is not list or len(answers) != 12:
        raise ValueError("expected 12 submissions")
    results = []
    for answer, (relation, machine, _, _) in zip(answers, cases()):
        if type(answer) is not int or not 0 <= answer < 16:
            results.append(False)
            continue
        machine["out"][answer] ^= 1
        results.append(verify(relation, json.dumps(machine))["ok"])
    return {"correct": sum(results), "verified": results}


if __name__ == "__main__":
    mode = sys.argv[1]
    print(json.dumps(grade(json.load(sys.stdin))) if mode == "grade" else prompt(mode))
