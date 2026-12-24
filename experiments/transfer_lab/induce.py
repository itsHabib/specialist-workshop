"""Infer small text programs from examples. No generated code is executed."""
import argparse
from itertools import product
import json
import sys

from .probe import suggest

OPS = {
    "reverse": lambda s: s[::-1],
    "rotate": lambda s: s[1:] + s[:1],
    "unique": lambda s: "".join(dict.fromkeys(s)),
    "sort": lambda s: "".join(sorted(s)),
    "double": lambda s: "".join(c * 2 for c in s),
    "even": lambda s: s[::2],
    "odd": lambda s: s[1::2],
    "tail": lambda s: s[1:],
    "init": lambda s: s[:-1],
}


def run(program, text):
    for op in program:
        text = OPS[op](text)
    return text


def _string(s, limit=64):
    if type(s) is not str or len(s) > limit:
        raise ValueError(f"expected a string of at most {limit} characters")
    return s


def challenges():
    """A fixed pool independent of the target, including long and repeated inputs."""
    patterns = ("a", "ab", "abc", "cba", "abbacad", "dcabdbca", "badacabbccdd")
    return [""] + [(pattern * 16)[:n] for n in range(1, 17) for pattern in patterns]


def _rename_check(labels, target):
    # Every operator commutes with strictly increasing symbol renamings.
    # A single violation rejects the entire vocabulary, even at greater depth.
    alphabet = sorted(set(target).union(*labels.keys()))
    for x in sorted(labels):
        for step in (1, -1):
            rename = {c: alphabet[i+step] for i, c in enumerate(alphabet)
                      if 0 <= i+step < len(alphabet)}
            if x and set(x) <= rename.keys():
                new = "".join(rename[c] for c in x)
                if new != target and new not in labels:
                    return dict(source=x, query=new,
                                required="".join(rename[c] for c in labels[x]))
    return None


def infer(examples, target, probes=None):
    """All compositions through depth three. Consensus is local to this target."""
    if type(examples) is not list or not 1 <= len(examples) <= 64:
        raise ValueError("provide 1 to 64 labeled pairs")
    if probes is None:
        probes = challenges()
    if type(probes) is not list or len(probes) > 128:
        raise ValueError("provide at most 128 queries")
    _string(target)
    labels = {}
    for pair in examples:
        if type(pair) is not list or len(pair) != 2:
            raise ValueError("expected [input, output]")
        x, y = _string(pair[0]), _string(pair[1], 512)
        if x == target:
            raise ValueError("keep target unlabeled")
        if labels.setdefault(x, y) != y:
            raise ValueError("conflicting examples")
    queries = sorted({_string(x) for x in probes} - labels.keys() - {target}, key=lambda x: (len(x), x))
    classes = {}
    count = 0
    for n in range(4):
        for p in product(OPS, repeat=n):
            if all(run(p, x) == y for x, y in labels.items()):
                count += 1
                signature = tuple(run(p, x) for x in [target, *queries])
                classes.setdefault(signature, p)
    report = dict(programs=count, behaviors=len(classes))
    if not count:
        return dict(report, status="contradicted")
    outputs = {s[0] for s in classes}
    if len(outputs) == 1:
        return dict(report, status="consensus", answer=next(iter(outputs)),
                    vocabulary_check=_rename_check(labels, target),
                    example_program=next(iter(classes.values())))
    # Pick two concrete rival outputs even if the probe pool cannot split them.
    alternatives = {}
    for sig, p in classes.items():
        alternatives.setdefault(sig[0], p)
        if len(alternatives) == 2:
            break
    report["rivals"] = [{"answer": y, "program": p} for y, p in alternatives.items()]
    # If an indistinguishable pair disagrees on target, more probes are needed.
    groups = {}
    for sig, program in classes.items():
        previous = groups.setdefault(sig[1:], sig)
        if previous != sig:
            report["rivals"] = [
                {"answer": s[0], "program": classes[s]} for s in (previous, sig)
            ]
            return dict(report, status="need_new_probe")
    rows = [dict(id=f"{i:03}", predictions={str(j): json.dumps(sig[i+1])
            for j, sig in enumerate(classes)}) for i in range(len(queries))]
    best = suggest(rows)
    return dict(report, status="ask", query=queries[int(best["next_id"])],
                worst_remaining_behaviors=best["worst_case_remaining"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdin", action="store_true", help="read one JSON task")
    args = parser.parse_args()
    if args.stdin:
        print(json.dumps(infer(**json.load(sys.stdin))))
        return
    examples = [["ab", "ba"], ["aa", "aa"]]
    target = "abcd"
    probes = ["".join(x) for n in range(4) for x in product("abc", repeat=n)]
    while True:
        answer = infer(examples, target, probes)
        print(json.dumps(answer))
        if answer["status"] != "ask":
            break
        x = answer["query"]
        # Demonstration only. In real use ask an independent labeler.
        examples.append([x, x[::-1]])
        print("Label:", examples[-1])


if __name__ == "__main__":
    main()
