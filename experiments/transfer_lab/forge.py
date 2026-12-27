"""Discover a bounded rule, challenge it and recheck before reuse. Data only."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

from .probe import suggest
from .selection import MENU, candidates, cases, label

# These are compositions, not arbitrary source supplied by a model.
RECIPES = tuple(f"{mode}:{op}:{k}" for mode, op, k in
                product(("all", "disjoint"), ("eq", "atleast"), (1, 2)))


def apply(recipe, want, have):
    if recipe in MENU:
        return candidates(want, have)[recipe]
    if recipe not in RECIPES:
        raise ValueError("unknown recipe")
    mode, op, k = recipe.split(":")
    count = (sum(have.startswith(want, i) for i in range(len(have)))
             if mode == "all" else have.count(want))
    return count == int(k) if op == "eq" else count >= int(k)


def oracle(context):
    if context == "one-extra":
        # Binary development inputs cannot distinguish this from containment.
        return lambda w, h: w in h and len(set(h).difference(w)) <= 1
    if context == "overlap":
        return lambda w, h: label("?", w, h)
    if context == "disjoint":
        def one(w, h):
            # Remove the first span and look only beyond its end.
            _, found, tail = h.partition(w)
            return bool(found) and w not in tail
        return one
    if context in MENU:
        return lambda w, h: label(context, w, h)
    raise ValueError("unknown context")


def learn(check, pool):
    rows, seen = [], set()
    for w, h in pool:
        rows.append(dict(id=w + "/" + h, predictions={}))
    # Collapse equivalent rules on the full declared development domain.
    # Prefer an existing primitive over a composition with identical behavior.
    for name in (*MENU, *RECIPES):
        signature = tuple(apply(name, *pair) for pair in cases("ab"))
        if signature not in seen:
            seen.add(signature)
            for row in rows:
                row["predictions"][name] = str(apply(name, *row["id"].split("/")))
    trace = []
    while True:
        result = suggest(rows)
        if result["status"] != "suggested":
            break
        row = next(r for r in rows if r["id"] == result["next_id"])
        answer = check(*row["id"].split("/"))
        if type(answer) is not bool:
            raise ValueError("expected a boolean label")
        row["expected"] = str(answer)
        trace.append([row["id"], answer])
    if result["status"] != "identified":
        return dict(status="abstain", reason=result["status"], trace=trace)
    recipe = result["remaining"][0]
    failure = challenge(recipe, check, pool)
    if failure:
        return dict(status="abstain", reason="failed challenge", failure=failure, trace=trace)
    return dict(status="candidate", recipe=recipe, trace=trace)


def challenge(recipe, check, pairs):
    for w, h in pairs:
        expected = check(w, h)
        if apply(recipe, w, h) is not expected:
            return dict(case=w + "/" + h, expected=expected)
    return None


def mint(context):
    check = oracle(context)
    result = learn(check, cases("ab"))
    if result["status"] != "candidate":
        return result
    recipe = result["recipe"]
    held = cases("xyz")
    failure = challenge(recipe, check, held)
    if failure:
        return dict(status="rejected", candidate=recipe, failure=failure, trace=result["trace"])
    errors = {n: sum(apply(n, *p) != check(*p) for p in held) for n in MENU}
    if recipe not in MENU and min(errors.values()) == 0:
        return dict(status="abstain", reason="primitive tied")
    result.update(status="active", context=context, version=1,
                  limits=dict(alphabets=["ab", "xyz"], want=2, have=4),
                  held=len(held), errors=0, primitive_errors=errors)
    return result


def encode(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(record):
    return hashlib.sha256(encode(record).encode()).hexdigest()


def reuse(record, context, w, h):
    if record.get("status") != "active":
        return dict(status="refused", reason="inactive")
    if record.get("context") not in ("overlap", "disjoint", *MENU):
        return dict(status="refused", reason="unknown context")
    if encode(record) != encode(mint(record["context"])):
        return dict(status="refused", reason="replay mismatch")
    limits = record["limits"]
    if not (0 < len(w) <= limits["want"] and 0 < len(h) <= limits["have"]
            and any(set(w + h) <= set(a) for a in limits["alphabets"])):
        return dict(status="refused", reason="outside checked domain")
    # Tiny enough to check every pair against the new independent contract.
    check = oracle(context)
    for alphabet in limits["alphabets"]:
        failure = challenge(record["recipe"], check, cases(alphabet))
        if failure:
            return dict(status="retired", context=context, failure=failure,
                        previous=fingerprint(record))
    return dict(status="reused", recipe=record["recipe"], answer=apply(record["recipe"], w, h))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context", choices=["overlap", "disjoint", "one-extra", *MENU])
    parser.add_argument("path", type=Path)
    parser.add_argument("--use", nargs=2, metavar=("WANT", "HAVE"))
    args = parser.parse_args()
    if args.use:
        with args.path.open(encoding="utf8") as src:
            raw = src.read(8193)
        if len(raw) > 8192:
            parser.error("record too large")
        record = json.loads(raw)
        if not isinstance(record, dict) or raw != encode(record) + "\n":
            parser.error("expected canonical record")
        result = reuse(record, args.context, *args.use)
    else:
        result = mint(args.context)
        if result["status"] == "active":
            with args.path.open("x", encoding="utf8") as dst:
                dst.write(encode(result) + "\n")
            result = dict(result, sha256=fingerprint(result))
    print(encode(result))
    if result["status"] not in ("active", "reused"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
