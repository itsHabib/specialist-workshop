"""A model can propose a rule. A few independent labels can disprove it."""

from collections import Counter
from itertools import combinations, product

from .probe import suggest

# Symbols in the request are the left operand. No generated program is executed.
MENU = {
    "A": "contiguous anywhere",
    "B": "preserve order with gaps",
    "C": "enough copies in any order",
    "D": "presence only, ignore repeats",
    "E": "contiguous at start",
    "F": "contiguous at end",
    "G": "identical strings",
    "H": "same counts in any order",
}
BRIEFS = {
    "B": "Cross out any characters of the offered string, leaving the request unchanged.",
    "E": "The request must match from the first character; extra trailing characters are fine.",
    "G": "Neither string may have an extra character or a single position different.",
    "C": "Each requested character needs its own matching occurrence. Extras are fine. Order is free.",
    "F": "The final characters must spell the request exactly. Ignore anything earlier.",
    "A": "Read the request without skipping, starting wherever you like in the offered string.",
    "H": "Rearrange the offered characters to spell the request. Use every character once.",
    "D": "A single occurrence can satisfy any number of requests for the same character. Ignore order.",
    "?": "The request must appear as a consecutive span exactly once, counting overlaps.",
}


def candidates(want, have):
    stream = iter(have)
    return dict(A=want in have, B=all(c in stream for c in want),
                C=Counter(want) <= Counter(have), D=set(want) <= set(have),
                E=have.startswith(want), F=have.endswith(want),
                G=want == have, H=Counter(want) == Counter(have))


def label(rule, want, have):
    """Separate small-input checker; no predictions used here."""
    n = len(want)
    starts = [i for i in range(len(have)) if have[i:i+n] == want]
    if rule == "?":
        return len(starts) == 1
    if rule in ("A", "E", "F", "G"):
        return dict(A=bool(starts), E=0 in starts, F=len(have)-n in starts,
                    G=len(have) == n and bool(starts))[rule]
    if rule == "D":
        return all(have.count(c) > 0 for c in want)
    if rule == "H":
        return sorted(want) == sorted(have)
    if rule not in ("B", "C"):
        raise ValueError("unknown rule")
    return any((want == "".join(chars) if rule == "B" else sorted(want) == sorted(chars))
               for chars in combinations(have, n))


def cases(symbols):
    strings = ["".join(cs) for n in range(1, 5) for cs in product(symbols, repeat=n)]
    return [(w, h) for w in strings if len(w) <= 2 for h in strings]


def trial(rule, proposed, *, pool=None):
    """Ask only on development strings. The proposed rule has no tie-breaking privilege."""
    if proposed not in MENU or rule not in BRIEFS:
        raise ValueError("invalid choice or brief")
    pool = cases("ab") if pool is None else pool
    rows = [dict(id=w + "/" + h, predictions={k: str(v) for k, v in candidates(w, h).items()})
            for w, h in pool]
    trace = []
    while True:
        result = suggest(rows)
        if result["status"] != "suggested":
            break
        key = result["next_id"]
        row = next(r for r in rows if r["id"] == key)
        row["expected"] = str(label(rule, *key.split("/")))
        trace.append([key, row["expected"], result["remaining"]])
    choice = result["remaining"][0] if result["status"] == "identified" else None
    survivor = choice
    # One survivor means only that the others failed. Check omissions before accepting.
    rejected = []
    if choice:
        for w, h in (("a", "ba"), ("a", "ab"), ("a", "aa")):
            if candidates(w, h)[choice] != label(rule, w, h):
                rejected.append(w + "/" + h)
        if rejected:
            choice = None
    # Never change the choice after checking this new alphabet.
    held = cases("xyz")
    def misses(method):
        return sum(candidates(w, h)[method] != label(rule, w, h) for w, h in held)
    return dict(brief=BRIEFS[rule], proposed=proposed, proposed_errors=misses(proposed),
                questions=trace, survivor=survivor, rejected=rejected,
                status="abstain" if rejected else result["status"], choice=choice,
                checked_errors=misses(choice) if choice else None, held_count=len(held))
