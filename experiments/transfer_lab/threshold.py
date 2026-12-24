"""Learn an exact occurrence count from labels, or say what to ask next.

Every hypothesis has the form "want occurs in have exactly k times", with k in
1..bound. Occurrences either may share characters ("all") or may not
("disjoint"). Names match forge recipes, such as "all:eq:2". Data only.

>>> r = learn_threshold([("a", "aaa", True)], 3)
>>> r["status"], r["count"], r["mode"]     # count settled, overlap rule not
('ambiguous', 3, None)
>>> r["remaining"]
['all:eq:3', 'disjoint:eq:3']
>>> r["next"] == dict(want="aaa", have="aaaaa", worst_case_remaining=1,
...                   if_true=["all:eq:3"], if_false=["disjoint:eq:3"])
True

>>> r = learn_threshold([("a", "aaa", True), ("aaa", "aaaaa", False)], 3)
>>> r["status"], r["recipe"], r["next"]
('identified', 'disjoint:eq:3', None)

Conflicting labels, or a count above the bound, leave no survivor:

>>> learn_threshold([("a", "a", True), ("a", "a", False)], 6)["status"]
'contradicted'
>>> learn_threshold([("a", "aa", True)], 1)["status"]
'contradicted'

Any two hypotheses can be separated by one question, for every bound:

>>> from itertools import combinations
>>> all(_next_question(list(pair), b)["worst_case_remaining"] == 1
...     for b in range(1, MAX_BOUND + 1)
...     for pair in combinations(_hypotheses(b), 2))
True

Following the questions recovers every hidden rule:

>>> def recover(hidden, bound):
...     rows = []
...     while True:
...         r = learn_threshold(rows, bound)
...         if r["status"] != "ambiguous":
...             return r["recipe"]
...         w, h = r["next"]["want"], r["next"]["have"]
...         rows.append((w, h, _predict(hidden, w, h)))
>>> all(recover(x, b) == _name(x)
...     for b in range(1, MAX_BOUND + 1) for x in _hypotheses(b))
True

Malformed input is an error, not evidence:

>>> learn_threshold([("", "a", True)], 2)
Traceback (most recent call last):
    ...
ValueError: want and have must be 1..64 ASCII letters or digits
>>> learn_threshold([("a", "a", 1)], 2)
Traceback (most recent call last):
    ...
ValueError: expected a boolean label
>>> learn_threshold([], True)
Traceback (most recent call last):
    ...
ValueError: bound must be an integer from 1 to 6
"""

MAX_BOUND = 6
MAX_ROWS = 64
MAX_TEXT = 64
MODES = ("all", "disjoint")


def _hypotheses(bound):
    return [(mode, k) for mode in MODES for k in range(1, bound + 1)]


def _name(hypothesis):
    mode, k = hypothesis
    return f"{mode}:eq:{k}"


def _count(mode, want, have):
    """Count matches of a nonempty want.

    >>> _count("all", "aa", "aaa"), _count("disjoint", "aa", "aaa")
    (2, 1)
    """
    if mode == "all":
        return sum(have.startswith(want, i) for i in range(len(have)))
    return have.count(want)


def _predict(hypothesis, want, have):
    mode, k = hypothesis
    return _count(mode, want, have) == k


def _questions(bound):
    """Build one question per useful (overlapping, disjoint) pair of counts.

    For i >= j >= 1, let n = i - j + 1. Asking for a run of n a's in j - 1
    isolated copies followed by a run of 2n - 1 gives exactly i overlapping
    and j disjoint matches. These cover every pair of counts within the bound.
    The extra pair (bound + 1, bound) separates the two modes at k = bound.

    >>> all((_count("all", w, h), _count("disjoint", w, h)) == pair
    ...     for b in range(1, MAX_BOUND + 1)
    ...     for pair, w, h in _questions(b))
    True
    """
    pairs = [(i, j) for i in range(1, bound + 1) for j in range(1, i + 1)]
    pairs.append((bound + 1, bound))
    for i, j in pairs:
        n = i - j + 1
        want = "a" * n
        yield (i, j), want, (want + "b") * (j - 1) + "a" * (2 * n - 1)


def _next_question(remaining, bound):
    """Minimize the largest surviving group after one answer.

    A True answer keeps at most one count per mode. The pool contains a
    question keeping two survivors whenever any string pair could, and
    otherwise one keeping a single survivor. So no question outside the pool
    has a better one-step worst case. Ties go to the shortest have, then the
    shortest want, then text order.
    """
    best = None
    for _, want, have in _questions(bound):
        yes = [x for x in remaining if _predict(x, want, have)]
        no = [x for x in remaining if x not in yes]
        if not yes or not no:
            continue
        key = (max(len(yes), len(no)), len(have), len(want), have, want)
        if best is None or key < best[0]:
            best = (key, yes, no)
    if best is None:
        raise RuntimeError("no separating question for distinct survivors")
    (worst, _, _, have, want), yes, no = best
    return dict(want=want, have=have, worst_case_remaining=worst,
                if_true=[_name(x) for x in yes], if_false=[_name(x) for x in no])


def _validate(rows, bound):
    if type(bound) is not int or not 1 <= bound <= MAX_BOUND:
        raise ValueError(f"bound must be an integer from 1 to {MAX_BOUND}")
    if type(rows) not in (list, tuple) or len(rows) > MAX_ROWS:
        raise ValueError(f"expected a list of at most {MAX_ROWS} rows")
    for row in rows:
        if type(row) not in (list, tuple) or len(row) != 3:
            raise ValueError("expected (want, have, label) rows")
        want, have, label = row
        for text in (want, have):
            if (type(text) is not str or not 1 <= len(text) <= MAX_TEXT
                    or not (text.isascii() and text.isalnum())):
                raise ValueError(
                    f"want and have must be 1..{MAX_TEXT} ASCII letters or digits")
        if type(label) is not bool:
            raise ValueError("expected a boolean label")


def learn_threshold(rows, bound):
    """Return every hypothesis consistent with the rows, without tie-breaking.

    status is "identified" (one survivor), "ambiguous" (several, with a next
    question) or "contradicted" (none). mode and count are filled in only when
    all survivors agree on them. recipe is set only when identified.

    "identified" is relative to this family: a rule outside it, such as
    "at least k", can still fit the rows. Challenge it on fresh cases.
    """
    _validate(rows, bound)
    remaining = [x for x in _hypotheses(bound)
                 if all(_predict(x, w, h) is label for w, h, label in rows)]
    modes = {mode for mode, _ in remaining}
    counts = {k for _, k in remaining}
    result = dict(status="contradicted", recipe=None,
                  mode=modes.pop() if len(modes) == 1 else None,
                  count=counts.pop() if len(counts) == 1 else None,
                  remaining=[_name(x) for x in remaining], next=None)
    if len(remaining) == 1:
        result.update(status="identified", recipe=_name(remaining[0]))
    elif remaining:
        result.update(status="ambiguous", next=_next_question(remaining, bound))
    return result


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Identify a count or ask for a distinguishing label.")
    parser.add_argument("rows", help="JSON array of [request, offer, boolean] triples")
    parser.add_argument("--bound", type=int, default=6)
    args = parser.parse_args()
    try:
        print(json.dumps(learn_threshold(json.loads(args.rows), args.bound), sort_keys=True))
    except ValueError as error:
        parser.error(str(error))
