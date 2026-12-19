"""Compare recorded checks for two runs on the same inputs, one case at a time."""

from .contracts import _fields, _string
from .lab import _name, _text


_COUNTS = ("gain", "loss", "pass", "fail", "unknown")
_STATUS = {True: "pass", False: "fail", None: "unknown"}


def _checks(arm, where, size):
    _fields(arm, ("input", "checks"), where, optional=("notes",))
    identity = arm["input"]
    _string(identity, f"{where}.input")
    if len(identity) > 512 or not identity.isprintable():
        raise ValueError(f"{where}.input must use at most 512 printable characters")
    checks = arm["checks"]
    if not isinstance(checks, list) or len(checks) != size:
        raise ValueError(f"{where}.checks must contain one result per stage")
    for index, value in enumerate(checks):
        if value is not None and type(value) is not bool:
            raise ValueError(f"{where}.checks[{index}] must be true, false or null")
    if "notes" in arm:
        notes = arm["notes"]
        if not isinstance(notes, list) or len(notes) != size:
            raise ValueError(f"{where}.notes must contain one string per stage")
        for index, note in enumerate(notes):
            if not isinstance(note, str):
                raise ValueError(f"{where}.notes[{index}] must be a string")
            _text(note, f"{where}.notes[{index}]")
    return [_STATUS[value] for value in checks]


def _overall(checks):
    if "fail" in checks:
        return "fail"
    return "unknown" if "unknown" in checks else "pass"


def _outcome(before, after):
    if "unknown" in (before, after):
        return "unknown"
    if before == after:
        return before
    return "gain" if after == "pass" else "loss"


def analyze(data):
    """Summarize observed pairs. The first differing check need not have caused the outcome."""
    _fields(data, ("goal", "baseline", "candidate", "stages", "cases"), "comparison")
    _string(data["goal"], "goal")
    _text(data["goal"], "goal")
    _name(data["baseline"], "baseline")
    _name(data["candidate"], "candidate")
    names, cases = data["stages"], data["cases"]
    if not isinstance(names, list) or not 1 <= len(names) <= 32:
        raise ValueError("stages must be a list of 1–32 names")
    if len({_name(name, "stage name") for name in names}) != len(names):
        raise ValueError("Use distinct stage names")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 1000:
        raise ValueError("cases must be a list of 1–1000 paired observations")

    stages = [dict(name=name, counts=dict.fromkeys(_COUNTS, 0), first=0) for name in names]
    counts = dict.fromkeys(_COUNTS, 0)
    ids, groups, rows = set(), {}, []
    for index, case in enumerate(cases):
        where = f"cases[{index}]"
        _fields(case, ("id", "group", "baseline", "candidate"), where)
        key = _name(case["id"], f"{where}.id")
        if key in ids:
            raise ValueError(f"Duplicate case id {case['id']!r}")
        ids.add(key)
        group = _name(case["group"], f"{where}.group")
        if groups.setdefault(group, case["group"]) != case["group"]:
            raise ValueError(f"Use one spelling for group {groups[group]!r}")
        left = _checks(case["baseline"], f"{where}.baseline", len(names))
        right = _checks(case["candidate"], f"{where}.candidate", len(names))
        if case["baseline"]["input"] != case["candidate"]["input"]:
            raise ValueError(f"{where} must use the same input for baseline and candidate")

        first = None
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            stages[i]["counts"][_outcome(a, b)] += 1
            if first is None and a != b:
                first = i
                stages[i]["first"] += 1
        before, after = _overall(left), _overall(right)
        outcome = _outcome(before, after)
        counts[outcome] += 1
        rows.append(dict(id=case["id"], group=case["group"], before=before, after=after,
                         outcome=outcome, first=first))
    return dict(total=len(rows), groups=len(groups), counts=counts, rows=rows, stages=stages)


def tradeoffs(report):
    """Find a gain and a loss from each group that contains both."""
    witnesses = {}
    for row in report["rows"]:
        if row["outcome"] in ("gain", "loss"):
            group = witnesses.setdefault(row["group"], {})
            group.setdefault(row["outcome"], row["id"])
    return [dict(group=name, **cases) for name, cases in witnesses.items() if len(cases) == 2]
