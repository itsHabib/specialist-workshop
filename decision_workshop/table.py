"""Read one decision from a pasted spreadsheet, with explicit input and outcome types."""

import csv
from io import StringIO

from .lab import _name, _number

_FIRST = ["id", "group", "split", "current"]


def _cell(kind, raw):
    if kind in ("category", "text"):
        return raw
    if kind == "boolean":
        if raw.casefold() in ("true", "false"):
            return raw.casefold() == "true"
        raise ValueError("enter true or false")
    if kind == "value" and not raw:
        return None
    try:
        return _number(int(raw) if raw.lstrip("+-").isdigit() else float(raw), "cell")
    except ValueError as exc:
        raise ValueError("enter a finite number") from exc


def read_table(name, unit, text):
    """All actions in the table are offered on every row. Blank outcomes are unknown."""
    _name(name, "Decision name")
    _name(unit, "Unit")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Paste a table including its header.")
    source = StringIO(text.removeprefix("\ufeff").strip("\r\n"), newline="")
    delimiter = "\t" if "\t" in source.readline() else ","
    source.seek(0)
    rows = csv.reader(source, delimiter=delimiter, strict=True)
    headers = [cell.strip() for cell in next(rows)]
    if headers[:4] != _FIRST:
        raise ValueError("Start the header with id, group, split, current in that order.")
    features, labels, columns = {}, [], []
    for header in headers[4:]:
        kind, _, key = header.partition(":")
        key = key.strip()
        if not key or kind not in ("value", "number", "boolean", "category", "text"):
            raise ValueError(f"Give column {header!r} a type such as number:count or value:short.")
        if kind == "value":
            if key in labels:
                raise ValueError(f"Repeated action {key!r}.")
            labels.append(key)
        else:
            if key in features:
                raise ValueError(f"Repeated input {key!r}.")
            features[key] = kind
        columns.append((kind, key))
    if not features or len(labels) < 2 or len(labels) > 12 or len(features) > 24:
        raise ValueError("Use 1–24 inputs and 2–12 value columns.")
    cases = []
    for n, row in enumerate(rows, 2):
        if not row:
            continue
        if len(row) != len(headers):
            raise ValueError(f"Row {n} has {len(row)} cells. Expected {len(headers)} including blanks.")
        if len(cases) == 1000:
            raise ValueError("Use at most 1000 cases.")
        key, group, split, current = (s.strip() for s in row[:4])
        state, values = {}, {}
        for (kind, field), raw in zip(columns, row[4:], strict=True):
            target = values if kind == "value" else state
            try:
                target[field] = _cell(kind, raw.strip())
            except ValueError as exc:
                raise ValueError(f"Row {n}, {field!r} — {exc}.") from exc
        cases.append(dict(id=key, group=group, split=split, state=state, candidates=labels,
                          incumbent=current, values=values))
    return dict(task=dict(name=name, version="1", question=name, features=features, labels=labels),
                cases=cases, unit=unit)
