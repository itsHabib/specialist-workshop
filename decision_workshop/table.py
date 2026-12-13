"""Read one decision from a pasted spreadsheet, with explicit input and outcome types."""

import csv
from copy import deepcopy
from io import StringIO

from .lab import _CASE_FIELDS, _name, _number
from .measure import _training_cases

_FIRST = ["id", "group", "split", "current"]
_RESERVED_INPUTS = {*_FIRST, *_CASE_FIELDS, "value", "target", "label", "labels",
                    "action", "outcome", "outcomes"}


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


def _rows(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Paste a table including its header.")
    source = StringIO(text.removeprefix("\ufeff").strip("\r\n"), newline="")
    delimiter = "\t" if "\t" in source.readline() else ","
    source.seek(0)
    try:
        yield from csv.reader(source, delimiter=delimiter, strict=True)
    except csv.Error as exc:
        raise ValueError(f"Invalid table. {exc}") from exc


def _row_cell(n, field, kind, raw):
    try:
        return _cell(kind, raw.strip())
    except ValueError as exc:
        raise ValueError(f"Row {n}, {field!r} — {exc}.") from exc


def read_table(name, unit, text):
    """All actions in the table are offered on every row. Blank outcomes are unknown."""
    _name(name, "Decision name")
    _name(unit, "Unit")
    rows = _rows(text)
    headers = [cell.strip() for cell in next(rows, ())]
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
            target[field] = _row_cell(n, field, kind, raw)
        cases.append(dict(id=key, group=group, split=split, state=state, candidates=labels,
                          incumbent=current, values=values))
    return dict(task=dict(name=name, version="1", question=name, features=features, labels=labels),
                cases=cases, unit=unit)


def add_inputs(project, text):
    """Return a copy with new decision-time inputs joined by exact case ID."""
    _training_cases(project)  # Validate every case before any new field could mask a bad state.
    rows = _rows(text)
    headers = next(rows, ())
    if len(headers) < 2 or headers[0] != "id":
        raise ValueError("Start with id followed by at least one typed input.")
    features = project["task"]["features"]
    if len(features) + len(headers) - 1 > 24:
        raise ValueError("Use at most 24 features in total.")
    used = {_name(key, "feature name") for key in features}
    if len(used) != len(features):
        raise ValueError("Existing inputs have ambiguous names.")
    columns = {}
    for header in headers[1:]:
        kind, _, field = header.partition(":")
        field = field.strip()
        if kind not in ("number", "boolean", "category") or not field:
            raise ValueError("Use number:, boolean: or category: followed by a new input name.")
        name = _name(field, "input name")
        if name in used or name in _RESERVED_INPUTS or ":" in name:
            raise ValueError(f"Input name {field!r} is reserved or already in use.")
        used.add(name)
        columns[field] = kind

    updated = deepcopy(project)
    updated["task"]["features"] = {**features, **columns}
    pending = {case["id"]: case for case in updated["cases"]}
    if not pending:
        raise ValueError("Add cases before adding inputs.")
    for n, row in enumerate(rows, 2):
        if len(row) != len(headers):
            raise ValueError(f"Row {n} has {len(row)} cells. Expected {len(headers)}.")
        case = pending.pop(row[0], None)
        if case is None:
            raise ValueError(f"Row {n} has an unknown or repeated case ID {row[0]!r}.")
        state = case["state"].copy()
        for (field, kind), raw in zip(columns.items(), row[1:], strict=True):
            if not raw.strip():
                raise ValueError(f"Row {n} is missing a value for {field!r}.")
            state[field] = _row_cell(n, field, kind, raw)
        case["state"] = state
    if pending:
        raise ValueError(f"Missing inputs for case {next(iter(pending))!r}. Include every case once.")
    _training_cases(updated)
    return updated


def read_choices(text):
    """An outside strategy supplies actions only. Scores come from the saved check."""
    rows = _rows(text)
    if next(rows, []) != ["id", "choice"]:
        raise ValueError("Use exactly two columns, id and choice.")
    choices = {}
    for n, row in enumerate(rows, 2):
        if len(row) != 2 or not all(row):
            raise ValueError(f"Row {n} needs a case ID and one choice.")
        if row[0] in choices:
            raise ValueError(f"Repeated ID on row {n}. Include each case once.")
        if len(choices) >= 1000:
            raise ValueError("Use at most 1000 cases.")
        choices[row[0]] = row[1]
    return choices
