"""Check paired 2-D forecasts under identity or reflection; see SYMMETRY.md."""

from collections import defaultdict
from math import hypot
from statistics import median


def _number(value):
    if type(value) not in (int, float) or not -1e100 <= value <= 1e100:
        raise ValueError("expected a finite number of magnitude at most 1e100")
    return value


def _name(value):
    if type(value) is not str or not value or value != value.strip():
        raise ValueError("expected a nonempty trimmed string")
    return value


def _index(rows, predictions=False):
    if type(rows) is not list or not rows:
        raise ValueError("expected a nonempty list")
    result = {}
    schema = None
    for row in rows:
        if type(row) is not dict:
            raise ValueError("rows must be dictionaries")
        required = {"group", "id"} | ({"point"} if predictions else set())
        optional = {"label", "keep"} if predictions else set()
        if not required <= row.keys() or row.keys() - required - optional:
            raise ValueError("unexpected or missing row fields")
        fields = frozenset(row.keys())
        if schema is None:
            schema = fields
        elif fields != schema:
            raise ValueError("prediction fields must be consistent")
        key = (_name(row["group"]), _name(row["id"]))
        if key in result:
            raise ValueError(f"duplicate item: {key}")
        if predictions:
            point = row["point"]
            if type(point) is not list or len(point) != 2:
                raise ValueError("point must be [x, y]")
            for coordinate in point:
                _number(coordinate)
            if "label" in row:
                _name(row["label"])
            if "keep" in row and type(row["keep"]) is not bool:
                raise ValueError("keep must be boolean")
        result[key] = row
    return result, schema


def compare(inventory, original, transformed, *, tolerance, y_total=None, worst=5):
    """Compare complete keyed predictions. None means identity, else y -> y_total - y."""
    _number(tolerance)
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    if y_total is not None:
        _number(y_total)
    if type(worst) is not int or worst < 0:
        raise ValueError("worst must be a nonnegative integer")
    items, _ = _index(inventory)
    first, fields = _index(original, True)
    second, other_fields = _index(transformed, True)
    if items.keys() != first.keys() or items.keys() != second.keys():
        raise ValueError("both predictions must cover the inventory exactly")
    if fields != other_fields:
        raise ValueError("prediction fields must match")
    cases = []
    groups = defaultdict(lambda: {"count": 0, "over_tolerance": 0,
                                  "label_flips": 0, "keep_flips": 0})
    for group, item_id in sorted(items):
        a, b = first[group, item_id], second[group, item_id]
        x, y = b["point"]
        if y_total is not None:
            y = y_total - y
        drift = hypot(a["point"][0] - x, a["point"][1] - y)
        label_flip = "label" in fields and a["label"] != b["label"]
        keep_flip = "keep" in fields and a["keep"] != b["keep"]
        case = {"group": group, "id": item_id, "drift": drift,
                "over_tolerance": drift > tolerance}
        if "label" in fields:
            case["label_flip"] = label_flip
        if "keep" in fields:
            case["keep_flip"] = keep_flip
        cases.append(case)
        g = groups[group]
        g["count"] += 1
        g["over_tolerance"] += case["over_tolerance"]
        g["label_flips"] += label_flip
        g["keep_flips"] += keep_flip
    for group in groups.values():
        if "label" not in fields:
            del group["label_flips"]
        if "keep" not in fields:
            del group["keep_flips"]
    report = {"count": len(cases), "max_drift": max(c["drift"] for c in cases),
              "median_drift": median(c["drift"] for c in cases),
              "over_tolerance": sum(c["over_tolerance"] for c in cases),
              "worst": sorted(cases, key=lambda c: (-c["drift"], c["group"], c["id"]))[:worst],
              "groups": dict(groups)}
    for field in ("label", "keep"):
        if field in fields:
            report[field + "_flips"] = sum(c[field + "_flip"] for c in cases)
    return report
