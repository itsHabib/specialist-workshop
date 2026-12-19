"""Pair a frozen tree with the actions actually offered on later cases."""

from collections import defaultdict
from fractions import Fraction

from . import contracts, core, lab
from .outcomes import _report_number


def _keys(cases):
    return ({lab._name(c["id"], "id") for c in cases},
            {lab._name(c["group"], "group") for c in cases})


def validate_batch(project, cases):
    """Require explicit check rows, distinct from all training and development observations."""
    if not isinstance(cases, list) or not 1 <= len(cases) <= 1000:
        raise ValueError("Supply between 1 and 1000 new check rows.")
    ids, groups = set(), {}
    for n, case in enumerate(cases, 1):
        if not isinstance(case, dict) or case.get("split") != "check":
            raise ValueError("Use check in the split column for every new observation.")
        try:
            lab._validate_case(project["task"], dict(case, split="dev"), ids, groups)
        except ValueError as exc:
            raise ValueError(f"Check row {n}. {exc}") from exc
    if overlaps(project["cases"], cases):
        raise ValueError("Use new IDs and groups. This batch overlaps a training or development case.")


def overlaps(first, second):
    first_ids, first_groups = _keys(first)
    ids, groups = _keys(second)
    return bool(first_ids & ids or first_groups & groups)


def _number(value):
    return lab._number(_report_number(value, "difference"), "difference")


def _aggregate(cases, choices):
    by_group = defaultdict(Fraction)
    wins = losses = ties = fallbacks = unknown = 0
    rows = []
    for case, (proposed, reasons) in zip(cases, choices, strict=True):
        incumbent = case["incumbent"]
        actual = proposed if proposed is not None else incumbent
        values = case["values"]
        delta = None
        if values[actual] is None:
            unknown += 1
            status = "unknown"
        else:
            diff = Fraction(values[actual]) - Fraction(values[incumbent])
            by_group[case["group"]] += diff
            delta = _number(diff)
            if proposed is None:
                fallbacks += 1
                status = "fallback"
            elif diff > 0:
                wins += 1
                status = "win"
            elif diff < 0:
                losses += 1
                status = "loss"
            else:
                ties += 1
                status = "tie"
        rows.append(dict(id=case["id"], current=incumbent, proposed=proposed,
                         action=actual, reasons=reasons, delta=delta, status=status))
    net = sum(by_group.values(), Fraction())
    return dict(net=_number(net) if by_group else None, scored=len(rows)-unknown, wins=wins,
                losses=losses, ties=ties, fallbacks=fallbacks, unknown=unknown,
                positive_groups=sum(v > 0 for v in by_group.values()),
                negative_groups=sum(v < 0 for v in by_group.values()),
                worst=min([0] + [r["delta"] for r in rows if r["delta"] is not None]),
                cases=rows)


def _decisions(model, cases, *, earlier=False):
    for case in cases:
        if model is None:
            yield case["incumbent"], []
        else:
            state = case["state"]
            if earlier:
                # The old policy may predate a newly supplied feature.
                state = {k: state[k] for k in model["task"]["features"]}
            prediction = core.predict(model, state, case["candidates"])
            yield prediction["action"], prediction["reasons"]


def _paired(cases, first, baseline):
    """Compare exactly the cases where both policies have observed values."""
    by_group = defaultdict(Fraction)
    scored = 0
    for case, a, b in zip(cases, first["cases"], baseline["cases"], strict=True):
        left, right = case["values"][a["action"]], case["values"][b["action"]]
        if left is None or right is None:
            continue
        scored += 1
        by_group[case["group"]] += Fraction(left) - Fraction(right)
    net = sum(by_group.values(), Fraction())
    # Leave one whole group out. A negative minimum flags a fragile positive total.
    return dict(scored=scored, groups=len(by_group), net=_number(net) if scored else None,
                min_without_one_group=_number(net - max(by_group.values())) if len(by_group) > 1 else None)


def fixed_results(cases, label):
    """Use one action wherever offered and fall back to the original choice elsewhere."""
    return _aggregate(cases, ((label, []) if label in c["candidates"]
                              else (None, ["unavailable"]) for c in cases))


def compare(project, cases, model, *, previous=None, include_previous=False):
    """No training, model selection, or replacement occurs here."""
    validate_batch(project, cases)
    actual = _aggregate(cases, _decisions(model, cases))
    fixed = []
    for label in project["task"]["labels"]:
        results = fixed_results(cases, label)
        fixed.append(dict(action=label, net=results["net"], scored=results["scored"],
                          fallbacks=results["fallbacks"], paired=_paired(cases, actual, results)))
    original = _aggregate(cases, _decisions(None, cases))
    result = dict(total=len(cases), groups=len({c["group"] for c in cases}), **actual,
                  fixed=fixed, vs_current=_paired(cases, actual, original))
    if include_previous:
        earlier = _aggregate(cases, _decisions(previous, cases, earlier=True))
        result["vs_previous"] = _paired(cases, actual, earlier)
        result["previous"] = earlier
    return result


def additional(receipt, sheet):
    """Score an outside strategy over the frozen choice on the same checked rows."""
    if receipt is None:
        raise ValueError("Finish the fresh check before adding another comparison.")
    contracts._fields(sheet, ("name", "receipt_sha256", "choices"), "comparison")
    lab._name(sheet["name"], "Strategy name")
    if sheet["receipt_sha256"] != receipt["sha256"]:
        raise ValueError("These choices belong to a different check.")
    choices = sheet["choices"]
    contracts._object(choices, "choices")
    cases, saved = receipt["cases"], receipt["comparison"]
    if set(choices) != {c["id"] for c in cases}:
        raise ValueError("Include every checked case ID exactly once, with no extra IDs.")
    wins = losses = ties = 0
    biggest = None
    actions = []
    for case, row in zip(cases, saved["cases"], strict=True):
        choice = choices[case["id"]]
        if choice not in case["candidates"]:
            raise ValueError(f"Use an available choice for {case['id']!r}.")
        values = case["values"]
        current = row["action"]
        known = values[choice] is not None and values[current] is not None
        actions.append((choice, []))
        if known:
            gain = Fraction(values[choice]) - Fraction(values[current])
            wins += gain > 0
            losses += gain < 0
            ties += gain == 0
            if gain and (biggest is None or abs(gain) > abs(biggest["gain"])):
                biggest = dict(id=case["id"], choice=choice, saved=current, gain=gain)
    if biggest:
        biggest["gain"] = _number(biggest["gain"])
    alternative = _aggregate(cases, actions)
    paired = _paired(cases, alternative, saved)
    return dict(paired=paired, wins=wins, losses=losses, ties=ties, biggest=biggest,
                net=alternative["net"], scored=alternative["scored"])
