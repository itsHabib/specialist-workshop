"""Replay two fixed orders against one record of observations per case."""

import math

from . import paired
from .contracts import _fields, _object, _strings
from .lab import _name


_ARMS = ("baseline", "candidate")


def _validate(case, index, attempts):
    where = f"cases[{index}]"
    _fields(case, ("id", "group", "input", "observed", *_ARMS), where)
    observed = case["observed"]
    _object(observed, f"{where}.observed")
    if len(observed) < attempts:
        raise ValueError(f"{where} needs at least {attempts} distinct choices")
    keys = {_name(key, f"{where}.choice") for key in observed}
    if len(keys) != len(observed):
        raise ValueError(f"{where} must use distinct choice names")
    for name, cost in observed.items():
        if cost is None or cost == "fail":
            continue
        if type(cost) not in (int, float) or not 0 <= cost <= 1e300:
            raise ValueError(f"{where}.{name} must be a cost in [0, 1e300], 'fail' or null")
    for arm in _ARMS:
        _strings(case[arm], f"{where}.{arm}")
        if set(case[arm]) != set(observed):
            raise ValueError(f"{where}.{arm} must order all observed keys exactly once")


def _advance(state, key, cost):
    if cost is None:
        state["missing"] += 1
        return
    if cost == "fail":
        return
    if state["cost"] is None or cost < state["cost"]:
        state.update(cost=cost, choice=key)


def _arm(identity, state, unit):
    passed = state["cost"] is not None
    check = True if passed else (None if state["missing"] else False)
    note = "No verified choice"
    if passed:
        note = f'Best observed: {state["choice"]} ({state["cost"]} {unit})'
    return dict(input=identity, checks=[check], notes=[f'{note}. Missing checks: {state["missing"]}.'])


def _total(costs):
    if not costs:
        return None
    if all(type(x) is int for x in costs):
        return sum(costs)
    return math.fsum(costs)


def _point(data, states, k):
    pairs = dict(goal=data["goal"], baseline=data["baseline"], candidate=data["candidate"],
                 stages=[f"Verified within {k} attempt" + ("s" if k != 1 else "")], cases=[])
    for case, state in zip(data["cases"], states, strict=True):
        row = dict(id=case["id"], group=case["group"])
        for arm in _ARMS:
            key = case[arm][k - 1]
            _advance(state[arm], key, case["observed"][key])
            row[arm] = _arm(case["input"], state[arm], data["unit"])
        pairs["cases"].append(row)
    result = paired.analyze(pairs)
    shared = [s for s in states if all(s[a]["cost"] is not None for a in _ARMS)]
    point = dict(attempts=k, counts=result["counts"],
                 inspect={kind: [r["id"] for r in result["rows"] if r["outcome"] == kind]
                          for kind in ("gain", "loss", "unknown")})
    for arm in _ARMS:
        costs = [s[arm]["cost"] for s in shared]
        point[arm] = dict(verified=sum(s[arm]["cost"] is not None for s in states),
                          missing_checks=sum(s[arm]["missing"] for s in states),
                          shared_cost=_total(costs))
    return point, pairs


def compare_budget(data, attempts):
    """Keep the evidence for the requested cap separate from all earlier caps."""
    _fields(data, ("goal", "unit", "baseline", "candidate", "cases"), "study")
    if type(attempts) is not int or not 1 <= attempts <= 128:
        raise ValueError("attempts must be an integer from 1 to 128")
    _name(data["unit"], "unit")
    if _name(data["baseline"], "baseline") == _name(data["candidate"], "candidate"):
        raise ValueError("Use distinct order names")
    cases = data["cases"]
    if not isinstance(cases, list) or not 1 <= len(cases) <= 1000:
        raise ValueError("cases must be a list of 1–1000 observations")
    for index, case in enumerate(cases):
        _validate(case, index, attempts)
    states = [{arm: dict(cost=None, missing=0) for arm in _ARMS} for _ in cases]
    curve = []
    for k in range(1, attempts + 1):
        point, pairs = _point(data, states, k)
        curve.append(point)
    return dict(goal=data["goal"], unit=data["unit"], baseline=data["baseline"],
                candidate=data["candidate"], total=len(cases), curve=curve), pairs
