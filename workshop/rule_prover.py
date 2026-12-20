"""Exhaustive checks on a declared product of finite decision cells.

A threshold policy has the same outcome everywhere between adjacent splits.
Declare *all* splits used by the policy, invariant and audited rules. Under
that assumption one representative per open interval, plus every boundary,
covers the entire bounded domain. For arbitrary Python callbacks the proof
covers only the representatives. Callbacks must be deterministic.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass, field, is_dataclass
import hashlib
from itertools import combinations, product
import json
import math
from typing import Any, Callable, Iterator, Mapping, Sequence


Number = int | float
Cell = dict[str, Any]
Rule = tuple[str, Callable[[Cell], bool], str]


def _sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _number(value: Any) -> Number:
    if type(value) is int or (type(value) is float and math.isfinite(value)):
        return value
    raise ValueError(f"expected a finite number, got {value!r}")


def _name(value: Any) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"expected a nonblank string, got {value!r}")
    return value


def _sequence(values: Sequence) -> tuple:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError("expected an ordered sequence")
    return tuple(values)


def _interior(a: Number, b: Number) -> Number | None:
    """Use a midpoint without overflowing, or a representable neighbor."""
    # There may be an integer strictly between even adjacent floats.
    integer = (math.ceil(a) + math.ceil(b)) // 2
    fallback = integer if a < integer < b else None
    try:
        middle = a / 2 + b / 2
        if a < middle < b:
            return middle
        # The rounded midpoint can equal a boundary for very narrow gaps.
        near = float(a)
        if near <= a:
            near = math.nextafter(near, math.inf)
        return near if a < near < b else fallback
    except OverflowError:
        # Large integers need not fit a float.
        return fallback


@dataclass(frozen=True)
class FeatureAxis:
    """Representatives in numeric, declared categorical, or False/True order."""

    name: str
    kind: str
    values: tuple = ()
    lo: Number | None = None
    hi: Number | None = None
    thresholds: tuple[Number, ...] = ()

    @classmethod
    def numeric(cls, name: str, lo: Number, hi: Number, thresholds: Sequence[Number] = ()) -> FeatureAxis:
        if isinstance(thresholds, (str, bytes)):
            raise ValueError("thresholds must contain finite numbers")
        return cls(name, "numeric", lo=lo, hi=hi, thresholds=tuple(thresholds))

    @classmethod
    def categorical(cls, name: str, values: Sequence) -> FeatureAxis:
        return cls(name, "categorical", _sequence(values))

    @classmethod
    def boolean(cls, name: str) -> FeatureAxis:
        return cls(name, "boolean")

    def __post_init__(self) -> None:
        _name(self.name)
        if self.kind == "numeric":
            lo, hi = _number(self.lo), _number(self.hi)
            if lo > hi:
                raise ValueError("lo must be <= hi")
            boundaries = sorted({_number(t) for t in self.thresholds})
            splits = tuple(t for t in boundaries if lo < t < hi)
            object.__setattr__(self, "thresholds", splits)
            points = [lo]
            if lo != hi:
                for end in (*splits, hi):
                    middle = _interior(points[-1], end)
                    if middle is not None:
                        points.append(middle)
                    points.append(end)
            values = tuple(points)
        else:
            if self.lo is not None or self.hi is not None or self.thresholds:
                raise ValueError("only numeric axes have bounds or thresholds")
            if self.kind == "boolean":
                values = (False, True)
            elif self.kind == "categorical":
                values = _sequence(self.values)
                for value in values:
                    if type(value) not in (str, bool):
                        _number(value)
                if not values or len(set(values)) != len(values):
                    raise ValueError("categories must be nonempty and distinct")
            else:
                raise ValueError(f"unknown axis kind {self.kind!r}")
        object.__setattr__(self, "values", values)
        # Derived index for edge evaluation. Only declarations are exported.
        object.__setattr__(self, "_positions", {v: i for i, v in enumerate(values)})

    def index_of(self, value: Any) -> int:
        if self.kind == "numeric":
            if not self.lo <= _number(value) <= self.hi:
                raise ValueError(f"{self.name} outside declared bounds")
            if value in self._positions:
                return self._positions[value]
            pos = bisect_left(self.thresholds, value)
            end = self.thresholds[pos] if pos < len(self.thresholds) else self.hi
            return self._positions[end] - 1
        if type(value) in (bool, str, int, float):
            index = self._positions.get(value)
            if index is not None and type(self.values[index]) is type(value):
                return index
        raise ValueError(f"unknown {self.name} value {value!r}")

    def to_dict(self) -> dict:
        result = {"name": self.name, "kind": self.kind}
        if self.kind == "numeric":
            result.update(lo=self.lo, hi=self.hi, thresholds=list(self.thresholds))
        elif self.kind == "categorical":
            result.update(values=list(self.values))
        return result


class CellSpaceOverflowError(ValueError):
    """The declared product would exceed the configured proof budget."""


@dataclass(frozen=True)
class CellSpace:
    axes: tuple[FeatureAxis, ...]
    max_cells: int = 200_000
    cell_count: int = field(init=False)

    def __post_init__(self) -> None:
        axes = _sequence(self.axes)
        if not axes or not all(isinstance(axis, FeatureAxis) for axis in axes):
            raise ValueError("expected at least one FeatureAxis")
        if len({axis.name for axis in axes}) != len(axes):
            raise ValueError("feature names must be distinct")
        if type(self.max_cells) is not int or self.max_cells < 1:
            raise ValueError("max_cells must be a positive integer")
        count = math.prod(len(axis.values) for axis in axes)
        if count > self.max_cells:
            raise CellSpaceOverflowError(f"{count} cells exceed max_cells={self.max_cells}")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "cell_count", count)

    def __iter__(self) -> Iterator[Cell]:
        names = [axis.name for axis in self.axes]
        for values in product(*(axis.values for axis in self.axes)):
            yield dict(zip(names, values))

    def cell_at(self, index: int) -> Cell:
        """Return a representative by product index without allocating the table."""
        if type(index) is not int or not 0 <= index < self.cell_count:
            raise ValueError("cell index outside declared space")
        cell = {}
        for axis in reversed(self.axes):
            index, position = divmod(index, len(axis.values))
            cell[axis.name] = axis.values[position]
        return {axis.name: cell[axis.name] for axis in self.axes}

    def index_of(self, x: Mapping[str, Any]) -> int:
        """Flatten in the same order as iteration, including interior inputs."""
        if len(x) != len(self.axes):
            raise ValueError("expected exactly the declared features")
        result = 0
        for axis in self.axes:
            if axis.name not in x:
                raise ValueError(f"missing feature {axis.name!r}")
            result = result * len(axis.values) + axis.index_of(x[axis.name])
        return result

    def to_dict(self) -> dict:
        return {"axes": [axis.to_dict() for axis in self.axes]}

    @classmethod
    def from_dict(cls, payload: Mapping, *, max_cells: int = 200_000) -> CellSpace:
        return cls(tuple(FeatureAxis(**axis) for axis in payload["axes"]), max_cells)


def extract_thresholds_from_rules(rules_or_tree: Any) -> dict[str, tuple[Number, ...]]:
    """Read nested `when` comparisons, split nodes and Workshop guard clauses."""
    found: dict[str, set[Number]] = {}

    def add(name: str, op: str, value: Any) -> None:
        if op == "in":
            for member in value:
                add(name, "==", member)
        elif op in ("<", "<=", ">", ">=") or (
            op in ("==", "!=") and type(value) in (int, float)
        ):
            found.setdefault(_name(name), set()).add(_number(value))

    def visit(node: Any) -> None:
        if is_dataclass(node):
            node = asdict(node)
        if isinstance(node, Mapping):
            feature = node.get("feature", node.get("field"))
            if feature is not None:
                if "threshold" in node:
                    add(feature, "<=", node["threshold"])
                if "op" in node and "value" in node:
                    add(feature, node["op"], node["value"])
            when = node.get("when")
            if isinstance(when, Mapping):
                for name, condition in when.items():
                    if isinstance(condition, Mapping):
                        for op, value in condition.items():
                            add(name, op, value)
                    else:
                        add(name, "==", condition)
            for value in node.values():
                visit(value)
        elif isinstance(node, (tuple, list)):
            for item in node:
                visit(item)

    visit(rules_or_tree)
    return {name: tuple(sorted(values)) for name, values in sorted(found.items())}


@dataclass(frozen=True)
class MonotoneSpec:
    feature: str
    direction: str = "non_decreasing"

    def __post_init__(self) -> None:
        _name(self.feature)
        if self.direction not in ("non_decreasing", "non_increasing"):
            raise ValueError("invalid monotonicity direction")


@dataclass(frozen=True)
class Counterexample:
    kind: str
    x: Cell
    action: str | None
    clause: str
    feature: str | None = None
    x_high: Cell | None = None
    action_high: str | None = None


def _table_digest(cell_space: CellSpace, actions: Sequence) -> str:
    return _sha256({"space": cell_space.to_dict(), "actions": actions})


@dataclass(frozen=True)
class PolicyProofCertificate:
    """The digest binds the results, declared checks and evaluated table.

    This checksum is reproducible and detects changes against a trusted
    digest. It does not authenticate the author or serialize Python callbacks.
    """

    verified: bool
    cells_checked: int
    totality_ok: bool
    monotonicity_ok: bool
    tier0_ok: bool
    counterexamples: tuple[Counterexample, ...]
    order_sensitive_pairs: tuple[tuple[str, str], ...]
    action_order: tuple[str, ...]
    monotone_specs: tuple[MonotoneSpec, ...]
    tier0_checked: bool
    rules: tuple[tuple[str, str], ...]
    table_sha256: str
    certificate_sha256: str = field(init=False, default="")

    def __post_init__(self) -> None:
        checks = (self.totality_ok, self.monotonicity_ok, self.tier0_ok)
        if type(self.cells_checked) is not int or self.cells_checked < 1:
            raise ValueError("cells_checked must be a positive integer")
        if any(type(flag) is not bool for flag in (*checks, self.verified, self.tier0_checked)):
            raise ValueError("expected boolean proof flags")
        if self.verified != all(checks) or self.verified == bool(self.counterexamples):
            raise ValueError("inconsistent certificate verdict")
        payload = asdict(self)
        del payload["certificate_sha256"]
        object.__setattr__(self, "certificate_sha256", _sha256(payload))

    def matches(self, cell_space: CellSpace, actions: Sequence[str]) -> bool:
        return (
            self.cells_checked == cell_space.cell_count == len(actions)
            and self.table_sha256 == _table_digest(cell_space, actions)
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping) -> PolicyProofCertificate:
        data = dict(payload)
        expected = data.pop("certificate_sha256")
        data["monotone_specs"] = tuple(MonotoneSpec(**s) for s in data["monotone_specs"])
        data["counterexamples"] = tuple(Counterexample(**x) for x in data["counterexamples"])
        data["action_order"] = _sequence(data["action_order"])
        for key in ("rules", "order_sensitive_pairs"):
            data[key] = tuple(_sequence(pair) for pair in data[key])
        certificate = cls(**data)
        if certificate.certificate_sha256 != expected:
            raise ValueError("certificate digest mismatch")
        return certificate


def normalize_invariant_result(verdict: Any) -> tuple[bool, str]:
    if type(verdict) is bool:
        return verdict, "tier0_invariant"
    if (
        isinstance(verdict, tuple) and len(verdict) == 2
        and type(verdict[0]) is bool and type(verdict[1]) is str
    ):
        return verdict
    raise ValueError("tier0_invariant must return bool or (bool, str)")


def prove_policy(
    policy_fn: Callable[[Cell], str],
    cell_space: CellSpace,
    *,
    action_order: Sequence[str] | None = None,
    monotone_specs: Sequence[MonotoneSpec] = (),
    tier0_invariant: Callable[[Cell, str], bool | tuple[bool, str]] | None = None,
    rules_list: Sequence[Rule] | None = None,
) -> PolicyProofCertificate:
    """Evaluate once per cell, reporting the first witness per failed property.

    Adjacent witnesses are minimal in product iteration order. Without an
    action order, totality requires nonblank string actions. Overlap is an
    advisory audit of pairwise commutativity across the declared domain,
    including matches shadowed by earlier rules in the current order.
    """
    order = () if action_order is None else _sequence(action_order)
    ranks = {_name(action): i for i, action in enumerate(order)}
    if len(ranks) != len(order) or (action_order is not None and not ranks):
        raise ValueError("action_order must contain distinct actions")
    specs = _sequence(monotone_specs)
    if specs and not ranks:
        raise ValueError("monotonicity requires action_order")

    # In product order, subtracting the size of the suffix moves just one
    # step along an axis. Check the coordinate before crossing a row boundary.
    axes = {}
    stride = 1
    for axis in reversed(cell_space.axes):
        axes[axis.name] = (axis.values, stride)
        stride *= len(axis.values)
    for spec in specs:
        if not isinstance(spec, MonotoneSpec) or spec.feature not in axes:
            raise ValueError(f"invalid monotone specification {spec!r}")
    if len({s.feature for s in specs}) != len(specs):
        raise ValueError("expected one monotone specification per feature")

    rules = () if rules_list is None else _sequence(rules_list)
    if len({_name(name) for name, _, _ in rules}) != len(rules):
        raise ValueError("rule names must be distinct")
    for name, pred, action in rules:
        _name(action)
        if not callable(pred) or (ranks and action not in ranks):
            raise ValueError(f"invalid rule {name!r}")

    violations: dict[tuple[str, str], Counterexample] = {}
    overlaps: set[tuple[int, int]] = set()
    actions: list[str | None] = []
    for i, x in enumerate(cell_space):
        if rules:
            matches = []
            for j, (name, pred, _) in enumerate(rules):
                verdict = pred(x.copy())
                if type(verdict) is not bool:
                    raise ValueError(f"rule {name!r} must return bool")
                if verdict:
                    matches.append(j)
            for a, b in combinations(matches, 2):
                if rules[a][2] != rules[b][2]:
                    overlaps.add((a, b))

        action = None
        try:
            action = _name(policy_fn(x.copy()))
            if ranks and action not in ranks:
                raise ValueError("undeclared action")
        except Exception as exc:
            if ("totality", "") not in violations:
                violations["totality", ""] = Counterexample(
                    "totality", x, action, f"{type(exc).__name__}: {exc}"
                )
            actions.append(None)
            continue
        actions.append(action)

        if tier0_invariant is not None:
            try:
                ok, clause = normalize_invariant_result(tier0_invariant(x.copy(), action))
            except Exception as exc:
                ok, clause = False, f"{type(exc).__name__}: {exc}"
            if not ok and ("tier0", "") not in violations:
                violations["tier0", ""] = Counterexample("tier0", x, action, clause)

        for spec in specs:
            values, stride = axes[spec.feature]
            coordinate = (i // stride) % len(values)
            if not coordinate or actions[i - stride] is None:
                continue
            previous = actions[i - stride]
            delta = ranks[action] - ranks[previous]
            wrong = delta < 0 if spec.direction == "non_decreasing" else delta > 0
            key = ("monotonicity", spec.feature)
            if wrong and key not in violations:
                low = {**x, spec.feature: values[coordinate - 1]}
                violations[key] = Counterexample(
                    "monotonicity", low, previous, spec.direction, spec.feature, x, action
                )

    total = ("totality", "") not in violations
    monotone = not specs or (
        total and all(("monotonicity", s.feature) not in violations for s in specs)
    )
    safe = tier0_invariant is None or (total and ("tier0", "") not in violations)
    return PolicyProofCertificate(
        verified=total and monotone and safe,
        cells_checked=len(actions),
        totality_ok=total,
        monotonicity_ok=monotone,
        tier0_ok=safe,
        counterexamples=tuple(violations.values()),
        order_sensitive_pairs=tuple((rules[a][0], rules[b][0]) for a, b in sorted(overlaps)),
        action_order=order,
        monotone_specs=specs,
        tier0_checked=tier0_invariant is not None,
        rules=tuple((name, action) for name, _, action in rules),
        table_sha256=_table_digest(cell_space, actions),
    )
