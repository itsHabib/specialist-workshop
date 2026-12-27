"""Conservative post-training selector for continuous vector forecasts.

    policy = fit(development_rows, grid=(Spec(), Spec(0), Spec(1)))
    arm, candidates = policy.decide(context, fixed_candidates)
    prediction = candidates[arm]
    report = score(policy, holdout_rows)

For two fixed methods with supplied losses see workshop.selector and
workshop.switch_audit. Here we compare named vector forecasts by Euclidean
distance. The first fixed name is the baseline. Every mapping must preserve
name order across rows, folds and inference. policy.names indexes the
returned vectors and the numbered use, beat and best metrics.

The caller owns group independence, feature availability and holdout wear.
CV standard errors are selection heuristics because training folds overlap.
The shuffled control preserves overall gains and may be inert when group
sizes are unique.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from itertools import accumulate, chain
from math import dist, fsum, hypot, isfinite, sqrt
from random import Random
from statistics import mean
from types import MappingProxyType

Vec = tuple[float, ...]
Arms = tuple[Vec, ...]
Group = int | str
Named = Mapping[str, Vec]
Extra = Callable[[Vec, Named], Named]


def _number(v):
    try:
        v = float(v)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("expected a finite number") from exc
    if not isfinite(v):
        raise ValueError("non-finite number or distance")
    return v


def _vec(v):
    if isinstance(v, (str, bytes)):
        raise TypeError("expected a vector")
    return tuple(map(_number, v))


def _named(values):
    if not isinstance(values, Mapping) or any(
        not isinstance(k, str) or not k.strip() for k in values
    ):
        raise ValueError("expected a mapping with nonempty candidate names")
    return MappingProxyType({k: _vec(v) for k, v in values.items()})


def _inputs(x, fixed):
    x, a = _vec(x), _named(fixed)
    size = len(next(iter(a.values()), ()))
    if not size or any(len(v) != size for v in a.values()):
        raise ValueError("missing baseline or inconsistent vector dimensions")
    return x, a


def _shape(x, a):
    return len(x), tuple(a), len(next(iter(a.values())))


@dataclass(frozen=True, slots=True)
class Row:
    group: Group
    x: Vec
    fixed: Named
    y: Vec

    def __post_init__(self):
        if type(self.group) not in (int, str):
            raise ValueError("group must be an int or str")
        x, a = _inputs(self.x, self.fixed)
        y = _vec(self.y)
        if len(y) != _shape(x, a)[2]:
            raise ValueError("observation dimension mismatch")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "fixed", a)
        object.__setattr__(self, "y", y)


@dataclass(frozen=True, slots=True)
class Spec:
    # None = global rule. Otherwise split one feature at a balanced cut.
    column: int | None = None
    prior: float = 6.0  # pseudo-groups favoring zero improvement
    z: float = 1.0  # group-level uncertainty penalty
    margin: float = 0.0  # minimum predicted benefit, in distance units

    def __post_init__(self):
        if self.column is not None and (
            type(self.column) is not int or self.column < 0
        ):
            raise ValueError("invalid feature column")
        for name in ("prior", "z", "margin"):
            v = _number(getattr(self, name))
            if v < 0 or (name == "prior" and v == 0):
                raise ValueError("invalid regularization parameter")
            object.__setattr__(self, name, v)


def _groups(rows):
    groups = defaultdict(list)
    shapes = set()
    for r in rows:
        groups[r.group].append(r)
        shapes.add(_shape(r.x, r.fixed))
    if len(shapes) != 1:
        raise ValueError("empty data or inconsistent input shapes")
    ordered = tuple(tuple(groups[g]) for g in sorted(groups, key=repr))
    return ordered, shapes.pop()


def _distances(y, a):
    # math.dist uses a scaled Euclidean norm, not sum(x*x)**0.5.
    return tuple(_number(dist(y, v)) for v in a)


@dataclass(frozen=True, slots=True)
class _Query:
    features: Vec
    caps: Vec


def _materialize(x, fixed, extra, expected):
    generated = _named(extra(x, fixed))
    names = tuple(fixed) + tuple(generated)
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("need a baseline and distinct alternative names")
    if expected is not None and names != expected:
        raise ValueError("candidate names or order changed")
    a = tuple(fixed.values()) + tuple(generated.values())
    if any(len(v) != len(a[0]) for v in a):
        raise ValueError("generated candidate dimension mismatch")

    # These features require no observation, group ID, or downstream score.
    caps = _distances(a[0], a)
    return names, a, _Query(x + caps[1:], caps)


def _stats(values, weights=None):
    """Mean and cluster-robust SE; one entry per participating group."""
    n = len(values)
    if n == 1:
        return values[0], None

    w = (1.0,) * n if weights is None else weights
    mass = fsum(w)
    scale = max(map(abs, values)) or 1.0
    u = tuple(v / scale for v in values)
    m = fsum(a * b for a, b in zip(w, u, strict=True)) / mass
    residuals = (a * (b - m) for a, b in zip(w, u, strict=True))
    se = hypot(*residuals) / mass * sqrt(n / (n - 1))

    # The normalized SE is at most one, apart from roundoff.
    center = mean(values) if weights is None else m * scale
    return center, min(1.0, se) * scale


def _cut(groups, column):
    """Label-blind, approximately group-balanced split, fitted locally."""
    if column is None:
        return None

    mass = defaultdict(float)
    for g in groups:
        for q, _ in g:
            if column >= len(q.features):
                raise ValueError("feature column out of range")
            mass[q.features[column]] += 1.0 / len(g)

    levels = sorted(mass)
    if len(levels) < 2:
        return None

    left = accumulate(mass[v] for v in levels[:-1])
    i, _ = min(enumerate(left), key=lambda t: abs(t[1] - len(groups) / 2))
    lo, hi = levels[i : i + 2]
    mid = lo / 2 + hi / 2
    return mid if lo <= mid < hi else lo


def _side(q, spec, cut):
    return int(cut is not None and q.features[spec.column] > cut)


@dataclass(frozen=True, slots=True)
class _Gate:
    spec: Spec
    cut: float | None
    votes: tuple[Vec, ...]


def _learn(groups, spec):
    # Each group contains (query, vector_of_observed_distances) pairs.
    cut = _cut(groups, spec.column)
    if spec.column is not None and cut is None:
        return None  # no identifiable split

    leaves = []
    for side in range(1 + int(cut is not None)):
        blocks, weights = [], []
        for g in groups:
            part = [d for q, d in g if _side(q, spec, cut) == side]
            if part:
                blocks.append(part)
                weights.append(len(part) / len(g))

        mass = fsum(weights)
        votes = [0.0] * len(groups[0][0][1])
        if mass >= 4.0:  # four group-equivalents, not four rows
            shrink = mass / (mass + spec.prior)
            for j in range(1, len(votes)):
                gains = [mean(d[0] - d[j] for d in part) for part in blocks]
                mu, se = _stats(gains, weights)
                votes[j] = max(0.0, shrink * mu - spec.z * se)
        leaves.append(tuple(votes))
    return _Gate(spec, cut, tuple(leaves))


def _pick(gate, q):
    if gate is None:
        return 0
    votes = gate.votes[_side(q, gate.spec, gate.cut)]
    # Reverse triangle inequality: improvement cannot exceed separation.
    scores = tuple(min(v, cap) for v, cap in zip(votes, q.caps, strict=True))
    j = max(range(len(scores)), key=scores.__getitem__)
    return j if scores[j] > gate.spec.margin else 0


def _splits(groups, folds, rng):
    order = list(range(len(groups)))
    rng.shuffle(order)
    for i in range(min(folds, len(groups))):
        indices = order[i::folds]
        held = set(indices)
        yield (
            tuple(g for j, g in enumerate(groups) if j not in held),
            tuple(groups[j] for j in indices),
        )


def _control(groups, rng):
    """Break feature/loss association, preserving complete loss blocks."""
    if rng is None:
        return groups
    bins = defaultdict(list)
    for g in groups:
        bins[len(g)].append(tuple(d for _, d in g))
    for bucket in bins.values():
        rng.shuffle(bucket)

    result = []
    for g in groups:
        losses = bins[len(g)].pop()
        result.append(tuple((q, d) for (q, _), d in zip(g, losses, strict=True)))
    return result


def _fixed(train):
    return lambda x, fixed: {}


@dataclass(frozen=True, slots=True)
class Policy:
    constant: int
    dev_loss: Vec
    trials: tuple[tuple[Spec, float, float], ...]
    gate: _Gate | None
    development: frozenset[Group] = field(repr=False)
    shape: tuple[int, tuple[str, ...], int]
    names: tuple[str, ...]
    extra: Extra = field(repr=False)

    def decide(self, x, fixed) -> tuple[int, Arms]:
        """Return selected index and all materialized candidate vectors."""
        x, fixed = _inputs(x, fixed)
        if _shape(x, fixed) != self.shape:
            raise ValueError("prediction schema mismatch")
        _, a, q = _materialize(x, fixed, self.extra, self.names)
        return _pick(self.gate, q), a


_DEFAULT_GRID = (Spec(), Spec(0))


def fit(
    dev,
    grid=_DEFAULT_GRID,
    *,
    build: Callable[[tuple[Row, ...]], Extra] = _fixed,
    folds=4,
    seed=0,
    control_seed=None,
) -> Policy:
    """Select on grouped development CV, then refit. Never accepts holdout.

    build(training_rows) must return a fresh, fitted function:
        extra(context, fixed_candidates) -> ordered mapping of new names to vectors

    Supply only genuinely frozen candidates in Row.fixed.
    """
    groups, shape = _groups(dev)
    grid = tuple(grid)
    if not grid or not all(isinstance(s, Spec) for s in grid):
        raise ValueError("supply a nonempty grid of Spec objects")
    if len(groups) < 4 or type(folds) is not int or not 2 <= folds <= len(groups):
        raise ValueError("need >=4 groups and a valid fold count")

    rng = Random(seed)
    null_rng = None if control_seed is None else Random(control_seed)
    names = None

    def upstream(train):
        predictor = build(tuple(chain.from_iterable(train)))
        if not callable(predictor):
            raise TypeError("build must return a prediction function")
        return predictor

    def observe(train, held):
        # No held-group observation is provided to this predictor.
        nonlocal names
        extra = upstream(train)
        result = []
        for g in held:
            block = []
            for r in g:
                names, a, q = _materialize(r.x, r.fixed, extra, names)
                block.append((q, _distances(r.y, a)))
            result.append(tuple(block))
        return result

    gains = [[] for _ in grid]
    honest = []

    for train, validation in _splits(groups, folds, rng):
        # Inner OOF generation excludes the ENTIRE outer validation fold.
        # A single cached whole-development OOF table is not safe here.
        support = [
            g
            for inner_train, inner_held in _splits(train, folds, rng)
            for g in observe(inner_train, inner_held)
        ]
        support = _control(support, null_rng)
        models = [_learn(support, s) for s in grid]

        valid = observe(train, validation)
        honest.extend(valid)
        for model, values in zip(models, gains, strict=True):
            for g in valid:
                values.append(mean(d[0] - d[_pick(model, q)] for q, d in g))

    # Predeclared selection objective: paired mean gain minus one SE.
    # The zero-gain, never-switch rule wins nonpositive objectives.
    trials = tuple((s, *_stats(v)) for s, v in zip(grid, gains, strict=True))
    chosen, improvement, se = max(trials, key=lambda t: t[1] - t[2])

    # Best constant is also chosen from honest DEVELOPMENT predictions.
    costs = tuple(
        mean(mean(d[j] for _, d in g) for g in honest) for j in range(len(names))
    )
    constant = min(range(len(names)), key=costs.__getitem__)

    # Only after selection: refit selector on all honest development
    # predictions, and upstream predictor on all development observations.
    gate = _learn(_control(honest, null_rng), chosen) if improvement > se else None

    return Policy(
        constant,
        costs,
        trials,
        gate,
        frozenset(g[0].group for g in groups),
        shape,
        names,
        upstream(groups),
    )


@dataclass(frozen=True, slots=True)
class Report:
    by_group: dict[Group, dict[str, float]]
    mean: dict[str, float]
    se: dict[str, float | None]


def score(policy: Policy, holdout, *, radius=None) -> Report:
    """Score a locked policy. All aggregate metrics weight groups equally."""
    groups, shape = _groups(holdout)
    if shape != policy.shape:
        raise ValueError("holdout schema mismatch")
    if any(g[0].group in policy.development for g in groups):
        raise ValueError("development/holdout group overlap")
    if radius is not None:
        radius = _number(radius)
        if radius < 0:
            raise ValueError("negative coverage radius")

    by_group = {}
    for g in groups:
        records = []
        for r in g:
            j, a = policy.decide(r.x, r.fixed)
            d = _distances(r.y, a)
            b, c, s, o = d[0], d[policy.constant], d[j], min(d)
            metrics = {
                "frozen": b,
                "constant": c,
                "selected": s,
                "oracle": o,
                "lift0": b - s,
                "lift": c - s,
                "regret": s - o,
                "room": b - o,
                "opportunity": o < b,
                "switch": j != 0,
                "helped": s < b,
                "harmed": s > b,
                "optimal": s == o,
            }
            for i, loss in enumerate(d):
                metrics[f"beat:{i}"] = loss < b
                metrics[f"best:{i}"] = loss == o
                metrics[f"use:{i}"] = i == j
            if radius is not None:
                metrics.update(covered=o <= radius, success=s <= radius)
            records.append(metrics)

        by_group[g[0].group] = {
            k: float(mean(record[k] for record in records)) for k in records[0]
        }

    stats = {
        k: _stats([record[k] for record in by_group.values()])
        for k in next(iter(by_group.values()))
    }
    return Report(
        by_group,
        {k: m for k, (m, _) in stats.items()},
        {k: se for k, (_, se) in stats.items()},
    )
