"""A grouped selector trial for frozen, named two-dimensional forecasts.

Only development labels train the selectors. Calibration locks a comparator
and an abstention threshold. A single reveal scores all frozen predictions.
"""

from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import dist
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import numpy as np

from workshop import forecast_gate
from workshop.holdout_wear_budget import AdaptiveHoldoutWearTracker, HoldoutReadRequest


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def _fields(row, keys):
    if type(row) is not dict or row.keys() != set(keys.split()):
        raise ValueError(f"expected exactly these fields: {keys}")


def _name(value):
    if type(value) is not str or not value.strip() or value != value.strip():
        raise ValueError("expected a nonempty identifier")
    return value


def _number(value):
    if type(value) not in (int, float) or not -1e100 <= value <= 1e100:
        raise ValueError("expected a finite, representable number")


def _point(point):
    if type(point) is not list or len(point) != 2:
        raise ValueError("expected an [x,y] vector")
    for coordinate in point:
        _number(coordinate)


def validate_forecast(row):
    """Strict pre-reveal JSON. Provenance of a permitted value still needs an audit."""
    _fields(row, "group case play cutoff baseline alternatives original context version")
    for key in ("group", "case", "play", "version", "original"):
        _name(row[key])
    if type(row["cutoff"]) is not int or row["cutoff"] != 0:
        raise ValueError("cutoff must be integer zero")
    _fields(row["context"], "cue")
    _number(row["context"]["cue"])
    if abs(row["context"]["cue"]) > 1:
        raise ValueError("normalized cue must lie in [-1,1]")
    _point(row["baseline"])
    alternatives = row["alternatives"]
    if type(alternatives) is not dict or not alternatives or "direct" in alternatives:
        raise ValueError("expected named alternatives distinct from direct")
    for name, vector in alternatives.items():
        _name(name)
        _point(vector)
    if row["original"] not in ("direct", *alternatives):
        raise ValueError("unknown original choice")


def validate_label(label):
    _fields(label, "group case outcome protected excluded")
    _name(label["group"])
    _name(label["case"])
    if type(label["protected"]) is not bool:
        raise ValueError("protected must be a boolean")
    if label["excluded"] is not None:
        _name(label["excluded"])
    if label["excluded"] is not None and label["outcome"] is not None:
        raise ValueError("excluded outcome must be null")
    if label["outcome"] is None:
        if label["excluded"] is None:
            raise ValueError("missing outcome requires an exclusion reason")
    else:
        _point(label["outcome"])


def _key(row):
    return row["group"], row["case"]


def _inventory(forecasts, split):
    _fields(split, "development calibration held")
    owner = {}
    for phase, groups in split.items():
        if type(groups) is not list or not groups:
            raise ValueError("each split requires a list of groups")
        for group in groups:
            if _name(group) in owner:
                raise ValueError("duplicate group or split overlap")
            owner[group] = phase
    by_key = {}
    schema = None
    for row in forecasts:
        validate_forecast(row)
        shape = row["version"], tuple(row["alternatives"])
        if schema is not None and shape != schema:
            raise ValueError("candidate names, order or version changed")
        schema = shape
        if _key(row) in by_key:
            raise ValueError("duplicate forecast")
        by_key[_key(row)] = row
    if set(owner) != {g for g, _ in by_key}:
        raise ValueError("split and forecast groups differ")
    return by_key, owner


def _targets(labels, expected):
    targets = {}
    for label in labels:
        validate_label(label)
        key = _key(label)
        if key in targets:
            raise ValueError("duplicate label")
        targets[key] = label
    if targets.keys() != set(expected):
        raise ValueError("labels must match forecasts exactly")
    return targets



def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


CHEAP = ["direct", "original", "constant", "center", "gate", "nearest"]
HEADS = ["nearest", "risk", "hidden", "shuffled", "correction"]
METHODS = CHEAP + HEADS[1:]
RULES = dict(
    margin_tie="larger margin", cheap_tie="listed order",
    primary="risk", loss="euclidean/play/group", gain="comparator minus risk",
    min_relative=0.05, protected_radius=5, max_protected_delta=0.02,
    min_groups=8, min_cases=20,
    bootstrap_seed=20261226, draws=10_000, steps=80, batch_size=32,
    harm_penalty=0.5, margins=[0.0, 0.25, 0.75, 1.5], seed=42,
)


def config(row):
    return dict(
        version=row["version"], alternatives=list(row["alternatives"]),
        methods=METHODS, choice_only=[p for p in METHODS if p != "center"],
        cheap=CHEAP, primary="risk",
    )


def points(row):
    return {"direct": row["baseline"], **row["alternatives"]}


def _losses(row, label):
    return [dist(point, label["outcome"]) for point in points(row).values()]


def _features(row, hide=False):
    cue = 0 if hide else row["context"]["cue"]
    return (1.0, cue, abs(cue))


@dataclass(frozen=True)
class Head:
    """One linear readout per arm, trained with squared loss."""

    weights: tuple
    margin: float
    hidden: bool

    def predict(self, row):
        x = _features(row, self.hidden)
        return [_dot(w, x) for w in self.weights]

    def choose(self, row, margin=None):
        scores = self.predict(row)
        best = max(range(len(scores)), key=scores.__getitem__)
        threshold = self.margin if margin is None else margin
        return best if scores[best] - scores[0] > threshold else 0


def _targets_for_head(losses, nearest):
    if nearest:
        winner = min(range(len(losses)), key=losses.__getitem__)
        return [float(i == winner) for i in range(len(losses))]
    # Estimate improvement against direct with a surcharge for costly wrong turns.
    gains = [losses[0] - error for error in losses]
    return [gain - RULES["harm_penalty"] * max(0, -gain) for gain in gains]


def _fit_head(rows, losses, method):
    hidden = method == "hidden"
    nearest = method == "nearest"
    xs = [_features(r, hidden) for r in rows]
    ys = [_targets_for_head(d, nearest) for d in losses]
    pool = list(range(len(rows)))
    if method == "correction":
        pool = [
            i for i, row in enumerate(rows)
            if losses[i][list(points(row)).index(row["original"])] > min(losses[i])
        ]
    # Identical batches for nearest and risk. Corrections draw from misses
    # only, while replay also draws from already-correct decisions.
    weights = [[0.0] * 3 for _ in losses[0]]
    rng = Random(RULES["seed"])
    for _ in range(RULES["steps"] if pool else 0):
        batch = rng.choices(pool, k=RULES["batch_size"])
        for j, w in enumerate(weights):
            residual = [ys[i][j] - _dot(w, xs[i]) for i in batch]
            for k in range(3):
                w[k] += 0.2 * sum(e * xs[i][k] for e, i in zip(residual, batch)) / len(batch)
    return Head(tuple(tuple(w) for w in weights), 0.0, hidden), len(pool)


def _shuffled(rows, losses):
    """Rotate whole development blocks with matching cardinality."""
    indices = defaultdict(list)
    for i, row in enumerate(rows):
        indices[row["group"]].append(i)
    bins = defaultdict(list)
    for group, block in indices.items():
        bins[len(block)].append(group)
    donors = {}
    rng = Random(RULES["seed"])
    shuffled = list(losses)
    for groups in bins.values():
        rng.shuffle(groups)
        for group, donor in zip(groups, groups[1:] + groups[:1]):
            donors[group] = donor
            for i, j in zip(indices[group], indices[donor], strict=True):
                shuffled[i] = losses[j]
    return shuffled, donors


def _group_values(rows, value):
    plays = defaultdict(lambda: defaultdict(list))
    for row in rows:
        plays[row["group"]][row["play"]].append(value(row))
    return {
        group: mean(mean(values) for values in block.values())
        for group, block in plays.items()
    }


def _average(rows, value):
    return mean(_group_values(rows, value).values())


def _train(dev, cal, timings):
    rows = [forecast_gate.Row(r["group"], _features(r)[1:], points(r), y["outcome"])
            for r, y in dev]
    gate = forecast_gate.fit(rows)
    examples = [r for r, _ in dev]
    losses = [_losses(r, y) for r, y in dev]
    shuffled, donors = _shuffled(examples, losses)
    changed = sum(a != b for a, b in zip(losses, shuffled))
    if any(g == d for g, d in donors.items()):
        raise ValueError("group shuffle ineffective; use matched development blocks")
    calibration = [r for r, _ in cal]
    cal_losses = {_key(r): _losses(r, label) for r, label in cal}
    heads, training = {}, {}
    for method in HEADS:
        start = perf_counter()
        model, count = _fit_head(examples, shuffled if method == "shuffled" else losses, method)
        if method != "nearest":
            def error(margin):
                return _average(calibration, lambda r: cal_losses[_key(r)][model.choose(r, margin)])
            # On a tie retain more direct predictions by using the larger margin.
            margin = min(reversed(RULES["margins"]), key=error)
            model = Head(model.weights, margin, model.hidden)
        heads[method] = model
        if timings is not None:
            timings[method] = dict(fit_ms=1000 * (perf_counter() - start))
        state = asdict(model)
        training[method] = dict(
            examples=count, steps=RULES["steps"] if count else 0,
            batch_size=RULES["batch_size"], seed=RULES["seed"], checkpoint=state,
            checkpoint_bytes=len(json.dumps(state, separators=(",", ":")).encode()),
            parameters=sum(len(w) for w in model.weights),
            changed=sum(weight != 0 for w in model.weights for weight in w),
        )
    return gate, heads, training, dict(donors=donors, changed=changed, effective=changed > 0)


def _predict(row, gate, heads, timings):
    candidates = points(row)
    names = list(candidates)
    arm, _ = gate.decide(_features(row)[1:], candidates)
    choices = dict(
        direct="direct", original=row["original"], constant=names[gate.constant],
        center="center", gate=names[arm],
    )
    for method, head in heads.items():
        start = perf_counter()
        choices[method] = names[head.choose(row)]
        if timings is not None:
            stamp = timings[method]
            stamp["predict_ms"] = stamp.get("predict_ms", 0) + 1000 * (perf_counter() - start)
    center = [mean(axis) for axis in zip(*row["alternatives"].values())]
    predictions = {p: center if p == "center" else candidates[name] for p, name in choices.items()}
    return dict(group=row["group"], case=row["case"], predictions=predictions), choices



def _reveal(row, forecast, choices, label):
    case = {**row, **forecast, **label, "choices": dict(choices)}
    if label["excluded"] is not None:
        return case
    nearest = min(points(row), key=lambda name: dist(points(row)[name], label["outcome"]))
    case["choices"]["oracle"] = nearest
    case["predictions"] = {**forecast["predictions"], "oracle": points(row)[nearest]}
    case["losses"] = {policy: dist(point, label["outcome"])
                      for policy, point in case["predictions"].items()}
    return case


def _metrics(rows, policy):
    def gain(r):
        return r["losses"]["direct"] - r["losses"][policy]

    protected = [r for r in rows if r["protected"]]
    return dict(
        loss=_average(rows, lambda r: r["losses"][policy]),
        gain=_average(rows, gain),
        regret=_average(rows, lambda r: r["losses"][policy] - r["losses"]["oracle"]),
        switches=sum(r["predictions"][policy] != r["baseline"] for r in rows),
        better=sum(gain(r) > 0 for r in rows),
        worse=sum(gain(r) < 0 for r in rows),
        fixed=sum(r["losses"][policy] <= 5 < r["losses"]["direct"] for r in rows),
        broke=sum(r["losses"]["direct"] <= 5 < r["losses"][policy] for r in rows),
        protected_broke=sum(r["losses"]["direct"] <= 5 < r["losses"][policy] for r in protected),
        worst=max(r["losses"][policy] for r in rows),
    )


def _deltas(rows, reference):
    return _group_values(rows, lambda r: r["losses"][reference] - r["losses"]["risk"])


def _interval(deltas):
    # Paired resampling. All related cases move together with their group.
    if len(deltas) < RULES["min_groups"]:
        return None
    rng = np.random.default_rng(RULES["bootstrap_seed"])
    data = np.array([deltas[g] for g in sorted(deltas)])
    indices = rng.integers(len(data), size=(RULES["draws"], len(data)))
    return np.quantile(data[indices].mean(axis=1), [0.025, 0.975]).tolist()


def _compare(cases, policies, reference):
    base = policies[reference]["loss"]
    gain = base - policies["risk"]["loss"]
    relative = gain / base if base else None
    pairs = _deltas(cases, reference)
    return dict(gain=gain, relative_gain=relative, interval=_interval(pairs), group_gains=pairs)


def _screen(cases, policies, comparator, *, complete):
    sparse, failed = [], []

    def support(rows, label):
        groups = len({row["group"] for row in rows})
        if groups < RULES["min_groups"] or len(rows) < RULES["min_cases"]:
            sparse.append(f"Too little evidence for {label}.")
        return groups

    if not complete:
        sparse.append("A group is missing from the scored panel.")
    groups = support(cases, "the held panel")
    comparisons = {}
    strata = {}
    for protected in (True, False):
        rows = [r for r in cases if r["protected"] == protected]
        name = "protected" if protected else "other"
        strata[name] = dict(groups=support(rows, name), count=len(rows), checks={})

    def tail(row, method):
        return int(row["losses"][method] > RULES["protected_radius"])

    for ref in dict.fromkeys([comparator, "direct"]):
        pair = comparisons[ref] = _compare(cases, policies, ref)
        if pair["relative_gain"] is None or pair["relative_gain"] < RULES["min_relative"]:
            failed.append(f"Risk did not reduce {ref} error by 5%.")
        if pair["interval"] and pair["interval"][0] <= 0:
            sparse.append(f"The paired interval against {ref} includes no gain.")
        for name, stats in strata.items():
            rows = [r for r in cases if r["protected"] == (name == "protected")]
            deltas = _group_values(rows, lambda r: tail(r, "risk") - tail(r, ref))
            delta = mean(deltas.values()) if deltas else None
            interval = _interval(deltas)
            stats["checks"][ref] = dict(delta=delta, interval=interval)
            limit = RULES["max_protected_delta"] + 1e-12
            if delta is not None and delta > limit:
                failed.append(f"Misses over five rose by more than two points on {name} vs {ref}.")
            elif interval and interval[1] > limit:
                sparse.append(f"Tail safety is unresolved on {name} vs {ref}.")

    status = "reject" if failed else "insufficient" if sparse else "advance"
    protected = strata["protected"]
    return dict(
        status=status, reasons=failed + sparse or ["The predeclared screen passed on this panel."],
        groups=groups, protected_delta=protected["checks"][comparator]["delta"],
        protected_count=protected["count"], protected_groups=protected["groups"],
        strata=strata, comparisons=comparisons, **comparisons[comparator],
    )


def _diagnose(policies, decision, comparator):
    if decision["status"] == "insufficient":
        return "Collect the missing groups or protected observations before comparing selectors."
    if policies["oracle"]["loss"] > RULES["protected_radius"]:
        return "Even the nearest candidate misses badly. Improve the candidate set first."
    if (decision["protected_delta"] or 0) > RULES["max_protected_delta"]:
        return "Inspect protected misses before accepting a switch."
    if policies["risk"]["gain"] < -0.05 * policies["direct"]["loss"]:
        return "Switching now increases error. Test whether the cue changed direction."
    if not policies["risk"]["switches"]:
        return "The selector stayed direct. Check for a missing cue using matched cases."
    if decision["status"] == "advance":
        return "The trained selector cleared the screen. Repeat on fresh groups."
    return f"Keep the cheaper {comparator} rule. Check the costly switches before more training."


def _usable(rows):
    return [r for r in rows if r["excluded"] is None]


def _exposure(plan_hash, calibration, held, comparator):
    # One bundled look. Identical reruns are replays of this same receipt,
    # never a fresh cohort or a persistent cross-run budget.
    ledger = AdaptiveHoldoutWearTracker(plan_hash, max_reads=1, thresholdout_tolerance=0)
    receipt = ledger.record_read(HoldoutReadRequest(
        "locked-panel", tuple(METHODS), plan_hash,
        _deltas(calibration, comparator), _deltas(held, comparator),
    ))
    return dict(reads=ledger.reads_used, budget=ledger.max_reads,
                groups=sorted({r["group"] for r in held}), receipt=receipt.to_dict())


def evaluate(forecasts, labels, split, *, id="trial", title="Trial", key=None,
             timings=None, lock=None, commit=None):
    """Score a complete panel with a separate label channel.

    For sealed replay, supply labels(phase) as a callable and lock(plan)
    and commit(forecasts, receipt) hooks which persist before the next phase.
    An ordinary list supports an in-memory demonstration only.
    """
    inputs, owner = _inventory(forecasts, split)
    keys = {phase: sorted(k for k in inputs if owner[k[0]] == phase) for phase in split}
    config_row = config(next(iter(inputs.values())))
    plan = dict(
        id=id, split=split, config=config_row, rules=RULES,
        key=key, inputs_sha256=digest(list(inputs.values())),
        code_sha256={file.name: sha256(file.read_bytes()).hexdigest()
                     for file in (Path(__file__), Path(forecast_gate.__file__))},
    )
    plan_hash = digest(plan)
    alternatives = tuple(config_row["alternatives"])
    locked = deepcopy(plan)

    def check_inputs(stage):
        # Canonical JSON sorts names, but their original order breaks distance ties.
        if (digest(plan) != plan_hash or digest(locked) != plan_hash or
                digest(list(inputs.values())) != plan["inputs_sha256"] or
                any(tuple(r["alternatives"]) != alternatives for r in inputs.values())):
            raise ValueError(f"trial changed {stage}")

    if lock is not None:
        lock(locked)
        check_inputs("during lock")
    if callable(labels):
        load = labels
    else:
        index = _targets(labels, inputs)
        def load(phase):
            return [index[k] for k in keys[phase]]

    def reveal(phase):
        return _targets(load(phase), keys[phase])

    def usable(phase):
        data = reveal(phase)
        return [(inputs[k], data[k]) for k in keys[phase] if data[k]["excluded"] is None]

    dev, calibration = usable("development"), usable("calibration")
    if len({row["group"] for row, _ in dev}) < 4 or not calibration:
        raise ValueError("need four development groups and scorable calibration examples")
    check_inputs("before training")
    gate, heads, training, control = _train(dev, calibration, timings)
    predictions, choices = {}, {}
    for k in keys["calibration"] + keys["held"]:
        predictions[k], choices[k] = _predict(inputs[k], gate, heads, timings)
    cal = [_reveal(row, predictions[_key(row)], choices[_key(row)], label)
           for row, label in calibration]
    calibration_scores = {p: _average(cal, lambda r: r["losses"][p]) for p in CHEAP}
    comparator = min(CHEAP, key=calibration_scores.get)
    frozen = list(predictions.values())
    receipt = dict(
        plan_sha256=plan_hash, comparator=comparator, predictions_sha256=digest(frozen),
        checkpoint_sha256=digest(training), calibration=calibration_scores, training=training,
    )
    # Hooks see detached copies. Retain private hashes so a callback cannot
    # replace predictions and simply update its own copy of the receipt.
    receipt_hash = digest(receipt)
    recorded, stamp = deepcopy(frozen), deepcopy(receipt)

    def check_record(stage):
        check_inputs(stage)
        if (digest(stamp) != receipt_hash or digest(receipt) != receipt_hash or
                digest(recorded) != receipt["predictions_sha256"] or
                digest(frozen) != receipt["predictions_sha256"]):
            raise ValueError(f"forecasts or receipt changed {stage}")

    if commit is not None:
        commit(recorded, stamp)
    check_record("during fit")
    labels_held = reveal("held")
    check_record("during replay")
    cases = [_reveal(inputs[k], predictions[k], choices[k], labels_held[k]) for k in keys["held"]]
    scored = _usable(cases)
    if not scored:
        return dict(
            id=id, title=title, comparator=comparator, split=split,
            decision=dict(status="insufficient", reasons=["No eligible held outcomes."]),
            policies={}, cases=cases, forecasts=frozen, receipt=receipt, plan=plan,
            exposure=dict(reads=1, budget=1, groups=split["held"]),
            exclusions=dict(Counter(r["excluded"] for r in cases)),
        )
    exposure = _exposure(plan_hash, cal, scored, comparator)
    exposure["consumed"] = list(split["held"])
    policies = {p: _metrics(scored, p) for p in [*METHODS, "oracle"]}
    complete = (len(exposure["groups"]) == len(split["held"]) and
                len({r["group"] for r in cal}) == len(split["calibration"]))
    decision = _screen(scored, policies, comparator, complete=complete)
    return dict(
        id=id, title=title, diagnosis=_diagnose(policies, decision, comparator),
        decision=decision, comparator=comparator, policies=policies, cases=cases,
        split=split, config=config_row, plan=plan, receipt=receipt, exposure=exposure,
        forecasts=frozen, training=training, controls=control,
        exclusions=dict(Counter(r["excluded"] for r in cases if r["excluded"] is not None)),
        counts=dict(development=len(dev), calibration=len(cal), held=len(scored)),
    )
