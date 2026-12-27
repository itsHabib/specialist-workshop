"""Run one small, reproducible early-vs-late experiment on invented observations."""

from fractions import Fraction
from hashlib import sha256
import json

from . import forecast_distill as model
from .decision_cost import compare, window

PASSES = (1, 4, 12, 32)
SHARES = (0, 25, 50, 75, 100)
MEAN_GAIN = 0.005
MIN_WINS = 16


def _digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def _replay_cutoff(rows, witness):
    """Pick a displayable cutoff that reproduces every call and the loss."""
    lower, upper = Fraction(0), Fraction(1)
    slope = offset = fixed = broken = 0
    for y, hard, soft in rows:
        old, new = Fraction(str(hard)), Fraction(str(soft))
        for p in (old, new):
            if p < witness:
                lower = max(lower, p)
            else:
                upper = min(upper, p)
        a, b = old >= witness, new >= witness
        fixed += a != y and b == y
        broken += a == y and b != y
        slope += a - b
        offset += y * (a - b)
    # The endpoints and model scores are finite decimals. A witness at a
    # closed edge has a finite representation. An interior witness has room
    # on both sides. Preserve the threshold exactly in the text and receipt.
    for digits in range(2, 340):
        scale = 10**digits
        numerator = round(witness * (100 * scale))
        t = Fraction(numerator, 100 * scale)
        gain = (t * slope - offset) / len(rows)
        if lower < t <= upper and gain < 0:
            whole, decimals = divmod(numerator, scale)
            return dict(
                percent=f"{whole}.{decimals:0{digits}d}",
                threshold=float(t),
                exact=str(t),
                gain=float(gain),
                fixed=fixed,
                broken=broken,
            )
    raise ValueError("No loss-preserving decimal example")


def _cost_range(rows, pieces):
    """Describe the exact decision and retain the curve for the display only."""
    proof = window(rows)
    low, high = 0.25, 0.75
    lines = []
    for piece in pieces:
        a, b = piece["start"], piece["end"]
        left, right = max(low, a), min(high, b)
        if left >= right:
            continue
        y, z = piece["gain_start"], piece["gain_end"]
        lines.append(
            [
                left,
                y + (z - y) * ((left - a) / (b - a)),
                right,
                y + (z - y) * ((right - a) / (b - a)),
            ]
        )

    witness = proof["witness"]
    example = _replay_cutoff(rows, witness) if witness is not None else None
    return dict(
        low=low,
        high=high,
        at=float(proof["at"]),
        side=proof["side"],
        worst=float(proof["worst"]),
        example=example,
        segments=lines,
    )


def _panel(held, weights, teacher, reverse):
    results = model.evaluate(held, weights, teacher, reverse)
    # Add the original model and one outcome-level explanation to every group.
    # Keep original order so both views address exactly the same point.
    details = []
    for group in held.values():
        samples = []
        for p in group.values():
            first = p.early if not reverse else (-p.early[0], *p.early[1:])
            predictions = {name: model.predict(w, first) for name, w in weights.items()}
            predictions["late"] = teacher[p.later]
            samples.append(
                dict(
                    cue=first[0], later=p.later, actual=p.finish, estimates=predictions
                )
            )
        details.append(samples)
    changes = {"improved": 0, "harmed": 0, "same": 0}
    for group in details:
        for row in group:
            hard, soft = (int(row["estimates"][k] >= 0.5) for k in ("hard", "soft"))
            value = (
                "same"
                if hard == soft
                else "improved"
                if soft == row["actual"]
                else "harmed"
            )
            row["change"] = value
            changes[value] += 1
    checks = {}
    for control, wins in results["soft_group_wins"].items():
        gain = results["brier"][control] - results["brier"]["soft"]
        checks[control] = {
            "saved": gain,
            "wins": wins,
            "passed": gain >= MEAN_GAIN and wins >= MIN_WINS,
        }
    if all(x["passed"] for x in checks.values()) != results["transfer"]:
        raise ValueError("Decision disagreement")
    rows = [
        [s["actual"], s["estimates"]["hard"], s["estimates"]["soft"]]
        for group in details
        for s in group
    ]
    decision = compare(rows, thresholds=[0.25, 0.5, 0.75])
    decision["range"] = _cost_range(rows, decision.pop("pieces"))
    if abs(decision["integrated_gain"] - checks["hard"]["saved"]) > 1e-12:
        raise ValueError("Decision costs disagree with probability score")
    return dict(
        **results, checks=checks, changes=changes, samples=details, decision=decision
    )


def run(*, seed=261226, passes=12, share=100):
    """Share is the percent of each practice target supplied by a teacher."""
    if type(seed) is not int or not 0 <= seed <= 999999:
        raise ValueError("Choose a seed between 0 and 999999.")
    if type(passes) is not int or passes not in PASSES:
        raise ValueError("Choose 1, 4, 12 or 32 passes.")
    if type(share) is not int or share not in SHARES:
        raise ValueError("Choose a teacher percentage in steps of 25.")
    groups = model.generate(seed)
    initial, students, teacher, history = model.train(
        groups, passes=passes, share=share
    )
    weights = {"start": initial, **students}
    config = dict(schema="teach-early/v1", seed=seed, passes=passes, share=share)
    frozen = _digest(dict(config=config, weights=weights, teacher=teacher))
    held = {str(i): groups[str(i)] for i in range(model.START_TEST, model.GROUPS)}
    panels = {
        name: _panel(held, weights, teacher, reverse)
        for name, reverse in (("stable", False), ("reversed", True))
    }
    changed = {
        k: sum(x != z for x, z in zip(initial, w, strict=True))
        for k, w in students.items()
    }
    return dict(
        config=config,
        checkpoint=frozen,
        history=history,
        fits={k: _digest(v) for k, v in weights.items()},
        cost=dict(
            start_updates=model.WARMUP * model.SIZE,
            teacher_observations=model.WARMUP * model.SIZE,
            teacher_lookups=history["student_items"],
            updates_per_student=passes * history["student_items"],
            parameters=model.WIDTH,
            changed=changed,
        ),
        thresholds=dict(gain=MEAN_GAIN, group_wins=MIN_WINS),
        panels=panels,
    )
