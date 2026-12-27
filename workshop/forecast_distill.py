"""One synthetic replay. Only early features enter the student's dot product."""

from dataclasses import dataclass
from math import exp
from random import Random
from statistics import mean

from .teacher_history import compare

WARMUP = 32
START_TEST = WARMUP + 16
GROUPS = START_TEST + 24
SIZE = 16
PASSES = 12
WIDTH = 13


@dataclass(frozen=True)
class Point:
    early: tuple[float, ...]
    later: int
    finish: int


def generate(seed=261226):
    rng = Random(seed)
    groups = {}
    for period in range(GROUPS):
        cue = rng.choice((-1, 1))
        group = {}
        for index in range(SIZE):
            early = (cue, *rng.choices((-1, 1), k=WIDTH - 1))
            later = cue if rng.random() < 0.9 else -cue
            finish = int((later > 0) == (rng.random() < 0.75))
            group[str(index)] = Point(early, later, finish)
        groups[str(period)] = group
    return groups


def predict(weights, early):
    return 1 / (1 + exp(-sum(w * x for w, x in zip(weights, early, strict=True))))


def fit(start, examples, passes):
    weights = list(start)
    for _ in range(passes):
        for early, target in examples:
            step = 0.05 * (target - predict(weights, early))
            for i, value in enumerate(early):
                weights[i] += step * value
    return tuple(weights)


def teach(history, practice):
    """Add one positive and one negative pseudo-observation per sign."""
    counts = {-1: [1, 2], 1: [1, 2]}
    for group in history.values():
        for point in group.values():
            bucket = counts[point.later]
            bucket[0] += point.finish
            bucket[1] += 1
    table = {sign: yes / total for sign, (yes, total) in counts.items()}
    targets = {g: {i: table[p.later] for i, p in group.items()}
               for g, group in practice.items()}
    declaration = {"id": "warmup-table", "fitted": list(history),
                   "provided": {g: list(scores) for g, scores in targets.items()}}
    return table, targets, declaration


def rotate(scores):
    names = list(scores)
    return dict(zip(names, [scores[g] for g in names[1:] + names[:1]], strict=True))


def train(groups, *, passes=PASSES, share=100):
    # The schedule, including item IDs, is fixed independently of the readings.
    split = {}
    for t in range(GROUPS):
        role = "warmup" if t < WARMUP else "student" if t < START_TEST else "reserved"
        split[str(t)] = {"period": t, "role": role, "items": list(map(str, range(SIZE)))}
    if groups.keys() != split.keys() or any(
        groups[g].keys() != set(spec["items"]) for g, spec in split.items()
    ):
        raise ValueError("unexpected group or item inventory")

    history = {g: groups[g] for g in split if split[g]["role"] == "warmup"}
    practice = {g: groups[g] for g in split if split[g]["role"] == "student"}
    table, scores, source = teach(history, practice)
    audit = compare(split, [source])
    scrambled = rotate(scores)
    base = fit((0.0,) * WIDTH, [(p.early, p.finish) for group in history.values()
                                for p in group.values()], 1)
    hard, soft, control = [], [], []
    mix = share / 100.0
    for g, group in practice.items():
        for i, point in group.items():
            hard.append((point.early, point.finish))
            soft.append((point.early, mix * scores[g][i] + (1 - mix) * point.finish))
            control.append((point.early, mix * scrambled[g][i] + (1 - mix) * point.finish))
    students = {"hard": fit(base, hard, passes), "soft": fit(base, soft, passes),
                "rotated": fit(base, control, passes)}
    return base, students, table, audit


def evaluate(reserved, students, table, reverse):
    losses = {name: [] for name in (*students, "late")}
    for group in reserved.values():
        errors = {name: [] for name in losses}
        for point in group.values():
            early = point.early
            if reverse:
                early = (-early[0], *early[1:])
            for name, weights in students.items():
                errors[name].append((predict(weights, early) - point.finish) ** 2)
            errors["late"].append((table[point.later] - point.finish) ** 2)
        for name in losses:
            losses[name].append(mean(errors[name]))

    averages = {name: mean(values) for name, values in losses.items()}
    wins = {name: sum(a < b for a, b in zip(losses["soft"], losses[name], strict=True))
            for name in ("hard", "rotated")}
    passed = all(averages[name] - averages["soft"] >= 0.005 and wins[name] >= 16
                 for name in wins)
    return {"brier": averages, "soft_group_wins": wins, "transfer": passed,
            "by_group": losses}


def run():
    groups = generate()
    base, students, table, audit = train(groups)
    reserved = {str(t): groups[str(t)] for t in range(START_TEST, GROUPS)}
    changed = {name: sum(a != b for a, b in zip(base, weights, strict=True))
               for name, weights in students.items()}
    return {
        "history": audit,
        "teacher_counts_used": WARMUP * SIZE,
        "teacher_practice_scores": audit["student_items"],
        "shared_updates": WARMUP * SIZE,
        "updates_per_continuation": PASSES * audit["student_items"],
        "changed_weights": changed,
        "stable": evaluate(reserved, students, table, False),
        "reversed": evaluate(reserved, students, table, True),
    }
