"""A point can continue straight or veer in either direction.

Worlds share origins, amplitudes and random draws. They are interventions
on the same groups, not independent confirmations of a recipe.
"""

from random import Random


TITLES = {
    "cue": "A useful cue",
    "missing": "A hidden direction",
    "reversed": "A cue that reverses",
    "inadequate": "No close candidate",
}


def split():
    ids = [f"g{i:02d}" for i in range(68)]
    return {"development": ids[:32], "calibration": ids[32:44], "held": ids[44:]}


def generate(world, *, seed=137):
    if world not in TITLES:
        raise ValueError("unknown world")
    phases = split()
    inputs, labels = [], []
    for groups in phases.values():
        for group in groups:
            rng = Random(f"{seed}/{group}")
            cues = [-1, -1, 1, 1, -0.4, 0.4, 0, 0]
            rng.shuffle(cues)
            offset = rng.uniform(-0.04, 0.04)
            for index, cue in enumerate(cues):
                x = rng.randint(3, 10)
                y = rng.randint(-3, 3)
                sign = (cue > 0) - (cue < 0)
                case = f"c{index}"
                inputs.append(dict(
                    group=group, case=case, play=f"p{index}", cutoff=0,
                    baseline=[x, y], alternatives={"a": [x, y + 8], "b": [x, y - 8]},
                    original=rng.choice(["direct", "a", "b"]),
                    context={"cue": 0 if world == "missing" else cue},
                    version="paired-v1",
                ))

                # In weak contexts, a frequent narrow win can conceal large misses.
                strong = abs(cue) == 1
                success = rng.random() < (0.93 if strong else 0.70) + offset
                drift = (8 if strong else 4.3) if success else -8
                if world == "reversed" and group in phases["held"]:
                    drift = -drift
                dx = 9 if world == "inadequate" else 0
                outcome = [x + dx + rng.uniform(-0.4, 0.4), y + sign * drift + rng.uniform(-0.2, 0.2)]
                labels.append(dict(
                    group=group, case=case, outcome=outcome,
                    protected=not strong, excluded=None,
                ))
    return inputs, labels, phases
