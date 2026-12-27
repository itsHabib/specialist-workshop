"""Match a revised sample to one already drawn, by stable row identity."""

import numpy as np

from .paired_draws import couple


def couple_ids(before, after, draws, *, seed):
    """Align keyed inventories and couple original ID draws, without mutation.

    Fingerprints identify stable features, not labels. The pairing seed must
    be independent of the random process that generated the original draws.
    """
    from fractions import Fraction
    import math

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative Python int")

    def inventory(records, name):
        if type(records) is not list or not records:
            raise ValueError(f"{name} must be a nonempty list of records")
        result = {}
        for record in records:
            if type(record) not in (list, tuple) or len(record) != 3:
                raise ValueError(f"{name} records must have ID, fingerprint, weight")
            key, fingerprint, weight = record
            if type(key) is not str or not key.strip():
                raise ValueError(f"{name} IDs must be nonempty strings")
            if type(fingerprint) is not str or not fingerprint.strip():
                raise ValueError(f"{name} fingerprints must be nonempty strings")
            if key in result:
                raise ValueError(f"duplicate ID in {name}: {key!r}")
            if (
                type(weight) not in (int, float)
                or weight < 0
                or (type(weight) is float and not math.isfinite(weight))
            ):
                raise ValueError(f"{name} weights must be finite nonnegative numbers")
            result[key] = (fingerprint, Fraction(weight))
        if not any(weight for _, weight in result.values()):
            raise ValueError(f"{name} must have positive total mass")
        return result

    left = inventory(before, "before")
    right = inventory(after, "after")
    for key in left.keys() & right.keys():
        if left[key][0] != right[key][0]:
            raise ValueError(f"fingerprint changed for ID {key!r}")
    if type(draws) is not list or not draws:
        raise ValueError("draws must be a nonempty list of before IDs")
    for key in draws:
        if type(key) is not str or key not in left or left[key][1] <= 0:
            raise ValueError("each draw must be an ID with positive before weight")

    ids = sorted(left.keys() | right.keys())
    index = {key: i for i, key in enumerate(ids)}

    def normalize(source, name):
        total = sum((weight for _, weight in source.values()), Fraction())
        values = []
        for key in ids:
            weight = source[key][1] if key in source else Fraction()
            probability = float(weight / total)
            if weight and probability == 0:
                raise ValueError(
                    f"{name} positive weight underflows normalized probability"
                )
            values.append(probability)
        return np.array(values, dtype=np.float64)

    p = normalize(left, "before")
    q = normalize(right, "after")
    revised, stats = couple(
        p, q, np.array([index[key] for key in draws], dtype=np.intp), seed=seed
    )
    return [ids[i] for i in revised], stats
