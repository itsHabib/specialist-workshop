"""Maximally match two categorical samplers over aligned row identities."""

import numpy as np


def _probabilities(weights, name):
    if not isinstance(weights, np.ndarray) or weights.ndim != 1 or weights.dtype.kind != "f":
        raise ValueError(f"{name} must be a 1-D floating array")
    if not np.isfinite(weights).all() or np.any(weights < 0) or np.any(weights > 1.000001):
        raise ValueError(f"{name} must contain finite probabilities")
    values = np.asarray(weights, dtype=np.float64)
    mass = values.sum()
    if not np.isclose(mass, 1.0, atol=1e-7, rtol=0):
        raise ValueError(f"{name} must sum to one")
    return values / mass


def couple(before, after, draws, *, seed):
    """Return revised indices and counts for independent draws with replacement.

    Both arrays must use identical row order. Zero out removed rows in after.
    Use a seed independent of the original draws. Marginals hold over repeated
    sampling, not as exact quotas for one fixed batch.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative Python int")
    p = _probabilities(before, "before")
    q = _probabilities(after, "after")
    if p.shape != q.shape:
        raise ValueError("weights must cover the same ordered rows")
    if not isinstance(draws, np.ndarray) or draws.ndim != 1 or draws.dtype.kind not in "iu":
        raise ValueError("draws must be a 1-D integer array")
    if np.any(draws < 0) or np.any(draws >= p.size) or np.any(p[draws] == 0):
        raise ValueError("each draw must index a positive before weight")

    # Preserve min(p_i, q_i) at each identity. Only rows losing mass
    # can be replaced, and only rows gaining mass can receive replacements.
    rng = np.random.default_rng(seed)
    result = draws.astype(np.intp, copy=True)
    keep = np.minimum(p, q)
    replace = rng.random(result.size) >= keep[result] / p[result]
    changed = int(np.count_nonzero(replace))
    if changed:
        residual = q - keep
        result[replace] = rng.choice(q.size, size=changed, p=residual / residual.sum())

    return result, {
        "draws": int(result.size),
        "changed": changed,
        "total_variation": float(np.abs(p - q).sum() / 2),
    }
