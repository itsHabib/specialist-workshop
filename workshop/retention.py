"""Compare individual decisions under a fixed answer key.

Pass three mappings from the same stable, opaque case IDs to integer or
string labels. Restrict the call to cases whose intended answer stayed
fixed across both measurements. Report IDs only, never raw samples.
"""

from collections.abc import Mapping


def retention(target, earlier, later):
    """Partition a matched cohort. Refuse missing cases and ambiguous labels."""
    for data in (target, earlier, later):
        if not isinstance(data, Mapping):
            raise TypeError("Supply three mappings keyed by stable case ID")
        if not data or any(type(k) is not str or not k.strip() for k in data):
            raise ValueError("Case IDs must be nonempty strings")
        if any(type(v) not in (str, int) for v in data.values()):
            raise ValueError(
                "Use integer or string labels, including explicit abstentions"
            )
        if data.keys() != target.keys():
            raise ValueError("Cases differ between the answer key and predictions")
    buckets = {"kept": [], "lost": [], "recovered": [], "missed_twice": []}
    for key in sorted(target):
        if earlier[key] == target[key]:
            name = "kept" if later[key] == target[key] else "lost"
        else:
            name = "recovered" if later[key] == target[key] else "missed_twice"
        buckets[name].append(key)
    return {
        "total": len(target),
        "correct_before": len(buckets["kept"]) + len(buckets["lost"]),
        "correct_after": len(buckets["kept"]) + len(buckets["recovered"]),
        **buckets,
    }
