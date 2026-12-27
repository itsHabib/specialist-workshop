"""A small offline investigation. Keep the original labels on this machine."""

from collections import Counter, defaultdict
import math

# Each view is what the decision could actually see. Labels come from a separate check.
DEMO = [
    dict(zip(("id", "view", "expected", "base", "candidate"), row))
    for row in (
        ("a", "empty", "wait", "wait", "wait"),
        ("b", "single", "accept", "wait", "accept"),
        ("c", "single", "wait", "wait", "accept"),
        ("d", "many", "wait", "wait", "wait"),
    )
]


def investigate(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("supply a nonempty array of cases")
    seen = set()
    groups = defaultdict(dict)
    changes = {"gains": [], "losses": [], "still_wrong": [], "both_right": []}
    for r in rows:
        if (not isinstance(r, dict) or set(r) != set(DEMO[0])
                or any(not isinstance(v, str) or not v.strip() for v in r.values())):
            raise ValueError("each case needs nonempty strings id, view, expected, base, candidate")
        key = r["id"]
        if key in seen:
            raise ValueError("repeated case id")
        seen.add(key)
        groups[r["view"]][key] = r["expected"]
        before, after = (r[k] == r["expected"] for k in ("base", "candidate"))
        bucket = (("still_wrong", "gains"), ("losses", "both_right"))[before][after]
        changes[bucket].append(key)

    pairs = []
    ceiling = 0
    for group in groups.values():
        ceiling += max(Counter(group.values()).values())
        first = next(iter(group))
        other = next((k for k in group if group[k] != group[first]), None)
        if other is not None:
            pairs.append([first, other])

    if pairs:
        action = ("Check the labels of the conflicting pair. If both stand, find one fact "
                  "available before the decision that separates them. Otherwise abstain. "
                  "Test again with that fact removed. See experiments/information_loss.py.")
    elif changes["losses"]:
        action = ("Minimize one regression. Keep it and a gain as separate checks. "
                  "Try the change only on cases you can distinguish in advance. "
                  "See skills/next-experiment/scripts/compare.py.")
    elif changes["still_wrong"]:
        action = ("Replay the first shared miss. Was the correct option ever proposed? "
                  "If absent, improve proposals. Otherwise compare the selection rule "
                  "with an exhaustive check on a tiny example. See experiments/decision_limits.")
    elif changes["gains"]:
        action = ("Freeze the rule. Try it on a new family and change one assumption. "
                  "Keep the simplest version that survives. See skills/counterfactual-data-engine.")
    else:
        action = "Both solved these cases. Try a boundary case before adding complexity."
    return dict(total=len(rows), base=len(changes["both_right"])+len(changes["losses"]),
                candidate=len(changes["both_right"])+len(changes["gains"]),
                **changes, conflicting_ids=pairs, view_only_ceiling=ceiling,
                scope="Maximum correct on this sample for one fixed answer per view. "
                      "The bound only applies to methods using exactly that information.",
                next_step=action)


def recommend(cards, query, limit=3):
    """Rank by overlap with problem wording only. Withhold the answer until requested."""
    import re

    def words(text):
        return set(re.findall(r"[a-z0-9]{3,}", text.lower())) - {
            "the", "and", "for", "with", "are", "from", "but", "how", "you", "that", "this",
        }

    terms = words(query)
    indexed = [(c, words(c["family"] + " " + c["problem"])) for c in cards]
    freq = Counter(t for _, keys in indexed for t in keys)
    matches = []
    for card, keys in indexed:
        overlap = sorted(terms & keys)
        if overlap:
            weight = sum(math.log1p(len(cards) / freq[word]) for word in overlap)
            matches.append((-weight, card["id"], card))
    return [{k: card[k] for k in ("id", "family", "problem")}
            for _, _, card in sorted(matches)[:limit]]
