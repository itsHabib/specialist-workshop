"""Compare a candidate with the lowest-loss baseline across equal-weight groups."""
from fractions import Fraction


def compare(rows):
    if type(rows) is not list or not rows or type(rows[0]) is not list:
        return {"invalid": True}
    width = len(rows[0])
    if width < 3:
        return {"invalid": True}

    # Each accumulator holds the group size followed by column loss totals.
    totals = {}
    for row in rows:
        if type(row) is not list or len(row) != width:
            return {"invalid": True}
        if any(type(value) is not int or value < 0 for value in row):
            return {"invalid": True}
        group = row[0]
        if group not in totals:
            totals[group] = [0] * width
        counts = totals[group]
        counts[0] += 1
        for column in range(1, width):
            counts[column] += row[column]

    # All columns have the same group denominator, so defer division.
    losses = [Fraction(0)] * width
    for counts in totals.values():
        for column in range(1, width):
            losses[column] += Fraction(counts[column], counts[0])
    best = min(range(2, width), key=losses.__getitem__)
    groups = len(totals)
    gain = (losses[best] - losses[1]) / groups
    wins = sum(counts[1] < counts[best] for counts in totals.values())
    return {
        "baseline": best - 2,
        "gain": [gain.numerator, gain.denominator],
        "groups": groups,
        "wins": wins,
        "advance": gain > 0 and wins > groups // 2,
    }
