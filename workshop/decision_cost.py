"""Compare binary decision costs over every cutoff; see forecast_lab/COSTS.md."""
from collections import defaultdict
from fractions import Fraction
from math import fsum, isfinite


def _probability(value):
    if type(value) not in (int, float) or not 0 <= value <= 1 or not isfinite(value):
        raise ValueError("probabilities and thresholds must be finite numbers in [0, 1]")
    return float(value)


def compare(rows, thresholds=(0.5,)):
    """Return empirical Brier scores and analytic piecewise cutoff costs."""
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a nonempty list")
    checked = []
    for row in rows:
        if type(row) is not list or len(row) != 3:
            raise ValueError("each row must be [actual, baseline, candidate]")
        y, b, c = row
        if type(y) is not int or y not in (0, 1):
            raise ValueError("actual must be integer 0 or 1")
        checked.append((y, _probability(b), _probability(c)))
    if type(thresholds) not in (list, tuple):
        raise ValueError("thresholds must be a list or tuple")
    thresholds = [_probability(t) for t in thresholds]
    n = len(checked)
    points = []
    for t in thresholds:
        bf = bn = cf = cn = fixed = broken = 0
        for y, b, c in checked:
            be, ce = (b >= t) != bool(y), (c >= t) != bool(y)
            fixed += be and not ce
            broken += ce and not be
            bf += be and y == 0
            bn += be and y == 1
            cf += ce and y == 0
            cn += ce and y == 1
        bc = (bf * t + bn * (1 - t)) / n
        cc = (cf * t + cn * (1 - t)) / n
        points.append(dict(threshold=t, baseline_cost=bc, candidate_cost=cc,
                           gain=bc-cc, fixed=fixed, broken=broken))

    # Baseline minus candidate FP and FN counts on each open interval.
    events = defaultdict(lambda: [0, 0])
    fp = fn = 0
    for y, b, c in checked:
        for p, sign in ((b, 1), (c, -1)):
            if y == 0:
                fp += sign
                events[p][0] -= sign
            else:
                events[p][1] += sign
    bounds = sorted(set(events) | {0.0, 1.0})
    pieces, helps, harms = [], [], []
    for i, left in enumerate(bounds[:-1]):
        df, dn = events[left]
        fp += df
        fn += dn
        right = bounds[i + 1]
        slope = fp - fn
        cuts = [left, right]
        if slope:
            zero = -fn / slope
            if left < zero < right:
                cuts.insert(1, zero)
        for a, z in zip(cuts, cuts[1:]):
            ga = (fn + slope * a) / n
            gz = (fn + slope * z) / n
            area = (z - a) * (ga + gz)  # twice trapezoid area
            if area > 0:
                helps.append(area)
                favors = "candidate"
            elif area < 0:
                harms.append(-area)
                favors = "baseline"
            else:
                favors = "equal"
            pieces.append(dict(start=a, end=z, gain_start=ga, gain_end=gz,
                               favors=favors))
    help_total, harm_total = fsum(helps), fsum(harms)
    return dict(n=n,
                baseline_brier=fsum((b-y)**2 for y, b, c in checked)/n,
                candidate_brier=fsum((c-y)**2 for y, b, c in checked)/n,
                integrated_gain=help_total-harm_total,
                gross_help=help_total, gross_harm=harm_total,
                points=points, pieces=pieces)


def _exact(value):
    if type(value) in (int, float):
        # Match a probability as displayed in an input file. Preserve a
        # rational input unchanged, e.g. a fit that predicts exactly 1/3.
        _probability(value)
        return Fraction(str(value))
    if type(value) is Fraction and 0 <= value <= 1:
        return value
    raise ValueError("a probability must be an integer, float or Fraction in [0, 1]")


def window(rows, low=0.25, high=0.75):
    """Find the least improvement over a closed range of cutoffs.

    Same cost and tie rule as compare. Numerical outputs are exact Fractions.
    'right' is a limit immediately above a cutoff. A negative result includes
    an actual setting with higher cost. See experiments/forecast_lab/COSTS.md.
    """
    low, high = _exact(low), _exact(high)
    if low > high:
        raise ValueError("reversed cutoff interval")
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a nonempty list")

    # Cost of a positive call minus a negative one equals t - y. Thus total
    # improvement between score events has the form slope * t - offset.
    slope = offset = 0
    gain = Fraction(0)
    events = defaultdict(lambda: [0, 0])
    for row in rows:
        if type(row) is not list or len(row) != 3:
            raise ValueError("each row must be [actual, baseline, candidate]")
        y = row[0]
        if type(y) is not int or y not in (0, 1):
            raise ValueError("actual must be integer 0 or 1")
        a, b = _exact(row[1]), _exact(row[2])
        gain += (a - b) * (a + b - 2 * y)
        for score, sign in ((a, 1), (b, -1)):
            if score >= low:
                slope += sign
                offset += sign * y
                if score < high:
                    events[score][0] -= sign
                    events[score][1] -= sign * y

    # At a tie the prediction is positive. Check that point before applying
    # all its events together. Never cross the right edge of the interval.
    best = (low * slope - offset, "point", low, slope, low)
    cuts = sorted(set(events) | {high})
    for index, t in enumerate(cuts):
        best = min(best, (t * slope - offset, "point", t, slope, t))
        if t == high:
            break
        ds, do = events[t]
        slope += ds
        offset += do
        best = min(best, (t * slope - offset, "right", t, slope, cuts[index + 1]))

    worst, side, at, rate, end = best
    witness = witness_gain = None
    if worst < 0:
        witness = at
        if side == "right":
            # The limit can be strictly worse than any reachable value. Step
            # halfway to the next change or zero crossing, whichever is nearer.
            width = end - at
            if rate > 0:
                width = min(width, -worst / rate)
            witness += width / 2
        witness_gain = (worst + rate * (witness - at)) / len(rows)
    return dict(
        gain=gain / len(rows),
        worst=worst / len(rows),
        at=at,
        side=side,
        witness=witness,
        witness_gain=witness_gain,
    )
