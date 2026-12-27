"""Tight bounds on straight-line displacement between uncertain 2-D points."""

import math
from decimal import Context, Decimal, InvalidOperation, localcontext
from fractions import Fraction


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError("expected a finite number")
    try:
        decimal = Decimal(str(value))
        converted = float(decimal)
    except (InvalidOperation, ValueError, OverflowError):
        raise ValueError("number is not representable") from None
    if (
        not decimal.is_finite()
        or not math.isfinite(converted)
        or (decimal and not converted)
    ):
        raise ValueError("number is not representable")
    return Fraction(decimal)


def _point(value):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("point must be a two-element list")
    return tuple(_number(v) for v in value)


def _sqrt_bound(square, upward):
    if not square:
        return 0.0
    with localcontext(Context(prec=80)):
        result = float((Decimal(square.numerator) / Decimal(square.denominator)).sqrt())
    if not math.isfinite(result) or result == 0:
        raise ValueError("result is not representable")
    represented_square = Fraction.from_float(result) ** 2
    if upward and represented_square < square:
        result = math.nextafter(result, math.inf)
    elif not upward and represented_square > square:
        result = math.nextafter(result, -math.inf)
    if not math.isfinite(result):
        raise ValueError("result is not representable")
    return result


def bounds(earlier, later, *, earlier_error, later_error, elapsed, threshold):
    """Return outward-rounded bounds and an exact threshold verdict.

    Errors are per-coordinate absolute bounds; elapsed and threshold are positive.
    Float inputs use their decimal spelling. The result describes the two endpoints.
    The intervening path is unknown.
    """
    a, b = _point(earlier), _point(later)
    e1, e2 = _number(earlier_error), _number(later_error)
    dt, cutoff = _number(elapsed), _number(threshold)
    if e1 < 0 or e2 < 0 or dt <= 0 or cutoff <= 0:
        raise ValueError("expected nonnegative errors and positive time and threshold")
    error = e1 + e2
    differences = [abs(y - x) for x, y in zip(a, b)]
    low_sq = sum(max(d - error, 0) ** 2 for d in differences) / dt**2
    high_sq = sum((d + error) ** 2 for d in differences) / dt**2
    cutoff_sq = cutoff**2
    verdict = (
        "at_least"
        if low_sq >= cutoff_sq
        else "below"
        if high_sq < cutoff_sq
        else "unknown"
    )
    return {
        "lower": _sqrt_bound(low_sq, False),
        "upper": _sqrt_bound(high_sq, True),
        "verdict": verdict,
    }
