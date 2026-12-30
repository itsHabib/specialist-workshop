"""Measure fault detection on the real path and attribute stops on clean controls."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
import math
from typing import Any

from .lexicographic_gate import _flag, _number
from .verifier_alignment import _identifier

__all__ = [
    "PlantedFaultGateReport",
    "clopper_pearson_lower_bound",
    "clopper_pearson_interval",
    "min_trials_for_recall_bound",
    "evaluate_planted_fault_gate",
    "build_demo_planted_fault_records",
]


def _probability(value: float, name: str) -> float:
    p = _number(value, name)
    if not 0 < p < 1:
        raise ValueError(f"{name} must be strictly between zero and one")
    return p


def _count(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _log_tail(k: int, n: int, log_p: float, log_q: float) -> float:
    """Log P(X >= k) on the decreasing side of the binomial mass function.

    Factor out the first mass and sum ratios. Even a tail smaller than the
    smallest positive float remains comparable in log space.
    """
    if min(k, n - k) < 128:
        log_choose = math.log(math.comb(n, k))
    else:
        log_choose = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    odds = math.exp(log_p - log_q) if k < n else 0.0
    weight = total = 1.0
    for j in range(k, n):
        weight *= (n - j) * odds / (j + 1)
        total += weight
        if weight < 1e-20:
            break
    return math.fsum((log_choose, k * log_p, (n - k) * log_q, math.log(total)))


def _meets_bound(k: int, n: int, p: float, alpha: float) -> bool:
    # Invert P_p(X >= k) <= alpha. Reflect below the mean to avoid subtracting
    # a near-unit probability or summing ratios on the rising side.
    log_p, log_q = math.log(p), math.log1p(-p)
    if k >= n * p:
        difference = _log_tail(k, n, log_p, log_q) - math.log(alpha)
    else:
        difference = math.log1p(-alpha) - _log_tail(n - k + 1, n, log_q, log_p)
    # At equality a one-ulp error can add a whole trial. Resolve close small
    # samples with integer arithmetic on the specified decimal probabilities.
    if abs(difference) < 1e-11 and n <= 256:
        a, b = Fraction(str(p)).as_integer_ratio()
        c, d = Fraction(str(alpha)).as_integer_ratio()
        numerator = sum(math.comb(n, j) * a**j * (b - a)**(n - j) for j in range(k, n + 1))
        return d * numerator <= c * b**n
    if p == alpha == 0.5 and 2 * k == n + 1:
        return True  # Symmetric odd-sized trials have no tie at the median.
    return difference <= 0


def clopper_pearson_lower_bound(caught: int, planted: int, alpha: float = 0.05) -> float:
    """Exact one-sided 1-alpha binomial confidence bound for independent trials."""
    k, n = _count(caught, "caught"), _count(planted, "planted")
    alpha = _probability(alpha, "alpha")
    if not n or k > n:
        raise ValueError("Require 0 <= caught <= planted and planted > 0")
    if k == 0:
        return 0.0
    if k == n:
        return math.exp(math.log(alpha) / n)
    if k == 1:
        return -math.expm1(math.log1p(-alpha) / n)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        if _meets_bound(k, n, mid, alpha):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def clopper_pearson_interval(
    caught: int, planted: int, alpha: float = 0.05, *, one_sided: bool = False,
) -> tuple[float, float]:
    """Equal-tailed 1-alpha interval, or a lower confidence bound with upper end 1."""
    alpha = _probability(alpha, "alpha")
    if type(one_sided) is not bool:
        raise ValueError("one_sided must be a boolean")
    if one_sided:
        return clopper_pearson_lower_bound(caught, planted, alpha), 1.0
    lower = clopper_pearson_lower_bound(caught, planted, alpha / 2)
    upper = 1 - clopper_pearson_lower_bound(planted - caught, planted, alpha / 2)
    return lower, upper


def min_trials_for_recall_bound(
    target_recall: float = 0.95, alpha: float = 0.05, allowed_misses: int = 0,
) -> int:
    """Smallest n whose lower bound with exactly allowed_misses reaches target."""
    target = _probability(target_recall, "target_recall")
    alpha = _probability(alpha, "alpha")
    misses = _count(allowed_misses, "allowed_misses")
    # With the miss budget fixed, the chance of so few misses decreases in n.
    lo, hi = misses, misses + 1
    while not _meets_bound(hi - misses, hi, target, alpha):
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if _meets_bound(mid - misses, mid, target, alpha):
            hi = mid
        else:
            lo = mid
    return hi


@dataclass(frozen=True)
class PlantedFaultGateReport:
    verdict: str
    block_codes: list[str]
    target_recall: float
    alpha: float
    max_false_stop_rate: float
    families: dict[str, dict[str, Any]]
    quarantined_families: list[str]
    clean_controls: int
    false_stops: int
    false_stop_rate: float | None
    false_stops_by_rule: dict[str, int]
    dominant_false_stop_rule: str | None
    dominant_false_stop_share: float | None
    projected_false_stop_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_planted_fault_gate(
    records: Sequence[Mapping[str, Any]], *, target_recall: float = 0.95,
    alpha: float = 0.05, max_false_stop_rate: float = 0.02,
) -> PlantedFaultGateReport:
    """Score each family independently. Only additional perfect trials are projected."""
    target_recall = _probability(target_recall, "target_recall")
    alpha = _probability(alpha, "alpha")
    limit = _number(max_false_stop_rate, "max_false_stop_rate")
    if limit > 1:
        raise ValueError("max_false_stop_rate must be in [0, 1]")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)) or not records:
        raise ValueError("Provide a nonempty sequence of fault or control records")

    trials: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    modes: dict[str, set[str]] = defaultdict(set)
    rules: Counter[str] = Counter()
    controls = stops = 0
    seen: set[str] = set()
    for i, row in enumerate(records):
        if not isinstance(row, Mapping):
            raise ValueError(f"Row {i} must be an object")
        if "case_id" in row:
            case = _identifier(row, "case_id", i)
            if case in seen:
                raise ValueError(f"Duplicate case_id {case!r}")
            seen.add(case)
        mode = row.get("measurement_mode", "real_path" if row.get("planted") is False else None)
        if mode not in ("real_path", "stand_in", "unmeasured"):
            raise ValueError(f"Row {i} needs a known measurement_mode")
        planted = row.get("planted")
        if planted is None and mode != "real_path":
            planted = 0
        n = int(planted) if type(planted) is bool else _count(planted, "planted")
        # A family with an integer 0/0 batch has no observations. Only
        # explicit clean cases can contribute to the control denominator.
        if mode == "real_path" and (planted is False or (not n and "family" not in row)):
            rule = row.get("stop_rule")
            if rule is not None and (not isinstance(rule, str) or not rule.strip()):
                raise ValueError("stop_rule must be a nonempty string")
            stopped = _flag(row, "caught", "false_stop", "stopped", default=True if rule else None)
            if stopped is None or (rule and not stopped):
                raise ValueError(f"Row {i} needs a consistent clean-control stop observation")
            controls += 1
            stops += stopped
            if rule:
                rules[rule.strip()] += 1
            continue
        family = _identifier(row, "family", i)
        modes[family].add(mode)
        if mode == "unmeasured" or (not n and row.get("caught") is None):
            continue
        caught = row.get("caught")
        k = int(caught) if type(caught) is bool else _count(caught, "caught")
        if k > n or (n > 1 and type(caught) is bool):
            raise ValueError(f"Row {i} needs a caught count between zero and planted")
        if mode == "real_path":
            trials[family] += n
            hits[family] += k

    families = {}
    quarantine = []
    blocks = set()
    needed: dict[int, int] = {}
    for family in sorted(modes):
        n, k = trials[family], hits[family]
        misses = n - k
        if misses not in needed:
            needed[misses] = min_trials_for_recall_bound(target_recall, alpha, misses)
        additional = max(0, needed[misses] - n)
        if not n or modes[family] != {"real_path"}:
            quarantine.append(family)
            verdict = "UNMEASURED_BLINDSPOT"
        elif k / n < target_recall:
            verdict = "RECALL_BELOW_TARGET"
        elif additional:
            verdict = "INSUFFICIENT_SAMPLE"
        else:
            verdict = "PASS_GATE"
        if verdict != "PASS_GATE":
            blocks.add(verdict)
        families[family] = {
            "measurement_modes": sorted(modes[family]), "planted": n, "caught": k,
            "point_recall": k / n if n else None,
            "lower_bound": clopper_pearson_lower_bound(k, n, alpha) if n else None,
            "additional_trials_needed": additional, "verdict": verdict,
        }
    if not families:
        blocks.add("UNMEASURED_BLINDSPOT")
    rate = stops / controls if controls else None
    if rate is not None and rate > limit:
        blocks.add("FALSE_STOP_BREACH")
    priority = ("UNMEASURED_BLINDSPOT", "RECALL_BELOW_TARGET", "FALSE_STOP_BREACH", "INSUFFICIENT_SAMPLE")
    codes = [code for code in priority if code in blocks]
    top = min(rules, key=lambda rule: (-rules[rule], rule), default=None)
    return PlantedFaultGateReport(
        codes[0] if codes else "PASS_GATE", codes, target_recall, alpha, limit, families, quarantine,
        controls, stops, rate, dict(sorted(rules.items())), top, rules[top] / stops if top else None,
        (stops - rules[top]) / controls if top else rate,
    )


def build_demo_planted_fault_records() -> list[dict[str, Any]]:
    """Synthetic parcel checks with one underpowered family and two blind spots."""
    return [
        {"family": "wrong_zone", "measurement_mode": "real_path", "planted": 9, "caught": 9},
        {"family": "duplicate_label", "measurement_mode": "real_path", "planted": 59, "caught": 59},
        {"family": "missed_scan", "measurement_mode": "stand_in", "planted": 60, "caught": 60},
        {"family": "late_transfer", "measurement_mode": "unmeasured"},
        *[{"planted": False, "caught": False} for _ in range(95)],
        *[{"planted": False, "caught": True, "stop_rule": "weight_rounding"} for _ in range(4)],
        {"planted": False, "caught": True, "stop_rule": "label_spacing"},
    ]
