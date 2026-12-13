"""Sequential holdout alpha-spending, Thresholdout noise masking, and cohort wear ledger.

Repeated evaluation of candidate rules against a sealed holdout cohort silently inflates
family-wise false-discovery rates and invites micro-overfitting to holdout noise. Even
worse, testing rules individually on a sealed cohort while releasing their unverified
composite combination misses cross-rule interactions.

``AdaptiveHoldoutWearTracker`` enforces:
1. Pre-registered sequential alpha-spending schedules (O'Brien-Fleming, Pocock,
   Holm-Sidak, and Exponential Decay) whose cumulative alpha spend never exceeds
   ``total_alpha``.
2. Dwork-style Thresholdout noise masking: if ``|holdout_mean - dev_mean|`` is within
   ``thresholdout_tolerance``, the reported delta echoes ``dev_mean_delta`` with
   ``thresholdout_masked=True`` so holdout noise cannot be chased; larger gaps reveal
   ``holdout_mean_delta`` and record an overfit breach.
3. Deterministic group-level bootstrap confidence intervals calibrated to each read's
   ``allocated_alpha`` and seeded from ``(cohort_id, read_index, prereg_sha256)``.
4. Cohort retirement blocking (``WORN_OUT_ROTATE_COHORT``) and composite release-bundle
   interaction auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import math
import random
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence


_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _positive_int(value: Any, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
    return int(value)


def _non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _normalize_sha256(value: Any, name: str = "prereg_sha256") -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a 64-hex SHA-256 string, got {value!r}")
    cleaned = value.strip()
    if not _SHA256_HEX_RE.match(cleaned):
        raise ValueError(
            f"{name} must be a valid 64-character hexadecimal SHA-256 digest, got {value!r}"
        )
    return cleaned.lower()


def _normalize_rule_bundle(
    rule_ids: Sequence[str],
    *,
    name: str = "rule_ids",
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if isinstance(rule_ids, (str, bytes)) or not isinstance(rule_ids, Sequence):
        raise ValueError(f"{name} must be a sequence of non-empty strings, got {rule_ids!r}")
    cleaned: list[str] = []
    for idx, item in enumerate(rule_ids):
        cleaned.append(_non_empty_str(item, f"{name}[{idx}]"))
    canonical = tuple(sorted(set(cleaned)))
    if not allow_empty and not canonical:
        raise ValueError(f"{name} must not be empty")
    return canonical


def _normalize_group_deltas(
    raw: Mapping[str, float],
    name: str,
) -> Mapping[str, float]:
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"{name} must be a non-empty mapping of group_id to finite delta")
    normalized: dict[str, float] = {}
    for raw_key, raw_val in raw.items():
        key = _non_empty_str(raw_key, f"{name} key")
        if key in normalized:
            raise ValueError(f"{name} contains duplicate group_id after stripping: {key!r}")
        normalized[key] = _finite(raw_val, f"{name}[{key!r}]")
    return MappingProxyType(normalized)


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    clamped = min(1.0, max(0.0, q))
    pos = clamped * (len(sorted_values) - 1)
    lo = int(pos)
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _inverse_erfc(target: float) -> float:
    """Solve ``math.erfc(y) == target`` for ``y > 0`` using pure-stdlib bisection."""
    if not (0.0 < target < 1.0):
        raise ValueError(f"target must be in (0, 1), got {target!r}")
    lo = 0.0
    hi = 1.0
    while math.erfc(hi) > target:
        hi *= 2.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _obrien_fleming_cumulative(total_alpha: float, info_fraction: float) -> float:
    """Lan-DeMets O'Brien-Fleming cumulative alpha spent at information fraction ``t``."""
    if info_fraction <= 0.0:
        return 0.0
    if info_fraction >= 1.0:
        return total_alpha
    # erfc(z_{1 - alpha/2} / sqrt(2 * t)), where y = z_{1 - alpha/2} / sqrt(2) solves erfc(y) = alpha.
    y_crit = _inverse_erfc(total_alpha)
    return min(total_alpha, math.erfc(y_crit / math.sqrt(info_fraction)))


class AlphaSpendingSchedule(str, Enum):
    """Sequential alpha-spending schedule governing per-read significance budgets."""

    OBRIEN_FLEMING = "obrien_fleming"
    POCOCK = "pocock"
    HOLM_SIDAK = "holm_sidak"
    EXPONENTIAL_DECAY = "exponential_decay"


class CohortHealthStatus(str, Enum):
    """Lifecycle status of a sealed holdout evaluation cohort."""

    HEALTHY = "healthy"
    NEAR_BUDGET_WARNING = "near_budget_warning"
    WORN_OUT_ROTATE_COHORT = "worn_out_rotate_cohort"


@dataclass(frozen=True)
class HoldoutReadRequest:
    """Immutable specification of a single pre-registered sealed holdout evaluation read."""

    read_id: str
    rule_ids: tuple[str, ...]
    prereg_sha256: str
    dev_group_deltas: Mapping[str, float]
    holdout_group_deltas: Mapping[str, float]
    min_expected_lift: float = 0.0

    def __post_init__(self) -> None:
        rid = _non_empty_str(self.read_id, "read_id")
        canonical_rules = _normalize_rule_bundle(self.rule_ids, name="rule_ids", allow_empty=False)
        digest = _normalize_sha256(self.prereg_sha256, "prereg_sha256")
        dev_map = _normalize_group_deltas(self.dev_group_deltas, "dev_group_deltas")
        holdout_map = _normalize_group_deltas(self.holdout_group_deltas, "holdout_group_deltas")
        lift = _finite(self.min_expected_lift, "min_expected_lift")

        overlap = sorted(set(dev_map.keys()) & set(holdout_map.keys()))
        if overlap:
            raise ValueError(
                f"dev_group_deltas and holdout_group_deltas must be disjoint; "
                f"overlapping group_ids={overlap}"
            )

        object.__setattr__(self, "read_id", rid)
        object.__setattr__(self, "rule_ids", canonical_rules)
        object.__setattr__(self, "prereg_sha256", digest)
        object.__setattr__(self, "dev_group_deltas", dev_map)
        object.__setattr__(self, "holdout_group_deltas", holdout_map)
        object.__setattr__(self, "min_expected_lift", lift)


@dataclass(frozen=True)
class HoldoutReadReceipt:
    """Immutable audit receipt returned for each recorded sealed holdout read."""

    read_index: int
    read_id: str
    rule_ids: tuple[str, ...]
    prereg_sha256: str
    allocated_alpha: float
    cumulative_alpha_spent: float
    unadjusted_fwer_if_naive_005: float
    dev_mean_delta: float
    reported_mean_delta: float
    thresholdout_masked: bool
    overfit_gap_detected: bool
    adjusted_ci_lower: float
    adjusted_ci_upper: float
    passed_bar: bool
    cohort_status_after: CohortHealthStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "read_index": self.read_index,
            "read_id": self.read_id,
            "rule_ids": list(self.rule_ids),
            "prereg_sha256": self.prereg_sha256,
            "allocated_alpha": self.allocated_alpha,
            "cumulative_alpha_spent": self.cumulative_alpha_spent,
            "unadjusted_fwer_if_naive_005": self.unadjusted_fwer_if_naive_005,
            "dev_mean_delta": self.dev_mean_delta,
            "reported_mean_delta": self.reported_mean_delta,
            "thresholdout_masked": self.thresholdout_masked,
            "overfit_gap_detected": self.overfit_gap_detected,
            "adjusted_ci_lower": self.adjusted_ci_lower,
            "adjusted_ci_upper": self.adjusted_ci_upper,
            "passed_bar": self.passed_bar,
            "cohort_status_after": self.cohort_status_after.value,
        }


@dataclass(frozen=True)
class CohortWearReport:
    """Comprehensive wear, alpha-spending, and composite-bundle audit for a holdout cohort."""

    cohort_id: str
    reads_used: int
    max_reads: int
    total_alpha_budget: float
    cumulative_alpha_spent: float
    remaining_alpha: float
    naive_unadjusted_fwer: float
    overfit_breach_count: int
    tested_solo_rules: tuple[str, ...]
    tested_bundles: tuple[tuple[str, ...], ...]
    candidate_release_bundle_tested_jointly: bool
    untested_interaction_warning: str | None
    status: CohortHealthStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "reads_used": self.reads_used,
            "max_reads": self.max_reads,
            "total_alpha_budget": self.total_alpha_budget,
            "cumulative_alpha_spent": self.cumulative_alpha_spent,
            "remaining_alpha": self.remaining_alpha,
            "naive_unadjusted_fwer": self.naive_unadjusted_fwer,
            "overfit_breach_count": self.overfit_breach_count,
            "tested_solo_rules": list(self.tested_solo_rules),
            "tested_bundles": [list(bundle) for bundle in self.tested_bundles],
            "candidate_release_bundle_tested_jointly": self.candidate_release_bundle_tested_jointly,
            "untested_interaction_warning": self.untested_interaction_warning,
            "status": self.status.value,
        }


class AdaptiveHoldoutWearTracker:
    """Sequential holdout alpha-spending ledger with Thresholdout noise masking."""

    def __init__(
        self,
        cohort_id: str,
        *,
        total_alpha: float = 0.05,
        max_reads: int = 5,
        schedule: AlphaSpendingSchedule = AlphaSpendingSchedule.HOLM_SIDAK,
        thresholdout_tolerance: float = 0.015,
        bootstrap_resamples: int = 2000,
    ) -> None:
        self.cohort_id = _non_empty_str(cohort_id, "cohort_id")
        alpha = _finite(total_alpha, "total_alpha")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"total_alpha must be in (0, 1), got {total_alpha!r}")
        self.total_alpha = alpha
        self.max_reads = _positive_int(max_reads, "max_reads", minimum=1)

        if isinstance(schedule, AlphaSpendingSchedule):
            self.schedule = schedule
        elif isinstance(schedule, str):
            try:
                self.schedule = AlphaSpendingSchedule(schedule)
            except ValueError as exc:
                raise ValueError(f"Unsupported schedule: {schedule!r}") from exc
        else:
            raise ValueError(f"Unsupported schedule type: {type(schedule).__name__}")

        tol = _finite(thresholdout_tolerance, "thresholdout_tolerance")
        if tol < 0.0:
            raise ValueError(
                f"thresholdout_tolerance must be >= 0, got {thresholdout_tolerance!r}"
            )
        self.thresholdout_tolerance = tol
        self.bootstrap_resamples = _positive_int(
            bootstrap_resamples, "bootstrap_resamples", minimum=50
        )

        self._receipts: list[HoldoutReadReceipt] = []
        self._seen_read_ids: set[str] = set()
        self._seen_preregs: set[str] = set()
        self._cumulative_alpha_spent: float = 0.0
        self._overfit_breach_count: int = 0

    @property
    def receipts(self) -> tuple[HoldoutReadReceipt, ...]:
        return tuple(self._receipts)

    @property
    def reads_used(self) -> int:
        return len(self._receipts)

    @property
    def cumulative_alpha_spent(self) -> float:
        return self._cumulative_alpha_spent

    @property
    def remaining_alpha(self) -> float:
        return max(0.0, self.total_alpha - self._cumulative_alpha_spent)

    @property
    def status(self) -> CohortHealthStatus:
        return self._compute_status(len(self._receipts), self._cumulative_alpha_spent)

    def _compute_status(self, reads_used: int, cumulative_alpha: float) -> CohortHealthStatus:
        if reads_used >= self.max_reads or cumulative_alpha >= self.total_alpha - 1e-12:
            return CohortHealthStatus.WORN_OUT_ROTATE_COHORT
        read_frac = reads_used / self.max_reads
        alpha_frac = cumulative_alpha / self.total_alpha
        if read_frac >= 0.75 - 1e-12 or alpha_frac >= 0.75 - 1e-12:
            return CohortHealthStatus.NEAR_BUDGET_WARNING
        return CohortHealthStatus.HEALTHY

    def allocated_alpha_for_read(self, read_index: int) -> float:
        """Return the alpha budget allocated to 1-based ``read_index``.

        Guarantees ``sum(allocated_alpha_for_read(r) for r in range(1, max_reads + 1))
        <= total_alpha + 1e-12`` across all spending schedules.
        """
        idx = _positive_int(read_index, "read_index", minimum=1)
        if self.schedule != AlphaSpendingSchedule.EXPONENTIAL_DECAY and idx > self.max_reads:
            raise ValueError(
                f"read_index={idx} exceeds max_reads={self.max_reads} for schedule "
                f"{self.schedule.value!r}"
            )

        if self.schedule == AlphaSpendingSchedule.EXPONENTIAL_DECAY:
            return self.total_alpha * (0.5 ** idx)

        if self.schedule == AlphaSpendingSchedule.POCOCK:
            # Equal nominal alpha per planned read; guarantees both sum == total_alpha
            # and Sidak union 1 - (1 - alpha / max_reads) ** max_reads <= total_alpha.
            return self.total_alpha / self.max_reads

        if self.schedule == AlphaSpendingSchedule.HOLM_SIDAK:
            # Incremental Sidak alpha spending:
            # cumulative spend after read r is 1 - (1 - total_alpha) ** (r / max_reads),
            # so read 1 equals 1 - (1 - total_alpha) ** (1 / max_reads) and total sum == total_alpha.
            prev_cum = 1.0 - (1.0 - self.total_alpha) ** ((idx - 1) / self.max_reads)
            curr_cum = 1.0 - (1.0 - self.total_alpha) ** (idx / self.max_reads)
            return max(0.0, curr_cum - prev_cum)

        if self.schedule == AlphaSpendingSchedule.OBRIEN_FLEMING:
            prev_cum = _obrien_fleming_cumulative(self.total_alpha, (idx - 1) / self.max_reads)
            curr_cum = _obrien_fleming_cumulative(self.total_alpha, idx / self.max_reads)
            return max(0.0, curr_cum - prev_cum)

        raise ValueError(f"Unsupported schedule: {self.schedule!r}")

    def _deterministic_bootstrap_ci(
        self,
        holdout_values: Sequence[float],
        *,
        read_index: int,
        prereg_sha256: str,
        allocated_alpha: float,
    ) -> tuple[float, float]:
        n_groups = len(holdout_values)
        if n_groups == 1:
            val = float(holdout_values[0])
            return (val, val)

        seed_payload = f"{self.cohort_id}:{read_index}:{prereg_sha256}".encode("utf-8")
        seed_int = int.from_bytes(hashlib.sha256(seed_payload).digest()[:8], "big")
        rng = random.Random(seed_int)

        boot_means: list[float] = []
        inv_n = 1.0 / n_groups
        for _ in range(self.bootstrap_resamples):
            total = 0.0
            for _ in range(n_groups):
                total += holdout_values[rng.randrange(n_groups)]
            boot_means.append(total * inv_n)

        boot_means.sort()
        half_alpha = min(0.5, max(0.0, allocated_alpha * 0.5))
        return (
            _percentile(boot_means, half_alpha),
            _percentile(boot_means, 1.0 - half_alpha),
        )

    def record_read(self, request: HoldoutReadRequest) -> HoldoutReadReceipt:
        """Record a pre-registered read against the sealed cohort and emit an audit receipt."""
        if self.status == CohortHealthStatus.WORN_OUT_ROTATE_COHORT:
            raise RuntimeError(
                f"Cohort {self.cohort_id!r} is WORN_OUT_ROTATE_COHORT "
                f"(reads_used={len(self._receipts)}/{self.max_reads}, "
                f"cumulative_alpha_spent={self._cumulative_alpha_spent:.6g}/{self.total_alpha:.6g}); "
                "rotate to a fresh sealed cohort before running additional reads"
            )
        if not isinstance(request, HoldoutReadRequest):
            raise TypeError(
                f"request must be a HoldoutReadRequest, got {type(request).__name__}"
            )
        if request.read_id in self._seen_read_ids:
            raise ValueError(
                f"Duplicate read_id {request.read_id!r} refused on cohort {self.cohort_id!r}"
            )
        if request.prereg_sha256 in self._seen_preregs:
            raise ValueError(
                f"Duplicate prereg_sha256 {request.prereg_sha256!r} refused on cohort {self.cohort_id!r}"
            )

        overlap = sorted(set(request.dev_group_deltas.keys()) & set(request.holdout_group_deltas.keys()))
        if overlap:
            raise ValueError(
                f"Group overlap detected between dev and holdout partitions: {overlap}"
            )

        read_index = len(self._receipts) + 1
        allocated_alpha = self.allocated_alpha_for_read(read_index)
        cumulative_alpha = self._cumulative_alpha_spent + allocated_alpha
        naive_fwer = 1.0 - (0.95 ** read_index)

        dev_keys = sorted(request.dev_group_deltas.keys())
        holdout_keys = sorted(request.holdout_group_deltas.keys())
        dev_vals = [float(request.dev_group_deltas[k]) for k in dev_keys]
        holdout_vals = [float(request.holdout_group_deltas[k]) for k in holdout_keys]

        dev_mean = sum(dev_vals) / len(dev_vals)
        holdout_mean = sum(holdout_vals) / len(holdout_vals)

        if abs(holdout_mean - dev_mean) <= self.thresholdout_tolerance:
            reported_mean = dev_mean
            thresholdout_masked = True
            overfit_gap_detected = False
        else:
            reported_mean = holdout_mean
            thresholdout_masked = False
            overfit_gap_detected = True

        ci_lower, ci_upper = self._deterministic_bootstrap_ci(
            holdout_vals,
            read_index=read_index,
            prereg_sha256=request.prereg_sha256,
            allocated_alpha=allocated_alpha,
        )

        better_groups = sum(1 for v in holdout_vals if v > 1e-12)
        worse_groups = sum(1 for v in holdout_vals if v < -1e-12)
        passed_bar = (ci_lower > request.min_expected_lift) and (worse_groups < better_groups)

        status_after = self._compute_status(read_index, cumulative_alpha)

        receipt = HoldoutReadReceipt(
            read_index=read_index,
            read_id=request.read_id,
            rule_ids=request.rule_ids,
            prereg_sha256=request.prereg_sha256,
            allocated_alpha=allocated_alpha,
            cumulative_alpha_spent=cumulative_alpha,
            unadjusted_fwer_if_naive_005=naive_fwer,
            dev_mean_delta=dev_mean,
            reported_mean_delta=reported_mean,
            thresholdout_masked=thresholdout_masked,
            overfit_gap_detected=overfit_gap_detected,
            adjusted_ci_lower=ci_lower,
            adjusted_ci_upper=ci_upper,
            passed_bar=passed_bar,
            cohort_status_after=status_after,
        )

        self._receipts.append(receipt)
        self._seen_read_ids.add(request.read_id)
        self._seen_preregs.add(request.prereg_sha256)
        self._cumulative_alpha_spent = cumulative_alpha
        if overfit_gap_detected:
            self._overfit_breach_count += 1

        return receipt

    def audit(
        self,
        *,
        candidate_release_bundle: Sequence[str] = (),
    ) -> CohortWearReport:
        """Audit cohort wear, alpha expenditure, and composite bundle coverage."""
        canonical_bundle = _normalize_rule_bundle(
            candidate_release_bundle,
            name="candidate_release_bundle",
            allow_empty=True,
        )

        solo_rules: set[str] = set()
        bundles: set[tuple[str, ...]] = set()
        for receipt in self._receipts:
            if len(receipt.rule_ids) == 1:
                solo_rules.add(receipt.rule_ids[0])
            elif len(receipt.rule_ids) >= 2:
                bundles.add(receipt.rule_ids)

        tested_solo = tuple(sorted(solo_rules))
        tested_bundles = tuple(sorted(bundles))

        if not canonical_bundle:
            jointly_tested = False
            warning: str | None = None
        elif len(canonical_bundle) == 1:
            jointly_tested = canonical_bundle[0] in solo_rules
            warning = None
        else:
            jointly_tested = canonical_bundle in bundles
            if jointly_tested:
                warning = None
            else:
                solo_tested_members = [r for r in canonical_bundle if r in solo_rules]
                if solo_tested_members:
                    warning = (
                        f"Composite release bundle {list(canonical_bundle)} has never been "
                        f"evaluated jointly on sealed cohort {self.cohort_id!r} "
                        f"(solo reads exist for {solo_tested_members}, leaving cross-rule "
                        "interactions unverified)"
                    )
                else:
                    warning = (
                        f"Composite release bundle {list(canonical_bundle)} has never been "
                        f"evaluated jointly on sealed cohort {self.cohort_id!r}"
                    )

        reads_used = len(self._receipts)
        naive_fwer = 1.0 - (0.95 ** reads_used)

        return CohortWearReport(
            cohort_id=self.cohort_id,
            reads_used=reads_used,
            max_reads=self.max_reads,
            total_alpha_budget=self.total_alpha,
            cumulative_alpha_spent=self._cumulative_alpha_spent,
            remaining_alpha=self.remaining_alpha,
            naive_unadjusted_fwer=naive_fwer,
            overfit_breach_count=self._overfit_breach_count,
            tested_solo_rules=tested_solo,
            tested_bundles=tested_bundles,
            candidate_release_bundle_tested_jointly=jointly_tested,
            untested_interaction_warning=warning,
            status=self.status,
        )


def audit_cohort_wear(
    tracker: AdaptiveHoldoutWearTracker,
    *,
    candidate_release_bundle: Sequence[str] = (),
) -> CohortWearReport:
    """Convenience entry point to audit an ``AdaptiveHoldoutWearTracker``."""
    if not isinstance(tracker, AdaptiveHoldoutWearTracker):
        raise TypeError(
            f"tracker must be an AdaptiveHoldoutWearTracker, got {type(tracker).__name__}"
        )
    return tracker.audit(candidate_release_bundle=candidate_release_bundle)
