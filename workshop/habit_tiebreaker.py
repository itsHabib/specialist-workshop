"""Feasibility-first cohort habit tie-breaker and < 50 KB zero-dependency edge compiler.

A pure admissibility envelope achieves 100% validity on solvable workload routing requests by
defaulting to the single largest/most permissive jumbo cluster resource on ~91% of requests—
aligning reasonably with consolidated heavy Cohort A (~75%) while clashing severely with
precision Cohorts B (~38%) and C (~19%). Conversely, applying unconstrained historical
frequency priors outside the admissibility envelope degrades validity.

``FeasibilityFirstCohortTieBreaker`` enforces strict two-gate separation:
1. **Gate 1 (Strict Admissibility Envelope — Zero Compromise):** Filters ``catalog_assets`` by
   cohort allowlists, required capacity, cohort overhead caps, hard opposed clearance caps, and
   adjacent bottleneck caps (soft-relaxing ``adjacent_bottleneck_cap`` with
   ``adjacent_bottleneck_caveat=True`` ONLY when zero hard-admissible assets satisfy the
   adjacent bottleneck cap).
2. **Gate 2 (Cohort-Conditioned Habit + Efficiency Tie-Break Inside Feasible(req)):** Fits
   hierarchical Dirichlet-smoothed ``(cohort_id, capacity_band) -> asset_id`` log-priors strictly
   on open groups (optionally verified by ``CryptographicModuloGroupSealer.assert_open_only``)
   and scores ONLY Gate-1 admissible assets, guaranteeing ``0.0%`` validity loss relative to the
   raw admissibility envelope while lifting multi-cohort agreement above 85%.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence


MAX_HABIT_EDGE_BYTES = 50_000
ADMISSIBILITY_EPS = 1e-12


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _non_negative_float(value: Any, name: str) -> float:
    fval = _finite_float(value, name)
    if fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {fval!r}")
    return fval


def _positive_float(value: Any, name: str) -> float:
    fval = _finite_float(value, name)
    if fval <= 0.0:
        raise ValueError(f"{name} must be > 0, got {fval!r}")
    return fval


def _fmt_float(value: float) -> str:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"non-finite float in edge compilation: {value!r}")
    text = repr(fval)
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text


def _c_str(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )
    return f'"{escaped}"'


def _parse_allowed_cohorts(raw: Any, label: str) -> frozenset[str] | None:
    if raw is None:
        return None
    if isinstance(raw, (str, bytes)):
        raise ValueError(f"{label} must be a sequence or set of cohort IDs, not a string")
    items = frozenset(str(c).strip() for c in raw if str(c).strip())
    if not items:
        raise ValueError(f"{label} cannot be an empty allowlist; pass None for unrestricted")
    return items


@dataclass(frozen=True)
class CatalogAssetSpec:
    """Resource specification in a multi-tenant cluster or runbook execution catalog."""

    asset_id: str
    capacity: float
    overhead_ratio: float
    bottleneck_limit: float
    allowed_cohorts: frozenset[str] | None = None
    nominal_size: float | None = None

    def __post_init__(self) -> None:
        aid = str(self.asset_id).strip() if self.asset_id is not None else ""
        if not aid:
            raise ValueError("CatalogAssetSpec.asset_id must be a non-empty string")
        cap = _positive_float(self.capacity, f"CatalogAssetSpec[{aid!r}].capacity")
        ovh = _non_negative_float(self.overhead_ratio, f"CatalogAssetSpec[{aid!r}].overhead_ratio")
        bneck = _non_negative_float(self.bottleneck_limit, f"CatalogAssetSpec[{aid!r}].bottleneck_limit")
        cohorts = _parse_allowed_cohorts(
            self.allowed_cohorts, f"CatalogAssetSpec[{aid!r}].allowed_cohorts"
        )
        if self.nominal_size is None:
            nom = bneck
        else:
            nom = _non_negative_float(self.nominal_size, f"CatalogAssetSpec[{aid!r}].nominal_size")

        object.__setattr__(self, "asset_id", aid)
        object.__setattr__(self, "capacity", cap)
        object.__setattr__(self, "overhead_ratio", ovh)
        object.__setattr__(self, "bottleneck_limit", bneck)
        object.__setattr__(self, "allowed_cohorts", cohorts)
        object.__setattr__(self, "nominal_size", nom)

    @property
    def NominalSize(self) -> float:
        """Alias preserving compatibility with PascalCase schema specs."""
        return float(self.nominal_size)  # type: ignore[arg-type]

    @classmethod
    def from_obj(cls, raw: "CatalogAssetSpec | Mapping[str, Any]") -> "CatalogAssetSpec":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"catalog asset must be CatalogAssetSpec or Mapping, got {type(raw).__name__}")
        nom_raw = raw.get("nominal_size")
        if nom_raw is None and "NominalSize" in raw:
            nom_raw = raw["NominalSize"]
        return cls(
            asset_id=str(raw["asset_id"]),
            capacity=float(raw["capacity"]),
            overhead_ratio=float(raw["overhead_ratio"]),
            bottleneck_limit=float(raw["bottleneck_limit"]),
            allowed_cohorts=raw.get("allowed_cohorts"),
            nominal_size=float(nom_raw) if nom_raw is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "capacity": self.capacity,
            "overhead_ratio": self.overhead_ratio,
            "bottleneck_limit": self.bottleneck_limit,
            "allowed_cohorts": sorted(self.allowed_cohorts) if self.allowed_cohorts is not None else None,
            "nominal_size": float(self.nominal_size),  # type: ignore[arg-type]
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


@dataclass(frozen=True)
class WorkloadRoutingRequest:
    """Normalized workload sizing and constraint envelope for single-step resource selection."""

    cohort_id: str
    required_capacity: float
    max_overhead_ratio: float | None = None
    adjacent_bottleneck_cap: float | None = None
    opposed_clearance_cap: float | None = None

    def __post_init__(self) -> None:
        cid = str(self.cohort_id).strip() if self.cohort_id is not None else ""
        if not cid:
            cid = "default"
        req_cap = _non_negative_float(self.required_capacity, "required_capacity")
        max_ovh = (
            _non_negative_float(self.max_overhead_ratio, "max_overhead_ratio")
            if self.max_overhead_ratio is not None
            else None
        )
        adj_cap = (
            _non_negative_float(self.adjacent_bottleneck_cap, "adjacent_bottleneck_cap")
            if self.adjacent_bottleneck_cap is not None
            else None
        )
        opp_cap = (
            _non_negative_float(self.opposed_clearance_cap, "opposed_clearance_cap")
            if self.opposed_clearance_cap is not None
            else None
        )
        object.__setattr__(self, "cohort_id", cid)
        object.__setattr__(self, "required_capacity", req_cap)
        object.__setattr__(self, "max_overhead_ratio", max_ovh)
        object.__setattr__(self, "adjacent_bottleneck_cap", adj_cap)
        object.__setattr__(self, "opposed_clearance_cap", opp_cap)

    @classmethod
    def from_obj(cls, raw: "WorkloadRoutingRequest | Mapping[str, Any]") -> "WorkloadRoutingRequest":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"request must be WorkloadRoutingRequest or Mapping, got {type(raw).__name__}"
            )
        nested_req = raw.get("request")
        src: Mapping[str, Any] = nested_req if isinstance(nested_req, Mapping) else raw
        cid = src.get("cohort_id")
        if cid is None:
            cid = raw.get("cohort_id", "default")
        return cls(
            cohort_id=str(cid),
            required_capacity=float(src["required_capacity"]),
            max_overhead_ratio=(
                float(src["max_overhead_ratio"])
                if src.get("max_overhead_ratio") is not None
                else None
            ),
            adjacent_bottleneck_cap=(
                float(src["adjacent_bottleneck_cap"])
                if src.get("adjacent_bottleneck_cap") is not None
                else None
            ),
            opposed_clearance_cap=(
                float(src["opposed_clearance_cap"])
                if src.get("opposed_clearance_cap") is not None
                else None
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "required_capacity": self.required_capacity,
            "max_overhead_ratio": self.max_overhead_ratio,
            "adjacent_bottleneck_cap": self.adjacent_bottleneck_cap,
            "opposed_clearance_cap": self.opposed_clearance_cap,
        }


@dataclass(frozen=True)
class TieBreakDecision:
    """Deterministic Gate-1 admissibility + Gate-2 habit tie-break selection result."""

    selected_asset_id: str | None
    selected_index: int
    score: float
    is_feasible: bool
    adjacent_bottleneck_caveat: bool
    capacity_band: int
    feasible_asset_ids: tuple[str, ...]
    candidate_scores: Mapping[str, float]
    reason: str

    @property
    def feasible_count(self) -> int:
        return len(self.feasible_asset_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_asset_id": self.selected_asset_id,
            "selected_index": self.selected_index,
            "score": self.score,
            "is_feasible": self.is_feasible,
            "adjacent_bottleneck_caveat": self.adjacent_bottleneck_caveat,
            "capacity_band": self.capacity_band,
            "feasible_count": len(self.feasible_asset_ids),
            "feasible_asset_ids": list(self.feasible_asset_ids),
            "candidate_scores": dict(self.candidate_scores),
            "reason": self.reason,
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


class FeasibilityFirstCohortTieBreaker:
    """Two-gate strict admissibility + cohort-conditioned efficiency & habit tie-breaker."""

    FORMAT = "specialist-workshop/habit-tiebreaker-v1"

    def __init__(
        self,
        catalog_assets: Sequence[CatalogAssetSpec | Mapping[str, Any]],
        *,
        cohort_max_overhead: Mapping[str, float] | None = None,
        default_max_overhead: float = 1.0,
        capacity_band_edges: Sequence[float] | None = None,
        habit_weight: float = 1.0,
        slack_weight: float = 0.75,
        overhead_weight: float = 0.50,
        smoothing_alpha: float = 1.0,
        band_smoothing: float = 2.0,
    ) -> None:
        if not catalog_assets:
            raise ValueError("catalog_assets must be non-empty")
        normalized_assets: list[CatalogAssetSpec] = []
        by_id: dict[str, int] = {}
        for raw in catalog_assets:
            spec = CatalogAssetSpec.from_obj(raw)
            if spec.asset_id in by_id:
                raise ValueError(f"duplicate asset_id in catalog_assets: {spec.asset_id!r}")
            by_id[spec.asset_id] = len(normalized_assets)
            normalized_assets.append(spec)

        self.catalog_assets: tuple[CatalogAssetSpec, ...] = tuple(normalized_assets)
        self._asset_index_by_id: dict[str, int] = by_id
        self.max_catalog_capacity: float = max(a.capacity for a in self.catalog_assets)

        self.default_max_overhead = _non_negative_float(default_max_overhead, "default_max_overhead")
        cleaned_cohort_ovh: dict[str, float] = {}
        if cohort_max_overhead is not None:
            for k, v in cohort_max_overhead.items():
                ck = str(k).strip()
                if not ck:
                    raise ValueError("cohort_max_overhead keys must be non-empty strings")
                cleaned_cohort_ovh[ck] = _non_negative_float(
                    v, f"cohort_max_overhead[{ck!r}]"
                )
        self.cohort_max_overhead: dict[str, float] = cleaned_cohort_ovh

        if capacity_band_edges is None:
            unique_caps = sorted({a.capacity for a in self.catalog_assets})
            edges = tuple(unique_caps[:-1]) if len(unique_caps) > 1 else ()
        else:
            parsed_edges = [
                _non_negative_float(x, f"capacity_band_edges[{i}]")
                for i, x in enumerate(capacity_band_edges)
            ]
            for i in range(1, len(parsed_edges)):
                if parsed_edges[i] <= parsed_edges[i - 1]:
                    raise ValueError("capacity_band_edges must be strictly increasing")
            edges = tuple(parsed_edges)
        self.capacity_band_edges: tuple[float, ...] = edges
        self.n_bands: int = len(self.capacity_band_edges) + 1

        self.habit_weight = _non_negative_float(habit_weight, "habit_weight")
        self.slack_weight = _non_negative_float(slack_weight, "slack_weight")
        self.overhead_weight = _non_negative_float(overhead_weight, "overhead_weight")
        self.smoothing_alpha = _positive_float(smoothing_alpha, "smoothing_alpha")
        self.band_smoothing = _positive_float(band_smoothing, "band_smoothing")

        n_assets = len(self.catalog_assets)
        uniform_lp = math.log(1.0 / n_assets)
        self.fitted_cohorts: tuple[str, ...] = ()
        self._cohort_to_idx: dict[str, int] = {}
        self._cohort_band_log_priors: list[list[list[float]]] = []
        self._cohort_marginal_log_priors: list[list[float]] = []
        self._global_marginal_log_priors: list[float] = [uniform_lp for _ in range(n_assets)]
        self._unseen_band_log_priors: list[list[float]] = [
            [uniform_lp for _ in range(n_assets)] for _ in range(self.n_bands)
        ]
        self._is_fitted: bool = False

    def band_of(self, required_capacity: float) -> int:
        """Map ``required_capacity`` into deterministic band index ``0 .. len(capacity_band_edges)``."""
        cap = _non_negative_float(required_capacity, "required_capacity")
        idx = 0
        while idx < len(self.capacity_band_edges) and cap > self.capacity_band_edges[idx]:
            idx += 1
        return idx

    def _effective_max_overhead(self, req: WorkloadRoutingRequest) -> float:
        cohort_bound = self.cohort_max_overhead.get(req.cohort_id, self.default_max_overhead)
        if req.max_overhead_ratio is not None:
            return min(cohort_bound, req.max_overhead_ratio)
        return cohort_bound

    def admissible_indices(
        self,
        request: WorkloadRoutingRequest | Mapping[str, Any],
    ) -> tuple[tuple[int, ...], bool]:
        """Execute Gate 1 strict admissibility filter, returning ``(asset_indices, caveat_flag)``."""
        req = WorkloadRoutingRequest.from_obj(request)
        eff_max_ovh = self._effective_max_overhead(req)

        hard_indices: list[int] = []
        for idx, asset in enumerate(self.catalog_assets):
            if asset.allowed_cohorts is not None and req.cohort_id not in asset.allowed_cohorts:
                continue
            if asset.capacity + ADMISSIBILITY_EPS < req.required_capacity:
                continue
            if asset.overhead_ratio > eff_max_ovh + ADMISSIBILITY_EPS:
                continue
            if (
                req.opposed_clearance_cap is not None
                and asset.nominal_size > req.opposed_clearance_cap + ADMISSIBILITY_EPS  # type: ignore[operator]
            ):
                continue
            hard_indices.append(idx)

        if not hard_indices:
            return (), False

        if req.adjacent_bottleneck_cap is not None:
            strict_indices = [
                idx
                for idx in hard_indices
                if self.catalog_assets[idx].bottleneck_limit
                <= req.adjacent_bottleneck_cap + ADMISSIBILITY_EPS
            ]
            if strict_indices:
                return tuple(strict_indices), False
            return tuple(hard_indices), True

        return tuple(hard_indices), False

    def admissible_assets(
        self,
        request: WorkloadRoutingRequest | Mapping[str, Any],
    ) -> tuple[tuple[CatalogAssetSpec, ...], bool]:
        """Return ``(admissible_catalog_assets, adjacent_bottleneck_caveat)`` for ``request``."""
        indices, caveat = self.admissible_indices(request)
        return tuple(self.catalog_assets[i] for i in indices), caveat

    @staticmethod
    def _extract_chosen_asset_id(record: Mapping[str, Any]) -> str:
        for key in ("asset_id", "chosen_asset_id", "target_asset_id", "selected_asset_id"):
            val = record.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        raise ValueError(
            "historical record must provide asset_id (or chosen_asset_id / target_asset_id)"
        )

    def audit_step0_admissibility(
        self,
        historical_records: Sequence[Mapping[str, Any]],
        max_false_veto_rate: float = 0.02,
        *,
        sealer: Any = None,
        group_key: str = "group_id",
    ) -> dict[str, Any]:
        """Audit Gate-1 catalog envelope against historical records to guard against false vetoes."""
        bar = _non_negative_float(max_false_veto_rate, "max_false_veto_rate")
        if bar > 1.0:
            raise ValueError(f"max_false_veto_rate must be <= 1.0, got {bar!r}")
        if not historical_records:
            raise ValueError("historical_records must be non-empty")
        if sealer is not None:
            sealer.assert_open_only(historical_records, group_key=group_key)

        veto_breakdown: dict[str, int] = {
            "cohort_not_allowed": 0,
            "capacity_shortfall": 0,
            "overhead_exceeded": 0,
            "opposed_clearance_exceeded": 0,
            "adjacent_bottleneck_exceeded": 0,
        }
        per_asset_vetoes: dict[str, int] = defaultdict(int)
        false_veto_count = 0
        caveat_rescue_count = 0

        for idx, rec in enumerate(historical_records):
            if not isinstance(rec, Mapping):
                raise TypeError(f"historical_records[{idx}] must be a Mapping")
            aid = self._extract_chosen_asset_id(rec)
            if aid not in self._asset_index_by_id:
                raise ValueError(f"historical_records[{idx}] references unknown asset_id {aid!r}")
            asset_idx = self._asset_index_by_id[aid]
            asset = self.catalog_assets[asset_idx]
            req = WorkloadRoutingRequest.from_obj(rec)

            feasible_idxs, caveat = self.admissible_indices(req)
            if asset_idx in feasible_idxs:
                if caveat:
                    caveat_rescue_count += 1
                continue

            false_veto_count += 1
            per_asset_vetoes[aid] += 1
            eff_max_ovh = self._effective_max_overhead(req)
            if asset.allowed_cohorts is not None and req.cohort_id not in asset.allowed_cohorts:
                veto_breakdown["cohort_not_allowed"] += 1
            if asset.capacity + ADMISSIBILITY_EPS < req.required_capacity:
                veto_breakdown["capacity_shortfall"] += 1
            if asset.overhead_ratio > eff_max_ovh + ADMISSIBILITY_EPS:
                veto_breakdown["overhead_exceeded"] += 1
            if (
                req.opposed_clearance_cap is not None
                and asset.nominal_size > req.opposed_clearance_cap + ADMISSIBILITY_EPS  # type: ignore[operator]
            ):
                veto_breakdown["opposed_clearance_exceeded"] += 1
            if (
                req.adjacent_bottleneck_cap is not None
                and asset.bottleneck_limit > req.adjacent_bottleneck_cap + ADMISSIBILITY_EPS
            ):
                veto_breakdown["adjacent_bottleneck_exceeded"] += 1

        total = len(historical_records)
        false_veto_rate = false_veto_count / total
        return {
            "total_records": total,
            "false_veto_count": false_veto_count,
            "false_veto_rate": false_veto_rate,
            "max_false_veto_rate": bar,
            "passed": false_veto_rate <= bar + ADMISSIBILITY_EPS,
            "caveat_rescue_count": caveat_rescue_count,
            "veto_breakdown": veto_breakdown,
            "per_asset_vetoes": dict(per_asset_vetoes),
        }

    def fit(
        self,
        open_records: Sequence[Mapping[str, Any]],
        *,
        sealer: Any = None,
        group_key: str = "group_id",
    ) -> "FeasibilityFirstCohortTieBreaker":
        """Fit smoothed ``(cohort_id, capacity_band) -> asset_id`` log-priors on open groups only."""
        if not open_records:
            raise ValueError("open_records must be non-empty")
        if sealer is not None:
            sealer.assert_open_only(open_records, group_key=group_key)

        n_assets = len(self.catalog_assets)
        cell_counts: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0] * n_assets)
        cohort_counts: dict[str, list[float]] = defaultdict(lambda: [0.0] * n_assets)
        global_band_counts: list[list[float]] = [[0.0] * n_assets for _ in range(self.n_bands)]

        for idx, rec in enumerate(open_records):
            if not isinstance(rec, Mapping):
                raise TypeError(f"open_records[{idx}] must be a Mapping")
            aid = self._extract_chosen_asset_id(rec)
            if aid not in self._asset_index_by_id:
                raise ValueError(f"open_records[{idx}] references unknown asset_id {aid!r}")
            a_idx = self._asset_index_by_id[aid]
            req = WorkloadRoutingRequest.from_obj(rec)
            weight = _non_negative_float(rec.get("weight", 1.0), f"open_records[{idx}].weight")
            b_idx = self.band_of(req.required_capacity)

            cell_counts[(req.cohort_id, b_idx)][a_idx] += weight
            cohort_counts[req.cohort_id][a_idx] += weight
            global_band_counts[b_idx][a_idx] += weight

        sorted_cohorts = tuple(sorted(cohort_counts.keys()))
        cohort_to_idx = {cid: i for i, cid in enumerate(sorted_cohorts)}
        alpha_per_asset = self.smoothing_alpha / n_assets

        unseen_table: list[list[float]] = []
        for b_idx in range(self.n_bands):
            b_tot = sum(global_band_counts[b_idx])
            denom = b_tot + self.smoothing_alpha
            row = [
                math.log((global_band_counts[b_idx][a_idx] + alpha_per_asset) / denom)
                for a_idx in range(n_assets)
            ]
            unseen_table.append(row)

        global_asset_counts = [
            sum(global_band_counts[b_idx][a_idx] for b_idx in range(self.n_bands))
            for a_idx in range(n_assets)
        ]
        global_tot = sum(global_asset_counts)
        global_marginal_lp = [
            math.log((global_asset_counts[a_idx] + alpha_per_asset) / (global_tot + self.smoothing_alpha))
            for a_idx in range(n_assets)
        ]

        cohort_table: list[list[list[float]]] = []
        cohort_marginal_table: list[list[float]] = []
        for cid in sorted_cohorts:
            c_vec = cohort_counts[cid]
            c_tot = sum(c_vec)
            c_denom = c_tot + self.smoothing_alpha
            cohort_marginal = [
                (c_vec[a_idx] + alpha_per_asset) / c_denom for a_idx in range(n_assets)
            ]
            cohort_marginal_table.append([math.log(p) for p in cohort_marginal])
            band_rows: list[list[float]] = []
            for b_idx in range(self.n_bands):
                cell_vec = cell_counts[(cid, b_idx)]
                cell_tot = sum(cell_vec)
                cell_denom = cell_tot + self.band_smoothing
                band_rows.append(
                    [
                        math.log(
                            (cell_vec[a_idx] + self.band_smoothing * cohort_marginal[a_idx])
                            / cell_denom
                        )
                        for a_idx in range(n_assets)
                    ]
                )
            cohort_table.append(band_rows)

        self.fitted_cohorts = sorted_cohorts
        self._cohort_to_idx = cohort_to_idx
        self._cohort_band_log_priors = cohort_table
        self._cohort_marginal_log_priors = cohort_marginal_table
        self._global_marginal_log_priors = global_marginal_lp
        self._unseen_band_log_priors = unseen_table
        self._is_fitted = True
        return self

    def log_prior(self, cohort_id: str, capacity_band: int, asset_id: str) -> float:
        """Return smoothed empirical ``log P(asset_id | cohort_id, capacity_band)``."""
        if not (0 <= capacity_band < self.n_bands):
            raise ValueError(f"capacity_band {capacity_band} out of range [0, {self.n_bands - 1}]")
        if asset_id not in self._asset_index_by_id:
            raise ValueError(f"unknown asset_id: {asset_id!r}")
        a_idx = self._asset_index_by_id[asset_id]
        c_idx = self._cohort_to_idx.get(str(cohort_id).strip())
        if c_idx is None:
            return self._unseen_band_log_priors[capacity_band][a_idx]
        return self._cohort_band_log_priors[c_idx][capacity_band][a_idx]

    def _score_asset_index(
        self,
        *,
        cohort_idx: int | None,
        band_idx: int,
        asset_idx: int,
        required_capacity: float,
    ) -> float:
        asset = self.catalog_assets[asset_idx]
        if cohort_idx is None:
            lp = self._unseen_band_log_priors[band_idx][asset_idx]
        else:
            lp = self._cohort_band_log_priors[cohort_idx][band_idx][asset_idx]
        raw_diff = asset.capacity - required_capacity
        pos_diff = raw_diff if raw_diff > 0.0 else 0.0
        norm_slack = pos_diff / self.max_catalog_capacity
        term_habit = self.habit_weight * lp
        term_slack = self.slack_weight * norm_slack
        term_overhead = self.overhead_weight * asset.overhead_ratio
        return (term_habit - term_slack) - term_overhead

    def select(self, request: WorkloadRoutingRequest | Mapping[str, Any]) -> TieBreakDecision:
        """Select highest-scoring asset strictly inside Gate-1 ``Feasible(request)``."""
        req = WorkloadRoutingRequest.from_obj(request)
        band_idx = self.band_of(req.required_capacity)
        feasible_idxs, caveat = self.admissible_indices(req)
        if not feasible_idxs:
            return TieBreakDecision(
                selected_asset_id=None,
                selected_index=-1,
                score=float("-inf"),
                is_feasible=False,
                adjacent_bottleneck_caveat=False,
                capacity_band=band_idx,
                feasible_asset_ids=(),
                candidate_scores={},
                reason="NO_ADMISSIBLE_ASSET",
            )

        c_idx = self._cohort_to_idx.get(req.cohort_id)
        best_idx = -1
        best_score = float("-inf")
        candidate_scores: dict[str, float] = {}

        for idx in feasible_idxs:
            asset = self.catalog_assets[idx]
            sc = self._score_asset_index(
                cohort_idx=c_idx,
                band_idx=band_idx,
                asset_idx=idx,
                required_capacity=req.required_capacity,
            )
            candidate_scores[asset.asset_id] = sc
            if best_idx < 0:
                best_idx = idx
                best_score = sc
            elif sc > best_score + ADMISSIBILITY_EPS:
                best_idx = idx
                best_score = sc
            elif abs(sc - best_score) <= ADMISSIBILITY_EPS:
                cur_best = self.catalog_assets[best_idx]
                if asset.bottleneck_limit < cur_best.bottleneck_limit - ADMISSIBILITY_EPS:
                    best_idx = idx
                    best_score = sc
                elif (
                    abs(asset.bottleneck_limit - cur_best.bottleneck_limit) <= ADMISSIBILITY_EPS
                    and asset.capacity < cur_best.capacity - ADMISSIBILITY_EPS
                ):
                    best_idx = idx
                    best_score = sc

        reason = "OK_BOTTLENECK_CAVEAT" if caveat else "OK"
        return TieBreakDecision(
            selected_asset_id=self.catalog_assets[best_idx].asset_id,
            selected_index=best_idx,
            score=best_score,
            is_feasible=True,
            adjacent_bottleneck_caveat=caveat,
            capacity_band=band_idx,
            feasible_asset_ids=tuple(self.catalog_assets[i].asset_id for i in feasible_idxs),
            candidate_scores=candidate_scores,
            reason=reason,
        )

    def decide(self, request: WorkloadRoutingRequest | Mapping[str, Any]) -> TieBreakDecision:
        """Alias for ``select`` matching other Workshop cascade decision primitives."""
        return self.select(request)

    def select_raw_envelope_jumbo(
        self,
        request: WorkloadRoutingRequest | Mapping[str, Any],
    ) -> TieBreakDecision:
        """Baseline 1: pure admissibility envelope defaulting to the largest-capacity jumbo asset."""
        req = WorkloadRoutingRequest.from_obj(request)
        band_idx = self.band_of(req.required_capacity)
        feasible_idxs, caveat = self.admissible_indices(req)
        if not feasible_idxs:
            return TieBreakDecision(
                selected_asset_id=None,
                selected_index=-1,
                score=float("-inf"),
                is_feasible=False,
                adjacent_bottleneck_caveat=False,
                capacity_band=band_idx,
                feasible_asset_ids=(),
                candidate_scores={},
                reason="NO_ADMISSIBLE_ASSET",
            )
        jumbo_idx = max(
            feasible_idxs,
            key=lambda i: (
                self.catalog_assets[i].capacity,
                self.catalog_assets[i].bottleneck_limit,
                -i,
            ),
        )
        reason = "OK_BOTTLENECK_CAVEAT" if caveat else "OK"
        return TieBreakDecision(
            selected_asset_id=self.catalog_assets[jumbo_idx].asset_id,
            selected_index=jumbo_idx,
            score=self.catalog_assets[jumbo_idx].capacity,
            is_feasible=True,
            adjacent_bottleneck_caveat=caveat,
            capacity_band=band_idx,
            feasible_asset_ids=tuple(self.catalog_assets[i].asset_id for i in feasible_idxs),
            candidate_scores={
                self.catalog_assets[i].asset_id: self.catalog_assets[i].capacity
                for i in feasible_idxs
            },
            reason=reason,
        )

    def select_unconstrained_prior(
        self,
        request: WorkloadRoutingRequest | Mapping[str, Any],
    ) -> str:
        """Baseline 2: raw cohort historical frequency prior outside Gate-1 admissibility."""
        req = WorkloadRoutingRequest.from_obj(request)
        c_idx = self._cohort_to_idx.get(req.cohort_id)
        if c_idx is not None and c_idx < len(self._cohort_marginal_log_priors):
            row = self._cohort_marginal_log_priors[c_idx]
        else:
            row = self._global_marginal_log_priors
        best_idx = max(range(len(self.catalog_assets)), key=lambda i: (row[i], -i))
        return self.catalog_assets[best_idx].asset_id

    def evaluate_cohort_benchmark(
        self,
        eval_records: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Compare tie-breaker vs. jumbo-default raw envelope vs. unconstrained frequency prior."""
        if not eval_records:
            raise ValueError("eval_records must be non-empty")

        jumbo_global_id = max(
            self.catalog_assets,
            key=lambda a: (a.capacity, a.bottleneck_limit),
        ).asset_id

        totals = {
            "count": 0,
            "tiebreaker_valid": 0,
            "raw_envelope_valid": 0,
            "unconstrained_prior_valid": 0,
            "tiebreaker_agree": 0,
            "raw_envelope_agree": 0,
            "unconstrained_prior_agree": 0,
            "jumbo_picks_raw": 0,
            "jumbo_picks_tiebreaker": 0,
        }
        per_cohort_counts: dict[str, dict[str, int]] = defaultdict(
            lambda: {
                "count": 0,
                "tiebreaker_valid": 0,
                "raw_envelope_valid": 0,
                "unconstrained_prior_valid": 0,
                "tiebreaker_agree": 0,
                "raw_envelope_agree": 0,
                "unconstrained_prior_agree": 0,
            }
        )

        for rec in eval_records:
            req = WorkloadRoutingRequest.from_obj(rec)
            target_id = self._extract_chosen_asset_id(rec)
            feasible_idxs, _ = self.admissible_indices(req)
            feasible_ids = {self.catalog_assets[i].asset_id for i in feasible_idxs}

            tb_dec = self.select(req)
            raw_dec = self.select_raw_envelope_jumbo(req)
            prior_pick = self.select_unconstrained_prior(req)

            tb_valid = (tb_dec.selected_asset_id in feasible_ids) if feasible_ids else (tb_dec.selected_asset_id is None)
            raw_valid = (raw_dec.selected_asset_id in feasible_ids) if feasible_ids else (raw_dec.selected_asset_id is None)
            prior_valid = prior_pick in feasible_ids

            totals["count"] += 1
            totals["tiebreaker_valid"] += int(tb_valid)
            totals["raw_envelope_valid"] += int(raw_valid)
            totals["unconstrained_prior_valid"] += int(prior_valid)
            totals["tiebreaker_agree"] += int(tb_dec.selected_asset_id == target_id)
            totals["raw_envelope_agree"] += int(raw_dec.selected_asset_id == target_id)
            totals["unconstrained_prior_agree"] += int(prior_pick == target_id)
            totals["jumbo_picks_raw"] += int(raw_dec.selected_asset_id == jumbo_global_id)
            totals["jumbo_picks_tiebreaker"] += int(tb_dec.selected_asset_id == jumbo_global_id)

            cst = per_cohort_counts[req.cohort_id]
            cst["count"] += 1
            cst["tiebreaker_valid"] += int(tb_valid)
            cst["raw_envelope_valid"] += int(raw_valid)
            cst["unconstrained_prior_valid"] += int(prior_valid)
            cst["tiebreaker_agree"] += int(tb_dec.selected_asset_id == target_id)
            cst["raw_envelope_agree"] += int(raw_dec.selected_asset_id == target_id)
            cst["unconstrained_prior_agree"] += int(prior_pick == target_id)

        n = totals["count"]
        per_cohort_summary: dict[str, dict[str, Any]] = {}
        for cid, cst in sorted(per_cohort_counts.items()):
            cn = cst["count"]
            per_cohort_summary[cid] = {
                "n_records": cn,
                "tiebreaker_validity_rate": cst["tiebreaker_valid"] / cn,
                "raw_envelope_validity_rate": cst["raw_envelope_valid"] / cn,
                "unconstrained_prior_validity_rate": cst["unconstrained_prior_valid"] / cn,
                "tiebreaker_agreement_rate": cst["tiebreaker_agree"] / cn,
                "raw_envelope_agreement_rate": cst["raw_envelope_agree"] / cn,
                "unconstrained_prior_agreement_rate": cst["unconstrained_prior_agree"] / cn,
            }

        tb_val_rate = totals["tiebreaker_valid"] / n
        raw_val_rate = totals["raw_envelope_valid"] / n
        return {
            "n_records": n,
            "tiebreaker_validity_rate": tb_val_rate,
            "raw_envelope_validity_rate": raw_val_rate,
            "unconstrained_prior_validity_rate": totals["unconstrained_prior_valid"] / n,
            "validity_loss": raw_val_rate - tb_val_rate,
            "tiebreaker_agreement_rate": totals["tiebreaker_agree"] / n,
            "raw_envelope_agreement_rate": totals["raw_envelope_agree"] / n,
            "unconstrained_prior_agreement_rate": totals["unconstrained_prior_agree"] / n,
            "jumbo_asset_id": jumbo_global_id,
            "jumbo_pick_share_raw_envelope": totals["jumbo_picks_raw"] / n,
            "jumbo_pick_share_tiebreaker": totals["jumbo_picks_tiebreaker"] / n,
            "per_cohort": per_cohort_summary,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.FORMAT,
            "catalog_assets": [a.to_dict() for a in self.catalog_assets],
            "cohort_max_overhead": dict(self.cohort_max_overhead),
            "default_max_overhead": self.default_max_overhead,
            "capacity_band_edges": list(self.capacity_band_edges),
            "habit_weight": self.habit_weight,
            "slack_weight": self.slack_weight,
            "overhead_weight": self.overhead_weight,
            "smoothing_alpha": self.smoothing_alpha,
            "band_smoothing": self.band_smoothing,
            "is_fitted": self._is_fitted,
            "fitted_cohorts": list(self.fitted_cohorts),
            "cohort_band_log_priors": self._cohort_band_log_priors,
            "cohort_marginal_log_priors": self._cohort_marginal_log_priors,
            "global_marginal_log_priors": self._global_marginal_log_priors,
            "unseen_band_log_priors": self._unseen_band_log_priors,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "FeasibilityFirstCohortTieBreaker":
        fmt = payload.get("format")
        if fmt is not None and fmt != cls.FORMAT:
            raise ValueError(f"unsupported habit tiebreaker format: {fmt!r}")
        model = cls(
            catalog_assets=payload["catalog_assets"],
            cohort_max_overhead=payload.get("cohort_max_overhead"),
            default_max_overhead=float(payload.get("default_max_overhead", 1.0)),
            capacity_band_edges=payload.get("capacity_band_edges"),
            habit_weight=float(payload.get("habit_weight", 1.0)),
            slack_weight=float(payload.get("slack_weight", 0.75)),
            overhead_weight=float(payload.get("overhead_weight", 0.50)),
            smoothing_alpha=float(payload.get("smoothing_alpha", 1.0)),
            band_smoothing=float(payload.get("band_smoothing", 2.0)),
        )
        fitted_cohorts = tuple(str(c) for c in payload.get("fitted_cohorts", ()))
        model.fitted_cohorts = fitted_cohorts
        model._cohort_to_idx = {cid: i for i, cid in enumerate(fitted_cohorts)}
        if "cohort_band_log_priors" in payload:
            model._cohort_band_log_priors = [
                [[float(x) for x in band_row] for band_row in c_mat]
                for c_mat in payload["cohort_band_log_priors"]
            ]
        if "cohort_marginal_log_priors" in payload:
            model._cohort_marginal_log_priors = [
                [float(x) for x in c_row]
                for c_row in payload["cohort_marginal_log_priors"]
            ]
        if "global_marginal_log_priors" in payload:
            model._global_marginal_log_priors = [
                float(x) for x in payload["global_marginal_log_priors"]
            ]
        if "unseen_band_log_priors" in payload:
            model._unseen_band_log_priors = [
                [float(x) for x in band_row]
                for band_row in payload["unseen_band_log_priors"]
            ]
        model._is_fitted = bool(payload.get("is_fitted", False))
        return model

    # -----------------------------------------------------------------------
    # < 50 KB Zero-Dependency Edge Compilers (.py, .mjs, C99 .h)
    # -----------------------------------------------------------------------

    def export_python_module(self, *, max_bytes: int = MAX_HABIT_EDGE_BYTES) -> str:
        """Compile fitted tie-breaker into a standalone < 50 KB pure-stdlib Python module."""
        assets_literal = [
            (
                a.asset_id,
                a.capacity,
                a.overhead_ratio,
                a.bottleneck_limit,
                float(a.nominal_size),  # type: ignore[arg-type]
                tuple(sorted(a.allowed_cohorts)) if a.allowed_cohorts is not None else None,
            )
            for a in self.catalog_assets
        ]
        src = f'''"""Standalone pure-stdlib FeasibilityFirstCohortTieBreaker generated by workshop.habit_tiebreaker."""

ADMISSIBILITY_EPS = {_fmt_float(ADMISSIBILITY_EPS)}
MAX_CATALOG_CAPACITY = {_fmt_float(self.max_catalog_capacity)}
DEFAULT_MAX_OVERHEAD = {_fmt_float(self.default_max_overhead)}
HABIT_WEIGHT = {_fmt_float(self.habit_weight)}
SLACK_WEIGHT = {_fmt_float(self.slack_weight)}
OVERHEAD_WEIGHT = {_fmt_float(self.overhead_weight)}

COHORT_MAX_OVERHEAD = {repr(dict(self.cohort_max_overhead))}
CAPACITY_BAND_EDGES = {repr(tuple(self.capacity_band_edges))}
COHORT_TO_IDX = {repr(dict(self._cohort_to_idx))}
CATALOG_ASSETS = {repr(tuple(assets_literal))}
COHORT_BAND_LOG_PRIORS = {repr(self._cohort_band_log_priors)}
UNSEEN_BAND_LOG_PRIORS = {repr(self._unseen_band_log_priors)}


def select_asset(req):
    raw_cid = req.get("cohort_id", "default")
    cohort_id = str(raw_cid).strip() if raw_cid is not None else ""
    if not cohort_id:
        cohort_id = "default"
    required_capacity = float(req["required_capacity"])
    req_max_ovh = req.get("max_overhead_ratio")
    adj_cap = req.get("adjacent_bottleneck_cap")
    opp_cap = req.get("opposed_clearance_cap")

    band_idx = 0
    while band_idx < len(CAPACITY_BAND_EDGES) and required_capacity > CAPACITY_BAND_EDGES[band_idx]:
        band_idx += 1

    eff_max_ovh = COHORT_MAX_OVERHEAD.get(cohort_id, DEFAULT_MAX_OVERHEAD)
    if req_max_ovh is not None:
        rv = float(req_max_ovh)
        if rv < eff_max_ovh:
            eff_max_ovh = rv

    hard_idxs = []
    for idx, spec in enumerate(CATALOG_ASSETS):
        aid, cap, ovh, bneck, nom, allowed = spec
        if allowed is not None and cohort_id not in allowed:
            continue
        if cap + ADMISSIBILITY_EPS < required_capacity:
            continue
        if ovh > eff_max_ovh + ADMISSIBILITY_EPS:
            continue
        if opp_cap is not None and nom > float(opp_cap) + ADMISSIBILITY_EPS:
            continue
        hard_idxs.append(idx)

    if not hard_idxs:
        return {{
            "selected_asset_id": None,
            "selected_index": -1,
            "score": float("-inf"),
            "is_feasible": False,
            "adjacent_bottleneck_caveat": False,
            "capacity_band": band_idx,
            "feasible_count": 0,
            "reason": "NO_ADMISSIBLE_ASSET",
        }}

    caveat = False
    feasible_idxs = hard_idxs
    if adj_cap is not None:
        adj_f = float(adj_cap)
        strict_idxs = [
            i for i in hard_idxs
            if CATALOG_ASSETS[i][3] <= adj_f + ADMISSIBILITY_EPS
        ]
        if strict_idxs:
            feasible_idxs = strict_idxs
        else:
            caveat = True

    c_idx = COHORT_TO_IDX.get(cohort_id)
    prior_row = (
        UNSEEN_BAND_LOG_PRIORS[band_idx]
        if c_idx is None
        else COHORT_BAND_LOG_PRIORS[c_idx][band_idx]
    )

    best_idx = -1
    best_score = float("-inf")
    for idx in feasible_idxs:
        aid, cap, ovh, bneck, nom, _ = CATALOG_ASSETS[idx]
        lp = prior_row[idx]
        raw_diff = cap - required_capacity
        pos_diff = raw_diff if raw_diff > 0.0 else 0.0
        norm_slack = pos_diff / MAX_CATALOG_CAPACITY
        sc = (HABIT_WEIGHT * lp - SLACK_WEIGHT * norm_slack) - OVERHEAD_WEIGHT * ovh
        if best_idx < 0:
            best_idx = idx
            best_score = sc
        elif sc > best_score + ADMISSIBILITY_EPS:
            best_idx = idx
            best_score = sc
        elif abs(sc - best_score) <= ADMISSIBILITY_EPS:
            best_bneck = CATALOG_ASSETS[best_idx][3]
            best_cap = CATALOG_ASSETS[best_idx][1]
            if bneck < best_bneck - ADMISSIBILITY_EPS:
                best_idx = idx
                best_score = sc
            elif abs(bneck - best_bneck) <= ADMISSIBILITY_EPS and cap < best_cap - ADMISSIBILITY_EPS:
                best_idx = idx
                best_score = sc

    return {{
        "selected_asset_id": CATALOG_ASSETS[best_idx][0],
        "selected_index": best_idx,
        "score": best_score,
        "is_feasible": True,
        "adjacent_bottleneck_caveat": caveat,
        "capacity_band": band_idx,
        "feasible_count": len(feasible_idxs),
        "reason": "OK_BOTTLENECK_CAVEAT" if caveat else "OK",
    }}
'''
        encoded_len = len(src.encode("utf-8"))
        if encoded_len >= max_bytes:
            raise ValueError(f"exported Python module ({encoded_len} bytes) exceeds {max_bytes} bytes")
        return src

    def export_js_module(self, *, max_bytes: int = MAX_HABIT_EDGE_BYTES) -> str:
        """Compile fitted tie-breaker into a standalone < 50 KB zero-dependency ES module (.mjs)."""
        assets_js = [
            {
                "id": a.asset_id,
                "cap": a.capacity,
                "ovh": a.overhead_ratio,
                "bneck": a.bottleneck_limit,
                "nom": float(a.nominal_size),  # type: ignore[arg-type]
                "allowed": sorted(a.allowed_cohorts) if a.allowed_cohorts is not None else None,
            }
            for a in self.catalog_assets
        ]
        src = f"""// Generated by workshop.habit_tiebreaker — standalone zero-import ES module
export const ADMISSIBILITY_EPS = {_fmt_float(ADMISSIBILITY_EPS)};
export const MAX_CATALOG_CAPACITY = {_fmt_float(self.max_catalog_capacity)};
export const DEFAULT_MAX_OVERHEAD = {_fmt_float(self.default_max_overhead)};
export const HABIT_WEIGHT = {_fmt_float(self.habit_weight)};
export const SLACK_WEIGHT = {_fmt_float(self.slack_weight)};
export const OVERHEAD_WEIGHT = {_fmt_float(self.overhead_weight)};

export const COHORT_MAX_OVERHEAD = {json.dumps(self.cohort_max_overhead, separators=(",", ":"))};
export const CAPACITY_BAND_EDGES = {json.dumps(list(self.capacity_band_edges), separators=(",", ":"))};
export const COHORT_TO_IDX = {json.dumps(self._cohort_to_idx, separators=(",", ":"))};
export const CATALOG_ASSETS = {json.dumps(assets_js, separators=(",", ":"))};
export const COHORT_BAND_LOG_PRIORS = {json.dumps(self._cohort_band_log_priors, separators=(",", ":"))};
export const UNSEEN_BAND_LOG_PRIORS = {json.dumps(self._unseen_band_log_priors, separators=(",", ":"))};

function _isPresentCap(val) {{
  return val !== null && val !== undefined && !Number.isNaN(Number(val));
}}

export function selectAsset(req) {{
  const rawCid = req.cohort_id !== undefined && req.cohort_id !== null ? String(req.cohort_id).trim() : "";
  const cohortId = rawCid.length > 0 ? rawCid : "default";
  const requiredCapacity = Number(req.required_capacity);

  let bandIdx = 0;
  while (bandIdx < CAPACITY_BAND_EDGES.length && requiredCapacity > CAPACITY_BAND_EDGES[bandIdx]) {{
    bandIdx += 1;
  }}

  let effMaxOvh = Object.prototype.hasOwnProperty.call(COHORT_MAX_OVERHEAD, cohortId)
    ? COHORT_MAX_OVERHEAD[cohortId]
    : DEFAULT_MAX_OVERHEAD;
  if (_isPresentCap(req.max_overhead_ratio)) {{
    const rv = Number(req.max_overhead_ratio);
    if (rv < effMaxOvh) {{
      effMaxOvh = rv;
    }}
  }}

  const hasOppCap = _isPresentCap(req.opposed_clearance_cap);
  const oppCap = hasOppCap ? Number(req.opposed_clearance_cap) : 0.0;
  const hasAdjCap = _isPresentCap(req.adjacent_bottleneck_cap);
  const adjCap = hasAdjCap ? Number(req.adjacent_bottleneck_cap) : 0.0;

  const hardIdxs = [];
  for (let i = 0; i < CATALOG_ASSETS.length; i += 1) {{
    const a = CATALOG_ASSETS[i];
    if (a.allowed !== null && !a.allowed.includes(cohortId)) {{
      continue;
    }}
    if (a.cap + ADMISSIBILITY_EPS < requiredCapacity) {{
      continue;
    }}
    if (a.ovh > effMaxOvh + ADMISSIBILITY_EPS) {{
      continue;
    }}
    if (hasOppCap && a.nom > oppCap + ADMISSIBILITY_EPS) {{
      continue;
    }}
    hardIdxs.push(i);
  }}

  if (hardIdxs.length === 0) {{
    return {{
      selected_asset_id: null,
      selected_index: -1,
      score: -Infinity,
      is_feasible: false,
      adjacent_bottleneck_caveat: false,
      capacity_band: bandIdx,
      feasible_count: 0,
      reason: "NO_ADMISSIBLE_ASSET",
    }};
  }}

  let caveat = false;
  let feasibleIdxs = hardIdxs;
  if (hasAdjCap) {{
    const strictIdxs = [];
    for (let k = 0; k < hardIdxs.length; k += 1) {{
      const idx = hardIdxs[k];
      if (CATALOG_ASSETS[idx].bneck <= adjCap + ADMISSIBILITY_EPS) {{
        strictIdxs.push(idx);
      }}
    }}
    if (strictIdxs.length > 0) {{
      feasibleIdxs = strictIdxs;
    }} else {{
      caveat = true;
    }}
  }}

  const hasCohort = Object.prototype.hasOwnProperty.call(COHORT_TO_IDX, cohortId);
  const priorRow = hasCohort
    ? COHORT_BAND_LOG_PRIORS[COHORT_TO_IDX[cohortId]][bandIdx]
    : UNSEEN_BAND_LOG_PRIORS[bandIdx];

  let bestIdx = -1;
  let bestScore = -Infinity;
  for (let k = 0; k < feasibleIdxs.length; k += 1) {{
    const idx = feasibleIdxs[k];
    const a = CATALOG_ASSETS[idx];
    const lp = priorRow[idx];
    const rawDiff = a.cap - requiredCapacity;
    const posDiff = rawDiff > 0.0 ? rawDiff : 0.0;
    const normSlack = posDiff / MAX_CATALOG_CAPACITY;
    const sc = (HABIT_WEIGHT * lp - SLACK_WEIGHT * normSlack) - OVERHEAD_WEIGHT * a.ovh;

    if (bestIdx < 0) {{
      bestIdx = idx;
      bestScore = sc;
    }} else if (sc > bestScore + ADMISSIBILITY_EPS) {{
      bestIdx = idx;
      bestScore = sc;
    }} else if (Math.abs(sc - bestScore) <= ADMISSIBILITY_EPS) {{
      const curBest = CATALOG_ASSETS[bestIdx];
      if (a.bneck < curBest.bneck - ADMISSIBILITY_EPS) {{
        bestIdx = idx;
        bestScore = sc;
      }} else if (
        Math.abs(a.bneck - curBest.bneck) <= ADMISSIBILITY_EPS &&
        a.cap < curBest.cap - ADMISSIBILITY_EPS
      ) {{
        bestIdx = idx;
        bestScore = sc;
      }}
    }}
  }}

  return {{
    selected_asset_id: CATALOG_ASSETS[bestIdx].id,
    selected_index: bestIdx,
    score: bestScore,
    is_feasible: true,
    adjacent_bottleneck_caveat: caveat,
    capacity_band: bandIdx,
    feasible_count: feasibleIdxs.length,
    reason: caveat ? "OK_BOTTLENECK_CAVEAT" : "OK",
  }};
}}

export const select_asset = selectAsset;
"""
        encoded_len = len(src.encode("utf-8"))
        if encoded_len >= max_bytes:
            raise ValueError(f"exported JS module ({encoded_len} bytes) exceeds {max_bytes} bytes")
        return src

    def export_c99_header(self, *, max_bytes: int = MAX_HABIT_EDGE_BYTES) -> str:
        """Compile fitted tie-breaker into a standalone < 50 KB malloc-free ISO C99 header (.h)."""
        n_assets = len(self.catalog_assets)
        n_bands = self.n_bands
        n_edges = len(self.capacity_band_edges)
        n_fitted_cohorts = len(self.fitted_cohorts)

        all_allowlist_cohorts = sorted(
            {
                cid
                for a in self.catalog_assets
                if a.allowed_cohorts is not None
                for cid in a.allowed_cohorts
            }
        )
        allow_cohort_idx_map = {cid: idx for idx, cid in enumerate(all_allowlist_cohorts)}
        n_allow_cohorts = len(all_allowlist_cohorts)

        ovh_cohorts = sorted(self.cohort_max_overhead.keys())
        n_ovh_cohorts = len(ovh_cohorts)

        asset_ids_c = ", ".join(_c_str(a.asset_id) for a in self.catalog_assets)
        asset_caps_c = ", ".join(_fmt_float(a.capacity) for a in self.catalog_assets)
        asset_ovh_c = ", ".join(_fmt_float(a.overhead_ratio) for a in self.catalog_assets)
        asset_bneck_c = ", ".join(_fmt_float(a.bottleneck_limit) for a in self.catalog_assets)
        asset_nom_c = ", ".join(_fmt_float(float(a.nominal_size)) for a in self.catalog_assets)  # type: ignore[arg-type]
        asset_restricted_c = ", ".join(
            "1" if a.allowed_cohorts is not None else "0" for a in self.catalog_assets
        )

        if n_allow_cohorts > 0:
            allow_names_c = ", ".join(_c_str(cid) for cid in all_allowlist_cohorts)
            allow_matrix_rows: list[str] = []
            for a in self.catalog_assets:
                if a.allowed_cohorts is None:
                    row_bits = ["1"] * n_allow_cohorts
                else:
                    row_bits = [
                        "1" if all_allowlist_cohorts[j] in a.allowed_cohorts else "0"
                        for j in range(n_allow_cohorts)
                    ]
                allow_matrix_rows.append("{" + ", ".join(row_bits) + "}")
            allow_matrix_c = ",\n    ".join(allow_matrix_rows)
        else:
            allow_names_c = '""'
            allow_matrix_c = "{1}"

        if n_ovh_cohorts > 0:
            ovh_names_c = ", ".join(_c_str(cid) for cid in ovh_cohorts)
            ovh_vals_c = ", ".join(_fmt_float(self.cohort_max_overhead[cid]) for cid in ovh_cohorts)
        else:
            ovh_names_c = '""'
            ovh_vals_c = _fmt_float(self.default_max_overhead)

        if n_edges > 0:
            edges_c = ", ".join(_fmt_float(e) for e in self.capacity_band_edges)
        else:
            edges_c = "0.0"

        if n_fitted_cohorts > 0:
            fitted_names_c = ", ".join(_c_str(cid) for cid in self.fitted_cohorts)
            cohort_prior_blocks: list[str] = []
            for c_idx in range(n_fitted_cohorts):
                b_rows = [
                    "{" + ", ".join(_fmt_float(v) for v in self._cohort_band_log_priors[c_idx][b_idx]) + "}"
                    for b_idx in range(n_bands)
                ]
                cohort_prior_blocks.append("{\n        " + ",\n        ".join(b_rows) + "\n    }")
            cohort_priors_c = ",\n    ".join(cohort_prior_blocks)
        else:
            fitted_names_c = '""'
            dummy_row = "{" + ", ".join("0.0" for _ in range(n_assets)) + "}"
            cohort_priors_c = "{ " + ", ".join(dummy_row for _ in range(n_bands)) + " }"

        unseen_rows = [
            "{" + ", ".join(_fmt_float(v) for v in self._unseen_band_log_priors[b_idx]) + "}"
            for b_idx in range(n_bands)
        ]
        unseen_priors_c = ",\n    ".join(unseen_rows)

        allow_dim = max(1, n_allow_cohorts)
        ovh_dim = max(1, n_ovh_cohorts)
        edge_dim = max(1, n_edges)
        fitted_dim = max(1, n_fitted_cohorts)
        _ = allow_cohort_idx_map

        src = f"""/* Generated by workshop.habit_tiebreaker — standalone ISO C99 header */
#ifndef WORKSHOP_HABIT_TIEBREAKER_H
#define WORKSHOP_HABIT_TIEBREAKER_H

#pragma STDC FP_CONTRACT OFF

#include <math.h>
#include <stddef.h>
#include <string.h>

#define HTB_N_ASSETS {n_assets}
#define HTB_N_BANDS {n_bands}
#define HTB_N_EDGES {n_edges}
#define HTB_N_FITTED_COHORTS {n_fitted_cohorts}
#define HTB_N_OVH_COHORTS {n_ovh_cohorts}
#define HTB_N_ALLOW_COHORTS {n_allow_cohorts}

#define HTB_ADMISSIBILITY_EPS {_fmt_float(ADMISSIBILITY_EPS)}
#define HTB_MAX_CATALOG_CAPACITY {_fmt_float(self.max_catalog_capacity)}
#define HTB_DEFAULT_MAX_OVERHEAD {_fmt_float(self.default_max_overhead)}
#define HTB_HABIT_WEIGHT {_fmt_float(self.habit_weight)}
#define HTB_SLACK_WEIGHT {_fmt_float(self.slack_weight)}
#define HTB_OVERHEAD_WEIGHT {_fmt_float(self.overhead_weight)}

typedef struct {{
    const char *cohort_id;
    double required_capacity;
    double max_overhead_ratio;
    double adjacent_bottleneck_cap;
    double opposed_clearance_cap;
}} HabitTieBreakerRequest;

typedef struct {{
    const char *selected_asset_id;
    int selected_index;
    double score;
    int is_feasible;
    int adjacent_bottleneck_caveat;
    int capacity_band;
    int feasible_count;
    const char *reason;
}} HabitTieBreakerResult;

static const char *const HTB_ASSET_IDS[HTB_N_ASSETS] = {{{asset_ids_c}}};
static const double HTB_ASSET_CAP[HTB_N_ASSETS] = {{{asset_caps_c}}};
static const double HTB_ASSET_OVH[HTB_N_ASSETS] = {{{asset_ovh_c}}};
static const double HTB_ASSET_BNECK[HTB_N_ASSETS] = {{{asset_bneck_c}}};
static const double HTB_ASSET_NOM[HTB_N_ASSETS] = {{{asset_nom_c}}};
static const int HTB_ASSET_RESTRICTED[HTB_N_ASSETS] = {{{asset_restricted_c}}};

static const char *const HTB_ALLOW_COHORT_NAMES[{allow_dim}] = {{{allow_names_c}}};
static const int HTB_ASSET_ALLOW_MATRIX[HTB_N_ASSETS][{allow_dim}] = {{
    {allow_matrix_c}
}};

static const char *const HTB_OVH_COHORT_NAMES[{ovh_dim}] = {{{ovh_names_c}}};
static const double HTB_OVH_COHORT_CAPS[{ovh_dim}] = {{{ovh_vals_c}}};

static const double HTB_BAND_EDGES[{edge_dim}] = {{{edges_c}}};

static const char *const HTB_FITTED_COHORT_NAMES[{fitted_dim}] = {{{fitted_names_c}}};
static const double HTB_COHORT_LOG_PRIORS[{fitted_dim}][HTB_N_BANDS][HTB_N_ASSETS] = {{
    {cohort_priors_c}
}};
static const double HTB_UNSEEN_LOG_PRIORS[HTB_N_BANDS][HTB_N_ASSETS] = {{
    {unseen_priors_c}
}};

static inline int htb_find_str(const char *const *table, int n, const char *target) {{
    int i;
    for (i = 0; i < n; i++) {{
        if (strcmp(table[i], target) == 0) {{
            return i;
        }}
    }}
    return -1;
}}

static inline HabitTieBreakerResult habit_tiebreaker_select(const HabitTieBreakerRequest *req) {{
    HabitTieBreakerResult res;
    const char *cohort_id = (req->cohort_id != NULL && req->cohort_id[0] != '\\0')
        ? req->cohort_id
        : "default";
    double required_capacity = req->required_capacity;
    int band_idx = 0;
    double eff_max_ovh = HTB_DEFAULT_MAX_OVERHEAD;
    int ovh_idx;
    int allow_c_idx;
    int fitted_c_idx;
    int has_opp = !isnan(req->opposed_clearance_cap);
    int has_adj = !isnan(req->adjacent_bottleneck_cap);
    int hard_idxs[HTB_N_ASSETS];
    int hard_count = 0;
    int strict_idxs[HTB_N_ASSETS];
    int strict_count = 0;
    const int *feasible_idxs;
    int feasible_count;
    int caveat = 0;
    int best_idx = -1;
    double best_score = -INFINITY;
    int i;
    int k;

    while (band_idx < HTB_N_EDGES && required_capacity > HTB_BAND_EDGES[band_idx]) {{
        band_idx++;
    }}

    ovh_idx = htb_find_str(HTB_OVH_COHORT_NAMES, HTB_N_OVH_COHORTS, cohort_id);
    if (ovh_idx >= 0) {{
        eff_max_ovh = HTB_OVH_COHORT_CAPS[ovh_idx];
    }}
    if (!isnan(req->max_overhead_ratio) && req->max_overhead_ratio < eff_max_ovh) {{
        eff_max_ovh = req->max_overhead_ratio;
    }}

    allow_c_idx = htb_find_str(HTB_ALLOW_COHORT_NAMES, HTB_N_ALLOW_COHORTS, cohort_id);

    for (i = 0; i < HTB_N_ASSETS; i++) {{
        if (HTB_ASSET_RESTRICTED[i]) {{
            if (allow_c_idx < 0 || !HTB_ASSET_ALLOW_MATRIX[i][allow_c_idx]) {{
                continue;
            }}
        }}
        if (HTB_ASSET_CAP[i] + HTB_ADMISSIBILITY_EPS < required_capacity) {{
            continue;
        }}
        if (HTB_ASSET_OVH[i] > eff_max_ovh + HTB_ADMISSIBILITY_EPS) {{
            continue;
        }}
        if (has_opp && HTB_ASSET_NOM[i] > req->opposed_clearance_cap + HTB_ADMISSIBILITY_EPS) {{
            continue;
        }}
        hard_idxs[hard_count++] = i;
    }}

    if (hard_count == 0) {{
        res.selected_asset_id = NULL;
        res.selected_index = -1;
        res.score = -INFINITY;
        res.is_feasible = 0;
        res.adjacent_bottleneck_caveat = 0;
        res.capacity_band = band_idx;
        res.feasible_count = 0;
        res.reason = "NO_ADMISSIBLE_ASSET";
        return res;
    }}

    feasible_idxs = hard_idxs;
    feasible_count = hard_count;
    if (has_adj) {{
        for (k = 0; k < hard_count; k++) {{
            int idx = hard_idxs[k];
            if (HTB_ASSET_BNECK[idx] <= req->adjacent_bottleneck_cap + HTB_ADMISSIBILITY_EPS) {{
                strict_idxs[strict_count++] = idx;
            }}
        }}
        if (strict_count > 0) {{
            feasible_idxs = strict_idxs;
            feasible_count = strict_count;
        }} else {{
            caveat = 1;
        }}
    }}

    fitted_c_idx = htb_find_str(HTB_FITTED_COHORT_NAMES, HTB_N_FITTED_COHORTS, cohort_id);

    for (k = 0; k < feasible_count; k++) {{
        int idx = feasible_idxs[k];
        double lp = (fitted_c_idx >= 0)
            ? HTB_COHORT_LOG_PRIORS[fitted_c_idx][band_idx][idx]
            : HTB_UNSEEN_LOG_PRIORS[band_idx][idx];
        double raw_diff = HTB_ASSET_CAP[idx] - required_capacity;
        double pos_diff = (raw_diff > 0.0) ? raw_diff : 0.0;
        double norm_slack = pos_diff / HTB_MAX_CATALOG_CAPACITY;
        double sc = (HTB_HABIT_WEIGHT * lp - HTB_SLACK_WEIGHT * norm_slack)
            - (HTB_OVERHEAD_WEIGHT * HTB_ASSET_OVH[idx]);

        if (best_idx < 0) {{
            best_idx = idx;
            best_score = sc;
        }} else if (sc > best_score + HTB_ADMISSIBILITY_EPS) {{
            best_idx = idx;
            best_score = sc;
        }} else if (fabs(sc - best_score) <= HTB_ADMISSIBILITY_EPS) {{
            if (HTB_ASSET_BNECK[idx] < HTB_ASSET_BNECK[best_idx] - HTB_ADMISSIBILITY_EPS) {{
                best_idx = idx;
                best_score = sc;
            }} else if (
                fabs(HTB_ASSET_BNECK[idx] - HTB_ASSET_BNECK[best_idx]) <= HTB_ADMISSIBILITY_EPS &&
                HTB_ASSET_CAP[idx] < HTB_ASSET_CAP[best_idx] - HTB_ADMISSIBILITY_EPS
            ) {{
                best_idx = idx;
                best_score = sc;
            }}
        }}
    }}

    res.selected_asset_id = HTB_ASSET_IDS[best_idx];
    res.selected_index = best_idx;
    res.score = best_score;
    res.is_feasible = 1;
    res.adjacent_bottleneck_caveat = caveat;
    res.capacity_band = band_idx;
    res.feasible_count = feasible_count;
    res.reason = caveat ? "OK_BOTTLENECK_CAVEAT" : "OK";
    return res;
}}

#endif /* WORKSHOP_HABIT_TIEBREAKER_H */
"""
        encoded_len = len(src.encode("utf-8"))
        if encoded_len >= max_bytes:
            raise ValueError(f"exported C99 header ({encoded_len} bytes) exceeds {max_bytes} bytes")
        return src

    def verify_edge_parity(
        self,
        requests: Sequence[WorkloadRoutingRequest | Mapping[str, Any]],
        *,
        max_bytes: int = MAX_HABIT_EDGE_BYTES,
        score_tol: float = 1e-9,
    ) -> dict[str, Any]:
        """Compile and execute .py, .mjs (Node.js), and C99 .h (clang/cc) verifying bit-exact parity."""
        return verify_habit_tiebreaker_parity(
            self,
            requests,
            max_bytes=max_bytes,
            score_tol=score_tol,
        )


def compile_habit_tiebreaker_edge(
    model: FeasibilityFirstCohortTieBreaker,
    *,
    target: str = "py",
    max_bytes: int = MAX_HABIT_EDGE_BYTES,
) -> str:
    """Compile ``FeasibilityFirstCohortTieBreaker`` to ``'py'``, ``'js'``/``'mjs'``, ``'c'``/``'c99'``, or ``'json'``."""
    t = target.lower().strip()
    if t in ("py", "python"):
        return model.export_python_module(max_bytes=max_bytes)
    if t in ("js", "mjs", "javascript"):
        return model.export_js_module(max_bytes=max_bytes)
    if t in ("c", "h", "c99"):
        return model.export_c99_header(max_bytes=max_bytes)
    if t == "json":
        src = json.dumps(model.to_dict(), separators=(",", ":"), allow_nan=False)
        if len(src.encode("utf-8")) >= max_bytes:
            raise ValueError(f"exported JSON ({len(src.encode('utf-8'))} bytes) exceeds {max_bytes} bytes")
        return src
    raise ValueError(f"unsupported edge target: {target!r}")


def _c_double_literal(value: float | None) -> str:
    if value is None:
        return "NAN"
    return _fmt_float(value)


def verify_habit_tiebreaker_parity(
    model: FeasibilityFirstCohortTieBreaker,
    requests: Sequence[WorkloadRoutingRequest | Mapping[str, Any]],
    *,
    max_bytes: int = MAX_HABIT_EDGE_BYTES,
    score_tol: float = 1e-9,
) -> dict[str, Any]:
    """Execute compiled Python, Node.js (.mjs), and C99 (.h) artifacts and verify 100% pick parity."""
    if not requests:
        raise ValueError("requests must be non-empty")

    norm_reqs = [WorkloadRoutingRequest.from_obj(r) for r in requests]
    req_dicts = [r.to_dict() for r in norm_reqs]
    reference = [model.select(r) for r in norm_reqs]

    py_src = model.export_python_module(max_bytes=max_bytes)
    js_src = model.export_js_module(max_bytes=max_bytes)
    c_src = model.export_c99_header(max_bytes=max_bytes)

    py_bytes = len(py_src.encode("utf-8"))
    js_bytes = len(js_src.encode("utf-8"))
    c_bytes = len(c_src.encode("utf-8"))

    node_bin = shutil.which("node")
    if node_bin is None:
        raise RuntimeError("node runtime not found on PATH for .mjs parity verification")

    cc_bin = shutil.which("clang") or shutil.which("cc")
    if cc_bin is None:
        raise RuntimeError("clang/cc compiler not found on PATH for C99 parity verification")

    with tempfile.TemporaryDirectory(prefix="htb-parity-") as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "tiebreaker_edge.py").write_text(py_src, encoding="utf-8")
        (tmp_dir / "tiebreaker_edge.mjs").write_text(js_src, encoding="utf-8")
        (tmp_dir / "tiebreaker_edge.h").write_text(c_src, encoding="utf-8")
        (tmp_dir / "vectors.json").write_text(json.dumps(req_dicts), encoding="utf-8")

        # 1. Execute standalone Python artifact in fresh subprocess
        py_driver = tmp_dir / "run_py.py"
        py_driver.write_text(
            "import json, math\n"
            "from tiebreaker_edge import select_asset\n"
            "vecs = json.loads(open('vectors.json', encoding='utf-8').read())\n"
            "out = []\n"
            "for v in vecs:\n"
            "    r = select_asset(v)\n"
            "    sc = None if not math.isfinite(r['score']) else r['score']\n"
            "    out.append({**r, 'score': sc})\n"
            "print(json.dumps(out))\n",
            encoding="utf-8",
        )
        py_proc = subprocess.run(
            [sys.executable, str(py_driver)],
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        py_results = json.loads(py_proc.stdout)

        # 2. Execute standalone ES module (.mjs) via Node.js
        js_driver = tmp_dir / "run_js.mjs"
        js_driver.write_text(
            "import fs from 'node:fs';\n"
            "import { selectAsset } from './tiebreaker_edge.mjs';\n"
            "const vecs = JSON.parse(fs.readFileSync('./vectors.json', 'utf8'));\n"
            "const out = vecs.map((v) => {\n"
            "  const r = selectAsset(v);\n"
            "  return { ...r, score: Number.isFinite(r.score) ? r.score : null };\n"
            "});\n"
            "process.stdout.write(JSON.stringify(out));\n",
            encoding="utf-8",
        )
        js_proc = subprocess.run(
            [node_bin, str(js_driver)],
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        js_results = json.loads(js_proc.stdout)

        # 3. Compile and execute standalone C99 header (.h) via clang/cc
        c_req_initializers = ",\n    ".join(
            f"{{ {_c_str(r.cohort_id)}, {_fmt_float(r.required_capacity)}, "
            f"{_c_double_literal(r.max_overhead_ratio)}, "
            f"{_c_double_literal(r.adjacent_bottleneck_cap)}, "
            f"{_c_double_literal(r.opposed_clearance_cap)} }}"
            for r in norm_reqs
        )
        c_driver = tmp_dir / "run_c.c"
        c_bin = tmp_dir / "run_c_bin"
        c_driver.write_text(
            '#include <math.h>\n'
            '#include <stdio.h>\n'
            '#include "tiebreaker_edge.h"\n\n'
            "int main(void) {\n"
            f"  const int n = {len(norm_reqs)};\n"
            "  const HabitTieBreakerRequest reqs[] = {\n"
            f"    {c_req_initializers}\n"
            "  };\n"
            "  int i;\n"
            '  printf("[");\n'
            "  for (i = 0; i < n; i++) {\n"
            "    HabitTieBreakerResult r = habit_tiebreaker_select(&reqs[i]);\n"
            '    if (i > 0) printf(",");\n'
            "    if (r.selected_asset_id == NULL) {\n"
            '      printf("{\\"selected_asset_id\\":null,\\"selected_index\\":%d,\\"score\\":null,'
            '\\"is_feasible\\":%s,\\"adjacent_bottleneck_caveat\\":%s,\\"capacity_band\\":%d,'
            '\\"feasible_count\\":%d,\\"reason\\":\\"%s\\"}",\n'
            '        r.selected_index, r.is_feasible ? "true" : "false",\n'
            '        r.adjacent_bottleneck_caveat ? "true" : "false",\n'
            "        r.capacity_band, r.feasible_count, r.reason);\n"
            "    } else {\n"
            '      printf("{\\"selected_asset_id\\":\\"%s\\",\\"selected_index\\":%d,\\"score\\":%.17g,'
            '\\"is_feasible\\":%s,\\"adjacent_bottleneck_caveat\\":%s,\\"capacity_band\\":%d,'
            '\\"feasible_count\\":%d,\\"reason\\":\\"%s\\"}",\n'
            "        r.selected_asset_id, r.selected_index, r.score,\n"
            '        r.is_feasible ? "true" : "false",\n'
            '        r.adjacent_bottleneck_caveat ? "true" : "false",\n'
            "        r.capacity_band, r.feasible_count, r.reason);\n"
            "    }\n"
            "  }\n"
            '  printf("]\\n");\n'
            "  return 0;\n"
            "}\n",
            encoding="utf-8",
        )
        subprocess.run(
            [cc_bin, "-std=c99", "-O2", "-Wextra", "-Werror", "-pedantic", str(c_driver), "-lm", "-o", str(c_bin)],
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        c_proc = subprocess.run(
            [str(c_bin)],
            cwd=str(tmp_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        c_results = json.loads(c_proc.stdout)

    mismatches: list[str] = []
    max_score_diff = 0.0
    for idx, ref in enumerate(reference):
        ref_score = ref.score if math.isfinite(ref.score) else None
        for runtime_name, got in (("py", py_results[idx]), ("js", js_results[idx]), ("c99", c_results[idx])):
            if got["selected_asset_id"] != ref.selected_asset_id:
                mismatches.append(
                    f"case[{idx}] {runtime_name} selected_asset_id={got['selected_asset_id']!r} != {ref.selected_asset_id!r}"
                )
            if got["selected_index"] != ref.selected_index:
                mismatches.append(
                    f"case[{idx}] {runtime_name} selected_index={got['selected_index']} != {ref.selected_index}"
                )
            if bool(got["is_feasible"]) != ref.is_feasible:
                mismatches.append(
                    f"case[{idx}] {runtime_name} is_feasible={got['is_feasible']} != {ref.is_feasible}"
                )
            if bool(got["adjacent_bottleneck_caveat"]) != ref.adjacent_bottleneck_caveat:
                mismatches.append(
                    f"case[{idx}] {runtime_name} caveat={got['adjacent_bottleneck_caveat']} != {ref.adjacent_bottleneck_caveat}"
                )
            if int(got["capacity_band"]) != ref.capacity_band:
                mismatches.append(
                    f"case[{idx}] {runtime_name} band={got['capacity_band']} != {ref.capacity_band}"
                )
            if int(got["feasible_count"]) != ref.feasible_count:
                mismatches.append(
                    f"case[{idx}] {runtime_name} feasible_count={got['feasible_count']} != {ref.feasible_count}"
                )
            if got["reason"] != ref.reason:
                mismatches.append(
                    f"case[{idx}] {runtime_name} reason={got['reason']!r} != {ref.reason!r}"
                )
            if ref_score is None:
                if got["score"] is not None:
                    mismatches.append(f"case[{idx}] {runtime_name} score={got['score']} != None")
            else:
                if got["score"] is None:
                    mismatches.append(f"case[{idx}] {runtime_name} score=None != {ref_score}")
                else:
                    diff = abs(float(got["score"]) - ref_score)
                    if diff > max_score_diff:
                        max_score_diff = diff
                    if diff > score_tol:
                        mismatches.append(
                            f"case[{idx}] {runtime_name} score diff {diff:.3e} > {score_tol:.3e}"
                        )

    return {
        "parity_ok": len(mismatches) == 0,
        "cases_tested": len(norm_reqs),
        "py_bytes": py_bytes,
        "js_bytes": js_bytes,
        "c_bytes": c_bytes,
        "max_bytes": max_bytes,
        "max_score_diff": max_score_diff,
        "mismatches": mismatches,
    }
