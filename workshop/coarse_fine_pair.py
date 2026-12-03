"""Two-pass bulk + conditional tail/skew cleanup sizer with switching-cost accounting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence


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


@dataclass(frozen=True)
class ExecutionUnitSpec:
    """Compute or worker unit specification for single-pass vs two-pass bulk/cleanup sizing."""

    unit_id: str
    throughput_rate: float
    max_skew_handled: float = 1.0
    fixed_overhead_ms: float = 0.0
    per_item_overhead_ms: float = 0.0
    role: str = "any"

    def __post_init__(self) -> None:
        if not self.unit_id or not isinstance(self.unit_id, str):
            raise ValueError("unit_id must be a non-empty string")
        rate = _finite_float(self.throughput_rate, "throughput_rate")
        if rate <= 0.0:
            raise ValueError(f"throughput_rate must be > 0, got {rate!r}")
        _non_negative_float(self.max_skew_handled, "max_skew_handled")
        _non_negative_float(self.fixed_overhead_ms, "fixed_overhead_ms")
        _non_negative_float(self.per_item_overhead_ms, "per_item_overhead_ms")
        if self.role not in ("any", "bulk", "cleanup"):
            raise ValueError(f"role must be 'any', 'bulk', or 'cleanup', got {self.role!r}")

    @classmethod
    def from_obj(cls, raw: "ExecutionUnitSpec | Mapping[str, Any]") -> "ExecutionUnitSpec":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"unsupported unit spec type: {type(raw).__name__}")
        return cls(
            unit_id=str(raw["unit_id"]),
            throughput_rate=float(raw["throughput_rate"]),
            max_skew_handled=float(raw.get("max_skew_handled", 1.0)),
            fixed_overhead_ms=float(raw.get("fixed_overhead_ms", 0.0)),
            per_item_overhead_ms=float(raw.get("per_item_overhead_ms", 0.0)),
            role=str(raw.get("role", "any")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CoarseFinePairSizer:
    """Evaluates single-unit plans against conditional two-pass (bulk + tail cleanup) pairs.

    Prevents single-unit bottlenecks where a 3% skewed tail forces 100% of workload
    items onto a slow scalar/fallback unit, while accounting for switching overhead.
    """

    def __init__(
        self,
        *,
        sla_cap: float = 0.0,
        switch_cost_ms: float = 0.0,
        handoff_per_item_ms: float = 0.0,
        cleanup_trigger_threshold: float = 1e-9,
    ) -> None:
        self.sla_cap = _non_negative_float(sla_cap, "sla_cap")
        self.switch_cost_ms = _non_negative_float(switch_cost_ms, "switch_cost_ms")
        self.handoff_per_item_ms = _non_negative_float(handoff_per_item_ms, "handoff_per_item_ms")
        self.cleanup_trigger_threshold = _non_negative_float(
            cleanup_trigger_threshold, "cleanup_trigger_threshold"
        )

    @staticmethod
    def _normalize_items(workload_items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(workload_items):
            if not isinstance(item, Mapping):
                raise TypeError(f"workload_items[{idx}] must be a mapping")
            iid = str(item.get("item_id") or item.get("node_id") or f"item-{idx}")
            if iid in seen_ids:
                raise ValueError(f"duplicate item_id {iid!r} in workload_items")
            seen_ids.add(iid)
            work = _non_negative_float(item.get("work_units", 0.0), f"work_units[{iid!r}]")
            skew = _non_negative_float(
                item.get("skew_score", item.get("tail_severity", 0.0)),
                f"skew_score[{iid!r}]",
            )
            res_map = item.get("residual_fraction_by_unit")
            if res_map is not None and not isinstance(res_map, Mapping):
                raise ValueError(f"residual_fraction_by_unit[{iid!r}] must be a mapping")
            normalized.append(
                {
                    "item_id": iid,
                    "work_units": work,
                    "skew_score": skew,
                    "residual_fraction_by_unit": dict(res_map) if res_map else {},
                }
            )
        return normalized

    @staticmethod
    def _step_residual(
        item: Mapping[str, Any],
        current_remaining: float,
        unit: ExecutionUnitSpec,
    ) -> float:
        if current_remaining <= 0.0:
            return 0.0
        res_map = item.get("residual_fraction_by_unit") or {}
        if unit.unit_id in res_map:
            frac = _non_negative_float(
                res_map[unit.unit_id],
                f"residual_fraction_by_unit[{item['item_id']!r}][{unit.unit_id!r}]",
            )
            frac = min(1.0, frac)
            return min(current_remaining, float(item["work_units"]) * frac)
        if float(item["skew_score"]) <= unit.max_skew_handled + 1e-12:
            return 0.0
        return current_remaining

    def evaluate_single_unit(
        self,
        unit: ExecutionUnitSpec | Mapping[str, Any],
        workload_items: Sequence[Mapping[str, Any]],
        *,
        sla_cap: float | None = None,
    ) -> dict[str, Any]:
        u = ExecutionUnitSpec.from_obj(unit)
        cap = self.sla_cap if sla_cap is None else _non_negative_float(sla_cap, "sla_cap")
        items = self._normalize_items(workload_items)
        total_work = sum(it["work_units"] for it in items)

        cleared_work = 0.0
        touched_items = 0
        max_residual = 0.0
        total_residual = 0.0

        for it in items:
            rem0 = float(it["work_units"])
            if rem0 <= 0.0:
                continue
            rem1 = self._step_residual(it, rem0, u)
            cleared = rem0 - rem1
            if cleared > 0.0:
                touched_items += 1
            cleared_work += cleared
            total_residual += rem1
            if rem1 > max_residual:
                max_residual = rem1

        proc_ms = cleared_work / u.throughput_rate
        overhead_ms = (u.fixed_overhead_ms + touched_items * u.per_item_overhead_ms) if items else 0.0
        total_latency_ms = proc_ms + overhead_ms
        admissible = max_residual <= cap + 1e-9

        return {
            "plan_type": "single",
            "units": [u.unit_id],
            "admissible": admissible,
            "total_work": total_work,
            "cleared_work": cleared_work,
            "total_residual": total_residual,
            "max_residual": max_residual,
            "bulk_work_share": (cleared_work / total_work) if total_work > 0.0 else 1.0,
            "tail_work_share": 0.0,
            "cleanup_triggered": False,
            "switching_cost_ms": 0.0,
            "total_latency_ms": total_latency_ms,
        }

    def evaluate_pair(
        self,
        bulk_unit: ExecutionUnitSpec | Mapping[str, Any],
        cleanup_unit: ExecutionUnitSpec | Mapping[str, Any],
        workload_items: Sequence[Mapping[str, Any]],
        *,
        sla_cap: float | None = None,
        switch_cost_ms: float | None = None,
        handoff_per_item_ms: float | None = None,
        cleanup_trigger_threshold: float | None = None,
    ) -> dict[str, Any]:
        bulk = ExecutionUnitSpec.from_obj(bulk_unit)
        cleanup = ExecutionUnitSpec.from_obj(cleanup_unit)
        cap = self.sla_cap if sla_cap is None else _non_negative_float(sla_cap, "sla_cap")
        sw_cost = self.switch_cost_ms if switch_cost_ms is None else _non_negative_float(
            switch_cost_ms, "switch_cost_ms"
        )
        handoff_ms = (
            self.handoff_per_item_ms
            if handoff_per_item_ms is None
            else _non_negative_float(handoff_per_item_ms, "handoff_per_item_ms")
        )
        trig = (
            self.cleanup_trigger_threshold
            if cleanup_trigger_threshold is None
            else _non_negative_float(cleanup_trigger_threshold, "cleanup_trigger_threshold")
        )

        items = self._normalize_items(workload_items)
        total_work = sum(it["work_units"] for it in items)

        # Pass 1: bulk processing
        bulk_cleared = 0.0
        bulk_touched = 0
        tail_queue: list[tuple[dict[str, Any], float]] = []
        max_after_bulk = 0.0

        for it in items:
            rem0 = float(it["work_units"])
            if rem0 <= 0.0:
                continue
            rem1 = self._step_residual(it, rem0, bulk)
            cleared1 = rem0 - rem1
            if cleared1 > 0.0:
                bulk_touched += 1
            bulk_cleared += cleared1
            if rem1 > max_after_bulk:
                max_after_bulk = rem1
            if rem1 > trig:
                tail_queue.append((it, rem1))

        bulk_overhead_ms = (
            bulk.fixed_overhead_ms + bulk_touched * bulk.per_item_overhead_ms
            if bulk_touched > 0
            else 0.0
        )
        bulk_latency_ms = (bulk_cleared / bulk.throughput_rate) + bulk_overhead_ms

        # Conditional Pass 2: triggered only if residual exceeds trigger threshold and SLA cap
        cleanup_triggered = bool(tail_queue) and (max_after_bulk > cap + 1e-9 or max_after_bulk > trig)
        cleanup_cleared = 0.0
        cleanup_touched = 0
        final_residuals: list[float] = []

        if cleanup_triggered:
            switching_cost_paid = sw_cost + len(tail_queue) * handoff_ms
            for it, rem1 in tail_queue:
                rem2 = self._step_residual(it, rem1, cleanup)
                cleared2 = rem1 - rem2
                if cleared2 > 0.0:
                    cleanup_touched += 1
                cleanup_cleared += cleared2
                final_residuals.append(rem2)
            cleanup_overhead_ms = (
                cleanup.fixed_overhead_ms + cleanup_touched * cleanup.per_item_overhead_ms
                if cleanup_touched > 0
                else 0.0
            )
            cleanup_latency_ms = (cleanup_cleared / cleanup.throughput_rate) + cleanup_overhead_ms
        else:
            switching_cost_paid = 0.0
            cleanup_latency_ms = 0.0
            final_residuals = [rem1 for _, rem1 in tail_queue]

        max_residual = max(final_residuals) if final_residuals else 0.0
        total_residual = sum(final_residuals)
        total_latency_ms = bulk_latency_ms + switching_cost_paid + cleanup_latency_ms
        admissible = max_residual <= cap + 1e-9

        return {
            "plan_type": "pair",
            "units": [bulk.unit_id, cleanup.unit_id] if cleanup_triggered else [bulk.unit_id],
            "pair_ids": [bulk.unit_id, cleanup.unit_id],
            "admissible": admissible,
            "total_work": total_work,
            "bulk_cleared_work": bulk_cleared,
            "cleanup_cleared_work": cleanup_cleared,
            "total_residual": total_residual,
            "max_residual": max_residual,
            "bulk_work_share": (bulk_cleared / total_work) if total_work > 0.0 else 1.0,
            "tail_work_share": (cleanup_cleared / total_work) if total_work > 0.0 else 0.0,
            "cleanup_triggered": cleanup_triggered,
            "tail_item_count": len(tail_queue),
            "switching_cost_ms": switching_cost_paid,
            "bulk_latency_ms": bulk_latency_ms,
            "cleanup_latency_ms": cleanup_latency_ms,
            "total_latency_ms": total_latency_ms,
        }

    def size(
        self,
        workload_items: Sequence[Mapping[str, Any]],
        units: Sequence[ExecutionUnitSpec | Mapping[str, Any]],
        *,
        sla_cap: float | None = None,
        switch_cost_ms: float | None = None,
        handoff_per_item_ms: float | None = None,
        cleanup_trigger_threshold: float | None = None,
    ) -> dict[str, Any]:
        parsed_units = [ExecutionUnitSpec.from_obj(u) for u in units]
        if not parsed_units:
            raise ValueError("units must be non-empty")

        single_plans = [
            self.evaluate_single_unit(u, workload_items, sla_cap=sla_cap)
            for u in parsed_units
        ]
        pair_plans: list[dict[str, Any]] = []
        for bulk in parsed_units:
            if bulk.role == "cleanup":
                continue
            for cleanup in parsed_units:
                if cleanup.unit_id == bulk.unit_id or cleanup.role == "bulk":
                    continue
                pair_plans.append(
                    self.evaluate_pair(
                        bulk,
                        cleanup,
                        workload_items,
                        sla_cap=sla_cap,
                        switch_cost_ms=switch_cost_ms,
                        handoff_per_item_ms=handoff_per_item_ms,
                        cleanup_trigger_threshold=cleanup_trigger_threshold,
                    )
                )

        sort_key = lambda p: (p["total_latency_ms"], p["max_residual"], tuple(p["units"]))
        admissible_singles = sorted((p for p in single_plans if p["admissible"]), key=sort_key)
        admissible_pairs = sorted((p for p in pair_plans if p["admissible"]), key=sort_key)
        all_admissible = sorted(admissible_singles + admissible_pairs, key=sort_key)

        best_single = admissible_singles[0] if admissible_singles else None
        best_pair = admissible_pairs[0] if admissible_pairs else None
        recommended = all_admissible[0] if all_admissible else None

        speedup_vs_single: float | None = None
        pair_beats_single = False
        if best_single is not None and best_pair is not None:
            pair_beats_single = best_pair["total_latency_ms"] + 1e-12 < best_single["total_latency_ms"]
            if best_pair["total_latency_ms"] > 0.0:
                speedup_vs_single = best_single["total_latency_ms"] / best_pair["total_latency_ms"]
        elif best_pair is not None and best_single is None:
            pair_beats_single = True

        return {
            "status": "ok" if recommended is not None else "infeasible_sla_cap",
            "recommended": recommended,
            "best_single_unit": best_single,
            "best_pair": best_pair,
            "pair_beats_single": pair_beats_single,
            "speedup_vs_best_single": speedup_vs_single,
            "single_plans": single_plans,
            "pair_plans": pair_plans,
            "admissible_plans": all_admissible,
        }


__all__ = [
    "CoarseFinePairSizer",
    "ExecutionUnitSpec",
]
