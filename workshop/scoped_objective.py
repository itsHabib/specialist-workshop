"""Stage-scoped objective auditor, constrained skeleton chain ranker, and bounded unit sizer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
import math
from typing import Any, Sequence


def _ensure_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def audit_objective_scope_leakage(
    records: Sequence[dict[str, Any]],
    *,
    current_stage: str | None = None,
) -> dict[str, Any]:
    """Detect stage objectives that penalize residual work on nodes owned by another stage."""
    offending: list[dict[str, Any]] = []
    total_leaked = 0

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            continue
        if rec.get("in_scope_filtered") is True:
            continue

        active_stage = rec.get("current_stage")
        if active_stage is None:
            active_stage = rec.get("stage_name")
        if active_stage is None:
            active_stage = current_stage

        nodes = rec.get("objective_nodes")
        if nodes is None:
            nodes = rec.get("target_nodes")
        if not isinstance(nodes, (list, tuple)):
            continue

        leaked_nodes: list[dict[str, Any]] = []
        if active_stage is None:
            penalized_owned: list[tuple[dict[str, Any], str]] = []
            distinct_owners: set[str] = set()
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                owner = (
                    node.get("node_owner_stage")
                    if "node_owner_stage" in node
                    else node.get("owner_stage")
                )
                penalty_applied = node.get("residual_penalty_applied", True)
                if owner is not None and (penalty_applied is not False):
                    owner_s = str(owner)
                    distinct_owners.add(owner_s)
                    penalized_owned.append((node, owner_s))
            if len(distinct_owners) >= 2:
                for node, owner_s in penalized_owned:
                    leaked_nodes.append(
                        {
                            "node_id": node.get("node_id"),
                            "node_owner_stage": owner_s,
                            "active_stage": None,
                        }
                    )
        else:
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                owner = (
                    node.get("node_owner_stage")
                    if "node_owner_stage" in node
                    else node.get("owner_stage")
                )
                penalty_applied = node.get("residual_penalty_applied", True)
                if (
                    owner is not None
                    and str(owner) != str(active_stage)
                    and (penalty_applied is not False)
                ):
                    leaked_nodes.append(
                        {
                            "node_id": node.get("node_id"),
                            "node_owner_stage": str(owner),
                            "active_stage": str(active_stage),
                        }
                    )

        if leaked_nodes:
            total_leaked += len(leaked_nodes)
            offending.append(
                {
                    "record_idx": idx,
                    "case_id": rec.get("case_id"),
                    "active_stage": str(active_stage) if active_stage is not None else None,
                    "leaked_nodes": leaked_nodes,
                }
            )

    return {
        "passed": len(offending) == 0,
        "leaked_node_count": total_leaked,
        "offending_records": offending,
        "remediation": (
            "Filter objective_nodes/target_nodes strictly to node_owner_stage == current_stage "
            "(or set in_scope_filtered=True / residual_penalty_applied=False on foreign nodes) "
            "before scoring stage chains."
        ),
    }


@dataclass(frozen=True)
class CandidateProfile:
    """Execution profile for coarse-to-fine stage chain ranking."""

    profile_id: str
    granularity_floor: float
    throughput_rate: float
    per_step_overhead_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.profile_id or not isinstance(self.profile_id, str):
            raise ValueError("profile_id must be a non-empty string")
        _ensure_finite_number(self.granularity_floor, "granularity_floor")
        rate = _ensure_finite_number(self.throughput_rate, "throughput_rate")
        if rate <= 0.0:
            raise ValueError(f"throughput_rate must be > 0, got {rate!r}")
        overhead = _ensure_finite_number(self.per_step_overhead_ms, "per_step_overhead_ms")
        if overhead < 0.0:
            raise ValueError(f"per_step_overhead_ms must be >= 0, got {overhead!r}")

    @classmethod
    def from_obj(cls, raw: "CandidateProfile | dict[str, Any]") -> "CandidateProfile":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            raise TypeError(f"unsupported profile type: {type(raw).__name__}")
        return cls(
            profile_id=str(raw["profile_id"]),
            granularity_floor=float(raw["granularity_floor"]),
            throughput_rate=float(raw["throughput_rate"]),
            per_step_overhead_ms=float(raw.get("per_step_overhead_ms", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _dominates(a: dict[str, Any], b: dict[str, Any], tol: float = 1e-12) -> bool:
    """Return True iff chain `a` Pareto-dominates chain `b` on (total_latency, max_in_scope_residual, step_count)."""
    a_lat = float(a["total_latency"])
    b_lat = float(b["total_latency"])
    a_res = float(a["max_in_scope_residual"])
    b_res = float(b["max_in_scope_residual"])
    a_steps = int(a["step_count"])
    b_steps = int(b["step_count"])

    no_worse = (a_lat <= b_lat + tol) and (a_res <= b_res + tol) and (a_steps <= b_steps)
    strictly_better = (a_lat < b_lat - tol) or (a_res < b_res - tol) or (a_steps < b_steps)
    return no_worse and strictly_better


class ScopedChainRanker:
    """Stage-scoped coarse-to-fine skeleton chain ranker with discrete changeover cost and Pareto frontier."""

    def __init__(
        self,
        *,
        downstream_capacity: float | None = None,
        switch_cost: float = 0.0,
        max_steps: int = 3,
    ) -> None:
        if downstream_capacity is not None:
            cap = _ensure_finite_number(downstream_capacity, "downstream_capacity")
            if cap < 0.0:
                raise ValueError("downstream_capacity must be >= 0")
        sc = _ensure_finite_number(switch_cost, "switch_cost")
        if sc < 0.0:
            raise ValueError("switch_cost must be >= 0")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be an int >= 1")
        self.downstream_capacity = downstream_capacity
        self.switch_cost = float(sc)
        self.max_steps = int(max_steps)

    @staticmethod
    def _simulate_chain(
        chain: tuple[CandidateProfile, ...],
        in_scope_nodes: list[dict[str, Any]],
        downstream_capacity: float,
        switch_cost: float,
    ) -> dict[str, Any]:
        initial_work: dict[str, float] = {}
        remaining: dict[str, float] = {}
        for idx, node in enumerate(in_scope_nodes):
            nid = str(node.get("node_id", f"node-{idx}"))
            work = _ensure_finite_number(node.get("work_units", 0.0), f"work_units[{nid}]")
            if work < 0.0:
                raise ValueError(f"work_units must be >= 0 for node {nid!r}")
            initial_work[nid] = work
            remaining[nid] = work

        processing_latency = 0.0
        step_overhead_latency = 0.0
        step_breakdown: list[dict[str, Any]] = []

        for prof in chain:
            step_cleared = 0.0
            for idx, node in enumerate(in_scope_nodes):
                nid = str(node.get("node_id", f"node-{idx}"))
                cur_rem = remaining[nid]
                if cur_rem <= 0.0:
                    continue

                unhandled_map = node.get("unhandled_fraction_by_profile")
                if isinstance(unhandled_map, dict) and prof.profile_id in unhandled_map:
                    frac = _ensure_finite_number(
                        unhandled_map[prof.profile_id],
                        f"unhandled_fraction_by_profile[{nid}][{prof.profile_id}]",
                    )
                    frac = max(0.0, min(1.0, frac))
                    target_rem = initial_work[nid] * frac
                else:
                    req_gran = _ensure_finite_number(
                        node.get("required_granularity", 0.0),
                        f"required_granularity[{nid}]",
                    )
                    target_rem = 0.0 if req_gran >= prof.granularity_floor else cur_rem

                new_rem = min(cur_rem, target_rem)
                cleared = cur_rem - new_rem
                remaining[nid] = new_rem
                step_cleared += cleared

            step_proc_lat = step_cleared / prof.throughput_rate
            processing_latency += step_proc_lat
            step_overhead_latency += prof.per_step_overhead_ms
            step_breakdown.append(
                {
                    "profile_id": prof.profile_id,
                    "work_cleared": step_cleared,
                    "processing_latency": step_proc_lat,
                    "per_step_overhead_ms": prof.per_step_overhead_ms,
                }
            )

        step_count = len(chain)
        changeover_latency = step_count * switch_cost
        total_latency = processing_latency + changeover_latency + step_overhead_latency

        if remaining:
            bottleneck_node_id = max(remaining, key=lambda nid: (remaining[nid], nid))
            max_in_scope_residual = remaining[bottleneck_node_id]
            total_in_scope_residual = sum(remaining.values())
        else:
            bottleneck_node_id = None
            max_in_scope_residual = 0.0
            total_in_scope_residual = 0.0

        admissible = max_in_scope_residual <= (downstream_capacity + 1e-9)
        return {
            "profile_chain": [p.profile_id for p in chain],
            "step_count": step_count,
            "processing_latency": processing_latency,
            "changeover_latency": changeover_latency,
            "step_overhead_latency": step_overhead_latency,
            "total_latency": total_latency,
            "max_in_scope_residual": max_in_scope_residual,
            "total_in_scope_residual": total_in_scope_residual,
            "bottleneck_node_id": bottleneck_node_id,
            "admissible": admissible,
            "steps": step_breakdown,
            "node_residuals": dict(remaining),
        }

    def rank(
        self,
        workload_nodes: Sequence[dict[str, Any]],
        current_stage: str,
        candidate_profiles: Sequence[CandidateProfile | dict[str, Any]],
        downstream_capacity: float | None = None,
        switch_cost: float | None = None,
        max_steps: int | None = None,
    ) -> dict[str, Any]:
        cap = self.downstream_capacity if downstream_capacity is None else downstream_capacity
        if cap is None:
            raise ValueError("downstream_capacity must be provided")
        cap_val = _ensure_finite_number(cap, "downstream_capacity")
        if cap_val < 0.0:
            raise ValueError("downstream_capacity must be >= 0")

        sc_val = self.switch_cost if switch_cost is None else _ensure_finite_number(switch_cost, "switch_cost")
        if sc_val < 0.0:
            raise ValueError("switch_cost must be >= 0")

        steps_limit = self.max_steps if max_steps is None else max_steps
        if isinstance(steps_limit, bool) or not isinstance(steps_limit, int) or steps_limit < 1:
            raise ValueError("max_steps must be an int >= 1")

        profiles = [CandidateProfile.from_obj(p) for p in candidate_profiles]
        if not profiles:
            raise ValueError("candidate_profiles must be non-empty")

        # Deduplicate by profile_id preserving first occurrence and sort coarse-to-fine
        seen_ids: set[str] = set()
        unique_profiles: list[CandidateProfile] = []
        for p in profiles:
            if p.profile_id not in seen_ids:
                seen_ids.add(p.profile_id)
                unique_profiles.append(p)
        ordered_profiles = sorted(
            unique_profiles,
            key=lambda p: (-p.granularity_floor, -p.throughput_rate, p.profile_id),
        )

        in_scope_nodes: list[dict[str, Any]] = []
        seen_in_scope_ids: set[str] = set()
        out_of_scope_ignored_count = 0
        for node in workload_nodes:
            owner = node.get("node_owner_stage")
            if owner is None:
                owner = node.get("owner_stage", current_stage)
            if str(owner) == str(current_stage):
                raw_nid = node.get("node_id")
                if raw_nid is not None:
                    nid = str(raw_nid)
                    if nid in seen_in_scope_ids:
                        raise ValueError(f"duplicate node_id in in_scope_nodes: {nid!r}")
                    seen_in_scope_ids.add(nid)
                in_scope_nodes.append(dict(node))
            else:
                out_of_scope_ignored_count += 1

        if len(in_scope_nodes) == 0:
            noop_chain = {
                "profile_chain": [],
                "step_count": 0,
                "processing_latency": 0.0,
                "changeover_latency": 0.0,
                "step_overhead_latency": 0.0,
                "total_latency": 0.0,
                "max_in_scope_residual": 0.0,
                "total_in_scope_residual": 0.0,
                "bottleneck_node_id": None,
                "admissible": True,
                "steps": [],
                "node_residuals": {},
            }
            return {
                "status": "ok",
                "current_stage": str(current_stage),
                "in_scope_node_count": 0,
                "out_of_scope_ignored_count": out_of_scope_ignored_count,
                "downstream_capacity": cap_val,
                "best_chain": noop_chain,
                "pareto_frontier": [noop_chain],
                "admissible_chains": [noop_chain],
                "evaluated_chains": [noop_chain],
                "bottleneck_node_id": None,
                "min_achievable_residual": 0.0,
            }

        evaluated_chains: list[dict[str, Any]] = []
        upper_k = min(steps_limit, len(ordered_profiles))
        for k in range(1, upper_k + 1):
            for chain in combinations(ordered_profiles, k):
                evaluated_chains.append(
                    self._simulate_chain(chain, in_scope_nodes, cap_val, sc_val)
                )

        admissible_chains = [c for c in evaluated_chains if c["admissible"]]
        if not admissible_chains:
            worst_best = min(
                evaluated_chains,
                key=lambda c: (c["max_in_scope_residual"], c["total_latency"], c["step_count"]),
            )
            return {
                "status": "infeasible_residual_cap",
                "current_stage": str(current_stage),
                "in_scope_node_count": len(in_scope_nodes),
                "out_of_scope_ignored_count": out_of_scope_ignored_count,
                "downstream_capacity": cap_val,
                "best_chain": None,
                "pareto_frontier": [],
                "admissible_chains": [],
                "evaluated_chains": evaluated_chains,
                "bottleneck_node_id": worst_best["bottleneck_node_id"],
                "min_achievable_residual": worst_best["max_in_scope_residual"],
            }

        pareto_frontier: list[dict[str, Any]] = []
        for cand in admissible_chains:
            if not any(_dominates(other, cand) for other in admissible_chains if other is not cand):
                pareto_frontier.append(cand)

        sort_key = lambda c: (c["total_latency"], c["max_in_scope_residual"], c["step_count"], c["profile_chain"])
        pareto_frontier.sort(key=sort_key)
        admissible_chains.sort(key=sort_key)

        return {
            "status": "ok",
            "current_stage": str(current_stage),
            "in_scope_node_count": len(in_scope_nodes),
            "out_of_scope_ignored_count": out_of_scope_ignored_count,
            "downstream_capacity": cap_val,
            "best_chain": pareto_frontier[0],
            "pareto_frontier": pareto_frontier,
            "admissible_chains": admissible_chains,
            "evaluated_chains": evaluated_chains,
            "bottleneck_node_id": pareto_frontier[0]["bottleneck_node_id"],
            "min_achievable_residual": min(c["max_in_scope_residual"] for c in admissible_chains),
        }


class FrictionDominanceGuard:
    """Rejects unit allocations where round-trip overhead consumes too much expected gain."""

    def __init__(self, max_overhead_ratio: float = 0.25) -> None:
        ratio = _ensure_finite_number(max_overhead_ratio, "max_overhead_ratio")
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"max_overhead_ratio must be in (0, 1], got {ratio!r}")
        self.max_overhead_ratio = ratio

    def evaluate(
        self,
        expected_unit_gain: float,
        round_trip_overhead: float,
    ) -> dict[str, Any]:
        gain = _ensure_finite_number(expected_unit_gain, "expected_unit_gain")
        overhead = _ensure_finite_number(round_trip_overhead, "round_trip_overhead")
        if overhead < 0.0:
            raise ValueError(f"round_trip_overhead must be >= 0, got {overhead!r}")

        if gain <= 0.0:
            return {
                "passed": False,
                "code": "FRICTION_DOMINATES_GAIN",
                "overhead_ratio": math.inf,
                "max_overhead_ratio": self.max_overhead_ratio,
                "net_unit_gain": gain - overhead,
                "reason": "expected_unit_gain <= 0",
            }

        overhead_ratio = overhead / gain
        if overhead_ratio > self.max_overhead_ratio:
            return {
                "passed": False,
                "code": "FRICTION_DOMINATES_GAIN",
                "overhead_ratio": overhead_ratio,
                "max_overhead_ratio": self.max_overhead_ratio,
                "net_unit_gain": gain - overhead,
                "reason": (
                    f"round_trip_overhead / expected_unit_gain = {overhead_ratio:.4f} "
                    f"> {self.max_overhead_ratio:.4f}"
                ),
            }

        return {
            "passed": True,
            "code": None,
            "overhead_ratio": overhead_ratio,
            "max_overhead_ratio": self.max_overhead_ratio,
            "net_unit_gain": gain - overhead,
            "reason": None,
        }


class RiskAndFrictionUnitSizer:
    """Bounds cloud worker / task-slot allocations by cost floor, tail-risk cap, and overhead dominance."""

    def __init__(
        self,
        max_units: int,
        unit_cost_floor: float,
        max_overhead_ratio: float = 0.25,
    ) -> None:
        if isinstance(max_units, bool) or not isinstance(max_units, int) or max_units < 1:
            raise ValueError(f"max_units must be an int >= 1, got {max_units!r}")
        floor_val = _ensure_finite_number(unit_cost_floor, "unit_cost_floor")
        if floor_val <= 0.0:
            raise ValueError(f"unit_cost_floor must be > 0, got {floor_val!r}")
        ratio_val = _ensure_finite_number(max_overhead_ratio, "max_overhead_ratio")
        if not (0.0 < ratio_val <= 1.0):
            raise ValueError(f"max_overhead_ratio must be in (0, 1], got {ratio_val!r}")

        self.max_units = int(max_units)
        self.unit_cost_floor = floor_val
        self.max_overhead_ratio = ratio_val
        self.friction_guard = FrictionDominanceGuard(max_overhead_ratio=ratio_val)

    def size(
        self,
        budget: float,
        risk_cap: float,
        unit_cost: float,
        worst_case_unit_loss: float,
        expected_unit_gain: float,
        round_trip_overhead: float,
    ) -> dict[str, Any]:
        budget_val = _ensure_finite_number(budget, "budget")
        risk_val = _ensure_finite_number(risk_cap, "risk_cap")
        cost_val = _ensure_finite_number(unit_cost, "unit_cost")
        loss_val = _ensure_finite_number(worst_case_unit_loss, "worst_case_unit_loss")

        if budget_val < 0.0:
            raise ValueError(f"budget must be >= 0, got {budget_val!r}")
        if risk_val < 0.0:
            raise ValueError(f"risk_cap must be >= 0, got {risk_val!r}")
        if cost_val < 0.0:
            raise ValueError(f"unit_cost must be >= 0, got {cost_val!r}")
        if loss_val <= 0.0:
            raise ValueError(f"worst_case_unit_loss must be > 0, got {loss_val!r}")

        guard_res = self.friction_guard.evaluate(expected_unit_gain, round_trip_overhead)
        if not guard_res["passed"]:
            return {
                "units": 0,
                "rejected": True,
                "binding_constraint": "friction_dominance_guard",
                "code": guard_res["code"],
                "net_expected_gain": 0.0,
                "overhead_ratio": guard_res["overhead_ratio"],
                "budget_bound": None,
                "risk_bound": None,
                "effective_unit_cost": max(cost_val, self.unit_cost_floor),
                "max_units": self.max_units,
            }

        effective_unit_cost = max(cost_val, self.unit_cost_floor)
        budget_bound = math.floor(budget_val / effective_unit_cost)
        risk_bound = math.floor(risk_val / loss_val)
        units = max(0, min(self.max_units, budget_bound, risk_bound))

        if units == 0:
            binding_constraint = "zero_capacity"
        elif risk_bound < budget_bound and risk_bound < self.max_units:
            binding_constraint = "tail_risk_cap"
        elif budget_bound < self.max_units and budget_bound <= risk_bound:
            binding_constraint = "budget_with_floor"
        elif self.max_units <= budget_bound and self.max_units <= risk_bound:
            binding_constraint = "max_units_cap"
        else:
            binding_constraint = "tail_risk_cap"

        net_expected_gain = units * guard_res["net_unit_gain"]
        return {
            "units": units,
            "rejected": False,
            "binding_constraint": binding_constraint,
            "code": None,
            "net_expected_gain": net_expected_gain,
            "overhead_ratio": guard_res["overhead_ratio"],
            "budget_bound": budget_bound,
            "risk_bound": risk_bound,
            "effective_unit_cost": effective_unit_cost,
            "max_units": self.max_units,
        }
