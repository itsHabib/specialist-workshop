"""Adjacent-connector bottleneck propagation, coupled single-vs-split sizing, and veto decomposition."""

from __future__ import annotations

from collections import defaultdict, deque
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


def _non_negative_or_pos_inf(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    fval = float(value)
    if math.isnan(fval) or fval < 0.0:
        raise ValueError(f"{name} must be >= 0 (or +inf), got {value!r}")
    return fval


@dataclass(frozen=True)
class WorkerEnvelopeSpec:
    """Worker or kernel unit capacity, bottleneck tolerance, and span reach envelope."""

    unit_id: str
    capacity_size: float
    throughput_rate: float
    max_span_supported: float
    fixed_overhead_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.unit_id or not isinstance(self.unit_id, str):
            raise ValueError("unit_id must be a non-empty string")
        cap = _finite_float(self.capacity_size, "capacity_size")
        rate = _finite_float(self.throughput_rate, "throughput_rate")
        span = _non_negative_float(self.max_span_supported, "max_span_supported")
        _non_negative_float(self.fixed_overhead_ms, "fixed_overhead_ms")
        if cap <= 0.0:
            raise ValueError("capacity_size must be > 0")
        if rate <= 0.0:
            raise ValueError("throughput_rate must be > 0")
        if span < 0.0:
            raise ValueError("max_span_supported must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CoupledBottleneckPropagator:
    """Propagates tightest bottleneck bounds from adjacent connector nodes across components.

    In operator graphs where narrow bottlenecks live on adjacent connector nodes rather
    than inside primary operator attributes, inspecting intra-node attributes alone misses
    constraining bounds. This propagator joins adjacent inbound/concave connectors onto
    primary nodes and propagates the minimum bottleneck bound across each connected
    cohesion component.
    """

    def propagate(
        self,
        primary_nodes: Sequence[Mapping[str, Any]],
        connector_nodes: Sequence[Mapping[str, Any]] = (),
        adjacency_edges: Sequence[tuple[str, str]] = (),
        cohesion_edges: Sequence[tuple[str, str]] = (),
        *,
        bottleneck_slack: float = 0.0,
    ) -> dict[str, dict[str, Any]]:
        slack = _non_negative_float(bottleneck_slack, "bottleneck_slack")
        prim_by_id: dict[str, dict[str, Any]] = {}
        for idx, raw in enumerate(primary_nodes):
            nid = str(raw.get("node_id") or f"node-{idx}")
            if nid in prim_by_id:
                raise ValueError(f"duplicate primary node_id {nid!r}")
            own = raw.get("own_max_capacity")
            own_val = (
                _non_negative_or_pos_inf(own, f"own_max_capacity[{nid!r}]")
                if own is not None
                else float("inf")
            )
            prim_by_id[nid] = {
                "node_id": nid,
                "own_max_capacity": own_val,
                "required_span": _non_negative_float(raw.get("required_span", 0.0), f"required_span[{nid!r}]"),
                "work_units": _non_negative_float(raw.get("work_units", 1.0), f"work_units[{nid!r}]"),
            }

        conn_bound_by_id: dict[str, float] = {}
        for idx, raw in enumerate(connector_nodes):
            cid = str(raw.get("connector_id") or raw.get("node_id") or f"conn-{idx}")
            # Sign-verified constraining flag: outward orientation dot product < 0 means constraining
            outward_dot = raw.get("outward_dot")
            is_constraining = bool(raw.get("is_constraining", True))
            if outward_dot is not None:
                is_constraining = _finite_float(outward_dot, f"outward_dot[{cid!r}]") < 0.0
            if not is_constraining:
                continue
            limit = _non_negative_float(raw["max_capacity"], f"max_capacity[{cid!r}]") + slack
            conn_bound_by_id[cid] = min(conn_bound_by_id.get(cid, float("inf")), limit)

        local_bound: dict[str, float] = {
            nid: info["own_max_capacity"] for nid, info in prim_by_id.items()
        }
        constraining_connectors: dict[str, list[str]] = defaultdict(list)

        for u_raw, v_raw in adjacency_edges:
            u, v = str(u_raw), str(v_raw)
            if u in prim_by_id and v in conn_bound_by_id:
                local_bound[u] = min(local_bound[u], conn_bound_by_id[v])
                constraining_connectors[u].append(v)
            elif v in prim_by_id and u in conn_bound_by_id:
                local_bound[v] = min(local_bound[v], conn_bound_by_id[u])
                constraining_connectors[v].append(u)

        # Propagate tightest bound across connected cohesion loops
        cohesion_adj: dict[str, list[str]] = {nid: [] for nid in prim_by_id}
        for u_raw, v_raw in cohesion_edges:
            u, v = str(u_raw), str(v_raw)
            if u in cohesion_adj and v in cohesion_adj and u != v:
                cohesion_adj[u].append(v)
                cohesion_adj[v].append(u)

        visited: set[str] = set()
        result: dict[str, dict[str, Any]] = {}
        comp_idx = 0
        for root in sorted(prim_by_id.keys()):
            if root in visited:
                continue
            comp: list[str] = []
            q = deque([root])
            visited.add(root)
            while q:
                cur = q.popleft()
                comp.append(cur)
                for nxt in sorted(cohesion_adj[cur]):
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            comp_sorted = sorted(comp)
            comp_min = min(local_bound[n] for n in comp_sorted)
            comp_max_span = max(prim_by_id[n]["required_span"] for n in comp_sorted)
            cid_label = f"component-{comp_idx}"
            comp_idx += 1
            for n in comp_sorted:
                result[n] = {
                    "node_id": n,
                    "component_id": cid_label,
                    "own_max_capacity": prim_by_id[n]["own_max_capacity"],
                    "local_max_capacity": local_bound[n],
                    "effective_max_capacity": comp_min,
                    "component_required_span": comp_max_span,
                    "constraining_connectors": sorted(set(constraining_connectors[n])),
                }
        return result


class CoupledSingleVsSplitSelector:
    """Chooses coupled single-unit downsizing vs. forced two-pass split under seam penalties.

    When switching + seam-mismatch penalty dominates marginal throughput slowdown,
    coupled single-unit downsizing wins whenever at least one unit satisfies BOTH
    {capacity_size <= effective_max_capacity} AND {max_span_supported >= required_span}.
    A two-pass (bulk + narrow cleanup) split is emitted ONLY when that coupled
    intersection is empty or when single-pass runtime exceeds two-pass runtime + seam penalty.
    """

    def __init__(self, *, switch_and_seam_penalty_ms: float = 60_000.0) -> None:
        self.switch_and_seam_penalty_ms = _non_negative_float(
            switch_and_seam_penalty_ms, "switch_and_seam_penalty_ms"
        )

    def select(
        self,
        *,
        work_units: float,
        bottleneck_work_units: float,
        effective_max_capacity: float,
        required_span: float,
        bottleneck_required_span: float | None = None,
        candidate_units: Sequence[WorkerEnvelopeSpec | Mapping[str, Any]],
    ) -> dict[str, Any]:
        total_work = _non_negative_float(work_units, "work_units")
        b_work = min(total_work, _non_negative_float(bottleneck_work_units, "bottleneck_work_units"))
        max_cap = _non_negative_or_pos_inf(effective_max_capacity, "effective_max_capacity")
        req_span = _non_negative_float(required_span, "required_span")
        b_span = (
            _non_negative_float(bottleneck_required_span, "bottleneck_required_span")
            if bottleneck_required_span is not None
            else req_span
        )

        units = [
            u if isinstance(u, WorkerEnvelopeSpec) else WorkerEnvelopeSpec(**dict(u))
            for u in candidate_units
        ]
        if not units:
            raise ValueError("candidate_units must be non-empty")

        coupled_feasible = [
            u
            for u in units
            if u.capacity_size <= max_cap + 1e-12 and u.max_span_supported + 1e-12 >= req_span
        ]

        best_single: tuple[float, float, WorkerEnvelopeSpec] | None = None
        for u in coupled_feasible:
            cost_ms = u.fixed_overhead_ms + (total_work / u.throughput_rate) * 1000.0
            key = (cost_ms, -u.capacity_size)
            if best_single is None or (key[0], key[1], u.unit_id) < (
                best_single[0],
                best_single[1],
                best_single[2].unit_id,
            ):
                best_single = (cost_ms, -u.capacity_size, u)

        bulk_candidates = [u for u in units if u.max_span_supported + 1e-12 >= req_span]
        cleanup_candidates = [
            u
            for u in units
            if u.capacity_size <= max_cap + 1e-12 and u.max_span_supported + 1e-12 >= b_span
        ]

        best_pair: tuple[float, WorkerEnvelopeSpec, WorkerEnvelopeSpec] | None = None
        if b_work > 0.0 and bulk_candidates and cleanup_candidates:
            for bulk in bulk_candidates:
                if bulk.capacity_size <= max_cap + 1e-12:
                    continue
                for clean in cleanup_candidates:
                    pair_ms = (
                        bulk.fixed_overhead_ms
                        + (total_work / bulk.throughput_rate) * 1000.0
                        + self.switch_and_seam_penalty_ms
                        + clean.fixed_overhead_ms
                        + (b_work / clean.throughput_rate) * 1000.0
                    )
                    if best_pair is None or (pair_ms, bulk.unit_id, clean.unit_id) < (
                        best_pair[0],
                        best_pair[1].unit_id,
                        best_pair[2].unit_id,
                    ):
                        best_pair = (pair_ms, bulk, clean)

        if best_single is not None and (
            best_pair is None or best_single[0] <= best_pair[0] + 1e-9
        ):
            return {
                "mode": "coupled_single",
                "coupled_intersection_nonempty": True,
                "primary_unit_id": best_single[2].unit_id,
                "cleanup_unit_id": None,
                "total_cost_ms": float(best_single[0]),
            }

        if best_pair is not None:
            return {
                "mode": "two_pass_split",
                "coupled_intersection_nonempty": bool(coupled_feasible),
                "primary_unit_id": best_pair[1].unit_id,
                "cleanup_unit_id": best_pair[2].unit_id,
                "total_cost_ms": float(best_pair[0]),
            }

        return {
            "mode": "infeasible",
            "coupled_intersection_nonempty": False,
            "primary_unit_id": None,
            "cleanup_unit_id": None,
            "total_cost_ms": None,
        }


def decompose_verifier_veto_rate(
    records: Sequence[Mapping[str, Any]],
    *,
    hard_guard_max_false_veto: float = 0.02,
) -> dict[str, Any]:
    """Separates candidate-generator recall misses from conditional verifier false-veto rate.

    Counting unproposed reference options inside a verifier's false-veto rate conflates
    generator recall misses with verifier false positives. Each record provides:
      - weight (optional, default 1.0)
      - oracle_proposed (bool): whether the candidate generator emitted the reference option
      - verifier_passed_oracle (bool): whether the verifier accepted the reference option
        (evaluated only when oracle_proposed is True)
    """
    bar = _non_negative_float(hard_guard_max_false_veto, "hard_guard_max_false_veto")
    if not records:
        raise ValueError("records must be non-empty")

    total_w = 0.0
    proposed_w = 0.0
    unproposed_w = 0.0
    verifier_blocked_proposed_w = 0.0

    for idx, rec in enumerate(records):
        w = _non_negative_float(rec.get("weight", 1.0), f"weight[{idx}]")
        if w <= 0.0:
            continue
        total_w += w
        proposed = bool(rec.get("oracle_proposed", True))
        if not proposed:
            unproposed_w += w
        else:
            proposed_w += w
            if not bool(rec.get("verifier_passed_oracle", False)):
                verifier_blocked_proposed_w += w

    if total_w <= 0.0:
        raise ValueError("sum of positive record weights must be > 0")

    conflated_rate = (unproposed_w + verifier_blocked_proposed_w) / total_w
    generator_miss_rate = unproposed_w / total_w
    conditional_false_veto = (
        verifier_blocked_proposed_w / proposed_w if proposed_w > 0.0 else 0.0
    )

    return {
        "total_weight": float(total_w),
        "generator_miss_rate": float(generator_miss_rate),
        "conflated_wrong_block_rate": float(conflated_rate),
        "conditional_false_veto_rate": float(conditional_false_veto),
        "clears_hard_guard_bar": bool(conditional_false_veto <= bar + 1e-12),
        "hard_guard_bar": float(bar),
    }
