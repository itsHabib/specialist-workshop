"""Decoupled specificity-order subgraph claiming and topological execution-order scheduling."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import heapq
import inspect
import math
from typing import Any, Callable, Mapping, Sequence


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


class DependencyCycleError(ValueError):
    """Raised when claimed subgraphs or scheduled operations form a dependency cycle."""


@dataclass(frozen=True)
class PatternClaimer:
    """Declarative or predicate-driven pattern claimer with decoupled specificity and stage ranks.

    specificity_rank: lower means narrower / more specific invariant (claimed earlier).
        Narrowest invariants use smaller ranks (e.g. 0, 10); general residual handlers use
        larger ranks (e.g. 100, 1000).
    stage_rank: runtime execution stage (e.g. 0 = early pre-pass, 10 = late cleanup).
    """

    claimer_id: str
    specificity_rank: int
    stage_rank: int
    priority_group: int = 0
    cost_weight: float = 0.0
    required_tags: tuple[str, ...] = ()
    node_kind: str | None = None
    match_fn: Callable[..., bool] | None = None
    depends_on_claimers: tuple[str, ...] = ()
    is_residual_handler: bool = False

    def __post_init__(self) -> None:
        if not self.claimer_id or not isinstance(self.claimer_id, str):
            raise ValueError("claimer_id must be a non-empty string")
        if isinstance(self.specificity_rank, bool) or not isinstance(self.specificity_rank, int):
            raise ValueError("specificity_rank must be an int")
        if isinstance(self.stage_rank, bool) or not isinstance(self.stage_rank, int):
            raise ValueError("stage_rank must be an int")
        if isinstance(self.priority_group, bool) or not isinstance(self.priority_group, int):
            raise ValueError("priority_group must be an int")
        _finite_float(self.cost_weight, "cost_weight")

    def matches(self, node: Mapping[str, Any], graph: Mapping[str, Any] | None = None) -> bool:
        if self.node_kind is not None and str(node.get("kind", "")) != self.node_kind:
            return False
        if self.required_tags:
            node_tags = {str(t) for t in (node.get("tags") or ())}
            if not set(self.required_tags).issubset(node_tags):
                return False
        if self.match_fn is not None:
            sig = inspect.signature(self.match_fn)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if has_varargs or len(positional) >= 2:
                return bool(self.match_fn(node, graph))
            return bool(self.match_fn(node))
        return True


@dataclass(frozen=True)
class ClaimedSubgraph:
    """Disjoint claimed node ownership unit with backward stage attribution."""

    op_id: str
    claimer_id: str
    specificity_rank: int
    stage_rank: int
    priority_group: int
    cost_weight: float
    node_ids: tuple[str, ...]
    depends_on: tuple[str, ...] = ()
    claim_order: int = 0
    backward_attribution: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SpecificityClaimPlanner:
    """Claims operator-graph node ownership strictly by specificity_rank, never execution order."""

    def claim(
        self,
        nodes: Sequence[Mapping[str, Any]],
        claimers: Sequence[PatternClaimer],
        edges: Sequence[tuple[str, str]] = (),
    ) -> dict[str, Any]:
        if not claimers:
            raise ValueError("claimers must be non-empty")

        node_map: dict[str, dict[str, Any]] = {}
        node_order: list[str] = []
        for idx, raw_node in enumerate(nodes):
            if not isinstance(raw_node, Mapping):
                raise TypeError(f"nodes[{idx}] must be a mapping")
            nid = str(raw_node.get("node_id") or raw_node.get("id") or f"node-{idx}")
            if nid in node_map:
                raise ValueError(f"duplicate node_id {nid!r}")
            node_map[nid] = dict(raw_node)
            node_map[nid]["node_id"] = nid
            node_order.append(nid)

        claimer_map: dict[str, PatternClaimer] = {}
        for c in claimers:
            if c.claimer_id in claimer_map:
                raise ValueError(f"duplicate claimer_id {c.claimer_id!r}")
            claimer_map[c.claimer_id] = c

        clean_edges: list[tuple[str, str]] = []
        upstream_of: dict[str, list[str]] = defaultdict(list)
        downstream_of: dict[str, list[str]] = defaultdict(list)
        for src, dst in edges:
            s_id, d_id = str(src), str(dst)
            if s_id not in node_map or d_id not in node_map:
                raise ValueError(f"edge ({s_id!r}, {d_id!r}) references unknown node_id")
            if s_id == d_id:
                raise ValueError(f"self-loop edge on node {s_id!r}")
            clean_edges.append((s_id, d_id))
            upstream_of[d_id].append(s_id)
            downstream_of[s_id].append(d_id)

        graph_ctx = {
            "nodes": node_map,
            "edges": clean_edges,
            "upstream_of": dict(upstream_of),
            "downstream_of": dict(downstream_of),
        }

        # Crucial invariant: pattern claiming strictly follows specificity_rank, never stage_rank.
        ordered_claimers = sorted(claimers, key=lambda c: (c.specificity_rank, c.claimer_id))
        execution_ordered = sorted(
            claimers,
            key=lambda c: (c.stage_rank, c.priority_group, -c.cost_weight, c.claimer_id),
        )
        decoupled_order_differs = [c.claimer_id for c in ordered_claimers] != [
            c.claimer_id for c in execution_ordered
        ]

        node_owner: dict[str, str] = {}
        node_claim_meta: dict[str, dict[str, Any]] = {}
        claimed_by_claimer: dict[str, list[str]] = {}

        for claim_idx, claimer in enumerate(ordered_claimers):
            owned_ids: list[str] = []
            for nid in node_order:
                if nid in node_owner:
                    continue
                if claimer.matches(node_map[nid], graph_ctx):
                    node_owner[nid] = claimer.claimer_id
                    owned_ids.append(nid)
                    node_claim_meta[nid] = {
                        "claimer_id": claimer.claimer_id,
                        "specificity_rank": claimer.specificity_rank,
                        "stage_rank": claimer.stage_rank,
                        "claim_order": claim_idx,
                    }
            if owned_ids:
                claimed_by_claimer[claimer.claimer_id] = owned_ids

        # Build backward stage attribution and inter-subgraph DAG dependencies
        claimed_subgraphs: list[ClaimedSubgraph] = []
        for claim_idx, claimer in enumerate(ordered_claimers):
            owned_ids = claimed_by_claimer.get(claimer.claimer_id, [])
            if not owned_ids:
                continue

            deps: set[str] = set()
            for dep_cid in claimer.depends_on_claimers:
                if dep_cid in claimed_by_claimer and dep_cid != claimer.claimer_id:
                    deps.add(dep_cid)

            upstream_links: list[dict[str, Any]] = []
            upstream_claimers: set[str] = set()
            upstream_stages: set[int] = set()
            for nid in owned_ids:
                for up_nid in upstream_of.get(nid, ()):
                    up_owner = node_owner.get(up_nid)
                    if up_owner is not None and up_owner != claimer.claimer_id:
                        deps.add(up_owner)
                        upstream_claimers.add(up_owner)
                        upstream_stages.add(claimer_map[up_owner].stage_rank)
                        upstream_links.append(
                            {
                                "from_node": up_nid,
                                "to_node": nid,
                                "from_claimer": up_owner,
                                "from_stage_rank": claimer_map[up_owner].stage_rank,
                            }
                        )

            node_tags = sorted(
                {str(t) for nid in owned_ids for t in (node_map[nid].get("tags") or ())}
            )
            backward_attr = {
                "claimer_id": claimer.claimer_id,
                "specificity_rank": claimer.specificity_rank,
                "stage_rank": claimer.stage_rank,
                "claim_order": claim_idx,
                "is_residual_handler": claimer.is_residual_handler,
                "owned_node_ids": list(owned_ids),
                "claimed_node_tags": node_tags,
                "upstream_claimers": sorted(upstream_claimers),
                "upstream_stage_ranks": sorted(upstream_stages),
                "upstream_links": upstream_links,
            }
            claimed_subgraphs.append(
                ClaimedSubgraph(
                    op_id=claimer.claimer_id,
                    claimer_id=claimer.claimer_id,
                    specificity_rank=claimer.specificity_rank,
                    stage_rank=claimer.stage_rank,
                    priority_group=claimer.priority_group,
                    cost_weight=float(claimer.cost_weight),
                    node_ids=tuple(owned_ids),
                    depends_on=tuple(sorted(deps)),
                    claim_order=claim_idx,
                    backward_attribution=backward_attr,
                )
            )

        unclaimed_node_ids = [nid for nid in node_order if nid not in node_owner]
        return {
            "claim_sequence": [c.claimer_id for c in ordered_claimers],
            "decoupled_order_differs": decoupled_order_differs,
            "disjoint_verified": sum(len(s.node_ids) for s in claimed_subgraphs) == len(node_owner),
            "node_owner_ledger": node_owner,
            "node_attribution": node_claim_meta,
            "unclaimed_node_ids": unclaimed_node_ids,
            "claimed_subgraphs": claimed_subgraphs,
        }


class TopologicalExecutionSorter:
    """Emits valid topological operation schedule ordered by (stage_rank, priority_group, -cost_weight)."""

    @staticmethod
    def sort(
        operations: Sequence[ClaimedSubgraph | Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        if not operations:
            return []

        op_records: dict[str, dict[str, Any]] = {}
        for idx, raw_op in enumerate(operations):
            if isinstance(raw_op, ClaimedSubgraph):
                rec = raw_op.to_dict()
            elif isinstance(raw_op, Mapping):
                rec = dict(raw_op)
            else:
                raise TypeError(f"operations[{idx}] must be ClaimedSubgraph or mapping")

            op_id = str(rec.get("op_id") or rec.get("claimer_id") or f"op-{idx}")
            if op_id in op_records:
                raise ValueError(f"duplicate op_id {op_id!r}")
            stage_rank = int(rec.get("stage_rank", 0))
            priority_group = int(rec.get("priority_group", 0))
            cost_weight = _finite_float(rec.get("cost_weight", 0.0), f"cost_weight[{op_id!r}]")
            depends_on = tuple(dict.fromkeys(str(d) for d in (rec.get("depends_on") or ())))

            rec["op_id"] = op_id
            rec["stage_rank"] = stage_rank
            rec["priority_group"] = priority_group
            rec["cost_weight"] = cost_weight
            rec["depends_on"] = depends_on
            op_records[op_id] = rec

        indegree: dict[str, int] = {op_id: 0 for op_id in op_records}
        dependents: dict[str, list[str]] = defaultdict(list)
        for op_id, rec in op_records.items():
            for dep in rec["depends_on"]:
                if dep not in op_records:
                    raise ValueError(f"operation {op_id!r} depends on unknown op_id {dep!r}")
                if dep == op_id:
                    raise DependencyCycleError(f"self-dependency cycle on {op_id!r}")
                indegree[op_id] += 1
                dependents[dep].append(op_id)

        heap: list[tuple[int, int, float, str]] = []
        for op_id, deg in indegree.items():
            if deg == 0:
                rec = op_records[op_id]
                heapq.heappush(
                    heap,
                    (rec["stage_rank"], rec["priority_group"], -rec["cost_weight"], op_id),
                )

        scheduled: list[dict[str, Any]] = []
        while heap:
            _, _, _, op_id = heapq.heappop(heap)
            rec = dict(op_records[op_id])
            rec["execution_index"] = len(scheduled)
            scheduled.append(rec)
            for nxt in dependents.get(op_id, ()):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    nxt_rec = op_records[nxt]
                    heapq.heappush(
                        heap,
                        (nxt_rec["stage_rank"], nxt_rec["priority_group"], -nxt_rec["cost_weight"], nxt),
                    )

        if len(scheduled) != len(op_records):
            remaining = sorted(op_id for op_id, deg in indegree.items() if deg > 0)
            raise DependencyCycleError(
                f"dependency cycle prevents topological scheduling across operations: {remaining}"
            )
        return scheduled

    @classmethod
    def plan_and_schedule(
        cls,
        nodes: Sequence[Mapping[str, Any]],
        claimers: Sequence[PatternClaimer],
        edges: Sequence[tuple[str, str]] = (),
    ) -> dict[str, Any]:
        """Run SpecificityClaimPlanner then TopologicalExecutionSorter end-to-end."""
        planner = SpecificityClaimPlanner()
        claim_res = planner.claim(nodes, claimers, edges=edges)
        schedule = cls.sort(claim_res["claimed_subgraphs"])
        return {
            **claim_res,
            "scheduled_operations": schedule,
        }


__all__ = [
    "ClaimedSubgraph",
    "DependencyCycleError",
    "PatternClaimer",
    "SpecificityClaimPlanner",
    "TopologicalExecutionSorter",
]
