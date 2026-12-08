"""Specificity-ordered subgraph claiming with capacity feasibility checking and downstream release."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import inspect
import math
from typing import Any, Callable, Mapping, Sequence

from workshop.claim_dag import (
    ClaimedSubgraph,
    DependencyCycleError,
    PatternClaimer,
    TopologicalExecutionSorter,
)


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _normalize_string_tuple(raw: Any, name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of strings, not a bare string")
    items: list[str] = []
    for idx, item in enumerate(raw):
        text = "" if item is None else str(item).strip()
        if not text:
            raise ValueError(f"{name}[{idx}] must be a non-empty string")
        items.append(text)
    return tuple(items)


@dataclass(frozen=True)
class FeasibilityVerdict:
    """Result of checking runtime operator asset legality for a predicate-matched node."""

    is_feasible: bool
    feasible_asset_ids: tuple[str, ...] = ()
    failure_code: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.is_feasible, bool):
            raise ValueError(f"is_feasible must be a bool, got {self.is_feasible!r}")
        normalized_ids = _normalize_string_tuple(self.feasible_asset_ids, "feasible_asset_ids")
        object.__setattr__(self, "feasible_asset_ids", normalized_ids)
        if not isinstance(self.failure_code, str):
            raise ValueError(f"failure_code must be a str, got {self.failure_code!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce_verdict(raw: Any, claimer_id: str, node_id: str) -> FeasibilityVerdict:
    if isinstance(raw, FeasibilityVerdict):
        return raw
    if isinstance(raw, bool):
        return FeasibilityVerdict(
            is_feasible=raw,
            feasible_asset_ids=(),
            failure_code="" if raw else "no_legal_asset",
        )
    if isinstance(raw, Mapping):
        if "is_feasible" not in raw:
            raise ValueError(
                f"feasibility_fn for {claimer_id!r} on node {node_id!r} returned mapping without 'is_feasible'"
            )
        is_ok = raw["is_feasible"]
        if not isinstance(is_ok, bool):
            raise ValueError(
                f"feasibility_fn for {claimer_id!r} on node {node_id!r} must provide bool 'is_feasible'"
            )
        assets = _normalize_string_tuple(raw.get("feasible_asset_ids"), "feasible_asset_ids")
        code = str(raw.get("failure_code") or ("" if is_ok else "no_legal_asset"))
        return FeasibilityVerdict(
            is_feasible=is_ok,
            feasible_asset_ids=assets,
            failure_code=code,
        )
    raise TypeError(
        f"feasibility_fn for {claimer_id!r} on node {node_id!r} must return "
        f"FeasibilityVerdict, bool, or Mapping, got {type(raw).__name__}"
    )


def _invoke_node_callable(
    fn: Callable[..., Any],
    node: Mapping[str, Any],
    graph: Mapping[str, Any] | None,
) -> Any:
    sig = inspect.signature(fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(positional) >= 2:
        return fn(node, graph)
    return fn(node)


@dataclass(frozen=True)
class FeasibilityAwareClaimer:
    """Specificity-ranked pattern claimer paired with an asset feasibility gate and release policy.

    When ``release_on_infeasible`` is True (default), a node that satisfies ``matches(...)``
    yet fails ``check_feasibility(...)`` is released to lower-specificity fallback claimers
    with full release provenance rather than stranding the node.
    """

    claimer_id: str
    specificity_rank: int
    stage_rank: int
    priority_group: int = 0
    cost_weight: float = 0.0
    required_tags: tuple[str, ...] = ()
    node_kind: str | None = None
    match_fn: Callable[..., bool] | None = None
    feasibility_fn: Callable[..., FeasibilityVerdict | bool | Mapping[str, Any]] | None = None
    release_on_infeasible: bool = True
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
        if not isinstance(self.release_on_infeasible, bool):
            raise ValueError("release_on_infeasible must be a bool")
        if not isinstance(self.is_residual_handler, bool):
            raise ValueError("is_residual_handler must be a bool")
        _finite_float(self.cost_weight, "cost_weight")
        object.__setattr__(
            self,
            "required_tags",
            _normalize_string_tuple(self.required_tags, "required_tags"),
        )
        object.__setattr__(
            self,
            "depends_on_claimers",
            _normalize_string_tuple(self.depends_on_claimers, "depends_on_claimers"),
        )

    @classmethod
    def from_pattern_claimer(
        cls,
        claimer: PatternClaimer,
        *,
        feasibility_fn: Callable[..., FeasibilityVerdict | bool | Mapping[str, Any]] | None = None,
        release_on_infeasible: bool = True,
    ) -> "FeasibilityAwareClaimer":
        """Wrap an existing PatternClaimer with a capacity/asset feasibility check."""
        if not isinstance(claimer, PatternClaimer):
            raise TypeError(f"claimer must be a PatternClaimer, got {type(claimer).__name__}")
        return cls(
            claimer_id=claimer.claimer_id,
            specificity_rank=claimer.specificity_rank,
            stage_rank=claimer.stage_rank,
            priority_group=claimer.priority_group,
            cost_weight=claimer.cost_weight,
            required_tags=tuple(claimer.required_tags),
            node_kind=claimer.node_kind,
            match_fn=claimer.match_fn,
            feasibility_fn=feasibility_fn,
            release_on_infeasible=release_on_infeasible,
            depends_on_claimers=tuple(claimer.depends_on_claimers),
            is_residual_handler=claimer.is_residual_handler,
        )

    def to_pattern_claimer(self) -> PatternClaimer:
        return PatternClaimer(
            claimer_id=self.claimer_id,
            specificity_rank=self.specificity_rank,
            stage_rank=self.stage_rank,
            priority_group=self.priority_group,
            cost_weight=self.cost_weight,
            required_tags=self.required_tags,
            node_kind=self.node_kind,
            match_fn=self.match_fn,
            depends_on_claimers=self.depends_on_claimers,
            is_residual_handler=self.is_residual_handler,
        )

    def matches(self, node: Mapping[str, Any], graph: Mapping[str, Any] | None = None) -> bool:
        if self.node_kind is not None and str(node.get("kind", "")) != self.node_kind:
            return False
        if self.required_tags:
            node_tags = {str(t) for t in (node.get("tags") or ())}
            if not set(self.required_tags).issubset(node_tags):
                return False
        if self.match_fn is not None:
            return bool(_invoke_node_callable(self.match_fn, node, graph))
        return True

    def check_feasibility(
        self,
        node: Mapping[str, Any],
        graph: Mapping[str, Any] | None = None,
    ) -> FeasibilityVerdict:
        if self.feasibility_fn is None:
            return FeasibilityVerdict(is_feasible=True)
        nid = str(node.get("node_id") or node.get("id") or "<node>")
        raw = _invoke_node_callable(self.feasibility_fn, node, graph)
        return _coerce_verdict(raw, self.claimer_id, nid)


TopologicalStageScheduler = TopologicalExecutionSorter


class FeasibilityReleasingClaimPlanner:
    """Claims operator-graph nodes in specificity order while releasing infeasible claims downstream."""

    @staticmethod
    def _normalize_claimers(
        claimers: Sequence[FeasibilityAwareClaimer | PatternClaimer],
    ) -> tuple[list[FeasibilityAwareClaimer], dict[str, FeasibilityAwareClaimer]]:
        if not claimers:
            raise ValueError("claimers must be non-empty")
        normalized: list[FeasibilityAwareClaimer] = []
        by_id: dict[str, FeasibilityAwareClaimer] = {}
        for idx, raw in enumerate(claimers):
            if isinstance(raw, FeasibilityAwareClaimer):
                item = raw
            elif isinstance(raw, PatternClaimer):
                item = FeasibilityAwareClaimer.from_pattern_claimer(raw)
            else:
                raise TypeError(
                    f"claimers[{idx}] must be FeasibilityAwareClaimer or PatternClaimer, "
                    f"got {type(raw).__name__}"
                )
            if item.claimer_id in by_id:
                raise ValueError(f"duplicate claimer_id {item.claimer_id!r}")
            normalized.append(item)
            by_id[item.claimer_id] = item
        return normalized, by_id

    def claim_with_release(
        self,
        nodes: Sequence[Mapping[str, Any]],
        claimers: Sequence[FeasibilityAwareClaimer | PatternClaimer],
        edges: Sequence[tuple[str, str]] = (),
        batch_key: str | None = None,
    ) -> dict[str, Any]:
        """Claim DAG nodes in specificity order, releasing predicate matches that fail feasibility."""
        normalized_claimers, claimer_map = self._normalize_claimers(claimers)
        if batch_key is not None and (not isinstance(batch_key, str) or not batch_key.strip()):
            raise ValueError("batch_key must be None or a non-empty string")

        node_map: dict[str, dict[str, Any]] = {}
        node_order: list[str] = []
        batches: dict[str, list[str]] = defaultdict(list)

        for idx, raw_node in enumerate(nodes):
            if not isinstance(raw_node, Mapping):
                raise TypeError(f"nodes[{idx}] must be a mapping")
            nid = str(raw_node.get("node_id") or raw_node.get("id") or f"node-{idx}")
            if not nid:
                raise ValueError(f"nodes[{idx}] resolved to empty node_id")
            if nid in node_map:
                raise ValueError(f"duplicate node_id {nid!r}")
            copied = dict(raw_node)
            copied["node_id"] = nid
            node_map[nid] = copied
            node_order.append(nid)

            if batch_key is not None:
                raw_bid = copied.get(batch_key)
                bid = "" if raw_bid is None else str(raw_bid).strip()
                if not bid:
                    raise ValueError(f"node {nid!r} is missing non-empty batch_key {batch_key!r}")
                batches[bid].append(nid)
            else:
                batches["__default_batch__"].append(nid)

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

        ordered_claimers = sorted(
            normalized_claimers,
            key=lambda c: (c.specificity_rank, c.claimer_id),
        )
        claim_index_by_id = {c.claimer_id: idx for idx, c in enumerate(ordered_claimers)}
        execution_ordered = sorted(
            normalized_claimers,
            key=lambda c: (c.stage_rank, c.priority_group, -c.cost_weight, c.claimer_id),
        )
        decoupled_order_differs = [c.claimer_id for c in ordered_claimers] != [
            c.claimer_id for c in execution_ordered
        ]

        node_owner: dict[str, str] = {}
        node_claim_meta: dict[str, dict[str, Any]] = {}
        claimed_by_claimer: dict[str, list[str]] = defaultdict(list)
        all_released_attempts: list[dict[str, Any]] = []
        stranded_infeasible: list[dict[str, Any]] = []
        stranded_rejection_traces: dict[str, tuple[dict[str, Any], ...]] = {}
        unclaimed_nodes: list[str] = []

        # Track baseline one-way specificity claiming (first predicate match owns node before asset check).
        one_way_feasible_owner: dict[str, str] = {}

        for nid in node_order:
            node_rec = node_map[nid]
            prior_attempts: list[dict[str, Any]] = []
            matched_any = False
            first_match_checked = False
            committed = False

            for claim_idx, claimer in enumerate(ordered_claimers):
                if not claimer.matches(node_rec, graph_ctx):
                    continue

                matched_any = True
                verdict = claimer.check_feasibility(node_rec, graph_ctx)
                if not first_match_checked:
                    first_match_checked = True
                    if verdict.is_feasible:
                        one_way_feasible_owner[nid] = claimer.claimer_id

                if verdict.is_feasible:
                    released_for_node = tuple(
                        {
                            **attempt,
                            "rescued_by_claimer_id": claimer.claimer_id,
                        }
                        for attempt in prior_attempts
                    )
                    all_released_attempts.extend(released_for_node)
                    node_owner[nid] = claimer.claimer_id
                    claimed_by_claimer[claimer.claimer_id].append(nid)
                    node_claim_meta[nid] = {
                        "claimer_id": claimer.claimer_id,
                        "specificity_rank": claimer.specificity_rank,
                        "stage_rank": claimer.stage_rank,
                        "claim_order": claim_idx,
                        "feasible_asset_ids": verdict.feasible_asset_ids,
                        "rescued_after_release": len(released_for_node) > 0,
                        "released_attempts": released_for_node,
                    }
                    committed = True
                    break

                failure_code = verdict.failure_code or "no_legal_asset"
                attempt_entry = {
                    "node_id": nid,
                    "claimer_id": claimer.claimer_id,
                    "specificity_rank": claimer.specificity_rank,
                    "stage_rank": claimer.stage_rank,
                    "claim_order": claim_idx,
                    "failure_code": failure_code,
                    "released": claimer.release_on_infeasible,
                }
                prior_attempts.append(attempt_entry)
                if not claimer.release_on_infeasible:
                    break

            if not committed:
                if not matched_any:
                    unclaimed_nodes.append(nid)
                else:
                    trace_tuple = tuple(
                        {
                            **attempt,
                            "rescued_by_claimer_id": None,
                        }
                        for attempt in prior_attempts
                    )
                    for item in trace_tuple:
                        if item["released"]:
                            all_released_attempts.append(item)
                    stranded_rejection_traces[nid] = trace_tuple
                    stranded_infeasible.append(
                        {
                            "node_id": nid,
                            "matched_claimer_ids": tuple(a["claimer_id"] for a in trace_tuple),
                            "failure_codes": tuple(a["failure_code"] for a in trace_tuple),
                            "blocked_by_non_releasing_claimer": any(
                                not a["released"] for a in trace_tuple
                            ),
                            "rejection_trace": trace_tuple,
                        }
                    )

        claimed_subgraphs: list[ClaimedSubgraph] = []
        for claimer in ordered_claimers:
            owned_ids = claimed_by_claimer.get(claimer.claimer_id, [])
            if not owned_ids:
                continue

            claim_idx = claim_index_by_id[claimer.claimer_id]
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
            node_releases = tuple(
                attempt
                for nid in owned_ids
                for attempt in node_claim_meta[nid]["released_attempts"]
            )
            feasible_assets_by_node = {
                nid: node_claim_meta[nid]["feasible_asset_ids"] for nid in owned_ids
            }
            backward_attr = {
                "claimer_id": claimer.claimer_id,
                "specificity_rank": claimer.specificity_rank,
                "stage_rank": claimer.stage_rank,
                "claim_order": claim_idx,
                "is_residual_handler": claimer.is_residual_handler,
                "owned_node_ids": list(owned_ids),
                "claimed_node_tags": node_tags,
                "feasible_assets_by_node": feasible_assets_by_node,
                "rescued_node_ids": [
                    nid for nid in owned_ids if node_claim_meta[nid]["rescued_after_release"]
                ],
                "released_attempts": node_releases,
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

        scheduled_operations = TopologicalStageScheduler.sort(claimed_subgraphs)

        total_batches = len(batches)
        one_way_whole_batches_ok = 0
        releasing_whole_batches_ok = 0
        rescued_batch_ids: list[str] = []

        for bid, batch_nids in batches.items():
            one_way_ok = all(nid in one_way_feasible_owner for nid in batch_nids)
            releasing_ok = all(nid in node_owner for nid in batch_nids)
            if one_way_ok:
                one_way_whole_batches_ok += 1
            if releasing_ok:
                releasing_whole_batches_ok += 1
            if releasing_ok and not one_way_ok:
                rescued_batch_ids.append(bid)

        conjunctive_batch_coverage = {
            "batch_key": batch_key,
            "total_batches": total_batches,
            "one_way_whole_batches_ok": one_way_whole_batches_ok,
            "releasing_whole_batches_ok": releasing_whole_batches_ok,
            "rescued_whole_batches": releasing_whole_batches_ok - one_way_whole_batches_ok,
            "rescued_batch_ids": tuple(rescued_batch_ids),
            "one_way_batch_coverage_rate": (
                float(one_way_whole_batches_ok / total_batches) if total_batches > 0 else 0.0
            ),
            "releasing_batch_coverage_rate": (
                float(releasing_whole_batches_ok / total_batches) if total_batches > 0 else 0.0
            ),
            "one_way_feasible_nodes": len(one_way_feasible_owner),
            "releasing_feasible_nodes": len(node_owner),
            "total_nodes": len(node_order),
        }

        rescued_node_ids = tuple(
            nid for nid in node_order if nid in node_claim_meta and node_claim_meta[nid]["rescued_after_release"]
        )
        stranded_tuple = tuple(stranded_infeasible)
        unclaimed_tuple = tuple(unclaimed_nodes)

        return {
            "claim_sequence": [c.claimer_id for c in ordered_claimers],
            "decoupled_order_differs": decoupled_order_differs,
            "disjoint_verified": sum(len(s.node_ids) for s in claimed_subgraphs) == len(node_owner),
            "node_owner_ledger": node_owner,
            "one_way_feasible_owner_ledger": one_way_feasible_owner,
            "node_attribution": node_claim_meta,
            "released_attempts": tuple(all_released_attempts),
            "rescued_node_ids": rescued_node_ids,
            "stranded_infeasible_nodes": stranded_tuple,
            "stranded_infeasible_node_ids": tuple(item["node_id"] for item in stranded_tuple),
            "stranded_rejection_traces": stranded_rejection_traces,
            "unclaimed_nodes": unclaimed_tuple,
            "unclaimed_node_ids": list(unclaimed_nodes),
            "claimed_subgraphs": claimed_subgraphs,
            "scheduled_operations": scheduled_operations,
            "conjunctive_batch_coverage": conjunctive_batch_coverage,
        }

    @classmethod
    def plan_and_schedule(
        cls,
        nodes: Sequence[Mapping[str, Any]],
        claimers: Sequence[FeasibilityAwareClaimer | PatternClaimer],
        edges: Sequence[tuple[str, str]] = (),
        batch_key: str | None = None,
    ) -> dict[str, Any]:
        """Convenience entrypoint running specificity claim-with-release and topological scheduling."""
        return cls().claim_with_release(nodes, claimers, edges=edges, batch_key=batch_key)


class FeasibilityReleasingClaimDAG(FeasibilityReleasingClaimPlanner):
    """Named DAG facade for specificity-order claiming with feasibility-gated fallback release."""


__all__ = [
    "ClaimedSubgraph",
    "DependencyCycleError",
    "FeasibilityAwareClaimer",
    "FeasibilityReleasingClaimDAG",
    "FeasibilityReleasingClaimPlanner",
    "FeasibilityVerdict",
    "PatternClaimer",
    "TopologicalStageScheduler",
]
