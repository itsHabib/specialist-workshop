"""Tiered prize-collecting set-cover planner with sliver suppression and component cohesion."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Mapping, Sequence


_VALID_TIERS = frozenset({"prior_opened", "existing_standard", "minted_custom"})
_TIER_RANK = {
    "prior_opened": 0,
    "existing_standard": 1,
    "minted_custom": 2,
}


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
class TieredPoolConfig:
    """Candidate pool configuration partitioned into prior-opened, existing, and minted tiers."""

    config_id: str
    covered_elements: frozenset[str]
    tier: str = "existing_standard"
    setup_cost: float = 1.0
    element_costs: Mapping[str, float] = field(default_factory=dict)
    boundary_penalty: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.config_id, str) or not self.config_id:
            raise ValueError(f"config_id must be a non-empty string, got {self.config_id!r}")
        if self.tier not in _VALID_TIERS:
            raise ValueError(
                f"tier must be one of {sorted(_VALID_TIERS)}, got {self.tier!r}"
            )
        _non_negative_float(self.setup_cost, f"setup_cost[{self.config_id!r}]")
        _non_negative_float(self.boundary_penalty, f"boundary_penalty[{self.config_id!r}]")
        if not isinstance(self.covered_elements, frozenset):
            object.__setattr__(
                self,
                "covered_elements",
                frozenset(str(e) for e in self.covered_elements),
            )
        clean_costs: dict[str, float] = {}
        for key, val in self.element_costs.items():
            clean_costs[str(key)] = _non_negative_float(
                val, f"element_costs[{self.config_id!r}][{key!r}]"
            )
        object.__setattr__(self, "element_costs", clean_costs)

    @classmethod
    def from_raw(
        cls,
        raw: "TieredPoolConfig | Mapping[str, Any]",
        *,
        default_boundary_penalty: float = 0.0,
    ) -> "TieredPoolConfig":
        """Normalize a TieredPoolConfig or Mapping into a validated TieredPoolConfig."""
        if isinstance(raw, TieredPoolConfig):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError(f"Expected TieredPoolConfig or Mapping, got {type(raw).__name__}")
        raw_elems = raw.get("covered_elements", ())
        if isinstance(raw_elems, (str, bytes)):
            raise ValueError("covered_elements must be a collection of IDs, not a string")
        raw_costs = raw.get("element_costs") or {}
        if not isinstance(raw_costs, Mapping):
            raise ValueError("element_costs must be a Mapping")
        return cls(
            config_id=str(raw["config_id"]),
            covered_elements=frozenset(str(e) for e in raw_elems),
            tier=str(raw.get("tier", "existing_standard")),
            setup_cost=_non_negative_float(raw.get("setup_cost", 1.0), "setup_cost"),
            element_costs={str(k): _non_negative_float(v, f"element_costs[{k!r}]") for k, v in raw_costs.items()},
            boundary_penalty=_non_negative_float(
                raw.get("boundary_penalty", default_boundary_penalty),
                "boundary_penalty",
            ),
        )


class PrizeCollectingSetCoverPlanner:
    """Tiered prize-collecting set-cover planner suppressing spurious custom-config minting.

    Prevents configuration explosion when a node-level verifier blocks primary
    configurations on out-of-scope or sliver residual tail nodes:
    1. Prior-opened configurations have zero marginal setup cost, zero minimum-weight
       threshold, and strict priority (consumed before unopened configurations).
    2. Unopened existing_standard configurations enforce marginal weight/share minimums.
    3. Unopened minted_custom configurations enforce mint budget, anchor element
       weight minimum (sliver suppression), and marginal weight/share minimums.
    4. Connected-component cohesion consolidates split dependency components onto
       an already-selected configuration when cost does not increase, pruning empty
       configurations without minting ineligible custom ones.
    5. Unassigned residual tail elements are explicitly deferred with causal reasons.
    """

    def __init__(
        self,
        *,
        existing_min_marginal_weight: float = 0.0,
        existing_min_marginal_share: float = 0.0,
        custom_min_marginal_weight: float = 0.0,
        custom_min_marginal_share: float = 0.025,
        custom_min_anchor_element_weight: float = 0.0,
        max_minted_custom_configs: int | None = None,
        default_boundary_penalty: float = 1.0,
    ) -> None:
        self.existing_min_marginal_weight = _non_negative_float(
            existing_min_marginal_weight, "existing_min_marginal_weight"
        )
        self.existing_min_marginal_share = _non_negative_float(
            existing_min_marginal_share, "existing_min_marginal_share"
        )
        self.custom_min_marginal_weight = _non_negative_float(
            custom_min_marginal_weight, "custom_min_marginal_weight"
        )
        self.custom_min_marginal_share = _non_negative_float(
            custom_min_marginal_share, "custom_min_marginal_share"
        )
        self.custom_min_anchor_element_weight = _non_negative_float(
            custom_min_anchor_element_weight, "custom_min_anchor_element_weight"
        )
        if max_minted_custom_configs is not None:
            if (
                isinstance(max_minted_custom_configs, bool)
                or not isinstance(max_minted_custom_configs, int)
                or max_minted_custom_configs < 0
            ):
                raise ValueError(
                    f"max_minted_custom_configs must be None or int >= 0, got {max_minted_custom_configs!r}"
                )
        self.max_minted_custom_configs = max_minted_custom_configs
        self.default_boundary_penalty = _non_negative_float(
            default_boundary_penalty, "default_boundary_penalty"
        )

    @staticmethod
    def _edge_split_cost(cfg_a: TieredPoolConfig, cfg_b: TieredPoolConfig) -> float:
        return max(cfg_a.boundary_penalty, cfg_b.boundary_penalty)

    @staticmethod
    def _connected_components(
        elements: list[str],
        edges: list[tuple[str, str]],
    ) -> list[list[str]]:
        adj: dict[str, list[str]] = {e: [] for e in elements}
        for u, v in edges:
            if u in adj and v in adj and u != v:
                adj[u].append(v)
                adj[v].append(u)
        visited: set[str] = set()
        components: list[list[str]] = []
        for root in elements:
            if root in visited:
                continue
            comp: list[str] = []
            queue = deque([root])
            visited.add(root)
            while queue:
                cur = queue.popleft()
                comp.append(cur)
                for nxt in sorted(adj[cur]):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            components.append(sorted(comp))
        return components

    def _evaluate_plan_cost(
        self,
        assignments: dict[str, str],
        edges: list[tuple[str, str]],
        cfg_by_id: dict[str, TieredPoolConfig],
        prior_opened_ids: set[str],
    ) -> tuple[float, list[tuple[str, str]], list[str]]:
        selected = sorted(set(assignments.values()))
        setup = sum(
            0.0 if (cid in prior_opened_ids or cfg_by_id[cid].tier == "prior_opened") else cfg_by_id[cid].setup_cost
            for cid in selected
        )
        elem = sum(cfg_by_id[cid].element_costs.get(el, 0.0) for el, cid in assignments.items())
        split_edges: list[tuple[str, str]] = []
        split_cost = 0.0
        for u, v in edges:
            cu = assignments.get(u)
            cv = assignments.get(v)
            if cu is not None and cv is not None and cu != cv:
                split_edges.append((u, v))
                split_cost += self._edge_split_cost(cfg_by_id[cu], cfg_by_id[cv])
        return setup + elem + split_cost, split_edges, selected

    def _check_unopened_eligibility(
        self,
        cfg: TieredPoolConfig,
        newly_covered: set[str],
        weights: dict[str, float],
        total_weight: float,
        minted_count: int,
    ) -> tuple[bool, list[str]]:
        newly_weight = sum(weights[el] for el in newly_covered)
        if cfg.tier == "existing_standard":
            min_w = max(
                self.existing_min_marginal_weight,
                self.existing_min_marginal_share * total_weight,
            )
            if newly_weight < min_w - 1e-12:
                return False, ["BELOW_MINT_WEIGHT_MINIMUM"]
            return True, []

        if cfg.tier == "minted_custom":
            reasons: list[str] = []
            if (
                self.max_minted_custom_configs is not None
                and minted_count >= self.max_minted_custom_configs
            ):
                reasons.append("CUSTOM_BUDGET_EXHAUSTED")
            max_elem_w = max(weights[el] for el in newly_covered)
            if max_elem_w < self.custom_min_anchor_element_weight - 1e-12:
                reasons.append("SLIVER_ONLY_CLUSTER")
            min_w = max(
                self.custom_min_marginal_weight,
                self.custom_min_marginal_share * total_weight,
            )
            if newly_weight < min_w - 1e-12:
                reasons.append("BELOW_MINT_WEIGHT_MINIMUM")
            return len(reasons) == 0, reasons

        return True, []

    def plan(
        self,
        elements: Iterable[str],
        dependency_edges: Sequence[tuple[str, str]] = (),
        candidate_configs: Sequence[TieredPoolConfig | Mapping[str, Any]] = (),
        *,
        element_weights: Mapping[str, float] | None = None,
        prior_opened_configs: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Plan tiered set-cover assignments, deferring ineligible sliver/budget tails."""
        if isinstance(elements, (str, bytes)):
            raise ValueError("elements must be a collection of IDs, not a string")
        elem_list = list(dict.fromkeys(str(e) for e in elements))
        elem_set = set(elem_list)

        raw_weights = element_weights or {}
        if not isinstance(raw_weights, Mapping):
            raise ValueError("element_weights must be a Mapping")
        weights: dict[str, float] = {
            el: _non_negative_float(raw_weights.get(el, 1.0), f"element_weights[{el!r}]")
            for el in elem_list
        }
        total_weight = sum(weights.values())

        if prior_opened_configs is not None and isinstance(prior_opened_configs, (str, bytes)):
            raise ValueError("prior_opened_configs must be a collection of IDs, not a string")
        prior_opened_ids = {str(cid) for cid in (prior_opened_configs or ())}

        seen_edges: set[tuple[str, str]] = set()
        edges: list[tuple[str, str]] = []
        for pair in dependency_edges:
            if len(pair) != 2:
                raise ValueError(f"dependency edge must be a 2-tuple, got {pair!r}")
            u, v = str(pair[0]), str(pair[1])
            if u == v or u not in elem_set or v not in elem_set:
                continue
            key = (u, v) if u <= v else (v, u)
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append(key)

        configs = [
            TieredPoolConfig.from_raw(c, default_boundary_penalty=self.default_boundary_penalty)
            for c in candidate_configs
        ]
        cfg_by_id: dict[str, TieredPoolConfig] = {}
        for cfg in configs:
            if cfg.config_id in cfg_by_id:
                raise ValueError(f"duplicate config_id in candidate_configs: {cfg.config_id!r}")
            cfg_by_id[cfg.config_id] = cfg

        adj: dict[str, list[str]] = {e: [] for e in elem_list}
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)

        uncovered: set[str] = set(elem_set)
        assignments: dict[str, str] = {}
        selected_set: set[str] = set()
        minted_count = 0

        def _is_prior(cfg: TieredPoolConfig) -> bool:
            return cfg.tier == "prior_opened" or cfg.config_id in prior_opened_ids

        def _score_candidate(
            cfg: TieredPoolConfig,
            newly_covered: set[str],
            is_prior: bool,
        ) -> tuple[float, int, float, str]:
            marginal_setup = 0.0 if (is_prior or cfg.config_id in selected_set) else cfg.setup_cost
            marginal_elem = sum(cfg.element_costs.get(el, 0.0) for el in newly_covered)
            split_delta = 0.0
            for el in newly_covered:
                for nbr in adj[el]:
                    if nbr in assignments and assignments[nbr] != cfg.config_id:
                        split_delta += self._edge_split_cost(cfg, cfg_by_id[assignments[nbr]])
            newly_weight = sum(weights[el] for el in newly_covered)
            ratio = (marginal_setup + marginal_elem + split_delta) / max(1e-12, newly_weight)
            tier_rank = 0 if is_prior else _TIER_RANK[cfg.tier]
            return (ratio, tier_rank, -newly_weight, cfg.config_id)

        # Phase 1a: Consume all prior_opened coverage strictly first.
        while uncovered:
            best_key: tuple[float, int, float, str] | None = None
            best_cfg: TieredPoolConfig | None = None
            best_new: set[str] = set()
            for cfg in configs:
                if not _is_prior(cfg):
                    continue
                newly_covered = cfg.covered_elements & uncovered
                if not newly_covered:
                    continue
                cand_key = _score_candidate(cfg, newly_covered, is_prior=True)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_cfg = cfg
                    best_new = newly_covered
            if best_cfg is None:
                break
            for el in sorted(best_new):
                assignments[el] = best_cfg.config_id
            selected_set.add(best_cfg.config_id)
            uncovered -= best_new

        # Phase 1b: Greedy prize-collecting selection over unopened existing/custom configs.
        while uncovered:
            best_key = None
            best_cfg = None
            best_new = set()
            for cfg in configs:
                if _is_prior(cfg):
                    continue
                newly_covered = cfg.covered_elements & uncovered
                if not newly_covered:
                    continue
                eligible, _ = self._check_unopened_eligibility(
                    cfg,
                    newly_covered,
                    weights,
                    total_weight,
                    minted_count,
                )
                if not eligible:
                    continue
                cand_key = _score_candidate(cfg, newly_covered, is_prior=False)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_cfg = cfg
                    best_new = newly_covered
            if best_cfg is None:
                break
            if best_cfg.tier == "minted_custom" and best_cfg.config_id not in selected_set:
                minted_count += 1
            for el in sorted(best_new):
                assignments[el] = best_cfg.config_id
            selected_set.add(best_cfg.config_id)
            uncovered -= best_new

        # Phase 2: Connected-component cohesion pass over already-selected configs only.
        components = self._connected_components(elem_list, edges)
        split_components_before = sum(
            1
            for comp in components
            if len({assignments[e] for e in comp if e in assignments}) > 1
        )
        for comp in components:
            comp_cov = {e for e in comp if e in assignments}
            if not comp_cov:
                continue
            comp_cfgs = {assignments[e] for e in comp_cov}
            if len(comp_cfgs) <= 1:
                continue

            cur_cost, _, cur_selected = self._evaluate_plan_cost(
                assignments, edges, cfg_by_id, prior_opened_ids
            )
            best_cid: str | None = None
            best_cost = float("inf")
            for cid in cur_selected:
                if not comp_cov.issubset(cfg_by_id[cid].covered_elements):
                    continue
                trial = dict(assignments)
                for el in comp_cov:
                    trial[el] = cid
                t_cost, _, _ = self._evaluate_plan_cost(
                    trial, edges, cfg_by_id, prior_opened_ids
                )
                if t_cost < best_cost - 1e-12 or (
                    abs(t_cost - best_cost) <= 1e-12
                    and (best_cid is None or cid < best_cid)
                ):
                    best_cost = t_cost
                    best_cid = cid

            if best_cid is not None and best_cost <= cur_cost + 1e-12:
                for el in comp_cov:
                    assignments[el] = best_cid

        split_components_after = sum(
            1
            for comp in components
            if len({assignments[e] for e in comp if e in assignments}) > 1
        )

        # Classify deferred tail elements with deterministic causal reasons.
        deferred_tail: dict[str, str] = {}
        for el in sorted(uncovered):
            covering_cfgs = [c for c in configs if el in c.covered_elements]
            if not covering_cfgs:
                deferred_tail[el] = "UNCOVERABLE_BY_ALL_CANDIDATES"
                continue
            all_custom = all(not _is_prior(c) and c.tier == "minted_custom" for c in covering_cfgs)
            if all_custom:
                reasons_per_cfg: list[list[str]] = []
                for c in covering_cfgs:
                    newly_covered = c.covered_elements & uncovered
                    _, reasons = self._check_unopened_eligibility(
                        c, newly_covered, weights, total_weight, minted_count
                    )
                    reasons_per_cfg.append(reasons)
                if reasons_per_cfg and all(r == ["SLIVER_ONLY_CLUSTER"] for r in reasons_per_cfg):
                    deferred_tail[el] = "SLIVER_ONLY_CLUSTER"
                    continue
                if reasons_per_cfg and all(
                    "CUSTOM_BUDGET_EXHAUSTED" in r for r in reasons_per_cfg
                ):
                    deferred_tail[el] = "CUSTOM_BUDGET_EXHAUSTED"
                    continue
            deferred_tail[el] = "BELOW_MINT_WEIGHT_MINIMUM"

        total_cost, boundary_split_edges, selected_configs = self._evaluate_plan_cost(
            assignments, edges, cfg_by_id, prior_opened_ids
        )
        minted_custom_configs = [
            cid
            for cid in selected_configs
            if cfg_by_id[cid].tier == "minted_custom" and cid not in prior_opened_ids
        ]
        covered_weight = sum(weights[el] for el in assignments)
        if not elem_list:
            covered_weight_share = 1.0
        elif total_weight <= 0.0:
            covered_weight_share = len(assignments) / len(elem_list)
        else:
            covered_weight_share = covered_weight / total_weight

        return {
            "assignments": {k: assignments[k] for k in sorted(assignments.keys())},
            "selected_configs": selected_configs,
            "minted_custom_configs": minted_custom_configs,
            "deferred_tail": deferred_tail,
            "covered_weight_share": float(covered_weight_share),
            "total_cost": float(total_cost),
            "covered_weight": float(covered_weight),
            "total_element_weight": float(total_weight),
            "split_components_before": split_components_before,
            "split_components_after": split_components_after,
            "boundary_split_edges": boundary_split_edges,
        }
