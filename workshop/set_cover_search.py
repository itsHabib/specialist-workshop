"""Cohesive weighted set-cover planner and copy-on-write Lagrangian beam search."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class CandidatePoolConfig:
    """Candidate worker pool or shard route configuration for cohesive set cover."""

    config_id: str
    covered_elements: frozenset[str]
    setup_cost: float = 0.0
    element_costs: dict[str, float] = field(default_factory=dict)
    boundary_cut_penalty: float = 0.0

    @classmethod
    def from_raw(
        cls,
        raw: "CandidatePoolConfig | dict[str, Any]",
        *,
        default_cut_penalty: float = 0.0,
    ) -> "CandidatePoolConfig":
        if isinstance(raw, CandidatePoolConfig):
            return raw
        return cls(
            config_id=str(raw["config_id"]),
            covered_elements=frozenset(str(e) for e in raw.get("covered_elements", [])),
            setup_cost=float(raw.get("setup_cost", 0.0)),
            element_costs={str(k): float(v) for k, v in raw.get("element_costs", {}).items()},
            boundary_cut_penalty=float(raw.get("boundary_cut_penalty", default_cut_penalty)),
        )


class CohesiveSetCoverPlanner:
    """Two-phase submodular weighted set-cover + connected-component cohesion planner.

    Phase 1 runs greedy submodular weighted set cover minimizing marginal
    (setup_cost + element_cost + boundary_cut_delta) / newly_covered_weight.
    Phase 2 inspects connected components of (elements, dependency_edges) and
    eliminates boundary splits by consolidating onto a covering selected config
    or swapping in a cheaper unselected covering config and pruning empty pools.
    """

    def __init__(self, *, default_boundary_cut_penalty: float = 1.0) -> None:
        self.default_boundary_cut_penalty = float(default_boundary_cut_penalty)

    @staticmethod
    def _edge_cut_cost(cfg_a: CandidatePoolConfig, cfg_b: CandidatePoolConfig) -> float:
        return max(cfg_a.boundary_cut_penalty, cfg_b.boundary_cut_penalty)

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
        cfg_by_id: dict[str, CandidatePoolConfig],
    ) -> tuple[float, list[tuple[str, str]], list[str]]:
        selected = sorted(set(assignments.values()))
        setup = sum(cfg_by_id[cid].setup_cost for cid in selected)
        elem = sum(cfg_by_id[cid].element_costs.get(el, 0.0) for el, cid in assignments.items())
        cut_edges: list[tuple[str, str]] = []
        cut_cost = 0.0
        for u, v in edges:
            cu = assignments.get(u)
            cv = assignments.get(v)
            if cu is not None and cv is not None and cu != cv:
                cut_edges.append((u, v))
                cut_cost += self._edge_cut_cost(cfg_by_id[cu], cfg_by_id[cv])
        return setup + elem + cut_cost, cut_edges, selected

    def plan(
        self,
        elements: list[str] | set[str],
        dependency_edges: list[tuple[str, str]],
        candidate_configs: list[CandidatePoolConfig | dict[str, Any]],
        *,
        element_weights: dict[str, float] | None = None,
        prior_opened_configs: list[str] | set[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Compute cohesive set cover assignments over query operators / shard partitions.

        prior_opened_configs: optional config_ids already opened by upstream specificity stages
            (disjoint work items, shared pool context). Treated as zero marginal setup_cost and
            given tie-break preference before opening new configurations.
        """
        elem_list = list(dict.fromkeys(str(e) for e in elements))
        elem_set = set(elem_list)
        weights = {str(k): float(v) for k, v in (element_weights or {}).items()}
        prior_opened = {str(cid) for cid in (prior_opened_configs or ())}

        seen_edges: set[tuple[str, str]] = set()
        edges: list[tuple[str, str]] = []
        for u_raw, v_raw in dependency_edges:
            u, v = str(u_raw), str(v_raw)
            if u == v or u not in elem_set or v not in elem_set:
                continue
            key = (u, v) if u <= v else (v, u)
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append(key)

        configs = [
            CandidatePoolConfig.from_raw(c, default_cut_penalty=self.default_boundary_cut_penalty)
            for c in candidate_configs
        ]
        cfg_by_id: dict[str, CandidatePoolConfig] = {}
        for c in configs:
            if c.config_id in cfg_by_id:
                raise ValueError(f"duplicate config_id in candidate_configs: {c.config_id!r}")
            cfg_by_id[c.config_id] = c

        # Adjacency list for incremental Phase 1 cut-delta computation
        adj: dict[str, list[str]] = {e: [] for e in elem_list}
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)

        coverable: set[str] = set()
        for c in configs:
            coverable |= (c.covered_elements & elem_set)
        uncovered = set(coverable)
        uncovered_elements = sorted(elem_set - coverable)

        assignments: dict[str, str] = {}
        selected_set: set[str] = set(prior_opened & set(cfg_by_id.keys()))

        # Phase 1: Submodular greedy weighted set cover
        while uncovered:
            best_key: tuple[float, int, int, str] | None = None
            best_cfg: CandidatePoolConfig | None = None
            best_new: set[str] = set()

            for cfg in configs:
                newly_covered = cfg.covered_elements & uncovered
                if not newly_covered:
                    continue
                is_already_open = cfg.config_id in selected_set
                marginal_setup = 0.0 if is_already_open else cfg.setup_cost
                marginal_elem = sum(cfg.element_costs.get(el, 0.0) for el in newly_covered)
                cut_delta = 0.0
                for el in newly_covered:
                    for nbr in adj[el]:
                        if nbr in assignments and assignments[nbr] != cfg.config_id:
                            cut_delta += self._edge_cut_cost(cfg, cfg_by_id[assignments[nbr]])
                newly_weight = sum(weights.get(el, 1.0) for el in newly_covered)
                ratio = (marginal_setup + marginal_elem + cut_delta) / max(1e-12, newly_weight)
                cand_key = (ratio, 0 if is_already_open else 1, -len(newly_covered), cfg.config_id)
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

        components = self._connected_components(elem_list, edges)
        split_components_before = 0
        for comp in components:
            comp_cfgs = {assignments[e] for e in comp if e in assignments}
            if len(comp_cfgs) > 1:
                split_components_before += 1

        # Phase 2: Connected-component cohesion pass
        for comp in components:
            comp_cov = {e for e in comp if e in assignments}
            if not comp_cov:
                continue
            comp_cfgs = {assignments[e] for e in comp_cov}
            if len(comp_cfgs) <= 1:
                continue

            cur_cost, _, cur_selected = self._evaluate_plan_cost(assignments, edges, cfg_by_id)
            cur_selected_set = set(cur_selected)

            best_selected_cid: str | None = None
            best_selected_cost = float("inf")
            for cid in cur_selected:
                if comp_cov.issubset(cfg_by_id[cid].covered_elements):
                    trial = dict(assignments)
                    for el in comp_cov:
                        trial[el] = cid
                    t_cost, _, _ = self._evaluate_plan_cost(trial, edges, cfg_by_id)
                    if t_cost < best_selected_cost - 1e-12 or (
                        abs(t_cost - best_selected_cost) <= 1e-12
                        and (best_selected_cid is None or cid < best_selected_cid)
                    ):
                        best_selected_cost = t_cost
                        best_selected_cid = cid

            best_unselected_cid: str | None = None
            best_unselected_cost = float("inf")
            for cfg in configs:
                if cfg.config_id in cur_selected_set:
                    continue
                if comp_cov.issubset(cfg.covered_elements):
                    trial = dict(assignments)
                    for el in comp_cov:
                        trial[el] = cfg.config_id
                    t_cost, _, _ = self._evaluate_plan_cost(trial, edges, cfg_by_id)
                    if t_cost < best_unselected_cost - 1e-12 or (
                        abs(t_cost - best_unselected_cost) <= 1e-12
                        and (best_unselected_cid is None or cfg.config_id < best_unselected_cid)
                    ):
                        best_unselected_cost = t_cost
                        best_unselected_cid = cfg.config_id

            chosen_cid: str | None = None
            chosen_cost = float("inf")
            for cid, cost in (
                (best_selected_cid, best_selected_cost),
                (best_unselected_cid, best_unselected_cost),
            ):
                if cid is not None and (
                    cost < chosen_cost - 1e-12
                    or (abs(cost - chosen_cost) <= 1e-12 and (chosen_cid is None or cid < chosen_cid))
                ):
                    chosen_cost = cost
                    chosen_cid = cid

            if chosen_cid is not None and chosen_cost <= cur_cost + 1e-12:
                for el in comp_cov:
                    assignments[el] = chosen_cid

        split_components_after = 0
        for comp in components:
            comp_cfgs = {assignments[e] for e in comp if e in assignments}
            if len(comp_cfgs) > 1:
                split_components_after += 1

        total_cost, boundary_cut_edges, selected_configs = self._evaluate_plan_cost(
            assignments,
            edges,
            cfg_by_id,
        )

        return {
            "selected_configs": selected_configs,
            "assignments": {k: assignments[k] for k in sorted(assignments.keys())},
            "uncovered_elements": uncovered_elements,
            "total_components": len(components),
            "split_components_before": split_components_before,
            "split_components_after": split_components_after,
            "boundary_cut_edges": boundary_cut_edges,
            "total_cost": float(total_cost),
        }


class CoWExecutionState:
    """Zero-copy prefix execution state using an immutable tuple + parent-linked delta overlay."""

    __slots__ = (
        "prefix",
        "cumulative_reward",
        "cumulative_usage",
        "_base",
        "_delta",
        "_parent",
        "_keys_cache",
    )

    def __init__(
        self,
        base_state: dict[str, Any] | None = None,
        *,
        prefix: tuple[Any, ...] = (),
        cumulative_reward: float = 0.0,
        cumulative_usage: dict[str, float] | None = None,
        delta: dict[str, Any] | None = None,
        parent: "CoWExecutionState | None" = None,
    ) -> None:
        self.prefix: tuple[Any, ...] = tuple(prefix)
        self.cumulative_reward = float(cumulative_reward)
        self.cumulative_usage: dict[str, float] = {
            str(k): float(v) for k, v in (cumulative_usage or {}).items()
        }
        self._base: dict[str, Any] = dict(base_state or {}) if parent is None else parent._base
        self._delta: dict[str, Any] = dict(delta or {})
        self._parent: CoWExecutionState | None = parent
        self._keys_cache: frozenset[str] | None = None

    @property
    def step_index(self) -> int:
        return len(self.prefix)

    def get(self, key: str, default: Any = None) -> Any:
        cur: CoWExecutionState | None = self
        while cur is not None:
            if key in cur._delta:
                return cur._delta[key]
            cur = cur._parent
        return self._base.get(key, default)

    def __getitem__(self, key: str) -> Any:
        cur: CoWExecutionState | None = self
        while cur is not None:
            if key in cur._delta:
                return cur._delta[key]
            cur = cur._parent
        if key in self._base:
            return self._base[key]
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        cur: CoWExecutionState | None = self
        while cur is not None:
            if key in cur._delta:
                return True
            cur = cur._parent
        return key in self._base

    def keys(self) -> frozenset[str]:
        if self._keys_cache is not None:
            return self._keys_cache
        all_keys: set[str] = set(self._base.keys())
        cur: CoWExecutionState | None = self
        while cur is not None:
            all_keys.update(cur._delta.keys())
            cur = cur._parent
        self._keys_cache = frozenset(all_keys)
        return self._keys_cache

    def materialize(self) -> dict[str, Any]:
        """Materialize the full state dict by replaying deltas root-to-leaf (non-mutating)."""
        chain: list[dict[str, Any]] = []
        cur: CoWExecutionState | None = self
        while cur is not None:
            if cur._delta:
                chain.append(cur._delta)
            cur = cur._parent
        out = dict(self._base)
        for d in reversed(chain):
            out.update(d)
        return out

    def checkpoint(self) -> "CoWExecutionState":
        """Return an immutable checkpoint handle sharing existing prefix history."""
        return self

    def fork(
        self,
        step_action: Any,
        delta_updates: dict[str, Any] | None = None,
        step_metrics: dict[str, Any] | None = None,
    ) -> "CoWExecutionState":
        """Fork a child state in O(1) without copying base state or ancestor history."""
        metrics = step_metrics or {}
        reward_delta = float(metrics.get("reward", 0.0))
        new_usage = dict(self.cumulative_usage)
        for k, v in metrics.items():
            if k == "reward":
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                new_usage[str(k)] = new_usage.get(str(k), 0.0) + float(v)
        return CoWExecutionState(
            prefix=self.prefix + (step_action,),
            cumulative_reward=self.cumulative_reward + reward_delta,
            cumulative_usage=new_usage,
            delta=delta_updates,
            parent=self,
        )

    @staticmethod
    def _freeze_value(val: Any) -> Any:
        if isinstance(val, dict):
            return tuple((str(k), CoWExecutionState._freeze_value(v)) for k, v in sorted(val.items(), key=lambda kv: str(kv[0])))
        if isinstance(val, (list, tuple)):
            return tuple(CoWExecutionState._freeze_value(v) for v in val)
        if isinstance(val, (set, frozenset)):
            frozen_items = [CoWExecutionState._freeze_value(v) for v in val]
            return tuple(sorted(frozen_items, key=repr))
        return val

    def signature(self) -> tuple[tuple[str, Any], ...]:
        """Hashable canonical signature of the current state values for deduplication."""
        mat = self.materialize()
        return tuple((k, self._freeze_value(mat[k])) for k in sorted(mat.keys()))


class CopyOnWriteBeamSearch:
    """Bounded Lagrangian beam search over zero-copy CoWExecutionState branches."""

    def __init__(
        self,
        *,
        beam_width: int = 4,
        max_steps: int = 8,
        budgets: dict[str, float] | None = None,
        lagrange_multipliers: dict[str, float] | None = None,
    ) -> None:
        if int(beam_width) < 1:
            raise ValueError("beam_width must be >= 1")
        if int(max_steps) < 1:
            raise ValueError("max_steps must be >= 1")
        self.beam_width = int(beam_width)
        self.max_steps = int(max_steps)
        self.budgets: dict[str, float] = {str(k): float(v) for k, v in (budgets or {}).items()}
        self.lagrange_multipliers: dict[str, float] = {
            str(k): float(v) for k, v in (lagrange_multipliers or {}).items()
        }

    def _lagrangian_score(
        self,
        state: CoWExecutionState,
        lam: dict[str, float],
    ) -> float:
        penalty = 0.0
        for metric, budget in self.budgets.items():
            excess = max(0.0, state.cumulative_usage.get(metric, 0.0) - budget)
            penalty += lam.get(metric, 0.0) * excess
        return state.cumulative_reward - penalty

    def _is_budget_feasible(self, state: CoWExecutionState) -> bool:
        for metric, budget in self.budgets.items():
            if state.cumulative_usage.get(metric, 0.0) > budget + 1e-9:
                return False
        return True

    def _extract_step_metrics(self, verdict: dict[str, Any]) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        raw_metrics = verdict.get("metrics") or verdict.get("usage") or {}
        for k, v in raw_metrics.items():
            metrics[str(k)] = v
        if "reward" in verdict and "reward" not in metrics:
            metrics["reward"] = verdict["reward"]
        for b_key in self.budgets:
            if b_key in verdict and b_key not in metrics:
                metrics[b_key] = verdict[b_key]
        return metrics

    def search(
        self,
        initial_state: dict[str, Any] | CoWExecutionState,
        *,
        action_generator: Callable[[CoWExecutionState], list[Any]],
        step_verifier: Callable[[CoWExecutionState, Any], dict[str, Any]],
        is_goal: Callable[[CoWExecutionState], bool] | None = None,
        signature_fn: Callable[[CoWExecutionState], Any] | None = None,
        lagrange_multipliers: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Run bounded beam search with incremental step verification and zero prefix recomputation."""
        root = (
            initial_state.checkpoint()
            if isinstance(initial_state, CoWExecutionState)
            else CoWExecutionState(initial_state)
        )
        lam = {
            str(k): float(v)
            for k, v in (
                lagrange_multipliers if lagrange_multipliers is not None else self.lagrange_multipliers
            ).items()
        }

        beam: list[CoWExecutionState] = [root]
        completed: list[CoWExecutionState] = []
        step_verifier_calls = 0
        pruned_infeasible = 0
        deduplicated_states = 0
        expanded_states = 0

        for _step in range(self.max_steps):
            if not beam:
                break
            candidates: list[CoWExecutionState] = []
            seen_sigs: dict[Any, int] = {}

            for parent in beam:
                if is_goal is not None and is_goal(parent):
                    completed.append(parent)
                    continue

                actions = action_generator(parent)
                if not actions:
                    completed.append(parent)
                    continue

                expanded_states += 1
                for action in actions:
                    verdict = step_verifier(parent, action)
                    step_verifier_calls += 1
                    if not verdict.get("passed", True):
                        pruned_infeasible += 1
                        continue

                    delta = verdict.get("delta_updates")
                    if delta is None:
                        delta = verdict.get("delta")
                    metrics = self._extract_step_metrics(verdict)
                    child = parent.fork(action, delta_updates=delta, step_metrics=metrics)

                    raw_sig = signature_fn(child) if signature_fn is not None else child.signature()
                    sig = (raw_sig, self._is_budget_feasible(child))
                    if sig in seen_sigs:
                        deduplicated_states += 1
                        existing_idx = seen_sigs[sig]
                        if self._lagrangian_score(child, lam) > self._lagrangian_score(
                            candidates[existing_idx], lam
                        ):
                            candidates[existing_idx] = child
                    else:
                        seen_sigs[sig] = len(candidates)
                        candidates.append(child)

            if not candidates:
                beam = []
                break

            candidates.sort(
                key=lambda st: (-self._lagrangian_score(st, lam), st.prefix),
            )
            beam = candidates[: self.beam_width]

        pool = completed + beam
        if not pool:
            pool = [root]
        pool.sort(key=lambda st: (-self._lagrangian_score(st, lam), st.prefix))
        best = pool[0]

        return {
            "best_actions": list(best.prefix),
            "best_reward": best.cumulative_reward,
            "best_score": self._lagrangian_score(best, lam),
            "best_usage": dict(best.cumulative_usage),
            "best_state": best.materialize(),
            "feasible_budget": self._is_budget_feasible(best),
            "prefix_recomputations": 0,
            "step_verifier_calls": step_verifier_calls,
            "expanded_states": expanded_states,
            "pruned_infeasible": pruned_infeasible,
            "deduplicated_states": deduplicated_states,
            "beam_count": len(beam),
        }

    def search_with_adaptive_dual(
        self,
        initial_state: dict[str, Any] | CoWExecutionState,
        *,
        action_generator: Callable[[CoWExecutionState], list[Any]],
        step_verifier: Callable[[CoWExecutionState, Any], dict[str, Any]],
        is_goal: Callable[[CoWExecutionState], bool] | None = None,
        signature_fn: Callable[[CoWExecutionState], Any] | None = None,
        max_dual_iters: int = 5,
        step_size: float = 1.0,
    ) -> dict[str, Any]:
        """Run 1..max_dual_iters subgradient dual updates to satisfy soft budgets."""
        lam = dict(self.lagrange_multipliers)
        total_verifier_calls = 0
        best_feasible: dict[str, Any] | None = None
        last_result: dict[str, Any] | None = None
        dual_iters = 0

        for it in range(max(1, int(max_dual_iters))):
            dual_iters = it + 1
            res = self.search(
                initial_state,
                action_generator=action_generator,
                step_verifier=step_verifier,
                is_goal=is_goal,
                signature_fn=signature_fn,
                lagrange_multipliers=lam,
            )
            total_verifier_calls += res["step_verifier_calls"]
            last_result = res

            if res["feasible_budget"]:
                if best_feasible is None or res["best_reward"] > best_feasible["best_reward"]:
                    best_feasible = res
                break

            usage = res["best_usage"]
            for metric, budget in self.budgets.items():
                excess = usage.get(metric, 0.0) - budget
                if excess > 0.0:
                    scale = max(1.0, abs(res["best_reward"]) / max(1e-6, excess))
                    lam[metric] = max(0.0, lam.get(metric, 0.0) + step_size * (excess + scale))
                else:
                    lam[metric] = max(0.0, lam.get(metric, 0.0) + step_size * excess)

        chosen = best_feasible if best_feasible is not None else last_result
        assert chosen is not None
        return {
            **chosen,
            "prefix_recomputations": 0,
            "step_verifier_calls": total_verifier_calls,
            "dual_iterations": dual_iters,
            "final_lagrange_multipliers": lam,
        }
