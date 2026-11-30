"""5-stage causal FullProgramComposer, PrecedenceDAGGuard, Top2BatchVerifier, and ProgramEditScorer."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

from workshop.cascade import Tier0LookupTree
from workshop.counterfactual import RepairPair
from workshop.preflight import (
    CascadePreflightAuditor,
    CommitteeDisagreementGate,
    collapse_equivalent_candidates,
)
from workshop.residual_ranker import (
    ResidualDeltaRanker,
    effective_structural_floor,
    score_resource_equivalence,
)
from workshop.twin_memory import TwinRevisionMemory, bootstrap_family_ci

ROLE_ORDER: dict[str, int] = {
    "PARTITION_PRUNE": 0,
    "INDEX_SCAN": 1,
    "JOIN_STRATEGY": 2,
    "CACHE_POLICY": 3,
    "MEMORY_QUOTA": 4,
    "RESULT_MATERIALIZE": 5,
}

CANONICAL_STRATEGIES: tuple[tuple[str, list[float]], ...] = (
    ("HASH_LOCAL", [0.0, 0.0, 1.0]),
    ("BROADCAST_READ", [1.0, 0.0, 0.0]),
    ("RANGE_SHARD", [-1.0, 0.0, 0.0]),
    ("MERGE_STREAM", [0.0, 1.0, 0.0]),
    ("INDEX_LOOKUP", [0.0, -1.0, 0.0]),
)


def _normalize_vec(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(v) * float(v) for v in vec))
    if norm <= 1e-12:
        return [0.0, 0.0, 1.0]
    return [float(v) / norm for v in vec]


def _cosine_angle_deg(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    na = math.sqrt(sum(float(x) * float(x) for x in vec_a))
    nb = math.sqrt(sum(float(x) * float(x) for x in vec_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 180.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / (na * nb)))))


def _canonical_strategy_label(vec: Sequence[float], *, angle_tol_deg: float = 1.0) -> str:
    nvec = _normalize_vec(vec)
    for name, ref in CANONICAL_STRATEGIES:
        if _cosine_angle_deg(nvec, ref) <= angle_tol_deg:
            return name
    return f"PLAN_{round(nvec[0], 2):+.2f}_{round(nvec[1], 2):+.2f}_{round(nvec[2], 2):+.2f}"


@dataclass
class StageGroup:
    """Clustered multi-operator stage group emitted by SubgoalGrouper."""

    stage_id: str
    role: str
    node_ids: list[str]
    nodes: list[dict[str, Any]]
    representative_embedding: list[float]
    max_memory_mb: float
    fanout_factor: float
    min_structural_floor: float | None
    all_jitter_samples: list[float]
    contended_strategies: list[str]
    shared_cache_refs: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SubgoalGrouper:
    """Stage 1: Deterministically cluster raw query operators into pipeline stage groups."""

    def __init__(self, *, embedding_cluster_deg: float = 12.0, min_structural_floor: float = 0.6) -> None:
        self.embedding_cluster_deg = float(embedding_cluster_deg)
        self.min_structural_floor = float(min_structural_floor)

    def group(self, raw_operators: Sequence[dict[str, Any]]) -> list[StageGroup]:
        buckets: list[tuple[str, list[float], list[dict[str, Any]]]] = []
        for op in raw_operators:
            role = str(op["role"])
            emb = _normalize_vec(op.get("embedding_vec", [0.0, 0.0, 1.0]))
            placed = False
            for b_role, b_emb, b_items in buckets:
                if b_role == role and _cosine_angle_deg(emb, b_emb) <= self.embedding_cluster_deg:
                    b_items.append(dict(op))
                    placed = True
                    break
            if not placed:
                buckets.append((role, emb, [dict(op)]))

        groups: list[StageGroup] = []
        role_counts: Counter[str] = Counter()
        for role, rep_emb, items in buckets:
            role_counts[role] += 1
            idx = role_counts[role]
            stage_id = f"{role.lower()}_{idx}"
            avg_emb = _normalize_vec(
                [
                    sum(float(s.get("embedding_vec", rep_emb)[k]) for s in items) / len(items)
                    for k in range(3)
                ]
            )
            all_jitter: list[float] = []
            contended: set[str] = set()
            cache_refs: set[str] = set()
            for s in items:
                all_jitter.extend(float(r) for r in s.get("skew_jitter_samples", []))
                contended.update(str(a) for a in s.get("contended_strategies", []))
                cache_refs.update(str(nid) for nid in s.get("shared_cache_refs", []))

            groups.append(
                StageGroup(
                    stage_id=stage_id,
                    role=role,
                    node_ids=sorted(str(s["node_id"]) for s in items),
                    nodes=items,
                    representative_embedding=avg_emb,
                    max_memory_mb=max(float(s.get("required_memory_mb", 0.0)) for s in items),
                    fanout_factor=max(
                        float(s.get("fanout_factor", s.get("required_memory_mb", 0.0))) for s in items
                    ),
                    min_structural_floor=effective_structural_floor(
                        all_jitter, min_structural_floor=self.min_structural_floor
                    ),
                    all_jitter_samples=all_jitter,
                    contended_strategies=sorted(contended),
                    shared_cache_refs=sorted(cache_refs),
                )
            )
        groups.sort(key=lambda g: (ROLE_ORDER.get(g.role, 99), g.stage_id))
        return groups


class PrimarySkeletonSelector:
    """Stage 2: Lookup-first frequent concurrency/resource skeleton with catalog adaptation."""

    def __init__(self, *, min_structural_floor: float = 0.6) -> None:
        self.min_structural_floor = float(min_structural_floor)
        self.bucket_chains: dict[str, Counter[tuple[float, ...]]] = defaultdict(Counter)

    @staticmethod
    def _bucket_key(dataset_rows_m: float, max_memory_mb: float, min_floor: float | None) -> str:
        v_band = "large" if dataset_rows_m >= 600.0 else ("medium" if dataset_rows_m >= 200.0 else "compact")
        m_band = "heavy" if max_memory_mb >= 24.0 else "standard"
        s_band = "skewed" if (min_floor is not None and min_floor < 2.2) else "balanced"
        return f"{v_band}|{m_band}|{s_band}"

    def fit(self, workloads: Sequence[dict[str, Any]]) -> "PrimarySkeletonSelector":
        self.bucket_chains = defaultdict(Counter)
        for wl in workloads:
            env = wl.get("workload_envelope") or {}
            rows_m = float(env.get("dataset_rows_m", 400.0))
            ops = wl.get("raw_operators", [])
            max_mem = max((float(s.get("required_memory_mb", 10.0)) for s in ops), default=10.0)
            all_jitter = [float(r) for s in ops for r in s.get("skew_jitter_samples", [])]
            min_f = effective_structural_floor(all_jitter, min_structural_floor=self.min_structural_floor)
            key = self._bucket_key(rows_m, max_mem, min_f)

            catalog = {str(r["id"]): r for r in wl.get("resource_catalog", [])}
            shipped = wl.get("shipped_stages", [])
            threads_seq: list[float] = []
            for st in shipped:
                if st.get("role") in ("PARTITION_PRUNE", "INDEX_SCAN", "CACHE_POLICY"):
                    res = catalog.get(str(st.get("resource_id")))
                    if res is not None:
                        t = float(res["worker_threads"])
                        if not threads_seq or abs(threads_seq[-1] - t) > 1e-6:
                            threads_seq.append(t)
            if threads_seq:
                self.bucket_chains[key][tuple(threads_seq)] += 1
        return self

    def select(
        self,
        workload: dict[str, Any],
        stage_groups: Sequence[StageGroup],
        resource_catalog: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        env = workload.get("workload_envelope") or {}
        rows_m = float(env.get("dataset_rows_m", 400.0))
        max_mem = max((g.max_memory_mb for g in stage_groups), default=10.0)
        primary_mems = [
            g.max_memory_mb for g in stage_groups if g.role in ("PARTITION_PRUNE", "INDEX_SCAN")
        ]
        primary_mem = max(primary_mems) if primary_mems else max_mem

        all_jitter = [r for g in stage_groups for r in g.all_jitter_samples]
        min_f = effective_structural_floor(all_jitter, min_structural_floor=self.min_structural_floor)
        key = self._bucket_key(rows_m, max_mem, min_f)

        if key in self.bucket_chains and self.bucket_chains[key]:
            skeleton = list(self.bucket_chains[key].most_common(1)[0][0])
            source = "lookup_bucket"
        else:
            templates = workload.get("primary_skeleton_templates") or []
            if templates and isinstance(templates[0], (list, tuple)):
                skeleton = [float(x) for x in templates[0]]
                source = "template"
            elif rows_m >= 600.0:
                skeleton = [24.0, 10.0, 4.0]
                source = "heuristic_default"
            elif min_f is not None and min_f < 2.2:
                skeleton = [12.0, 4.0]
                source = "heuristic_default"
            else:
                skeleton = [16.0, 6.0]
                source = "heuristic_default"

        def adapt_profile(target_t: float, req_mem: float) -> dict[str, Any]:
            capable = [
                dict(c)
                for c in resource_catalog
                if float(c["memory_quota_mb"]) >= req_mem - 1e-9
                and (req_mem / max(float(c["worker_threads"]), 1e-6)) <= float(c.get("max_fanout_ratio", 6.0)) + 1e-6
            ]
            pool = capable if capable else [dict(c) for c in resource_catalog]
            return min(
                pool,
                key=lambda c: (
                    abs(float(c["worker_threads"]) - target_t),
                    float(c["memory_quota_mb"]),
                    str(c["id"]),
                ),
            )

        adapted = [adapt_profile(t, primary_mem if idx == 0 else max_mem * 0.6) for idx, t in enumerate(skeleton)]
        scan_res = adapted[1] if len(adapted) >= 2 else adapted[0]
        return {
            "bucket_key": key,
            "skeleton_threads": skeleton,
            "adapted_resources": adapted,
            "primary_resource": adapted[0],
            "scan_resource": scan_res,
            "cache_resource": adapted[-1],
            "source": source,
        }


class PrecedenceDAGGuard:
    """Stage 3: Hard must_precede DAG constraint enforcer with minimum-switch tie-breaking."""

    @staticmethod
    def build_edges(stages: Sequence[StageGroup]) -> list[tuple[str, str, str]]:
        edges: list[tuple[str, str, str]] = []
        by_id = {s.stage_id: s for s in stages}
        ids = sorted(by_id.keys())

        for u_id in ids:
            u = by_id[u_id]
            for v_id in ids:
                if u_id == v_id:
                    continue
                v = by_id[v_id]
                if u.role == "PARTITION_PRUNE" and v.role != "PARTITION_PRUNE":
                    edges.append((u_id, v_id, "prune_first"))
                elif u.role == "INDEX_SCAN" and v.role in ("JOIN_STRATEGY", "CACHE_POLICY", "RESULT_MATERIALIZE"):
                    edges.append((u_id, v_id, "scan_before_downstream"))
                elif u.role in ("JOIN_STRATEGY", "CACHE_POLICY", "MEMORY_QUOTA") and v.role == "RESULT_MATERIALIZE":
                    edges.append((u_id, v_id, "stages_before_materialize"))
                else:
                    u_set = set(u.node_ids)
                    v_set = set(v.node_ids)
                    shares_cache = bool(
                        (u_set & set(v.shared_cache_refs))
                        or (v_set & set(u.shared_cache_refs))
                    )
                    if shares_cache and u.role == "JOIN_STRATEGY" and v.role == "CACHE_POLICY" and u.fanout_factor >= 8.0:
                        edges.append((u_id, v_id, "cache_coherency_order"))
        return edges

    def order(
        self,
        stages: Sequence[StageGroup],
        *,
        strategy_hints: dict[str, str] | None = None,
        resource_hints: dict[str, str] | None = None,
    ) -> list[StageGroup]:
        by_id = {s.stage_id: s for s in stages}
        edges = self.build_edges(stages)
        adj: dict[str, set[str]] = {sid: set() for sid in by_id}
        indeg: dict[str, int] = {sid: 0 for sid in by_id}

        for u, v, _ in edges:
            if v not in adj[u]:
                adj[u].add(v)
                indeg[v] += 1

        available = [sid for sid, deg in indeg.items() if deg == 0]
        ordered: list[StageGroup] = []
        prev_strategy: str | None = None
        prev_res: str | None = None

        while available:
            def tie_key(sid: str) -> tuple[int, int, int, str]:
                st = by_id[sid]
                strat = (strategy_hints or {}).get(sid)
                res = (resource_hints or {}).get(sid)
                same_strat = 0 if (prev_strategy is not None and strat == prev_strategy) else 1
                same_res = 0 if (prev_res is not None and res == prev_res) else 1
                return (ROLE_ORDER.get(st.role, 99), same_strat, same_res, sid)

            available.sort(key=tie_key)
            chosen_id = available.pop(0)
            chosen = by_id[chosen_id]
            ordered.append(chosen)
            if strategy_hints and chosen_id in strategy_hints:
                prev_strategy = strategy_hints[chosen_id]
            if resource_hints and chosen_id in resource_hints:
                prev_res = resource_hints[chosen_id]

            for nxt in sorted(adj[chosen_id]):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    available.append(nxt)

        if len(ordered) != len(stages):
            raise ValueError("PrecedenceDAGGuard detected a cycle in must_precede constraints")
        return ordered

    def verify_sequence(self, ordered_stages: Sequence[StageGroup | dict[str, Any]]) -> dict[str, Any]:
        stage_objs: list[StageGroup] = []
        for s in ordered_stages:
            if isinstance(s, StageGroup):
                stage_objs.append(s)
            else:
                stage_objs.append(
                    StageGroup(
                        stage_id=str(s["stage_id"]),
                        role=str(s["role"]),
                        node_ids=list(s.get("node_ids", [])),
                        nodes=list(s.get("nodes", [])),
                        representative_embedding=list(s.get("representative_embedding", [0.0, 0.0, 1.0])),
                        max_memory_mb=float(s.get("max_memory_mb", 0.0)),
                        fanout_factor=float(s.get("fanout_factor", 0.0)),
                        min_structural_floor=s.get("min_structural_floor"),
                        all_jitter_samples=list(s.get("all_jitter_samples", [])),
                        contended_strategies=list(s.get("contended_strategies", [])),
                        shared_cache_refs=list(s.get("shared_cache_refs", [])),
                    )
                )

        pos = {s.stage_id: idx for idx, s in enumerate(stage_objs)}
        violations: list[dict[str, Any]] = []
        for u, v, reason in self.build_edges(stage_objs):
            if pos[u] >= pos[v]:
                violations.append({"before": u, "after": v, "reason": reason, "pos_before": pos[u], "pos_after": pos[v]})

        return {
            "passed": len(violations) == 0,
            "must_precede_violations": len(violations),
            "violations": violations,
        }


class CandidateStrategyProposer:
    """Synthesize candidate execution strategies purely from canonical plans & operator embeddings."""

    def __init__(self, *, equivalence_angle_deg: float = 1.0, affinity_angle_deg: float = 20.0) -> None:
        self.equivalence_angle_deg = float(equivalence_angle_deg)
        self.affinity_angle_deg = float(affinity_angle_deg)

    def propose(self, stage_group: StageGroup, raw_operators: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
        raw_pool: list[tuple[str, list[float]]] = list(CANONICAL_STRATEGIES)
        for op in list(stage_group.nodes) + list(raw_operators or []):
            nvec = _normalize_vec(op.get("embedding_vec", [0.0, 0.0, 1.0]))
            cid = _canonical_strategy_label(nvec, angle_tol_deg=self.equivalence_angle_deg)
            raw_pool.append((cid, nvec))

        # Collapse within 1.0 degree equivalence
        candidates: list[str] = []
        emb_vecs: dict[str, list[float]] = {}
        for cid, vec in raw_pool:
            if any(_cosine_angle_deg(vec, emb_vecs[existing]) <= self.equivalence_angle_deg for existing in candidates):
                continue
            candidates.append(cid)
            emb_vecs[cid] = vec

        hash_local_vec = [0.0, 0.0, 1.0]
        candidate_features: dict[str, dict[str, Any]] = {}
        n_nodes = max(1, len(stage_group.nodes))

        for cid in candidates:
            vec = emb_vecs[cid]
            aligned = 0
            contended = 0
            for op in stage_group.nodes:
                s_emb = _normalize_vec(op.get("embedding_vec", [0.0, 0.0, 1.0]))
                if _cosine_angle_deg(vec, s_emb) <= self.affinity_angle_deg:
                    aligned += 1
                con_list = [str(x) for x in op.get("contended_strategies", [])]
                if cid in con_list:
                    contended += 1
            uncontended_share = aligned / n_nodes
            skew_score = _cosine_angle_deg(vec, hash_local_vec)
            scalar_headroom_margin = 10.0 * uncontended_share - 0.03 * skew_score
            headroom_margin = scalar_headroom_margin - 6.0 * contended
            candidate_features[cid] = {
                "embedding_vec": vec,
                "uncontended_share": uncontended_share,
                "skew_score": skew_score,
                "contention_count": contended,
                "scalar_headroom_margin": scalar_headroom_margin,
                "headroom_margin": headroom_margin,
                "candidate_source": "strategy_proposer",
                "is_human_override_hint": False,
            }

        return {
            "candidates": candidates,
            "candidate_features": candidate_features,
        }


class Top2BatchVerifier:
    """Deterministic Top-1 / Top-2 SLA & contention verifier rescuing violations & flagging ties."""

    def __init__(
        self,
        *,
        uncertainty_margin: float = 0.25,
        min_structural_floor: float = 0.6,
        default_max_fanout_ratio: float = 6.0,
    ) -> None:
        self.uncertainty_margin = float(uncertainty_margin)
        self.min_structural_floor = float(min_structural_floor)
        self.default_max_fanout_ratio = float(default_max_fanout_ratio)

    @staticmethod
    def verify_strategy(
        strategy_id: str,
        candidate_features: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        cf = candidate_features.get(strategy_id)
        if cf is None:
            return {"passed": False, "code": "ERR_UNKNOWN_STRATEGY"}
        if int(cf.get("contention_count", 0)) > 0:
            return {"passed": False, "code": "ERR_STRATEGY_CONTENTION"}
        if float(cf.get("uncontended_share", 0.0)) < 0.50:
            return {"passed": False, "code": "ERR_LOW_OPERATOR_AFFINITY"}
        return {"passed": True, "code": None}

    def verify_resource(
        self,
        resource: dict[str, Any],
        stage_group: StageGroup,
    ) -> dict[str, Any]:
        req_mem = stage_group.max_memory_mb
        eff_floor = stage_group.min_structural_floor
        t = float(resource["worker_threads"])
        mem = float(resource["memory_quota_mb"])
        overhead = float(resource.get("skew_overhead", 0.0))
        max_ratio = float(resource.get("max_fanout_ratio", self.default_max_fanout_ratio))

        if mem < req_mem - 1e-9:
            return {"passed": False, "code": "ERR_INSUFFICIENT_MEMORY"}
        enforce_floor = stage_group.role not in ("PARTITION_PRUNE", "INDEX_SCAN")
        if enforce_floor and eff_floor is not None and ((t / 2.0) > eff_floor + 1e-6 or overhead > eff_floor + 1e-6):
            return {"passed": False, "code": "ERR_SKEW_FLOOR_VIOLATION"}
        if (req_mem / max(t, 1e-6)) > max_ratio + 1e-6:
            return {"passed": False, "code": "ERR_EXCESSIVE_FANOUT_RATIO"}
        return {"passed": True, "code": None}

    def resolve_strategy(
        self,
        ranked_strategies: Sequence[str],
        candidate_features: dict[str, dict[str, Any]],
        *,
        margin: float,
        case_id: str,
        group_id: str,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        if not ranked_strategies:
            raise ValueError("ranked_strategies must be non-empty")
        top1 = ranked_strategies[0]
        top2 = ranked_strategies[1] if len(ranked_strategies) > 1 else None
        v1 = self.verify_strategy(top1, candidate_features)
        v2 = self.verify_strategy(top2, candidate_features) if top2 is not None else {"passed": False, "code": "ERR_NONE"}

        repair_pair: RepairPair | None = None
        top2_card: dict[str, Any] | None = None

        if not v1["passed"] and top2 is not None and v2["passed"]:
            status = "AUTO_RESCUED_VIOLATION"
            chosen = top2
            repair_pair = RepairPair(
                case_id=case_id,
                group_id=group_id,
                state=dict(state),
                failed_action=top1,
                violation_code=str(v1["code"]),
                repair_action=top2,
                repair_reward=1.0,
                advantage=1.0,
            )
        elif v1["passed"] and top2 is not None and v2["passed"] and margin < self.uncertainty_margin:
            status = "TRUE_EQUIVALENT_TIE"
            chosen = top1
            top2_card = {
                "kind": "strategy",
                "candidates": [top1, top2],
                "margin": margin,
            }
        elif v1["passed"]:
            status = "VERIFIED_TOP1"
            chosen = top1
        else:
            valid_rest = [a for a in ranked_strategies if self.verify_strategy(a, candidate_features)["passed"]]
            chosen = valid_rest[0] if valid_rest else top1
            status = "AUTO_RESCUED_VIOLATION" if valid_rest else "UNVERIFIED_FALLBACK"
            if valid_rest and chosen != top1:
                repair_pair = RepairPair(
                    case_id=case_id,
                    group_id=group_id,
                    state=dict(state),
                    failed_action=top1,
                    violation_code=str(v1["code"]),
                    repair_action=chosen,
                    repair_reward=1.0,
                    advantage=1.0,
                )

        final_ver = self.verify_strategy(chosen, candidate_features)
        return {
            "chosen": chosen,
            "status": status,
            "verified": bool(final_ver["passed"]),
            "repair_pair": repair_pair,
            "top2_card": top2_card,
        }

    def resolve_resource(
        self,
        ranked_resources: Sequence[dict[str, Any]],
        stage_group: StageGroup,
        *,
        margin: float,
        case_id: str,
        group_id: str,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        if not ranked_resources:
            raise ValueError("ranked_resources must be non-empty")
        top1 = ranked_resources[0]
        top2 = ranked_resources[1] if len(ranked_resources) > 1 else None
        v1 = self.verify_resource(top1, stage_group)
        v2 = self.verify_resource(top2, stage_group) if top2 is not None else {"passed": False, "code": "ERR_NONE"}

        repair_pair: RepairPair | None = None
        top2_card: dict[str, Any] | None = None

        if not v1["passed"] and top2 is not None and v2["passed"]:
            status = "AUTO_RESCUED_VIOLATION"
            chosen = top2
            repair_pair = RepairPair(
                case_id=case_id,
                group_id=group_id,
                state=dict(state),
                failed_action=str(top1["id"]),
                violation_code=str(v1["code"]),
                repair_action=str(top2["id"]),
                repair_reward=1.0,
                advantage=1.0,
            )
        elif v1["passed"] and top2 is not None and v2["passed"] and margin < self.uncertainty_margin:
            status = "TRUE_EQUIVALENT_TIE"
            chosen = top1
            top2_card = {
                "kind": "resource",
                "candidates": [str(top1["id"]), str(top2["id"])],
                "margin": margin,
            }
        elif v1["passed"]:
            status = "VERIFIED_TOP1"
            chosen = top1
        else:
            valid_rest = [r for r in ranked_resources if self.verify_resource(r, stage_group)["passed"]]
            chosen = valid_rest[0] if valid_rest else top1
            status = "AUTO_RESCUED_VIOLATION" if valid_rest else "UNVERIFIED_FALLBACK"
            if valid_rest and chosen["id"] != top1["id"]:
                repair_pair = RepairPair(
                    case_id=case_id,
                    group_id=group_id,
                    state=dict(state),
                    failed_action=str(top1["id"]),
                    violation_code=str(v1["code"]),
                    repair_action=str(chosen["id"]),
                    repair_reward=1.0,
                    advantage=1.0,
                )

        final_ver = self.verify_resource(chosen, stage_group)
        return {
            "chosen": chosen,
            "status": status,
            "verified": bool(final_ver["passed"]),
            "repair_pair": repair_pair,
            "top2_card": top2_card,
        }


class ScopedStrategyCascade:
    """Stage 4: HASH_LOCAL scope lock + Upstream-Confidence Guard + T0.5 Twin Memory + T1 Tree + T2 Committee."""

    def __init__(
        self,
        *,
        twin_memory: TwinRevisionMemory | None = None,
        upstream_conf_threshold: float = 0.85,
        upstream_affinity_threshold: float = 0.90,
    ) -> None:
        self.twin_memory = twin_memory if twin_memory is not None else TwinRevisionMemory()
        self.upstream_conf_threshold = float(upstream_conf_threshold)
        self.upstream_affinity_threshold = float(upstream_affinity_threshold)
        self.proposer = CandidateStrategyProposer()
        self.tier1_tree: Tier0LookupTree | None = None
        self.labels: list[str] = []

    @staticmethod
    def _group_state(stage_group: StageGroup, candidate_features: dict[str, dict[str, Any]]) -> dict[str, Any]:
        hl_feat = candidate_features.get("HASH_LOCAL", {})
        return {
            "role": stage_group.role,
            "max_memory_mb": stage_group.max_memory_mb,
            "fanout_factor": stage_group.fanout_factor,
            "embed_x": round(stage_group.representative_embedding[0], 3),
            "embed_y": round(stage_group.representative_embedding[1], 3),
            "embed_z": round(stage_group.representative_embedding[2], 3),
            "hash_local_share": float(hl_feat.get("uncontended_share", 0.0)),
            "hash_local_contended": int(hl_feat.get("contention_count", 0)),
        }

    def fit(self, workloads: Sequence[dict[str, Any]]) -> "ScopedStrategyCascade":
        rows: list[dict[str, Any]] = []
        label_set: set[str] = set()
        grouper = SubgoalGrouper()

        for wl in workloads:
            groups = grouper.group(wl.get("raw_operators", []))
            shipped = wl.get("shipped_stages", [])
            node_to_strategy: dict[str, str] = {}
            for st in shipped:
                strat = st.get("strategy_id") or _canonical_strategy_label(st.get("embedding_vec", [0.0, 0.0, 1.0]))
                for nid in st.get("node_ids", []):
                    node_to_strategy[str(nid)] = str(strat)

            for grp in groups:
                votes = Counter(node_to_strategy.get(nid) for nid in grp.node_ids if nid in node_to_strategy)
                if not votes:
                    continue
                target_strategy = votes.most_common(1)[0][0]
                proposed = self.proposer.propose(grp, wl.get("raw_operators", []))
                cands = proposed["candidates"]
                if target_strategy not in cands:
                    continue
                state = self._group_state(grp, proposed["candidate_features"])
                rows.append({"state": state, "target": target_strategy})
                label_set.add(target_strategy)

        self.labels = sorted(label_set) if label_set else [s for s, _ in CANONICAL_STRATEGIES]
        if rows:
            schema = {
                "role": "category",
                "max_memory_mb": "number",
                "fanout_factor": "number",
                "embed_x": "number",
                "embed_y": "number",
                "embed_z": "number",
                "hash_local_share": "number",
            }
            self.tier1_tree = Tier0LookupTree(
                features=schema,
                labels=self.labels,
                min_support=2,
                min_bucket_support=2,
                min_bucket_purity=0.85,
                min_margin=0.25,
                max_entropy=0.60,
            ).fit(rows)
        return self

    def decide_stage(
        self,
        stage_group: StageGroup,
        workload: dict[str, Any],
        *,
        upstream_strategy: str | None = None,
        upstream_confidence: float = 0.0,
        enable_upstream_confidence_guard: bool = True,
    ) -> dict[str, Any]:
        proposed = self.proposer.propose(stage_group, workload.get("raw_operators", []))
        candidates = proposed["candidates"]
        cand_feats = proposed["candidate_features"]
        state = self._group_state(stage_group, cand_feats)

        scalar_ranked = sorted(
            candidates,
            key=lambda cid: (
                -float(cand_feats[cid].get("scalar_headroom_margin", cand_feats[cid]["headroom_margin"])),
                -float(cand_feats[cid]["uncontended_share"]),
                float(cand_feats[cid]["skew_score"]),
                cid,
            ),
        )
        ver_ranked = sorted(
            candidates,
            key=lambda cid: (
                -float(cand_feats[cid]["headroom_margin"]),
                -float(cand_feats[cid]["uncontended_share"]),
                int(cand_feats[cid]["contention_count"]),
                float(cand_feats[cid]["skew_score"]),
                cid,
            ),
        )
        s_top1 = float(cand_feats[scalar_ranked[0]].get("scalar_headroom_margin", cand_feats[scalar_ranked[0]]["headroom_margin"]))
        s_top2 = float(cand_feats[scalar_ranked[1]].get("scalar_headroom_margin", cand_feats[scalar_ranked[1]]["headroom_margin"])) if len(scalar_ranked) > 1 else s_top1 - 1.0
        scalar_margin = max(0.0, min(1.0, (s_top1 - s_top2) / 5.0))

        # Naive unprotected T0 ablation: blindly propagates upstream strategy without confidence/affinity guard
        if (
            not enable_upstream_confidence_guard
            and upstream_strategy is not None
            and upstream_strategy in cand_feats
        ):
            ordered = [upstream_strategy] + [c for c in ver_ranked if c != upstream_strategy]
            return {
                "action": upstream_strategy,
                "ranked_strategies": ordered,
                "tier_used": "T0_NAIVE_UNPROTECTED_INHERIT",
                "confidence": float(upstream_confidence),
                "margin": 0.9,
                "used_twin_memory": False,
                "candidate_features": cand_feats,
                "state": state,
            }

        # Tier 0a: HASH_LOCAL 100% Uncontended Scope Lock
        if "HASH_LOCAL" in cand_feats:
            hf = cand_feats["HASH_LOCAL"]
            if float(hf["uncontended_share"]) >= 1.0 - 1e-9 and int(hf["contention_count"]) == 0:
                ordered = ["HASH_LOCAL"] + [c for c in ver_ranked if c != "HASH_LOCAL"]
                return {
                    "action": "HASH_LOCAL",
                    "ranked_strategies": ordered,
                    "tier_used": "T0_HASH_LOCAL_LOCK",
                    "confidence": 1.0,
                    "margin": 1.0,
                    "used_twin_memory": False,
                    "candidate_features": cand_feats,
                    "state": state,
                }

        # Tier 0b: Upstream-Confidence Guard (Prevent Stage 1 -> Stage 2 chain poisoning)
        if (
            upstream_strategy is not None
            and upstream_strategy in cand_feats
            and upstream_confidence >= self.upstream_conf_threshold
            and float(cand_feats[upstream_strategy]["uncontended_share"]) >= self.upstream_affinity_threshold
            and int(cand_feats[upstream_strategy]["contention_count"]) == 0
        ):
            ordered = [upstream_strategy] + [c for c in ver_ranked if c != upstream_strategy]
            return {
                "action": upstream_strategy,
                "ranked_strategies": ordered,
                "tier_used": "T0_UPSTREAM_INHERIT",
                "confidence": float(upstream_confidence),
                "margin": 0.9,
                "used_twin_memory": False,
                "candidate_features": cand_feats,
                "state": state,
            }

        # Tier 0.5: Causal TwinRevisionMemory
        fam_id = workload.get("family_id") or workload.get("group_id")
        q_ts = workload.get("captured_at")
        twin_res = self.twin_memory.lookup(
            state,
            candidates,
            family_id=str(fam_id) if fam_id is not None else None,
            query_ts=float(q_ts) if q_ts is not None else None,
            part_signature=stage_group.role,
        )
        if not twin_res["abstained"] and twin_res["action"] is not None:
            chosen = twin_res["action"]
            ordered = [chosen] + [c for c in ver_ranked if c != chosen]
            return {
                "action": chosen,
                "ranked_strategies": ordered,
                "tier_used": "T0.5_TWIN_MEMORY",
                "confidence": float(twin_res["confidence"]),
                "margin": 0.85,
                "used_twin_memory": True,
                "twin_match_kind": twin_res["match_kind"],
                "candidate_features": cand_feats,
                "state": state,
            }

        # Tier 1: Regularized Tree
        t1_res = None
        if self.tier1_tree is not None:
            t1_res = self.tier1_tree.predict(state, candidates)
            if not t1_res["abstained"] and t1_res["action"] is not None:
                chosen = t1_res["action"]
                ordered = [chosen] + [c for c in ver_ranked if c != chosen]
                return {
                    "action": chosen,
                    "ranked_strategies": ordered,
                    "tier_used": "T1_LOOKUP_TREE",
                    "confidence": float(t1_res["confidence"]),
                    "margin": float(t1_res["margin"]),
                    "used_twin_memory": False,
                    "candidate_features": cand_feats,
                    "state": state,
                }

        # Tier 2: Multi-View Committee (workload_context_view vs operator_graph_metrics_view)
        def workload_context_view(st: dict[str, Any], legal: list[str]) -> dict[str, Any]:
            if t1_res is not None and t1_res.get("preferred") in legal and t1_res.get("support", 0) >= 1:
                pref = t1_res["preferred"]
                return {"abstained": False, "action": pref, "confidence": float(t1_res.get("confidence", 0.6))}
            return {"abstained": False, "action": scalar_ranked[0], "confidence": 0.6}

        def operator_graph_metrics_view(st: dict[str, Any], legal: list[str]) -> dict[str, Any]:
            if len(scalar_ranked) > 1 and scalar_margin < 0.25:
                return {"abstained": True, "action": None, "confidence": 0.0}
            return {"abstained": False, "action": scalar_ranked[0], "confidence": 0.7}

        committee = CommitteeDisagreementGate(
            {
                "workload_context_view": workload_context_view,
                "operator_graph_metrics_view": operator_graph_metrics_view,
            }
        )
        comm_res = committee.predict(state, candidates)
        if not comm_res["abstained"] and comm_res["action"] is not None:
            chosen = comm_res["action"]
            ordered = [chosen] + [c for c in ver_ranked if c != chosen]
            return {
                "action": chosen,
                "ranked_strategies": ordered,
                "tier_used": "T2_MULTI_VIEW_COMMITTEE",
                "confidence": float(comm_res["confidence"]),
                "margin": scalar_margin,
                "used_twin_memory": False,
                "candidate_features": cand_feats,
                "state": state,
            }

        ordered_esc = [scalar_ranked[0]] + [c for c in ver_ranked if c != scalar_ranked[0]]
        return {
            "action": scalar_ranked[0],
            "ranked_strategies": ordered_esc,
            "tier_used": "T2_COMMITTEE_ESCALATED",
            "confidence": float(comm_res["confidence"]),
            "margin": min(0.10, scalar_margin),
            "used_twin_memory": False,
            "candidate_features": cand_feats,
            "state": state,
        }


class FullProgramComposer:
    """End-to-end 5-stage causal pipeline composer with dual chain replay."""

    def __init__(
        self,
        *,
        twin_memory: TwinRevisionMemory | None = None,
        uncertainty_margin: float = 0.25,
        min_structural_floor: float = 0.6,
    ) -> None:
        self.twin_memory = twin_memory if twin_memory is not None else TwinRevisionMemory()
        self.grouper = SubgoalGrouper(min_structural_floor=min_structural_floor)
        self.skeleton_selector = PrimarySkeletonSelector(min_structural_floor=min_structural_floor)
        self.dag_guard = PrecedenceDAGGuard()
        self.strategy_cascade = ScopedStrategyCascade(twin_memory=self.twin_memory)
        self.residual_ranker = ResidualDeltaRanker(min_structural_floor=min_structural_floor)
        self.batch_verifier = Top2BatchVerifier(
            uncertainty_margin=uncertainty_margin,
            min_structural_floor=min_structural_floor,
        )
        self.min_structural_floor = float(min_structural_floor)

    def fit(self, workloads: Sequence[dict[str, Any]]) -> "FullProgramComposer":
        if not workloads:
            return self
        self.skeleton_selector.fit(workloads)
        self.strategy_cascade.fit(workloads)

        res_samples: list[dict[str, Any]] = []
        for wl in workloads:
            catalog = {str(r["id"]): r for r in wl.get("resource_catalog", [])}
            groups = self.grouper.group(wl.get("raw_operators", []))
            chain_info = self.skeleton_selector.select(wl, groups, wl.get("resource_catalog", []))
            op_map = {str(s["node_id"]): s for s in wl.get("raw_operators", [])}
            shipped = wl.get("shipped_stages", [])

            for st in shipped:
                role = str(st.get("role"))
                if role == "PARTITION_PRUNE":
                    continue
                ship_res = catalog.get(str(st.get("resource_id")))
                if ship_res is None:
                    continue
                anchor_res = chain_info["scan_resource"] if role == "INDEX_SCAN" else chain_info["cache_resource"]
                ops = [op_map[nid] for nid in st.get("node_ids", []) if nid in op_map]
                req_mem = max((float(s.get("required_memory_mb", 10.0)) for s in ops), default=10.0)
                fanout = max((float(s.get("fanout_factor", req_mem)) for s in ops), default=req_mem)
                jitters = [float(r) for s in ops for r in s.get("skew_jitter_samples", [])]
                eff_floor = effective_structural_floor(jitters, min_structural_floor=self.min_structural_floor)
                needs_floor_step_down = (
                    role not in ("PARTITION_PRUNE", "INDEX_SCAN")
                    and eff_floor is not None
                    and (float(anchor_res["worker_threads"]) / 2.0) > eff_floor + 1e-6
                )
                if float(ship_res["worker_threads"]) < float(anchor_res["worker_threads"]) - 1e-6 and (
                    needs_floor_step_down or float(ship_res["memory_quota_mb"]) <= float(anchor_res["memory_quota_mb"]) + 1e-6
                ):
                    delta_cls = "STEP_DOWN_CONCURRENCY"
                elif float(ship_res["memory_quota_mb"]) > float(anchor_res["memory_quota_mb"]) + 1e-6:
                    delta_cls = "EXPAND_MEMORY_QUOTA"
                elif float(ship_res["worker_threads"]) < float(anchor_res["worker_threads"]) - 1e-6:
                    delta_cls = "STEP_DOWN_CONCURRENCY"
                else:
                    delta_cls = "KEEP_DEFAULT"
                res_samples.append(
                    {
                        "primary_resource": anchor_res,
                        "workload_profile": {
                            "required_memory_mb": req_mem,
                            "fanout_factor": fanout,
                            "skew_jitter_samples": jitters,
                        },
                        "delta_class": delta_cls,
                    }
                )
        if res_samples:
            self.residual_ranker.fit(res_samples)
        return self

    def compose_pipeline(
        self,
        workload: dict[str, Any],
        *,
        chain_mode: str = "free_running",
        enable_upstream_confidence_guard: bool = True,
    ) -> dict[str, Any]:
        if chain_mode not in ("free_running", "oracle_upstream", "naive_unprotected_t0"):
            raise ValueError(f"unsupported chain_mode: {chain_mode!r}")

        guard_enabled = bool(enable_upstream_confidence_guard) and chain_mode != "naive_unprotected_t0"
        effective_mode = "free_running" if chain_mode == "naive_unprotected_t0" else chain_mode

        catalog = [dict(r) for r in workload.get("resource_catalog", [])]
        catalog_by_id = {str(r["id"]): r for r in catalog}
        groups = self.grouper.group(workload.get("raw_operators", []))
        chain_info = self.skeleton_selector.select(workload, groups, catalog)

        upstream_strategy: str | None = None
        upstream_conf: float = 0.0
        primary_resource: dict[str, Any] = dict(chain_info["primary_resource"])

        if effective_mode == "oracle_upstream":
            for st in workload.get("shipped_stages", []):
                if st.get("role") == "PARTITION_PRUNE":
                    upstream_strategy = str(
                        st.get("strategy_id") or _canonical_strategy_label(st.get("embedding_vec", [0.0, 0.0, 1.0]))
                    )
                    upstream_conf = 1.0
                    if str(st.get("resource_id")) in catalog_by_id:
                        primary_resource = dict(catalog_by_id[str(st["resource_id"])])
                    break

        ordered_groups = self.dag_guard.order(groups)

        composed_stages: list[dict[str, Any]] = []
        repair_pairs: list[RepairPair] = []
        top2_cards: list[dict[str, Any]] = []
        workload_id = str(workload.get("workload_id", "workload"))
        fam_id = str(workload.get("family_id") or workload.get("group_id") or workload_id)

        for grp in ordered_groups:
            is_primary = grp.role == "PARTITION_PRUNE"
            strat_raw = self.strategy_cascade.decide_stage(
                grp,
                workload,
                upstream_strategy=None if is_primary else upstream_strategy,
                upstream_confidence=0.0 if is_primary else upstream_conf,
                enable_upstream_confidence_guard=guard_enabled,
            )
            strat_ver = self.batch_verifier.resolve_strategy(
                strat_raw["ranked_strategies"],
                strat_raw["candidate_features"],
                margin=float(strat_raw["margin"]),
                case_id=f"{workload_id}:{grp.stage_id}:strategy",
                group_id=fam_id,
                state=strat_raw["state"],
            )
            chosen_strategy = strat_ver["chosen"]
            if strat_ver["repair_pair"] is not None:
                repair_pairs.append(strat_ver["repair_pair"])
            if strat_ver["top2_card"] is not None:
                top2_cards.append({"stage_id": grp.stage_id, **strat_ver["top2_card"]})

            if is_primary and effective_mode == "free_running":
                upstream_strategy = chosen_strategy
                upstream_conf = float(strat_raw["confidence"])

            if is_primary:
                ranked_res = [primary_resource] + [
                    r for r in sorted(catalog, key=lambda c: (-float(c["worker_threads"]), float(c["memory_quota_mb"]), str(c["id"])))
                    if r["id"] != primary_resource["id"]
                ]
                res_margin = 1.0
                delta_pred = {"delta_class": "KEEP_DEFAULT", "confidence": 1.0, "margin": 1.0}
            else:
                profile = {
                    "required_memory_mb": grp.max_memory_mb,
                    "fanout_factor": grp.fanout_factor,
                    "skew_jitter_samples": grp.all_jitter_samples,
                }
                base_res = chain_info["scan_resource"] if grp.role == "INDEX_SCAN" else chain_info["cache_resource"]
                delta_pred = self.residual_ranker.predict_delta(
                    {"primary_resource": base_res, "workload_profile": profile}
                )
                probs = delta_pred["probs"]
                ranked_deltas = sorted(probs.keys(), key=lambda k: (-probs[k], k))
                enforce_floor = grp.role not in ("PARTITION_PRUNE", "INDEX_SCAN")
                top1_cand = self.residual_ranker.resolve_catalog_candidate(
                    ranked_deltas[0], base_res, catalog, profile, enforce_sla_floor=enforce_floor
                )["candidate"]
                top2_cand = self.residual_ranker.resolve_catalog_candidate(
                    ranked_deltas[1], base_res, catalog, profile, enforce_sla_floor=enforce_floor
                )["candidate"]
                ranked_res = [top1_cand]
                if top2_cand["id"] != top1_cand["id"]:
                    ranked_res.append(top2_cand)
                else:
                    for c in sorted(
                        catalog,
                        key=lambda x: (
                            abs(float(x["worker_threads"]) - float(top1_cand["worker_threads"])),
                            abs(float(x["memory_quota_mb"]) - float(top1_cand["memory_quota_mb"])),
                            str(x["id"]),
                        ),
                    ):
                        if c["id"] != top1_cand["id"]:
                            ranked_res.append(c)
                            break
                res_margin = float(delta_pred["margin"])

            res_ver = self.batch_verifier.resolve_resource(
                ranked_res,
                grp,
                margin=res_margin,
                case_id=f"{workload_id}:{grp.stage_id}:resource",
                group_id=fam_id,
                state={"required_memory_mb": grp.max_memory_mb, "role": grp.role},
            )
            chosen_res = res_ver["chosen"]
            if res_ver["repair_pair"] is not None:
                repair_pairs.append(res_ver["repair_pair"])
            if res_ver["top2_card"] is not None:
                top2_cards.append({"stage_id": grp.stage_id, **res_ver["top2_card"]})

            if is_primary and effective_mode == "free_running":
                primary_resource = dict(chosen_res)

            stage_top2_strategies = (
                strat_ver["top2_card"]["candidates"]
                if strat_ver["top2_card"] is not None
                else [chosen_strategy]
            )
            stage_top2_res = (
                res_ver["top2_card"]["candidates"]
                if res_ver["top2_card"] is not None
                else [str(chosen_res["id"])]
            )
            composed_stages.append(
                {
                    "stage_id": grp.stage_id,
                    "role": grp.role,
                    "node_ids": list(grp.node_ids),
                    "nodes": list(grp.nodes),
                    "representative_embedding": list(grp.representative_embedding),
                    "max_memory_mb": grp.max_memory_mb,
                    "fanout_factor": grp.fanout_factor,
                    "min_structural_floor": grp.min_structural_floor,
                    "all_jitter_samples": list(grp.all_jitter_samples),
                    "contended_strategies": list(grp.contended_strategies),
                    "shared_cache_refs": list(grp.shared_cache_refs),
                    "strategy_id": chosen_strategy,
                    "embedding_vec": list(strat_raw["candidate_features"][chosen_strategy]["embedding_vec"]),
                    "strategy_tier": strat_raw["tier_used"],
                    "strategy_status": strat_ver["status"],
                    "strategy_verified": strat_ver["verified"],
                    "used_twin_memory": bool(strat_raw.get("used_twin_memory", False)),
                    "top2_strategy_candidates": stage_top2_strategies,
                    "resource_id": str(chosen_res["id"]),
                    "resource": dict(chosen_res),
                    "delta_class": delta_pred["delta_class"],
                    "resource_status": res_ver["status"],
                    "resource_verified": res_ver["verified"],
                    "top2_resource_candidates": stage_top2_res,
                    "has_top2_card": (strat_ver["top2_card"] is not None) or (res_ver["top2_card"] is not None),
                    "stage_verified": bool(strat_ver["verified"] and res_ver["verified"]),
                }
            )

        strat_hints = {st["stage_id"]: st["strategy_id"] for st in composed_stages}
        res_hints = {st["stage_id"]: st["resource_id"] for st in composed_stages}
        reordered_groups = self.dag_guard.order(groups, strategy_hints=strat_hints, resource_hints=res_hints)
        stage_by_id = {st["stage_id"]: st for st in composed_stages}
        final_stages = [stage_by_id[g.stage_id] for g in reordered_groups]
        dag_ver = self.dag_guard.verify_sequence(final_stages)

        return {
            "workload_id": workload_id,
            "family_id": fam_id,
            "chain_mode": chain_mode,
            "primary_chain": chain_info,
            "stages": final_stages,
            "dag_verification": dag_ver,
            "repair_pairs": [rp.to_dict() for rp in repair_pairs],
            "top2_operator_cards": top2_cards,
        }


class ProgramEditScorer:
    """Grade synthesized pipelines by node-level equivalence coverage & operator edit clicks."""

    def __init__(self, *, min_structural_floor: float = 0.6) -> None:
        self.min_structural_floor = float(min_structural_floor)

    def score_pipeline(self, synthesized: dict[str, Any], reference_workload: dict[str, Any]) -> dict[str, Any]:
        catalog = {str(r["id"]): dict(r) for r in reference_workload.get("resource_catalog", [])}
        op_map = {str(s["node_id"]): s for s in reference_workload.get("raw_operators", [])}

        synth_by_node: dict[str, dict[str, Any]] = {}
        for st in synthesized.get("stages", []):
            for nid in st.get("node_ids", []):
                synth_by_node[str(nid)] = st

        ship_by_node: dict[str, dict[str, Any]] = {}
        for st in reference_workload.get("shipped_stages", []):
            for nid in st.get("node_ids", []):
                ship_by_node[str(nid)] = st

        total_nodes = 0
        strat_equiv_hits = 0
        resource_equiv_hits = 0

        for nid, op in op_map.items():
            s_synth = synth_by_node.get(nid)
            s_ship = ship_by_node.get(nid)
            if s_synth is None or s_ship is None:
                continue
            total_nodes += 1

            ship_strat = str(s_ship.get("strategy_id") or _canonical_strategy_label(s_ship.get("embedding_vec", [0.0, 0.0, 1.0])))
            valid_alt_strats = {str(a) for a in s_ship.get("valid_alternative_strategies", [])} | {ship_strat}
            strat_match = s_synth["strategy_id"] in valid_alt_strats
            if not strat_match and s_ship.get("embedding_vec") is not None:
                strat_match = _cosine_angle_deg(s_synth["embedding_vec"], s_ship["embedding_vec"]) <= 1.0
            if strat_match:
                strat_equiv_hits += 1

            ship_res = catalog.get(str(s_ship.get("resource_id")))
            synth_res = s_synth.get("resource")
            if ship_res is not None and synth_res is not None:
                profile = {
                    "required_memory_mb": float(op.get("required_memory_mb", 0.0)),
                    "skew_jitter_samples": list(op.get("skew_jitter_samples", [])),
                }
                valid_alt_res = {str(r) for r in s_ship.get("valid_alternative_resources", [])} | {str(ship_res["id"])}
                phys = score_resource_equivalence(
                    synth_res,
                    ship_res,
                    profile,
                    min_structural_floor=self.min_structural_floor,
                )
                if str(synth_res["id"]) in valid_alt_res or phys["resource_equivalence_match"]:
                    resource_equiv_hits += 1

        stages = synthesized.get("stages", [])
        zero_edit_stages = 0
        top2_assist_stages = 0
        verified_stages = 0
        auto_rescued_violations = 0
        true_equivalent_ties = 0
        top2_tie_hits = 0
        clicks = 0

        for st in stages:
            if st.get("stage_verified", False):
                verified_stages += 1
            if st.get("strategy_status") == "AUTO_RESCUED_VIOLATION":
                auto_rescued_violations += 1
            if st.get("resource_status") == "AUTO_RESCUED_VIOLATION":
                auto_rescued_violations += 1

            is_tie = (
                st.get("strategy_status") == "TRUE_EQUIVALENT_TIE"
                or st.get("resource_status") == "TRUE_EQUIVALENT_TIE"
            )
            if is_tie:
                true_equivalent_ties += 1

            ship_matches = [ship_by_node[nid] for nid in st.get("node_ids", []) if nid in ship_by_node]
            if not ship_matches:
                continue

            ship_stage = ship_matches[0]
            ship_strat = str(ship_stage.get("strategy_id") or _canonical_strategy_label(ship_stage.get("embedding_vec", [0.0, 0.0, 1.0])))
            valid_strats = {str(a) for a in ship_stage.get("valid_alternative_strategies", [])} | {ship_strat}
            ship_res_id = str(ship_stage.get("resource_id"))
            valid_res_ids = {str(r) for r in ship_stage.get("valid_alternative_resources", [])} | {ship_res_id}

            top1_strat_ok = st["strategy_id"] in valid_strats
            ship_res = catalog.get(ship_res_id)
            synth_res = st.get("resource")
            profile = {
                "required_memory_mb": float(st.get("max_memory_mb", 0.0)),
                "skew_jitter_samples": list(st.get("all_jitter_samples", [])),
            }
            top1_res_ok = bool(
                synth_res is not None
                and ship_res is not None
                and (
                    str(synth_res["id"]) in valid_res_ids
                    or score_resource_equivalence(
                        synth_res,
                        ship_res,
                        profile,
                        min_structural_floor=self.min_structural_floor,
                    )["resource_equivalence_match"]
                )
            )

            strat_in_top2 = top1_strat_ok or any(a in valid_strats for a in st.get("top2_strategy_candidates", []))
            res_in_top2 = top1_res_ok or any(
                (
                    r in valid_res_ids
                    or (
                        r in catalog
                        and ship_res is not None
                        and score_resource_equivalence(
                            catalog[r],
                            ship_res,
                            profile,
                            min_structural_floor=self.min_structural_floor,
                        )["resource_equivalence_match"]
                    )
                )
                for r in st.get("top2_resource_candidates", [])
            )
            if is_tie and strat_in_top2 and res_in_top2:
                top2_tie_hits += 1

            if top1_strat_ok and top1_res_ok and st.get("stage_verified", False):
                zero_edit_stages += 1
            else:
                if st.get("has_top2_card") and strat_in_top2 and res_in_top2:
                    top2_assist_stages += 1
                    clicks += 1
                else:
                    clicks += 3

        n_stages = max(1, len(stages))
        dag_violations = int(synthesized.get("dag_verification", {}).get("must_precede_violations", 0))
        repair_pairs_logged = len(synthesized.get("repair_pairs", []))
        return {
            "total_nodes": total_nodes,
            "node_strategy_equivalence_rate": strat_equiv_hits / max(1, total_nodes),
            "node_resource_equivalence_rate": resource_equiv_hits / max(1, total_nodes),
            "total_stages": len(stages),
            "zero_edit_stage_rate": zero_edit_stages / n_stages,
            "top2_assist_stage_rate": top2_assist_stages / n_stages,
            "auto_rescued_violations": auto_rescued_violations,
            "repair_pairs_logged": repair_pairs_logged,
            "true_equivalent_ties": true_equivalent_ties,
            "top2_tie_hits": top2_tie_hits,
            "top2_recall": (top2_tie_hits / true_equivalent_ties) if true_equivalent_ties > 0 else 1.0,
            "must_precede_violations": dag_violations,
            "verifier_pass_rate": verified_stages / n_stages,
            "estimated_operator_clicks": clicks,
        }

    def score_batch(self, pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
        per_wl = [self.score_pipeline(synth, ref) for synth, ref in pairs]
        n_wl = max(1, len(per_wl))
        total_nodes = sum(p["total_nodes"] for p in per_wl)
        total_stages = sum(p["total_stages"] for p in per_wl)
        total_ties = sum(p["true_equivalent_ties"] for p in per_wl)
        total_tie_hits = sum(p["top2_tie_hits"] for p in per_wl)
        return {
            "workloads": len(per_wl),
            "total_nodes": total_nodes,
            "total_stages": total_stages,
            "node_strategy_equivalence_rate": sum(
                p["node_strategy_equivalence_rate"] * p["total_nodes"] for p in per_wl
            ) / max(1, total_nodes),
            "node_resource_equivalence_rate": sum(
                p["node_resource_equivalence_rate"] * p["total_nodes"] for p in per_wl
            ) / max(1, total_nodes),
            "zero_edit_stage_rate": sum(p["zero_edit_stage_rate"] * p["total_stages"] for p in per_wl) / max(1, total_stages),
            "top2_assist_stage_rate": sum(p["top2_assist_stage_rate"] * p["total_stages"] for p in per_wl) / max(1, total_stages),
            "auto_rescued_violations": sum(p["auto_rescued_violations"] for p in per_wl),
            "repair_pairs_logged": sum(p["repair_pairs_logged"] for p in per_wl),
            "true_equivalent_ties": total_ties,
            "top2_tie_hits": total_tie_hits,
            "top2_recall": (total_tie_hits / total_ties) if total_ties > 0 else 1.0,
            "must_precede_violations": sum(p["must_precede_violations"] for p in per_wl),
            "verifier_pass_rate": sum(
                p["verifier_pass_rate"] * p["total_stages"] for p in per_wl
            ) / max(1, total_stages),
            "estimated_operator_clicks": sum(p["estimated_operator_clicks"] for p in per_wl),
            "mean_clicks_per_workload": sum(p["estimated_operator_clicks"] for p in per_wl) / n_wl,
        }


def evaluate_oracle_vs_free_running(
    composer: FullProgramComposer,
    workloads: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare oracle_upstream, free_running (guarded), and naive_unprotected_t0 on an explicit test split."""
    scorer = ProgramEditScorer(min_structural_floor=composer.min_structural_floor)
    oracle_pairs = [(composer.compose_pipeline(p, chain_mode="oracle_upstream"), p) for p in workloads]
    free_pairs = [(composer.compose_pipeline(p, chain_mode="free_running"), p) for p in workloads]
    naive_pairs = [(composer.compose_pipeline(p, chain_mode="naive_unprotected_t0"), p) for p in workloads]
    oracle_report = scorer.score_batch(oracle_pairs)
    free_report = scorer.score_batch(free_pairs)
    naive_report = scorer.score_batch(naive_pairs)
    chain_drop = (
        oracle_report["node_strategy_equivalence_rate"]
        - free_report["node_strategy_equivalence_rate"]
    )
    naive_chain_drop = (
        oracle_report["node_strategy_equivalence_rate"]
        - naive_report["node_strategy_equivalence_rate"]
    )
    return {
        "oracle_upstream": oracle_report,
        "free_running": free_report,
        "naive_unprotected_t0": naive_report,
        "chain_drop": chain_drop,
        "naive_chain_drop": naive_chain_drop,
    }


def evaluate_oracle_vs_free_running_lofo(
    workloads: Sequence[dict[str, Any]],
    *,
    min_structural_floor: float = 0.6,
    uncertainty_margin: float = 0.25,
) -> dict[str, Any]:
    """Strictly held-out Leave-One-Family-Out (LOFO) chain comparison across all service families."""
    families = sorted({str(p["family_id"]) for p in workloads})
    if len(families) < 2:
        raise ValueError("evaluate_oracle_vs_free_running_lofo requires at least 2 distinct families")

    scorer = ProgramEditScorer(min_structural_floor=min_structural_floor)
    oracle_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    free_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    naive_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for fam in families:
        train_wls = [p for p in workloads if str(p["family_id"]) != fam]
        test_wls = [p for p in workloads if str(p["family_id"]) == fam]
        comp = FullProgramComposer(
            twin_memory=TwinRevisionMemory(),
            uncertainty_margin=uncertainty_margin,
            min_structural_floor=min_structural_floor,
        ).fit(train_wls)
        for p in test_wls:
            oracle_pairs.append((comp.compose_pipeline(p, chain_mode="oracle_upstream"), p))
            free_pairs.append((comp.compose_pipeline(p, chain_mode="free_running"), p))
            naive_pairs.append((comp.compose_pipeline(p, chain_mode="naive_unprotected_t0"), p))

    oracle_report = scorer.score_batch(oracle_pairs)
    free_report = scorer.score_batch(free_pairs)
    naive_report = scorer.score_batch(naive_pairs)
    chain_drop = (
        oracle_report["node_strategy_equivalence_rate"]
        - free_report["node_strategy_equivalence_rate"]
    )
    naive_chain_drop = (
        oracle_report["node_strategy_equivalence_rate"]
        - naive_report["node_strategy_equivalence_rate"]
    )
    return {
        "evaluation_split": "unseen_family_lofo",
        "oracle_upstream": oracle_report,
        "free_running": free_report,
        "naive_unprotected_t0": naive_report,
        "chain_drop": chain_drop,
        "naive_chain_drop": naive_chain_drop,
    }


def workloads_to_preflight_records(workloads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert multi-stage query pipeline fixtures into flat per-job preflight records."""
    grouper = SubgoalGrouper()
    proposer = CandidateStrategyProposer()
    records: list[dict[str, Any]] = []

    for wl in workloads:
        workload_id = str(wl["workload_id"])
        fam_id = str(wl["family_id"])
        groups = grouper.group(wl.get("raw_operators", []))
        shipped_by_node = {
            str(nid): st
            for st in wl.get("shipped_stages", [])
            for nid in st.get("node_ids", [])
        }
        for grp in groups:
            ship_matches = [shipped_by_node[nid] for nid in grp.node_ids if nid in shipped_by_node]
            if not ship_matches:
                continue
            target_strat = str(
                ship_matches[0].get("strategy_id")
                or _canonical_strategy_label(ship_matches[0].get("embedding_vec", [0.0, 0.0, 1.0]))
            )
            proposed = proposer.propose(grp, wl.get("raw_operators", []))
            records.append(
                {
                    "case_id": f"{workload_id}:{grp.stage_id}",
                    "workload_id": workload_id,
                    "group_id": fam_id,
                    "family_id": fam_id,
                    "job_id": f"{workload_id}:{grp.stage_id}",
                    "captured_at": float(wl.get("captured_at", 0.0)),
                    "node_ids": list(grp.node_ids),
                    "input_provenance": {
                        "grouping_source": "subgoal_grouper",
                        "stripped_human_stages": True,
                        "stripped_human_hints": True,
                        "upstream_source": "strategy_proposer",
                        "eval_join_key": "node_fingerprint",
                        "grouping_verified_from_raw_graph": True,
                    },
                    "candidates": proposed["candidates"],
                    "candidate_features": proposed["candidate_features"],
                    "target": target_strat,
                    "state": {
                        "role": grp.role,
                        "max_memory_mb": grp.max_memory_mb,
                        "fanout_factor": grp.fanout_factor,
                        "embed_x": grp.representative_embedding[0],
                        "embed_y": grp.representative_embedding[1],
                        "embed_z": grp.representative_embedding[2],
                    },
                }
            )
    return collapse_equivalent_candidates(records)


def _extract_workload_episodes(wl: dict[str, Any]) -> list[dict[str, Any]]:
    """Build causal stage episodes from a verified shipped workload."""
    grouper = SubgoalGrouper()
    proposer = CandidateStrategyProposer()
    groups = grouper.group(wl.get("raw_operators", []))
    shipped_by_node = {
        str(nid): st
        for st in wl.get("shipped_stages", [])
        for nid in st.get("node_ids", [])
    }
    episodes: list[dict[str, Any]] = []
    for grp in groups:
        matches = [shipped_by_node[nid] for nid in grp.node_ids if nid in shipped_by_node]
        if not matches:
            continue
        strat = str(matches[0].get("strategy_id") or _canonical_strategy_label(matches[0].get("embedding_vec", [0.0, 0.0, 1.0])))
        proposed = proposer.propose(grp, wl.get("raw_operators", []))
        st_dict = ScopedStrategyCascade._group_state(grp, proposed["candidate_features"])
        episodes.append(
            {
                "episode_id": f"{wl['workload_id']}:{grp.stage_id}",
                "family_id": wl["family_id"],
                "part_signature": grp.role,
                "captured_at": float(wl["captured_at"]),
                "verified_choice": strat,
                "state": st_dict,
            }
        )
    return episodes


def _evaluate_stage_level_dual_lofo(
    workloads: Sequence[dict[str, Any]],
    *,
    min_structural_floor: float = 0.6,
    n_resamples: int = 2000,
    seed: int = 29,
) -> dict[str, Any]:
    """Out-of-sample stage-level Dual Evaluation isolating pure T0.5 Twin Memory lift."""
    families = sorted({str(p["family_id"]) for p in workloads})
    lofo_correct = 0
    lofo_total = 0
    lofo_per_family: dict[str, float] = {}

    stream_correct = 0
    stream_total = 0
    stream_twin_hits = 0
    stream_per_family: dict[str, float] = {}

    def stage_matches(synth: dict[str, Any], ref_wl: dict[str, Any]) -> tuple[int, int, int]:
        catalog = {str(r["id"]): dict(r) for r in ref_wl.get("resource_catalog", [])}
        ship_by_node = {
            str(nid): st
            for st in ref_wl.get("shipped_stages", [])
            for nid in st.get("node_ids", [])
        }
        hits = 0
        total = 0
        twin_hits = 0
        for st in synth.get("stages", []):
            ship_matches = [ship_by_node[nid] for nid in st.get("node_ids", []) if nid in ship_by_node]
            if not ship_matches:
                continue
            total += 1
            if st.get("used_twin_memory"):
                twin_hits += 1
            ship_stage = ship_matches[0]
            ship_strat = str(ship_stage.get("strategy_id") or _canonical_strategy_label(ship_stage.get("embedding_vec", [0.0, 0.0, 1.0])))
            valid_strats = {str(a) for a in ship_stage.get("valid_alternative_strategies", [])} | {ship_strat}
            ship_res = catalog.get(str(ship_stage.get("resource_id")))
            synth_res = st.get("resource")
            profile = {"required_memory_mb": float(st.get("max_memory_mb", 0.0)), "skew_jitter_samples": list(st.get("all_jitter_samples", []))}
            res_ok = bool(
                synth_res is not None
                and ship_res is not None
                and score_resource_equivalence(
                    synth_res, ship_res, profile, min_structural_floor=min_structural_floor
                )["resource_equivalence_match"]
            )
            strat_ok = st["strategy_id"] in valid_strats
            if strat_ok and res_ok and st.get("stage_verified", False):
                hits += 1
        return hits, total, twin_hits

    for fam in families:
        train_wls = [p for p in workloads if str(p["family_id"]) != fam]
        test_wls = sorted(
            [p for p in workloads if str(p["family_id"]) == fam],
            key=lambda p: (float(p["captured_at"]), str(p["workload_id"])),
        )

        # 1. Unseen-Family LOFO: base ranker trained strictly on other 7 families, same-family memory blinded
        lofo_mem = TwinRevisionMemory()
        for tp in train_wls:
            for ep in _extract_workload_episodes(tp):
                lofo_mem.add(ep)
        lofo_comp = FullProgramComposer(
            twin_memory=lofo_mem,
            min_structural_floor=min_structural_floor,
        ).fit(train_wls)

        fam_lofo_hits = 0
        fam_lofo_tot = 0
        for p in test_wls:
            synth = lofo_comp.compose_pipeline(p, chain_mode="free_running")
            h, t, _ = stage_matches(synth, p)
            fam_lofo_hits += h
            fam_lofo_tot += t
        lofo_correct += fam_lofo_hits
        lofo_total += fam_lofo_tot
        lofo_per_family[fam] = fam_lofo_hits / max(1, fam_lofo_tot)

        # 2. Chronological + T0.5 Twin Memory: identical 7-family base ranker + causal prior revisions of fam
        stream_mem = TwinRevisionMemory()
        for tp in train_wls:
            for ep in _extract_workload_episodes(tp):
                stream_mem.add(ep)
        stream_comp = FullProgramComposer(
            twin_memory=stream_mem,
            min_structural_floor=min_structural_floor,
        ).fit(train_wls)

        fam_stream_hits = 0
        fam_stream_tot = 0
        for p in test_wls:
            synth = stream_comp.compose_pipeline(p, chain_mode="free_running")
            h, t, th = stage_matches(synth, p)
            fam_stream_hits += h
            fam_stream_tot += t
            stream_twin_hits += th
            for ep in _extract_workload_episodes(p):
                stream_mem.add(ep)
        stream_correct += fam_stream_hits
        stream_total += fam_stream_tot
        stream_per_family[fam] = fam_stream_hits / max(1, fam_stream_tot)

    lofo_acc = lofo_correct / max(1, lofo_total)
    stream_acc = stream_correct / max(1, stream_total)
    lofo_ci = bootstrap_family_ci(lofo_per_family, n_resamples=n_resamples, seed=seed)
    stream_ci = bootstrap_family_ci(stream_per_family, n_resamples=n_resamples, seed=seed)
    paired_deltas = [stream_per_family[f] - lofo_per_family[f] for f in families]
    lift_ci = bootstrap_family_ci(paired_deltas, n_resamples=n_resamples, seed=seed)

    return {
        "evaluation_unit": "stage_top1_equivalence",
        "unseen_family_lofo": {
            "accuracy": lofo_acc,
            "correct": lofo_correct,
            "total": lofo_total,
            "per_family": lofo_per_family,
            "bootstrap_ci": lofo_ci,
        },
        "chronological_stream_with_twin_memory": {
            "accuracy": stream_acc,
            "correct": stream_correct,
            "total": stream_total,
            "twin_hit_rate": stream_twin_hits / max(1, stream_total),
            "per_family": stream_per_family,
            "bootstrap_ci": stream_ci,
        },
        "twin_memory_lift": stream_acc - lofo_acc,
        "twin_memory_lift_ci": lift_ci,
    }


def run_demo(fixture_path: Path | None = None) -> dict[str, Any]:
    default_path = Path(__file__).resolve().parent.parent / "examples" / "multi-stage-query-pipeline.json"
    path = fixture_path or default_path
    payload = json.loads(path.read_text(encoding="utf-8"))
    workloads = payload["workloads"] if isinstance(payload, dict) else payload

    # 1. Anti-Stubborn-Agent Preflight Gate
    preflight_records = workloads_to_preflight_records(workloads)
    auditor = CascadePreflightAuditor()
    preflight_summary = auditor.audit(
        preflight_records,
        config={"decision_unit": "job", "collapse_equivalences": True},
        bare_pipeline=True,
    )

    # 2. Out-of-Sample Stage-Level Dual Evaluation (Unseen-Family LOFO vs Chronological + T0.5 Twin Memory)
    dual_eval = _evaluate_stage_level_dual_lofo(workloads, n_resamples=2000, seed=29)

    # 3. Strictly Held-Out LOFO Oracle-Upstream vs Free-Running vs Naive-Unprotected Chain Report
    chain_report = evaluate_oracle_vs_free_running_lofo(workloads)

    return {
        "preflight": preflight_summary,
        "dual_evaluation": dual_eval,
        "chain_report": chain_report,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 5-stage FullProgramComposer demo & benchmark.")
    parser.add_argument("--demo", action="store_true", help="Run built-in 24-workload query pipeline demo")
    parser.add_argument("--fixture", help="Optional path to multi-stage query pipeline JSON fixture")
    args = parser.parse_args(argv)

    if not args.demo and not args.fixture:
        parser.error("specify --demo or --fixture <path>")

    res = run_demo(Path(args.fixture) if args.fixture else None)
    pre = res["preflight"]
    dual = res["dual_evaluation"]
    chain = res["chain_report"]

    print("PREFLIGHT PASS")
    print(
        f"  cases={pre['cases']} groups={pre['groups']} "
        f"varying_features={pre['per_candidate_varying_features']} "
        f"max_false_veto={pre['max_guard_false_veto_rate']:.4f}"
    )
    print("\nDUAL EVALUATION (LOFO vs Chronological + T0.5 Twin Memory)")
    lofo = dual["unseen_family_lofo"]
    stream = dual["chronological_stream_with_twin_memory"]
    print(
        f"  Unseen-Family LOFO       : {lofo['accuracy']:.1%} "
        f"(95% CI [{lofo['bootstrap_ci']['ci_low']:.1%}, {lofo['bootstrap_ci']['ci_high']:.1%}])"
    )
    print(
        f"  Chronological + T0.5 Mem : {stream['accuracy']:.1%} "
        f"(twin_hit_rate={stream['twin_hit_rate']:.1%}, "
        f"95% CI [{stream['bootstrap_ci']['ci_low']:.1%}, {stream['bootstrap_ci']['ci_high']:.1%}])"
    )
    print(f"  Twin Memory Lift         : {dual['twin_memory_lift']:+.1%}")
    print("\nORACLE-UPSTREAM vs FREE-RUNNING CHAIN REPORT (Out-of-Sample LOFO + Guard Ablation)")
    for mode in ("oracle_upstream", "free_running", "naive_unprotected_t0"):
        r = chain[mode]
        print(
            f"  {mode:20s}: strat_equiv={r['node_strategy_equivalence_rate']:.1%}, "
            f"res_equiv={r['node_resource_equivalence_rate']:.1%}, "
            f"zero_edit={r['zero_edit_stage_rate']:.1%}, "
            f"top2_assist={r['top2_assist_stage_rate']:.1%}, "
            f"auto_rescued={r['auto_rescued_violations']}, "
            f"repair_pairs={r['repair_pairs_logged']}, "
            f"top2_ties={r['true_equivalent_ties']} (recall={r['top2_recall']:.1%}), "
            f"dag_violations={r['must_precede_violations']}, "
            f"ver_pass={r['verifier_pass_rate']:.1%}, "
            f"clicks={r['estimated_operator_clicks']}"
        )
    print(f"  chain_drop (guarded)     : {chain['chain_drop']:+.1%}")
    print(f"  chain_drop (naive T0)    : {chain['naive_chain_drop']:+.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
