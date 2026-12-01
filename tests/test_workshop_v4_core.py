"""Tests for Workshop 4.0 core modules: group conformal, listwise GBDT + edge parity, and cohesive search."""

from __future__ import annotations

import json
import math
import random

from workshop.cascade import ConstraintGuard, DeclarativeRule, ThreeTierCascade, Tier0LookupTree, Tier1LocalSpecialist
from workshop.conformal import GroupSplitConformalSet
from workshop.counterfactual import CounterfactualDatasetBuilder
from workshop.edge_export import (
    MAX_EDGE_BYTES,
    cascade_from_dict,
    compile_gbdt_edge,
    verify_edge_parity,
    verify_gbdt_edge_parity,
)
from workshop.listwise_gbdt import MultiValidListwiseBoostedRanker
from workshop.set_cover_search import CoWExecutionState, CohesiveSetCoverPlanner, CopyOnWriteBeamSearch


def _build_query_routing_guard() -> ConstraintGuard:
    rules = [
        DeclarativeRule(
            name="high_load_fast_ban",
            all_of=[{"field": "queue_depth", "op": ">", "value": 80.0}],
            forbid_actions=["direct_fastpath"],
            code="ERR_QUEUE_OVERFLOW",
        ),
        DeclarativeRule(
            name="strict_sla_batch_ban",
            all_of=[{"field": "strict_sla", "op": "==", "value": True}],
            forbid_actions=["batch_spill"],
            code="ERR_SLA_BREACH",
        ),
        DeclarativeRule(
            name="edge_region_local_ban",
            all_of=[{"field": "region", "op": "==", "value": "eu_west"}],
            forbid_actions=["us_central_shard"],
            code="ERR_REGION_POLICY",
        ),
        DeclarativeRule(
            name="low_mem_cache_ban",
            all_of=[{"field": "mem_headroom_gb", "op": "<", "value": 4.0}],
            forbid_actions=["in_memory_replica", "geo_fanout"],
            code="ERR_MEM_CAP",
        ),
    ]
    return ConstraintGuard(rules=rules)


def _generate_routing_episodes(n: int = 120, seed: int = 17) -> tuple[list[dict], ConstraintGuard, list[str]]:
    rng = random.Random(seed)
    actions = ["direct_fastpath", "batch_spill", "us_central_shard", "in_memory_replica", "geo_fanout", "safe_fallback"]
    regions = ["us_east", "eu_west", "ap_south"]
    guard = _build_query_routing_guard()
    episodes: list[dict] = []

    for i in range(n):
        state = {
            "queue_depth": round(rng.uniform(5.0, 120.0), 3),
            "mem_headroom_gb": round(rng.uniform(1.0, 16.0), 3),
            "payload_kb": round(rng.uniform(10.0, 900.0), 3),
            "strict_sla": rng.choice([True, False]),
            "region": rng.choice(regions),
        }
        mask = guard.admissibility_mask(state, actions)
        legal = mask["legal"]
        illegal = mask["masked"]
        if not legal:
            continue

        # Deterministic clean ranking over legal actions
        if "direct_fastpath" in legal and state["payload_kb"] < 400.0:
            chosen = ["direct_fastpath"]
        elif "in_memory_replica" in legal and state["strict_sla"]:
            chosen = ["in_memory_replica"]
        elif "us_central_shard" in legal and state["region"] == "us_east":
            chosen = ["us_central_shard"]
        else:
            chosen = [legal[-1]]

        episodes.append({
            "case_id": f"ep-{i}",
            "state": state,
            "candidates": actions,
            "chosen_actions": chosen,
            "verified_clean_actions": legal,
            "verified_illegal_actions": illegal,
            "objective_tie_actions": [],
        })
    return episodes, guard, actions


def test_group_conformal_imbalanced_clusters_and_dynamic_modes():
    rng = random.Random(42)
    labels = ["route_a", "route_b", "route_c", "route_d", "route_e", "route_f"]

    def make_cluster_rows(prefix: str, n_groups: int, rows_per_group: int, noise_level: float) -> list[dict]:
        rows: list[dict] = []
        for g in range(n_groups):
            gid = f"{prefix}_{g}"
            for r in range(rows_per_group):
                target = labels[0]
                if rng.random() < noise_level:
                    # High uncertainty: true target only gets ~0.18..0.28 probability
                    p_t = rng.uniform(0.18, 0.28)
                    other_p = (1.0 - p_t) / 5.0
                    scores = {lbl: (p_t if lbl == target else other_p) for lbl in labels}
                    scores[labels[1]] += 0.10
                    scores[labels[2]] -= 0.10
                else:
                    # Confident prediction
                    p_t = rng.uniform(0.75, 0.92)
                    other_p = (1.0 - p_t) / 5.0
                    scores = {lbl: (p_t if lbl == target else other_p) for lbl in labels}
                rows.append({
                    "group_id": gid,
                    "scores_by_candidate": scores,
                    "legal_candidates": labels,
                    "target": target,
                })
        return rows

    # 10 large confident groups (80 rows each = 800 rows) + 20 small noisy groups (2 rows each = 40 rows) -> N_eff = 30
    cal_rows = make_cluster_rows("large", 10, 80, 0.02) + make_cluster_rows("small", 20, 2, 0.70)
    eval_rows = make_cluster_rows("eval_large", 10, 80, 0.02) + make_cluster_rows("eval_small", 40, 2, 0.70)

    # Naive row-pooled quantile ignores cluster sizes
    pooled_scores = sorted(1.0 - r["scores_by_candidate"][r["target"]] for r in cal_rows)
    naive_idx = min(len(pooled_scores) - 1, int(math.ceil((len(pooled_scores) + 1) * 0.90)) - 1)
    naive_q = pooled_scores[naive_idx]

    small_eval = [r for r in eval_rows if r["group_id"].startswith("eval_small")]
    naive_small_cov = sum(
        1 for r in small_eval if (1.0 - r["scores_by_candidate"][r["target"]]) <= naive_q + 1e-12
    ) / len(small_eval)
    assert naive_small_cov < 0.85

    conformal = GroupSplitConformalSet(alpha=0.10, score_type="one_minus_prob").fit(cal_rows)
    metrics = conformal.evaluate(eval_rows)
    assert metrics["n_calibration_groups"] == 30
    assert metrics["group_equal_coverage"] >= 0.90
    assert metrics["marginal_coverage"] >= 0.90

    # Dynamic decision modes: 1 -> auto_apply, 2..3 -> operator_card, 0 -> ood_abstain
    conf_tight = GroupSplitConformalSet(alpha=0.10, q_hat=0.70)
    auto_res = conf_tight.predict_set(
        {"route_a": 0.80, "route_b": 0.10, "route_c": 0.05, "route_d": 0.02, "route_e": 0.02, "route_f": 0.01}
    )
    assert auto_res["set_size"] == 1
    assert auto_res["decision_mode"] == "auto_apply"
    assert auto_res["ood_flagged"] is False

    card_res = conf_tight.predict_set(
        {"route_a": 0.35, "route_b": 0.32, "route_c": 0.13, "route_d": 0.10, "route_e": 0.05, "route_f": 0.05}
    )
    assert card_res["set_size"] == 2
    assert card_res["decision_mode"] == "operator_card"
    assert card_res["ood_flagged"] is False

    ood_res = conf_tight.predict_set(
        {"route_a": 0.15, "route_b": 0.17, "route_c": 0.17, "route_d": 0.17, "route_e": 0.17, "route_f": 0.17}
    )
    assert ood_res["set_size"] == 0
    assert ood_res["decision_mode"] == "ood_abstain"
    assert ood_res["ood_flagged"] is True

    empty_legal = conf_tight.predict_set({"route_a": 0.9}, legal_candidates=[])
    assert empty_legal["decision_mode"] == "no_legal_candidates"
    assert empty_legal["ood_flagged"] is False

    # Also verify min_top_confidence OOD abstention
    conf_ood = GroupSplitConformalSet(alpha=0.10, q_hat=0.95, min_top_confidence=0.30)
    ood_thresh = conf_ood.predict_set({"route_a": 0.25, "route_b": 0.25, "route_c": 0.25, "route_d": 0.25})
    assert ood_thresh["decision_mode"] == "ood_abstain"
    assert ood_thresh["ood_flagged"] is True

    # Finite-sample safety when alpha < 1 / (G + 1)
    tiny_cal = cal_rows[:5]  # only 1 group -> 1/(G+1) = 0.5
    safe_conformal = GroupSplitConformalSet(alpha=0.10).fit(tiny_cal)
    assert math.isinf(safe_conformal.q_hat)
    assert safe_conformal.conservative_full_set is True
    full_res = safe_conformal.predict_set({"route_a": 0.05, "route_b": 0.95})
    assert full_res["set_size"] == 2

    # Serialization round-trip (both inf and finite q_hat)
    roundtrip_inf = GroupSplitConformalSet.from_dict(json.loads(json.dumps(safe_conformal.to_dict())))
    assert math.isinf(roundtrip_inf.q_hat)
    assert roundtrip_inf.conservative_full_set is True

    roundtrip_fin = GroupSplitConformalSet.from_dict(json.loads(json.dumps(conformal.to_dict())))
    assert abs(roundtrip_fin.q_hat - conformal.q_hat) < 1e-12
    assert roundtrip_fin.n_calibration_groups == 30

    # Other score types + normalize_probs + multi-valid ties
    for stype in ("margin_deficit", "aps"):
        tie_rows = [
            {
                "group_id": f"g{idx}",
                "scores": {"route_a": 2.0, "route_b": 2.0, "route_c": 0.5},
                "valid_targets": ["route_a", "route_b"],
            }
            for idx in range(15)
        ]
        c_mod = GroupSplitConformalSet(alpha=0.10, score_type=stype, normalize_probs=True).fit(tie_rows)
        ev = c_mod.evaluate(tie_rows)
        assert ev["group_equal_coverage"] >= 0.90


def test_listwise_gbdt_zero_tie_penalty_and_legality():
    labels = ["fast_a", "fast_b", "slow_clean", "illegal_x"]
    # 1. Verify exact 0.0 preference gradient on objective ties
    ranker = MultiValidListwiseBoostedRanker(
        labels=labels,
        legality_weight=3.0,
        legality_margin=1.5,
        style_weight=1.0,
        zero_tie_penalty=True,
    )
    ep_tied = {
        "state": {"load": 0.3},
        "chosen_actions": ["fast_a"],
        "verified_clean_actions": ["fast_a", "fast_b", "slow_clean"],
        "verified_illegal_actions": ["illegal_x"],
        "objective_tie_actions": ["fast_a", "fast_b"],
    }
    import numpy as np

    logits_eq = np.array([1.0, 1.0, 0.2, -1.0], dtype=np.float64)
    _, _, _, grad, _ = ranker.episode_loss_and_grad(logits_eq, ep_tied)
    # Tied clean candidates receive identical gradient, and illegal gets pushed down hard
    assert abs(grad[0] - grad[1]) < 1e-12
    assert grad[3] > 0.0

    # When legality margin is already satisfied, preference gradient pushes unchosen non-tie down
    logits_safe = np.array([1.0, 1.0, 0.2, -6.0], dtype=np.float64)
    _, _, pref_loss_safe, grad_safe, _ = ranker.episode_loss_and_grad(logits_safe, ep_tied)
    assert pref_loss_safe > 0.0
    assert abs(grad_safe[0] - grad_safe[1]) < 1e-12
    assert grad_safe[2] > 0.0
    assert grad_safe[0] < 0.0

    ep_all_ties = {
        "state": {"load": 0.3},
        "chosen_actions": ["fast_a"],
        "verified_clean_actions": ["fast_a", "fast_b"],
        "verified_illegal_actions": [],
        "objective_tie_actions": ["fast_a", "fast_b"],
    }
    tot_l, leg_l, pref_l, grad_zero, _ = ranker.episode_loss_and_grad(logits_eq, ep_all_ties)
    assert tot_l == 0.0 and leg_l == 0.0 and pref_l == 0.0
    assert float(np.max(np.abs(grad_zero))) == 0.0

    # 2. Train on symmetric tie dataset: probabilities on tied actions stay symmetric & 0% illegal top-1
    rng = random.Random(7)
    train_eps = []
    for i in range(40):
        chosen = "fast_a" if i % 2 == 0 else "fast_b"
        train_eps.append({
            "state": {"load": rng.uniform(0.0, 1.0), "mode": "balanced"},
            "chosen_actions": [chosen],
            "verified_clean_actions": ["fast_a", "fast_b", "slow_clean"],
            "verified_illegal_actions": ["illegal_x"],
            "objective_tie_actions": ["fast_a", "fast_b"],
        })
    fitted = MultiValidListwiseBoostedRanker.fit(
        train_eps,
        labels=labels,
        n_estimators=20,
        max_depth=2,
        zero_tie_penalty=True,
    )
    pred = fitted.predict({"load": 0.42, "mode": "balanced"})
    assert abs(pred["probs"]["fast_a"] - pred["probs"]["fast_b"]) < 1e-9
    assert pred["probs"]["fast_a"] > pred["probs"]["slow_clean"] > pred["probs"]["illegal_x"]
    assert pred["action"] in ("fast_a", "fast_b")

    # With zero_tie_penalty=False and deterministic chosen="fast_a", fast_a beats fast_b
    biased_eps = [
        {
            "state": {"load": rng.uniform(0.0, 1.0), "mode": "balanced"},
            "chosen_actions": ["fast_a"],
            "verified_clean_actions": ["fast_a", "fast_b", "slow_clean"],
            "verified_illegal_actions": ["illegal_x"],
            "objective_tie_actions": ["fast_a", "fast_b"],
        }
        for _ in range(30)
    ]
    unpenalized = MultiValidListwiseBoostedRanker.fit(
        biased_eps, labels=labels, n_estimators=15, max_depth=2, zero_tie_penalty=True
    )
    penalized = MultiValidListwiseBoostedRanker.fit(
        biased_eps, labels=labels, n_estimators=15, max_depth=2, zero_tie_penalty=False
    )
    p_sym = unpenalized.predict({"load": 0.5, "mode": "balanced"})
    p_bias = penalized.predict({"load": 0.5, "mode": "balanced"})
    assert abs(p_sym["probs"]["fast_a"] - p_sym["probs"]["fast_b"]) < 1e-9
    assert p_bias["probs"]["fast_a"] > p_bias["probs"]["fast_b"] + 0.05

    # 3. Verify CounterfactualRecord compatibility + zero illegal top-1 on held-out cases
    episodes, guard, act_vocab = _generate_routing_episodes(n=220, seed=31)
    train_set = episodes[:160]
    test_set = episodes[160:]
    gbdt = MultiValidListwiseBoostedRanker.fit(train_set, labels=act_vocab, n_estimators=25, max_depth=3)
    illegal_picks = 0
    for ep in test_set:
        # Score across ALL actions (unmasked) to confirm learned legality margin itself prevents illegal picks
        unmasked_pred = gbdt.predict(ep["state"], act_vocab)
        if unmasked_pred["action"] in ep["verified_illegal_actions"]:
            illegal_picks += 1
    assert illegal_picks == 0

    # Also test CounterfactualDatasetBuilder -> CounterfactualRecord fit path
    builder = CounterfactualDatasetBuilder(
        guard=guard,
        outcome_fn=lambda st, a: {"reward": 1.0 if a == "direct_fastpath" else 0.5, "passed": True},
    )
    cf_records = builder.build(
        [{"case_id": f"c{i}", "group_id": f"g{i // 2}", "state": ep["state"], "candidates": act_vocab} for i, ep in enumerate(train_set[:20])]
    )
    gbdt_cf = MultiValidListwiseBoostedRanker.fit(cf_records, labels=act_vocab, n_estimators=10, max_depth=2)
    assert gbdt_cf.to_dict()["model_family"] == "listwise_gbdt"


def test_listwise_gbdt_edge_compilation_and_c99_js_py_parity():
    episodes, guard, actions = _generate_routing_episodes(n=140, seed=55)
    gbdt = MultiValidListwiseBoostedRanker.fit(episodes[:90], labels=actions, n_estimators=25, max_depth=3)

    # Include edge/boundary states + all-masked abstain state
    test_states = [ep["state"] for ep in episodes]
    abstain_state = {
        "queue_depth": 95.0,
        "mem_headroom_gb": 1.5,
        "payload_kb": 500.0,
        "strict_sla": True,
        "region": "eu_west",
    }
    # Verify abstain_state masks at least 5 actions; make one that masks all 6 if we add a rule,
    # or test with extra rule on test guard
    strict_guard = ConstraintGuard(
        rules=list(guard.rules)
        + [
            DeclarativeRule(
                name="fallback_throttle",
                all_of=[{"field": "queue_depth", "op": ">", "value": 90.0}],
                forbid_actions=["safe_fallback"],
                code="ERR_THROTTLE",
            )
        ]
    )
    assert strict_guard.admissibility_mask(abstain_state, actions)["abstain"] is True
    test_states.append(abstain_state)
    assert len(test_states) >= 100

    # 1. Standalone GBDT edge parity across .json, .py, .mjs, and C99 .h
    report = verify_gbdt_edge_parity(gbdt, test_states, guard=strict_guard, max_bytes=MAX_EDGE_BYTES)
    assert report["parity_ok"] is True
    assert report["states_tested"] >= 100
    assert report["json_bytes"] < MAX_EDGE_BYTES
    assert report["py_bytes"] < MAX_EDGE_BYTES
    assert report["js_bytes"] < MAX_EDGE_BYTES
    assert report["c_bytes"] < MAX_EDGE_BYTES
    assert report["max_prob_diff"] < 1e-9

    # Check direct compile_gbdt_edge targets
    assert json.loads(compile_gbdt_edge(gbdt, target="json", guard=strict_guard))["ranker"]["model_family"] == "listwise_gbdt"

    # 2. ThreeTierCascade holding MultiValidListwiseBoostedRanker in Tier 1
    tier0_rows = [{"state": ep["state"], "target": ep["chosen_actions"][0]} for ep in episodes[:40]]
    tier0 = Tier0LookupTree(features={}, labels=actions, min_support=4, min_bucket_support=2).fit(tier0_rows)
    cascade = ThreeTierCascade(
        labels=actions,
        guard=strict_guard,
        tier0=tier0,
        tier1=Tier1LocalSpecialist(specialist=gbdt, min_confidence=0.40),
    )
    reloaded_cascade = cascade_from_dict(cascade.to_dict())
    assert isinstance(reloaded_cascade.tier1.specialist, MultiValidListwiseBoostedRanker)

    cascade_report = verify_edge_parity(reloaded_cascade, test_states, max_bytes=MAX_EDGE_BYTES)
    assert cascade_report["parity_ok"] is True
    assert cascade_report["states_tested"] >= 100
    assert cascade_report["js_bytes"] < MAX_EDGE_BYTES
    assert cascade_report["c_bytes"] < MAX_EDGE_BYTES
    assert cascade_report["py_bytes"] < MAX_EDGE_BYTES


def test_cohesive_set_cover_planner_and_cow_beam_search():
    # 1. CohesiveSetCoverPlanner: greedy Phase 1 splits component, Phase 2 fixes it
    elements = ["op_ingest", "op_parse", "op_join", "op_agg", "op_sink", "op_orphan"]
    edges = [
        ("op_ingest", "op_parse"),
        ("op_parse", "op_join"),
        ("op_join", "op_agg"),
        ("op_agg", "op_sink"),
    ]
    # Note: Phase 1 picks pool_left (ratio = 4.0 / 3 = 1.333) then pool_right (ratio = (4.0 + 10.0) / 2 = 7.0)
    # Wait: pool_whole covers all 5 with setup=10.0 (ratio = 10.0 / 5 = 2.0 > 1.333), so Phase 1 picks pool_left + pool_right!
    # That creates a boundary cut edge between op_join and op_agg (split_components_before == 1).
    # Phase 2 sees pool_whole covers 100% of the component for 10.0 < 4.0 + 4.0 + 10.0 = 18.0, swaps it in, prunes pool_left/pool_right!
    configs = [
        {
            "config_id": "pool_left",
            "covered_elements": ["op_ingest", "op_parse", "op_join"],
            "setup_cost": 4.0,
            "boundary_cut_penalty": 10.0,
        },
        {
            "config_id": "pool_right",
            "covered_elements": ["op_agg", "op_sink"],
            "setup_cost": 4.0,
            "boundary_cut_penalty": 10.0,
        },
        {
            "config_id": "pool_whole",
            "covered_elements": ["op_ingest", "op_parse", "op_join", "op_agg", "op_sink"],
            "setup_cost": 10.0,
            "boundary_cut_penalty": 10.0,
        },
    ]
    planner = CohesiveSetCoverPlanner()
    plan = planner.plan(elements, edges, configs)
    assert plan["uncovered_elements"] == ["op_orphan"]
    assert plan["split_components_before"] == 1
    assert plan["split_components_after"] == 0
    assert plan["boundary_cut_edges"] == []
    assert plan["selected_configs"] == ["pool_whole"]
    assert abs(plan["total_cost"] - 10.0) < 1e-9

    # Also test consolidation onto an already-selected config that covers 100% of the component
    configs_selected_cover = [
        {
            "config_id": "pool_part",
            "covered_elements": ["op_ingest", "op_parse", "op_join"],
            "setup_cost": 3.0,
            "boundary_cut_penalty": 8.0,
        },
        {
            "config_id": "pool_superset",
            "covered_elements": ["op_ingest", "op_parse", "op_join", "op_agg", "op_sink"],
            "setup_cost": 10.0,
            "boundary_cut_penalty": 8.0,
        },
    ]
    plan2 = planner.plan(["op_ingest", "op_parse", "op_join", "op_agg", "op_sink"], edges, configs_selected_cover)
    assert plan2["split_components_before"] == 1
    assert plan2["split_components_after"] == 0
    assert plan2["selected_configs"] == ["pool_superset"]

    # 2. CoWExecutionState zero-copy protocol + CopyOnWriteBeamSearch
    root = CoWExecutionState({"stage": 0, "tier": "init"})
    ckpt = root.checkpoint()
    b1 = ckpt.fork("fast", {"stage": 1, "tier": "edge"}, {"reward": 10.0, "latency_ms": 60.0, "memory_mb": 40.0})
    b2 = ckpt.fork("lite", {"stage": 1, "tier": "lite"}, {"reward": 6.0, "latency_ms": 20.0, "memory_mb": 15.0})
    assert root.materialize() == {"stage": 0, "tier": "init"}
    assert b1["tier"] == "edge" and b2["tier"] == "lite"
    assert b1.prefix == ("fast",) and b2.prefix == ("lite",)

    # Pipeline search with SLA budget: latency_ms <= 75.0, memory_mb <= 60.0
    evaluated_pairs: list[tuple[tuple[str, ...], str]] = []

    def action_gen(st: CoWExecutionState) -> list[str]:
        step = st.step_index
        if step >= 2:
            return []
        return ["heavy", "balanced", "illegal_drop"]

    def step_ver(st: CoWExecutionState, action: str) -> dict:
        evaluated_pairs.append((st.prefix, action))
        if action == "illegal_drop":
            return {"passed": False}
        if action == "heavy":
            return {
                "passed": True,
                "reward": 10.0,
                "delta_updates": {f"step_{st.step_index}": "heavy"},
                "metrics": {"latency_ms": 50.0, "memory_mb": 35.0},
            }
        return {
            "passed": True,
            "reward": 7.0,
            "delta_updates": {f"step_{st.step_index}": "balanced"},
            "metrics": {"latency_ms": 30.0, "memory_mb": 20.0},
        }

    searcher = CopyOnWriteBeamSearch(
        beam_width=4,
        max_steps=3,
        budgets={"latency_ms": 80.0, "memory_mb": 55.0},
    )
    res = searcher.search_with_adaptive_dual(
        {"job": "route_pipeline"},
        action_generator=action_gen,
        step_verifier=step_ver,
        max_dual_iters=5,
        step_size=1.0,
    )
    assert res["prefix_recomputations"] == 0
    assert res["feasible_budget"] is True
    assert res["best_usage"]["latency_ms"] <= 80.0
    assert res["best_usage"]["memory_mb"] <= 55.0
    assert res["best_reward"] == 17.0  # ("heavy", "balanced") or ("balanced", "heavy") -> 10 + 7 = 17, lat=80, mem=55
    assert res["step_verifier_calls"] == len(evaluated_pairs)
    assert res["pruned_infeasible"] > 0


def test_cold_reader_edge_case_regressions():
    import pytest

    # 1. Conformal: group_id=0 preserved as "0", dedup legal_candidates, finite score checks,
    #    empty valid_targets error, empty legal_candidates in evaluate(), q_hat_is_inf flag
    cal = [
        {"group_id": 0, "scores": {"a": 0.9, "b": 0.1}, "target": "a"},
        {"group_id": 1, "scores": {"a": 0.8, "b": 0.2}, "target": "a"},
    ]
    conf = GroupSplitConformalSet(alpha=0.10).fit(cal)
    assert "0" in conf.group_sizes
    assert conf.q_hat_is_inf if hasattr(conf, "q_hat_is_inf") else math.isinf(conf.q_hat)

    pred_dup = conf.predict_set({"a": 0.8, "b": 0.2}, legal_candidates=["a", "a", "b"])
    assert pred_dup["candidate_set"] == ["a", "b"]
    assert pred_dup["q_hat_is_inf"] is True

    with pytest.raises(ValueError):
        conf.predict_set({"a": float("nan"), "b": 0.5})
    with pytest.raises(ValueError):
        conf.predict_set({"a": True, "b": 0.5})  # type: ignore[dict-item]

    with pytest.raises(ValueError):
        conf.evaluate([
            {"group_id": 0, "scores": {"a": 0.9, "b": 0.1}, "legal_candidates": ["a"], "valid_targets": ["b"], "target": "a"}
        ])

    ev_res = conf.evaluate([
        {"group_id": 0, "scores": {"a": 0.9, "b": 0.1}, "legal_candidates": ["a", "b"], "target": "a"},
        {"group_id": 1, "scores": {"a": 0.9, "b": 0.1}, "legal_candidates": [], "target": "a"},
    ])
    assert ev_res["n_no_legal_rows"] == 1
    assert ev_res["no_legal_rate"] == 0.5
    assert ev_res["marginal_coverage"] == 1.0
    assert ev_res["per_group_coverage"] == {"0": 1.0}
    assert ev_res["q_hat_is_inf"] is True

    # 2. Listwise GBDT: explicit features with None -> 0.0, non-finite -> ValueError
    eps_none = [
        {
            "state": {"x": None, "flag": False},
            "chosen_actions": ["a"],
            "verified_clean_actions": ["a"],
            "verified_illegal_actions": ["b"],
        },
        {
            "state": {"x": 2.0, "flag": True},
            "chosen_actions": ["b"],
            "verified_clean_actions": ["b"],
            "verified_illegal_actions": ["a"],
        },
    ]
    r_none = MultiValidListwiseBoostedRanker.fit(
        eps_none, labels=["a", "b"], features={"x": "number", "flag": "boolean"}, n_estimators=5
    )
    assert r_none.predict({"x": None, "flag": False})["action"] in ("a", "b")

    with pytest.raises(ValueError):
        MultiValidListwiseBoostedRanker.fit(
            [{"state": {"x": float("inf")}, "chosen_actions": ["a"], "verified_clean_actions": ["a"]}],
            labels=["a", "b"],
            features={"x": "number"},
        )

    # 3. Edge export: numeric 'in' rule, empty schema C99 struct, empty seen_categories, non-canonical candidate tie-break
    num_in_guard = ConstraintGuard(
        rules=[
            DeclarativeRule(
                name="tier_in_ban",
                all_of=[{"field": "tier_code", "op": "in", "value": [2, 3]}],
                forbid_actions=["b"],
            )
        ]
    )
    r_tie = MultiValidListwiseBoostedRanker(
        labels=["a", "b"],
        features={"tier_code": "number"},
        base_scores=[0.5, 0.5],
        trees=[],
    )
    # Verify non-canonical candidate order ["b", "a"] breaks ties canonically to "a" across JSON/Py/JS/C99
    parity_num = verify_gbdt_edge_parity(
        r_tie,
        [{"tier_code": 1.0}, {"tier_code": 2.0}],
        guard=num_in_guard,
    )
    assert parity_num["parity_ok"] is True

    # Direct non-canonical candidate order ["b", "a"] tie-break check in compiled Python & JS
    py_tie_ns: dict = {}
    exec(compile_gbdt_edge(r_tie, target="py", guard=num_in_guard), py_tie_ns)
    assert py_tie_ns["predict"]({"tier_code": 1.0}, ["b", "a"])["action"] == "a"
    assert py_tie_ns["decide"]({"tier_code": 1.0}, ["b", "a"])["action"] == "a"

    # Empty schema + empty seen_categories list in ThreeTierCascade C99 export
    empty_cascade = ThreeTierCascade(
        labels=["a", "b"],
        guard=ConstraintGuard(),
        tier0=Tier0LookupTree(features={}, labels=["a", "b"], seen_categories={"kind": []}),
        tier1=Tier1LocalSpecialist(specialist=None),
    )
    c_src = compile_gbdt_edge(
        MultiValidListwiseBoostedRanker(labels=["a", "b"], features={}, base_scores=[0.0, 0.0], trees=[]),
        target="c",
    )
    assert "int _unused;" in c_src
    from workshop.edge_export import compile_c
    c_casc = compile_c(empty_cascade)
    assert "int _unused;" in c_casc
    assert "if (!())" not in c_casc

    # 4. Set cover: duplicate config_id error + Phase 2 cost guard (never replace 2.1 with 201.0)
    planner = CohesiveSetCoverPlanner(default_boundary_cut_penalty=0.1)
    with pytest.raises(ValueError):
        planner.plan(
            ["e1"],
            [],
            [
                {"config_id": "dup", "covered_elements": ["e1"]},
                {"config_id": "dup", "covered_elements": ["e1"]},
            ],
        )

    plan_cost_guard = planner.plan(
        ["e1", "e2"],
        [("e1", "e2")],
        [
            {"config_id": "cheap_1", "covered_elements": ["e1"], "setup_cost": 1.0, "boundary_cut_penalty": 0.1},
            {"config_id": "cheap_2", "covered_elements": ["e2"], "setup_cost": 1.0, "boundary_cut_penalty": 0.1},
            {
                "config_id": "expensive_all",
                "covered_elements": ["e1", "e2"],
                "setup_cost": 1.0,
                "element_costs": {"e1": 100.0, "e2": 100.0},
                "boundary_cut_penalty": 0.1,
            },
        ],
    )
    assert plan_cost_guard["total_cost"] < 5.0
    assert plan_cost_guard["selected_configs"] == ["cheap_1", "cheap_2"]

    # 5. CoWExecutionState nested signature freezing + feasible branch not evicted by infeasible branch
    nested_state = CoWExecutionState({
        "tags": {"alpha", "beta"},
        "nested": {"list": [1, {"k": [2, 3]}]},
    })
    sig = nested_state.signature()
    assert isinstance(sig, tuple) and hash(sig) is not None

    # Same materialized state dict reached via two actions: one fast/feasible (lower reward), one over-budget (higher reward)
    beam_search = CopyOnWriteBeamSearch(
        beam_width=1,
        max_steps=1,
        budgets={"latency_ms": 50.0},
        lagrange_multipliers={"latency_ms": 0.0},
    )
    beam_res = beam_search.search(
        {"done": False},
        action_generator=lambda st: ["over_budget", "in_budget"],
        step_verifier=lambda st, a: (
            {"passed": True, "reward": 10.0, "delta_updates": {"done": True}, "metrics": {"latency_ms": 100.0}}
            if a == "over_budget"
            else {"passed": True, "reward": 8.0, "delta_updates": {"done": True}, "metrics": {"latency_ms": 20.0}}
        ),
    )
    # With lagrange=0, over_budget has higher score, but adaptive dual MUST find in_budget
    # because over_budget did not evict in_budget in seen_sigs!
    beam_dual = beam_search.search_with_adaptive_dual(
        {"done": False},
        action_generator=lambda st: ["over_budget", "in_budget"],
        step_verifier=lambda st, a: (
            {"passed": True, "reward": 10.0, "delta_updates": {"done": True}, "metrics": {"latency_ms": 100.0}}
            if a == "over_budget"
            else {"passed": True, "reward": 8.0, "delta_updates": {"done": True}, "metrics": {"latency_ms": 20.0}}
        ),
        max_dual_iters=3,
    )
    assert beam_res["prefix_recomputations"] == 0
    assert beam_dual["feasible_budget"] is True
    assert beam_dual["best_actions"] == ["in_budget"]
