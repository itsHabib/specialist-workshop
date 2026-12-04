"""Comprehensive tests for Specialist Workshop 6.2 modules."""

from __future__ import annotations

import pytest

import workshop
from workshop import (
    FeasibilityGatedSuggester,
    PrizeCollectingSetCoverPlanner,
    StateReconciler,
    TieredPoolConfig,
    audit_caller_candidate_parity,
    audit_catalog_bounds,
    check_cluster_concentration,
    conjunctive_unit_coverage,
    default_readback_gate,
    split_derived_vs_chosen_fields,
    verify_readback_gate_with_mutants,
)


def test_workshop_v6_2_public_exports_complete():
    expected = {
        "FeasibilityGatedSuggester",
        "PrizeCollectingSetCoverPlanner",
        "StateReconciler",
        "TieredPoolConfig",
        "audit_caller_candidate_parity",
        "audit_catalog_bounds",
        "check_cluster_concentration",
        "conjunctive_unit_coverage",
        "default_readback_gate",
        "split_derived_vs_chosen_fields",
        "verify_readback_gate_with_mutants",
    }
    assert expected.issubset(set(workshop.__all__))
    for name in expected:
        assert getattr(workshop, name) is not None


def test_tiered_pool_config_validation_and_from_raw():
    cfg = TieredPoolConfig.from_raw(
        {
            "config_id": "pool_1",
            "covered_elements": ["e1", "e2"],
            "tier": "minted_custom",
            "setup_cost": 4.0,
            "element_costs": {"e1": 0.5},
        },
        default_boundary_penalty=1.5,
    )
    assert cfg.tier == "minted_custom"
    assert cfg.covered_elements == frozenset({"e1", "e2"})
    assert cfg.boundary_penalty == pytest.approx(1.5)
    assert TieredPoolConfig.from_raw(cfg) is cfg

    with pytest.raises(ValueError, match="tier"):
        TieredPoolConfig("bad", frozenset({"e1"}), tier="unknown_tier")
    with pytest.raises(ValueError, match="setup_cost"):
        TieredPoolConfig("bad", frozenset({"e1"}), setup_cost=-1.0)


def test_prize_set_cover_prior_opened_strict_priority_and_cohesion():
    planner = PrizeCollectingSetCoverPlanner(
        custom_min_marginal_share=0.05,
        default_boundary_penalty=2.0,
    )
    configs = [
        TieredPoolConfig(
            "cfg_existing_cheap_elem",
            frozenset({"n1", "n2"}),
            tier="existing_standard",
            setup_cost=10.0,
            element_costs={"n1": 0.1, "n2": 0.1},
        ),
        TieredPoolConfig(
            "cfg_prior",
            frozenset({"n1", "n2"}),
            tier="prior_opened",
            setup_cost=50.0,
            element_costs={"n1": 1.0, "n2": 1.0},
        ),
    ]
    res = planner.plan(["n1", "n2"], [("n1", "n2")], configs)
    assert res["assignments"] == {"n1": "cfg_prior", "n2": "cfg_prior"}
    assert res["selected_configs"] == ["cfg_prior"]
    assert res["minted_custom_configs"] == []
    assert res["total_cost"] == pytest.approx(2.0)

    # Among two prior-opened configs, setup_cost is sunk (marginal_setup == 0.0), so lower element_costs wins!
    two_priors = [
        TieredPoolConfig(
            "prior_sunk_heavy",
            frozenset({"n1", "n2"}),
            tier="prior_opened",
            setup_cost=100.0,
            element_costs={"n1": 0.1, "n2": 0.1},
        ),
        TieredPoolConfig(
            "prior_sunk_light",
            frozenset({"n1", "n2"}),
            tier="prior_opened",
            setup_cost=1.0,
            element_costs={"n1": 5.0, "n2": 5.0},
        ),
    ]
    two_prior_res = planner.plan(["n1", "n2"], [], two_priors)
    assert two_prior_res["assignments"] == {"n1": "prior_sunk_heavy", "n2": "prior_sunk_heavy"}
    assert two_prior_res["total_cost"] == pytest.approx(0.2)

    # Cohesion pass consolidates a split component onto an already-selected config and prunes empty
    cohesion_configs = [
        TieredPoolConfig("p_full", frozenset({"a", "b", "c"}), tier="existing_standard", setup_cost=2.0),
        TieredPoolConfig("p_tail", frozenset({"c"}), tier="existing_standard", setup_cost=1.0, element_costs={"c": 0.0}),
    ]
    # Make greedy pick p_tail for {c} first (ratio 1.0/1 = 1.0), then p_full for {a,b} (ratio 2.0/2 = 1.0, tie -> p_full < p_tail, wait p_full covers {a,b,c} so ratio 2/3 < 1).
    # Instead force split via weights: c has high weight so p_tail wins {c} (setup 1 + elem 0 = 1/10=0.1), then p_full wins {a,b} (setup 2 + boundary 2 = 4/2 = 2.0).
    # Then cohesion sees {a,b,c} connected and p_full covers all 3 at cost 2.0 < (1.0 + 2.0 + 2.0 = 5.0), pruning p_tail!
    cohesion_configs2 = [
        TieredPoolConfig("p_full", frozenset({"a", "b", "c"}), tier="existing_standard", setup_cost=2.0, element_costs={"c": 1.5}, boundary_penalty=2.0),
        TieredPoolConfig("p_tail", frozenset({"c"}), tier="existing_standard", setup_cost=1.0, element_costs={"c": 0.0}, boundary_penalty=2.0),
    ]
    coh_res = planner.plan(
        ["a", "b", "c"],
        [("a", "b"), ("b", "c")],
        cohesion_configs2,
        element_weights={"a": 1.0, "b": 1.0, "c": 100.0},
    )
    assert coh_res["assignments"] == {"a": "p_full", "b": "p_full", "c": "p_full"}
    assert coh_res["selected_configs"] == ["p_full"]
    assert coh_res["split_components_after"] == 0


def test_prize_set_cover_tames_configuration_explosion_and_classifies_deferred_tail():
    # Simulate 16 units where naive greedy without prize-collecting thresholds explodes from ~2.58 to ~6.31 configs
    naive = PrizeCollectingSetCoverPlanner(
        custom_min_marginal_share=0.0,
        custom_min_anchor_element_weight=0.0,
        max_minted_custom_configs=None,
    )
    guarded = PrizeCollectingSetCoverPlanner(
        custom_min_marginal_share=0.025,
        custom_min_anchor_element_weight=0.02,
        max_minted_custom_configs=1,
    )

    naive_counts: list[int] = []
    guarded_counts: list[int] = []
    guarded_shares: list[float] = []

    for u_idx in range(16):
        elements = [f"core_{i}" for i in range(4)] + [f"tail_{j}" for j in range(4)]
        weights = {f"core_{i}": 0.24 for i in range(4)}
        weights.update({f"tail_{j}": 0.01 for j in range(4)})  # 0.04 total tail (4% total, each 1% sliver)

        cands = [
            TieredPoolConfig("std_a", frozenset({"core_0", "core_1"}), tier="existing_standard", setup_cost=1.0),
            TieredPoolConfig("std_b", frozenset({"core_2", "core_3"}), tier="existing_standard", setup_cost=1.0),
        ]
        # Every other unit shares a 3rd standard config for core_3 or opens a 3rd valid standard config
        if u_idx % 2 == 0:
            cands.append(
                TieredPoolConfig("std_c", frozenset({"core_1", "core_2"}), tier="existing_standard", setup_cost=1.2)
            )
        else:
            cands[0] = TieredPoolConfig(
                "std_a", frozenset({"core_0", "core_1", "core_2"}), tier="existing_standard", setup_cost=1.0
            )
            cands.append(
                TieredPoolConfig("std_c", frozenset({"core_3"}), tier="existing_standard", setup_cost=1.0)
            )
        # 4 individual custom configs for tiny 1% sliver residual tails
        for j in range(4):
            cands.append(
                TieredPoolConfig(f"mint_{j}", frozenset({f"tail_{j}"}), tier="minted_custom", setup_cost=2.0)
            )

        r_naive = naive.plan(elements, [], cands, element_weights=weights)
        r_guard = guarded.plan(elements, [], cands, element_weights=weights)
        naive_counts.append(len(r_naive["selected_configs"]))
        guarded_counts.append(len(r_guard["selected_configs"]))
        guarded_shares.append(r_guard["covered_weight_share"])

    mean_naive = sum(naive_counts) / len(naive_counts)
    mean_guarded = sum(guarded_counts) / len(guarded_counts)
    assert mean_naive >= 6.0  # ~6.31 explosion scale
    assert mean_guarded <= 3.0  # ~2.50-2.58 controlled scale
    assert min(guarded_shares) >= 0.95

    # Explicitly test all 4 deferred_tail reason codes
    # Case A: Sliver-only cluster, below-mint-weight minimum, and uncoverable (with budget available)
    reason_planner = PrizeCollectingSetCoverPlanner(
        custom_min_marginal_weight=3.0,
        custom_min_marginal_share=0.0,
        custom_min_anchor_element_weight=2.0,
        max_minted_custom_configs=None,
    )
    elems = ["anchor_ok", "sliver_a", "sliver_b", "small_victim", "impossible"]
    elem_w = {
        "anchor_ok": 5.0,
        "sliver_a": 1.8,
        "sliver_b": 1.8,  # combined 3.6 >= 3.0, but max element 1.8 < anchor 2.0 -> SLIVER_ONLY_CLUSTER
        "small_victim": 1.0,  # covered by custom with weight 1.0 < 3.0 -> BELOW_MINT_WEIGHT_MINIMUM
        "impossible": 1.0,
    }
    reason_cands = [
        TieredPoolConfig("m_anchor", frozenset({"anchor_ok"}), tier="minted_custom", setup_cost=1.0),
        TieredPoolConfig("m_sliver", frozenset({"sliver_a", "sliver_b"}), tier="minted_custom", setup_cost=1.0),
        TieredPoolConfig("m_small", frozenset({"small_victim"}), tier="minted_custom", setup_cost=10.0),
    ]
    tail_res = reason_planner.plan(elems, [], reason_cands, element_weights=elem_w)
    assert tail_res["minted_custom_configs"] == ["m_anchor"]
    assert tail_res["deferred_tail"] == {
        "impossible": "UNCOVERABLE_BY_ALL_CANDIDATES",
        "sliver_a": "SLIVER_ONLY_CLUSTER",
        "sliver_b": "SLIVER_ONLY_CLUSTER",
        "small_victim": "BELOW_MINT_WEIGHT_MINIMUM",
    }

    # Case B: Custom budget exhaustion blocks an otherwise valid custom config
    budget_planner = PrizeCollectingSetCoverPlanner(
        custom_min_marginal_weight=3.0,
        custom_min_marginal_share=0.0,
        custom_min_anchor_element_weight=2.0,
        max_minted_custom_configs=1,
    )
    budget_cands = [
        TieredPoolConfig("m_anchor", frozenset({"anchor_ok"}), tier="minted_custom", setup_cost=1.0),
        TieredPoolConfig("m_budget", frozenset({"budget_victim"}), tier="minted_custom", setup_cost=10.0),
    ]
    budget_res = budget_planner.plan(
        ["anchor_ok", "budget_victim"],
        [],
        budget_cands,
        element_weights={"anchor_ok": 5.0, "budget_victim": 4.0},
    )
    assert budget_res["minted_custom_configs"] == ["m_anchor"]
    assert budget_res["deferred_tail"] == {"budget_victim": "CUSTOM_BUDGET_EXHAUSTED"}


def test_reconciler_idempotency_delimiter_safety_and_cross_group_parity():
    reconciler = StateReconciler()

    # Reject string delimiter filters in diff_and_reconcile and select_group_members
    with pytest.raises(ValueError, match="STRING_DELIMITER_FILTER_FORBIDDEN"):
        reconciler.diff_and_reconcile(
            [{"instance_id": "n1", "kind": "op", "tags": "alpha,beta"}],
            [],
        )
    with pytest.raises(ValueError, match="STRING_DELIMITER_FILTER_FORBIDDEN"):
        StateReconciler.select_group_members(
            [{"instance_id": "n1", "tags": ["alpha,beta"]}],
            "alpha,beta",
        )

    desired = [
        {
            "instance_id": "id_1",
            "kind": "stage_op",
            "parent_id": "root",
            "slot_key": "slot_0",
            "attributes": {"gain": 1.25},
            "tags": ["zone,north", "critical"],
        },
        {
            "instance_id": None,
            "kind": "stage_op",
            "parent_id": "root",
            "slot_key": "slot_1",
            "attributes": {"gain": 2.0},
            "tags": ["zone,south"],
        },
        {
            "instance_id": "id_3",
            "kind": "stage_op",
            "parent_id": "root",
            "slot_key": "slot_2",
            "attributes": {"gain": 3.0},
            "tags": ["zone,north"],
        },
    ]
    actual = [
        {
            "instance_id": "id_1",
            "kind": "stage_op",
            "parent_id": "root",
            "slot_key": "slot_0",
            "attributes": {"gain": 1.25},
            "tags": ["critical", "zone,north"],
        },
        {
            "instance_id": "legacy_slot1_id",
            "kind": "stage_op",
            "parent_id": "root",
            "slot_key": "slot_1",
            "attributes": {"gain": 1.5},  # updated attribute
            "tags": ["zone,south"],
        },
        {
            "instance_id": "stale_id",
            "kind": "stage_op",
            "parent_id": "root",
            "slot_key": "slot_99",
            "attributes": {},
            "tags": [],
        },
    ]

    first = reconciler.diff_and_reconcile(desired, actual)
    assert first["idempotent"] is False
    assert first["heuristic_pairings"] == 1
    assert first["counts"] == {"create": 1, "update": 1, "noop": 1, "delete": 1}

    # Feeding reconciled_snapshot back as actual MUST be strictly idempotent
    second = reconciler.diff_and_reconcile(desired, first["reconciled_snapshot"])
    assert second["idempotent"] is True
    assert second["counts"] == {"create": 0, "update": 0, "noop": 3, "delete": 0}

    # Comma-containing tag matches ONLY exact tag "zone,north", never "zone" or "north"
    north_ids = StateReconciler.select_group_members(first["reconciled_snapshot"], ["zone,north"])
    assert north_ids == ["id_1", "id_3"]
    assert StateReconciler.select_group_members(first["reconciled_snapshot"], ["zone"]) == []

    # Cross-group parity invariant
    ok_parity = StateReconciler.assert_cross_group_parity(
        {"protection_envelope": ["id_1", "id_3"], "active_hardware": ["id_3", "id_1"]},
        [("protection_envelope", "active_hardware")],
    )
    assert ok_parity == {"passed": True, "code": None, "mismatches": []}

    bad_parity = StateReconciler.assert_cross_group_parity(
        {"protection_envelope": ["id_1", "id_2"], "active_hardware": ["id_2", "id_3"]},
        [("protection_envelope", "active_hardware")],
    )
    assert bad_parity["passed"] is False
    assert bad_parity["code"] == "CROSS_GROUP_DESYNC"
    assert bad_parity["mismatches"][0]["missing_in_first"] == ["id_3"]
    assert bad_parity["mismatches"][0]["missing_in_second"] == ["id_1"]


def test_reconciler_resident_resource_coupled_recompute_and_selective_invalidation():
    coupled = {
        "max_step_depth": lambda res, params: min(float(params["max_step_depth"]), float(res["effective_reach"]) * 0.4),
        "clearance_margin": lambda res, params: float(res["nominal_size"]) + float(params["clearance_offset"]),
    }

    # Case 1: Resident resource with same name and slightly smaller nominal_size/effective_reach
    reused = StateReconciler.resolve_resident_resource(
        {"name": "res_primary", "resource_class": "class_A", "nominal_size": 10.0, "effective_reach": 30.0},
        [{"name": "res_primary", "resource_class": "class_A", "nominal_size": 9.5, "effective_reach": 20.0}],
        max_size_delta=1.0,
        coupled_formulas=coupled,
        planned_params={"max_step_depth": 11.0, "clearance_offset": 1.0},
    )
    assert reused["passed"] is True
    assert reused["binding_mode"] == "reused_resident"
    assert reused["recomputed_params"]["max_step_depth"] == pytest.approx(8.0)
    assert reused["recomputed_params"]["clearance_margin"] == pytest.approx(10.5)
    assert "max_step_depth" in reused["changed_params"]

    # Case 2: Distinct name -> insert_planned
    inserted = StateReconciler.resolve_resident_resource(
        {"name": "res_new", "resource_class": "class_A", "nominal_size": 10.0, "effective_reach": 30.0},
        [{"name": "res_primary", "resource_class": "class_A", "nominal_size": 9.5, "effective_reach": 20.0}],
        max_size_delta=1.0,
        coupled_formulas=coupled,
        planned_params={"max_step_depth": 11.0, "clearance_offset": 1.0},
    )
    assert inserted["binding_mode"] == "insert_planned"
    assert inserted["recomputed_params"]["max_step_depth"] == pytest.approx(11.0)

    # Case 3: Name collision with incompatible class or excessive size delta
    collision = StateReconciler.resolve_resident_resource(
        {"name": "res_primary", "resource_class": "class_B", "nominal_size": 10.0},
        [{"name": "res_primary", "resource_class": "class_A", "nominal_size": 9.5}],
    )
    assert collision["passed"] is False
    assert collision["binding_mode"] == "name_collision_incompatible"
    assert collision["code"] == "NAME_COLLISION_INCOMPATIBLE"

    # Selective downstream invalidation
    inv = StateReconciler.compute_selective_invalidation(
        before_digests={"n1": "h1", "n2": "h2", "n3": "h3", "barrier": "b1"},
        after_digests={"n1": "h1_new", "n2": "h2", "n4": "h4", "barrier": "b1"},
        operations=[
            {"op_id": "op_refs_n1", "referenced_nodes": ["n1"]},
            {"op_id": "op_refs_n2", "referenced_nodes": ["n2"]},
            {"op_id": "op_refs_deleted_n3", "referenced_nodes": ["n3"]},
            {"op_id": "op_refs_added_n4", "referenced_nodes": ["n4"]},
            {"op_id": "op_barrier", "referenced_nodes": ["n2"], "uses_global_barrier": True},
        ],
        global_barrier_nodes=["barrier"],
    )
    assert inv["changed_nodes"] == ["n1", "n3", "n4"]
    assert inv["invalidated_op_ids"] == ["op_refs_n1", "op_refs_deleted_n3", "op_refs_added_n4"]
    assert inv["preserved_op_ids"] == ["op_refs_n2", "op_barrier"]


def test_verify_readback_gate_with_mutants_kills_and_catches_broken_gates():
    planned_spec = {
        "axis": [0.0, 0.0, 1.0],
        "resource_id": "res_10",
        "enabled": True,
        "dependent_param": 12.5,
        "scope_ids": ["u1", "u2", "u3"],
    }

    # 1. Default strict gate passes clean and kills all 5 planted mutants
    report = verify_readback_gate_with_mutants(default_readback_gate, planned_spec)
    assert report["all_killed"] is True
    assert report["mutants_tested"] == 5
    assert {item["mutant"] for item in report["killed"]} == {
        "axis_drift",
        "resource_id_swap",
        "state_toggle_flip",
        "dependent_param_stale",
        "scope_ids_drop",
    }

    # 2. Broken lenient gate that ignores axis drift lets axis_drift survive
    def lenient_gate(planned, actual):
        trimmed_p = {k: v for k, v in planned.items() if k != "axis"}
        trimmed_a = {k: v for k, v in actual.items() if k != "axis"}
        return default_readback_gate(trimmed_p, trimmed_a)

    lenient_report = verify_readback_gate_with_mutants(lenient_gate, planned_spec)
    assert lenient_report["all_killed"] is False
    assert [s["mutant"] for s in lenient_report["survivors"]] == ["axis_drift"]

    # 3. Broken gate that fails with empty error code does not count as killed
    def empty_code_gate(planned, actual):
        res = default_readback_gate(planned, actual)
        if not res["passed"]:
            return {"passed": False, "code": ""}
        return res

    empty_code_report = verify_readback_gate_with_mutants(empty_code_gate, planned_spec)
    assert empty_code_report["all_killed"] is False
    assert all(s["reason"] == "MISSING_ERROR_CODE" for s in empty_code_report["survivors"])

    # 4. Broken gate that rejects clean read-back fails with CLEAN_READBACK_REJECTED
    bad_clean = verify_readback_gate_with_mutants(
        lambda _p, _a: {"passed": False, "code": "ALWAYS_FAIL"},
        planned_spec,
    )
    assert bad_clean["all_killed"] is False
    assert bad_clean["code"] == "CLEAN_READBACK_REJECTED"


def test_step0_catalog_bounds_variant_rescue_and_host_exclusions():
    catalog = [
        {
            "asset_id": "asset_a",
            "min_span": 5.0,
            "max_span": 20.0,
            "allowed_hosts": ["host_1", "host_2"],
            "variants": [
                {"variant_id": "asset_a_short", "min_span": 5.0, "max_span": 20.0},
                {"variant_id": "asset_a_long", "min_span": 20.0, "max_span": 45.0},
            ],
        },
        {
            "asset_id": "asset_b",
            "min_span": 10.0,
            "max_span": 30.0,
            "allowed_hosts": ["host_1"],
            "variants": [
                {"variant_id": "asset_b_ext", "min_span": 30.0, "max_span": 50.0},
            ],
        },
    ]

    # 1000 usages: 865 nominal, 127 rescued by variants (130 nominal vetoes -> 3 true vetoes), 2 host exclusions
    usages = []
    for _ in range(868):
        usages.append({"asset_id": "asset_a", "observed_span": 15.0, "host_id": "host_1"})
    for _ in range(127):
        usages.append({"asset_id": "asset_a", "observed_span": 36.0, "host_id": "host_2"})
    for _ in range(3):
        usages.append({"asset_id": "asset_b", "observed_span": 60.0, "host_id": "host_1"})
    for _ in range(2):
        usages.append({"asset_id": "asset_b", "observed_span": 18.0, "host_id": "host_2"})

    audit = audit_catalog_bounds(catalog, usages, max_false_veto_rate=0.02)
    assert audit["total_usages"] == 1000
    assert audit["nominal_false_veto_count"] == 130
    assert audit["variant_rescued_count"] == 127
    assert audit["variant_expanded_false_veto_count"] == 3
    assert audit["host_exclusion_veto_count"] == 2
    assert audit["nominal_false_veto_rate"] == pytest.approx(0.130)
    assert audit["variant_expanded_false_veto_rate"] == pytest.approx(0.003)
    assert audit["host_exclusion_rate"] == pytest.approx(0.002)
    assert audit["clears_step0_bar"] is True
    assert "VARIANT_UNMODELED_RESCUE" in audit["per_asset_diagnostics"]["asset_a"]["codes"]
    assert "CATALOG_BOUND_TOO_NARROW" in audit["per_asset_diagnostics"]["asset_b"]["codes"]
    assert "STALE_HOST_EXCLUSION" in audit["per_asset_diagnostics"]["asset_b"]["codes"]

    # High false veto rate fails Step-0 bar
    failing = audit_catalog_bounds(
        catalog,
        [{"asset_id": "asset_b", "observed_span": 75.0, "host_id": "host_1"}] * 10,
        max_false_veto_rate=0.02,
    )
    assert failing["clears_step0_bar"] is False


def test_feasibility_gated_suggester_beats_uninformed_baseline():
    catalog = [
        {
            "asset_id": "asset_narrow",
            "min_span": 5.0,
            "max_span": 15.0,
            "allowed_hosts": ["host_a", "host_b"],
            "variants": [{"variant_id": "narrow_v1", "min_span": 5.0, "max_span": 15.0}],
        },
        {
            "asset_id": "asset_wide",
            "min_span": 5.0,
            "max_span": 20.0,
            "allowed_hosts": ["host_a", "host_b"],
            "variants": [
                {"variant_id": "wide_std", "min_span": 5.0, "max_span": 20.0},
                {"variant_id": "wide_ext", "min_span": 20.0, "max_span": 40.0},
            ],
        },
        {
            "asset_id": "asset_alt",
            "min_span": 5.0,
            "max_span": 40.0,
            "allowed_hosts": ["host_a", "host_b"],
        },
        {
            "asset_id": "asset_host_b_only",
            "min_span": 5.0,
            "max_span": 40.0,
            "allowed_hosts": ["host_b"],
        },
    ]

    # Historical pattern: cluster near [10, 1] on host_a uses asset_wide; cluster near [1, 10] uses asset_alt
    history = []
    for i in range(20):
        history.append(
            {"feature_vector": [10.0 + 0.1 * (i % 3), 1.0], "asset_id": "asset_wide", "host_id": "host_a"}
        )
        history.append(
            {"feature_vector": [1.0, 10.0 + 0.1 * (i % 3)], "asset_id": "asset_alt", "host_id": "host_a"}
        )
        history.append(
            {"feature_vector": [10.0, 1.0], "asset_id": "asset_narrow", "host_id": "host_b"}
        )

    suggester = FeasibilityGatedSuggester().fit(history)

    # Observed span 28.0 vetoes asset_narrow (max 15.0) and host_a vetoes asset_host_b_only;
    # asset_wide is rescued by variant wide_ext and wins preference for [10.1, 1.0] on host_a!
    res = suggester.suggest(
        [10.1, 1.0],
        host_id="host_a",
        observed_span=28.0,
        catalog_assets=catalog,
        k_neighbors=15,
        habit_weight=0.25,
        top_k=3,
    )
    assert res["feasible_count"] == 2
    assert res["vetoed_assets"] == {
        "asset_narrow": "SPAN_OUT_OF_BOUNDS",
        "asset_host_b_only": "HOST_EXCLUDED",
    }
    assert res["ranked_options"][0]["asset_id"] == "asset_wide"
    assert res["ranked_options"][0]["compatible_variants"] == ["wide_ext"]

    # Query near [1.1, 10.0] picks asset_alt over asset_wide (impossible for physics-only bounds since both cover span 28)
    res_alt = suggester.suggest(
        [1.1, 10.0],
        host_id="host_a",
        observed_span=28.0,
        catalog_assets=catalog,
        k_neighbors=15,
        habit_weight=0.25,
        top_k=3,
    )
    assert res_alt["ranked_options"][0]["asset_id"] == "asset_alt"


def test_split_derived_vs_chosen_fields():
    records = []
    # 200 records: placement_mode 199/200 = 99.5% derived; card_mode 158/200 = 79% top-1, 188/200 = 94% top-2; free_mode high entropy
    for i in range(200):
        placement = "anchor_center" if i < 199 else "anchor_edge"
        if i < 158:
            card = "mode_A"
        elif i < 188:
            card = "mode_B"
        else:
            card = f"mode_rare_{i % 4}"
        free = f"choice_{i % 8}"
        records.append({"placement_mode": placement, "card_mode": card, "free_mode": free})

    split = split_derived_vs_chosen_fields(
        records,
        ["placement_mode", "card_mode", "free_mode"],
        derive_threshold=0.90,
        card_top_k=2,
        card_coverage_threshold=0.90,
    )
    assert split["placement_mode"]["classification"] == "DERIVED_CONVENTION"
    assert split["placement_mode"]["top1_share"] == pytest.approx(0.995)
    assert split["card_mode"]["classification"] == "OPERATOR_TOP_K_CARD"
    assert split["card_mode"]["top1_share"] == pytest.approx(0.79)
    assert split["card_mode"]["top_k_share"] == pytest.approx(0.94)
    assert split["card_mode"]["top_k_values"] == ["mode_A", "mode_B"]
    assert split["free_mode"]["classification"] == "HIGH_ENTROPY_CHOICE"
    assert split["free_mode"]["entropy_bits"] == pytest.approx(3.0)


def test_conjunctive_unit_coverage_parity_and_cluster_concentration():
    # Conjunctive unit coverage: unit u1 blocked by BOTH asset_x and asset_y (adding asset_x unlocks 0 units!)
    # unit u2 and u3 blocked ONLY by asset_z (adding asset_z unlocks 2 conjunctive units!)
    unit_stages = [
        {"unit_id": "u0", "stage_id": "s1", "covered": True},
        {"unit_id": "u0", "stage_id": "s2", "covered": True},
        {"unit_id": "u1", "stage_id": "s1", "covered": False, "missing_asset": "asset_x"},
        {"unit_id": "u1", "stage_id": "s2", "covered": False, "missing_asset": "asset_x"},
        {"unit_id": "u1", "stage_id": "s3", "covered": False, "missing_asset": "asset_y"},
        {"unit_id": "u2", "stage_id": "s1", "covered": True},
        {"unit_id": "u2", "stage_id": "s2", "covered": False, "missing_asset": "asset_z"},
        {"unit_id": "u3", "stage_id": "s1", "covered": False, "missing_asset": "asset_z"},
    ]
    cov = conjunctive_unit_coverage(unit_stages)
    assert cov["total_units"] == 4
    assert cov["covered_units"] == 1
    assert cov["stage_coverage_rate"] == pytest.approx(3 / 8)
    assert cov["unit_coverage_rate"] == pytest.approx(1 / 4)
    assert cov["stage_overstatement_gap"] == pytest.approx(3 / 8 - 1 / 4)
    # asset_z unlocks 2 units (even though it only unlocks 2 stages vs asset_x's 2 stages / 0 units)
    assert cov["blocking_reasons"][0]["missing_asset"] == "asset_z"
    assert cov["blocking_reasons"][0]["units_unlocked"] == 2
    assert cov["blocking_reasons"][1]["units_unlocked"] == 0

    # Caller candidate pool parity
    parity_ok = audit_caller_candidate_parity(
        [{"eval_candidate_ids": ["a", "b"], "caller_candidate_ids": ["b", "a"]}]
    )
    assert parity_ok["passed"] is True
    assert parity_ok["code"] is None

    parity_bad = audit_caller_candidate_parity(
        [
            {"eval_candidate_ids": ["a"], "caller_candidate_ids": ["a", "b", "c"]},
            {"eval_candidate_ids": ["a", "b"], "caller_candidate_ids": ["a", "b"]},
        ]
    )
    assert parity_bad["passed"] is False
    assert parity_bad["code"] == "EVAL_POOL_SUBSET_OF_CALLER"
    assert parity_bad["mismatched_record_rate"] == pytest.approx(0.5)
    assert parity_bad["mean_missing_caller_candidates"] == pytest.approx(1.0)

    parity_super = audit_caller_candidate_parity(
        [{"eval_candidate_ids": ["a", "b", "ghost"], "caller_candidate_ids": ["a", "b"]}]
    )
    assert parity_super["passed"] is False
    assert parity_super["code"] == "EVAL_POOL_SUPERSET_OF_CALLER"
    assert parity_super["mean_extra_eval_candidates"] == pytest.approx(1.0)

    # Single-cluster LOPO concentration guard (24/39 in one group!)
    skewed_records = [{"group_id": "grp_dominant", "weight": 1.0} for _ in range(24)]
    for idx in range(15):
        skewed_records.append({"group_id": f"grp_other_{idx % 4}", "weight": 1.0})
    conc_bad = check_cluster_concentration(skewed_records)
    assert conc_bad["lopo_reliable"] is False
    assert conc_bad["code"] == "SINGLE_CLUSTER_DOMINANCE"
    assert conc_bad["dominant_group_share"] == pytest.approx(24 / 39)
    assert conc_bad["n_eff"] < 5.0

    balanced_records = [{"group_id": f"grp_{i % 6}", "weight": 1.0} for i in range(60)]
    conc_ok = check_cluster_concentration(balanced_records)
    assert conc_ok["lopo_reliable"] is True
    assert conc_ok["code"] is None
    assert conc_ok["n_eff"] == pytest.approx(6.0)
