"""Tests for second-check conditional error overlap, CMI, asymmetric cost, and latency frontier."""

from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import pytest

import specialist_workshop
from specialist_workshop import second_check as sw_second_check
from src.specialist_workshop import second_check as src_second_check
import workshop
from workshop import decision_cost
from workshop import verifier_diversity as vd
from workshop.verifier_diversity import (
    ALL_SECOND_CHECK_VERDICTS,
    POLICY_AND_GATE,
    POLICY_C1_ONLY,
    POLICY_C2_ONLY,
    POLICY_OR_ESCALATE,
    VERDICT_ADD_AND_GATE,
    VERDICT_ADD_OR_ESCALATE,
    VERDICT_HARMFUL_VETO,
    VERDICT_REDUNDANT_DROP,
    ContingencyCube2x2x2,
    PairedCheckObservation,
    bootstrap_second_check,
    build_contingency_cube,
    compute_conditional_information,
    compute_error_correlation,
    evaluate_composite_costs,
    evaluate_latency_frontier,
    evaluate_score_ensemble_cost,
    evaluate_second_check,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


def _rows_from_cube(
    n000: int,
    n001: int,
    n010: int,
    n011: int,
    n100: int,
    n101: int,
    n110: int,
    n111: int,
) -> list[tuple[int, int, int]]:
    return (
        [(0, 0, 0)] * n000
        + [(0, 0, 1)] * n001
        + [(0, 1, 0)] * n010
        + [(0, 1, 1)] * n011
        + [(1, 0, 0)] * n100
        + [(1, 0, 1)] * n101
        + [(1, 1, 0)] * n110
        + [(1, 1, 1)] * n111
    )


def test_package_exports_and_lazy_workshop_identity():
    expected_symbols = set(vd.__all__)
    assert len(expected_symbols) == 28
    assert set(sw_second_check.__all__) == expected_symbols
    assert expected_symbols.issubset(set(specialist_workshop.__all__))
    assert set(src_second_check.__all__) == expected_symbols
    assert expected_symbols.issubset(set(workshop.__all__))
    assert workshop.__all__ == sorted(workshop.__all__)

    for sym in expected_symbols:
        obj = getattr(vd, sym)
        assert getattr(sw_second_check, sym) is obj
        assert getattr(specialist_workshop, sym) is obj
        assert getattr(src_second_check, sym) is obj
        assert getattr(workshop, sym) is obj


def test_input_representations_and_continuous_thresholds_agree():
    triples = [
        (0, 0.10, 0.20),
        (0, 0.80, 0.15),
        (0, 0.85, 0.90),
        (1, 0.25, 0.75),
        (1, 0.90, 0.30),
        (1, 0.95, 0.88),
    ]
    groups = ["g1", "g1", "g2", "g2", "g3", "g3"]
    quads = [(y, c1, c2, g) for (y, c1, c2), g in zip(triples, groups)]
    dataclasses_in = [
        PairedCheckObservation(y=y, c1=c1, c2=c2, group_id=g)
        for (y, c1, c2), g in zip(triples, groups)
    ]
    mappings_in = [
        {"y": y, "c1": c1, "c2": c2, "group_id": g}
        for (y, c1, c2), g in zip(triples, groups)
    ]
    y_seq = [r[0] for r in triples]
    c1_seq = [r[1] for r in triples]
    c2_seq = [r[2] for r in triples]

    base = evaluate_second_check(
        triples,
        group_ids=groups,
        threshold_c1=0.6,
        threshold_c2=0.5,
        n_resamples=300,
        seed=23,
    )
    rep_quads = evaluate_second_check(
        quads, threshold_c1=0.6, threshold_c2=0.5, n_resamples=300, seed=23
    )
    rep_dc = evaluate_second_check(
        dataclasses_in, threshold_c1=0.6, threshold_c2=0.5, n_resamples=300, seed=23
    )
    rep_map = evaluate_second_check(
        mappings_in, threshold_c1=0.6, threshold_c2=0.5, n_resamples=300, seed=23
    )
    rep_pos = evaluate_second_check(
        y_seq,
        c1_seq,
        c2_seq,
        group_ids=groups,
        threshold_c1=0.6,
        threshold_c2=0.5,
        n_resamples=300,
        seed=23,
    )
    rep_kw = evaluate_second_check(
        y_true=y_seq,
        check1=c1_seq,
        check2=c2_seq,
        group_ids=groups,
        threshold_c1=0.6,
        threshold_c2=0.5,
        n_resamples=300,
        seed=23,
    )

    assert base.to_dict() == rep_quads.to_dict()
    assert base.to_dict() == rep_dc.to_dict()
    assert base.to_dict() == rep_map.to_dict()
    assert base.to_dict() == rep_pos.to_dict()
    assert base.to_dict() == rep_kw.to_dict()
    assert base.cube.as_tuple() == (1, 0, 1, 1, 0, 1, 1, 1)


@pytest.mark.parametrize(
    "bad_obs",
    [
        [],
        [(True, 1, 1)],
        [(False, 0, 0)],
        [(2, 0, 1)],
        [(-1, 0, 1)],
        [(0.0, 0, 1)],
        [(1, True, 0)],
        [(1, 0, False)],
        [(1, float("nan"), 0)],
        [(1, 0, float("inf"))],
        [(1, -0.01, 0)],
        [(1, 0, 1.01)],
        [(1, 0)],
        [{"y": 1, "c1": 0}],
        "010",
        {"y": 1, "c1": 1, "c2": 1},
    ],
)
def test_strict_input_validation_rejects_malformed_observations(bad_obs):
    with pytest.raises(ValueError):
        evaluate_second_check(bad_obs, n_resamples=50)


def test_strict_parameter_and_group_validation():
    valid = [(0, 0, 0), (0, 1, 0), (1, 0, 1), (1, 1, 1)]

    with pytest.raises(ValueError):
        evaluate_second_check()
    with pytest.raises(ValueError):
        evaluate_second_check(valid, y_true=[0, 0, 1, 1], check1=[0, 1, 0, 1], check2=[0, 0, 1, 1])
    with pytest.raises(ValueError):
        evaluate_second_check(y_true=[0, 1], check1=[0, 1])
    with pytest.raises(ValueError):
        evaluate_second_check([0, 1], [0, 1], [0])
    with pytest.raises(ValueError):
        evaluate_second_check(valid, group_ids=["g1", "g2"])
    with pytest.raises(ValueError):
        evaluate_second_check(valid, group_ids=["g1", "g1", "   ", "g2"])
    with pytest.raises(ValueError):
        evaluate_second_check(valid, group_ids=[True, False, True, False])
    with pytest.raises(ValueError):
        evaluate_second_check(
            [PairedCheckObservation(0, 0, 0, "g1"), PairedCheckObservation(1, 1, 1, None)]
        )
    with pytest.raises(ValueError):
        evaluate_second_check(
            [PairedCheckObservation(0, 0, 0, "g1"), PairedCheckObservation(1, 1, 1, "g2")],
            group_ids=["g1", "g2"],
        )

    for bad_kwargs in (
        {"threshold_c1": -0.1},
        {"threshold_c2": 1.2},
        {"threshold_c1": True},
        {"fp_fn_ratio": 0.0},
        {"fp_fn_ratio": -1.0},
        {"fp_fn_ratio": float("nan")},
        {"fp_fn_ratios": ()},
        {"fp_fn_ratios": (0.5, 0.0)},
        {"n_resamples": 0},
        {"n_resamples": True},
        {"seed": True},
        {"confidence": 0.0},
        {"confidence": 1.0},
        {"confidence": True},
        {"latency_c1_ms": -1.0},
        {"latency_c2_ms": float("inf")},
        {"latency_cost_per_ms": -0.01},
        {"max_extra_latency_ms": -0.5},
        {"min_net_gain": -0.1},
        {"require_ci_positive": 1},
        {"proposed_mode": "majority_vote"},
    ):
        with pytest.raises(ValueError):
            evaluate_second_check(valid, **bad_kwargs)

    with pytest.raises(ValueError):
        ContingencyCube2x2x2(-1, 0, 0, 0, 0, 0, 0, 1)
    with pytest.raises(ValueError):
        ContingencyCube2x2x2(True, 0, 0, 0, 0, 0, 0, 1)


def test_independence_illusion_and_directional_error_overlaps():
    # Two 85%-accurate checks where 90% of failures coincide -> 6.0x independence inflation.
    rows = _rows_from_cube(167, 3, 3, 27, 27, 3, 3, 167)
    cube = build_contingency_cube(rows)
    assert cube.total == 400
    assert cube.count(0, 1, 1) == 27
    assert cube.count(1, 0, 0) == 27

    corr = compute_error_correlation(cube)
    assert corr.errors_c1 == 60
    assert corr.errors_c2 == 60
    assert corr.joint_errors == 54
    assert math.isclose(corr.error_rate_c1, 0.15)
    assert math.isclose(corr.error_rate_c2, 0.15)
    assert math.isclose(corr.accuracy_c1, 0.85)
    assert math.isclose(corr.accuracy_c2, 0.85)
    assert math.isclose(corr.naive_independent_joint_error, 0.0225)
    assert math.isclose(corr.empirical_joint_error, 0.135)
    assert math.isclose(corr.independence_inflation_ratio, 6.0)
    assert math.isclose(corr.conditional_error_overlap, 0.90)
    assert math.isclose(corr.fp_conditional_overlap, 0.90)
    assert math.isclose(corr.fn_conditional_overlap, 0.90)
    assert corr.error_phi_correlation is not None
    assert math.isclose(corr.error_phi_correlation, (54 * 334 - 6 * 6) / (60 * 340))

    # Perfect primary check (0 errors) -> conditional overlaps and phi return None cleanly.
    perfect_c1 = build_contingency_cube(_rows_from_cube(45, 5, 0, 0, 0, 0, 4, 46))
    corr_perf = compute_error_correlation(perfect_c1)
    assert corr_perf.errors_c1 == 0
    assert corr_perf.conditional_error_overlap is None
    assert corr_perf.fp_conditional_overlap is None
    assert corr_perf.fn_conditional_overlap is None
    assert corr_perf.independence_inflation_ratio is None
    assert corr_perf.error_phi_correlation is None

    # Identical vs complementary error indicators give phi = +1.0 and -1.0.
    same_err = compute_error_correlation(ContingencyCube2x2x2(40, 0, 0, 10, 10, 0, 0, 40))
    comp_err = compute_error_correlation(ContingencyCube2x2x2(0, 25, 25, 0, 0, 25, 25, 0))
    assert math.isclose(same_err.error_phi_correlation, 1.0)
    assert math.isclose(comp_err.error_phi_correlation, -1.0)


def test_exact_conditional_mutual_information_identities():
    # 1. Exact clone C2 == C1 -> I(Y; C2 | C1) == 0.0 exact.
    clone_cube = ContingencyCube2x2x2(85, 0, 0, 15, 15, 0, 0, 85)
    clone_info = compute_conditional_information(clone_cube)
    assert clone_info.cmi_y_c2_given_c1 == 0.0
    assert clone_info.normalized_cmi == 0.0
    assert math.isclose(clone_info.joint_mi_y_c1_c2, clone_info.mi_y_c1)

    # 2. Non-trivial conditional independence Y _|_ C2 | C1 (each slice 2x2 determinant == 0).
    # Slice C1=0: n000=40, n001=10, n100=8, n101=2 (40*2 == 10*8).
    # Slice C1=1: n010=3, n011=9, n110=15, n111=45 (3*45 == 9*15).
    cond_indep_cube = ContingencyCube2x2x2(40, 10, 3, 9, 8, 2, 15, 45)
    ci_info = compute_conditional_information(cond_indep_cube)
    assert ci_info.cmi_y_c2_given_c1 == 0.0
    assert ci_info.normalized_cmi == 0.0
    assert ci_info.mi_y_c2 > 0.0  # Marginally C2 is correlated with Y via C1, yet 0 new bits given C1!

    # 3. Balanced XOR parity: Y = C1 xor C2 -> I(Y; C1) = 0, I(Y; C2 | C1) = 1.0 bit!
    xor_cube = ContingencyCube2x2x2(25, 0, 0, 25, 0, 25, 25, 0)
    xor_info = compute_conditional_information(xor_cube)
    assert math.isclose(xor_info.h_y, 1.0)
    assert xor_info.mi_y_c1 == 0.0
    assert xor_info.mi_y_c2 == 0.0
    assert math.isclose(xor_info.cmi_y_c2_given_c1, 1.0)
    assert math.isclose(xor_info.joint_mi_y_c1_c2, 1.0)
    assert math.isclose(xor_info.normalized_cmi, 1.0)

    # 4. Perfect C1 -> H(Y | C1) == 0 -> normalized_cmi == 0.0 without ZeroDivisionError.
    perf_cube = ContingencyCube2x2x2(50, 10, 0, 0, 0, 0, 10, 50)
    perf_info = compute_conditional_information(perf_cube)
    assert perf_info.h_y_given_c1 == 0.0
    assert perf_info.cmi_y_c2_given_c1 == 0.0
    assert perf_info.normalized_cmi == 0.0

    # 5. Chain rule across 25 random contingency cubes.
    rng = random.Random(99)
    for _ in range(25):
        cells = [rng.randint(0, 40) for _ in range(8)]
        if sum(cells) == 0:
            cells[0] = 1
        cube = ContingencyCube2x2x2(*cells)
        info = compute_conditional_information(cube)
        assert info.cmi_y_c2_given_c1 >= 0.0
        assert 0.0 <= info.normalized_cmi <= 1.0
        assert math.isclose(
            info.mi_y_c1, info.h_y - info.h_y_given_c1, rel_tol=1e-12, abs_tol=1e-12
        )
        assert math.isclose(
            info.cmi_y_c2_given_c1,
            info.h_y_given_c1 - info.h_y_given_c1_c2,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        assert math.isclose(
            info.joint_mi_y_c1_c2,
            info.h_y - info.h_y_given_c1_c2,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )


def test_asymmetric_cost_break_even_decision_cost_parity_and_lattice_additivity():
    # AND_GATE: rescued n010=10, newly_broken n110=20 -> break-even r > 20/10 = 2.0.
    # OR_ESCALATE: rescued n101=12, newly_broken n001=16 -> break-even r < 12/16 = 0.75.
    rows = _rows_from_cube(100, 16, 10, 14, 15, 12, 20, 113)
    ratios = (0.25, 0.5, 0.75, 1.0, 2.0, 4.0)
    audits = evaluate_composite_costs(rows, fp_fn_ratio=2.0, fp_fn_ratios=ratios)

    and_cost = audits[POLICY_AND_GATE]
    or_cost = audits[POLICY_OR_ESCALATE]

    assert and_cost.rescued == 10
    assert and_cost.newly_broken == 20
    assert and_cost.net_rescued == -10
    assert math.isclose(and_cost.min_profitable_fp_fn_ratio, 2.0)
    assert and_cost.max_profitable_fp_fn_ratio is None

    # At exact break-even r = 2.0 (t = 2/3), cost_gain must be exact 0.0 (never negative float noise!).
    assert and_cost.target_cost.fp_fn_ratio == 2.0
    assert and_cost.target_cost.cost_gain == 0.0
    assert and_cost.target_cost.delta_cost == 0.0
    assert and_cost.target_cost.raw_delta_cost == 0.0

    # Above break-even (r = 4.0), AND_GATE is strictly profitable; below (r = 1.0), harmful.
    by_r_and = {pt.fp_fn_ratio: pt for pt in and_cost.ratio_curve}
    assert by_r_and[4.0].cost_gain > 0.0
    assert by_r_and[1.0].cost_gain < 0.0
    assert and_cost.window_worst_gain < 0.0
    assert and_cost.window_witness_fp_fn_ratio is not None
    assert and_cost.window_witness_fp_fn_ratio < 2.0

    assert or_cost.rescued == 12
    assert or_cost.newly_broken == 16
    assert or_cost.net_rescued == -4
    assert math.isclose(or_cost.max_profitable_fp_fn_ratio, 0.75)
    by_r_or = {pt.fp_fn_ratio: pt for pt in or_cost.ratio_curve}
    assert by_r_or[0.5].cost_gain > 0.0
    assert by_r_or[0.75].cost_gain == 0.0
    assert by_r_or[1.0].cost_gain < 0.0

    # Direct parity with workshop.decision_cost.compare across all ratios.
    dc_rows_and = [[y, c1, 1 if (c1 and c2) else 0] for y, c1, c2 in rows]
    thresholds = [r / (1.0 + r) for r in ratios]
    dc_cmp = decision_cost.compare(dc_rows_and, thresholds=thresholds)
    for pt, dc_pt in zip(and_cost.ratio_curve, dc_cmp["points"]):
        assert math.isclose(pt.baseline_cost, dc_pt["baseline_cost"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(pt.policy_cost, dc_pt["candidate_cost"], rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(pt.cost_gain, dc_pt["gain"], rel_tol=1e-12, abs_tol=1e-12)
        assert pt.fixed_errors == dc_pt["fixed"]
        assert pt.broken_errors == dc_pt["broken"]

    # Modular boolean lattice identity: cost(C1) + cost(C2) == cost(AND) + cost(OR) and
    # lat(AND) + lat(OR) == 2*L1 + L2.
    rep = evaluate_second_check(rows, fp_fn_ratio=1.7, latency_c1_ms=8.0, latency_c2_ms=5.0, n_resamples=100)
    f_map = {p.policy: p for p in rep.frontier.policies}
    assert math.isclose(
        f_map[POLICY_C1_ONLY].policy_cost + f_map[POLICY_C2_ONLY].policy_cost,
        f_map[POLICY_AND_GATE].policy_cost + f_map[POLICY_OR_ESCALATE].policy_cost,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        f_map[POLICY_AND_GATE].expected_latency_ms + f_map[POLICY_OR_ESCALATE].expected_latency_ms,
        2.0 * 8.0 + 5.0,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_continuous_score_ensemble_cost_integration():
    obs = [
        (1, 0.90, 0.85),
        (1, 0.48, 0.82),
        (0, 0.72, 0.15),
        (0, 0.20, 0.10),
    ]
    for mode in ("min", "max", "mean", "product", "noisy_or"):
        res = evaluate_score_ensemble_cost(obs, combination=mode, fp_fn_ratios=(0.5, 1.0, 2.0))
        assert res["combination"] == mode
        assert res["n"] == 4
        assert len(res["ratio_points"]) == 3
        assert math.isclose(
            res["brier_gain"], res["integrated_gain"], rel_tol=1e-12, abs_tol=1e-12
        )

    with pytest.raises(ValueError):
        evaluate_score_ensemble_cost(obs, combination="geometric")


def test_paired_and_group_cluster_bootstrap_and_speed_budget():
    # Construct 30 clusters of size 10 where every item in a cluster shares the exact same cell.
    # Cluster correlation must produce strictly wider CIs than naive observation resampling!
    clustered_rows: list[tuple[int, int, int]] = []
    cluster_ids: list[int] = []
    cell_sequence = (
        [(0, 1, 0)] * 8    # 80 rescued FPs in 8 clusters
        + [(1, 1, 0)] * 2  # 20 broken TPs in 2 clusters
        + [(0, 0, 0)] * 10
        + [(1, 1, 1)] * 10
    )
    for cluster_idx, triple in enumerate(cell_sequence):
        for _ in range(10):
            clustered_rows.append(triple)
            cluster_ids.append(cluster_idx)

    iid_boot_a = bootstrap_second_check(clustered_rows, n_resamples=2000, seed=17)
    iid_boot_b = bootstrap_second_check(clustered_rows, n_resamples=2000, seed=17)
    iid_boot_diff_seed = bootstrap_second_check(clustered_rows, n_resamples=2000, seed=18)
    assert iid_boot_a[POLICY_AND_GATE].to_dict() == iid_boot_b[POLICY_AND_GATE].to_dict()
    assert (
        iid_boot_a[POLICY_AND_GATE].cost_gain.mean
        != iid_boot_diff_seed[POLICY_AND_GATE].cost_gain.mean
    )

    grp_boot = bootstrap_second_check(
        clustered_rows, group_ids=cluster_ids, n_resamples=2000, seed=17
    )
    assert grp_boot[POLICY_AND_GATE].resampling_unit == "group"
    assert grp_boot[POLICY_AND_GATE].unit_count == 30

    iid_width = (
        iid_boot_a[POLICY_AND_GATE].cost_gain.ci_high
        - iid_boot_a[POLICY_AND_GATE].cost_gain.ci_low
    )
    grp_width = (
        grp_boot[POLICY_AND_GATE].cost_gain.ci_high
        - grp_boot[POLICY_AND_GATE].cost_gain.ci_low
    )
    assert grp_width > 2.0 * iid_width

    # Single-cluster edge case (G = 1) -> zero variance, no crash.
    one_grp = bootstrap_second_check(
        [(0, 1, 0), (1, 1, 1)], group_ids=["only", "only"], n_resamples=100, seed=5
    )
    est = one_grp[POLICY_AND_GATE].net_rescued_decisions
    assert est.ci_low == est.ci_high == est.point_estimate == 1.0

    # Performance budget: N = 10,000 observations with B = 2,000 paired multinomial resamples.
    large_cube = ContingencyCube2x2x2(3800, 150, 450, 600, 500, 300, 100, 4100)
    large_binarized = _rows_from_cube(*large_cube.as_tuple())
    t0 = time.perf_counter()
    vd._bootstrap_from_prepared(
        large_cube,
        large_binarized,
        None,
        fp_fn_ratio=1.5,
        n_resamples=2000,
        confidence=0.95,
        seed=17,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"8-cell multinomial bootstrap took {elapsed_ms:.2f} ms"


def test_latency_frontier_gates_modes_and_tie_breaks():
    # Strong AND_GATE candidate (n010=35, n110=3) that also has weak/harmful OR_ESCALATE (n101=1, n001=10).
    and_rows = _rows_from_cube(150, 10, 35, 5, 19, 1, 3, 177)
    rep_add = evaluate_second_check(
        and_rows, fp_fn_ratio=2.0, latency_c1_ms=10.0, latency_c2_ms=4.0, n_resamples=500
    )
    assert rep_add.verdict == VERDICT_ADD_AND_GATE
    assert rep_add.selected_policy == POLICY_AND_GATE

    # Tight max_extra_latency_ms cap demotes ADD_AND_GATE to REDUNDANT_DROP (not HARMFUL_VETO).
    rep_lat_capped = evaluate_second_check(
        and_rows,
        fp_fn_ratio=2.0,
        latency_c1_ms=10.0,
        latency_c2_ms=4.0,
        max_extra_latency_ms=1.0,  # actual extra latency is P(c1=1)*4 = 2.2 ms > 1.0 ms
        n_resamples=500,
    )
    assert rep_lat_capped.verdict == VERDICT_REDUNDANT_DROP
    assert rep_lat_capped.selected_policy == POLICY_C1_ONLY

    # Explicit proposed_mode="or_escalate" on the same data sees negative OR gain -> HARMFUL_VETO.
    rep_forced_or = evaluate_second_check(
        and_rows, fp_fn_ratio=2.0, proposed_mode="or_escalate", n_resamples=500
    )
    assert rep_forced_or.verdict == VERDICT_HARMFUL_VETO
    assert rep_forced_or.selected_policy == POLICY_C1_ONLY

    # Small-sample noisy gain (+2 vs 1) crosses zero in 95% CI:
    # require_ci_positive=True -> REDUNDANT_DROP; require_ci_positive=False -> ADD_AND_GATE.
    noisy_rows = _rows_from_cube(20, 0, 2, 5, 5, 0, 1, 20)
    rep_strict_ci = evaluate_second_check(noisy_rows, require_ci_positive=True, n_resamples=500)
    rep_point_only = evaluate_second_check(noisy_rows, require_ci_positive=False, n_resamples=500)
    assert rep_strict_ci.verdict == VERDICT_REDUNDANT_DROP
    assert rep_point_only.verdict == VERDICT_ADD_AND_GATE

    # Symmetric gains where both AND_GATE and OR_ESCALATE clear gates with equal cost_gain,
    # tie-broken by lower selective invocation latency:
    # C1 predicts 1 on 70% of rows (280/400) and 0 on 30% of rows (120/400), so OR_ESCALATE
    # invokes C2 only 30% of the time vs 70% for AND_GATE!
    tie_gain_rows = _rows_from_cube(88, 2, 22, 8, 8, 22, 2, 248)
    rep_lat_tiebreak = evaluate_second_check(
        tie_gain_rows, fp_fn_ratio=1.0, latency_c1_ms=10.0, latency_c2_ms=10.0, n_resamples=500
    )
    assert math.isclose(
        rep_lat_tiebreak.and_gate_cost.target_cost.cost_gain,
        rep_lat_tiebreak.or_escalate_cost.target_cost.cost_gain,
    )
    assert rep_lat_tiebreak.verdict == VERDICT_ADD_OR_ESCALATE
    assert rep_lat_tiebreak.selected_policy == POLICY_OR_ESCALATE

    # Exact 50/50 tie on both net_utility and expected_latency_ms tie-breaks to ADD_AND_GATE.
    exact_tie_rows = _rows_from_cube(176, 2, 22, 0, 0, 22, 2, 176)
    rep_exact_tie = evaluate_second_check(
        exact_tie_rows, fp_fn_ratio=1.0, latency_c1_ms=10.0, latency_c2_ms=10.0, n_resamples=500
    )
    assert rep_exact_tie.verdict == VERDICT_ADD_AND_GATE

    # Pareto dominance: exact clone with L2 > L1 -> C1_ONLY dominates C2_ONLY, AND_GATE, OR_ESCALATE.
    clone_rows = _rows_from_cube(170, 0, 0, 30, 30, 0, 0, 170)
    rep_clone = evaluate_second_check(
        clone_rows, latency_c1_ms=10.0, latency_c2_ms=12.0, n_resamples=200
    )
    assert rep_clone.verdict == VERDICT_REDUNDANT_DROP
    assert rep_clone.frontier.pareto_frontier == (POLICY_C1_ONLY,)
    for pt in rep_clone.frontier.policies:
        if pt.policy != POLICY_C1_ONLY:
            assert POLICY_C1_ONLY in pt.dominated_by

    # When clone C2 is strictly faster (L2 < L1), C2_ONLY is the unique Pareto-optimal policy,
    # while stacking C2 on top of C1 remains REDUNDANT_DROP.
    rep_faster_clone = evaluate_second_check(
        clone_rows, latency_c1_ms=10.0, latency_c2_ms=5.0, n_resamples=200
    )
    assert rep_faster_clone.verdict == VERDICT_REDUNDANT_DROP
    assert rep_faster_clone.frontier.pareto_frontier == (POLICY_C2_ONLY,)

    # Explicit latency_cost_per_ms penalty demotes positive cost_gain when latency drag exceeds gain.
    rep_lat_taxed = evaluate_second_check(
        and_rows,
        fp_fn_ratio=2.0,
        latency_c1_ms=10.0,
        latency_c2_ms=4.0,
        latency_cost_per_ms=0.05,
        n_resamples=500,
    )
    assert rep_lat_taxed.verdict == VERDICT_REDUNDANT_DROP


def test_cli_quickstart_runs_under_minus_s_in_under_two_seconds():
    t0 = time.perf_counter()
    proc_json = subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            "-m",
            "experiments.verifier_lab.inspect_second_check",
            "--format",
            "json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    assert proc_json.returncode == 0, proc_json.stderr
    assert elapsed < 2.0, f"quickstart took {elapsed:.2f}s (> 2.0s budget)"

    payload = json.loads(proc_json.stdout)
    assert payload["scenario_count"] == 4
    assert payload["all_expected_verdicts_matched"] is True
    verdicts = [item["report"]["verdict"] for item in payload["scenarios"]]
    assert verdicts == [
        VERDICT_REDUNDANT_DROP,
        VERDICT_HARMFUL_VETO,
        VERDICT_ADD_AND_GATE,
        VERDICT_ADD_OR_ESCALATE,
    ]
    assert set(verdicts) == set(ALL_SECOND_CHECK_VERDICTS)

    proc_text = subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            "-m",
            "experiments.verifier_lab.inspect_second_check",
            "--format",
            "text",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_text.returncode == 0, proc_text.stderr
    for expected_verdict in ALL_SECOND_CHECK_VERDICTS:
        assert expected_verdict in proc_text.stdout


def test_break1_bootstrap_exact_break_even_zero_no_float_sign_flip():
    # Reproducer 1A: 1-cluster zero-variance at exact rational break-even r = 0.28 = 7/25.
    # In IEEE-754 float, 25 * 0.28 - 7 == +8.88e-16 > 0, which previously poisoned ci_low > 0!
    obs_1a = [(0, 1, 0)] * 25 + [(1, 1, 0)] * 7
    gids_1a = ["cluster_0"] * 32
    rep_1a = evaluate_second_check(
        obs_1a, group_ids=gids_1a, fp_fn_ratio=0.28, n_resamples=2000, seed=17
    )
    cg_1a = rep_1a.and_gate_bootstrap.cost_gain
    rcg_1a = rep_1a.and_gate_bootstrap.raw_cost_gain
    assert cg_1a.point_estimate == 0.0
    assert cg_1a.mean == 0.0
    assert cg_1a.ci_low == 0.0
    assert cg_1a.ci_high == 0.0
    assert cg_1a.prob_positive == 0.0
    assert rcg_1a.ci_low == 0.0
    assert rcg_1a.ci_high == 0.0
    assert rcg_1a.prob_positive == 0.0

    # Symmetric OR_ESCALATE 1-cluster exact break-even at r = 0.28 (7 - 25 * 0.28 == 0).
    obs_or = [(1, 0, 1)] * 7 + [(0, 0, 1)] * 25
    rep_or = evaluate_second_check(
        obs_or, group_ids=gids_1a, fp_fn_ratio=0.28, n_resamples=500, seed=17
    )
    assert rep_or.or_escalate_bootstrap.cost_gain.ci_low == 0.0
    assert rep_or.or_escalate_bootstrap.cost_gain.ci_high == 0.0
    assert rep_or.or_escalate_bootstrap.cost_gain.prob_positive == 0.0

    # Reproducer 1B: 24 zero-gain clusters + 1 positive cluster -> ~36% of resamples omit g_24
    # and have exact gain 0, so 95% ci_low == 0.0 and verdict MUST be REDUNDANT_DROP!
    obs_1b: list[tuple[int, int, int]] = []
    gids_1b: list[str] = []
    for idx in range(24):
        obs_1b.extend([(0, 1, 0)] * 25 + [(1, 1, 0)] * 7)
        gids_1b.extend([f"g_{idx}"] * 32)
    obs_1b.append((0, 1, 0))
    gids_1b.append("g_24")

    rep_1b = evaluate_second_check(
        obs_1b,
        group_ids=gids_1b,
        fp_fn_ratio=0.28,
        require_ci_positive=True,
        n_resamples=2000,
        seed=17,
    )
    assert rep_1b.and_gate_bootstrap.cost_gain.ci_low == 0.0
    assert rep_1b.verdict == VERDICT_REDUNDANT_DROP


def test_break2_score_ensemble_exact_rational_cutoff_matches_window():
    # Reproducer 2: float(2/3) == 0.6666666666666666 < Fraction(2, 3) at r = 2.0.
    # ratio_points and window must share exact Fraction(str(score)) >= t_frac cutoff semantics!
    res = evaluate_score_ensemble_cost(
        [(1, 2.0 / 3.0, 0.0)],
        combination="mean",
        fp_fn_ratios=(2.0, 4.0),
    )
    assert res["ratio_points"][0]["cost_gain"] == 0.0
    assert res["ratio_points"][0]["delta_cost"] == 0.0
    assert res["ratio_points"][0]["broken_errors"] == 0
    assert res["window"]["worst_gain"] == 0.0
    assert res["window"]["worst_gain"] <= min(pt["cost_gain"] for pt in res["ratio_points"])

    # Multi-row non-dyadic ratio sweep must always satisfy worst_gain <= min(point cost_gain).
    panel = [
        (1, 2.0 / 3.0, 1.0 / 3.0),
        (0, 2.0 / 3.0, 0.10),
        (1, 0.20, 5.0 / 6.0),
        (0, 1.0 / 6.0, 2.0 / 3.0),
    ]
    for mode in ("min", "max", "mean", "product", "noisy_or"):
        out = evaluate_score_ensemble_cost(
            panel, combination=mode, fp_fn_ratios=(0.2, 0.5, 2.0, 5.0)
        )
        min_pt_gain = min(pt["cost_gain"] for pt in out["ratio_points"])
        assert out["window"]["worst_gain"] <= min_pt_gain + 1e-15


def test_break3_never_profitable_or_escalate_has_none_break_even_bounds():
    # Reproducer 3: n101 == 0, n001 == 1 -> OR_ESCALATE is never profitable for any r > 0,
    # so both min_profitable_fp_fn_ratio and max_profitable_fp_fn_ratio must be None!
    audits = evaluate_composite_costs([(0, 0, 1), (1, 1, 1)])
    or_audit = audits[POLICY_OR_ESCALATE]
    assert or_audit.never_profitable is True
    assert or_audit.always_profitable is False
    assert or_audit.min_profitable_fp_fn_ratio is None
    assert or_audit.max_profitable_fp_fn_ratio is None

    # When n101 > 0 and n001 > 0, profitable interval is (0.0, n101 / n001).
    pos_or = evaluate_composite_costs([(1, 0, 1)] * 3 + [(0, 0, 1)] * 2)[POLICY_OR_ESCALATE]
    assert pos_or.never_profitable is False
    assert pos_or.min_profitable_fp_fn_ratio == 0.0
    assert math.isclose(pos_or.max_profitable_fp_fn_ratio, 1.5)


def test_break4_huge_overflowing_integers_raise_value_error_everywhere():
    huge = 10**400
    valid = [(0, 0, 0), (1, 1, 1)]

    with pytest.raises(ValueError):
        evaluate_second_check([(0, huge, 0)])
    with pytest.raises(ValueError):
        evaluate_second_check([(0, -huge, 0)])
    with pytest.raises(ValueError):
        PairedCheckObservation(0, 0, huge)
    with pytest.raises(ValueError):
        evaluate_second_check([0], [huge], [0])

    for bad_kwargs in (
        {"threshold_c1": huge},
        {"threshold_c2": -huge},
        {"fp_fn_ratio": huge},
        {"fp_fn_ratio": -huge},
        {"fp_fn_ratios": (1.0, huge)},
        {"confidence": huge},
        {"confidence": -huge},
        {"latency_c1_ms": huge},
        {"latency_c2_ms": huge},
        {"latency_cost_per_ms": huge},
        {"max_extra_latency_ms": huge},
        {"min_net_gain": huge},
    ):
        with pytest.raises(ValueError):
            evaluate_second_check(valid, **bad_kwargs)

    with pytest.raises(ValueError):
        bootstrap_second_check(valid, confidence=huge)

    # Standalone evaluate_latency_frontier rejects swapped or mismatched policy audits cleanly.
    costs_a = evaluate_composite_costs(valid, fp_fn_ratio=1.0)
    costs_b = evaluate_composite_costs(valid, fp_fn_ratio=2.0)
    boots_a = bootstrap_second_check(valid, fp_fn_ratio=1.0, n_resamples=50)
    cube = build_contingency_cube(valid)
    with pytest.raises(ValueError):
        evaluate_latency_frontier(
            cube,
            costs_a[POLICY_OR_ESCALATE],
            costs_a[POLICY_OR_ESCALATE],
            boots_a[POLICY_AND_GATE],
            boots_a[POLICY_OR_ESCALATE],
        )
    with pytest.raises(ValueError):
        evaluate_latency_frontier(
            cube,
            costs_a[POLICY_AND_GATE],
            costs_b[POLICY_OR_ESCALATE],
            boots_a[POLICY_AND_GATE],
            boots_a[POLICY_OR_ESCALATE],
        )


def test_round2_break1_extreme_fp_fn_ratio_bootstrap_fsum_and_raw_cost_finiteness():
    # Reproducer R2-1: fp_fn_ratio=1e306 with 2000 resamples previously raised
    # OverflowError: intermediate overflow in fsum when averaging raw_cost_gain samples.
    rep_hi = evaluate_second_check(
        [(0, 1, 0), (1, 1, 1)],
        fp_fn_ratio=1e306,
        n_resamples=2000,
        seed=17,
    )
    serialized_hi = json.dumps(rep_hi.to_dict(), allow_nan=False)
    assert serialized_hi
    assert math.isfinite(rep_hi.and_gate_bootstrap.raw_cost_gain.mean)
    assert math.isfinite(rep_hi.and_gate_bootstrap.raw_cost_gain.ci_low)
    assert math.isfinite(rep_hi.and_gate_bootstrap.raw_cost_gain.ci_high)

    # Also test right at sys.float_info.max and subnormal 5e-324 (both i.i.d. and group bootstrap).
    rep_max = evaluate_second_check(
        [(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 0)],
        group_ids=["g1", "g1", "g2", "g2"],
        fp_fn_ratio=sys.float_info.max,
        n_resamples=500,
        seed=17,
    )
    assert json.dumps(rep_max.to_dict(), allow_nan=False)

    rep_tiny = evaluate_second_check(
        [(0, 1, 0), (1, 1, 1)],
        fp_fn_ratio=5e-324,
        n_resamples=200,
        seed=17,
    )
    assert rep_tiny.and_gate_cost.target_cost.fixed_errors == 1
    assert json.dumps(rep_tiny.to_dict(), allow_nan=False)


def test_round2_break2_extreme_latency_overflow_validation_and_tiebreak():
    tie_gain_rows = _rows_from_cube(88, 2, 22, 8, 8, 22, 2, 248)

    # Reproducer R2-2A: l1 + l2 overflowing IEEE-754 float64 must raise ValueError cleanly
    # rather than producing inf/nan expected_latency_ms or flipping tie-breaks.
    with pytest.raises(ValueError):
        evaluate_second_check(
            tie_gain_rows,
            latency_c1_ms=1.5e308,
            latency_c2_ms=1.5e308,
            n_resamples=100,
        )

    # Reproducer R2-2B: latency_cost_per_ms * (l1 + l2) overflowing float64 must raise ValueError.
    with pytest.raises(ValueError):
        evaluate_second_check(
            tie_gain_rows,
            latency_c1_ms=10.0,
            latency_c2_ms=1e200,
            latency_cost_per_ms=1e200,
            n_resamples=100,
        )

    # High finite l1 (1e16 ms) with small l2 (1.0 ms) where l1 + p*l2 loses l2 in float64 addition
    # must STILL tie-break accurately via extra_latency_ms (OR invokes C2 30% vs AND 70%)
    # and serialize cleanly with allow_nan=False!
    rep_large_l1 = evaluate_second_check(
        tie_gain_rows,
        fp_fn_ratio=1.0,
        latency_c1_ms=1e16,
        latency_c2_ms=1.0,
        n_resamples=300,
        seed=17,
    )
    assert rep_large_l1.verdict == VERDICT_ADD_OR_ESCALATE
    assert rep_large_l1.selected_policy == POLICY_OR_ESCALATE
    assert json.dumps(rep_large_l1.to_dict(), allow_nan=False)
