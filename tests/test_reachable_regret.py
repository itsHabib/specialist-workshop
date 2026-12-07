"""Unit tests for Specialist Workshop 7.0 domain-neutral decision primitives."""

from __future__ import annotations

import math
import unittest

import workshop
from workshop.reachable_regret import (
    AbstentionTraceRow,
    CandidateFootprintSpec,
    CandidateRelativePatchProjector,
    MonotoneAbstentionGuard,
    PrimitiveThroughputOption,
    ReachableHorizonRegretScorer,
    ShrinkVsSplitBottleneckSelector,
    UnitResidualObservation,
)


class TestReachableHorizonRegretScorer(unittest.TestCase):
    def test_separates_unreachable_environment_floor_from_policy_excess(self) -> None:
        scorer = ReachableHorizonRegretScorer(tolerance=0.15, budget=0.0, floor_threshold=1.0)
        observations = [
            UnitResidualObservation(
                unit_id="u_open",
                candidate_loss=0.32,
                primitive_losses=(0.45, 0.25, 0.60),
                allowance=0.0,
            ),
            # Structural environment floor of 40.8 that no primitive can reduce below 40.8:
            UnitResidualObservation(
                unit_id="u_shadowed",
                candidate_loss=40.8,
                primitive_losses=(40.8, 41.2, 42.0),
                allowance=0.0,
            ),
        ]
        res = scorer.score(observations)
        self.assertTrue(res.passes_budget)
        self.assertAlmostEqual(res.max_excess_regret, 0.0)
        self.assertAlmostEqual(res.raw_unadjusted_max, 40.8)
        self.assertAlmostEqual(res.false_failure_gap, 40.8)
        self.assertEqual(res.unreachable_floor_unit_ids, ("u_shadowed",))

    def test_flags_true_policy_suboptimality(self) -> None:
        scorer = ReachableHorizonRegretScorer(tolerance=0.10, budget=0.20)
        observations = [
            UnitResidualObservation(
                unit_id="u_missed_pocket",
                candidate_loss=1.75,
                primitive_losses=(2.0, 0.25, 0.80),
                allowance=0.10,
            ),
        ]
        res = scorer.score(observations)
        self.assertFalse(res.passes_budget)
        self.assertAlmostEqual(res.max_excess_regret, 1.75 - 0.25 - 0.10 - 0.10)
        self.assertEqual(res.violating_unit_ids, ("u_missed_pocket",))


class TestMonotoneAbstentionGuard(unittest.TestCase):
    def test_disables_abstention_when_fallback_is_weaker_heuristic(self) -> None:
        # Tier gets 60% on low-confidence rows; legacy heuristic fallback gets only 30%
        rows = []
        for i in range(10):
            rows.append(
                AbstentionTraceRow(
                    record_id=f"low_{i}",
                    group_id=f"g{i % 3}",
                    confidence=0.20 + 0.01 * i,
                    tier_choice="A" if i < 6 else "X",
                    fallback_choice="A" if i < 3 else "Y",
                    valid_choices=frozenset({"A"}),
                )
            )
        for i in range(10):
            rows.append(
                AbstentionTraceRow(
                    record_id=f"high_{i}",
                    group_id=f"g{i % 3}",
                    confidence=0.85,
                    tier_choice="A",
                    fallback_choice="A" if i < 8 else "Y",
                    valid_choices=frozenset({"A"}),
                )
            )
        report = MonotoneAbstentionGuard(min_declined_support=5).calibrate(rows)
        self.assertTrue(report.fallback_disabled)
        self.assertEqual(report.recommended_threshold, -math.inf)
        self.assertAlmostEqual(report.calibrated_cascade_accuracy, report.full_tier_accuracy)

    def test_enables_abstention_when_fallback_is_genuine_oracle_teacher(self) -> None:
        rows = []
        for i in range(10):
            rows.append(
                AbstentionTraceRow(
                    record_id=f"low_{i}",
                    group_id=f"g{i % 4}",
                    confidence=0.15 + 0.01 * i,
                    tier_choice="A" if i < 3 else "X",
                    fallback_choice="A",  # Oracle teacher is 100% right on declined slice
                    valid_choices=frozenset({"A"}),
                )
            )
        for i in range(10):
            rows.append(
                AbstentionTraceRow(
                    record_id=f"high_{i}",
                    group_id=f"g{i % 4}",
                    confidence=0.90,
                    tier_choice="A" if i < 9 else "X",
                    fallback_choice="A",
                    valid_choices=frozenset({"A"}),
                )
            )
        report = MonotoneAbstentionGuard(min_declined_support=5).calibrate(rows, [0.10, 0.50])
        self.assertFalse(report.fallback_disabled)
        self.assertAlmostEqual(report.recommended_threshold, 0.50)
        self.assertGreater(report.calibrated_cascade_accuracy, report.full_tier_accuracy)
        self.assertGreater(report.declined_slice_lift, 0.5)


class TestCandidateRelativePatchProjector(unittest.TestCase):
    def test_breaks_candidate_invariance_across_footprint_and_orientation(self) -> None:
        clearance = [
            [4.0, 4.0, 8.0, 8.0],
            [4.0, 6.0, 10.0, 8.0],
            [12.0, 12.0, 14.0, 12.0],
            [12.0, 14.0, 16.0, 14.0],
        ]
        depth = [
            [10.0, 10.0, 12.0, 12.0],
            [12.0, 15.0, 18.0, 15.0],
            [15.0, 20.0, 24.0, 18.0],
            [10.0, 14.0, 16.0, 12.0],
        ]
        proj = CandidateRelativePatchProjector()
        p_small = proj.project(clearance, depth, CandidateFootprintSpec("c_small", footprint_scale=3.5, reach_limit=30.0))
        p_large = proj.project(clearance, depth, CandidateFootprintSpec("c_large", footprint_scale=9.0, reach_limit=30.0))
        p_rot = proj.project(clearance, depth, CandidateFootprintSpec("c_rot", footprint_scale=3.5, reach_limit=30.0, orientation_quarters=2))

        self.assertNotEqual(p_small.descriptors, p_large.descriptors)
        # Small candidate fits 100% of cells; large candidate violates narrow top cells
        self.assertAlmostEqual(p_small.descriptors[0], 1.0)
        self.assertLess(p_large.descriptors[0], 1.0)
        # Rotating 180 degrees flips top_heavy_delta sign
        self.assertAlmostEqual(p_small.descriptors[5], -p_rot.descriptors[5], places=6)


class TestShrinkVsSplitBottleneckSelector(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = (
            PrimitiveThroughputOption("p_tight_4", capacity=4.0, throughput_rate=25.0),
            PrimitiveThroughputOption("p_mid_8", capacity=8.0, throughput_rate=40.0),
            PrimitiveThroughputOption("p_coarse_16", capacity=16.0, throughput_rate=80.0),
        )

    def test_prefers_single_shrunk_when_changeover_exceeds_coarse_savings(self) -> None:
        # Small workload (100 units): single_shrunk @ rate 40 = 2.50 min
        # Split @ 10% tight: 90/80 + 10/40 + 1.50 changeover = 1.125 + 0.25 + 1.50 = 2.875 min
        sel = ShrinkVsSplitBottleneckSelector(changeover_cost=1.20, blend_risk_cost=0.30)
        dec = sel.select(
            total_workload=100.0,
            bottleneck_fraction=0.10,
            bottleneck_capacity=8.0,
            open_capacity=16.0,
            catalog=self.catalog,
        )
        self.assertEqual(dec.strategy, "single_shrunk")
        self.assertEqual(dec.primary_primitive_id, "p_mid_8")
        self.assertIsNone(dec.rest_primitive_id)
        self.assertGreater(dec.cost_advantage, 0.3)

    def test_prefers_two_pass_split_on_large_open_workload(self) -> None:
        # Large workload (1000 units): single_shrunk @ rate 25 = 40.0 min
        # Split @ 5% tight: 950/80 + 50/25 + 1.50 = 11.875 + 2.0 + 1.5 = 15.375 min
        sel = ShrinkVsSplitBottleneckSelector(changeover_cost=1.20, blend_risk_cost=0.30)
        dec = sel.select(
            total_workload=1000.0,
            bottleneck_fraction=0.05,
            bottleneck_capacity=4.0,
            open_capacity=16.0,
            catalog=self.catalog,
        )
        self.assertEqual(dec.strategy, "two_pass_split")
        self.assertEqual(dec.primary_primitive_id, "p_coarse_16")
        self.assertEqual(dec.rest_primitive_id, "p_tight_4")
        self.assertGreater(dec.cost_advantage, 20.0)

    def test_lazy_package_exports_resolve(self) -> None:
        self.assertIs(workshop.ReachableHorizonRegretScorer, ReachableHorizonRegretScorer)
        self.assertIs(workshop.MonotoneAbstentionGuard, MonotoneAbstentionGuard)
        self.assertIs(workshop.CandidateRelativePatchProjector, CandidateRelativePatchProjector)
        self.assertIs(workshop.ShrinkVsSplitBottleneckSelector, ShrinkVsSplitBottleneckSelector)


if __name__ == "__main__":
    unittest.main()
