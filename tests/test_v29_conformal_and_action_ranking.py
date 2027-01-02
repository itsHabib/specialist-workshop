"""Regression tests for Specialist Workshop v2.9 multi-head split conformal sets and counterfactual action ranking."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

import specialist_workshop
import workshop
from workshop.mcp_server import (
    ALL_MCP_TOOL_NAMES,
    MCP_TOOLS_SPEC,
    TOOL_CONFORMAL_ACTION_RANK,
    WorkshopMCPServer,
    run_mcp_self_test,
)
from workshop.multi_head_diagnostics import (
    ActionGuardRule,
    CrossHeadRule,
    HeadSpec,
    InterventionSpec,
    StatePreMaskRule,
    build_demo_conformal_action_payload,
    evaluate_intervention_policy,
    evaluate_multi_head_conformal,
    fit_multi_head_conformal_calibrator,
    predict_multi_head_conformal_sets,
    rank_counterfactual_interventions,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class MultiHeadConformalTests(unittest.TestCase):
    def test_exact_finite_sample_quantile_and_group_leakage_guards(self) -> None:
        payload = build_demo_conformal_action_payload(seed=19)
        specs = payload["head_specs"]
        records = payload["records"]
        open_rows = [r for r in records if r["split"] in ("train", "val")]

        # Passing holdout/test rows into calibration must fail closed.
        with self.assertRaisesRegex(ValueError, "Holdout/test rows"):
            fit_multi_head_conformal_calibrator(
                records,
                specs,
                source_tier="tier3_coherent_posttrained",
                alpha=0.10,
            )

        # Passing train-only rows with zero out-of-train val rows must fail closed (never calibrate in-sample!).
        train_only = [r for r in records if r["split"] == "train"]
        with self.assertRaisesRegex(ValueError, "out-of-train 'val'"):
            fit_multi_head_conformal_calibrator(
                train_only,
                specs,
                source_tier="tier3_coherent_posttrained",
                alpha=0.10,
            )

        # Overlapping group_id between train and val must fail closed.
        leaked_open = [dict(r) for r in open_rows]
        val_idx = next(i for i, r in enumerate(leaked_open) if r["split"] == "val")
        leaked_open[val_idx] = {**leaked_open[val_idx], "group_id": leaked_open[0]["group_id"]}
        with self.assertRaisesRegex(ValueError, "Group split leakage"):
            fit_multi_head_conformal_calibrator(
                leaked_open,
                specs,
                source_tier="tier3_coherent_posttrained",
                alpha=0.10,
            )

        # Fit both LAC and APS calibrators and verify finite-sample coverage & set-size efficiency vs uncalibrated tier2.
        for method in ("lac", "aps"):
            cal = fit_multi_head_conformal_calibrator(
                open_rows,
                specs,
                source_tier="tier3_coherent_posttrained",
                alpha=0.10,
                score_method=method,
                state_premasks=payload["state_premasks"],
                cross_head_rules=payload["cross_head_rules"],
            )
            self.assertEqual(cal.calibration_groups, tuple(sorted({r["group_id"] for r in open_rows if r["split"] == "val"})))
            audit = evaluate_multi_head_conformal(
                records,
                cal,
                specs,
                tier_key="tier3_coherent_posttrained",
                uncalibrated_tier="tier2_surface_specialist",
            )
            self.assertTrue(audit.zero_group_leakage)
            self.assertEqual(audit.verdict, "CERTIFIED_MULTI_HEAD_CONFORMAL_COVERAGE")
            self.assertGreaterEqual(audit.macro_empirical_coverage, 0.90)
            self.assertIsNotNone(audit.macro_disguised_coverage)
            self.assertGreaterEqual(audit.macro_disguised_coverage or 0.0, 0.88)
            self.assertIsNotNone(audit.mean_set_size_reduction_vs_uncalibrated)
            self.assertGreater(audit.mean_set_size_reduction_vs_uncalibrated or 0.0, 0.15)

        # Overlap between calibration groups and test evaluation groups must fail closed.
        cal_lac = fit_multi_head_conformal_calibrator(
            open_rows,
            specs,
            source_tier="tier3_coherent_posttrained",
            alpha=0.10,
        )
        tampered_eval = [
            ({**r, "group_id": cal_lac.calibration_groups[0]} if r["split"] == "test" else r)
            for r in records
        ]
        with self.assertRaisesRegex(ValueError, "Group split leakage"):
            evaluate_multi_head_conformal(
                tampered_eval,
                cal_lac,
                specs,
                tier_key="tier3_coherent_posttrained",
            )

    def test_small_sample_conservative_clamping_and_premask_exclusion(self) -> None:
        specs = [HeadSpec("route_corridor", ("north_fast", "central_mesh", "deep_express"))]
        premasks = [StatePreMaskRule("route_corridor", "deep_express", "headroom_span", "<=", 5.0, "SPAN_CEILING")]
        # n = 4 val rows at alpha = 0.10 -> ceil((4 + 1) * 0.90) = ceil(4.5) = 5 > 4 -> conservative_full_set = True!
        tiny_val = [
            {
                "group_id": f"val_g{i}",
                "split": "val",
                "features": {"headroom_span": 12.0},
                "targets": {"route_corridor": "north_fast"},
                "probs": {"route_corridor": {"north_fast": 0.70, "central_mesh": 0.20, "deep_express": 0.10}},
            }
            for i in range(4)
        ]
        cal = fit_multi_head_conformal_calibrator(
            tiny_val,
            specs,
            alpha=0.10,
            state_premasks=premasks,
        )
        self.assertTrue(cal.conservative_full_set_by_head["route_corridor"])
        self.assertEqual(cal.q_hat_by_head["route_corridor"], 1.0)

        # Even under conservative full set, physically vetoed pre-mask label (headroom_span <= 5.0) is excluded!
        pred_low_span = predict_multi_head_conformal_sets(
            {"route_corridor": {"north_fast": 0.45, "central_mesh": 0.35, "deep_express": 0.20}},
            cal,
            specs,
            state_features={"headroom_span": 3.5},
        )
        self.assertEqual(
            set(pred_low_span["heads"]["route_corridor"]["prediction_set"]),
            {"north_fast", "central_mesh"},
        )
        self.assertIn("SPAN_CEILING", pred_low_span["premasks_fired"])


class CounterfactualActionRankerTests(unittest.TestCase):
    def test_cvar_hazard_attribution_noop_dominance_and_guard_invariants(self) -> None:
        payload = build_demo_conformal_action_payload(seed=19)
        specs = payload["head_specs"]
        ivs = payload["interventions"]
        umat = payload["utility_matrix"]

        # 1. High-surge state: engage_surge_shield neutralizes surge_alert:surge_active and beats switching_margin.
        surge_probs = {
            "mode_family": {"direct": 0.20, "staged": 0.22, "buffered": 0.58},
            "surge_alert": {"surge_active": 0.76, "standard_load": 0.16, "idle_drop": 0.08},
            "route_corridor": {"north_fast": 0.56, "central_mesh": 0.28, "deep_express": 0.16},
        }
        rk_surge = rank_counterfactual_interventions(
            specs,
            ivs,
            umat,
            state_features={"headroom_span": 18.0},
            base_probs=surge_probs,
            baseline_action="noop_default",
            switching_margin=0.05,
            cvar_alpha=0.10,
            cvar_weight=0.25,
            state_premasks=payload["state_premasks"],
            cross_head_rules=payload["cross_head_rules"],
        )
        self.assertEqual(rk_surge.recommended_action, "engage_surge_shield")
        self.assertFalse(rk_surge.noop_dominance_held)
        self.assertGreater(rk_surge.recommended_delta_utility, 0.50)
        top_entry = rk_surge.ranked_interventions[0]
        self.assertTrue(top_entry["recommended"])
        self.assertEqual(
            top_entry["primary_neutralized_hazard"]["head"],
            "surge_alert",
        )
        self.assertEqual(
            top_entry["primary_neutralized_hazard"]["label"],
            "surge_active",
        )

        # 2. Low-span state (headroom_span = 4.0 <= 5.0): high_span_express_boost must be blocked by ActionGuardRule,
        # and high switching_margin forces no-op dominance to hold cleanly!
        calm_probs = {
            "mode_family": {"direct": 0.74, "staged": 0.18, "buffered": 0.08},
            "surge_alert": {"surge_active": 0.04, "standard_load": 0.86, "idle_drop": 0.10},
            "route_corridor": {"north_fast": 0.68, "central_mesh": 0.30, "deep_express": 0.02},
        }
        rk_calm = rank_counterfactual_interventions(
            specs,
            ivs,
            umat,
            state_features={"headroom_span": 4.0},
            base_probs=calm_probs,
            baseline_action="noop_default",
            switching_margin=0.15,
            state_premasks=payload["state_premasks"],
            cross_head_rules=payload["cross_head_rules"],
        )
        self.assertTrue(rk_calm.noop_dominance_held)
        self.assertEqual(rk_calm.recommended_action, "noop_default")
        by_act = {x["action"]: x for x in rk_calm.ranked_interventions}
        self.assertFalse(by_act["high_span_express_boost"]["guard_ok"])
        self.assertIn(
            "SPAN_CEILING_BLOCKS_EXPRESS",
            by_act["high_span_express_boost"]["guard_violations"],
        )

        # 3. Sealed holdout policy evaluation proves positive realized utility lift.
        pol_eval = evaluate_intervention_policy(
            payload["records"],
            specs,
            ivs,
            umat,
            source_tier="tier3_coherent_posttrained",
            baseline_action="noop_default",
            switching_margin=0.04,
            state_premasks=payload["state_premasks"],
            cross_head_rules=payload["cross_head_rules"],
            bootstrap_rounds=300,
        )
        self.assertEqual(pol_eval.verdict, "PROMOTE_INTERVENTION_POLICY")
        self.assertIsNotNone(pol_eval.realized_utility_lift_ci95)
        self.assertGreater((pol_eval.realized_utility_lift_ci95 or (0.0, 0.0, 0.0))[0], 0.05)

    def test_cli_mcp_parity_exports_and_self_test(self) -> None:
        self.assertIn(TOOL_CONFORMAL_ACTION_RANK, ALL_MCP_TOOL_NAMES)
        self.assertEqual(tuple(s["name"] for s in MCP_TOOLS_SPEC), ALL_MCP_TOOL_NAMES)
        for sym in (
            "MultiHeadConformalCalibrator",
            "MultiHeadConformalEvalReport",
            "ActionGuardRule",
            "InterventionSpec",
            "InterventionRankingReport",
            "InterventionPolicyEvalReport",
            "fit_multi_head_conformal_calibrator",
            "predict_multi_head_conformal_sets",
            "evaluate_multi_head_conformal",
            "rank_counterfactual_interventions",
            "evaluate_intervention_policy",
            "build_demo_conformal_action_payload",
            "TOOL_CONFORMAL_ACTION_RANK",
        ):
            self.assertIs(getattr(specialist_workshop, sym), getattr(workshop, sym))

        server = WorkshopMCPServer()
        mcp_out = server.dispatch_tool(TOOL_CONFORMAL_ACTION_RANK, {"demo": True})
        proc = subprocess.run(
            [sys.executable, "-B", "-S", "-m", "workshop", "advise", "conformal-action-rank", "--demo"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(json.loads(proc.stdout), mcp_out)

        self_test = run_mcp_self_test()
        self.assertTrue(self_test["passed"], self_test)
        self.assertEqual(self_test["response_frame_count"], 22)
        self.assertEqual(len(self_test["tools"]), 19)


class BlindBreakerColdReadRegressionTests(unittest.TestCase):
    def test_train_to_test_group_leakage_and_unsplit_calibration_rejected(self) -> None:
        payload = build_demo_conformal_action_payload(seed=19)
        specs = payload["head_specs"]
        records = payload["records"]
        open_rows = [r for r in records if r["split"] in ("train", "val")]

        cal = fit_multi_head_conformal_calibrator(
            open_rows,
            specs,
            source_tier="tier3_coherent_posttrained",
        )
        self.assertGreater(len(cal.train_groups), 0)

        # Relabeling train groups as split="test" in a separate evaluation call must fail closed!
        leaked_train_as_test = [{**r, "split": "test"} for r in records if r["split"] == "train"]
        with self.assertRaisesRegex(ValueError, "Group split leakage between train"):
            evaluate_multi_head_conformal(
                leaked_train_as_test,
                cal,
                specs,
                tier_key="tier3_coherent_posttrained",
            )

        # Unsplit records (missing explicit 'split' tags) must fail closed in both fit and MCP tool.
        unsplit = [{k: v for k, v in r.items() if k != "split"} for r in records if r["split"] == "train"]
        with self.assertRaisesRegex(ValueError, "explicit 'split' tags"):
            fit_multi_head_conformal_calibrator(
                unsplit,
                specs,
                source_tier="tier3_coherent_posttrained",
            )
        with self.assertRaisesRegex(ValueError, "explicit 'split' tags"):
            WorkshopMCPServer().dispatch_tool(
                TOOL_CONFORMAL_ACTION_RANK,
                {"records": unsplit, "head_specs": specs, "source_tier": "tier3_coherent_posttrained"},
            )

    def test_dp_state_compression_preserves_cross_head_rules_and_conditional_heads(self) -> None:
        # 8 heads (> 2048 joint states at H5: 4^6 = 4096) with CrossHeadRule("H0", "a", "H7", "x")
        many_specs = [HeadSpec(f"H{i}", ("a", "b", "c", "d")) for i in range(6)] + [
            HeadSpec("H6", ("a", "b")),
            HeadSpec("H7", ("x", "y")),
        ]
        probs_zero_h0a = {f"H{i}": {"a": 0.0, "b": 0.99, "c": 0.005, "d": 0.005} for i in range(6)}
        probs_zero_h0a["H6"] = {"a": 0.999, "b": 0.001}
        probs_zero_h0a["H7"] = {"x": 0.999, "y": 0.001}
        umat = {
            "default": {
                **{f"H{i}": dict.fromkeys(("a", "b", "c", "d"), 0.0) for i in range(6)},
                "H6": {"a": 0.0, "b": 0.0},
                "H7": {"x": 10.0, "y": -10.0},
            },
            "noop": {},
        }
        rk_clean = rank_counterfactual_interventions(
            many_specs,
            [InterventionSpec("noop", is_noop=True)],
            umat,
            base_probs=probs_zero_h0a,
            cross_head_rules=[CrossHeadRule("H0", "a", "H7", "x", penalty=10.0)],
        )
        # Since P(H0="a") ~ 0, H6="a" must never be misread as H0="a"; expected utility ~ +9.98!
        self.assertGreater(rk_clean.baseline_expected_utility, 9.95)

        # And when P(H0="a") = 0.999 and P(H7="x") = 0.50, H0="a" survives 512-bin compression and blocks H7="x"!
        probs_strong_h0a = {
            **probs_zero_h0a,
            "H0": {"a": 0.999, "b": 0.001, "c": 0.0, "d": 0.0},
            "H7": {"x": 0.50, "y": 0.50},
        }
        rk_blocked = rank_counterfactual_interventions(
            many_specs,
            [InterventionSpec("noop", is_noop=True)],
            umat,
            base_probs=probs_strong_h0a,
            cross_head_rules=[CrossHeadRule("H0", "a", "H7", "x", penalty=10.0)],
        )
        self.assertLess(rk_blocked.baseline_expected_utility, -9.5)

        # Conditional head utility must only accrue on branches where conditional_head matches conditional_labels.
        cond_specs = [
            HeadSpec("sub_corridor", ("fast", "slow"), conditional_head="gate_mode", conditional_labels=("open",)),
            HeadSpec("gate_mode", ("open", "closed")),
        ]
        cond_probs = {
            "gate_mode": {"open": 0.25, "closed": 0.75},
            "sub_corridor": {"fast": 1.0, "slow": 0.0},
        }
        cond_umat = {
            "default": {
                "gate_mode": {"open": 0.0, "closed": 0.0},
                "sub_corridor": {"fast": 4.0, "slow": -4.0},
            },
            "noop": {},
        }
        rk_cond = rank_counterfactual_interventions(
            cond_specs,
            [InterventionSpec("noop", is_noop=True)],
            cond_umat,
            base_probs=cond_probs,
        )
        # Active only 25% of the time -> E[U] ~= 0.25 * 4.0 = 1.0 (not 4.0!)
        self.assertAlmostEqual(rk_cond.baseline_expected_utility, 1.0, places=2)

    def test_unlabeled_empty_holdout_targets_and_invalid_target_typos(self) -> None:
        payload = build_demo_conformal_action_payload(seed=19)
        specs = payload["head_specs"]

        # Unlabeled holdout targets={} must yield realized_utility_lift_ci95=None rather than -action_cost!
        unlabeled = [({**r, "targets": {}} if r["split"] == "test" else r) for r in payload["records"]]
        pol = evaluate_intervention_policy(
            unlabeled,
            specs,
            payload["interventions"],
            payload["utility_matrix"],
            source_tier="tier3_coherent_posttrained",
            baseline_action="noop_default",
            switching_margin=0.04,
            state_premasks=payload["state_premasks"],
            cross_head_rules=payload["cross_head_rules"],
        )
        self.assertIsNone(pol.realized_utility_lift_ci95)
        self.assertEqual(pol.verdict, "PROMOTE_INTERVENTION_POLICY")

        # Invalid typo label in active holdout targets must raise ValueError instead of silently skipping.
        typo_rows = [
            ({**r, "targets": {**r["targets"], "mode_family": "INVALID_TYPO"}} if r["split"] == "test" else r)
            for r in payload["records"]
        ]
        with self.assertRaisesRegex(ValueError, "unknown target"):
            evaluate_intervention_policy(
                typo_rows,
                specs,
                payload["interventions"],
                payload["utility_matrix"],
                source_tier="tier3_coherent_posttrained",
                baseline_action="noop_default",
            )

    def test_inactive_conditional_head_zero_eval_obs_does_not_poison_macro_coverage(self) -> None:
        specs = [
            HeadSpec("gate_mode", ("open", "closed")),
            HeadSpec("sub_corridor", ("fast", "slow"), conditional_head="gate_mode", conditional_labels=("open",)),
        ]
        val_rows = [
            {
                "group_id": f"vg_{i}",
                "split": "val",
                "targets": {"gate_mode": "open" if i % 2 == 0 else "closed", "sub_corridor": "fast"},
                "probs": {
                    "gate_mode": {"open": 0.85 if i % 2 == 0 else 0.15, "closed": 0.15 if i % 2 == 0 else 0.85},
                    "sub_corridor": {"fast": 0.90, "slow": 0.10},
                },
            }
            for i in range(20)
        ]
        # All holdout test rows have gate_mode="closed", so sub_corridor has 0 active eval rows.
        test_rows = [
            {
                "group_id": f"tg_{i}",
                "split": "test",
                "targets": {"gate_mode": "closed"},
                "probs": {
                    "gate_mode": {"open": 0.08, "closed": 0.92},
                    "sub_corridor": {"fast": 0.50, "slow": 0.50},
                },
            }
            for i in range(12)
        ]
        cal = fit_multi_head_conformal_calibrator(val_rows, specs, alpha=0.10)
        audit = evaluate_multi_head_conformal(val_rows + test_rows, cal, specs)
        self.assertEqual(audit.per_head["sub_corridor"]["scored_count"], 0)
        self.assertIsNone(audit.per_head["sub_corridor"]["empirical_coverage"])
        self.assertEqual(audit.macro_empirical_coverage, 1.0)
        self.assertEqual(audit.verdict, "CERTIFIED_MULTI_HEAD_CONFORMAL_COVERAGE")

    def test_predictions_key_forwarding_strict_json_types_and_min_groups_gate(self) -> None:
        payload = build_demo_conformal_action_payload(seed=19)
        specs = payload["head_specs"]

        # Rows using "predictions" (without "probs" or "tiers") must work in evaluate_intervention_policy & MCP query_state.
        pred_key_rows = [
            {
                "case_id": r["case_id"],
                "group_id": r["group_id"],
                "split": r["split"],
                "features": r["features"],
                "targets": r["targets"],
                "is_disguised": r["is_disguised"],
                "predictions": r["tiers"]["tier3_coherent_posttrained"],
            }
            for r in payload["records"]
        ]
        pol_pred = evaluate_intervention_policy(
            pred_key_rows,
            specs,
            payload["interventions"],
            payload["utility_matrix"],
            baseline_action="noop_default",
            switching_margin=0.04,
        )
        self.assertEqual(pol_pred.verdict, "PROMOTE_INTERVENTION_POLICY")

        mcp_res = WorkshopMCPServer().dispatch_tool(
            TOOL_CONFORMAL_ACTION_RANK,
            {
                "records": pred_key_rows,
                "head_specs": specs,
                "interventions": payload["interventions"],
                "utility_matrix": payload["utility_matrix"],
                "baseline_action": "noop_default",
                "query_state": pred_key_rows[-1],
            },
        )
        self.assertIn("sample_state_decision", mcp_res)
        self.assertIn("action_ranking", mcp_res["sample_state_decision"])

        # Boolean masquerading as float/int or bootstrap_rounds < 2 must fail closed.
        for bad_args in (
            {"demo": True, "alpha": True},
            {"demo": True, "switching_margin": False},
            {"demo": True, "bootstrap_rounds": True},
            {"demo": True, "bootstrap_rounds": 1},
        ):
            with self.assertRaises(ValueError):
                WorkshopMCPServer().dispatch_tool(TOOL_CONFORMAL_ACTION_RANK, bad_args)

        # Single-group holdout evaluation must not promote via collapsed zero-width bootstrap CI.
        one_test_group = [
            ({**r, "group_id": "single_test_grp"} if r["split"] == "test" else r)
            for r in payload["records"]
        ]
        pol_single = evaluate_intervention_policy(
            one_test_group,
            specs,
            payload["interventions"],
            payload["utility_matrix"],
            source_tier="tier3_coherent_posttrained",
            baseline_action="noop_default",
            switching_margin=0.04,
        )
        self.assertEqual(pol_single.verdict, "INSUFFICIENT_GROUPS_FOR_PROMOTION")

    def test_round2_cvar_tail_compression_partial_targets_and_type_guards(self) -> None:
        # 1. Tail-exact DP compression: catastrophic 0.1% H0="a" (-500) must not merge into 88.7% modal atom (+1).
        specs6 = [HeadSpec(f"H{i}", ("a", "b", "c", "d")) for i in range(6)]
        probs6 = {
            "H0": {"a": 0.001, "b": 0.900, "c": 0.050, "d": 0.049},
            **{f"H{i}": {"a": 0.001, "b": 0.997, "c": 0.001, "d": 0.001} for i in range(1, 6)},
        }
        umat6 = {
            "default": {
                "H0": {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0},
                **{f"H{i}": {"a": 0.001, "b": 0.0, "c": 0.002, "d": 0.003} for i in range(1, 6)},
            },
            "noop": {},
            "reckless_boost": {"H0": {"a": -500.0, "b": 1.0, "c": 1.0, "d": 1.0}},
        }
        ivs = [
            InterventionSpec("noop", is_noop=True),
            InterventionSpec("reckless_boost", worst_case_cvar_floor=-2.0),
        ]
        rk_comp = rank_counterfactual_interventions(
            specs6, ivs, umat6, base_probs=probs6, baseline_action="noop", cvar_alpha=0.10, cvar_weight=0.25
        )
        self.assertEqual(rk_comp.recommended_action, "noop")
        by_act = {x["action"]: x for x in rk_comp.ranked_interventions}
        self.assertFalse(by_act["reckless_boost"]["guard_ok"])
        self.assertIn("WORST_DECILE_CVAR_FLOOR", by_act["reckless_boost"]["guard_violations"])
        self.assertAlmostEqual(by_act["reckless_boost"]["worst_decile_cvar"], -4.01, places=1)

        # 2. Partially missing unconditional target ("surge_alert": None) must fail closed instead of dropping hazard head.
        payload = build_demo_conformal_action_payload(seed=19)
        partial_missing = [
            ({**r, "targets": {**r["targets"], "surge_alert": None}} if r["split"] == "test" else r)
            for r in payload["records"]
        ]
        with self.assertRaisesRegex(ValueError, "missing target label"):
            evaluate_intervention_policy(
                partial_missing,
                payload["head_specs"],
                payload["interventions"],
                payload["utility_matrix"],
                source_tier="tier3_coherent_posttrained",
                baseline_action="noop_default",
            )

        # 3. Strict JSON type validation in InterventionSpec.from_obj and ActionGuardRule.from_obj.
        for bad_iv in (
            {"name": "act1", "is_noop": "false"},
            {"name": "act1", "action_cost": True},
            {"name": "act1", "worst_case_cvar_floor": False},
            {"name": "act1", "forbidden_when": [{"feature": "x", "op": "<=", "threshold": True}]},
        ):
            with self.assertRaises(ValueError):
                InterventionSpec.from_obj(bad_iv)

        # 4. 2-level conditional chain A -> B -> C skips inactive grandchild C when A="closed", B="open".
        chain_specs = [
            HeadSpec("A", ("open", "closed")),
            HeadSpec("B", ("open", "closed"), conditional_head="A", conditional_labels=("open",)),
            HeadSpec("C", ("fast", "slow"), conditional_head="B", conditional_labels=("open",)),
        ]
        val_chain = [
            {
                "group_id": f"vc_{i}",
                "split": "val",
                "targets": {"A": "open", "B": "open", "C": "fast"},
                "probs": {
                    "A": {"open": 0.9, "closed": 0.1},
                    "B": {"open": 0.9, "closed": 0.1},
                    "C": {"fast": 0.9, "slow": 0.1},
                },
            }
            for i in range(18)
        ]
        test_chain = [
            {
                "group_id": f"tc_{i}",
                "split": "test",
                "targets": {"A": "closed", "B": "open", "C": "slow"},
                "probs": {
                    "A": {"open": 0.1, "closed": 0.9},
                    "B": {"open": 0.9, "closed": 0.1},
                    "C": {"fast": 0.95, "slow": 0.05},
                },
            }
            for i in range(12)
        ]
        cal_chain = fit_multi_head_conformal_calibrator(val_chain, chain_specs, alpha=0.10)
        aud_chain = evaluate_multi_head_conformal(val_chain + test_chain, cal_chain, chain_specs)
        self.assertEqual(aud_chain.per_head["B"]["scored_count"], 0)
        self.assertEqual(aud_chain.per_head["C"]["scored_count"], 0)
        self.assertEqual(aud_chain.verdict, "CERTIFIED_MULTI_HEAD_CONFORMAL_COVERAGE")

        # 5. Single calibration cluster under cluster_correction=True clamps conservatively to full set.
        one_cluster_val = [{**r, "group_id": "only_val_cluster"} for r in val_chain]
        cal_one = fit_multi_head_conformal_calibrator(
            one_cluster_val, chain_specs[:1], alpha=0.10, cluster_correction=True
        )
        self.assertTrue(cal_one.conservative_full_set_by_head["A"])

        # 6. Tail-risk hedge winning on risk_adjusted_utility at rank=1 is properly recommended.
        hedge_specs = [HeadSpec("H", ("tail", "normal"))]
        hedge_probs = {"H": {"tail": 0.10, "normal": 0.90}}
        hedge_umat = {
            "noop": {"H": {"tail": -4.0, "normal": 1.0}},
            "tail_hedge": {"H": {"tail": 0.49, "normal": 0.49}},
            "tiny_tweak": {"H": {"tail": -3.95, "normal": 1.01}},
        }
        rk_hedge = rank_counterfactual_interventions(
            hedge_specs,
            [
                InterventionSpec("noop", is_noop=True),
                InterventionSpec("tail_hedge"),
                InterventionSpec("tiny_tweak"),
            ],
            hedge_umat,
            base_probs=hedge_probs,
            baseline_action="noop",
            cvar_alpha=0.10,
            cvar_weight=0.50,
            switching_margin=0.02,
        )
        self.assertEqual(rk_hedge.recommended_action, "tail_hedge")
        self.assertEqual(rk_hedge.ranked_interventions[0]["action"], "tail_hedge")
        self.assertTrue(rk_hedge.ranked_interventions[0]["recommended"])

    def test_round3_many_signature_cvar_unequal_cluster_icc_and_nan_feature_guards(self) -> None:
        # 1A & 1B: 1,024 and 3,072 active signatures (both redundant and distinct penalties) preserve lower-tail CVaR & E[U].
        specs = (
            [HeadSpec("H0", ("catastrophe", "ok1", "ok2"))]
            + [HeadSpec(f"H{i}", ("a", "b", "c", "d")) for i in range(1, 6)]
            + [HeadSpec("H6", ("x", "y"))]
        )
        probs_1a = {
            "H0": {"catastrophe": 0.02, "ok1": 0.49, "ok2": 0.49},
            **{f"H{i}": {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25} for i in range(1, 6)},
            "H6": {"x": 0.999999, "y": 0.000001},
        }
        # Distinct penalties per label so equivalence classes cannot collapse all 4^5 = 1,024 signatures!
        distinct_pens = {"a": 0.01, "b": 0.02, "c": 0.03, "d": 0.04}
        rules_distinct = [
            CrossHeadRule(f"H{i}", lbl, "H6", "y", penalty=pen)
            for i in range(1, 6)
            for lbl, pen in distinct_pens.items()
        ]
        umat_1a = {
            "default": {
                "H0": {"catastrophe": 0.0, "ok1": 0.0, "ok2": 0.0},
                **{f"H{i}": {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0} for i in range(1, 6)},
                "H6": {"x": 0.0, "y": 0.0},
            },
            "noop": {},
            "reckless_boost": {"H0": {"catastrophe": -200.0, "ok1": 10.0, "ok2": 10.0}},
        }
        ivs = [
            InterventionSpec("noop", is_noop=True),
            InterventionSpec("reckless_boost", worst_case_cvar_floor=-5.0),
        ]
        rk_1a = rank_counterfactual_interventions(
            specs,
            ivs,
            umat_1a,
            base_probs=probs_1a,
            baseline_action="noop",
            cvar_alpha=0.10,
            cvar_weight=0.25,
            max_cvar_drop=2.0,
            cross_head_rules=rules_distinct,
        )
        self.assertEqual(rk_1a.recommended_action, "noop")
        by_act_1a = {x["action"]: x for x in rk_1a.ranked_interventions}
        self.assertFalse(by_act_1a["reckless_boost"]["guard_ok"])
        self.assertAlmostEqual(by_act_1a["reckless_boost"]["worst_decile_cvar"], -32.0, places=1)

        rules_1b = rules_distinct + [
            CrossHeadRule("H0", "catastrophe", "H6", "y", penalty=0.05),
            CrossHeadRule("H0", "ok1", "H6", "y", penalty=0.06),
        ]
        probs_1b = {**probs_1a, "H0": {"catastrophe": 0.05, "ok1": 0.48, "ok2": 0.47}}
        umat_1b = {**umat_1a, "reckless_boost": {"H0": {"catastrophe": -500.0, "ok1": 1.0, "ok2": 1.0}}}
        rk_1b = rank_counterfactual_interventions(
            specs,
            ivs,
            umat_1b,
            base_probs=probs_1b,
            baseline_action="noop",
            cvar_alpha=0.10,
            cvar_weight=0.25,
            max_cvar_drop=2.0,
            cross_head_rules=rules_1b,
        )
        self.assertEqual(rk_1b.recommended_action, "noop")
        by_act_1b = {x["action"]: x for x in rk_1b.ranked_interventions}
        self.assertLess(by_act_1b["reckless_boost"]["expected_utility"], -20.0)
        self.assertLess(by_act_1b["reckless_boost"]["worst_decile_cvar"], -200.0)

        # 2. Unequal clusters (100 clones in giant_easy_cluster + 1 singleton_hard_cluster) must not collapse ICC to 0.
        h_one = [HeadSpec("H", ("a", "b", "c"))]
        unequal_val = [
            {
                "group_id": "giant_easy_cluster",
                "split": "val",
                "targets": {"H": "a"},
                "probs": {"H": {"a": 0.95, "b": 0.03, "c": 0.02}},
            }
            for _ in range(100)
        ] + [
            {
                "group_id": "singleton_hard_cluster",
                "split": "val",
                "targets": {"H": "b"},
                "probs": {"H": {"a": 0.70, "b": 0.20, "c": 0.10}},
            }
        ]
        cal_unequal = fit_multi_head_conformal_calibrator(
            unequal_val, h_one, alpha=0.10, cluster_correction=True
        )
        self.assertLess((cal_unequal.effective_n_by_head or {})["H"], 3.0)
        self.assertTrue(cal_unequal.conservative_full_set_by_head["H"])

        # 3. Partially-unlabeled holdout cohort with only 1 labeled group must return INSUFFICIENT_GROUPS_FOR_PROMOTION.
        payload = build_demo_conformal_action_payload(seed=19)
        test_gids = sorted({r["group_id"] for r in payload["records"] if r["split"] == "test"})
        one_labeled_grp = [
            ({**r, "targets": {}} if (r["split"] == "test" and r["group_id"] != test_gids[0]) else r)
            for r in payload["records"]
        ]
        pol_one_lbl = evaluate_intervention_policy(
            one_labeled_grp,
            payload["head_specs"],
            payload["interventions"],
            payload["utility_matrix"],
            source_tier="tier3_coherent_posttrained",
            baseline_action="noop_default",
            switching_margin=0.04,
        )
        self.assertEqual(pol_one_lbl.verdict, "INSUFFICIENT_GROUPS_FOR_PROMOTION")

        # 4. NaN feature in feature_bounds, head_logit_deltas typo, and MCP boolean string args must fail closed.
        iv_bounded = InterventionSpec(
            "bounded_shift",
            feature_deltas=(("x", 1.0),),
            feature_bounds=(("x", (0.0, 5.0)),),
        )
        with self.assertRaises(ValueError):
            iv_bounded.apply_to_features({"x": float("nan")})

        iv_typo = InterventionSpec("typo_shift", head_logit_deltas=(("UNKNOWN_HEAD", (("a", 0.5),)),))
        with self.assertRaisesRegex(ValueError, "unknown head"):
            iv_typo.apply_head_logit_shifts({"H": {"a": 0.5, "b": 0.5, "c": 0.0}}, h_one)

        for bad_mcp in (
            {"demo": True, "baseline_action": True},
            {"demo": True, "score_method": False},
            {"demo": True, "score_method": ""},
            {"demo": True, "uncalibrated_tier": True},
        ):
            with self.assertRaises(ValueError):
                WorkshopMCPServer().dispatch_tool(TOOL_CONFORMAL_ACTION_RANK, bad_mcp)

    def test_round4_heterogeneous_regime_cvar_cumulative_worst_and_query_state(self) -> None:
        # 1. Heterogeneous signature-bucket tail: 20% bad_regime * 50.01% disaster = 10.002% global catastrophe tail
        h5_labels = ("tiny_scratch", "disaster_1", "disaster_2") + tuple(f"ok_{i}" for i in range(19))
        specs = [
            HeadSpec("H0", ("bad_regime", "good_regime")),
            HeadSpec("H1", ("a", "b", "c", "d")),
            HeadSpec("H2", ("a", "b", "c", "d")),
            HeadSpec("H3", ("a", "b", "c", "d")),
            HeadSpec("H4", ("a", "b", "c", "d")),
            HeadSpec("H5", h5_labels),
            HeadSpec("H6", ("x", "y")),
        ]
        probs = {
            "H0": {"bad_regime": 0.20, "good_regime": 0.80},
            **{f"H{i}": {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25} for i in range(1, 5)},
            "H5": {
                "tiny_scratch": 0.0001,
                "disaster_1": 0.25,
                "disaster_2": 0.25,
                **{f"ok_{i}": 0.4999 / 19.0 for i in range(19)},
            },
            "H6": {"x": 0.999999, "y": 0.000001},
        }
        rules = [CrossHeadRule("H0", "bad_regime", "H6", "y", penalty=0.05)] + [
            CrossHeadRule(f"H{i}", lbl, "H6", "y", penalty=pen)
            for i in range(1, 5)
            for lbl, pen in (("a", 0.01), ("b", 0.02), ("c", 0.03), ("d", 0.04))
        ]
        umat = {
            "default": {
                "H0": {"bad_regime": 0.0, "good_regime": 0.0},
                **{f"H{i}": {"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0} for i in range(1, 5)},
                "H5": dict.fromkeys(h5_labels, 0.0),
                "H6": {"x": 0.0, "y": 0.0},
            },
            "noop": {},
            "reckless_action": {
                "H0": {"bad_regime": -500.0, "good_regime": 2500.0},
                "H5": {
                    "tiny_scratch": -501.0,
                    "disaster_1": -500.0,
                    "disaster_2": -499.0,
                    **{f"ok_{i}": 2500.0 + i * 0.01 for i in range(19)},
                },
            },
        }
        rk = rank_counterfactual_interventions(
            specs,
            [
                InterventionSpec("noop", is_noop=True),
                InterventionSpec("reckless_action", worst_case_cvar_floor=0.0),
            ],
            umat,
            base_probs=probs,
            baseline_action="noop",
            cvar_alpha=0.10,
            cvar_weight=1.0,
            max_cvar_drop=0.0,
            cross_head_rules=rules,
        )
        self.assertEqual(rk.recommended_action, "noop")
        by_act = {x["action"]: x for x in rk.ranked_interventions}
        self.assertFalse(by_act["reckless_action"]["guard_ok"])
        self.assertAlmostEqual(by_act["reckless_action"]["worst_decile_cvar"], -999.5, delta=2.0)
        self.assertLessEqual(
            by_act["reckless_action"]["worst_case_utility"],
            by_act["reckless_action"]["worst_decile_cvar"],
        )

        # 2. Cumulative worst_case_utility when catastrophe mass (25%) splits across 3,125 fine atoms (8e-5 each).
        fine_specs = [HeadSpec("H0", ("catastrophe", "bonus"))] + [
            HeadSpec(f"H{i}", ("a", "b", "c", "d", "e")) for i in range(1, 6)
        ]
        fine_probs = {
            "H0": {"catastrophe": 0.25, "bonus": 0.75},
            **{f"H{i}": dict.fromkeys(("a", "b", "c", "d", "e"), 0.20) for i in range(1, 6)},
        }
        fine_umat = {
            "noop": {
                "H0": {"catastrophe": -1000.0, "bonus": 100.0},
                **{f"H{i}": {lbl: idx * 1e-4 for idx, lbl in enumerate(("a", "b", "c", "d", "e"))} for i in range(1, 6)},
            }
        }
        rk_fine = rank_counterfactual_interventions(
            fine_specs, [InterventionSpec("noop", is_noop=True)], fine_umat, base_probs=fine_probs
        )
        self.assertLessEqual(rk_fine.ranked_interventions[0]["worst_case_utility"], -999.0)

        # 3. 40,960-state conditional parent signature preservation (zero foreign rep_sig stamping!).
        c_specs = (
            [HeadSpec("H0", ("inactive_parent", "active_parent"))]
            + [HeadSpec(f"H{i}", ("a", "b", "c", "d")) for i in range(1, 6)]
            + [HeadSpec("H6", ("a", "b", "c", "d", "e"))]
            + [
                HeadSpec(
                    "H7",
                    ("payoff", "alt"),
                    conditional_head="H0",
                    conditional_labels=("active_parent",),
                )
            ]
        )
        c_probs = {
            "H0": {"inactive_parent": 0.15, "active_parent": 0.85},
            **{f"H{i}": {"a": 0.34, "b": 0.26, "c": 0.22, "d": 0.18} for i in range(1, 6)},
            "H6": {"a": 0.30, "b": 0.25, "c": 0.20, "d": 0.15, "e": 0.10},
            "H7": {"payoff": 0.999, "alt": 0.001},
        }
        c_rules = [
            CrossHeadRule(f"H{i}", lbl, "H7", "alt", penalty=0.001 * (i * 5 + j + 1))
            for i in range(1, 6)
            for j, lbl in enumerate(("a", "b", "c", "d"))
        ] + [
            CrossHeadRule("H6", lbl, "H7", "alt", penalty=0.05 + 0.001 * (j + 1))
            for j, lbl in enumerate(("a", "b", "c", "d", "e"))
        ]
        c_umat = {
            "noop": {
                "H0": {"inactive_parent": 1.0, "active_parent": 0.0},
                **{f"H{i}": {lbl: 0.0001 * j for j, lbl in enumerate(("a", "b", "c", "d"))} for i in range(1, 6)},
                "H6": {lbl: 0.0001 * j for j, lbl in enumerate(("a", "b", "c", "d", "e"))},
                "H7": {"payoff": 1000.0, "alt": 0.0},
            }
        }
        rk_cond_big = rank_counterfactual_interventions(
            c_specs,
            [InterventionSpec("noop", is_noop=True)],
            c_umat,
            base_probs=c_probs,
            cross_head_rules=c_rules,
        )
        self.assertAlmostEqual(rk_cond_big.baseline_expected_utility, 849.3, delta=5.0)
        self.assertAlmostEqual(rk_cond_big.baseline_cvar_utility, 1.0, delta=2.0)

        # 4. MCP query_state with direct "probs" on a multi-tier dataset works, and non-mapping query_state fails closed.
        demo = build_demo_conformal_action_payload(seed=19)
        res_q = WorkshopMCPServer().dispatch_tool(
            TOOL_CONFORMAL_ACTION_RANK,
            {
                "demo": True,
                "query_state": {
                    "case_id": "live_query_1",
                    "features": {"headroom_span": 4.0},
                    "probs": demo["records"][0]["tiers"]["tier3_coherent_posttrained"],
                },
            },
        )
        self.assertEqual(res_q["sample_state_decision"]["case_id"], "live_query_1")
        with self.assertRaisesRegex(ValueError, "query_state"):
            WorkshopMCPServer().dispatch_tool(
                TOOL_CONFORMAL_ACTION_RANK,
                {"demo": True, "query_state": "invalid_non_mapping"},
            )

    def test_round5_stroboscopic_signature_aliasing_constant_cluster_aps_and_immutable_args(self) -> None:
        # 1. Periodic (good, bad) pairs across 8,208 * 2 = 16,416 states must never suffer stroboscopic signature aliasing!
        sub_dims = [("H1", 19), ("H2", 3), ("H3", 3), ("H4", 3), ("H5", 4), ("H6", 4)]
        specs = [HeadSpec("H0", ("good", "bad"))]
        probs: dict[str, dict[str, float]] = {"H0": {"good": 0.51, "bad": 0.49}}
        h_utils: dict[str, dict[str, float]] = {}

        stride = 8208
        for name, k in sub_dims:
            lbls = tuple(f"l{j:02d}" for j in range(k))
            specs.append(HeadSpec(name, lbls))
            probs[name] = dict.fromkeys(lbls, 1.0 / k)
            stride //= k
            h_utils[name] = {lbl: idx * stride * 1e-3 for idx, lbl in enumerate(lbls)}

        specs.append(
            HeadSpec("H7", ("catastrophe", "ok"), conditional_head="H0", conditional_labels=("bad",))
        )
        probs["H7"] = {"catastrophe": 0.999999, "ok": 0.000001}

        umat = {
            "default": {
                "H0": {"good": 0.0, "bad": 0.0},
                **h_utils,
                "H7": {"catastrophe": 0.0, "ok": 0.0},
            },
            "noop": {},
            "reckless_action": {
                "H0": {"good": 1.0, "bad": 1.0},
                "H7": {"catastrophe": -100.0, "ok": 0.0},
            },
        }
        rk = rank_counterfactual_interventions(
            specs,
            [
                InterventionSpec("noop", is_noop=True),
                InterventionSpec("reckless_action", worst_case_cvar_floor=0.0),
            ],
            umat,
            base_probs=probs,
            baseline_action="noop",
            cvar_alpha=0.10,
            cvar_weight=0.25,
            max_cvar_drop=0.5,
        )
        self.assertEqual(rk.recommended_action, "noop")
        by_act = {x["action"]: x for x in rk.ranked_interventions}
        self.assertFalse(by_act["reckless_action"]["guard_ok"])
        self.assertAlmostEqual(by_act["reckless_action"]["expected_utility"], -43.9, delta=0.5)
        self.assertAlmostEqual(by_act["reckless_action"]["worst_decile_cvar"], -98.16, delta=0.8)

        # 2. Constant-score APS across only 2 calibration clusters under cluster_correction=True clamps conservatively.
        h_aps = [HeadSpec("H", ("a", "b", "c"))]
        val_2_clusters = [
            {"group_id": "val_g1", "split": "val", "targets": {"H": "a"}, "probs": {"H": {"a": 0.90, "b": 0.06, "c": 0.04}}}
            for _ in range(15)
        ] + [
            {"group_id": "val_g2", "split": "val", "targets": {"H": "a"}, "probs": {"H": {"a": 0.60, "b": 0.25, "c": 0.15}}}
            for _ in range(15)
        ]
        cal_aps = fit_multi_head_conformal_calibrator(
            val_2_clusters, h_aps, alpha=0.10, score_method="aps", cluster_correction=True
        )
        self.assertTrue(cal_aps.conservative_full_set_by_head["H"])
        self.assertLess((cal_aps.effective_n_by_head or {})["H"], 3.0)

        # 3. Duplicate feature keys in InterventionSpec fail closed; MCP dispatch_tool does not mutate caller args dict.
        with self.assertRaisesRegex(ValueError, "duplicate feature_deltas"):
            InterventionSpec("dup_fd", feature_deltas=(("x", 1.0), ("x", 2.0)))

        caller_args = {"demo": True, "switching_margin": 0.04}
        srv = WorkshopMCPServer()
        out1 = srv.dispatch_tool(TOOL_CONFORMAL_ACTION_RANK, caller_args)
        out2 = srv.dispatch_tool(TOOL_CONFORMAL_ACTION_RANK, caller_args)
        self.assertEqual(caller_args, {"demo": True, "switching_margin": 0.04})
        self.assertEqual(out1["conformal_audit"]["verdict"], out2["conformal_audit"]["verdict"])

    def test_round6_weyl_golden_ratio_phase_rare_signature_and_project_coherence_flag(self) -> None:
        # 1A. 8,160 signature blocks of exact width 1/8192 must NOT phase-lock at internal offset 0.50!
        cond_active = ("cat_1", "cat_2", "good")
        specs = [
            HeadSpec("H0", ("tiny_anchor", "cat_1", "cat_2", "good")),
            HeadSpec("H1", tuple(f"a{i}" for i in range(17)), conditional_head="H0", conditional_labels=cond_active),
            HeadSpec("H2", tuple(f"b{i}" for i in range(15)), conditional_head="H0", conditional_labels=cond_active),
            HeadSpec("H3", ("c0", "c1", "c2", "c3"), conditional_head="H0", conditional_labels=cond_active),
            HeadSpec("H4", ("d0", "d1", "d2", "d3"), conditional_head="H0", conditional_labels=cond_active),
            HeadSpec("H5", ("e0", "e1"), conditional_head="H0", conditional_labels=cond_active),
            HeadSpec("H6", ("main", "rare")),
        ]
        probs = {
            "H0": {"tiny_anchor": 1.0 / 256.0, "cat_1": 0.24, "cat_2": 0.24, "good": 1.0 - 1.0 / 256.0 - 0.48},
            "H1": dict.fromkeys((f"a{i}" for i in range(17)), 1.0 / 17.0),
            "H2": dict.fromkeys((f"b{i}" for i in range(15)), 1.0 / 15.0),
            "H3": dict.fromkeys(("c0", "c1", "c2", "c3"), 0.25),
            "H4": dict.fromkeys(("d0", "d1", "d2", "d3"), 0.25),
            "H5": dict.fromkeys(("e0", "e1"), 0.50),
            "H6": {"main": 0.999999, "rare": 0.000001},
        }
        rules = [
            CrossHeadRule(h_name, lbl, "H6", "rare", penalty=0.01 * (idx + 1))
            for h_name, count, pfx in (("H1", 17, "a"), ("H2", 15, "b"), ("H3", 4, "c"), ("H4", 4, "d"), ("H5", 2, "e"))
            for idx, lbl in enumerate(f"{pfx}{i}" for i in range(count))
        ]
        umat = {
            "default": {s.name: dict.fromkeys(s.labels, 0.0) for s in specs},
            "noop": {},
            "reckless_action": {
                "H0": {"tiny_anchor": -201.0, "cat_1": -200.0, "cat_2": -199.9, "good": 100.0},
            },
        }
        rk = rank_counterfactual_interventions(
            specs,
            [
                InterventionSpec("noop", is_noop=True),
                InterventionSpec("reckless_action", worst_case_cvar_floor=0.0),
            ],
            umat,
            base_probs=probs,
            baseline_action="noop",
            cvar_alpha=0.10,
            cvar_weight=0.25,
            max_cvar_drop=0.5,
            cross_head_rules=rules,
        )
        self.assertEqual(rk.recommended_action, "noop")
        by_act = {x["action"]: x for x in rk.ranked_interventions}
        self.assertFalse(by_act["reckless_action"]["guard_ok"])
        self.assertAlmostEqual(by_act["reckless_action"]["expected_utility"], -45.15, delta=1.0)
        self.assertAlmostEqual(by_act["reckless_action"]["worst_decile_cvar"], -200.0, delta=0.5)

        # 1B. Rare conditional parent signature (p = 5.5e-5 < 0.5 / 8192) must NOT go extinct before downstream child H7!
        sub_dims = [("H1", 19), ("H2", 3), ("H3", 3), ("H4", 3), ("H5", 4), ("H6", 4)]
        r_specs = [HeadSpec("H0", ("safe", "cat_parent"))]
        r_probs: dict[str, dict[str, float]] = {"H0": {"safe": 1.0 - 5.5e-5, "cat_parent": 5.5e-5}}
        r_utils: dict[str, dict[str, float]] = {}
        stride = 8208
        for name, k in sub_dims:
            lbls = tuple(f"l{j:02d}" for j in range(k))
            r_specs.append(HeadSpec(name, lbls))
            r_probs[name] = dict.fromkeys(lbls, 1.0 / k)
            stride //= k
            r_utils[name] = {lbl: idx * stride * 1e-4 for idx, lbl in enumerate(lbls)}
        # Give H1..H6 distinct sub-states (> 16,384 when combined with 2+ branches; add 3rd safe2 branch to exceed 16,384!)
        r_specs[0] = HeadSpec("H0", ("safe1", "safe2", "cat_parent"))
        r_probs["H0"] = {"safe1": 0.50, "safe2": 0.50 - 5.5e-5, "cat_parent": 5.5e-5}
        r_specs.append(HeadSpec("H7", ("boom", "ok"), conditional_head="H0", conditional_labels=("cat_parent",)))
        r_probs["H7"] = {"boom": 0.999999, "ok": 0.000001}
        r_umat = {
            "default": {
                "H0": {"safe1": 0.0, "safe2": 0.0, "cat_parent": 0.0},
                **r_utils,
                "H7": {"boom": 0.0, "ok": 0.0},
            },
            "noop": {},
            "trap_action": {
                "H0": {"safe1": 1.0, "safe2": 1.00001, "cat_parent": 2.0},
                "H7": {"boom": -1_000_000.0, "ok": 0.0},
            },
        }
        rk_trap = rank_counterfactual_interventions(
            r_specs,
            [InterventionSpec("noop", is_noop=True), InterventionSpec("trap_action")],
            r_umat,
            base_probs=r_probs,
            baseline_action="noop",
            cvar_alpha=0.0001,
        )
        self.assertEqual(rk_trap.recommended_action, "noop")
        by_trap = {x["action"]: x for x in rk_trap.ranked_interventions}
        self.assertLess(by_trap["trap_action"]["expected_utility"], -40.0)

        # 2. fit_multi_head_conformal_calibrator(project_coherence=False) preserves project_coherence=False at predict/eval!
        h_raw = [HeadSpec("H", ("a", "b", "c"))]
        unnorm_rows = [
            {
                "group_id": f"vg_{i}",
                "split": "val",
                "targets": {"H": "a" if i < 12 else "b"},
                "probs": {"H": {"a": 600.0, "b": 400.0, "c": 0.0}},
            }
            for i in range(20)
        ] + [
            {
                "group_id": f"tg_{i}",
                "split": "test",
                "targets": {"H": "a" if i < 12 else "b"},
                "probs": {"H": {"a": 600.0, "b": 400.0, "c": 0.0}},
            }
            for i in range(20)
        ]
        cal_raw = fit_multi_head_conformal_calibrator(unnorm_rows[:20], h_raw, alpha=0.10, project_coherence=False)
        self.assertFalse(cal_raw.project_coherence)
        aud_raw = evaluate_multi_head_conformal(unnorm_rows, cal_raw, h_raw)
        self.assertEqual(aud_raw.macro_empirical_coverage, 1.0)
        self.assertEqual(aud_raw.verdict, "CERTIFIED_MULTI_HEAD_CONFORMAL_COVERAGE")

    def test_round7_connected_components_weyl_gap_atomic_survival_and_dup_specs(self) -> None:
        # 1A. Weyl gap (1.55 * step) with 3 active signatures + 12,288 sub-states: exact per-signature quota & connected components!
        specs_a = [
            HeadSpec("H0", ("anchor", "cat_parent", "safe")),
            HeadSpec("H1", tuple(f"a{i}" for i in range(16))),
            HeadSpec("H2", tuple(f"b{i}" for i in range(16))),
            HeadSpec("H3", tuple(f"c{i}" for i in range(16))),
            HeadSpec("H4", tuple(f"d{i}" for i in range(3))),
            HeadSpec("H5", ("boom", "ok"), conditional_head="H0", conditional_labels=("cat_parent",)),
            HeadSpec("H6", ("x", "y"), conditional_head="H0", conditional_labels=("anchor",)),
            HeadSpec("H7", ("z1", "z2"), conditional_head="H0", conditional_labels=("safe",)),
        ]
        step = 1.0 / 8192.0
        p_anchor = 1.25 * step
        p_cat = 1.55 * step
        p_safe = 1.0 - p_anchor - p_cat
        probs_a = {
            "H0": {"anchor": p_anchor, "cat_parent": p_cat, "safe": p_safe},
            "H1": {f"a{i}": 1.0 / 16.0 for i in range(16)},
            "H2": {f"b{i}": 1.0 / 16.0 for i in range(16)},
            "H3": {f"c{i}": 1.0 / 16.0 for i in range(16)},
            "H4": {f"d{i}": 1.0 / 3.0 for i in range(3)},
            "H5": {"boom": 0.999999, "ok": 0.000001},
            "H6": {"x": 0.5, "y": 0.5},
            "H7": {"z1": 0.5, "z2": 0.5},
        }
        umat_a = {
            "default": {
                "H0": {"anchor": 0.0, "cat_parent": 0.0, "safe": 0.0},
                "H1": {f"a{i}": i * 1e-4 for i in range(16)},
                "H2": {f"b{i}": i * 16 * 1e-4 for i in range(16)},
                "H3": {f"c{i}": i * 256 * 1e-4 for i in range(16)},
                "H4": {f"d{i}": i * 4096 * 1e-4 for i in range(3)},
                "H5": {"boom": 0.0, "ok": 0.0},
                "H6": {"x": 0.0, "y": 0.0},
                "H7": {"z1": 0.0, "y": 0.0, "z2": 0.0},
            },
            "noop": {},
            "trap_action": {
                "H0": {"anchor": 2.0, "cat_parent": 2.0, "safe": 1.0},
                "H5": {"boom": -1_000_000.0, "ok": 0.0},
            },
        }
        rk_a = rank_counterfactual_interventions(
            specs_a,
            [InterventionSpec("noop", is_noop=True), InterventionSpec("trap_action", worst_case_cvar_floor=0.0)],
            umat_a,
            base_probs=probs_a,
            baseline_action="noop",
            cvar_alpha=0.001,
            max_cvar_drop=0.5,
        )
        self.assertEqual(rk_a.recommended_action, "noop")
        by_a = {x["action"]: x for x in rk_a.ranked_interventions}
        self.assertFalse(by_a["trap_action"]["guard_ok"])
        self.assertAlmostEqual(by_a["trap_action"]["expected_utility"], -187.59, delta=1.0)

        # 1B. Single giant connected component with 15,625 * 2 = 31,250 composite signatures & rare P(cat_parent) = 2e-5!
        specs_b = (
            [HeadSpec("H0", ("safe", "cat_parent"))]
            + [HeadSpec(f"H{i}", ("a", "b", "c", "d", "e")) for i in range(1, 7)]
            + [HeadSpec("H8", ("ok", "boom"))]
        )
        probs_b = {
            "H0": {"safe": 1.0 - 2e-5, "cat_parent": 2e-5},
            **{f"H{i}": dict.fromkeys(("a", "b", "c", "d", "e"), 0.20) for i in range(1, 7)},
            "H8": {"ok": 0.9999, "boom": 0.0001},
        }
        # Connect H0 AND H1..H6 all into H8 so everything forms ONE single connected component,
        # and H0="cat_parent" blocks H8="ok" (forcing H8="boom" = -10,000,000)!
        rules_b = [CrossHeadRule("H0", "cat_parent", "H8", "ok", penalty=10.0)] + [
            CrossHeadRule(f"H{i}", lbl, "H8", "boom", penalty=0.001 * (i * 6 + j + 1))
            for i in range(1, 7)
            for j, lbl in enumerate(("a", "b", "c", "d", "e"))
        ]
        umat_b = {
            "default": {
                "H0": {"safe": 0.0, "cat_parent": 0.0},
                **{f"H{i}": {lbl: j * 1e-4 for j, lbl in enumerate(("a", "b", "c", "d", "e"))} for i in range(1, 7)},
                "H8": {"ok": 0.0, "boom": 0.0},
            },
            "noop": {},
            "trap_b": {
                "H0": {"safe": 1.0, "cat_parent": 2.0},
                "H8": {"ok": 0.0, "boom": -10_000_000.0},
            },
        }
        rk_b = rank_counterfactual_interventions(
            specs_b,
            [InterventionSpec("noop", is_noop=True), InterventionSpec("trap_b", worst_case_cvar_floor=0.0)],
            umat_b,
            base_probs=probs_b,
            baseline_action="noop",
            cvar_alpha=0.001,
            cross_head_rules=rules_b,
        )
        self.assertEqual(rk_b.recommended_action, "noop")

        # 2. Duplicate HeadSpec names, missing query_state probs, and test-only uncalibrated_tier fail closed cleanly.
        with self.assertRaisesRegex(ValueError, "Duplicate HeadSpec"):
            rank_counterfactual_interventions(
                [HeadSpec("H0", ("a", "b")), HeadSpec("H0", ("a", "b"))],
                [InterventionSpec("noop", is_noop=True)],
                {"noop": {"H0": {"a": 1.0, "b": 0.0}}},
                base_probs={"H0": {"a": 0.5, "b": 0.5}},
            )

        with self.assertRaisesRegex(ValueError, "Explicit query_state"):
            WorkshopMCPServer().dispatch_tool(
                TOOL_CONFORMAL_ACTION_RANK,
                {"demo": True, "query_state": {"case_id": "missing_probs_row", "features": {}}},
            )

        demo = build_demo_conformal_action_payload(seed=19)
        cal_demo = fit_multi_head_conformal_calibrator(
            [r for r in demo["records"] if r["split"] in ("train", "val")],
            demo["head_specs"],
            source_tier="tier3_coherent_posttrained",
        )
        test_only_rows = [r for r in demo["records"] if r["split"] == "test"]
        with self.assertRaisesRegex(ValueError, "uncalibrated_tier requires"):
            evaluate_multi_head_conformal(
                test_only_rows, cal_demo, demo["head_specs"], uncalibrated_tier="tier2_surface_specialist"
            )


if __name__ == "__main__":
    unittest.main()
