"""Regression tests for Workshop v2.8 multi-head coupled diagnostics, observation pricing, and multi_head_mlp C11/C99 kernels."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import specialist_workshop
import workshop
from workshop.mcp_server import ALL_MCP_TOOL_NAMES, MCP_TOOLS_SPEC, TOOL_MULTI_HEAD_XRAY, WorkshopMCPServer
from workshop.multi_head_diagnostics import (
    CrossHeadRule,
    HeadSpec,
    StatePreMaskRule,
    build_demo_multi_head_payload,
    evaluate_multi_head_bakeoff,
    export_multi_head_posttrain_bundle,
    fit_multi_head_posttrain_calibrator,
    price_observation_bundles,
    project_coherent_multi_head,
)
from workshop.native_kernel_foundry import (
    audit_ffi_bounds_safety,
    benchmark_native_kernel,
    build_demo_multi_head_mlp_spec,
    compile_native_kernel,
    export_spec_to_safetensors,
    load_compiled_kernel_runner,
    load_kernel_spec,
    reference_forward_batch,
    verify_native_parity,
)
from workshop.posttrain_foundry import (
    diagnose_posttrain_bottleneck,
    mine_counterfactual_curriculum,
    solve_zero_forgetting_replay_mix,
)
from workshop.problem_generalizer import generalize_problem

REPO_ROOT = Path(__file__).resolve().parent.parent


class GroupKeyDogfoodFixTests(unittest.TestCase):
    def test_generalize_detects_game_and_match_group_keys_without_manual_hint(self):
        rows = [
            {
                "case_id": f"g{g}_p{p}",
                "game_id": f"gm_{g:02d}",
                "split": "train" if g < 22 else ("val" if g < 28 else "test"),
                "y": int((g + p) % 2 == 0),
                "baseline_prob": 0.35,
                "candidate_prob": 0.72 if (g + p) % 2 == 0 else 0.18,
            }
            for g in range(34)
            for p in range(3)
        ]
        rep = generalize_problem({"sample_records": rows, "mistake_costs": {"fp_cost": 1.0, "fn_cost": 3.5}})
        self.assertEqual(rep.group_leakage.group_field, "game_id")
        self.assertEqual(rep.group_leakage.unique_groups, 34)
        self.assertFalse(rep.group_leakage.active_split_leakage)
        self.assertAlmostEqual(rep.bayes_operating_threshold, 1.0 / 4.5, places=4)


class MultiHeadDiagnosticsTests(unittest.TestCase):
    def test_coherent_projection_premask_and_cross_head_damping(self):
        specs = [
            HeadSpec("mode_family", ("direct", "staged", "buffered")),
            HeadSpec("surge_alert", ("surge_active", "standard_load", "idle_drop"), ("surge_active",), 1.0, 3.5),
            HeadSpec("route_corridor", ("north_fast", "central_mesh", "deep_express")),
        ]
        premasks = [StatePreMaskRule("route_corridor", "deep_express", "headroom_span", "<=", 5.0, "SPAN_CEILING")]
        cross = [CrossHeadRule("surge_alert", "idle_drop", "mode_family", "buffered", "IDLE_BUFFER_CONFLICT", 12.0)]

        raw = {
            "mode_family": {"direct": 0.20, "staged": 0.25, "buffered": 0.55},
            "surge_alert": {"surge_active": 0.08, "standard_load": 0.12, "idle_drop": 0.80},
            "route_corridor": {"north_fast": 0.25, "central_mesh": 0.25, "deep_express": 0.50},
        }
        proj, pm_codes, cr_codes = project_coherent_multi_head(
            raw,
            specs,
            state_features={"headroom_span": 3.5},
            state_premasks=premasks,
            cross_head_rules=cross,
        )
        # Buffered was weaker (0.55) than idle_drop (0.80), so buffered yields Top-1 while idle_drop stays ~0.80
        # without oscillating or inflating surge_active across BOTH odd and even damping_steps!
        for steps in (1, 2, 3, 4, 6):
            proj_s, pm_s, cr_s = project_coherent_multi_head(
                raw,
                specs,
                state_features={"headroom_span": 3.5},
                state_premasks=premasks,
                cross_head_rules=cross,
                damping_steps=steps,
            )
            self.assertIn("SPAN_CEILING", pm_s)
            self.assertIn("IDLE_BUFFER_CONFLICT", cr_s)
            self.assertLess(proj_s["route_corridor"]["deep_express"], 1e-4)
            self.assertNotEqual(max(proj_s["mode_family"], key=proj_s["mode_family"].get), "buffered")
            self.assertEqual(max(proj_s["surge_alert"], key=proj_s["surge_alert"].get), "idle_drop")
            self.assertGreaterEqual(proj_s["surge_alert"]["idle_drop"], 0.78)
            self.assertLess(proj_s["surge_alert"]["surge_active"], 0.2222)
            for s in specs:
                self.assertAlmostEqual(sum(proj_s[s.name].values()), 1.0, places=9)

        # Unrecognized CrossHeadRule label does not raise KeyError.
        unknown_cross = [CrossHeadRule("surge_alert", "nonexistent_lbl", "mode_family", "buffered", "NOOP", 10.0)]
        proj_noop, _, cr_noop = project_coherent_multi_head(raw, specs, cross_head_rules=unknown_cross)
        self.assertEqual(cr_noop, ())
        self.assertEqual(max(proj_noop["mode_family"], key=proj_noop["mode_family"].get), "buffered")

    def test_bakeoff_rejects_group_leakage_and_over_zealous_guards(self):
        payload = build_demo_multi_head_payload()
        leaked = [dict(r) for r in payload["records"]]
        leaked[-1] = {**leaked[-1], "group_id": leaked[0]["group_id"], "split": "test"}
        with self.assertRaisesRegex(ValueError, "Group split leakage"):
            evaluate_multi_head_bakeoff(leaked, payload["head_specs"])

        # An over-zealous premask vetoing true observed labels > 2% blocks promotion.
        bad_premask = [StatePreMaskRule("mode_family", "direct", "headroom_span", ">=", 1.0, "BAD_VETO")]
        blocked = evaluate_multi_head_bakeoff(
            payload["records"],
            payload["head_specs"],
            state_premasks=bad_premask,
            cross_head_rules=payload["cross_head_rules"],
            bootstrap_rounds=200,
        )
        self.assertFalse(blocked.guard_false_veto_ok)
        self.assertEqual(blocked.verdict, "BLOCK_OVER_ZEALOUS_MULTI_HEAD_GUARD")

    def test_disguise_posttrain_calibrator_observation_pricing_and_foundry_export(self):
        payload = build_demo_multi_head_payload()
        records = payload["records"]
        specs = payload["head_specs"]

        open_rows = [r for r in records if r["split"] in ("train", "val")]
        with self.assertRaisesRegex(ValueError, "Holdout/test rows"):
            fit_multi_head_posttrain_calibrator(
                records, specs, source_tier="tier2_surface_specialist", feature_names=["surface_load", "late_relief_tell"]
            )

        cal = fit_multi_head_posttrain_calibrator(
            open_rows,
            specs,
            source_tier="tier2_surface_specialist",
            feature_names=["headroom_span", "surface_load", "late_relief_tell", "motion_cue"],
        )
        self.assertGreater(cal.mined_hard_negatives, 0)

        enriched = []
        for r in records:
            cal_pred = cal.predict_one(
                r["tiers"]["tier2_surface_specialist"],
                r["features"],
                specs,
                state_premasks=payload["state_premasks"],
                cross_head_rules=payload["cross_head_rules"],
            )
            enriched.append({**r, "tiers": {**r["tiers"], "tier3_fitted_calibrator": cal_pred}})

        rep = evaluate_multi_head_bakeoff(
            enriched,
            specs,
            state_premasks=payload["state_premasks"],
            cross_head_rules=payload["cross_head_rules"],
            bootstrap_rounds=300,
        )
        self.assertTrue(rep.zero_group_leakage)
        self.assertTrue(rep.guard_false_veto_ok)
        t2_brier = rep.tier_summaries["tier2_surface_specialist"]["macro_brier"]
        t3_brier = rep.tier_summaries["tier3_fitted_calibrator"]["macro_brier"]
        self.assertLess(t3_brier, t2_brier)
        self.assertEqual(rep.tier_summaries["tier3_fitted_calibrator"]["cross_head_contradiction_rate"], 0.0)

        obs_rep = price_observation_bundles(
            records,
            specs,
            ordered_stages=payload["ordered_stages"],
            bootstrap_rounds=300,
        )
        self.assertEqual(len(obs_rep.incremental_pricing), 2)
        self.assertGreater(obs_rep.total_brier_gain_ci95[0], 0.15)

        bundle = export_multi_head_posttrain_bundle(
            enriched,
            specs,
            candidate_tiers=("tier1_lookup", "tier2_surface_specialist", "tier3_fitted_calibrator"),
            selected_tier="tier3_fitted_calibrator",
            baseline_tier="tier1_lookup",
            before_tier="tier2_surface_specialist",
        )
        self.assertTrue(bundle["counterfactual_repairs"])
        diag = diagnose_posttrain_bottleneck(
            bundle["rollout_records"], k_values=(1, 2, 3), solve_threshold=0.35, hard_slice="disguised_look"
        )
        self.assertIn(diag.regime, ("FRONTIER_READY", "SLICE_BLINDSPOT", "SELECTION_GAP"))
        curr = mine_counterfactual_curriculum(
            [r for r in bundle["rollout_records"] if r["split"] == "train"],
            hard_slices=("disguised_look",),
            solve_threshold=0.35,
        )
        self.assertGreater(len(curr.sft_anchors), 0)
        mix = solve_zero_forgetting_replay_mix(
            bundle["before_probe"], bundle["after_probe"], solve_threshold=0.45
        )
        self.assertGreaterEqual(mix.empirical_retention, 0.95)


class MultiHeadNativeKernelTests(unittest.TestCase):
    def test_multi_head_mlp_c11_and_c99_parity_premask_and_latency(self):
        spec = build_demo_multi_head_mlp_spec(
            prefix="mh_presnap_test",
            in_dim=20,
            hidden_dims=(32, 32),
            head_dims=(4, 4, 6, 4, 5),
            head_temperatures=(1.12, 0.85, 1.18, 0.94, 1.05),
            pre_mask_input=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            st_path = export_spec_to_safetensors(spec, root / "mh.safetensors")
            loaded = load_kernel_spec(st_path)

            for backend in ("auto", "portable_c99"):
                comp = compile_native_kernel(loaded, root / f"build_{backend}", backend=backend)
                parity = verify_native_parity(loaded, comp, atol=1e-12)
                self.assertTrue(parity.passed, parity.violations)
                self.assertLessEqual(parity.max_abs_diff, 1e-12)
                ffi = audit_ffi_bounds_safety(loaded, comp)
                self.assertTrue(ffi.passed, ffi.violations)
                self.assertEqual(ffi.checks_passed, 20)

                # Verify partitioned probabilities sum to 1.0 per head and pre-mask zeroes vetoed option.
                features = [0.15 * ((i % 7) - 3) for i in range(20)]
                mask = [0.0] * 23
                # Veto index 11 (4th option of head 3) and index 21 (4th option of head 5).
                mask[11] = -40.0
                mask[21] = -40.0
                vec = features + mask
                with load_compiled_kernel_runner(comp, loaded) as runner:
                    nat_row = runner.forward_batch(vec, 1)[0]
                ref_row = reference_forward_batch(loaded, vec, batch_size=1)[0]
                for a, b in zip(nat_row, ref_row):
                    self.assertAlmostEqual(a, b, places=13)
                off = 0
                for hd in (4, 4, 6, 4, 5):
                    self.assertAlmostEqual(math.fsum(nat_row[off : off + hd]), 1.0, places=12)
                    off += hd
                self.assertLess(nat_row[11], 1e-12)
                self.assertLess(nat_row[21], 1e-12)

            auto_comp = compile_native_kernel(loaded, root / "bench_auto", backend="auto")
            bench = benchmark_native_kernel(loaded, auto_comp, batch_size=1, iterations=60, warmup=10)
            self.assertLess(bench.native_p50_us, 200.0)


class PublicExportsAndCLITests(unittest.TestCase):
    def test_exports_cli_and_mcp_roundtrip(self):
        self.assertIn(TOOL_MULTI_HEAD_XRAY, ALL_MCP_TOOL_NAMES)
        self.assertEqual(tuple(s["name"] for s in MCP_TOOLS_SPEC), ALL_MCP_TOOL_NAMES)
        for sym in (
            "HeadSpec",
            "CrossHeadRule",
            "StatePreMaskRule",
            "evaluate_multi_head_bakeoff",
            "price_observation_bundles",
            "fit_multi_head_posttrain_calibrator",
            "export_multi_head_posttrain_bundle",
            "TOOL_MULTI_HEAD_XRAY",
        ):
            self.assertIs(getattr(specialist_workshop, sym), getattr(workshop, sym))

        server = WorkshopMCPServer()
        mcp_out = server.dispatch_tool(TOOL_MULTI_HEAD_XRAY, {"demo": True})
        proc = subprocess.run(
            [sys.executable, "-B", "-S", "-m", "workshop", "advise", "multi-head-xray", "--demo"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(json.loads(proc.stdout), mcp_out)

    def test_small_vault_without_test_split_degrades_to_exploratory_never_promotes(self):
        demo = workshop.build_demo_multi_head_payload()
        train_only_records = [
            {**r, "split": "train"}
            for r in demo["records"]
            if r["split"] == "train"
        ]
        rep_train = workshop.evaluate_multi_head_bakeoff(
            train_only_records,
            demo["head_specs"],
            state_premasks=demo["state_premasks"],
            cross_head_rules=demo["cross_head_rules"],
        )
        self.assertEqual(rep_train.verdict, "EXPLORATORY_NO_HOLDOUT_SPLIT")
        self.assertEqual(rep_train.recommended_tier, "tier1_lookup")
        self.assertEqual(rep_train.eval_records, len(train_only_records))

        train_val_records = [
            r for r in demo["records"] if r["split"] in ("train", "val")
        ]
        rep_val = workshop.evaluate_multi_head_bakeoff(
            train_val_records,
            demo["head_specs"],
            state_premasks=demo["state_premasks"],
            cross_head_rules=demo["cross_head_rules"],
        )
        self.assertIn(rep_val.verdict, ("EXPLORATORY_VAL_SPLIT_ONLY", "KEEP_EMPIRICAL_LOOKUP_BASELINE"))

        # Leakage across train and val is still strictly rejected in BOTH bakeoff and observation pricing.
        leaking = [dict(r) for r in train_val_records]
        leaking[0] = {**leaking[0], "group_id": "leaked_g", "split": "train"}
        leaking[-1] = {**leaking[-1], "group_id": "leaked_g", "split": "val"}
        with self.assertRaisesRegex(ValueError, "Group split leakage"):
            workshop.evaluate_multi_head_bakeoff(leaking, demo["head_specs"])
        with self.assertRaisesRegex(ValueError, "Group split leakage"):
            workshop.price_observation_bundles(
                leaking, demo["head_specs"], ordered_stages=demo["ordered_stages"]
            )

        # Null group_id and typo splits are strictly rejected instead of silently stringifying to 'None' or 'train'.
        null_group = [{**demo["records"][0], "group_id": None}]
        with self.assertRaisesRegex(ValueError, "group_id"):
            workshop.evaluate_multi_head_bakeoff(null_group, demo["head_specs"])
        bad_split = [{**demo["records"][0], "split": "holdout_typo"}]
        with self.assertRaisesRegex(ValueError, "unrecognized split"):
            workshop.fit_multi_head_posttrain_calibrator(
                bad_split,
                demo["head_specs"],
                feature_names=("headroom_span",),
                source_tier="tier2_surface_specialist",
            )

        # MCP tool handles nullable optional keys and stage_labels cleanly.
        server = WorkshopMCPServer()
        res_nulls = server.dispatch_tool(
            TOOL_MULTI_HEAD_XRAY,
            {
                "records": demo["records"],
                "head_specs": demo["head_specs"],
                "ordered_stages": demo["ordered_stages"],
                "stage_labels": {
                    "stage0_base": "Base",
                    "stage1_plus_surface": "+Surface",
                    "stage2_plus_relief_and_motion": "+Motion",
                },
                "bootstrap_rounds": None,
                "seed": None,
                "baseline_tier": None,
                "state_premasks": None,
                "cross_head_rules": None,
            },
        )
        self.assertEqual(
            res_nulls["observation_pricing"]["incremental_pricing"][0]["added_bundle"],
            "+Surface",
        )


if __name__ == "__main__":
    unittest.main()
