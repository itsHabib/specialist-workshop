"""Exercise the verifier audits with the standard library, including real stdio calls."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from workshop.abstain_taxonomy import (
    CAPABILITY_OR_MENU_GAP, TRUE_INFEASIBLE, UNSAFE_FAIL, UNVERIFIED_SUBSTAGE_BLOCK,
    VALID_STAGE_HANDOFF, VERIFIED_PASS, VERIFIER_FALSE_STOP,
    audit_abstain_taxonomy, build_demo_abstain_records,
)
from workshop.mcp_server import (
    ALL_MCP_TOOL_NAMES, MCP_TOOLS_SPEC, TOOL_ABSTAIN_AUDIT, TOOL_MENU_VS_FREE,
    TOOL_PLANTED_FAULTS, WorkshopMCPServer,
)
from workshop.menu_vs_free import build_demo_menu_vs_free_records, compare_menu_vs_free, split_paired_records
from workshop.planted_fault_gate import (
    build_demo_planted_fault_records, clopper_pearson_interval, clopper_pearson_lower_bound,
    evaluate_planted_fault_gate, min_trials_for_recall_bound,
)


def fault(n, k, name="route", mode="real_path"):
    return {"family": name, "planted": n, "caught": k, "measurement_mode": mode}


class RecallTests(unittest.TestCase):
    def test_confidence_intervals_and_endpoints(self):
        lower = clopper_pearson_lower_bound
        self.assertAlmostEqual(lower(9, 9), 0.7168711644368864, places=13)
        self.assertLess(lower(58, 58), 0.95)
        self.assertGreater(lower(59, 59), 0.95)
        self.assertLess(lower(76, 77), 0.95)
        self.assertLess(lower(91, 92), 0.95)
        self.assertGreater(lower(92, 93), 0.95)
        self.assertEqual(lower(0, 10), 0)
        self.assertEqual(clopper_pearson_interval(9, 9, one_sided=True), (lower(9, 9), 1))
        lo, hi = clopper_pearson_interval(9, 10)
        self.assertAlmostEqual(lo, 0.5549838829718046, places=12)
        self.assertAlmostEqual(hi, 0.9974714214555382, places=12)
        self.assertAlmostEqual(clopper_pearson_interval(0, 7)[1], 1 - 0.025**(1/7))
        self.assertEqual(clopper_pearson_interval(7, 7)[1], 1)

    def test_large_trials(self):
        for k, expected in (
            (1, 0.0000005129328123254256), (50000, 0.4973942822602835),
            (95000, 0.9488516780529904), (99999, 0.9999525622428261),
        ):
            with self.subTest(k=k):
                self.assertAlmostEqual(clopper_pearson_lower_bound(k, 100000), expected, delta=1e-10)

    def test_small_samples_match_direct_binomial_polynomial(self):
        for n in (3, 5, 11, 24):
            for k in range(1, n + 1):
                for alpha in (0.01, 0.1, 0.9):
                    p = clopper_pearson_lower_bound(k, n, alpha)
                    tail = sum(math.comb(n, j) * p**j * (1 - p)**(n - j) for j in range(k, n + 1))
                    self.assertAlmostEqual(tail, alpha, delta=1e-11)

    def test_integer_solver_minima_include_exact_ties(self):
        for misses, expected in enumerate((59, 93, 124, 153, 181, 208)):
            n = min_trials_for_recall_bound(allowed_misses=misses)
            self.assertEqual(n, expected)
            # Exact comparison using p=19/20, alpha=1/20, independent of log tails.
            for size in (n - 1, n):
                numerator = sum(math.comb(size, j) * 19**(size-j) for j in range(misses + 1))
                self.assertEqual(numerator <= 20**(size-1), size == n)
        for misses in (0, 1, 2, 17, 200):
            self.assertEqual(min_trials_for_recall_bound(0.5, 0.5, misses), 2 * misses + 1)
        self.assertEqual(min_trials_for_recall_bound(0.9, 0.81), 2)

    def test_invalid_counts_and_parameters(self):
        for k, n in ((-1, 10), (4, 3), (0, 0), (True, 1), (1, 1.5)):
            with self.assertRaises(ValueError):
                clopper_pearson_interval(k, n)
        for value in (0, 1, True, -1, 2, None, "0.5", math.inf, math.nan):
            with self.assertRaises(ValueError):
                min_trials_for_recall_bound(target_recall=value)
            with self.assertRaises(ValueError):
                clopper_pearson_lower_bound(1, 2, value)
        for value in (-1, False, 0.1):
            with self.assertRaises(ValueError):
                min_trials_for_recall_bound(allowed_misses=value)
        with self.assertRaises(ValueError):
            clopper_pearson_interval(9, 9, one_sided="false")

    def test_independent_families_and_misses(self):
        report = evaluate_planted_fault_gate([fault(True, True)] * 9 + [fault(500, 500, "weight")])
        self.assertEqual(report.verdict, "INSUFFICIENT_SAMPLE")
        self.assertEqual(report.families["route"]["additional_trials_needed"], 50)
        self.assertEqual(report.families["weight"]["additional_trials_needed"], 0)
        self.assertEqual(report.families["route"]["point_recall"], 1)
        report = evaluate_planted_fault_gate([fault(77, 76)])
        self.assertEqual(report.families["route"]["additional_trials_needed"], 16)
        self.assertEqual(evaluate_planted_fault_gate([fault(93, 92)]).verdict, "PASS_GATE")
        self.assertEqual(evaluate_planted_fault_gate([fault(100, 90)]).verdict, "RECALL_BELOW_TARGET")
        self.assertIsNone(report.false_stop_rate)

    def test_quarantine_never_inflates_recall_or_controls(self):
        rows = [fault(9, 9), fault(100, 100, mode="stand_in"),
                {"family": "unknown", "measurement_mode": "unmeasured"},
                fault(1000, 1000, "proxy", "stand_in")]
        result = evaluate_planted_fault_gate(rows)
        self.assertEqual(result.verdict, "UNMEASURED_BLINDSPOT")
        self.assertEqual(result.quarantined_families, ["proxy", "route", "unknown"])
        self.assertEqual(result.families["route"]["planted"], 9)
        self.assertIsNone(result.families["unknown"]["point_recall"])
        self.assertIsNone(result.families["proxy"]["lower_bound"])
        self.assertEqual(result.clean_controls, 0)
        self.assertEqual(result, evaluate_planted_fault_gate(rows[::-1]))

    def test_zero_trial_batches_are_not_clean_controls(self):
        result = evaluate_planted_fault_gate([
            fault(59, 59), fault(0, 0, "unobserved"), fault(False, False, "control"),
        ])
        self.assertEqual(result.verdict, "UNMEASURED_BLINDSPOT")
        self.assertEqual(result.quarantined_families, ["unobserved"])
        self.assertIsNone(result.families["unobserved"]["lower_bound"])
        self.assertEqual(result.clean_controls, 1)
        self.assertEqual(result.false_stop_rate, 0)

    def test_false_stops_and_tie_breaking(self):
        demo = evaluate_planted_fault_gate(build_demo_planted_fault_records())
        self.assertEqual(demo.dominant_false_stop_rule, "weight_rounding")
        self.assertEqual(demo.dominant_false_stop_share, 0.8)
        self.assertEqual((demo.false_stop_rate, demo.projected_false_stop_rate), (0.05, 0.01))
        rows = [fault(59, 59), {"planted": False, "false_stop": True},
                {"planted": False, "stop_rule": "zone"}, {"planted": False, "stop_rule": "area"},
                {"planted": False, "caught": False}]
        result = evaluate_planted_fault_gate(rows)
        self.assertEqual(result.verdict, "FALSE_STOP_BREACH")
        self.assertEqual(result.dominant_false_stop_rule, "area")
        self.assertEqual(result.dominant_false_stop_share, 1/3)
        self.assertEqual(result.projected_false_stop_rate, 0.5)
        self.assertEqual(evaluate_planted_fault_gate(rows, max_false_stop_rate=0.75).verdict, "PASS_GATE")
        self.assertEqual(result, evaluate_planted_fault_gate(rows[::-1]))
        self.assertNotEqual(evaluate_planted_fault_gate(rows[1:]).verdict, "PASS_GATE")

    def test_bad_observations_cannot_pass(self):
        for rows in ([], [None], [fault(2, 3)], [fault(2, True)], [fault(-1, 1)], [fault(1, 1, " ")],
                     [{"family": "route", "planted": 59, "caught": 59}],
                     [fault(True, "yes")], [fault(1, 1, mode="other")],
                     [{"planted": False, "caught": False, "stop_rule": "weight"}],
                     [{**fault(1, 1), "case_id": "x"}] * 2):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate_planted_fault_gate(rows)


def item(op, i=1, **fields):
    return {"operation_id": op, "item_id": i, **fields}


class AbstainTests(unittest.TestCase):
    def test_six_exclusive_buckets_and_order_independence(self):
        rows = build_demo_abstain_records()
        result = audit_abstain_taxonomy(rows)
        for level, n in ((result.item_level, 8), (result.operation_level, 7)):
            self.assertEqual(set(level["buckets"]), {
                VERIFIED_PASS, VALID_STAGE_HANDOFF, UNVERIFIED_SUBSTAGE_BLOCK,
                CAPABILITY_OR_MENU_GAP, TRUE_INFEASIBLE, UNSAFE_FAIL,
            })
            self.assertEqual(sum(level["buckets"].values()), n)
            self.assertEqual(level["total"], n)
        self.assertEqual(result.top_unlock_lever, UNVERIFIED_SUBSTAGE_BLOCK)
        self.assertEqual(result, audit_abstain_taxonomy(rows[::-1]))

    def test_handoffs_need_downstream_verification_to_close(self):
        result = audit_abstain_taxonomy([
            item(1, verified_pass=True),
            item(1, 2, handed_off=True, handoff_to="later", oracle_feasible=False),
            item(2, handed_off=True, handoff_to="later", downstream_verified_pass=True),
        ])
        self.assertEqual(result.item_level["stage_success_rate"], 1)
        self.assertEqual(result.item_level["verified_pass_rate"], 1/3)
        self.assertEqual(result.item_level["buckets"][VALID_STAGE_HANDOFF], 2)
        self.assertEqual(result.operation_level["current_e2e_pass_rate"], 0.5)
        self.assertEqual(result.operation_level["projected_e2e_pass_rate"], 0.5)
        self.assertEqual(result.operations["1"]["bucket"], VALID_STAGE_HANDOFF)
        self.assertIsNone(result.top_unlock_lever)

    def test_projection_requires_every_blocker_to_clear(self):
        rows = [
            item(0, verified=True, within_spec=True),
            item(1, handed_off=True, downstream_stage="sorting"),
            item(2, plan_produced=True, substage_verified=False), item(2, 2, unverified_substage=True),
            item(3, verifier_false_stop=True),
            item(4, verifier_false_stop=True, unverified_substage=True),
            item(5, hard_violation=True), item(5, 2, unverified_substage=True),
            item(6, oracle_feasible=True, menu_has_valid_candidate=False), item(6, 2, verifier_false_stop=True),
            item(7, oracle_feasible=False),
        ]
        result = audit_abstain_taxonomy(rows)
        self.assertEqual(result.operation_level["current_e2e_pass_rate"], 1/8)
        self.assertEqual(result.operation_level["projected_e2e_pass_rate"], 4/8)
        self.assertEqual(result.operation_level["projected_additional_passes"], 3)
        self.assertEqual(result.item_level["blocker_counts"][UNVERIFIED_SUBSTAGE_BLOCK], 4)
        self.assertEqual(result.operation_level["blocker_counts"][UNVERIFIED_SUBSTAGE_BLOCK], 3)
        self.assertEqual(result.operation_level["blocker_counts"][VERIFIER_FALSE_STOP], 3)
        self.assertEqual(result.operations["5"]["bucket"], UNSAFE_FAIL)
        self.assertEqual(set(result.operations["4"]["blockers"]), {UNVERIFIED_SUBSTAGE_BLOCK, VERIFIER_FALSE_STOP})
        for lever in result.ranked_unlocks:
            self.assertEqual(lever["projected_e2e_pass_rate"], 1/8 if lever["lever"] == CAPABILITY_OR_MENU_GAP else 2/8)

    def test_unsafe_precedence_and_unchecked_plans(self):
        result = audit_abstain_taxonomy([
            item(0, verified_pass=True, unsafe=True), item(1, verified=False, within_spec=True),
            item(2, plan_produced=True), item(3, verified_pass=True, substage_verified=False),
        ])
        self.assertEqual(result.item_level["buckets"][UNSAFE_FAIL], 1)
        self.assertEqual(result.item_level["buckets"][UNVERIFIED_SUBSTAGE_BLOCK], 3)
        self.assertEqual(result.operation_level["current_e2e_pass_rate"], 0)

    def test_authoritative_failure_beats_handoff_and_missing_checks(self):
        for extra in ({"substage_verified": False}, {"handoff_to": "later", "downstream_verified_pass": True},
                      {"oracle_feasible": True, "menu_has_valid_candidate": False}):
            row = item(0, verified=True, within_spec=False, **extra)
            for failure in (row, item(0, verifier_ok=False, **extra)):
                result = audit_abstain_taxonomy([failure])
                self.assertEqual(result.operations["0"]["bucket"], UNSAFE_FAIL)
                self.assertEqual(result.operation_level["projected_e2e_pass_rate"], 0)
                self.assertIsNone(result.top_unlock_lever)
            with self.assertRaises(ValueError):
                audit_abstain_taxonomy([{**row, "verified_pass": True}])
        result = audit_abstain_taxonomy([
            item(1, verified=True, within_spec=True, verifier_ok=False, verifier_false_stop=True),
        ])
        self.assertEqual(result.top_unlock_lever, VERIFIER_FALSE_STOP)
        self.assertEqual(result.operation_level["current_e2e_pass_rate"], 0)

    def test_one_item_can_have_two_outstanding_obligations(self):
        result = audit_abstain_taxonomy([
            item(0, oracle_feasible=True, menu_has_valid_candidate=False, unverified_substage=True),
        ])
        self.assertEqual(result.operations["0"]["bucket"], CAPABILITY_OR_MENU_GAP)
        self.assertEqual(set(result.operations["0"]["blockers"]), {CAPABILITY_OR_MENU_GAP, UNVERIFIED_SUBSTAGE_BLOCK})
        self.assertIsNone(result.top_unlock_lever)
        self.assertEqual(result.operation_level["projected_additional_passes"], 0)

    def test_reject_unattributed_ambiguous_or_duplicate_items(self):
        for rows in (
            [], [{}], [item(1)], [item(1, handed_off=True)], [item(1, stage="a", handoff_to="a")],
            [item(1, verified_pass="false")], [item(1, verified_pass=True, within_spec=False)],
            [item(1, verified_pass=True, verifier_false_stop=True)],
            [item(1, oracle_feasible=False, verified_pass=True)], [item(1, plan_produced=False)],
            [item(1, verified_pass=True), item("1", " 1 ", verified_pass=True)],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit_abstain_taxonomy(rows)


def pair(decision="d", group="g", **options):
    return {"decision_id": decision, "group_id": group, **options}


class MenuTests(unittest.TestCase):
    def setUp(self):
        self.menu, self.free = split_paired_records(build_demo_menu_vs_free_records())

    def test_permutation_pairing_and_conservation(self):
        report = compare_menu_vs_free(self.menu, self.free[::-1])
        self.assertEqual(report, compare_menu_vs_free(self.menu[::-1], self.free))
        self.assertEqual((report.decision_count, report.group_count), (5, 3))
        self.assertEqual(sum(report.outcome_counts.values()), 5)
        for name in ("unreadable_format", "illegal_off_menu", "on_menu_suboptimal",
                     "novel_valid_off_menu_win", "on_menu_best"):
            self.assertEqual(getattr(report, name + "_rate"), 0.2)
        self.assertEqual(report.menu_pass_rate, 1)
        self.assertEqual(report.free_pass_rate, 0.4)
        self.assertEqual((report.menu_only_passes, report.free_only_passes), (3, 0))
        self.assertEqual(report.recommendation, "EXPAND_MENU_GENERATOR")

    def test_ranker_and_parser_recommendations_and_raw_text(self):
        menu = pair(candidates=[{"id": "x", "loss": 0.25}, {"id": "y", "loss": 0.4}], selected_index=0)
        report = compare_menu_vs_free([menu], [pair(text='{"proposal_id":"y"}')])
        self.assertEqual(report.recommendation, "USE_MENU_RANKER")
        self.assertEqual(report.on_menu_suboptimal_rate, 1)
        self.assertAlmostEqual(report.paired_decisions[0]["on_menu_regret"], 0.15)
        self.assertEqual(report.free_pass_rate, 1)
        for text in ("not JSON", "{}", '{"proposal_id":true}', "[]", '{"proposal_id":"y","proposal_id":"x"}',
                     '{"proposal_id":"x","score":NaN}', '{"proposal_id":"x","score":1e999}'):
            report = compare_menu_vs_free([menu], [pair(text=text)])
            self.assertEqual(report.recommendation, "FIX_PARSER_CONTRACT")
            self.assertEqual(report.unreadable_format_rate, 1)
            self.assertEqual(report.free_pass_rate, 0)

    def test_nonworse_on_menu_is_not_a_novel_win(self):
        menu = pair(candidates=[{"id": 1, "verifier_ok": False}, {"id": 2, "verifier_ok": True}], selected_id=1)
        result = compare_menu_vs_free([menu], [pair(proposal_id="2")])
        self.assertEqual(result.free_only_passes, 1)
        self.assertEqual(result.novel_valid_off_menu_win_rate, 0)
        self.assertEqual(result.menu_oracle_pass_rate, 1)
        self.assertEqual(result.recommendation, "USE_MENU_RANKER")
        self.assertIn("Keep it as the baseline", result.reason)
        tied = pair(candidate_ids=["a", "b"], candidate_losses=[0.6, 0.6], selected_id="a")
        report = compare_menu_vs_free([tied], [pair(proposal_id="b")])
        self.assertEqual((report.on_menu_best_rate, report.free_pass_rate), (1, 0))
        self.assertEqual(compare_menu_vs_free([tied], [pair(proposal_id="b")], solve_threshold=0.6).free_pass_rate, 1)

    def test_group_and_decision_form_the_key(self):
        first = pair(candidate_ids=["a"], candidate_losses=[0], selected_id="a")
        second = {**first, "group_id": "h", "candidate_losses": [1]}
        result = compare_menu_vs_free([first, second], [pair(group="h", proposal_id="a"), pair(proposal_id="a")])
        self.assertEqual([r["free_pass"] for r in result.paired_decisions], [True, False])
        for menu, free in (
            ([first, first], [pair(proposal_id="a")]), ([first], [pair(group="h", proposal_id="a")]),
            ([first], [pair(decision="x", proposal_id="a")]), ([first], [pair(proposal_id="a")] * 2),
            ([first], [pair(group=False, proposal_id="a")]), ([], []),
        ):
            with self.assertRaises(ValueError):
                compare_menu_vs_free(menu, free)

    def test_check_leakage_before_reading_reserved_outcomes(self):
        menu = [{**self.menu[0], "split": "train"}, {**self.menu[2], "split": "dev"},
                pair(group="held", split="sealed")]
        free = [{**self.free[0], "split": "fit"}, {**self.free[2], "split": "validation"},
                pair(group="held", split="test")]
        report = compare_menu_vs_free(menu, free)
        self.assertEqual((report.decision_count, report.group_count), (2, 2))
        for split in ("dev", "test", "unrecognized", None):
            with self.assertRaises(ValueError):
                compare_menu_vs_free(menu, [{**free[0], "split": split}] + free[1:])
        with self.assertRaises(ValueError):
            compare_menu_vs_free(menu[2:], free[2:])
        with self.assertRaisesRegex(ValueError, "leakage"):
            compare_menu_vs_free(menu[:1], [{**free[0], "split": "sealed"}])

    def test_input_contradictions_and_unchecked_novelty(self):
        row = self.menu[0]
        free = self.free[-1]
        for changes in (
            {"selected_index": 1}, {"selected_id": None}, {"selected_id": "x"},
            {"candidate_ids": ["a", None]}, {"candidate_ids": ["a", " a "]},
            {"selected_valid": False}, {"candidate_losses": [0, True]},
            {"candidate_losses": [0, math.inf]}, {"candidate_outcomes": [False, True]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                compare_menu_vs_free([{**row, **changes}], [self.free[0]])
        for changes in (
            {"proposal_id": "x"}, {"parsed": False, "verifier_ok": True},
            {"proposal_id": "a", "verifier_ok": False}, {"proposal_id": True}, {},
            {"proposal_id": "x", "verifier_ok": "false"}, {"proposal_id": "b", "selected_id": "a"},
            {"parsed": False, "proposal_id": "a"}, {"parsed": True, "text": "malformed"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                compare_menu_vs_free([row], [pair(row["decision_id"], row["group_id"], **changes)])
        with self.assertRaises(ValueError):
            split_paired_records([{"arm": "unknown"}])
        with self.assertRaises(ValueError):
            split_paired_records([{"menu": row, "free": free, "group_id": "other"}])

    def test_independent_evidence_for_each_arm(self):
        for name in ("verifier_ok", "selected_id", "candidate_losses"):
            with self.assertRaises(ValueError):
                split_paired_records([{**build_demo_menu_vs_free_records()[0], name: True}])
        menu = pair(candidate_ids=["True"], candidate_losses=[0], selected_id="True", arm="menu")
        for left, right in (
            (menu, menu), ({**menu, "selected_id": True}, pair(proposal_id="True")),
            (menu, pair(proposal_id="x", verified=False, verifier_ok=True)),
            (menu, pair(proposal_id="True", loss=1)),
            (pair(candidate_losses=[{"id": "a", "loss": 0, "verifier_ok": False}], selected_id="a"),
             pair(proposal_id="a")),
        ):
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                compare_menu_vs_free([left], [right])


_ROOT = Path(__file__).resolve().parents[1]
_COMMAND = [sys.executable, "-B", "-S", "-m", "workshop"]


def cli(*args, stdin=None):
    return subprocess.run([*_COMMAND, *args], cwd=_ROOT, input=stdin, capture_output=True,
                          text=True, timeout=30, check=False)


def rpc(tool, arguments):
    req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
    result = cli("mcp", stdin=json.dumps(req) + "\n")
    if result.returncode:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)["result"]


class EntryPointTests(unittest.TestCase):
    def test_all_tools_over_stdio_and_cli(self):
        self.assertEqual(tuple(s["name"] for s in MCP_TOOLS_SPEC), ALL_MCP_TOOL_NAMES)
        for command, name in (
            (("advise", "planted-faults"), TOOL_PLANTED_FAULTS),
            (("advise", "abstain-audit"), TOOL_ABSTAIN_AUDIT),
            (("posttrain", "menu-vs-free"), TOOL_MENU_VS_FREE),
        ):
            with self.subTest(command=command):
                result = cli(*command, "--demo")
                self.assertEqual(result.returncode, 0, result.stderr)
                reply = rpc(name, {"demo": True})
                self.assertFalse(reply["isError"], reply)
                self.assertEqual(json.loads(result.stdout), reply["structuredContent"])
        receipt = json.loads(cli("mcp", "--self-test").stdout)
        self.assertTrue(receipt["passed"])
        self.assertEqual(receipt["response_frame_count"], 20)
        self.assertEqual(receipt["planted_faults_verdict"], "UNMEASURED_BLINDSPOT")
        self.assertEqual(receipt["abstain_top_unlock_lever"], UNVERIFIED_SUBSTAGE_BLOCK)
        self.assertEqual(receipt["menu_vs_free_recommendation"], "EXPAND_MENU_GENERATOR")

    def test_file_enforcement_threshold_override_and_atomic_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "trial.json"
            dest = Path(tmp) / "report.json"
            src.write_text(json.dumps({"records": [fault(9, 9)], "target_recall": 0.7}))
            args = ("advise", "planted-faults", "--input", src, "--enforce", "--out", dest)
            result = cli(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(dest.read_text())["verdict"], "PASS_GATE")
            result = cli(*args, "--target-recall", "0.95")
            self.assertEqual(result.returncode, 2, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report, json.loads(dest.read_text()))
            self.assertEqual(report["verdict"], "INSUFFICIENT_SAMPLE")
            self.assertEqual(report, rpc(TOOL_PLANTED_FAULTS, {
                "records_path": str(src), "target_recall": 0.95,
            })["structuredContent"])
            src.write_text(json.dumps(fault(59, 59)))
            self.assertEqual(cli(*args).returncode, 0)
            src.write_text(json.dumps(item("op", verified_pass=True)))
            reply = cli("advise", "abstain-audit", "--input", src)
            self.assertEqual(reply.returncode, 0, reply.stderr)
            self.assertEqual(json.loads(reply.stdout)["item_level"]["total"], 1)

    def test_separate_jsonl_files_and_paired_envelopes(self):
        records = build_demo_menu_vs_free_records()
        menu, free = split_paired_records(records)
        expected = compare_menu_vs_free(menu, free).to_dict()
        with tempfile.TemporaryDirectory() as tmp:
            def save(name, rows):
                dest = Path(tmp) / (name + ".jsonl")
                dest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                return dest

            left, right = save("menu", menu), save("free", free[::-1])
            tagged = [{"arm": "free", **r} for r in free] + [{"arm": "menu", **r} for r in menu]
            command = ("posttrain", "menu-vs-free")
            for args in (("--menu", left, "--free", right), ("--input", save("pairs", records)),
                         ("--input", save("arms", tagged))):
                result = cli(*command, *args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout), expected)
            for args in ({"menu": menu, "free": free}, {"menu_path": str(left), "free_path": str(right)},
                         {"records": records}, {"records": tagged}):
                self.assertEqual(rpc(TOOL_MENU_VS_FREE, args)["structuredContent"], expected)
            for dest in (left, right):
                before = dest.read_bytes()
                result = cli(*command, "--menu", left, "--free", right, "--out", dest)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(before, dest.read_bytes())
            for args in (("--menu", left), ("--demo", "--free", right), ("--menu", left, "--free", left)):
                result = cli(*command, *args)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("Traceback", result.stderr)

    def test_mcp_invalid_input_is_visible(self):
        server = WorkshopMCPServer()
        for tool, args in (
            (TOOL_PLANTED_FAULTS, {"demo": True, "alpha": False}),
            (TOOL_PLANTED_FAULTS, {"demo": True, "records": []}),
            (TOOL_ABSTAIN_AUDIT, {"records": [item("op", handed_off=True)]}),
            (TOOL_MENU_VS_FREE, {"demo": True, "menu": [], "free": []}),
            (TOOL_MENU_VS_FREE, {"records_path": "pair.json", "free": []}),
            (TOOL_MENU_VS_FREE, {"menu_path": False, "free_path": "other"}),
        ):
            reply = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                           "params": {"name": tool, "arguments": args}})
            self.assertTrue(reply["result"]["isError"])
            self.assertEqual(reply["result"]["structuredContent"]["error"], "ValueError")

    def test_public_exports(self):
        sys.path.insert(0, str(_ROOT / "src"))
        try:
            import specialist_workshop
            import workshop
            names = {"TOOL_PLANTED_FAULTS", "TOOL_ABSTAIN_AUDIT", "TOOL_MENU_VS_FREE"}
            for module in ("planted_fault_gate", "abstain_taxonomy", "menu_vs_free"):
                names.update(importlib.import_module("workshop." + module).__all__)
            for package in (specialist_workshop, specialist_workshop.advisor, workshop):
                self.assertTrue(names <= set(package.__all__))
                for name in names:
                    self.assertIs(getattr(package, name), getattr(workshop, name))
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    unittest.main()
