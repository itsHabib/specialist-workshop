"""Hand-worked outcomes for the standalone search replay."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

from decision_workshop import pair_example


class SearchReplayTest(unittest.TestCase):
    def test_two_reply_orders_error_and_missing_screen(self):
        cases = {case["id"]: case for case in pair_example.example()["cases"]}
        expected = {
            # At 80 ms the team list is visible. Only the first rule overwrites it.
            "team-first": ([True, False], [True, True]),
            "tea-first": ([True, True], [True, True]),
            # The first rule kept an earlier list. The second has only a spinner.
            "team-failed": ([True, True], [True, False]),
            "both-failed": ([False, False], [False, False]),
            "recording-ended": ([True, None], [True, None]),
        }
        self.assertEqual(cases.keys(), expected.keys())
        for name, (baseline, candidate) in expected.items():
            with self.subTest(name=name):
                self.assertEqual(cases[name]["baseline"]["checks"], baseline)
                self.assertEqual(cases[name]["candidate"]["checks"], candidate)

    def test_whole_search_outcomes(self):
        def outcome(run):
            if False in run["checks"]:
                return "fail"
            return "unknown" if None in run["checks"] else "pass"

        results = {
            case["id"]: (outcome(case["baseline"]), outcome(case["candidate"]))
            for case in pair_example.example()["cases"]
        }
        self.assertEqual(results, {
            "team-first": ("fail", "pass"),
            "tea-first": ("pass", "pass"),
            "team-failed": ("pass", "fail"),
            "both-failed": ("fail", "fail"),
            "recording-ended": ("unknown", "unknown"),
        })

    def test_same_events_feed_both_rules(self):
        lab = pair_example.example()
        fingerprints = set()
        for case in lab["cases"]:
            original, changed = case["baseline"], case["candidate"]
            self.assertEqual(original["input"], changed["input"])
            fingerprints.add(original["input"])
            for run in (original, changed):
                self.assertEqual(len(run["notes"]), len(lab["stages"]))
                self.assertTrue(all(run["notes"]))
        self.assertEqual(len(fingerprints), len(lab["cases"]))

    def test_standalone_json_needs_only_the_standard_library(self):
        path = Path(pair_example.__file__)
        raw = subprocess.check_output([sys.executable, "-ISB", str(path)])
        self.assertEqual(json.loads(raw), pair_example.example())
