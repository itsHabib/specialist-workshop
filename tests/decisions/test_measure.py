import json
import unittest
from copy import deepcopy
from pathlib import Path

from decision_workshop.measure import complete_case, inspect_training


def case(key, brief=None, *, words=10, kind="note", group=None, split="train"):
    return {"id": key, "group": group or key, "split": split,
            "state": {"words": words, "kind": kind},
            "candidates": ["brief", "full"], "incumbent": "full",
            "values": {"brief": brief, "full": 0}}


def project(*cases):
    return {"task": {"name": "format", "version": "1", "labels": ["brief", "full", "outline"],
                     "features": {"words": "number", "kind": "category"}},
            "unit": "points", "cases": list(cases)}


def with_outline(row, value):
    row["candidates"].insert(0, "outline")
    row["values"]["outline"] = value
    return row


class MeasurementTests(unittest.TestCase):
    def test_start_with_original_choices_and_spread_requests_across_groups(self):
        data = project(with_outline(case("a"), None), case("b"), case("c", group="b"),
                       case("d", split="dev"))
        original = deepcopy(data)
        result = inspect_training(data)
        self.assertEqual(data, original)
        self.assertEqual([result[key] for key in ("complete", "incomplete", "groups")], [0, 3, 0])
        self.assertEqual([r["id"] for r in result["requests"]], ["b", "a", "c"])
        self.assertEqual(result["requests"][1]["missing"], ["brief", "outline"])
        self.assertTrue(all(r["reasons"] for r in result["requests"]))
        self.assertEqual(inspect_training(data, 2)["requests"], result["requests"][:2])
        self.assertEqual(inspect_training(data, 0)["requests"], [])
        for invalid in (-1, 2.5, True, None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                inspect_training(data, invalid)

    def test_first_measurement_can_target_a_category_shared_across_groups(self):
        data = project(case("a", kind="list"), case("b", kind="list", group="a"),
                       case("c", kind="list", group="a"), case("d"), case("e"))
        request, = inspect_training(data, limit=1)["requests"]
        self.assertEqual(request["id"], "d")
        self.assertIn("2 training groups", " ".join(request["reasons"]))

    def test_start_near_the_center_then_fill_the_largest_numeric_gap(self):
        data = project(case("a", words=0), case("b", words=100), case("center", words=30))
        first, = inspect_training(data, 1)["requests"]
        self.assertEqual(first["id"], "center")
        self.assertIn("numeric", " ".join(first["reasons"]))
        data = complete_case(data, "center", {"brief": -1})
        second, = inspect_training(data, 1)["requests"]
        self.assertEqual(second["id"], "b")

    def test_match_underrepresented_inputs_even_when_there_is_a_remote_outlier(self):
        # Four positives at the high end, an isolated low value and a whole
        # cluster below the measured range. A farthest-point rule picks 0.
        data = project(*(case(f"seen-{i}", 1, words=80+i) for i in range(4)),
                       *(case(f"small-{i}", words=10+i) for i in range(8)),
                       case("outlier", words=0), case("large", words=84))
        rows = data["cases"]
        measured = [r["state"]["words"] for r in rows if r["values"]["brief"] is not None]
        pool = [r["state"]["words"] for r in rows]

        def discrepancy(sample):
            # Evaluate all pairs directly, independently of the queue's formula.
            across = sum(abs(a-b) for a in sample for b in pool)
            within = sum(abs(a-b) for a in sample for b in sample)
            return 2 * len(sample) * across - len(pool) * within

        request, = inspect_training(data, 1)["requests"]
        chosen = next(c["state"]["words"] for c in rows if c["id"] == request["id"])
        self.assertTrue(request["id"].startswith("small-"))
        self.assertEqual(discrepancy(measured + [chosen]),
                         min(discrepancy(measured + [x]) for x in pool if x not in measured))

    def test_numeric_coverage_favors_shared_gaps_over_repeated_rows_in_one_group(self):
        data = project(case("known", -1, words=100),
                       *(case(f"copy-{i}", words=0, group="copies") for i in range(4)),
                       case("low", words=159), case("center", words=160), case("high", words=161))
        report = inspect_training(data)
        self.assertEqual(report["requests"][0]["id"], "center")
        self.assertIn("3 groups", " ".join(report["requests"][0]["reasons"]))
        data["cases"].reverse()
        self.assertEqual(report, inspect_training(data))

    def test_numeric_coverage_scales_each_input_on_training_cases_alone(self):
        data = project(case("known", -1, words=0), case("a", words=1000),
                       case("b", words=0), case("c", words=0),
                       case("other", 1, words=0, split="dev"))
        data["task"]["features"].update(seconds="number", revision="number")
        for row, seconds in zip(data["cases"], (0, 0, 1, 1, 1e12)):
            row["state"].update(seconds=seconds, revision=1)
        report = inspect_training(data)
        self.assertEqual(report["requests"][0]["id"], "b")
        data["cases"].pop()
        for row in data["cases"]:
            row["state"]["seconds"] *= 1e6
        self.assertEqual(report, inspect_training(data))

    def test_numeric_gap_outranks_repeating_a_tree_proposal_at_a_measured_input(self):
        data = project(case("s1", 1, words=5), case("s2", 1, words=5),
                       case("l1", -1, words=20), case("l2", -1, words=20),
                       case("again", words=5), case("new", words=40))
        first, second = inspect_training(data)["requests"]
        self.assertEqual(first["id"], "new")
        self.assertIn("numeric", " ".join(first["reasons"]))
        self.assertIn("Both trees propose 'brief'", second["reasons"][0])

    def test_disagreement_and_new_categories_outrank_a_familiar_case(self):
        # Both trees can isolate the shortest notes. Only the deeper tree can
        # also distinguish long notes from medium ones.
        rows = [case(str(i), value, words=i // 2, group=str(i // 2))
                for i, value in enumerate([-1, -1, 1, 1, 1, 1, -1, -1])]
        data = project(*rows, case("agree", words=1), case("new", kind="list"),
                       with_outline(case("measured", 0, words=3), None),
                       case("split", words=3), case("ignored", 5, words=3, split="dev"))
        report = inspect_training(data)
        self.assertEqual(report["groups"], 4)
        self.assertEqual([r["id"] for r in report["requests"]], ["split", "new", "agree", "measured"])
        self.assertIn("simple tree proposes 'brief'", report["requests"][0]["reasons"][0])
        self.assertIn("deeper tree proposes 'full'", report["requests"][0]["reasons"][0])
        self.assertIn("kind = 'list'", report["requests"][1]["reasons"][0])
        self.assertIn("Both trees propose 'brief'", report["requests"][2]["reasons"][0])
        self.assertEqual(report["requests"][3]["missing"], ["outline"])
        data["cases"][-1].update(state={"kind": "list", "words": 100},
                                 values={"brief": None, "full": -100})
        data["cases"].reverse()
        for row in data["cases"]:
            row["candidates"].reverse()
        self.assertEqual(report, inspect_training(data))
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))

    def test_example_dev_conflict_is_excluded(self):
        path = Path(__file__).resolve().parents[2] / "examples" / "decision-lab.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        report = inspect_training(data)
        self.assertEqual(report["conflicts"], [])
        self.assertEqual(report["requests"], [])
        data["cases"] = [row for row in data["cases"] if row["split"] == "train"]
        self.assertEqual(report, inspect_training(data))

    def test_conflicts_use_raw_winners_and_structured_inputs_only(self):
        data = project(case("a", 0), case("b", 1), case("c", -2, words=10.0),
                       case("d", -2), case("e", -1, kind="list"), case("f", -1, words=20),
                       with_outline(case("g", -1), 3), case("incomplete"))
        data["task"]["features"]["title"] = "text"
        for row in data["cases"]:
            row["state"]["title"] = "Heading" if row["id"] in ("a", "b", "f") else "Other heading"
        data["cases"][2]["candidates"].reverse()
        conflicts = inspect_training(data, 0)["conflicts"]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual([conflicts[0][key] for key in ("first", "second", "first_best", "second_best")],
                         ["b", "c", "brief", "full"])
        data["cases"].reverse()
        self.assertEqual(inspect_training(data)["conflicts"], conflicts)
        data["cases"] = [row for row in data["cases"] if row["id"] not in ("c", "d")]
        self.assertEqual(inspect_training(data)["conflicts"], [])

    def test_tied_outcomes_conflict_only_when_they_share_no_winner(self):
        data = project(with_outline(case("a", 1), 1), with_outline(case("b", -2), 1))
        self.assertEqual(inspect_training(data)["conflicts"], [])
        data["cases"][1]["values"]["outline"] = -1
        conflict, = inspect_training(data)["conflicts"]
        self.assertEqual(conflict["first_winners"], ["brief", "outline"])
        self.assertEqual(conflict["second_winners"], ["full"])

    def test_fill_one_missing_value_at_a_time_without_changing_other_records(self):
        data = project(with_outline(case("a"), None), with_outline(case("b", split="dev"), None))
        data["cases"][1]["values"] = data["cases"][0]["values"]
        original = deepcopy(data)
        partial = complete_case(data, "a", {"brief": 0})
        self.assertEqual(inspect_training(partial)["requests"][0]["missing"], ["outline"])
        updated = complete_case(partial, "a", {"outline": -1.25})
        self.assertEqual(updated["cases"][0]["values"], {"brief": 0, "full": 0, "outline": -1.25})
        self.assertEqual(updated["cases"][1], data["cases"][1])
        self.assertEqual(inspect_training(updated)["complete"], 1)
        self.assertIsNone(partial["cases"][0]["values"]["outline"])
        updated["task"]["labels"].clear()
        self.assertEqual(data, original)

    def test_edits_reject_overwrites_unoffered_labels_and_bad_numbers_atomically(self):
        data = project(case("a"), case("dev", split="dev"))
        original = deepcopy(data)
        for key in ("dev", "unknown", "A"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                complete_case(data, key, {"brief": 1})
        invalid = [None, {}, [], {"brief": 1, "full": 0}, {"outline": 1}, {"other": 1}]
        invalid.extend({"brief": value} for value in
                       (None, True, "1", [2], 2**53, -(2**53), float("inf"), float("nan")))
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                complete_case(data, "a", values)
        self.assertEqual(data, original)

    def test_validate_all_cases_even_before_the_first_complete_example(self):
        for change in ({"group": "Ａ"}, {"id": "A"}, {"split": "test"}, {"extra": 1},
                       {"incumbent": "brief"}, {"values": {"brief": 2**53, "full": 0}}):
            data = project(case("a"), dict(case("b", split="dev"), **change))
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Case 2"):
                inspect_training(data)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Case 2"):
                complete_case(data, "a", {"brief": 1})
