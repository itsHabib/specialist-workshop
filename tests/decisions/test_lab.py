import json
import unittest
from copy import deepcopy

from decision_workshop import core
from decision_workshop.lab import evaluate


def case(key, value, *, split="dev", x=0, kind="a"):
    return {"id": key, "group": key, "split": split, "state": {"x": x, "kind": kind},
            "candidates": ["first", "second"], "incumbent": "second",
            "values": {"first": value, "second": 0}}


def project(*cases):
    return {"task": {"name": "choice", "version": "1", "labels": ["first", "second"],
                     "features": {"x": "number", "kind": "category"}},
            "unit": "points", "cases": [case("seed", 1, split="train"), *cases]}


class LabTests(unittest.TestCase):
    def test_exclusive_results_and_no_inferred_outcomes(self):
        data = project(case("partial", None, split="train", kind="b"),
                       case("gain", 2.5), case("drop", -1), case("even", 0),
                       case("absent", None), case("novel", 9, kind="b"),
                       dict(case("limited", 4), candidates=["second"], values={"second": 0}))
        original = deepcopy(data)
        result = evaluate(data)
        self.assertEqual(data, original)
        self.assertEqual(result["training"], {"used": 1, "skipped": 1})
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual([r["id"] for r in result["reports"]], ["simple", "deep"])
        for report in result["reports"]:
            self.assertEqual([report[k] for k in ("wins", "losses", "ties", "unknown", "fallbacks", "net")],
                             [1, 1, 1, 1, 2, 1.5])
            self.assertEqual([r["id"] for r in report["cases"]], [c["id"] for c in data["cases"][2:]])
            self.assertEqual([(r["status"], r["proposed"], r["delta"], r["reasons"])
                              for r in report["cases"]], [
                ("win", "first", 2.5, []), ("loss", "first", -1, []), ("tie", "first", 0, []),
                ("unknown", "first", None, ["unobserved_value"]),
                ("fallback", None, 0, ["unseen_category"]),
                ("fallback", None, 0, ["preferred_action_missing"])])
        data["cases"][2]["values"]["first"] = -200
        data["cases"][1]["state"]["x"] = 45
        for before, after in zip(result["reports"], evaluate(data)["reports"], strict=True):
            self.assertEqual(before["model"], after["model"])

    def test_depth_changes_real_decision_and_replay(self):
        data = project(case("trial", 3, x=3))
        data["cases"] = [case(str(i), value, split="train", x=i // 2)
                         for i, value in enumerate([-1, -1, 1, 1, 1, 1, -1, -1])] + data["cases"][1:]
        simple, deep = evaluate(data)["reports"]
        for report, depth in [(simple, 1), (deep, 5)]:
            model = report["model"]
            self.assertEqual(model["settings"], {"max_depth": depth, "min_leaf": 2})
            action = core.predict(model, {"x": 3, "kind": "a"}, ["first", "second"])["action"]
            self.assertEqual(action, report["cases"][0]["proposed"])
        self.assertEqual((simple["net"], deep["net"]), (3, 0))

    def test_pooled_training_outcomes_and_tied_predictions(self):
        data = project(case("repeat", -2, split="train"), case("trial", 5))
        self.assertEqual(evaluate(data)["reports"][0]["cases"][0]["proposed"], "second")
        data["cases"][1]["state"]["x"] = 1
        self.assertEqual(evaluate(data)["reports"][0]["cases"][0]["reasons"], ["tied_preferences"])

    def test_all_unobserved_is_not_a_tie(self):
        report = evaluate(project(case("trial", None)))["reports"][0]
        self.assertEqual((report["unknown"], report["ties"], report["net"]), (1, 0, 0))

    def test_bad_cases_fail_with_location_even_when_training_would_skip_them(self):
        for change in ({"split": "test"}, {"split": "final"}, {"extra": 0}, {"id": "SEED"},
                       {"group": " seed"}, {"group": "ＳＥＥＤ"}, {"group": "se\u200bed"},
                       {"incumbent": []}, {"candidates": ["first", "first"]}, {"state": {}},
                       {"state": {"x": True, "kind": "a"}}, {"state": {"x": 2**53, "kind": "a"}},
                       {"state": {"x": 1, "kind": "\ud800"}}, {"values": {"second": 0}},
                       {"values": {"first": 5, "second": None}}, {"values": {"first": True, "second": 0}}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Case 2"):
                evaluate(project(dict(case("trial", None), **change)))
        bad = project(case("partial", None, split="train"), dict(case("trial", 1), group="partial"))
        with self.assertRaisesRegex(ValueError, "both train and dev"):
            evaluate(bad)

    def test_labels_cannot_break_error_serialization(self):
        data = project(case("trial", 1))
        data["task"].update(labels=["\ud800"], descriptions={})
        with self.assertRaisesRegex(ValueError, "printable") as error:
            evaluate(data)
        str(error.exception).encode("utf-8")

    def test_require_separate_samples_and_bounded_schema(self):
        no_train = project(case("trial", 1))
        no_train["cases"][0]["values"]["first"] = None
        large = project(case("trial", 1))
        large["task"]["features"] = {str(i): "boolean" for i in range(25)}
        many = project(case("trial", 1))
        many["task"]["labels"] = list("abcdefghijklm")
        for data, reason in [(no_train, "train case"), (project(), "dev case"),
                             (dict(project(), cases=[{}] * 1001), "1000"), (large, "24"), (many, "12"),
                             (dict(project(), unit=" "), "unit"), (dict(project(), label="x"), "label")]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                evaluate(data)

    def test_scores_and_aggregates_stay_portable_and_unrounded(self):
        for value in (float("nan"), float("inf"), -float("inf"), 1e300, 10**400, "3"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                evaluate(project(case("trial", value)))
        large = 2**52
        with self.assertRaisesRegex(ValueError, "net"):
            evaluate(project(case("a", large), case("b", large)))
        with self.assertRaisesRegex(ValueError, "delta"):
            evaluate(project(dict(case("a", 0), values={"first": large, "second": -large})))
        data = project(case("a", large), case("b", 0.000001), case("c", -large))
        self.assertEqual(evaluate(data)["reports"][0]["net"], 0.000001)
