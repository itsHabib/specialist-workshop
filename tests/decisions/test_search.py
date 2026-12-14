from copy import deepcopy
import json
from pathlib import Path
import unittest

from decision_workshop import core
from decision_workshop.search import fit_trial, search
from decision_workshop.sequence import outcome_labels


def case(key, value, *, group=None, kind="article"):
    return {"id": key, "group": group or key, "split": "train", "state": {"kind": kind},
            "candidates": ["short", "long"], "incumbent": "long",
            "values": {"short": value, "long": 0}}


def project(*cases):
    return {"task": {"name": "summary", "version": "1", "labels": ["short", "long"],
                     "features": {"kind": "category"}},
            "unit": "points", "cases": list(cases)}


def repeated(values):
    # Each group sees the same titles. The tree can only split on kind.
    data = project()
    data["task"]["features"]["title"] = "text"
    for group in "abcd":
        for i, (kind, value) in enumerate(values):
            row = case(f"{group}-{i}", value, group=group, kind=kind)
            row["state"]["title"] = f"Title {i}"
            data["cases"].append(row)
    return data


class SearchTests(unittest.TestCase):
    def test_example_refits_real_winner_and_preserves_digest(self):
        path = Path(__file__).resolve().parents[2] / "examples" / "decision-lab.json"
        data = json.loads(path.read_text())
        original = deepcopy(data)
        result = search(data)
        self.assertEqual(data, original)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual((result["complete"], result["groups"], result["folds"]), (16, 16, 4))
        self.assertEqual(len(result["trials"]), 7)
        for trial in result["trials"]:
            self.assertEqual(sum(trial[k] for k in ("wins", "losses", "ties", "fallbacks")), 16)
        winner = next(t for t in result["trials"] if t["id"] == result["selected"])
        self.assertEqual((winner["id"], winner["net"], winner["worst"]), ("balanced", 4, -7))
        train = [{k: v for k, v in c.items() if k != "incumbent"}
                 for c in data["cases"] if c["split"] == "train"]
        expected = core.train(data["task"], outcome_labels(data["task"], train),
                              max_depth=2, min_leaf=2, balanced_ties=True)
        self.assertEqual(result["model"], expected)
        self.assertEqual(fit_trial(data, winner["id"]), expected)
        self.assertIsNone(fit_trial(data, "current"))
        with self.assertRaises(ValueError):
            fit_trial(data, "other")
        data["task"]["labels"].reverse()
        self.assertEqual(result["model"]["task"], original["task"])

    def test_dev_and_incomplete_cases_never_affect_search_or_digests(self):
        data = project(case("a", 3), case("b", 5), case("c", -2))
        expected = search(data)
        partial = case("partial", None, kind="note")
        dev = dict(case("test", 300, kind="other"), split="dev")
        data["cases"].extend([partial, dev])
        self.assertEqual(search(data), expected)
        dev["values"] = {"short": -900, "long": 300}
        dev["incumbent"] = "short"
        partial["values"]["long"] = 500
        data["cases"].reverse()
        self.assertEqual(search(data), expected)
        data["cases"][-1]["values"]["short"] = 3.5
        self.assertNotEqual(search(data)["training_sha256"], expected["training_sha256"])

    def test_group_excluded_before_pooling_equal_observations(self):
        data = project(case("a", 8, group="one"), case("b", 8, group="one"),
                       case("c", -1, group="two"), case("d", -1, group="two"))
        result = search(data)
        self.assertEqual((result["groups"], result["folds"]), (2, 2))
        for trial in result["trials"][1:]:
            self.assertEqual([trial[k] for k in ("wins", "ties", "losses", "worst", "net")],
                             [0, 2, 2, -1, -2])
        self.assertEqual(result["selected"], "current")
        self.assertIsNone(result["model"])

    def test_zero_gain_insufficient_groups_or_no_pairs_keep_current(self):
        singleton = dict(case("a", 0), candidates=["long"], values={"long": 0})
        for data, folds in [(project(), 0), (project(case("a", 1), case("b", None)), 0),
                            (project(singleton, dict(singleton, id="b", group="b")), 0),
                            (project(case("a", 0), case("b", 0)), 2)]:
            with self.subTest(data=data):
                result = search(data)
                self.assertEqual(result["folds"], folds)
                self.assertEqual(result["selected"], "current")
                self.assertIsNone(result["model"])
                self.assertTrue(result["reason"])
                if not folds:
                    self.assertEqual(len(result["trials"]), 1)

    def test_min_score_reduces_losses_at_equal_net_and_survives_refit(self):
        data = repeated([("note", 3), ("article", 1), ("article", 1), ("article", -2)])
        result = search(data)
        trials = {t["id"]: t for t in result["trials"]}
        self.assertEqual(result["selected"], "careful-simple")
        self.assertEqual((trials["simple"]["net"], trials["simple"]["losses"]), (12, 4))
        chosen = trials[result["selected"]]
        self.assertEqual((chosen["net"], chosen["losses"], chosen["fallbacks"]), (12, 0, 12))
        model = result["model"]
        self.assertEqual(model["min_score"], 0.8)
        row = data["cases"][1]
        self.assertEqual(core.predict(model, row["state"], row["candidates"])["reasons"],
                         ["below_min_score"])

    def test_unseen_category_and_missing_action_both_keep_original(self):
        limited = dict(case("d", 0), candidates=["long"], values={"long": 0})
        data = project(case("a", 2), case("b", 2), case("c", 9, kind="note"), limited)
        result = search(data, budget=1)
        self.assertEqual(len(result["trials"]), 2)
        trial = result["trials"][1]
        self.assertEqual((trial["wins"], trial["fallbacks"], trial["net"]), (2, 2, 4))
        full = search(data, budget=8)
        self.assertEqual(len({t["id"] for t in full["trials"]}), 9)
        self.assertEqual(full["selected"], "constant")
        self.assertEqual(full["model"]["settings"]["max_depth"], 0)

    def test_bad_budget_bad_dev_rows_and_group_overlap_are_rejected(self):
        for budget in (True, 1.0, 0, -1, 9, "3", None):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "budget"):
                search(project(), budget)
        for change in ({"group": "a"}, {"group": "Ａ"}, {"id": "A"}, {"split": "test"},
                       {"values": {"short": float("inf"), "long": 0}}, {"incumbent": "absent"}):
            invalid = dict(case("b", None), split="dev")
            invalid.update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Case 2"):
                search(project(case("a", None), invalid))

    def test_sum_before_rounding_and_reject_unsafe_totals_or_deltas(self):
        large = 2**52
        data = repeated([("article", large), ("article", 1e-6), ("article", -large)])
        self.assertEqual(search(data, budget=1)["trials"][1]["net"], 4e-6)
        with self.assertRaisesRegex(ValueError, "net"):
            search(project(case("a", large), case("b", large)))
        with self.assertRaisesRegex(ValueError, "delta"):
            search(project(case("a", large), dict(case("b", 1), values={"short": large, "long": -large})))
