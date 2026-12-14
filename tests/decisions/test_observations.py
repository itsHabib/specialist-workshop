"""Round-trip explicit measurements from a relocated, dependency-free tree."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from decision_workshop import measure, observations, portable, search


_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "decision-lab.json"
_ISOLATED = """
import json, runpy, sys

observe = runpy.run_path("decision.py")["observation"]
for args in json.load(sys.stdin):
    before = json.dumps(args)
    try:
        row = observe(**args)
    except ValueError as exc:
        row = {"error": str(exc)}
    assert json.dumps(args) == before
    if "error" not in row:
        snapshot = json.dumps(row)
        for field in ("state", "candidates", "values"):
            args[field].clear()
        assert json.dumps(row) == snapshot
    print(json.dumps(row, allow_nan=False))
"""


def _request(key="a", **updates):
    return {"case_id": key, "group": "batch",
            "state": {"change": "logic", "files": 2, "recent_failure": False},
            "candidates": ["full", "focused"], "incumbent": "full",
            "values": {"full": 2, "focused": 5}, **updates}


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project = json.loads(_EXAMPLE.read_text())
        cls.project["task"]["labels"].append("lint")
        cls.project["task"]["descriptions"]["lint"] = "Run style checks only"
        cls.model = search.fit_trial(cls.project, "deep")
        cls.row = json.loads(cls.isolated([_request()]))

    @classmethod
    def isolated(cls, requests):
        with TemporaryDirectory() as folder:
            module = Path(folder) / "decision.py"
            module.write_text(portable.export_python(cls.model), encoding="utf-8")
            result = subprocess.run([sys.executable, "-IS", "-c", _ISOLATED],
                                    input=json.dumps(requests), text=True, cwd=folder,
                                    capture_output=True, timeout=15)
            if result.returncode:
                raise AssertionError(result.stderr)
            if list(Path(folder).iterdir()) != [module]:
                raise AssertionError("The exported module wrote files")
            return result.stdout

    def ingest(self, text):
        return observations.ingest(self.project, self.model, text)

    def test_isolated_round_trip_scores_only_the_issued_proposal(self):
        before = deepcopy((self.project, self.model))
        text = self.isolated([
            _request(),
            _request("b", values={"full": 1}),
            _request("c", candidates=["full"], values={"full": 2}),
            _request("d", candidates=["full", "lint", "focused"], values={"full": 2, "focused": 1}),
            _request("e", state=dict(_request()["state"], files=9), values={"full": 2}),
            _request("f", state=dict(_request()["state"], change="new"), values={"full": 1}),
        ])
        rows = [json.loads(line) for line in text.splitlines()]
        self.assertEqual(rows[0], {
            "format": "decision-observation-v1", "model_sha256": self.model["sha256"],
            "action": "focused", "proposed": "focused", "reasons": [],
            "case": {"id": "a", "group": "batch", "split": "train", "state": _request()["state"],
                     "candidates": ["full", "focused"], "incumbent": "full",
                     "values": {"full": 2, "focused": 5}}})
        self.assertEqual(rows[1]["case"]["values"], {"full": 1, "focused": None})
        self.assertEqual(rows[2]["reasons"], ["preferred_action_missing"])
        self.assertEqual(rows[5]["reasons"], ["unseen_category"])
        self.assertIsNone(rows[5]["proposed"])
        self.assertEqual(rows[5]["action"], "full")
        result = self.ingest(text)
        self.assertEqual(result["summary"], {"rows": 6, "complete": 2, "changed": 3,
                                             "unknown": 1, "fallbacks": 2, "net": 2})
        project = result["project"]
        self.assertEqual(project["cases"], self.project["cases"] + [row["case"] for row in rows])
        self.assertEqual(measure.inspect_training(project)["incomplete"], 4)
        self.assertIsNone(self.ingest(json.dumps(rows[1]))["summary"]["net"])
        self.assertEqual(self.ingest(json.dumps(rows[5]))["summary"]["net"], 0)
        with self.assertRaises(ValueError):
            observations.ingest(project, self.model, text)
        project["task"]["labels"].clear()
        project["cases"][0]["values"].clear()
        self.assertEqual((self.project, self.model), before)

    def test_export_rejects_unoffered_or_invalid_measurements(self):
        bad = [_request(**{field: value}) for field, values in {
            "case_id": [None, " a", "a" * 129], "group": ["", "a\nb"],
            "candidates": [[], None, ["full"], ["full", "full"], ["focused"]],
            "state": [{}, dict(_request()["state"], files=2**53)],
            "values": [[], {}, {"full": None}, {"full": True}, {"focused": 1},
                       {"full": 0, "lint": None}, {"full": float("inf")}, {"full": 2**53}],
        }.items() for value in values]
        rows = self.isolated(bad).splitlines()
        self.assertEqual(len(rows), len(bad))
        for row in rows:
            self.assertIn("error", json.loads(row))

    def test_tampered_or_malformed_line_rejects_the_entire_batch(self):
        before = deepcopy(self.project)
        first = json.dumps(self.row)
        second = dict(self.row, case=dict(self.row["case"], id="b"))
        invalid = [dict(second, **change) for change in (
            {"format": "other"}, {"model_sha256": "stale"}, {"reasons": ["unseen_category"]},
            {"action": "full"}, {"proposed": None}, {"extra": True})]
        invalid += [dict(second, case=dict(second["case"], **change)) for change in (
            {"split": "dev"}, {"split": "check"}, {"id": "Ａ"}, {"id": "TRAIN-01"},
            {"id": "Retry"}, {"group": "RUN-TRAIN-01"}, {"group": "run-retry"},
            {"group": "Batch"}, {"candidates": None}, {"incumbent": "lint"},
            {"state": dict(second["case"]["state"], files=10)},
            {"values": {"full": 2}}, {"values": {"full": None, "focused": 1}},
            {"values": {"full": 2, "focused": True}}, {"values": {"full": 2, "focused": 2**53}})]
        lines = [json.dumps(obj) for obj in invalid]
        lines += ["", "{", "null", "[" * 2000, first,
                  json.dumps(second).replace('"full": 2', '"full": 2, "full": 2'),
                  json.dumps(second).replace('"full": 2', '"full": 1e900')]
        for line in lines:
            with self.subTest(line=line[:100]), self.assertRaisesRegex(ValueError, "line 2"):
                self.ingest(first + "\n" + line + "\n")
            self.assertEqual(self.project, before)

    def test_project_limits_and_model_identity(self):
        text = json.dumps(self.row)
        for bad in (None, "", " "):
            with self.assertRaises(ValueError):
                self.ingest(bad)
        with self.assertRaisesRegex(ValueError, "4 MB"):
            self.ingest("é" * 2_000_001)
        large = dict(self.row["case"], group="large", state=dict(_request()["state"], change="x" * 4096))
        project = dict(self.project, cases=[dict(large, id=str(i)) for i in range(950)])
        with self.assertRaisesRegex(ValueError, "combined project.*4 MB"):
            observations.ingest(project, self.model, text)
        with self.assertRaisesRegex(ValueError, "1000"):
            self.ingest("\n".join(json.dumps(dict(self.row, case=dict(self.row["case"], id=str(i))))
                                  for i in range(1000)))
        for model in (None, dict(self.model, sha256="stale")):
            with self.assertRaises(ValueError):
                observations.ingest(self.project, model, text)
        project = dict(self.project, task=dict(self.project["task"], version="next"))
        with self.assertRaisesRegex(ValueError, "task"):
            observations.ingest(project, self.model, text)

    def test_training_only_project_can_add_another_fresh_group(self):
        train = [case for case in self.project["cases"] if case["split"] == "train"]
        project = dict(self.project, cases=train)
        first = observations.ingest(project, self.model, json.dumps(self.row))
        text = self.isolated([_request("b", group="another")])
        second = observations.ingest(first["project"], self.model, text)
        self.assertEqual(len(second["project"]["cases"]), len(train) + 2)
        self.assertEqual(len(project["cases"]), len(train))

    def test_sum_before_rounding_and_refuse_out_of_range_totals(self):
        maximum = 2**53 - 1
        text = self.isolated([_request(str(i), values={"full": 0, "focused": value})
                              for i, value in enumerate((maximum, .25, -maximum, 1))])
        self.assertEqual(self.ingest(text)["summary"]["net"], 1.25)
        with self.assertRaises(ValueError):
            self.ingest(text.replace(str(-maximum), "0"))
