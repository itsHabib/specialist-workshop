"""Compare an isolated Python process with live predictions on synthetic inputs."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from decision_workshop import core, lab
from decision_workshop.portable import export_python


_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "decision-lab.json"
_RUN = '''
import json, runpy, sys

decision = runpy.run_path("decision.py")
results = []
for args in json.load(sys.stdin):
    try:
        results.append(decision["decide"](*args))
    except ValueError as error:
        results.append({"error": str(error)})
print(json.dumps(results, allow_nan=False))
'''


def isolated(source, requests):
    with TemporaryDirectory() as folder:
        (Path(folder) / "decision.py").write_text(source, encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-IS", "-c", _RUN], cwd=folder, text=True,
            input=json.dumps(requests), capture_output=True, timeout=15,
        )
    if result.returncode:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout)


def text_model(targets, *, cutoff=0, depth=0):
    task = {"name": "text_format", "version": "1", "labels": ["brief", "full"],
            "features": {"style": "category", "notes": "text"},
            "question": "Which format best fits the request?"}
    rows = [dict(id=str(i), group=str(i), split="train", target=label,
                 state={"style": style, "notes": "private training sentence"},
                 candidates=task["labels"]) for i, (style, label) in enumerate(targets)]
    return core.train(task, rows, max_depth=depth, min_leaf=1, min_score=cutoff)


class PortableTests(unittest.TestCase):
    def assert_parity(self, model, requests):
        expected = []
        for state, candidates, current in requests:
            prediction = core.predict(model, state, candidates)
            expected.append({"action": prediction["action"] or current,
                             "proposed": prediction["action"], "reasons": prediction["reasons"],
                             "model_sha256": model["sha256"]})
        self.assertEqual(isolated(export_python(model), requests), expected)
        return expected

    def test_example_trees_with_changed_availability_and_boundary(self):
        project = json.loads(_EXAMPLE.read_text())
        requests = [(row["state"], row["candidates"], row["incumbent"])
                    for row in project["cases"] if row["split"] == "dev"]
        state = dict(requests[0][0], files=5.5)
        requests += [(state, options, "full") for options in
                     (["full", "focused"], ["full"], None, [])]
        for report in lab.evaluate(project)["reports"]:
            model = report["model"]
            original = deepcopy(model)
            decisions = self.assert_parity(model, requests)
            self.assertEqual([row["reasons"] for row in decisions[-4:]],
                             [[], ["preferred_action_missing"], ["candidates_unrecorded"],
                              ["no_candidates"]])
            self.assertEqual(model, original)
            self.assertEqual(export_python(model), export_python(json.loads(json.dumps(model))))

    def test_cutoff_equality_ties_and_combined_reasons(self):
        rows = [("plain", "brief"), ("plain", "full"), ("plain", "brief")]
        request = ({"style": "plain", "notes": "new text"}, ["brief", "full"], "full")
        unseen = (dict(request[0], style="new"), ["full"], "full")
        model = text_model(rows, cutoff=2 / 3)
        self.assertEqual(self.assert_parity(model, [request])[0]["action"], "brief")
        model = text_model(rows, cutoff=0.7)
        rejected = self.assert_parity(model, [request, unseen])
        self.assertEqual(rejected[1]["reasons"],
                         ["below_min_score", "unseen_category", "preferred_action_missing"])
        tied = text_model(rows[:2], cutoff=1)
        self.assertEqual(self.assert_parity(tied, [unseen])[0]["reasons"],
                         ["below_min_score", "unseen_category", "tied_preferences"])

    def test_categories_remain_data_and_private_metadata_is_omitted(self):
        special = """' " \\ É\nprint('unexpected output')\n"""
        model = text_model([(special, "brief"), ("other", "full")], depth=1)
        requests = [({"style": style, "notes": "new text"}, ["brief", "full"], "full")
                    for style in (special, "other", "new")]
        self.assert_parity(model, requests)
        source = export_python(model)
        for private in (model["task"]["question"], "private training sentence",
                        model["training"]["records_sha256"], *model["training"]["id_hashes"],
                        "tree_diagnostics", "label_counts"):
            self.assertNotIn(private, source)

    def test_prepared_votes_keep_three_way_ties_ranges_and_candidate_checks(self):
        task = {"name": "display", "version": "1", "labels": ["wide", "short", "list"],
                "features": {"width": "number", "night": "boolean", "mode": "category"}}
        labels = task["labels"]
        rows = [dict(id=f"example-{i}", group=f"user-{i}", split="train", target=label,
                     state={"width": (300, 500, 700)[i // 3], "night": i % 2 == 0, "mode": "light"},
                     candidates=labels)
                for i, label in enumerate(["short"] * 3 + labels + ["wide", "wide", "list"])]
        requests = [({"width": w, "mode": mode, "night": night}, offered, "list")
                    for w in [299, 300, 400, 400.01, 500, 600, 700, 701]
                    for mode in ("light", "novel") for night in (True, False)
                    for offered in [labels, ["list", "short"], ["wide", "list"], ["list"], None, []]]
        for depth in (0, 1, 3):
            model = core.train(task, rows, max_depth=depth, min_leaf=1, min_score=2/3,
                               limit_range=True)
            self.assert_parity(model, requests)

    def test_invalid_requests_raise_value_error(self):
        project = json.loads(_EXAMPLE.read_text())
        model = lab.evaluate(project)["reports"][0]["model"]
        state, labels = project["cases"][0]["state"], model["task"]["labels"]
        invalid = [(state, options, "full") for options in
                   (["focused"], ["other", "full"], ["full", "full"], "full", [None])]
        invalid += [(state, None, "other"), (state, [], None), ({}, labels, "full"),
                    (dict(state, extra=1), labels, "full"), (dict(state, change=" "), labels, "full"),
                    (dict(state, recent_failure=0), labels, "full")]
        invalid += [(dict(state, files=n), labels, "full")
                    for n in (True, "1", float("nan"), float("inf"), 10**400)]
        for answer in isolated(export_python(model), invalid):
            self.assertIn("error", answer)

    def test_invalid_model_and_corrupted_export_fail_visibly(self):
        model = text_model([("plain", "brief"), ("rich", "full")], depth=1)
        for bad in (None, {}, dict(model, algorithm="other"), dict(model, sha256="bad")):
            with self.assertRaises(ValueError):
                export_python(bad)
        for path, value in [(("min_score",), 2), (("tree", "op"), "<="),
                            (("tree", "value"), "never seen"), (("tree", "left"), {}),
                            (("tree", "right", "counts"), {"brief": 0, "full": 0}),
                            (("tree", "right", "counts"), {"brief": 1, "full": 3}),
                            (("training", "categories"), {})]:
            with self.subTest(path=path, value=value):
                bad = deepcopy(model)
                obj = bad
                for field in path[:-1]:
                    obj = obj[field]
                obj[path[-1]] = value
                del bad["sha256"]
                bad["sha256"] = core.digest(bad)
                with self.assertRaises(ValueError):
                    export_python(bad)
        corrupted = export_python(model).replace("plain", "other")
        with self.assertRaisesRegex(AssertionError, "exported tree digest mismatch"):
            isolated(corrupted, [])
