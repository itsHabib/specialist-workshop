import unittest

from experiments.scaling_lab.choice import render


class TestChoice(unittest.TestCase):
    def setUp(self):
        self.row = {
            "case": "1",
            "group": "g",
            "bucket": "new",
            "target": 0,
            "draws": [0, 1] * 4,
            "scores": [0, 0, 0, 1],
        }

    def test_safe_embedding(self):
        self.row["group"] = "</script><img>"
        out = render([self.row])
        self.assertNotIn("</script><img>", out)
        self.assertIn(r"\u003c/script>", out)
        self.assertNotIn("/*EVIDENCE*/", out)

    def test_missing_and_duplicate(self):
        for rows in ([], [self.row, self.row]):
            with self.assertRaises(ValueError):
                render(rows)
        for key, value in (
            ("target", None),
            ("scores", [float("inf")] * 4),
            ("draws", [True] * 8),
            ("draws", [0]),
            ("extra", 3),
        ):
            with self.assertRaises(ValueError):
                render([{**self.row, key: value}])
