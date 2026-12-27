import json
import unittest

from experiments.scaling_lab.trial import controls, demo
from workshop.scaling import diagnose, forecast


def study():
    return [
        {
            "group": str(g),
            "method": "trial",
            "width": 4,
            "steps": 2**i,
            "joint": v,
            "edited": v,
            "stable": 1.0,
        }
        for g in range(12)
        for i, v in enumerate((0.2, 0.3, 0.4, 0.5))
    ]


class ScalingTests(unittest.TestCase):
    def test_protocol(self):
        rows = study()
        report = diagnose(rows)
        curve = report["curves"][0]
        self.assertEqual(curve["holds"], [])
        self.assertAlmostEqual(curve["forecast"], 0.5)
        for r in rows:
            if r["steps"] == 8:
                r["joint"] = 0.1
        changed = diagnose(rows)["curves"][0]
        self.assertEqual(changed["forecast"], curve["forecast"])
        self.assertEqual(changed["decision"], "hold")
        with self.assertRaises((ValueError, TypeError)):
            forecast([0, 0, 0, 1])

    def test_missing_or_invalid(self):
        rows = study()
        for bad in (
            [],
            rows[:-1],
            rows + rows[:1],
            rows[::2],
            [None],
            [dict(rows[0], steps=3)] + rows[1:],
        ):
            with self.assertRaises((ValueError, TypeError)):
                diagnose(bad)
        for v in (True, float("nan"), float("inf"), 1.1, "1"):
            with self.assertRaises((ValueError, TypeError)):
                diagnose([dict(rows[0], joint=v)] + rows[1:])

    def test_moving_mix(self):
        rows = study()[:8]
        for r, value in zip(rows, [0.89, 0.88, 0.87, 0.86, 0.49, 0.48, 0.47, 0.46]):
            r["joint"] = value
        c = diagnose(rows)["curves"][0]
        self.assertAlmostEqual(c["last_change"]["joint"]["delta"], -0.01)
        self.assertEqual(c["decision"], "hold")

    def test_hidden_regression(self):
        for field in ("joint", "stable"):
            rows = study()
            rows[-1][field] = 0.25
            c = diagnose(rows)["curves"][0]
            self.assertGreater(c["last_change"]["joint"]["delta"], 0)
            self.assertEqual(c["decision"], "hold")

    def test_recompute_composition_and_pairing(self):
        rows = demo()
        self.assertEqual(len(rows), 320)
        for r in rows:
            correct = [a == b for a, b in zip(r["after"], r["target"])]
            self.assertEqual(r["joint"], sum(correct[:6]) * sum(correct[6:]) / 108)
            self.assertEqual(r["target"][6:], r["original"][6:])
        for a, b in zip(rows[::8], rows[4::8]):
            self.assertEqual(a["before"], b["before"])
            self.assertEqual(a["target"], b["target"])
        for c in controls(rows):
            self.assertEqual(c["lookup"], 1.0)
        report = diagnose(rows)
        self.assertEqual(len(report["comparisons"]), 4)
        self.assertEqual(report, diagnose(list(reversed(rows))))
        json.dumps(report, allow_nan=False)
