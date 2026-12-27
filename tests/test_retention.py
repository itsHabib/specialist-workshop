import unittest

from experiments.scaling_lab.inspect_loss import investigate
from workshop.retention import retention


class RetentionTest(unittest.TestCase):
    def test_identity_matters(self):
        key = {"a": 0, "b": 1, "c": 2, "d": 3}
        earlier = {"d": 0, "b": 0, "c": 2, "a": 0}
        later = {"a": 1, "b": 1, "c": 2, "d": 1}
        out = retention(key, earlier, later)
        self.assertEqual(
            out,
            {
                "total": 4,
                "correct_before": 2,
                "correct_after": 2,
                "kept": ["c"],
                "lost": ["a"],
                "recovered": ["b"],
                "missed_twice": ["d"],
            },
        )

    def test_refuse_unmatched_or_ambiguous(self):
        for invalid in ({}, {"x": 0}, {"a": False}, {"a": None}, {"a": 1, "x": 0}):
            with self.assertRaises(ValueError):
                retention({"a": 1}, {"a": 0}, invalid)

    def test_same_accuracy_masks_a_real_loss(self):
        out = investigate()
        self.assertEqual(out["audit"]["lost"], ["13"])
        self.assertEqual(out["audit"]["recovered"], ["9"])
        self.assertEqual(out["audit"]["correct_before"], 15)
        self.assertEqual(out["audit"]["correct_after"], 15)
        v = out["intervention"]
        self.assertEqual(v["switches"], [[75, 3], [76, 1], [81, 3]])
        self.assertEqual(v["alternative_answer"], 3)
        self.assertIsNone(investigate(entry=9)["intervention"])

    def test_no_phantom_intervention(self):
        from experiments.scaling_lab.trial import world

        trace = []
        rows = list(world(1, 12, True, watch=13, skip=75, trace=trace))
        self.assertEqual(trace[74]["before"], trace[74]["after"])
        self.assertEqual(rows[2]["after"][13], 3)
        self.assertNotEqual(trace[75]["before"], trace[75]["after"])
        with self.assertRaises(ValueError):
            list(world(1, 65, True))
