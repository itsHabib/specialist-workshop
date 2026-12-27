import unittest

from workshop.switch_audit import DecisionPair, audit_switches


class SwitchAuditTests(unittest.TestCase):
    def test_correct_group_weights_and_regret(self):
        # A chooses both rows (one helps, one hurts). B keeps its only row.
        rows = [
            DecisionPair("a", 1, 2, 1),
            DecisionPair("a", 3, 0, 3),
            DecisionPair("b", 0, 4, 0),
        ]
        out = audit_switches(rows, margin=0)
        self.assertEqual(out["switched"]["share"], 0.5)
        self.assertEqual(out["switched"]["forecast"], 2)
        self.assertEqual(out["switched"]["realized_if_switched"], -1)
        self.assertEqual(out["delivered_gain"]["delta"], -0.5)
        self.assertEqual(out["hindsight_gain"], 2.25)
        self.assertEqual(out["regret"], 2.75)

    def test_empty_action(self):
        row = DecisionPair("a", 0, 0, 1)
        report = audit_switches([row], margin=0)
        self.assertIsNone(report["switched"])
        self.assertEqual(report["regret"], 0)
        for rows in [
            [],
            [DecisionPair("a", float("nan"), 0, 1)],
            [DecisionPair("", 1, 0, 1)],
        ]:
            with self.assertRaises(ValueError):
                audit_switches(rows, margin=0.1)

    def test_pooled_winner_reverses(self):
        rows = [DecisionPair(str(i), 1, 2, 0) for i in range(40)]
        rows.extend(
            DecisionPair(str(i), 1, 0, 2) for i in range(40, 62) for _ in range(4)
        )
        self.assertLess(sum(r.primary_loss - r.specialist_loss for r in rows), 0)
        out = audit_switches(rows, margin=0)
        self.assertAlmostEqual(out["delivered_gain"]["delta"], 18 / 31)
