import unittest

from workshop.capability import audit
from workshop.energy import Support


def row(group="a", case="x"):
    return {
        "group": group,
        "case": case,
        "slice": "old",
        "before": {"grades": [True, False, False, False], "chosen": 0},
        "after": {"grades": [False, True, True, False], "chosen": 0},
    }


class Capability(unittest.TestCase):
    def test_rank_and_coverage(self):
        s = audit([row()])["slices"]["old"]
        self.assertEqual(s["lost_cases"]["correct_skipped"], [["a", "x"]])
        m = s["metrics"]
        self.assertAlmostEqual(m["pass@2"]["after"], 5 / 6)
        self.assertEqual(m["pass@1"]["before"], 0.25)
        self.assertEqual(
            m["chosen"]["delta"], m["covered"]["delta"] - m["missed_choice"]["delta"]
        )

    def test_unbalanced_groups(self):
        r = row("b")
        r["after"]["grades"] = [False] * 4
        s = audit([row(), row(case="y"), r])["slices"]["old"]
        self.assertEqual(s["metrics"]["covered"]["after"], 0.5)
        self.assertEqual(s["lost_cases"]["no_correct_sample"], [["b", "x"]])
        self.assertEqual(s["raw_chosen_counts"]["lost"], 3)

    def test_reject(self):
        for rows in (
            [],
            [row(), row()],
            [dict(row(), after={"grades": [True], "chosen": 0})],
            [dict(row(), after={"grades": [1] * 4, "chosen": 0})],
            [dict(row(), after={"grades": [True] * 4, "chosen": -1})],
            [dict(row(), extra=3)],
        ):
            with self.assertRaises(ValueError):
                audit(rows)


class Energy(unittest.TestCase):
    def test_mass(self):
        score = Support([(0, 0), (4, 0)]).score([3, 1], (0, 0))
        self.assertEqual(
            (
                score.energy,
                score.mean_miss,
                score.expected_distance,
                score.spread_credit,
            ),
            (0.25, 1, 1, 0.75),
        )
        self.assertEqual(
            score, Support([(4, 0), (0, 0), (0, 0)]).score([1, 1, 2], (0, 0))
        )
        self.assertEqual(Support([(0, 0)]).score([1], (3, 4)).energy, 5)

    def test_ties_and_extremes(self):
        s = Support([(0,), (-2,), (2,)])
        self.assertEqual(s.radius([1e308] * 3, (0,), 0.5), 2)
        for weights in ([0, 0, 0], [1, -1, 1], [1, 2], [1, 2, float("nan")]):
            with self.assertRaises(ValueError):
                s.score(weights, (0,))

    def test_same_mean_different_dependence(self):
        def energy(sign):
            return Support([(1, sign), (-1, -sign)]).score([1, 1], (1, 1))

        self.assertEqual(energy(1).mean_miss, energy(-1).mean_miss)
        self.assertLess(energy(1).energy, energy(-1).energy)


def test_selector_does_not_change_pool_or_use_target():
    from experiments.scaling_lab.attempts import sample

    draws = [0.05, 0.80, 0.90]
    vote = sample([1, 0], draws, 0)
    rank = sample([1, 0], draws, 0, True)
    assert vote["grades"] == rank["grades"]
    assert vote["chosen"] == 1
    assert rank["chosen"] == sample([1, 0], draws, 1, True)["chosen"] == 0
