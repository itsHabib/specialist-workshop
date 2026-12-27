import unittest

from workshop.selector import Comparison, fit_selector


def row(key, feature, delta):
    return Comparison(
        key, (feature,), max(0, delta), max(0, -delta), frozenset({"other"})
    )


class SelectorTests(unittest.TestCase):
    def test_known_solution(self):
        # With X = +/-1, y = +/-2, squared error plus slope^2 has slope 1.
        head = fit_selector([row("a", -1, -2), row("b", 1, 2)], penalty=1, margin=1)
        self.assertAlmostEqual(head.intercept, 0)
        self.assertAlmostEqual(head.weights[0], 1)
        self.assertFalse(head.use_specialist([1]))
        self.assertTrue(head.use_specialist([2]))
        self.assertEqual(head.gain([500]), 3)

    def test_duplication_does_not_change_the_unit(self):
        a, b = row("a", 0, 2), row("b", 0, -4)
        head = fit_selector([a] * 10 + [b], penalty=0.1, margin=0)
        self.assertAlmostEqual(head.gain([0]), -1)
        self.assertFalse(head.use_specialist([0]))

    def test_leakage_and_bad_values(self):
        ok = row("a", 1, 1)
        for bad in (
            row("other", 1, 1),
            row("b", float("nan"), -1),
            row("b", 1, float("inf")),
            Comparison("b", (1, 2), 0, 1, frozenset({"a"})),
            Comparison("b", (1,), 0, 1, frozenset()),
        ):
            with self.assertRaises(ValueError):
                fit_selector([ok, bad], penalty=1, margin=0)
        for penalty, margin in [(0, 0), (1, -1), (1, True)]:
            with self.assertRaises(ValueError):
                fit_selector([ok, row("b", -1, 0)], penalty=penalty, margin=margin)

    def test_redundant_features(self):
        rows = [
            Comparison(str(i), (i, i, 1), i, 0, frozenset({"train"})) for i in range(5)
        ]
        head = fit_selector(rows, penalty=0.1, margin=0)
        self.assertAlmostEqual(head.weights[0], head.weights[1])
        self.assertEqual(head.weights[2], 0)
        with self.assertRaises(ValueError):
            head.gain([1])

    def test_fit_rows_are_an_optimistic_exam(self):
        # Identical fixed predictors in every fold. Only the selector is fitted.
        folds = [
            range(13),
            range(13, 26),
            range(26, 39),
            range(39, 53),
            range(53, 67),
        ]

        def samples(i):
            sign = 1 if i < 39 else -1
            for x in (-1, 1):
                yield Comparison(
                    str(i),
                    (x,),
                    int(sign * x > 0),
                    int(sign * x < 0),
                    frozenset({"independent"}),
                )

        def fit(excluded):
            return fit_selector(
                [s for i in range(67) if i not in excluded for s in samples(i)],
                penalty=1,
                margin=0.05,
            )

        def loss(head, ids):
            return sum(
                s.specialist_loss if head.use_specialist(s.features) else s.primary_loss
                for i in ids
                for s in samples(i)
            )

        full = fit([])
        self.assertAlmostEqual(full.weights[0], 11 / 134)
        self.assertEqual(loss(full, range(67)), 56)
        self.assertEqual(sum(loss(fit(group), group) for group in folds), 95)
