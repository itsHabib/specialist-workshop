import unittest
from collections import defaultdict
from math import sqrt
from random import Random
from statistics import mean

from workshop.forecast_gate import Row, Spec, fit, score


def synthetic(tag, n, seed, *, shift=False, reverse=False):
    """Independent positions and noise; pre-cutoff regime flag."""
    rng = Random(seed)
    dx, dy = (0, 8) if shift else (4, 0)

    for g in range(n):
        active = (g % 4 != 0) if shift else (g % 7 < 3)
        for _ in range(1 + g % 4):
            x, y = rng.randrange(-100, 101), rng.randrange(-100, 101)
            frozen = (x, y)
            adapted = (x + dx, y + dy)
            other = (x - dx, y - dy)

            # Observation generated after the context and candidates.
            u, v = adapted if active != reverse else frozen
            noise = rng.choice((-1, 1))
            observed = (u + noise, v) if shift else (u, v + noise)

            yield Row(
                f"{tag}/{g}",
                (1 if active else -1,),
                {"base": frozen, "adapted": adapted, "other": other},
                observed,
            )


def simple(g, y):
    return Row(g, (), {"base": (0,), "alt": (2,)}, (y,))


class SelectorTests(unittest.TestCase):
    def test_named_schema_across_folds_and_prediction(self):
        fixed = {"base": (0,), "alt": (2,)}
        dev = [Row(g, (), fixed, (2,)) for g in range(16)]
        fixed.clear()
        p = fit(dev)
        self.assertEqual(p.names, ("base", "alt"))
        swapped = {"alt": (2,), "base": (0,)}
        with self.assertRaises(ValueError):
            fit(dev + [Row(25, (), swapped, (2,))])
        with self.assertRaises(ValueError):
            p.decide((), swapped)
        with self.assertRaises(ValueError):
            score(p, [Row(25, (), {"base": (0,), "new": (2,)}, (2,))])
        for bad in [((0,), (2,)), {" ": (0,)}, {1: (0,)}]:
            with self.assertRaises(ValueError):
                Row(0, (), bad, (2,))
        with self.assertRaises(ValueError):
            fit(dev, build=lambda train: lambda x, fixed: {"base": (3,)})

        def build(train):
            names = ["third", "fourth"]
            if len(train) == len(dev):
                names.reverse()
            return lambda x, fixed: dict.fromkeys(names, (3,))

        fitted = fit(dev, build=build)
        with self.assertRaisesRegex(ValueError, "order"):
            fitted.decide((), dev[0].fixed)

    def test_fresh_transfer_negative_control_and_reversal(self):
        dev = tuple(synthetic("dev", 56, 101))
        grid = (Spec(), Spec(0, prior=2, margin=2.5))

        # Lock both policies before constructing the test observations.
        p = fit(dev, grid, seed=17)
        control = fit(dev, grid, seed=17, control_seed=123)

        self.assertEqual(p.constant, 0)
        self.assertIsNotNone(p.gate)
        self.assertEqual(p.gate.spec, grid[1])
        self.assertEqual(control.dev_loss, p.dev_loss)

        fresh = tuple(synthetic("fresh", 12, 202, shift=True))
        r = score(p, fresh, radius=1)
        m = r.mean

        self.assertEqual(len(r.by_group), 12)
        self.assertEqual(m["opportunity"], 0.75)
        self.assertEqual(m["best:1"], 0.75)
        self.assertEqual(m["use:1"], 0.75)
        self.assertEqual(m["regret"], 0)
        self.assertEqual(m["success"], 1)
        self.assertAlmostEqual(m["lift"], 0.75 * (sqrt(65) - 1))

        # Shuffled training loss blocks should destroy this association.
        null = score(control, fresh)
        self.assertEqual(null.mean["switch"], 0)
        self.assertLess(null.mean["lift0"], m["lift0"])

        # Same candidate coverage, but the conditional relationship flips.
        bad = score(
            p,
            synthetic("reversal", 12, 303, shift=True, reverse=True),
            radius=1,
        ).mean
        self.assertEqual(bad["covered"], 1)
        self.assertEqual(bad["success"], 0)
        self.assertEqual(bad["harmed"], 0.75)
        self.assertLess(bad["lift"], 0)
        self.assertAlmostEqual(bad["regret"], sqrt(65) - 1)

    def test_upstream_regeneration_and_nested_leakage_trap(self):
        events = []

        def build(train):
            # Example adaptation: estimate a group-balanced residual
            # correction using only the supplied training observations.
            residuals = defaultdict(list)
            for r in train:
                residuals[r.group].append(r.y[0] - r.fixed["base"][0])
            bias = mean(mean(v) for v in residuals.values())

            trained, predicted = set(residuals), set()
            events.append((trained, predicted))

            def extra(x, fixed):
                # Test-only position marker identifies the source group.
                # Do not use this marker to compute the correction.
                marker = int(fixed["base"][0])
                self.assertNotIn(marker, trained)
                predicted.add(marker)
                return {"adjusted": (fixed["base"][0] + bias,)}

            return extra

        def row(g, offset=3):
            # Arm 0 frozen, arm 1 fixed extrapolator, arm 2 regenerated.
            return Row(g, (0,), {"base": (g,), "alt": (g - 1,)}, (g + offset,))

        ids = set(range(24))
        dev = [row(g) for g in range(24) for _ in range(1 + g % 4)]
        p = fit(dev, (Spec(),), build=build, folds=4, seed=22)

        # Four inner fits + one outer fit, repeated four times,
        # followed by one full-development refit.
        self.assertEqual(len(events), 21)
        outer_coverage = set()

        for start in range(0, 20, 5):
            train, valid = events[start + 4]
            self.assertEqual(train | valid, ids)
            self.assertFalse(train & valid)
            self.assertFalse(outer_coverage & valid)
            outer_coverage.update(valid)

            inner_coverage = set()
            for inner_train, inner_valid in events[start : start + 4]:
                self.assertEqual(inner_train | inner_valid, train)
                self.assertFalse(inner_train & inner_valid)
                self.assertFalse(inner_coverage & inner_valid)
                self.assertFalse((inner_train | inner_valid) & valid)
                inner_coverage.update(inner_valid)
            self.assertEqual(inner_coverage, train)

        self.assertEqual(outer_coverage, ids)
        self.assertEqual(events[-1], (ids, set()))
        self.assertEqual(p.constant, 2)

        # Reject overlap before even predicting the non-overlapping row.
        with self.assertRaises(ValueError):
            score(p, [row(100), row(0)])
        self.assertFalse(events[-1][1])

        # Identical prediction inputs, conflicting downstream outcomes.
        # Both must receive precisely the same decision.
        r = score(p, [row(100), row(100, offset=0)])
        self.assertEqual(r.mean["use:2"], 1)
        self.assertEqual(r.mean["lift0"], 0)
        self.assertEqual(r.mean["regret"], 1.5)
        self.assertIsNone(r.se["lift"])
        self.assertEqual(len(events), 21)  # scoring did not refit anything

    def test_group_weighting_euclidean_loss_and_locked_constant(self):
        # Twelve one-target groups favor arm 0.
        # Eight four-target groups favor arm 1.
        # Both pooled-row weighting and squared loss would favor arm 1.
        dev = [
            Row(g, (), {"base": (0,), "alt": (10,)}, (0 if g < 12 else 100,))
            for g in range(20)
            for _ in range(1 if g < 12 else 4)
        ]
        p = fit(dev, (Spec(),))

        self.assertEqual(p.dev_loss, (40, 42))
        self.assertEqual(p.constant, 0)

        # Arm 1 wins on this holdout, but cannot become the comparator.
        r = score(p, [Row("new", (), {"base": (0,), "alt": (10,)}, (100,))])
        self.assertEqual(r.mean["constant"], 100)
        self.assertEqual(r.mean["best:1"], 1)
        self.assertEqual(r.mean["regret"], 10)

    def test_shrinkage_abstention_and_paired_metrics(self):
        dev = [simple(g, 2) for g in range(20)]
        p = fit(dev, (Spec(prior=1, margin=1.3),))
        cautious = fit(dev, (Spec(prior=16, margin=1.3),))

        self.assertEqual(p.decide((), {"base": (0,), "alt": (2,)})[0], 1)
        self.assertIsNone(cautious.gate)
        self.assertEqual(cautious.decide((), {"base": (0,), "alt": (2,)})[0], 0)

        # Even a confident learned switch cannot gain anything if the
        # two supplied candidate vectors are identical.
        self.assertEqual(p.decide((), {"base": (0,), "alt": (0,)})[0], 0)

        hold = [simple("a", 2) for _ in range(4)] + [simple("b", 0)]
        r = score(p, hold)

        self.assertEqual(r.by_group["a"]["lift0"], 2)
        self.assertEqual(r.by_group["b"]["lift0"], -2)
        self.assertEqual(r.mean["lift0"], 0)
        self.assertAlmostEqual(r.se["lift0"], 2)
        self.assertEqual(r.mean["lift"], 0)  # same as constant arm
        self.assertEqual(r.mean["regret"], 1)
        self.assertEqual(r.mean["opportunity"], 0.5)
        self.assertEqual(r.mean["switch"], 1)
        self.assertEqual(r.mean["harmed"], 0.5)

    def test_duplicate_targets_do_not_create_group_support(self):
        # Twelve apparently favorable rows, but only three groups.
        dev = [
            Row(g, (int(g < 3),), {"base": (0,), "alt": (2,)}, (2 if g < 3 else 0,))
            for g in range(20)
            for _ in range(4 if g < 3 else 1)
        ]
        p = fit(dev, (Spec(0),))
        self.assertIsNone(p.gate)

    def test_extreme_but_representable_distances(self):
        for scale in (1e-250, 1e308):
            with self.subTest(scale=scale):

                def row(g, scale=scale):
                    return Row(
                        g, (7,), {"base": (0, 0), "alt": (scale, scale)}, (scale, scale)
                    )

                p = fit([row(g) for g in range(16)], (Spec(),))
                r = score(p, [row(100)])
                self.assertAlmostEqual(r.mean["lift0"] / scale, sqrt(2))
                self.assertEqual(r.mean["regret"], 0)

        # The distance itself is outside representable float range.
        with self.assertRaises(ValueError):
            p.decide((7,), {"base": (1e308, 0), "alt": (-1e308, 0)})

    def test_invalid_inputs_and_candidate_schema_drift(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                Row(0, (bad,), {"base": (0,), "alt": (1,)}, (1,))
            with self.assertRaises(ValueError):
                Spec(z=bad)

        with self.assertRaises(ValueError):
            Row(0, (), {"base": (0,), "alt": (1, 2)}, (1,))
        with self.assertRaises(ValueError):
            Row(0, (), {"base": (0,), "alt": (1,)}, (1, 2))
        with self.assertRaises(ValueError):
            Spec(-1)
        with self.assertRaises(ValueError):
            fit([])

        dev = [simple(g, 2) for g in range(16)]
        p = fit(dev)
        with self.assertRaises(ValueError):
            p.decide((99,), {"base": (0,), "alt": (2,)})
        with self.assertRaises(ValueError):
            fit(dev, (Spec(99),))
        with self.assertRaises(ValueError):
            fit(dev, build=lambda train: lambda x, a: {"third": (0, 0)})

        varying = [
            Row(g, (g % 2,), {"base": (0,), "alt": (2,)}, (2,)) for g in range(16)
        ]
        with self.assertRaises(ValueError):
            fit(
                varying,
                build=lambda train: lambda x, a: {"third": (1,)} if x[0] else {},
            )


if __name__ == "__main__":
    unittest.main()
