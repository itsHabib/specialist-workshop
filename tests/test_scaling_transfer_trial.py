import unittest
from unittest.mock import patch

from workshop import transfer_trial as w


class WorkshopTests(unittest.TestCase):
    def test_analytical_gradient_matches_finite_differences(self):
        weights = [0.013 * (i + 1) for i in range(20)]
        edges = (
            (1, -7, 9, 15, -1, 7),
            (-9, 15, 7, 1, 9, -7),
            (7, 1, -15, -9, 7, 1),
        )
        eps = 1e-6

        for task in (0, 1):
            q = w.Query(task, edges, -1)
            _, gradient = w.forward(weights, q, True)

            for i in range(20):
                plus, minus = weights.copy(), weights.copy()
                plus[i] += eps
                minus[i] -= eps
                numerical = (w.forward(plus, q)[0] - w.forward(minus, q)[0]) / (2 * eps)

                self.assertAlmostEqual(
                    gradient[i],
                    numerical,
                    places=6,
                    msg=f"task={task}, parameter={i}",
                )

    def test_real_update_learns_without_cue_gradient(self):
        edges = ((7, 7, 7, 7, 7, 7),)
        batch = tuple((w.Query(0, edges, h), 1) for h in (-1, 1))
        before = w.WIRE.pack(0.0, 0.0, *([0.05] * 18))
        after = w.learn(before, 123, (batch,))

        def loss(state):
            predict = w.load(state)
            return sum((predict(q) - y) ** 2 for q, y in batch)

        self.assertNotEqual(before, after)
        self.assertLess(loss(after), loss(before))
        # Paired cues cancel, so improvement must come from the learned trunk.
        self.assertAlmostEqual(w.WIRE.unpack(after)[0], 0.0)

    def test_arms_have_matched_inputs_and_equal_budget(self):
        programs = {a: w.batches(91, a, 4) for a in w.ARMS}

        for step in range(4):
            b = {a: program[step] for a, program in programs.items()}
            ref = b["pair"]

            self.assertEqual(len(ref), 4 * w.G)
            for arm, batch in b.items():
                self.assertEqual(
                    [q.edges for q, _ in batch],
                    [q.edges for q, _ in ref],
                )

            for j in range(0, len(ref), 4):
                y = ref[j][1]
                self.assertEqual(y, w.truth(0, ref[j][0].edges))
                self.assertEqual(
                    [(q.cue, label) for q, label in ref[j : j + 2]],
                    [(-1, y), (1, y)],
                )
                self.assertEqual([q.cue for q, _ in b["biased"][j : j + 2]], [y, y])
                self.assertEqual(b["sham"][j][1], ref[(j + 4) % len(ref)][1])
                self.assertEqual(b["coin"][j], b["coin"][j + 1])

                for arm in ("biased", "coin", "sham"):
                    self.assertEqual(b[arm][j + 2 : j + 4], ref[j + 2 : j + 4])

                self.assertTrue(all(q.task == 0 for q, _ in b["solo"][j : j + 4]))

    def test_disjoint_support_and_content_counterfactuals(self):
        with patch.object(w, "BLOCKS", 3):
            panel = list(w.heldout(812, 0))
            self.assertEqual(panel, list(w.heldout(812, 0)))
            self.assertNotEqual(panel, list(w.heldout(812, 1)))
            self.assertNotEqual(panel, list(w.heldout(813, 0)))

        self.assertEqual(
            {(f, len(edges)) for f, edges in panel},
            {("chain", 7), ("grid", 9), ("cross", 11)},
        )

        train_magnitudes = {abs(x) for x in w.TRAIN_VALUES}

        for (f, edges), (mf, mirror) in zip(panel[::2], panel[1::2]):
            self.assertEqual(f, mf)
            self.assertTrue(
                train_magnitudes.isdisjoint(abs(v) for edge in edges for v in edge)
            )
            for task in (0, 1):
                self.assertEqual(w.truth(task, edges), -w.truth(task, mirror))

    def test_scorer_has_no_label_or_agreement_channel(self):
        self.assertEqual(w.Query._fields, ("task", "edges", "cue"))

        for last in (1, -1):
            edges = ((1, 1, 1, last, last, last),)
            seen = []

            def scorer(q, seen=seen):
                seen.append((q.task, q.cue))
                return q.cue

            m = w.measure(scorer, edges)
            self.assertEqual(seen, [(0, -1), (0, 1), (1, -1), (1, 1)])
            self.assertTrue(m["A"])
            self.assertFalse(m["R"])
            self.assertFalse(m["B"])
            self.assertFalse(m["P"])

        with self.assertRaises(ValueError):
            w.measure(lambda q: float("nan"), edges)

    def test_freeze_boundary_reproducibility_and_common_forks(self):
        calls = []

        def record(start, seed, steps):
            result = w.learn(start, seed, steps)
            calls.append((start, seed, len(steps), result))
            return result

        traced = w.TINY._replace(train=record)

        with patch.multiple(w, RUNS=2, WARM=24, POST=3, BLOCKS=3):
            # Training must succeed even if held-out generation is forbidden.
            with patch.object(
                w, "heldout", side_effect=AssertionError("early evaluation")
            ):
                blob = w.fit(71, traced)
                self.assertEqual(blob, w.fit(71))

            stride = 1 + len(w.ARMS)
            self.assertEqual(len(calls), 2 * stride)
            self.assertNotEqual(calls[0][1], calls[stride][1])

            for i in range(0, len(calls), stride):
                warm = calls[i]
                forks = calls[i + 1 : i + stride]

                self.assertIsNone(warm[0])
                self.assertEqual(warm[2], w.WARM)
                self.assertEqual({x[0] for x in forks}, {warm[3]})
                self.assertEqual({x[2] for x in forks}, {w.POST})
                self.assertEqual(len({x[1] for x in forks}), 1)

            readonly = w.TINY._replace(
                train=lambda *args: self.fail("training during audit")
            )

            with patch.object(
                w, "batches", side_effect=AssertionError("audit used training")
            ):
                rows = w.audit(blob, 92, readonly, pin=w.fingerprint(blob))
                self.assertEqual(
                    rows, w.audit(blob, 92, readonly, pin=w.fingerprint(blob))
                )

                with self.assertRaises(ValueError):
                    w.audit(blob, 71, readonly, pin=w.fingerprint(blob))

            for row in rows:
                self.assertEqual(row["exact.B"], 1.0)
                self.assertEqual(row["exact.P"], 1.0)
                self.assertEqual(row["cue.A"], 1.0)
                self.assertEqual(row["cue.R"], 0.0)
                self.assertEqual(row["cue.M"], 0.5)

    def test_bootstrap_preserves_pairing(self):
        # Absolute performance varies, but within-run differences are constant.
        rows = [{"x": 0.50, "y": 0.25}, {"x": 1.0, "y": 0.75}]
        samples = [(0, 0), (0, 1), (1, 1)]
        self.assertEqual(
            w.interval(rows, samples, "x", "y"),
            (0.25, 0.25, 0.25),
        )

    def test_spending_policy_fails_closed(self):
        # Fabricated statistics for testing the decision logic only.
        row = {f"{a}.{k}": 1.0 for a in w.MODELS for k in w.COLUMNS}
        for a in ("base", "biased", "cue"):
            row[f"{a}.R"] = 0.0
            row[f"{a}.B"] = 0.0
            row[f"{a}.M"] = 0.5

        row.update({"cue.P": 0.0, "sham.M": 0.5, "sham.B": 0.5})

        with patch.object(w, "BOOT", 80):
            rows = [row.copy() for _ in range(w.RUNS)]
            self.assertIn("NEXT: PILOT", w.report(rows, 5))

            for metric, bad_value in (
                ("pair.P", 0.4),  # Catastrophic forgetting
                ("pair.grid", 0.5),  # Failure in one unseen family
                ("sham.M", 0.9),  # Invalid negative control
                ("exact.B", 0.8),  # Broken exact comparator
                ("base.M", 0.99),  # Cheap shortcut removal suffices
            ):
                bad = [r.copy() for r in rows]
                for r in bad:
                    r[metric] = bad_value
                self.assertIn("NEXT: STOP", w.report(bad, 5))


if __name__ == "__main__":
    unittest.main()


def test_external_versions_and_pin_checked_before_loading(tmp_path):
    import pytest

    init = tmp_path / "initial.bin"
    trainer = tmp_path / "trainer.py"
    init.write_bytes(b"initial")
    trainer.write_bytes(b"trainer")
    adapter = w.TINY._replace(initializer=init, trainer=trainer)
    with patch.multiple(w, RUNS=1, WARM=24, POST=1, BLOCKS=1):
        blob = w.fit(71, adapter)
        pin = w.fingerprint(blob)
        assert len(w.audit(blob, 92, adapter, pin=pin)) == 1
        with patch.object(w, "heldout", side_effect=AssertionError("early audit")):
            with pytest.raises(ValueError, match="changed archive"):
                w.audit(blob + b" ", 92, adapter, pin=pin)
            for path in (init, trainer):
                original = path.read_bytes()
                path.write_bytes(original + b" changed")
                with pytest.raises(ValueError, match="adapter mismatch"):
                    w.audit(blob, 92, adapter, pin=pin)
                path.write_bytes(original)

        def change_trainer(*args):
            trainer.write_bytes(b"changed")
            return w.learn(*args)

        with pytest.raises(ValueError, match="changed during fit"):
            w.fit(71, adapter._replace(train=change_trainer))
