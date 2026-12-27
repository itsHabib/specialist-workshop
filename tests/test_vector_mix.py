import unittest

from workshop.vector_mix import VectorPair, calibrate


class MixTest(unittest.TestCase):
    def test_intermediate_beats_both(self):
        case = VectorPair("a", (0, 0), (0, 16), (3, 4))
        m = calibrate([case], margin=1)
        self.assertEqual(m.weight, 0.25)
        self.assertEqual(m.predict(case.primary, case.specialist), (0, 4))
        self.assertEqual(m.blended_loss, 3)
        self.assertEqual(calibrate([case], margin=2).weight, 0)

    def test_flat_and_unequal_groups(self):
        a, b, c = [VectorPair(k, (0,), (4,), (v,)) for k, v in zip("abc", [4, 0, 1])]
        self.assertEqual(calibrate([a] * 4 + [b], margin=0).optimum, 0)
        self.assertEqual(calibrate([a] * 4 + [b, c], margin=0).optimum, 0.25)
        self.assertEqual(calibrate([a], margin=0).weight, 1)

    def test_guard(self):
        with self.assertRaises(ValueError):
            calibrate([VectorPair("g", (0,), (2,), (0, 1))], margin=0)
        with self.assertRaises(ValueError):
            calibrate([], margin=0)
