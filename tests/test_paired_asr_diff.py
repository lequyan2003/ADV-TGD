"""Run from the project root: python -m unittest tests.test_paired_asr_diff"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import paired_asr_diff as pd  # noqa: E402


class PairedAsrDiffTest(unittest.TestCase):
    def test_wilson_interval_of_half(self):
        low, high = pd.wilson(50, 100)
        self.assertAlmostEqual(low, 40.38, places=1)
        self.assertAlmostEqual(high, 59.62, places=1)

    def test_paired_difference_counts_and_sign(self):
        a = {"p1": True, "p2": False, "p3": False, "p4": True}
        b = {"p1": True, "p2": True, "p3": True, "p4": False}
        diff, (low, high), only_b, only_a = pd.paired_diff(a, b)
        self.assertEqual((only_b, only_a), (2, 1))
        self.assertAlmostEqual(diff, 25.0)
        self.assertLessEqual(low, diff)
        self.assertGreaterEqual(high, diff)

    def test_identical_runs_have_zero_interval(self):
        a = {"p1": True, "p2": False}
        self.assertEqual(pd.paired_diff(a, dict(a))[:2], (0.0, (0.0, 0.0)))

    def test_bad_spec_is_rejected(self):
        with self.assertRaises(Exception):
            pd.parse_spec("nocolon")


if __name__ == "__main__":
    unittest.main()
