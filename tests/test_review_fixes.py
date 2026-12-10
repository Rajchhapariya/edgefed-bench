"""Regression tests for the fixes made after the second code review (December 2026).

- Trimmed mean trims exactly f values per side, for any number of clients.
- The permutation test does not treat very small differences as ties.
- Report numbers round halves up, whatever float noise the mean carries.
- Quantizing an all-NaN update still gives zeros, as in the stored runs.
- Gaussian attacks refuse round counts at which the noise seed would repeat.
"""

import unittest

import numpy as np

from engine.aggregator import RobustAggregator
from engine.compression import encode
from engine.quantization import Int8Quantizer
from experiments import stats
from experiments.run_grid import execute_single_run


class TestTrimmedMeanK(unittest.TestCase):
    def test_trims_exactly_f_when_f_over_n_is_inexact(self):
        # (7 / 25) * 25 is 7.000000000000001 in floating point; k must still be 7.
        n, f = 25, 7
        values = [float(i * i) for i in range(n)]
        updates = [np.array([v], dtype=np.float32) for v in values]
        result = RobustAggregator.trimmed_mean(updates, num_byzantine=f)
        expected = np.mean(sorted(values)[f:n - f])
        self.assertAlmostEqual(float(result[0]), float(expected), places=3)

    def test_twenty_clients_unchanged(self):
        rng = np.random.default_rng(0)
        updates = [rng.normal(size=50).astype(np.float32) for _ in range(20)]
        for f in range(0, 10):
            stacked = np.sort(np.stack(updates), axis=0)
            expected = stacked[f:20 - f].mean(axis=0)
            result = RobustAggregator.trimmed_mean(updates, num_byzantine=f)
            np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-6)


class TestPermutationTolerance(unittest.TestCase):
    def test_tiny_differences_are_not_ties(self):
        res = stats.paired_comparison([1e-10, 2e-10, 3e-10, 4e-10], [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(res["p_perm"], 2 / 16)

    def test_all_zero_differences(self):
        res = stats.paired_comparison([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(res["p_perm"], 1.0)

    def test_accuracy_scale_example(self):
        # All five differences negative: only the observed pattern and its mirror reach it.
        res = stats.paired_comparison([84.1, 83.9, 84.0, 83.8, 84.2], [84.3, 84.0, 84.2, 84.1, 84.4])
        self.assertEqual(res["p_perm"], 2 / 32)


class TestFmtFixed(unittest.TestCase):
    def test_half_up_despite_float_noise(self):
        self.assertEqual(stats.fmt_fixed(37.334999999999994, 2), "37.34")
        self.assertEqual(stats.fmt_fixed(37.335, 2), "37.34")
        self.assertEqual(stats.fmt_fixed(0.0625, 3), "0.063")

    def test_sign_and_special_values(self):
        self.assertEqual(stats.fmt_fixed(-1.855, 2, True), "-1.86")
        self.assertEqual(stats.fmt_fixed(0.0, 2, True), "+0.00")
        self.assertEqual(stats.fmt_fixed(float("nan"), 2), "nan")


class TestNonFiniteQuantization(unittest.TestCase):
    def test_all_nan_update_becomes_zeros(self):
        arr = np.full(5, np.nan, dtype=np.float32)
        q, scale = Int8Quantizer.quantize(arr)
        self.assertTrue(np.all(q == 0))
        self.assertEqual(scale, 1.0)
        recon, _ = encode(arr, "INT4")
        self.assertTrue(np.all(recon == 0))


class TestGaussianRoundGuard(unittest.TestCase):
    def test_gaussian_with_100_rounds_is_refused(self):
        cfg = {"aggregator": "FedAvg", "attack": "Gaussian", "actual_f": 2, "assumed_f": 2,
               "wire_precision": "Float32", "seed": 0, "num_rounds": 100, "num_clients": 20}
        with self.assertRaises(ValueError):
            execute_single_run(cfg, None, None, None)


if __name__ == "__main__":
    unittest.main()
