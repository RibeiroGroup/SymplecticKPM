import unittest
from types import SimpleNamespace

import numpy as np
from numpy.polynomial.chebyshev import chebval

from core.hkpm import construct_approximator, jackson_kernel


class TestJacksonKernel(unittest.TestCase):
    def test_small_moment_counts(self):
        # Analytic values for M coefficients, indexed 0 through M - 1.
        for M, expected in [(1, [1]), (2, [1, 0]),
                            (3, [1, 0.5, 0]), (4, [1, np.sqrt(0.5), 0.25, 0])]:
            with self.subTest(M=M):
                np.testing.assert_allclose(jackson_kernel(M), expected, atol=1e-15)

    def test_nonpositive_moment_counts(self):
        for M in (0, -1):
            with self.subTest(M=M), self.assertRaises(ValueError):
                jackson_kernel(M)

    def test_unit_delta_normalization_and_positivity(self):
        for M in (64, 3000, 5000):
            with self.subTest(M=M):
                # Exact moments of a unit delta, independent of DeltaKernel.
                moments = np.cos(np.arange(M) * np.arccos(0.37))
                coefficients = jackson_kernel(M) * moments
                coefficients[1:] *= 2
                # Gauss-Chebyshev quadrature integrates rho(x) over (-1, 1).
                # It handles the endpoint weight without truncating the domain.
                angles = np.pi * (np.arange(2 * M) + 0.5) / (2 * M)
                numerator = chebval(np.cos(angles), coefficients)
                self.assertAlmostEqual(np.mean(numerator), 1.0, places=11)
                self.assertGreaterEqual(np.min(numerator), -1e-10)

    def test_reconstructed_unit_delta_has_no_negative_tails(self):
        moments = np.cos(np.arange(64) * np.arccos(0.37))
        result = construct_approximator(
            SimpleNamespace(moments=moments, Hw_scalar=1.0),
            grid_size=10001, eps_min=-0.999, eps_max=0.999,
        )
        self.assertGreaterEqual(np.min(result["rho_A"]), -1e-10)


if __name__ == "__main__":
    unittest.main()
