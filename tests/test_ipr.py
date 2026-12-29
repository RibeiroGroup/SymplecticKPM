"""Statistical checks for the independent-probe participation estimator."""

import unittest

import numpy as np


class TestIPR(unittest.TestCase):
    def test_cross_product_removes_single_set_square_bias(self):
        # Enumerate all Rademacher probes and all independent A/B pairs.
        matrix = np.array([[1.0, 0.5], [0.5, 2.0]])
        probes = np.array([[-1., -1., 1., 1.], [-1., 1., -1., 1.]])
        local_estimates = probes * (matrix @ probes)
        exact_squared_density = np.diag(matrix) ** 2
        np.testing.assert_allclose(
            np.mean(local_estimates ** 2, axis=1),
            exact_squared_density + 0.25,
        )
        cross_products = local_estimates[:, :, None] * local_estimates[:, None, :]
        np.testing.assert_allclose(
            np.mean(cross_products, axis=(1, 2)), exact_squared_density,
        )


if __name__ == "__main__":
    unittest.main()
