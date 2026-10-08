import unittest

import numpy as np

from core.symplectic import full_williamson, full_williamson_optimized


class OptimizedWilliamsonTests(unittest.TestCase):
    def test_decomposition_and_precision(self):
        rng = np.random.default_rng(42)
        for dtype, tolerance in ((np.float32, 2e-5), (np.float64, 2e-12)):
            for n in (1, 3, 8):
                with self.subTest(dtype=dtype, n=n):
                    B = rng.normal(size=(2 * n, 2 * n)).astype(dtype)
                    H = B @ B.T + np.eye(2 * n, dtype=dtype)
                    original = H.copy()
                    D, S = full_williamson_optimized(H)
                    J = np.zeros_like(H)
                    J[:n, n:] = np.eye(n)
                    J[n:, :n] = -np.eye(n)
                    np.testing.assert_allclose(S @ D @ S.T, H,
                                               rtol=tolerance, atol=tolerance)
                    np.testing.assert_allclose(S.T @ J @ S, J,
                                               rtol=tolerance, atol=tolerance)
                    np.testing.assert_array_equal(H, original)
                    self.assertEqual(D.dtype, dtype)
                    self.assertEqual(S.dtype, dtype)
                    old_D, _ = full_williamson(H.astype(np.float64))
                    np.testing.assert_allclose(np.sort(np.diag(D)),
                                               np.sort(np.diag(old_D)),
                                               rtol=tolerance, atol=tolerance)

    def test_degenerate_frequencies(self):
        H = np.diag([1.0, 4.0, 9.0, 1.0, 0.25, 1.0 / 9])
        D, S = full_williamson_optimized(H)
        np.testing.assert_allclose(D, np.eye(6), atol=1e-14)
        np.testing.assert_allclose(S @ D @ S.T, H, atol=1e-14)

    def test_invalid_inputs(self):
        for H in (np.eye(3), np.ones((2, 4)), np.empty((0, 0)),
                  np.array([[1.0, 0.1], [0.0, 1.0]]),
                  np.eye(2, dtype=complex), np.diag([1.0, np.nan])):
            with self.subTest(H=H), self.assertRaises(ValueError):
                full_williamson_optimized(H)
        with self.assertRaises(np.linalg.LinAlgError):
            full_williamson_optimized(np.diag([1.0, -1.0]))


if __name__ == "__main__":
    unittest.main()
