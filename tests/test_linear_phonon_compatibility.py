import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core import field1D
from core.hessian import HessianNUFFTCoupling, generate_hessian_matrix
from core.hkpm import NaiveHKPM
from core.linear_phonon import LinearPhononChain
from core.projector import UnityProjectorCPU
from core.symplectic import symplecticJ


class LinearPhononCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.chain = LinearPhononChain(
            7., 9., 11., 4, [1., 2., 3.], [.5, .7, .9, 1.1],
            [1., 2., 3., 4.], 12,
        )

    def test_default_dense_hkpm_preserves_chain_frequencies(self):
        hessian = self.chain.get_hessian('matrix', dtype=np.complex128)
        J = symplecticJ(N=8, dtype=np.complex128)
        result = NaiveHKPM(hessian, J, UnityProjectorCPU(dim=8), None)
        np.testing.assert_allclose(result.rootK @ result.rootK, hessian, atol=1e-12)
        expected = np.sort(np.linalg.eigvals(1j * (J @ hessian)).real)
        actual = np.linalg.eigvalsh(result.Hw) / result.Hw_scalar.real
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        with self.assertRaisesRegex(Exception, "Only 'exact'"):
            NaiveHKPM(hessian, J, UnityProjectorCPU(dim=8), None, rootK='cholesky')

    def test_coupling_matches_dense_with_direct_fourier_sum(self):
        def direct_sum(source, values, target, isign, **kwargs):
            return values @ np.exp(isign * 1j * np.outer(source, target))

        with patch.object(field1D, 'finufft', SimpleNamespace(nufft1d3=direct_sum)):
            self._check_fields_match_dense_coupling()

    @unittest.skipIf(field1D.finufft is None, 'finufft is not installed')
    def test_nufft_fields_match_dense_coupling(self):
        self._check_fields_match_dense_coupling()

    def _check_fields_match_dense_coupling(self):
        rng = np.random.default_rng(17)
        for cls in (field1D.WaveGuide, field1D.FabryPerotCavity):
            for dtype, tolerance in ((np.complex64, 2e-5), (np.complex128, 1e-10)):
                with self.subTest(field=cls.__name__, dtype=dtype):
                    field = cls(
                        7., 9., 11., np.array([[np.pi / 7, np.pi / 9]]),
                        2 * np.pi / 11 * np.arange(-1, 2), ignore_V=True,
                        nufft_nthreads=1, nufft_eps=1e-6 if dtype == np.complex64 else 1e-12,
                        dtype=dtype,
                    )
                    geometry = field1D.WaveGuide._as_rxy_matrix(
                        self.chain.Rxy, dtype=field.real_dtype,
                    )
                    self.assertEqual(geometry.dtype, field.real_dtype)
                    matrix = generate_hessian_matrix(self.chain, field, .3, dtype=dtype)
                    operator = HessianNUFFTCoupling(self.chain, field, .3, dtype=dtype)
                    vectors = (rng.normal(size=(len(matrix), 3))
                               + 1j * rng.normal(size=(len(matrix), 3))).astype(dtype)
                    np.testing.assert_allclose(
                        operator @ vectors, matrix @ vectors, rtol=tolerance, atol=tolerance,
                    )
                    np.testing.assert_allclose(
                        operator @ vectors[:, 0], matrix @ vectors[:, 0],
                        rtol=tolerance, atol=tolerance,
                    )


if __name__ == '__main__':
    unittest.main()
