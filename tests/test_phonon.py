import unittest

import numpy as np

from core.phonon import Phonon2D
from core import field2D
from core.hessian import generate_hessian_matrix, HessianDenseCoupling, HessianNUFFTCoupling
from core.hkpm import NaiveHKPM, LanczosHKPM
from core.projector import UnityProjectorCPU
from core.symplectic import symplecticJ


class Phonon2DTests(unittest.TestCase):
    def make_grid(self, **kwargs):
        args = dict(Lx=7., Ly=9., Lz=11., Ny=3, Nz=4,
                    spring_constants=2., pinning=.5, masses=1.5, random_seed=17)
        args.update(kwargs)
        return Phonon2D(**args)

    def test_geometry_order_padding_and_dipoles(self):
        p = self.make_grid(padding=(1., 2.), x_coordinate=2.)
        R = p.atom_positions().reshape(3, 4, 3)
        np.testing.assert_allclose(R[..., 0], 2.)
        np.testing.assert_allclose(R[:, :, 1], np.broadcast_to(p.Ry[:, None], (3, 4)))
        np.testing.assert_allclose(R[:, :, 2], np.broadcast_to(p.Rz, (3, 4)))
        np.testing.assert_allclose(np.diff(p.Ry), p.atoms_spacing[0])
        np.testing.assert_allclose(np.diff(p.Rz), p.atoms_spacing[1])
        self.assertAlmostEqual(p.Ry[0], p.Ly - p.Ry[-1])
        self.assertAlmostEqual(p.Rz[0], p.Lz - p.Rz[-1])
        np.testing.assert_allclose(
            p.scaled_atom_positions(),
            (p.atom_positions() - p.dimensions / 2) * 2 * np.pi / (p.dimensions * (1 + 1e-12)),
        )
        np.testing.assert_allclose(np.linalg.norm(p.u, axis=1), 1.)
        np.testing.assert_array_equal(p.u[:, 2], 0.)
        p3 = self.make_grid(xy_dipole=False)
        self.assertTrue(np.any(p3.u[:, 2] != 0))

    def test_open_grid_spectrum_and_neighbors(self):
        p = self.make_grid(pinning=0.)
        K = p.get_hessian('matrix').real[:len(p), :len(p)]
        np.testing.assert_allclose(K @ np.ones(len(p)), 0., atol=1e-14)
        self.assertEqual(np.count_nonzero(K[0] < 0), 2)
        self.assertEqual(np.count_nonzero(K[5] < 0), 4)
        expected = sorted(
            4 * (1 - np.cos(np.pi * y / p.Ny)) + 4 * (1 - np.cos(np.pi * z / p.Nz))
            for y in range(p.Ny) for z in range(p.Nz)
        )
        np.testing.assert_allclose(np.linalg.eigvalsh(K), expected, atol=1e-13)

    def test_energy_and_operator_actions(self):
        rng = np.random.default_rng(42)
        p = self.make_grid(
            spring_constants={'y': rng.uniform(.1, 3, (2, 4)),
                              'z': rng.uniform(.1, 3, (3, 3))},
            masses=rng.uniform(.5, 2, (3, 4)), pinning=rng.uniform(0, 1, 12),
        )
        q, momentum = rng.normal(size=(2, 12))
        q_grid = q.reshape(3, 4)
        energy = .5 * (np.sum(momentum**2 / p.masses) + np.sum(p.pinning * q**2)
                       + np.sum(p.spring_constants_y * np.diff(q_grid, axis=0)**2)
                       + np.sum(p.spring_constants_z * np.diff(q_grid, axis=1)**2))
        vector = np.r_[q, momentum]
        H = p.get_hessian('matrix')
        self.assertAlmostEqual((.5 * vector @ H @ vector).real, energy)
        for dtype, tol in ((np.float64, 1e-12), (np.complex128, 1e-12), (np.complex64, 2e-6)):
            op = p.get_hessian('operator', dtype=dtype)
            matrix = p.get_hessian('matrix', dtype=dtype)
            X = rng.normal(size=(24, 3)) + 1j * rng.normal(size=(24, 3))
            for actual, expected in ((op @ X, matrix @ X),
                                     (op @ X[:, 0], matrix @ X[:, 0]),
                                     (op @ X[:, :1], matrix @ X[:, :1]),
                                     (op.H @ X, matrix.conj().T @ X)):
                np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)

    def test_gamma_reproducibility_and_input_validation(self):
        a = self.make_grid(spring_constants={'alpha': 2., 'theta': .4})
        b = self.make_grid(spring_constants={'alpha': 2., 'theta': .4})
        np.testing.assert_array_equal(a.spring_constants, b.spring_constants)
        np.testing.assert_array_equal(a.u, b.u)
        for kwargs in (dict(masses=0), dict(masses=np.inf), dict(pinning=-1),
                       dict(Ny=2.5), dict(Nz=True), dict(padding=11),
                       dict(x_coordinate=8), dict(spring_constants={'y': 1}),
                       dict(spring_constants=np.ones(3)),
                       dict(spring_constants={'alpha': 0, 'theta': 1})):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.make_grid(**kwargs)

    def test_hkpm_compatibility(self):
        p = self.make_grid(Ny=2, Nz=2)
        H = p.get_hessian('matrix')
        J = symplecticJ(N=8, dtype=np.complex128)
        P = UnityProjectorCPU(dim=8)
        dense = NaiveHKPM(H, J, P, None)
        lanczos = LanczosHKPM(p.get_hessian('operator'), J, P, None,
                              lanczos_deg=8, dtype=np.complex128)
        np.testing.assert_allclose(dense.compute_moment(6, 4).moments,
                                   lanczos.compute_moment(6, 4).moments,
                                   rtol=2e-5, atol=2e-5)

    @unittest.skipIf(field2D.finufft is None, 'FINUFFT not installed')
    def test_field2d_coupling_matches_dense(self):
        rng = np.random.default_rng(1)
        for dtype, tol in ((np.complex128, 1e-9), (np.complex64, 1e-3)):
            with self.subTest(dtype=dtype):
                p = self.make_grid(dtype=dtype)
                f = field2D.FabryPerotCavity(
                    p.Lx, p.Ly, p.Lz, np.array([np.pi / p.Lx]),
                    np.array([[0., 0.], [2 * np.pi / p.Ly, 0.],
                              [0., 2 * np.pi / p.Lz], [-2 * np.pi / p.Ly, 2 * np.pi / p.Lz]]),
                    ignore_V=True, nufft_nthreads=1,
                    nufft_eps=1e-6 if dtype == np.complex64 else 1e-12, dtype=dtype,
                )
                g = np.linspace(.1, .3, len(p))
                matrix = generate_hessian_matrix(p, f, g, dtype=dtype)
                X = (rng.normal(size=(len(matrix), 3))
                     + 1j * rng.normal(size=(len(matrix), 3))).astype(dtype)
                for cls in (HessianDenseCoupling, HessianNUFFTCoupling):
                    op = cls(p, f, g, dtype=dtype)
                    np.testing.assert_allclose(op @ X, matrix @ X, rtol=tol, atol=tol)


if __name__ == '__main__':
    unittest.main()
