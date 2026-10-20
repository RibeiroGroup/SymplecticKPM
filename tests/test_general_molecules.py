import unittest

import numpy as np

from test_hessian_consistency import _build_realistic_system
from core import constant as CONST
from core.field2D import FabryPerotCavity
from core.general_molecules import GeneralMolecularEnsemble
from core.hessian import HessianNUFFTCoupling, generate_hessian_matrix


class GeneralMoleculesTest(unittest.TestCase):
    def build(self, dtype=np.complex128, **overrides):
        params = dict(dimensions=[7000, 9000, 11000],
                      frequencies=[[1900, 1950, 2000], [1980, 2010, 2050]],
                      dipole_moment=1, population=3, mass=6.86,
                      x_coordinates=[5000, 2000], random_seed=17, dtype=dtype)
        params.update(overrides)
        return GeneralMolecularEnsemble(**params)

    def test_geometry_units_and_reproducibility(self):
        matter = self.build()
        self.assertEqual(len(matter), 6)
        R = matter.atom_positions().reshape(2, 3, 3)
        np.testing.assert_allclose(R[0, :, 1:], R[1, :, 1:])
        np.testing.assert_allclose(R[:, :, 0], [[5000]*3, [2000]*3])
        np.testing.assert_allclose(CONST.to_cm(matter.frequencies), matter.frequencies_cm.ravel())
        np.testing.assert_allclose(matter.masses, CONST.convert_mass(6.86))
        np.testing.assert_allclose(matter.dipole_moments, 0.3934302695, rtol=1e-8)
        np.testing.assert_allclose(np.linalg.norm(matter.u, axis=1), 1)
        np.testing.assert_array_equal(matter.u, self.build().u)
        np.testing.assert_array_equal(matter.R, self.build().R)
        self.assertFalse(np.allclose(matter.u[:3], matter.u[3:]))

    def test_multilayer_nufft_matches_dense(self):
        for dtype, tolerance in [(np.complex128, 1e-9), (np.complex64, 2e-4)]:
            with self.subTest(dtype=dtype):
                matter = self.build(dtype)
                _, field = _build_realistic_system(FabryPerotCavity, dtype)
                g = np.linspace(0.001, 0.003, len(matter))
                dense = generate_hessian_matrix(matter, field, g, dtype=dtype)
                operator = HessianNUFFTCoupling(matter, field, g, dtype=dtype)
                rng = np.random.default_rng(12)
                probes = (rng.normal(size=(len(dense), 2))
                          + 1j*rng.normal(size=(len(dense), 2))).astype(dtype)
                expected = dense @ probes
                actual = operator @ probes
                for a, b in zip(np.split(actual, [6, len(dense)//2, len(dense)//2+6]),
                                np.split(expected, [6, len(dense)//2, len(dense)//2+6])):
                    self.assertLessEqual(np.linalg.norm(a-b), tolerance*np.linalg.norm(b)+1e-12)

    def test_invalid_inputs(self):
        for kwargs in [dict(mass=0), dict(mass=[1]), dict(population=2.5),
                       dict(dipole_moment=-1), dict(x_coordinates=[2000, 2000]),
                       dict(x_coordinates=[-1, 2000]), dict(frequencies=[1900]*6),
                       dict(frequencies=[[0]*3]*2)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.build(**kwargs)


if __name__ == '__main__':
    unittest.main()
