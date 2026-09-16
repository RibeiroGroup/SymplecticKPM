import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from core.benzene_iodine import EnsembleBenzeneIodine, read_gaussian_out, GAUSSIAN_OUTPUT_PATHS
from core import constant as CONST
from core.hessian import get_qf


class TestBenzeneIodine(unittest.TestCase):
    def make(self, **kwargs):
        options = dict(dimensions=[7000, 9000, 11000],
                       compositions={'B': 2, 'I': 1, 'BI': 3}, random_seed=0)
        options.update(kwargs)
        return EnsembleBenzeneIodine(**options)

    def test_bundled_species_and_units(self):
        m = self.make()
        for spec, n in [('B', 30), ('I', 1), ('BI', 36)]:
            raw = read_gaussian_out(GAUSSIAN_OUTPUT_PATHS[spec])
            self.assertEqual(len(raw['frequency']), n)
            self.assertLess(raw['energy'], 0)
            np.testing.assert_allclose(CONST.to_cm(m.data[spec]['frequency']), raw['frequency'])
            np.testing.assert_allclose(m.data[spec]['reduced_mass'], CONST.convert_mass(raw['reduced_mass']))
        np.testing.assert_array_equal(m.data['I']['dipole_moment'], np.zeros((1, 3)))
        self.assertEqual(m.N_molecule, 6)
        self.assertEqual(m.N_active, 5)
        self.assertGreater(m.get_molar(), 0)

    def test_rotations_layout_and_seed(self):
        m, other = self.make(), self.make()
        np.testing.assert_array_equal(m.R, other.R)
        np.testing.assert_array_equal(m.u, other.u)
        np.testing.assert_allclose(m.scaled_to_original_positions(m.scaled_atom_positions()), m.R)
        np.testing.assert_allclose(np.linalg.det(m.rotation_matrices), 1)
        np.testing.assert_allclose(np.linalg.norm(m.u, axis=1), 1)
        raw = m.get_all_sites_active_modes_property('dipole_moment', rotate=False)
        np.testing.assert_allclose(np.linalg.norm(raw, axis=1), m.dipole_moments)
        for i in range(m.N_molecule):
            mask = m.oscillator_molecule == i
            np.testing.assert_allclose(m.dipole_vectors[mask] @ m.dipole_vectors[mask].T,
                                       raw[mask] @ raw[mask].T, atol=1e-15)
        plane = self.make(x_coordinate=3500)
        np.testing.assert_array_equal(plane.R[:, 0], 3500)

    def test_hessian_and_cavity_interface(self):
        from core.field2D import FabryPerotCavity
        for dtype in (np.complex64, np.complex128):
            m = self.make(dtype=dtype, active_frequency=3105, frequency_span=10)
            dense = m.get_hessian('matrix')
            op = m.get_hessian('operator')
            self.assertEqual(dense.dtype, dtype)
            X = np.random.default_rng(2).normal(size=(2 * len(m), 3)).astype(dtype)
            np.testing.assert_allclose(op @ X, dense @ X, rtol=1e-6)
            expected = np.sort(np.tile(m.frequencies, 2))
            n = len(m)
            J = np.block([[np.zeros((n, n)), np.eye(n)], [-np.eye(n), np.zeros((n, n))]])
            np.testing.assert_allclose(np.sort(np.abs(np.linalg.eigvals(J @ dense))), expected, rtol=1e-6)
            field = FabryPerotCavity(Lx=m.Lx, Ly=m.Ly, Lz=m.Lz,
                                    kx=np.array([np.pi / m.Lx]), kyz=np.array([[0., 0.]]))
            self.assertEqual(get_qf(m, field).shape, (2, len(m)))

    def test_empty_active_selection_and_validation(self):
        m = self.make(active_frequency=1e6)
        self.assertEqual(len(m), 0)
        self.assertEqual(m.u.shape, (0, 3))
        self.assertEqual(m.get_hessian('matrix').shape, (0, 0))
        m = self.make(compositions={'I': 2})
        self.assertEqual(len(m), 0)
        self.assertEqual(m.get_property('I', 'frequency', False).shape, (1,))
        for kwargs in ({'compositions': {'B': 1.5}}, {'dimensions': [1, 2, np.nan]},
                       {'x_coordinate': -1}, {'frequency_span': -1}):
            with self.assertRaises(ValueError):
                self.make(**kwargs)


if __name__ == '__main__':
    unittest.main()
