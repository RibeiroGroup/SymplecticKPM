import unittest
from types import SimpleNamespace

import numpy as np

from core.hkpm import LanczosHKPM
from core.projector import IndicesProjector
from run_wco6 import run_ipr


class _FakeHKPM:
    xp = np
    dtype = np.complex128
    hessian_shape = 16
    Hw_scalar = 1.0
    _ipr_local_moment = LanczosHKPM._ipr_local_moment

    def _init_transform_probes(self, probes):
        return np.asarray(probes)

    def _rstep(self, probes):
        return 0.25 * probes


class TestMultiProjectorIPR(unittest.TestCase):
    def test_wco6_groups_molecules_and_polarization_pairs(self):
        matter = SimpleNamespace(
            molecule_species=np.array([0, 1]),
            species=("WCO6", "W13CO6"),
        )
        hessian = SimpleNamespace(
            N_phonon=6,
            phonon_half_indices=np.arange(6),
            photon_half_indices=np.arange(6, 10),
            shape=(20, 20),
        )

        channels = run_ipr._ipr_projectors(
            SimpleNamespace(backend="numpy"),
            matter,
            hessian,
        )

        self.assertEqual(channels["matter"][1], 3)
        self.assertEqual(channels["WCO6"][1], 3)
        self.assertEqual(channels["W13CO6"][1], 3)
        self.assertEqual(channels["photon"][1], 2)
        np.testing.assert_array_equal(
            channels["photon"][0].indices,
            np.array([6, 8, 7, 9]),
        )

    def test_multi_projector_matches_separate_calls(self):
        hkpm = _FakeHKPM()
        projectors = [
            IndicesProjector(16, np.arange(6)),
            IndicesProjector(16, np.arange(3)),
            IndicesProjector(16, np.arange(3, 6)),
            IndicesProjector(16, np.arange(6, 8)),
        ]
        names = ["matter", "WCO6", "W13CO6", "photon"]
        group_sizes = [3, 3, 3, 1]
        parameters = {
            "M": 4,
            "nvecs": 3,
            "seed": 7,
            "batch_size": 2,
            "grid_size": 24,
        }

        combined = LanczosHKPM.compute_ipr(
            hkpm,
            projector=projectors,
            projector_names=names,
            group_size=group_sizes,
            **parameters,
        )

        self.assertEqual(combined["metadata"]["num_unique_groups"], 4)
        for projector, name, group_size in zip(projectors, names, group_sizes):
            separate = LanczosHKPM.compute_ipr(
                hkpm,
                projector=projector,
                projector_names=name,
                group_size=group_size,
                **parameters,
            )
            for key in ("rho_sum", "rho2_sum", "ipr"):
                np.testing.assert_array_equal(
                    combined["channels"][name][key],
                    separate[key],
                )


if __name__ == "__main__":
    unittest.main()
