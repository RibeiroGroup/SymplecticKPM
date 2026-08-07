import unittest
from types import SimpleNamespace

import numpy as np

from run_wco6 import run, run_ipr


class TestWCO6FieldLayout(unittest.TestCase):
    @staticmethod
    def _args(N_yz):
        return SimpleNamespace(
            field_freq=1930.0,
            max_field_freq=3000.0,
            cavity_freq_cutoff=None,
            nufft_eps=1e-5,
            kx_index=1,
            N_yz=N_yz,
        )

    def test_transverse_indices_include_negative_counterparts(self):
        N_yz = 3
        layout = run._field_layout(self._args(N_yz))

        self.assertEqual(layout["n_kyz_initial"], (2 * N_yz - 1) ** 2)
        retained = {tuple(vector) for vector in layout["kyz"]}
        self.assertEqual(retained, {tuple(-np.asarray(vector)) for vector in retained})

    def test_ipr_uses_shared_run_layout(self):
        args = self._args(3)
        run_layout = run._field_layout(args)
        ipr_layout = run_ipr.RUN._field_layout(args)

        np.testing.assert_array_equal(ipr_layout["kyz"], run_layout["kyz"])


if __name__ == "__main__":
    unittest.main()
