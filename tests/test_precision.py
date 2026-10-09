import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from core.field2D import BaseField, FabryPerotCavity
from core.molecules import EnsembleYzWCO6
from core.precision import resolve_precision
from core.projector import IndicesProjector
from core.symplectic import getWZ, symplecticJ


class PrecisionPolicyTests(unittest.TestCase):
    def test_gpu_nufft_plan_uses_active_device(self):
        field = object.__new__(BaseField)
        field.nufft_eps = 1e-5
        field.complex_dtype = np.dtype(np.complex128)
        field._is_gpu_backend = lambda: True
        cuda = SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 1))
        planner = Mock()
        with patch("core.field2D.cp", SimpleNamespace(cuda=cuda)), patch(
            "core.field2D.cufinufft", SimpleNamespace(Plan=planner)
        ):
            field._new_nufft_plan(3)
        self.assertEqual(planner.call_args.kwargs["gpu_device_id"], 1)
        self.assertEqual(planner.call_args.kwargs["n_trans"], 3)

    def test_cpu_nufft_plan_omits_gpu_device(self):
        field = object.__new__(BaseField)
        field.nufft_eps = 1e-5
        field.complex_dtype = np.dtype(np.complex128)
        field.nufft_nthreads = 2
        field._is_gpu_backend = lambda: False
        options = field._nufft_plan_options(1)
        self.assertNotIn("gpu_device_id", options)
        self.assertEqual(options["nthreads"], 2)

    def test_resolve_precision(self):
        single = resolve_precision("single")
        double = resolve_precision("double")
        self.assertEqual(single.real_dtype, np.dtype(np.float32))
        self.assertEqual(single.complex_dtype, np.dtype(np.complex64))
        self.assertEqual(double.real_dtype, np.dtype(np.float64))
        self.assertEqual(double.complex_dtype, np.dtype(np.complex128))

    def test_single_precision_core_objects(self):
        field = FabryPerotCavity(
            2.0,
            3.0,
            4.0,
            np.array([1.0]),
            np.array([[0.0, 1.0]]),
            dtype=np.complex64,
        )
        matter = EnsembleYzWCO6(
            np.array([2.0, 3.0, 4.0]),
            [1, 0],
            random_seed=1,
            dtype=np.complex64,
        )

        self.assertEqual(field.k.dtype, np.dtype(np.float32))
        self.assertEqual(field._nufft_plan_options(1)["dtype"], "complex64")
        self.assertEqual(field.get_hessian("operator").dtype, np.dtype(np.complex64))
        self.assertEqual(matter.frequencies.dtype, np.dtype(np.float32))
        self.assertEqual(matter.u.dtype, np.dtype(np.float32))
        self.assertEqual(matter.get_hessian("operator").dtype, np.dtype(np.complex64))
        self.assertEqual(symplecticJ(N=4, dtype=np.complex64).dtype, np.dtype(np.complex64))
        self.assertEqual(
            IndicesProjector(4, [0], dtype=np.complex64).dtype,
            np.dtype(np.complex64),
        )
        self.assertEqual(
            getWZ(np.diag(np.ones(4, dtype=np.float32))).dtype,
            np.dtype(np.complex64),
        )


if __name__ == "__main__":
    unittest.main()
