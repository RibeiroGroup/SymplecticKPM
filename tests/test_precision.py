import unittest

import numpy as np

from core.field2D import FabryPerotCavity
from core.molecules import EnsembleYzWCO6
from core.precision import resolve_precision
from core.projector import IndicesProjector
from core.symplectic import getWZ, symplecticJ


class PrecisionPolicyTests(unittest.TestCase):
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
