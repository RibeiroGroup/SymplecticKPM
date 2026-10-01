import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

import core.constant as CONST
from core.field2D import FabryPerotCavity
from core.hessian import (
    HessianDenseCoupling,
    HessianNUFFTCoupling,
    generate_hessian_matrix,
    get_qf,
    get_self_dse_diagonal_from_system,
)
from core.molecules import EnsembleYzWCO6


class ExactSumFabryPerotCavity(FabryPerotCavity):
    def _scaled_positions_and_dipoles(self, Rx, Ryz, U):
        Rx = self._as_rx_vector(Rx)
        Ryz = self._as_ryz_matrix(Ryz)
        n_rx = len(Rx)
        n_ryz = len(Ryz)
        U = self._as_rx_ryz_vector_data(U, n_rx, n_ryz, 3, "U")
        R = np.zeros((n_rx, n_ryz, 3), dtype=np.float64)
        R[:, :, 0] = Rx[:, None]
        R[:, :, 1:3] = Ryz[None, :, :]
        return R.reshape(n_rx * n_ryz, 3), U.reshape(n_rx * n_ryz, 3)

    def _q_f(self, Rx, Ryz, U):
        R, U = self._scaled_positions_and_dipoles(Rx, Ryz, U)
        fte, ftm = self.eval_mode_function(R, scaled=True)
        q_fte = np.einsum("kni,ni->kn", fte, U)
        q_ftm = np.einsum("kni,ni->kn", ftm, U)
        return np.vstack([q_fte, q_ftm])

    def _coupling_sum(self, Rx, Ryz, U, vector, block, precomputed_data=None):
        q_f = self._q_f(Rx, Ryz, U)
        vector = np.asarray(vector)
        if block == "phi":
            q_f = np.tile(self.k * CONST.c, 2)[:, None] * q_f
        elif block != "pi":
            raise ValueError("block must be either 'phi' or 'pi'")
        return q_f.T @ vector, precomputed_data

    def _coupling_sum_transpose(self, Rx, Ryz, U, vector, block, precomputed_data=None):
        q_f = self._q_f(Rx, Ryz, U)
        Ryz = self._as_ryz_matrix(Ryz)
        Rx = self._as_rx_vector(Rx)
        vector = np.asarray(vector)
        if vector.ndim == 3:
            vector = vector.reshape(len(Rx) * len(Ryz), vector.shape[2])
        wk = np.tile(self.k * CONST.c, 2)[:, None]
        if block == "phi":
            return wk * (q_f @ vector), precomputed_data
        if block == "pi":
            return q_f @ vector, precomputed_data
        raise ValueError("block must be either 'phi' or 'pi'")


def _build_realistic_system(field_class=ExactSumFabryPerotCavity, dtype=np.complex128):
    dimensions = np.array([7000.0, 9000.0, 11000.0], dtype=np.float64)
    matter = EnsembleYzWCO6(
        dimensions=dimensions,
        compositions=np.array([10, 0]),
        x_coordinate=0.37 * dimensions[0],
        dipole_moment=1.0,
        random_seed=123,
    )

    kx = np.array([1, 2], dtype=np.float64) * np.pi / dimensions[0]
    transverse_indices = np.array(
        [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]],
        dtype=np.float64,
    )
    kyz = np.column_stack(
        [
            2.0 * np.pi * transverse_indices[:, 0] / dimensions[1],
            2.0 * np.pi * transverse_indices[:, 1] / dimensions[2],
        ]
    )
    field = field_class(
        Lx=dimensions[0],
        Ly=dimensions[1],
        Lz=dimensions[2],
        kx=kx,
        kyz=kyz,
        ignore_V=True,
        nufft_eps=1e-5 if dtype == np.complex64 else 1e-12,
        nufft_nthreads=1,
        backend="numpy",
        dtype=dtype,
    )
    return matter, field


class HessianConsistencyTest(unittest.TestCase):
    def assert_operator_matches_matrix(self, operator, matrix):
        probes = np.arange(matrix.shape[1] * 4, dtype=np.float64).reshape(
            matrix.shape[1],
            4,
        )
        probes = probes / 100.0 - 0.5
        np.testing.assert_allclose(
            operator.matmat(probes),
            matrix @ probes,
            rtol=5e-10,
            atol=1e-11,
        )

    def assert_dse_diagonal(self, matrix, matter, field, coupling_strength):
        dse_actual = np.diag(matrix[: len(matter), : len(matter)]) - matter.pinning
        q_f = get_qf(matter=matter, field=field)
        dse_expected = (coupling_strength**2) * np.sum(np.abs(q_f) ** 2, axis=0)
        dse_chunked = get_self_dse_diagonal_from_system(
            matter,
            field,
            coupling_strength,
            max_mode_atom_elements=3,
        )
        np.testing.assert_allclose(
            dse_actual,
            dse_expected,
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            dse_chunked,
            dse_expected,
            rtol=1e-12,
            atol=1e-12,
        )

    def assert_all_hessian_forms_match(self, coupling_strength):
        matter, field = _build_realistic_system()
        matrix = generate_hessian_matrix(
            phonon=matter,
            field=field,
            coupling_strength=coupling_strength,
        )

        self.assert_dse_diagonal(matrix, matter, field, coupling_strength)

        dense_operator = HessianDenseCoupling(
            phonon=matter,
            field=field,
            coupling_strength=coupling_strength,
        )
        self.assert_operator_matches_matrix(dense_operator, matrix)

        nufft_operator = HessianNUFFTCoupling(
            phonon=matter,
            field=field,
            coupling_strength=coupling_strength,
        )
        self.assert_operator_matches_matrix(nufft_operator, matrix)

    def test_matrix_dense_operator_and_nufft_operator_match(self):
        self.assert_all_hessian_forms_match(coupling_strength=0.0023)

    def test_matrix_dense_operator_and_nufft_operator_match_with_site_resolved_coupling(self):
        matter, _ = _build_realistic_system()
        coupling_strength = np.linspace(0.0015, 0.0027, len(matter))
        self.assert_all_hessian_forms_match(coupling_strength=coupling_strength)

    def test_actual_nufft_full_dse_and_coupling_pass_count(self):
        rng = np.random.default_rng(42)
        # Allow accumulation across the forward and return NUFFT contractions.
        for dtype, tolerance in [(np.complex128, 1e-10), (np.complex64, 1e-4)]:
            with self.subTest(dtype=dtype):
                matter, field = _build_realistic_system(FabryPerotCavity, dtype)
                g = np.linspace(0.0015, 0.0027, len(matter))
                matrix = generate_hessian_matrix(matter, field, g)
                operator = HessianNUFFTCoupling(matter, field, g, dtype=dtype)
                probes = (rng.normal(size=(len(matrix), 3))
                          + 1j * rng.normal(size=(len(matrix), 3))).astype(dtype)
                # Isolate Dq as well as exercising the complete coupled action.
                matter_probes = np.zeros_like(probes)
                matter_probes[:len(matter)] = probes[:len(matter)]
                for vectors in (probes, matter_probes):
                    with patch.object(operator, "_phonon_to_photon", wraps=operator._phonon_to_photon) as forward, \
                         patch.object(operator, "_photon_to_phonon", wraps=operator._photon_to_phonon) as backward:
                        actual = operator.matmat(vectors)
                        self.assertEqual(forward.call_count, 1)
                        self.assertEqual(backward.call_count, 1)
                    # Check each output block separately; near-zero entries can
                    # have large relative errors at finite NUFFT tolerance.
                    boundaries = [len(matter), len(matrix) // 2,
                                  len(matrix) // 2 + len(matter)]
                    for actual_block, expected_block in zip(
                        np.split(actual, boundaries), np.split(matrix @ vectors, boundaries)
                    ):
                        self.assertLessEqual(np.linalg.norm(actual_block - expected_block),
                                             tolerance * np.linalg.norm(expected_block) + 1e-14)
                np.testing.assert_allclose(operator.matvec(probes[:, 0]),
                                           operator.matmat(probes[:, :1])[:, 0],
                                           rtol=tolerance, atol=1e-10)

    def test_full_dse_preserves_triplet_basis_and_positivity(self):
        matter, field = _build_realistic_system()
        g = 0.2
        matrix = generate_hessian_matrix(matter, field, g)
        n = len(matter)
        G = get_qf(matter, field) * g
        # The self-energy is the squared norm of the total projected dipole.
        q = np.random.default_rng(13).normal(size=n)
        dse = matrix[:n, :n] - matter.get_hessian(form="matrix", dtype=np.float64)[:n, :n]
        self.assertAlmostEqual(q @ dse @ q, np.linalg.norm(G @ q)**2, places=12)
        self.assertGreater(np.linalg.norm(dse - np.diag(np.diag(dse))), 0)
        np.linalg.cholesky(matrix)

        rotation, _ = np.linalg.qr(np.random.default_rng(14).normal(size=(3, 3)))
        matter.u[:3] = rotation.T @ matter.u[:3]
        transform = np.eye(len(matrix))
        transform[:3, :3] = rotation
        offset = len(matrix) // 2
        transform[offset:offset + 3, offset:offset + 3] = rotation
        rotated = generate_hessian_matrix(matter, field, g)
        np.testing.assert_allclose(rotated, transform.T @ matrix @ transform,
                                   rtol=1e-12, atol=1e-12)
        self.assert_operator_matches_matrix(HessianNUFFTCoupling(matter, field, g), rotated)


if __name__ == "__main__":
    unittest.main()
