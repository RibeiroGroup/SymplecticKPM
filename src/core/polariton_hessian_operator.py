"""
Generic operator-based pseudo-Hessian for coupled light-matter systems.

The matter object is expected to provide:
    + `sites`: an array of shape (N_matter, 3)
    + `u`: dipole directions of shape (N_matter, 3)
    + `generate_hessian(return_operator=True)`
    + `Lx`, `Ly`, `Lz`: simulation box dimensions

The field object is expected to provide the OpticalCavity interface used in
`core/electromagnetic.py`.
"""

import os
import sys

import numpy as np

sys.path.append(os.getcwd() + "/core")

from nufft import NUFFT

from core.utils import power_iteration


class PolaritonHessianOperator:
    def __init__(self, matter, field, coupling_strength, nthreads=None):
        self.fft = NUFFT(
            R=matter.sites,
            K=field.k_vector_int,
            Lx=matter.Lx,
            Ly=matter.Ly,
            Lz=matter.Lz,
            Omega_R=coupling_strength,
            nthreads=nthreads,
        )

        self.matter = matter
        self.field = field

        if hasattr(self.matter, "generate_hessian"):
            self._matter_hessian = self.matter.generate_hessian(return_operator=True)
        elif hasattr(self.matter, "vecdot"):
            self._matter_hessian = self.matter
        else:
            raise AttributeError(
                "matter object must provide vecdot() or generate_hessian(return_operator=True)"
            )

        if hasattr(self.field, "generate_hessian"):
            self._field_hessian = self.field.generate_hessian(return_operator=True)
        elif hasattr(self.field, "vecdot"):
            self._field_hessian = self.field
        else:
            raise AttributeError(
                "field object must provide vecdot() or generate_hessian(return_operator=True)"
            )

        self.N1 = len(self.matter.sites)
        self.N2 = self.field.N_photon
        self.N = self.N1 + self.N2

        self.wC = self.field.omega
        self.wC2 = np.tile(self.wC, 2)
        self.g = coupling_strength

        self.compute_Emax()

    def _vecdot_diagonal(self, vec1, vec2, vec3, vec4):
        """
        Helper method for calculating the diagonal contribution.
        """
        matter_vec = np.hstack([vec1, vec3])
        matter_w = self._matter_hessian.vecdot(matter_vec)

        w = np.zeros((vec1.shape[0], 2 * self.N), dtype=vec1.dtype)

        # Dipole self-energy is part of the polaritonic Hessian.
        w[:, :self.N1] = matter_w[:, :self.N1] + (self.g ** 2 / 2) * vec1
        w[:, self.N:self.N + self.N1] = matter_w[:, self.N1:]

        field_vec = np.hstack([vec2, vec4])
        field_w = self._field_hessian.vecdot(field_vec)
        w[:, self.N1:self.N] = field_w[:, :self.N2]
        w[:, self.N + self.N1:2 * self.N] = field_w[:, self.N2:]

        return w

    def _vecdot_leftmost_column_blocks(self, vec1, nvec):
        """
        Evaluate the off-diagonal matter-to-field blocks.
        """
        v_ux = np.array(
            np.tile(self.matter.u[:, 0][np.newaxis, :], (nvec, 1)) * vec1,
            dtype=np.complex128,
        )
        v_uy = np.array(
            np.tile(self.matter.u[:, 1][np.newaxis, :], (nvec, 1)) * vec1,
            dtype=np.complex128,
        )
        v_uz = np.array(
            np.tile(self.matter.u[:, 2][np.newaxis, :], (nvec, 1)) * vec1,
            dtype=np.complex128,
        )

        sum_sin_x, sum_cos_x = self.fft.sum_over_kvector(v_ux)
        sum_sin_y, sum_cos_y = self.fft.sum_over_kvector(v_uy)
        sum_sin_z, sum_cos_z = self.fft.sum_over_kvector(v_uz)

        sum_sin = np.stack([sum_sin_x, sum_sin_y, sum_sin_z], axis=2)
        sum_cos = np.stack([sum_cos_x, sum_cos_y, sum_cos_z], axis=2)

        vecdot_te = self.g * (sum_sin * self.field.eta[None, :, :]).sum(axis=2)

        vecdot_tm = 0
        q_over_k = (self.field.kappa / self.field.k_val)[None, :]
        vecdot_tm += self.g * (sum_cos * self.field.z_vec[None, :, :]).sum(axis=2) * q_over_k

        z_over_k = (self.field.k_vector[:, 2] / self.field.k_val)[None, :]
        vecdot_tm -= (
            1j
            * self.g
            * (sum_sin * self.field.kappa_unit[None, :, :]).sum(axis=2)
            * z_over_k
        )

        w2 = np.hstack([vecdot_te.imag, vecdot_tm.imag]) * self.wC2[None, :]
        w4 = np.hstack([vecdot_te.real, vecdot_tm.real])

        return w2, w4

    def _vecdot_topmost_row_blocks(self, vec2, vec4, nvec):
        """
        Evaluate the off-diagonal field-to-matter blocks.
        """
        v_ = vec2 * self.wC2[None, :] + 1j * vec4

        v_te = v_[:, :self.N2 // 2]
        v_tm = v_[:, self.N2 // 2:]

        vte_x = self.field.eta[None, :, 0] * v_te
        vte_y = self.field.eta[None, :, 1] * v_te
        vte_z = self.field.eta[None, :, 2] * v_te

        sum_sin_te_x, _ = self.fft.sum_over_position(vte_x)
        sum_sin_te_y, _ = self.fft.sum_over_position(vte_y)
        sum_sin_te_z, _ = self.fft.sum_over_position(vte_z)

        vecdot_te = (
            sum_sin_te_x * self.matter.u[None, :, 0]
            + sum_sin_te_y * self.matter.u[None, :, 1]
            + sum_sin_te_z * self.matter.u[None, :, 2]
        )

        q_over_k = self.field.kappa / self.field.k_val
        z_over_k = self.field.k_vector[:, 2] / self.field.k_val

        vtm_z = v_tm * (self.field.z_vec[None, :, 2] * q_over_k[None, :])
        _, sum_cos_tm_z = self.fft.sum_over_position(vtm_z)
        term_cos = sum_cos_tm_z * self.matter.u[None, :, 2]

        vtm_x = v_tm * (self.field.kappa_unit[None, :, 0] * z_over_k[None, :])
        vtm_y = v_tm * (self.field.kappa_unit[None, :, 1] * z_over_k[None, :])

        sum_sin_tm_x, _ = self.fft.sum_over_position(vtm_x)
        sum_sin_tm_y, _ = self.fft.sum_over_position(vtm_y)
        term_sin = (
            sum_sin_tm_x * self.matter.u[None, :, 0]
            + sum_sin_tm_y * self.matter.u[None, :, 1]
        )

        vecdot_tm = term_cos - 1j * term_sin
        return self.g * np.imag(vecdot_te + vecdot_tm)

    def vecdot(self, vec):
        """
        Evaluate the multiplication between the pseudo-Hessian matrix and a batch of vectors.
        """
        assert len(vec.shape) == 2 and vec.shape[1] == 2 * self.N
        nvec = vec.shape[0]

        vec1 = vec[:, :self.N1]
        vec2 = vec[:, self.N1:self.N]
        vec3 = vec[:, self.N:self.N + self.N1]
        vec4 = vec[:, self.N + self.N1:2 * self.N]

        w = self._vecdot_diagonal(vec1, vec2, vec3, vec4)

        w2, w4 = self._vecdot_leftmost_column_blocks(vec1, nvec)
        w[:, self.N1:self.N] += w2
        w[:, self.N + self.N1:2 * self.N] += w4

        w1 = self._vecdot_topmost_row_blocks(vec2, vec4, nvec)
        w[:, :self.N1] += w1

        return w

    def _J(self, vec):
        """
        Apply the symplectic matrix J to a batch of vectors.
        """
        half_dim = self.N1 + self.N2
        return np.hstack([vec[:, half_dim:], -vec[:, :half_dim]])

    def compute_Emax(self):

        vec = np.random.normal(size = (2 * self.N))

        self.Emax = power_iteration(self, vec)


class UnityProjector:
    def __init__(self):
        pass

    def vecdot(self, vec):
        return vec

class PhotonProjector:
    def __init__(self, photon_indices, K_dim):
        """
        Class for the Photon projector matrix
        Args:
            + photon_indices (list): list of indices of photon operator 
                e.g. [4,5,6,7,8]. If the maximum of the photon_indices 
                less than half K_dim
        """

        self.photon_indices = np.zeros(K_dim, dtype = bool)

        half_dim = K_dim // 2

        if np.max(photon_indices) >= half_dim:

            self.photon_indices[photon_indices] = True

        elif np.max(photon_indices) < K_dim // 2:

            self.photon_indices[:half_dim][photon_indices] = True
            self.photon_indices[half_dim:][photon_indices] = True

        self.K_dim = K_dim

    def vecdot(self, vec):

        vec_copy = vec.copy()
        nvec = vec_copy.shape[0]

        photon_indices = np.tile(
                self.photon_indices[np.newaxis, :], (nvec, 1)
                )

        vec_copy[~photon_indices] = 0

        return vec_copy

