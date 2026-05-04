import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import dataclass

import numpy as np
import numba as nb

from core.utils import symplectic_power_iteration

"""
Script for constructing the pseudo-Hessian matrix K of the polaritonic system
This matrix will have shape of 2N x 2N with N is the total number of photon and phonon modes

"""

@dataclass
class PolaritonHessianMatrix:
    N_matter :          int         
    N_photon :          int
    matter_hessian:     np.ndarray
    field_hessian :     np.ndarray
    dse_block :         np.ndarray
    pq_block :          np.ndarray # previously known as p_phi_block
    qq_block :          np.ndarray # previously known as q_phi_block

    @property
    def diagonal(self):
        return np.hstack([
            np.diag(self.matter_hessian),
            np.diag(self.field_hessian)
        ])

    def __post_init__(self):
        assert self.matter_hessian.shape == (2 * self.N_matter, 2 * self.N_matter)
        assert self.field_hessian.shape == (2 * self.N_photon, 2 * self.N_photon)
        assert self.pq_block.shape == (self.N_photon, self.N_matter)
        assert self.qq_block.shape == (self.N_photon, self.N_matter)
        assert self.dse_block.shape == (self.N_matter, self.N_matter)

        qm_block = self.matter_hessian[: self.N_matter, : self.N_matter] + self.dse_block
        pm_block = self.matter_hessian[self.N_matter :, self.N_matter :]
        qf_block = self.field_hessian[: self.N_photon, : self.N_photon]
        pf_block = self.field_hessian[self.N_photon :, self.N_photon :]

        self._qm_block = np.ascontiguousarray(qm_block, dtype=np.float64)
        self._pm_block = np.ascontiguousarray(pm_block, dtype=np.float64)
        self._qf_block = np.ascontiguousarray(qf_block, dtype=np.float64)
        self._pf_block = np.ascontiguousarray(pf_block, dtype=np.float64)
        self._pq_block = np.ascontiguousarray(self.pq_block, dtype=np.float64)
        self._qq_block = np.ascontiguousarray(self.qq_block, dtype=np.float64)
        self._qm_block_t = np.ascontiguousarray(self._qm_block.T)
        self._pm_block_t = np.ascontiguousarray(self._pm_block.T)
        self._qf_block_t = np.ascontiguousarray(self._qf_block.T)
        self._pf_block_t = np.ascontiguousarray(self._pf_block.T)
        self._pq_block_t = np.ascontiguousarray(self._pq_block.T)
        self._qq_block_t = np.ascontiguousarray(self._qq_block.T)

        self._qm_block_c = np.ascontiguousarray(self._qm_block, dtype=np.complex128)
        self._pm_block_c = np.ascontiguousarray(self._pm_block, dtype=np.complex128)
        self._qf_block_c = np.ascontiguousarray(self._qf_block, dtype=np.complex128)
        self._pf_block_c = np.ascontiguousarray(self._pf_block, dtype=np.complex128)
        self._pq_block_c = np.ascontiguousarray(self._pq_block, dtype=np.complex128)
        self._qq_block_c = np.ascontiguousarray(self._qq_block, dtype=np.complex128)
        self._qm_block_ct = np.ascontiguousarray(self._qm_block_c.T)
        self._pm_block_ct = np.ascontiguousarray(self._pm_block_c.T)
        self._qf_block_ct = np.ascontiguousarray(self._qf_block_c.T)
        self._pf_block_ct = np.ascontiguousarray(self._pf_block_c.T)
        self._pq_block_ct = np.ascontiguousarray(self._pq_block_c.T)
        self._qq_block_ct = np.ascontiguousarray(self._qq_block_c.T)

    def __call__(self, omit_dse = False):

        n = self.N_matter + self.N_photon
        Hess = np.zeros((2 * n, 2 * n), dtype = np.float64)

        qm_slice = slice(0, self.N_matter)
        qf_slice = slice(self.N_matter, n)

        pm_slice = slice(n, n + self.N_matter)
        pf_slice = slice(n + self.N_matter, 2 * n)

        self.slices = {
            "qm_slice" : qm_slice,
            "qf_slice" : qf_slice,
            "pm_slice" : pm_slice,
            "pf_slice" : pf_slice,
        }

        # qq and pp (diagonal) block for [m]aterial
        qm_block = self.matter_hessian[: self.N_matter, : self.N_matter].copy()
        pm_block = self.matter_hessian[self.N_matter : , self.N_matter : ]

        Hess[qm_slice, qm_slice] = qm_block
        Hess[pm_slice, pm_slice] = pm_block

        # Internal matter q-p couplings are assumed zero.
        Hess[qf_slice, qf_slice] = self.field_hessian[: self.N_photon, : self.N_photon]

        # Internal photon q-p couplings are assumed zero.
        Hess[pf_slice, pf_slice] = self.field_hessian[self.N_photon : , self.N_photon : ]

        if not omit_dse:
            Hess[qm_slice, qm_slice] += self.dse_block

        Hess[qm_slice , qf_slice] = self.qq_block.T
        Hess[qf_slice , qm_slice] = self.qq_block

        Hess[qm_slice , pf_slice] = self.pq_block.T
        Hess[pf_slice , qm_slice] = self.pq_block

        return Hess

    def half_size(self):
        return self.N_matter + self.N_photon

    def full_size(self):
        return (self.N_matter + self.N_photon) * 2

    def explicit_vecdot(self, vec):
        K = self.__call__()
        return vec @ K.T

    def vecdot(self, vec):
        if np.iscomplexobj(vec):
            vec = np.asarray(vec, dtype=np.complex128)
            qm_block = self._qm_block_c
            pm_block = self._pm_block_c
            qf_block = self._qf_block_c
            pf_block = self._pf_block_c
            pq_block = self._pq_block_c
            qq_block = self._qq_block_c
            qm_block_t = self._qm_block_ct
            pm_block_t = self._pm_block_ct
            qf_block_t = self._qf_block_ct
            pf_block_t = self._pf_block_ct
            pq_block_t = self._pq_block_ct
            qq_block_t = self._qq_block_ct
        else:
            vec = np.asarray(vec, dtype=np.float64)
            qm_block = self._qm_block
            pm_block = self._pm_block
            qf_block = self._qf_block
            pf_block = self._pf_block
            pq_block = self._pq_block
            qq_block = self._qq_block
            qm_block_t = self._qm_block_t
            pm_block_t = self._pm_block_t
            qf_block_t = self._qf_block_t
            pf_block_t = self._pf_block_t
            pq_block_t = self._pq_block_t
            qq_block_t = self._qq_block_t

        return _vecdot(
            self.N_matter,
            self.N_photon,
            vec,
            qm_block,
            qm_block_t,
            pm_block,
            pm_block_t,
            qf_block,
            qf_block_t,
            pf_block,
            pf_block_t,
            pq_block,
            pq_block_t,
            qq_block,
            qq_block_t,
        )

    def compute_Emax(self):
        vec = np.random.normal(size=(self.full_size(),))
        return float(symplectic_power_iteration(self, vec))


@nb.jit(cache = True)
def _vecdot(
    N_matter,
    N_photon,
    vec,
    qm_block,
    qm_block_t,
    pm_block,
    pm_block_t,
    qf_block,
    qf_block_t,
    pf_block,
    pf_block_t,
    pq_block,
    pq_block_t,
    qq_block,
    qq_block_t,
):

    N = N_matter + N_photon

    v1 = vec[:,   : N_matter]
    v2 = vec[:, N_matter : N]
    v3 = vec[:, N : N + N_matter]
    v4 = vec[:, N + N_matter : 2*N]
        
    out1 = v1 @ qm_block_t + v2 @ qq_block + v4 @ pq_block
    out2 = v1 @ qq_block_t + v2 @ qf_block_t
    out3 = v3 @ pm_block_t
    out4 = v1 @ pq_block_t + v4 @ pf_block_t

    out = np.empty((vec.shape[0], 2 * N), dtype=vec.dtype)
    out[:, :N_matter] = out1
    out[:, N_matter:N] = out2
    out[:, N:N + N_matter] = out3
    out[:, N + N_matter:2 * N] = out4

    return out

def construct_hessian_matrix(
    matter, field, Omega_R
    ):

    N_matter = len(matter)
    N_photon = len(field.omega) * 2

    wC = np.tile(field.omega, 2)

    matter_hessian = matter.generate_hessian(return_operator = False)
    field_hessian = field.generate_hessian(return_operator = False)

    #===== CALCULATING f_kl(R) - SPATIAL PROFILE OF THE FIELD =====
    R = matter.sites

    # fte, ftm has shape [K, N, 3]
    fte, ftm = field.eval_mode_function(R)

    # now, the array of all mode function has shape [2K, N ,3]
    mode_func = np.vstack([fte, ftm])

    #===== FORMING THE DIPOLE SELF-ENERGY =====
    dse_block = np.diag([Omega_R ** 2 / 2] * N_matter) 

    Omega_R = Omega_R * np.ones((N_photon, N_matter))

    #===== CALCULATING THE TERM u . f_kl(R) =====
    # calculate the dot product u.f_{kl}, result in array with shape 
    # 2K x N or N_photon x N_matter
    fk_dot_u = np.einsum('kni,ni->kn', mode_func, matter.u)

    wC_ = np.tile(wC[:,np.newaxis], (1, N_matter))

    # ===== FORMING THE q . phi AND p. phi BLOCK =====
    qq_block = Omega_R * wC_ * np.imag(fk_dot_u)

    pq_block = Omega_R * np.real(fk_dot_u)

    hessian = PolaritonHessianMatrix(
        N_matter = N_matter,
        N_photon = N_photon,
        matter_hessian = matter_hessian,
        field_hessian = field_hessian,
        dse_block = dse_block,
        qq_block = qq_block,
        pq_block = pq_block
    )

    return hessian

def get_projector(N_matter, N_photon, project_photon = True):

    n = N_matter + N_photon

    qm_slice = slice(0, N_matter)
    qf_slice = slice(N_matter, n)

    pm_slice = slice(n, n + N_matter)
    pf_slice = slice(n + N_matter, 2 * n)

    hessian = np.zeros((2 * n, 2 * n))
    diagonal = np.zeros(2 * n)

    if project_photon:
        diagonal[qf_slice] = 1
        diagonal[pf_slice] = 1
    elif not project_photon:
        diagonal[qm_slice] = 1
        diagonal[pm_slice] = 1

    np.fill_diagonal(hessian, diagonal)

    return hessian
