import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import eigs

from core.utils import getJK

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

        # qp and pq (usually zeros) block for [m]aterial
        qpm_block = self.matter_hessian[: self.N_matter, self.N_matter : ]
        pqm_block = self.matter_hessian[self.N_matter : , : self.N_matter]

        Hess[qm_slice, pm_slice] = qpm_block
        Hess[pm_slice, qm_slice] = pqm_block

        Hess[qf_slice, qf_slice] = self.field_hessian[: self.N_photon, : self.N_photon]
        Hess[qf_slice, pf_slice] = self.field_hessian[: self.N_photon, self.N_photon : ]
        Hess[pf_slice, qf_slice] = self.field_hessian[self.N_photon : , : self.N_photon]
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

    def vecdot(self, vec):
        K = self.__call__()
        return vec @ K.T

    def compute_Emax(self):

        K = self.__call__()
        jk = np.asarray(getJK(K), dtype=np.complex128)

        self.Emax = float(abs(eigs(-1j * jk, 1, return_eigenvectors=False)[0].real))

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

    hessian.compute_Emax()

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
