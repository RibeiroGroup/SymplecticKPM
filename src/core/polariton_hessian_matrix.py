import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataclasses import dataclass

import numpy as np

"""
Script for constructing the pseudo-Hessian matrix K of the polaritonic system
This matrix will have shape of 2N x 2N with N is the total number of photon and phonon modes

"""

def _as_real_matrix(matrix, name):
    matrix = np.asarray(matrix)
    if np.iscomplexobj(matrix):
        if not np.allclose(matrix.imag, 0.0):
            raise ValueError(f"{name} Hessian matrix must be real-valued")
        matrix = matrix.real
    return np.asarray(matrix, dtype=np.float64)

def _as_matrix_hessian(system, name):
    if hasattr(system, "get_hessian"):
        try:
            return _as_real_matrix(
                system.get_hessian(form="matrix", dtype=np.float64),
                name,
            )
        except TypeError:
            return _as_real_matrix(system.get_hessian(form="matrix"), name)
    if hasattr(system, "generate_hessian"):
        return _as_real_matrix(system.generate_hessian(return_operator=False), name)
    raise AttributeError(
        f"{name} object must provide get_hessian(form='matrix') "
        "or generate_hessian(return_operator=False)"
    )

@dataclass
class PolaritonHessianMatrix:
    N_matter :          int         
    N_photon :          int
    matter_hessian:     np.ndarray
    field_hessian :     np.ndarray
    dse_block :         np.ndarray
    pq_block :          np.ndarray # previously known as p_phi_block
    qq_block :          np.ndarray # previously known as q_phi_block
    ordering :          str = "QP"
    subsystem_order :   str = "matter_light"

    @property
    def N(self):
        return self.N_matter + self.N_photon

    @property
    def diagonal(self):
        matter_q = np.diag(self.matter_hessian[: self.N_matter, : self.N_matter])
        matter_p = np.diag(self.matter_hessian[self.N_matter :, self.N_matter :])
        field_q = np.diag(self.field_hessian[: self.N_photon, : self.N_photon])
        field_p = np.diag(self.field_hessian[self.N_photon :, self.N_photon :])

        if self.ordering == "QP" and self.subsystem_order == "matter_light":
            return np.hstack([matter_q, field_q, matter_p, field_p])
        if self.ordering == "QP" and self.subsystem_order == "light_matter":
            return np.hstack([field_q, matter_q, field_p, matter_p])
        if self.ordering == "PQ" and self.subsystem_order == "matter_light":
            return np.hstack([matter_p, field_p, matter_q, field_q])
        if self.ordering == "PQ" and self.subsystem_order == "light_matter":
            return np.hstack([field_p, matter_p, field_q, matter_q])

        raise ValueError(
            "Unsupported ordering configuration. "
            "Expected ordering in {'QP', 'PQ'} and subsystem_order "
            "in {'matter_light', 'light_matter'}."
        )

    def __post_init__(self):
        assert self.matter_hessian.shape == (2 * self.N_matter, 2 * self.N_matter)
        assert self.field_hessian.shape == (2 * self.N_photon, 2 * self.N_photon)
        assert self.pq_block.shape == (self.N_photon, self.N_matter)
        assert self.qq_block.shape == (self.N_photon, self.N_matter)
        assert self.dse_block.shape == (self.N_matter, self.N_matter)
        self.ordering = self.ordering.upper()
        self.subsystem_order = self.subsystem_order.lower()
        if self.ordering not in {"QP", "PQ"}:
            raise ValueError(
                f"Unsupported ordering '{self.ordering}'. Expected 'QP' or 'PQ'."
            )
        if self.subsystem_order not in {"matter_light", "light_matter"}:
            raise ValueError(
                "Unsupported subsystem_order "
                f"'{self.subsystem_order}'. Expected 'matter_light' or 'light_matter'."
            )

    def _get_slices(self, ordering = None, subsystem_order = None):
        ordering = self.ordering if ordering is None else ordering.upper()
        subsystem_order = (
            self.subsystem_order if subsystem_order is None else subsystem_order.lower()
        )

        n = self.N
        if ordering not in {"QP", "PQ"}:
            raise ValueError(f"Unsupported ordering '{ordering}'. Expected 'QP' or 'PQ'.")

        if subsystem_order == "matter_light":
            matter_first = slice(0, self.N_matter)
            field_first = slice(self.N_matter, n)
            matter_second = slice(n, n + self.N_matter)
            field_second = slice(n + self.N_matter, 2 * n)
        elif subsystem_order == "light_matter":
            field_first = slice(0, self.N_photon)
            matter_first = slice(self.N_photon, n)
            field_second = slice(n, n + self.N_photon)
            matter_second = slice(n + self.N_photon, 2 * n)
        else:
            raise ValueError(
                "Unsupported subsystem_order "
                f"'{subsystem_order}'. Expected 'matter_light' or 'light_matter'."
            )

        if ordering == "QP":
            return {
                "qm_slice" : matter_first,
                "qf_slice" : field_first,
                "pm_slice" : matter_second,
                "pf_slice" : field_second,
            }
        if ordering == "PQ":
            return {
                "pm_slice" : matter_first,
                "pf_slice" : field_first,
                "qm_slice" : matter_second,
                "qf_slice" : field_second,
            }

        raise ValueError(f"Unsupported ordering '{ordering}'. Expected 'QP' or 'PQ'.")

    def __call__(self, ordering = None, subsystem_order = None, omit_dse = False):

        n = self.N
        Hess = np.zeros((2 * n, 2 * n), dtype = np.float64)

        self.slices = self._get_slices(
            ordering = ordering,
            subsystem_order = subsystem_order,
        )
        qm_slice = self.slices["qm_slice"]
        qf_slice = self.slices["qf_slice"]
        pm_slice = self.slices["pm_slice"]
        pf_slice = self.slices["pf_slice"]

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
        return self.N

    def full_size(self):
        return self.N * 2

def construct_hessian_matrix(
    matter, field, Omega_R, ordering = "QP", subsystem_order = "matter_light"
    ):

    N_matter = len(matter)
    N_photon = len(field.omega) * 2

    wC = np.tile(field.omega, 2)

    matter_hessian = _as_matrix_hessian(matter, "matter")
    field_hessian = _as_matrix_hessian(field, "field")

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
        pq_block = pq_block,
        ordering = ordering,
        subsystem_order = subsystem_order,
    )

    return hessian

def get_projector(
    N_matter,
    N_photon,
    project_photon = True,
    ordering = "QP",
    subsystem_order = "matter_light",
):

    n = N_matter + N_photon

    ordering = ordering.upper()
    subsystem_order = subsystem_order.lower()

    if ordering not in {"QP", "PQ"}:
        raise ValueError(
            f"Unsupported ordering '{ordering}'. Expected 'QP' or 'PQ'."
        )

    if subsystem_order == "matter_light":
        matter_first = slice(0, N_matter)
        field_first = slice(N_matter, n)
        matter_second = slice(n, n + N_matter)
        field_second = slice(n + N_matter, 2 * n)
    elif subsystem_order == "light_matter":
        field_first = slice(0, N_photon)
        matter_first = slice(N_photon, n)
        field_second = slice(n, n + N_photon)
        matter_second = slice(n + N_photon, 2 * n)
    else:
        raise ValueError(
            "Unsupported subsystem_order "
            f"'{subsystem_order}'. Expected 'matter_light' or 'light_matter'."
        )

    if ordering == "QP":
        qm_slice = matter_first
        qf_slice = field_first
        pm_slice = matter_second
        pf_slice = field_second
    elif ordering == "PQ":
        pm_slice = matter_first
        pf_slice = field_first
        qm_slice = matter_second
        qf_slice = field_second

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
