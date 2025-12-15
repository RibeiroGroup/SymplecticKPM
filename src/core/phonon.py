from dataclasses import dataclass

import numpy as np

@dataclass
class PhononPolaritonHessian:
    N_phonon :          int
    N_photon :          int
    diagonal :          np.ndarray
    nearest_neighbor :  np.ndarray
    dse_block :         np.ndarray
    pq_block :          np.ndarray
    qq_block :          np.ndarray

    def __call__(self, omit_dse = False):

        n = self.N_phonon + self.N_photon
        Hess = np.zeros((2 * n, 2 * n))

        np.fill_diagonal(Hess, self.diagonal)

        if not omit_dse:
            Hess[: self.N_phonon, : self.N_phonon] += self.dse_block

        Hess[: self.N_phonon, self.N_phonon : self.N_phonon + self.N_photon] = self.qq_block
        Hess[self.N_phonon : self.N_phonon + self.N_photon, : self.N_phonon] = self.qq_block.T

        Hess[: self.N_phonon, n + self.N_phonon : ] = self.pq_block
        Hess[n + self.N_phonon : , : self.N_phonon] = self.pq_block.T

        return Hess

    def half_size(self):
        return self.N_phonon + self.N_photon

class Phonon:
    """
    Phonon with discretization along the Z-axis:
        \phi(x) = \sum_n \phi_n \delta(x - a * n)
    """
    def __init__(
        self, box, Nz, Nxy, frequency, mass, eZ, pad_z, pad_xy
        ):

        left, right = pad_z

        self.box = box
        Lx = self.box[0]
        Ly = self.box[1]
        Lz = self.box[2]

        z_array = np.linspace(0 + left, Lz - right, Nz) 
        a = z_array[1] - z_array[0]
        print('distance between two sites:', a)

        left, right = pad_xy
        dx = (Lx - left - right) / (2 * Nxy)
        dy = (Ly - left - right) / (2 * Nxy)

        xy_center = np.array([Lx/2, Ly/2])
        xy_grid = []
        for i in np.arange(-Nxy,Nxy):
            for j in np.arange(-Nxy, Nxy):
                xy_grid.append(xy_center + np.array([i * dx, j* dy])) 

        xy_grid = np.array(xy_grid)

        self.R = np.vstack(
            [np.hstack([xy_grid, np.ones((xy_grid.shape[0],1)) * z]) for z in z_array ]
        )

        self.wC = frequency
        self.V = box[0] * box[1] * box[2]

        self.eZ = eZ
        self.mass = mass

    def __len__(self):

        return self.R.shape[0]

    def get_hessian(self, field, g = 1):

        V = self.V

        diagonal = np.hstack([
                self.mass * [self.wC**2] * len(self.R) , 
                np.tile(field.omega, 2)**2,
                np.ones(len(self.R)) / self.mass,
                np.ones(len(field.omega) * 2)
            ])  

        F_kte, F_ktm = field.eval_mode_function(self.R, return_norm_only = True)
        F_k = np.vstack([F_kte, F_ktm])

        # calculate number of degree of freedom (DoF)
        # each EM k-vector or mode contributes 2 DoF, 
        N_em = F_kte.shape[0] + F_ktm.shape[0]
        # while each normal mode contribute 1 DoF
        N_vib = len(self)
        # Hessian dimension is 2 times the DoF
        N = (N_em + N_vib)
        N2 = int(N * 2)

        ### ===== CALCULATE MODE FUNCTION ======== ###

        mu_dot_F = (self.eZ * F_k).T
        mu_dot_Fs = (self.eZ * np.conjugate(F_k)).T
        M_omega = 4 * np.pi * self.mass * self.wC

        mu_dot_F2 = 2 * np.real(
            np.einsum('nk,nk->n', mu_dot_F, mu_dot_Fs))

        mmww = M_omega

        ### ===== CALCULATE DIPOLE SELF ENERGY ======== ###

        DSE = mmww * g**2 * mu_dot_F2 / V
        DSE = np.diag(2 * DSE)

        omega_k = np.tile(field.omega, 2)
        omega_k = np.tile(omega_k[np.newaxis,:], (N_vib,1))
        coeff = g * M_omega / np.sqrt(V)

        ### ===== CALCULATE QQ PHONON-PHOTON COUPLING TERM ======== ###

        QQ = 2 * omega_k * coeff * np.real(mu_dot_F)

        #Hess[:N_vib, :N_vib] += DSE

        #Hess[:N_vib, N_vib:N_vib + N_em] = QQ
        #Hess[N_vib:N_vib + N_em, :N_vib] = QQ.T

        #Hess[:N_vib, N+N_vib:] = QP
        #Hess[N+N_vib:, :N_vib] = QP.T

        ########################################
        ### CALCULATE THE Q_F - P_k COUPLING ###
        ########################################
        # this block, denote by QP, will have dimension dof_F x dof_K
        # thus is located in the upper triangle of the Hessian
        # while the transpose lie in the lower triangle

        QP = - 2 * coeff * np.imag(mu_dot_F)

        return PhononPolaritonHessian(
                N_photon = N_em, N_phonon = N_vib,
                diagonal = diagonal,
                dse_block = DSE,
                pq_block = QP,
                qq_block = QQ,
                nearest_neighbor = None
                )
