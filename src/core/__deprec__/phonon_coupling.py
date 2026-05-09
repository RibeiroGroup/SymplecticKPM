import os, sys
from dataclasses import dataclass

sys.path.append(os.getcwd() + '/core')

import numpy as np

from nufft import NUFFT
from core.utils import symplectic_power_iteration

class PhononPolaritonHessianOperator:
    """
    Object for representing the Pseudo-Hessian matrix as an operator.
    Note that the Hessian matrix has the form:
    [ Phi  I^T  0    R^T ]
    [ I    Q_C  0    0   ]
    [ 0    0    Pi   0   ]
    [ R    0    0    P_C ]
    for Phi the block of matter matter position-like operator
        Pi is the block of matter matter momentum-like operator
        Q_C, P_C are block of photon position and momentum operator
        I, R are the imaginary and real of the photon - phonon interaction
    """
    def __init__(self, phonon, field, Omega_R, nthreads):
        """
        Args:
            + phonon (core.phonon.Phonon).
            + field (core.electromagnetic.OpticalCavity)
            + Omega_R (float): the coupling strength
        """

        self.fft = NUFFT(
            R = phonon.sites, 
            K = field.k_vector_int ,
            Lx = phonon.Lx, 
            Ly = phonon.Ly, 
            Lz = phonon.Lz, 
            Omega_R = Omega_R,
            nthreads = nthreads
            )

        self.phonon = phonon
        self.field = field

        # Support both legacy objects exposing `.vecdot` directly and the
        # newer `generate_hessian(return_operator=True)` API.
        if hasattr(self.phonon, "vecdot"):
            self._phonon_hessian = self.phonon
        elif hasattr(self.phonon, "generate_hessian"):
            self._phonon_hessian = self.phonon.generate_hessian(return_operator = True)
        else:
            raise AttributeError("phonon object must provide vecdot() or generate_hessian(return_operator=True)")

        if hasattr(self.field, "vecdot"):
            self._field_hessian = self.field
        elif hasattr(self.field, "generate_hessian"):
            self._field_hessian = self.field.generate_hessian(return_operator = True)
        else:
            raise AttributeError("field object must provide vecdot() or generate_hessian(return_operator=True)")

        # Number of phonon modes
        self.N1 = getattr(self.phonon, "N_phonon", getattr(self.phonon, "N", len(self.phonon.sites)))
        # Number of EM modes (half of which is the number of k-vectors)
        self.N2 = len(self.field.k_vector) * 2

        self.N = self.N1 + self.N2

        self.wC = field.omega
        self.wC2 = np.tile(self.wC, 2)

        self.g = Omega_R

        self.phonon_indices = np.arange(0, self.N1)
        self.photon_indices = np.arange(self.N1, self.N)

    def _vecdot_diagonal(self, vec1, vec2, vec3, vec4):
        """
        Helper method for calculating the matrix-vector product between
        the Hessian diagonal and the stochastic vector.
        """

        # Reuse the phonon operator implementation for the phonon
        # (q, p) blocks, which also preserves any phonon-side options
        # such as dispersive nearest-neighbor contributions.
        phonon_vec = np.hstack([vec1, vec3])
        phonon_w = self._phonon_hessian.vecdot(phonon_vec)

        field_vec = np.hstack([vec2, vec4])
        field_w = self._field_hessian.vecdot(field_vec)
        out_dtype = np.result_type(phonon_w.dtype, field_w.dtype, np.float64)
        w = np.zeros((vec1.shape[0], 2 * self.N), dtype=out_dtype)

        # Dipole self-energy is part of the polaritonic Hessian.
        w[:, :self.N1] = phonon_w[:, :self.N1] + (self.g ** 2 / 2) * vec1
        w[:, self.N : self.N + self.N1] = phonon_w[:, self.N1:]

        # Reuse cavity Hessian operator for photon (q, p) blocks.
        w[:, self.N1 : self.N] = field_w[:, :self.N2]
        w[:, self.N + self.N1 : 2 * self.N] = field_w[:, self.N2:]

        return w

    def _vecdot_leftmost_column_blocks(self, vec1, nvec):
        """
        Helper method for evaluating the leftmost column operation on
        the stochastic vector (see matrix form above), excluding the diagonal part

        sum over position r: w(k) = u(r) v e^{ikr}, v is stochsatic vector
        """

        v_ux = np.array(
                np.tile(self.phonon.u[:,0][np.newaxis,:], (nvec,1)) * vec1, dtype = np.complex128
                )

        v_uy = np.array(
                np.tile(self.phonon.u[:,1][np.newaxis,:], (nvec,1)) * vec1, dtype = np.complex128
                )

        v_uz = np.array(
                np.tile(self.phonon.u[:,2][np.newaxis,:], (nvec,1)) * vec1, dtype = np.complex128
                )

        sum_sin_x, sum_cos_x = self.fft.sum_over_kvector(v_ux) # shape nvec x n_kvec
        sum_sin_y, sum_cos_y = self.fft.sum_over_kvector(v_uy)
        sum_sin_z, sum_cos_z = self.fft.sum_over_kvector(v_uz)

        sum_sin = np.stack([sum_sin_x, sum_sin_y, sum_sin_z], axis=2)  # (nvec, n_kvec, 3)
        sum_cos = np.stack([sum_cos_x, sum_cos_y, sum_cos_z], axis=2)  # (nvec, n_kvec, 3)
        
        # TE mode

        vecdot_te = self.g * (sum_sin * self.field.eta[None, :, :]).sum(axis=2)         # (nvec, n_kvec)

        # TM mode
        vecdot_tm = 0

        q_over_k = (self.field.kappa / self.field.k_val)[None, :]
        vecdot_tm += self.g * (sum_cos * self.field.z_vec[None, :, :]).sum(axis=2) * q_over_k         # (nvec, n_kvec)

        z_over_k = (self.field.k_vector[:,2] / self.field.k_val)[None, :]
        vecdot_tm -= 1j * self.g * (sum_sin * self.field.kappa_unit[None, :, :]).sum(axis=2) * z_over_k        # (nvec, n_kvec)

        w2 = np.hstack([vecdot_te.imag, vecdot_tm.imag]) * self.wC2[None, :]

        w4 = np.hstack([vecdot_te.real, vecdot_tm.real])

        return w2, w4

    def _vecdot_topmost_row_blocks(self, vec2, vec4, nvec):
        """
        Helper method for evaluating the topmost column operation on
        the stochastic vector (see matrix form above), excluding the diagonal part

        sum over k-vector k: 
            w(r) = wC(k) v_k Im(epsilon_k e^{ikr}) +  v'_k Re(epsilon_k e^{ikr})

        Note to AI: Making use of the formula:
        Im((wC*vec2 + 1j*vec4) * f(R)) = wC * vec2 * Im[f(R)] + vec4 * Re[f(R)]
        """

        v_ = vec2 * self.wC2[None, :] + 1j * vec4

        v_TE = v_[:, : self.N2 // 2] # let K = self.N2 // 2 = number of kvector
        v_TM = v_[:, self.N2 // 2 :]

        # TE mode evaluation for each dimension. Each vector will have dim nvec x K
        vTE_x = self.field.eta[None, :, 0] * v_TE
        vTE_y = self.field.eta[None, :, 1] * v_TE
        vTE_z = self.field.eta[None, :, 2] * v_TE

        sum_sin_te_x, _ = self.fft.sum_over_position(vTE_x) # dim = nvec x self.N1
        sum_sin_te_y, _ = self.fft.sum_over_position(vTE_y) # self.N1 == number of phonon
        sum_sin_te_z, _ = self.fft.sum_over_position(vTE_z)

        vecdot_te = (
            sum_sin_te_x * self.phonon.u[None, :, 0]
            + sum_sin_te_y * self.phonon.u[None, :, 1]
            + sum_sin_te_z * self.phonon.u[None, :, 2]
        )

        # TM mode evaluation: f_tm = cos(kz z) * z_vec - i sin(kz z) * kappa
        q_over_k = (self.field.kappa / self.field.k_val)
        z_over_k = (self.field.k_vector[:, 2] / self.field.k_val)

        vTM_z = v_TM * (self.field.z_vec[None, :, 2] * q_over_k[None, :])
        _, sum_cos_tm_z = self.fft.sum_over_position(vTM_z)
        term_cos = sum_cos_tm_z * self.phonon.u[None, :, 2]

        vTM_x = v_TM * (self.field.kappa_unit[None, :, 0] * z_over_k[None, :])
        vTM_y = v_TM * (self.field.kappa_unit[None, :, 1] * z_over_k[None, :])

        sum_sin_tm_x, _ = self.fft.sum_over_position(vTM_x)
        sum_sin_tm_y, _ = self.fft.sum_over_position(vTM_y)
        term_sin = (
            sum_sin_tm_x * self.phonon.u[None, :, 0]
            + sum_sin_tm_y * self.phonon.u[None, :, 1]
        )

        vecdot_tm = term_cos - 1j * term_sin

        w1 = self.g * np.imag(vecdot_te + vecdot_tm)

        return w1


    def vecdot(self, vec):
        """
        Evaluate the multiplication between the pseudo-Hessian matrix and the probe vector
        """
        
        assert len(vec.shape) == 2 and vec.shape[1] == 2 * self.N
        nvec = vec.shape[0]

        vec1 = vec[:,         : self.N1]
        vec2 = vec[:, self.N1 : self.N ]
        vec3 = vec[:, self.N  : self.N + self.N1]
        vec4 = vec[:, self.N + self.N1 : 2 * self.N]
        
        w = self._vecdot_diagonal(vec1, vec2, vec3, vec4)

        w2, w4 = self._vecdot_leftmost_column_blocks(vec1, nvec)

        w[: , self.N1 : self.N] += w2
        w[: , self.N + self.N1 : 2 * self.N] += w4

        w1 = self._vecdot_topmost_row_blocks(vec2, vec4, nvec)
        w[:, : self.N1] += w1

        return w

    def _J(self, vec):
        """
        Apply the matrix J with form
        [  0   I ]
        [ -I   0 ]
        to vector. The input is assume to be an array of N vector with shape [N, self.K_dim]
        """
        half_dim = self.N
        return np.hstack([vec[:, half_dim:], -vec[:, :half_dim]])

    def power_iteration(
        self, vec, max_iter = 100, tol = 1e-5
        ):
        """
        Using of the power iteration to search the largest eigenvalue
        of the operator.
        """
        assert len(vec.shape) == 1 and len(vec) == self.N * 2

        b_curr = vec[np.newaxis,:]

        eigenvalues = []
        lamb_prev = 100

        for i in range(max_iter):
            Ab = -self._J(self.vecdot(self._J(self.vecdot(b_curr))))

            b_next = Ab / np.linalg.norm(Ab[0])

            lamb = b_next[0].T @ Ab[0] / np.linalg.norm(b_next[0])
            lamb = np.sqrt(lamb)

            eigenvalues.append(lamb)

            if abs(lamb - lamb_prev) <= tol:
                break

            b_curr = b_next
            lamb_prev = lamb

        return eigenvalues[-1]

    def compute_Emax(self):
        vec = np.random.normal(size=(2 * self.N,))
        return self.power_iteration(vec)
            

@dataclass
class PhononPolaritonHessianMatrix:
    """
    Class for Pseudo-Hessian of the phonon-photon polariton
    """
    N_phonon :          int         # Number of phonon 'grid point'
    N_photon :          int
    N :                 int
    phonon_indices:     np.ndarray
    photon_indices:     np.ndarray
    phonon_hessian_block: np.ndarray
    photon_hessian_block: np.ndarray
    nn_block :          np.ndarray
    dse_block :         np.ndarray
    p_phi_block :       np.ndarray
    q_phi_block :       np.ndarray

    @property
    def diagonal(self):
        return np.hstack([
            np.diag(self.phonon_hessian_block),
            np.diag(self.photon_hessian_block)
        ])

    def __call__(self, omit_dse = False, omit_nn = False):

        n = self.N_phonon + self.N_photon
        Hess = np.zeros((2 * n, 2 * n), dtype = np.float64)

        # Fill the matter blocks directly from the phonon Hessian.
        # Phonon Hessian ordering: [q_1..q_N, p_1..p_N].
        q_slice = slice(0, self.N_phonon)
        photon_q_slice = slice(self.N_phonon, n)

        p_slice = slice(n, n + self.N_phonon)
        photon_p_slice = slice(n + self.N_phonon, 2 * n)

        q_block = self.phonon_hessian_block[: self.N_phonon, : self.N_phonon].copy()
        qp_block = self.phonon_hessian_block[: self.N_phonon, self.N_phonon : ]
        pq_block = self.phonon_hessian_block[self.N_phonon : , : self.N_phonon]
        p_block = self.phonon_hessian_block[self.N_phonon : , self.N_phonon : ]

        if omit_nn and self.nn_block is not None:
            q_block -= self.nn_block

        Hess[q_slice, q_slice] = q_block
        Hess[q_slice, p_slice] = qp_block
        Hess[p_slice, q_slice] = pq_block
        Hess[p_slice, p_slice] = p_block
        Hess[photon_q_slice, photon_q_slice] = self.photon_hessian_block[: self.N_photon, : self.N_photon]
        Hess[photon_q_slice, photon_p_slice] = self.photon_hessian_block[: self.N_photon, self.N_photon : ]
        Hess[photon_p_slice, photon_q_slice] = self.photon_hessian_block[self.N_photon : , : self.N_photon]
        Hess[photon_p_slice, photon_p_slice] = self.photon_hessian_block[self.N_photon : , self.N_photon : ]

        if not omit_dse:
            Hess[: self.N_phonon, : self.N_phonon] += self.dse_block

        Hess[: self.N_phonon, self.N_phonon : self.N_phonon + self.N_photon] = self.q_phi_block.T
        Hess[self.N_phonon : self.N_phonon + self.N_photon, : self.N_phonon] = self.q_phi_block

        Hess[: self.N_phonon, n + self.N_phonon : ] = self.p_phi_block.T
        Hess[n + self.N_phonon : , : self.N_phonon] = self.p_phi_block

        return Hess

    def half_size(self):
        return self.N_phonon + self.N_photon

    def vecdot(self, vec):
        K = self.__call__()
        return vec @ K.T

    def _J(self, vec):
        half_dim = self.N
        return np.hstack([vec[:, half_dim:], -vec[:, :half_dim]])

    def compute_Emax(self):
        vec = np.random.normal(size=(2 * self.N,))
        return float(symplectic_power_iteration(self, vec))

def construct_hessian_matrix(
        phonon, field, Omega_R
        ):

    #===== INITIALIZATION =====
    N_phonon = len(phonon.sites)
    N_photon = len(field.omega) * 2

    wC = np.tile(field.omega, 2)

    # Build phonon Hessian matrix using either the newer API
    # (`generate_hessian(return_operator=False)`) or legacy cached field.
    phonon_hessian_block = None
    if hasattr(phonon, "generate_hessian"):
        phonon_hessian_block = phonon.generate_hessian(return_operator = False)
    elif hasattr(phonon, "hessian_matrix") and phonon.hessian_matrix is not None:
        phonon_hessian_block = phonon.hessian_matrix

    if phonon_hessian_block is None:
        raise AttributeError(
            "phonon object must provide generate_hessian(return_operator=False) "
            "or a precomputed hessian_matrix"
        )
    if phonon_hessian_block.shape != (2 * N_phonon, 2 * N_phonon):
        raise ValueError("phonon Hessian matrix has unexpected shape")

    #===== CALCULATING f_kl(R) - SPATIAL PROFILE OF THE FIELD =====
    R = phonon.sites

    # fte, ftm has shape [K, N, 3]
    fte, ftm = field.eval_mode_function(R)

    # now, the array of all mode function has shape [2K, N ,3]
    mode_func = np.vstack([fte, ftm])

    # Photon Hessian is block-diagonal in canonical coordinates.
    photon_hessian_block = np.block([
        [np.diag(wC**2), np.zeros((N_photon, N_photon))],
        [np.zeros((N_photon, N_photon)), np.eye(N_photon)]
    ])

    phonon_indices = np.arange(0, N_phonon)
    # Indices for photon-position block in the first half of the Hessian.
    # PhotonProjector will mirror these to the second half (momenta).
    photon_indices = np.arange(N_phonon, N_phonon + N_photon)

    #===== FORMING THE DIPOLE SELF-ENERGY =====
    dse_block = np.diag([Omega_R ** 2 / 2] * N_phonon) 

    Omega_R = Omega_R * np.ones((N_photon, N_phonon))

    #===== CALCULATING THE TERM u . f_kl(R) =====
    # calculate the dot product u.f_{kl}, result in array with shape 
    # 2K x N or N_photon x N_phonon
    fk_dot_u = np.einsum('kni,ni->kn', mode_func, phonon.u)

    wC_ = np.tile(wC[:,np.newaxis], (1, N_phonon))

    # ===== FORMING THE q . phi AND p. phi BLOCK =====
    q_phi_block = Omega_R * wC_ * np.imag(fk_dot_u)

    p_phi_block = Omega_R * np.real(fk_dot_u)

    # Nearest-neighbor contribution inferred from the phonon Hessian q-block.
    # This allows omit_nn=True to remove dispersive terms while using the
    # phonon-provided Hessian block by default.
    q_from_phonon = phonon_hessian_block[:N_phonon, :N_phonon]
    q_onsite = np.diag(phonon.M * phonon.wM**2)
    nn_block = q_from_phonon - q_onsite

    if np.allclose(nn_block, 0):
        nn_block = None

    return PhononPolaritonHessianMatrix(
            N_phonon = N_phonon, 
            N_photon = N_photon,
            N = N_phonon + N_photon,
            photon_indices = photon_indices,
            phonon_indices = phonon_indices,
            phonon_hessian_block = phonon_hessian_block,
            photon_hessian_block = photon_hessian_block,
            dse_block = dse_block,
            p_phi_block = p_phi_block,
            q_phi_block = q_phi_block,
            nn_block = nn_block
            )
