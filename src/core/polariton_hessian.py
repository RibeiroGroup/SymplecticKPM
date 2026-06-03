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

from core.nufft import NUFFT

from scipy.sparse.linalg import LinearOperator

def calculate_rabi_splitting(coupling_strength_au, phonon):

    coupling_strength = float(coupling_strength_au)
    mean_mass = float(np.mean(np.asarray(phonon.masses, dtype=np.float64)))
    omega_r = float(coupling_strength * np.sqrt(mean_mass) / np.sqrt(phonon.N))

    return omega_r

class BasePolaritonHessian(LinearOperator):
    """
    Polariton Hessian operator. It has matrix-vector/matrix multiplication
    inherited form scipy.sparse.linalg.LinearOperator.
    """
    def __init__(
            self, 
            matter, 
            field, 
            coupling_strength, 
            dtype = np.complex64
            ):

        self.matter = matter
        self.field = field

        self._matter_hessian = self.matter.get_hessian(form = 'operator')
        assert isinstance(self._matter_hessian, LinearOperator)
      
        self._field_hessian = self.field.get_hessian(form = 'operator')
        assert isinstance(self._field_hessian, LinearOperator)

        self.N1 = len(self.matter.sites)
        self.N2 = self.field.N_photon
        self.N = self.N1 + self.N2

        self.matter_half_indices = np.arange(0, self.N1)
        self.photon_half_indices = np.arange(self.N1, self.N)

        self.wC = self.field.omega
        self.wC2 = np.tile(self.wC, 2)
        self.g = coupling_strength

        super().__init__(shape = (self.N * 2, self.N * 2), dtype = dtype)

    def _vecdot_diagonal(self, vec1, vec2, vec3, vec4):
        """
        Helper method for calculating the diagonal contribution.
        """
        matter_vec = np.vstack([vec1, vec3])
        matter_w = self._matter_hessian.matmat(matter_vec)

        w = np.zeros((2 * self.N, vec1.shape[1]), dtype=vec1.dtype)

        # Dipole self-energy is part of the polaritonic Hessian.
        w[:self.N1, :] = matter_w[:self.N1, :] + (self.g ** 2 / 2) * vec1
        w[self.N:self.N + self.N1, :] = matter_w[self.N1:, :]

        field_vec = np.vstack([vec2, vec4])
        field_w = self._field_hessian.matmat(field_vec)
        w[self.N1:self.N, :] = field_w[:self.N2, :]
        w[self.N + self.N1:2 * self.N, :] = field_w[self.N2:, :]

        return w
    
    def _vecdot_leftmost_column_blocks(self, vec1):
        raise NotImplementedError

    def _vecdot_topmost_row_blocks(self, vec2, vec4):
        raise NotImplementedError
    
    def _matmat(self, X):
        """
        Evaluate the multiplication between the pseudo-Hessian matrix and a batch of vectors.
        """

        vec1 = X[:self.N1, :]
        vec2 = X[self.N1:self.N, :]
        vec3 = X[self.N:self.N + self.N1, :]
        vec4 = X[self.N + self.N1:2 * self.N, :]

        w = self._vecdot_diagonal(vec1, vec2, vec3, vec4)

        w2, w4 = self._vecdot_leftmost_column_blocks(vec1)
        w[self.N1:self.N , :] += w2
        w[self.N + self.N1:2 * self.N , :] += w4

        w1 = self._vecdot_topmost_row_blocks(vec2, vec4)
        w[:self.N1 , :] += w1

        return w

    def _matvec(self, x):
        """
        Evaluate the multiplication between the pseudo-Hessian matrix and one vector.
        """
        x = np.asarray(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError(
                "BasePolaritonHessian._matvec expects a one-dimensional vector, "
                f"or a single-column vector, got shape {x.shape}."
            )
        if x.shape[0] != self.shape[1]:
            raise ValueError(
                "BasePolaritonHessian._matvec received a vector with incompatible "
                f"length {x.shape[0]}; expected {self.shape[1]}."
            )

        result = self._matmat(x[:, None])[:, 0]
        if input_was_column:
            return result[:, None]
        return result
    
class PolaritonHessianDense(BasePolaritonHessian):
    def __init__(
            self,
            matter, 
            field, 
            coupling_strength, 
            dtype = np.complex64,
            ):
        
        super().__init__(matter, field, coupling_strength, dtype)

        #===== CALCULATING f_kl(R) - SPATIAL PROFILE OF THE FIELD =====
        R = matter.sites

        # fte, ftm has shape [K, N, 3]
        fte, ftm = field.eval_mode_function(R)

        # now, the array of all mode function has shape [2K, N ,3]
        mode_func = np.vstack([fte, ftm])

        Omega_R = self.g * np.ones((self.N2, self.N1), dtype = dtype)

        #===== CALCULATING THE TERM u . f_kl(R) =====
        # calculate the dot product u.f_{kl}, result in array with shape 
        # 2K x N or N_photon x N_matter
        fk_dot_u = np.einsum('kni,ni->kn', mode_func, matter.u)

        wC_ = np.tile(self.wC2[:,np.newaxis], (1, self.N1))

        # ===== FORMING THE q . phi AND p. phi BLOCK =====
        self.qq_block = Omega_R * wC_ * np.imag(fk_dot_u)

        self.pq_block = Omega_R * np.real(fk_dot_u)

    def _vecdot_leftmost_column_blocks(self, vec1):
        """
        Evaluate the dense off-diagonal matter-to-field blocks.

        vec1 has shape (N_matter, nvec). The returned arrays have shape
        (N_photon, nvec), matching the photon q and p rows.
        """
        w2 = self.qq_block @ vec1
        w4 = self.pq_block @ vec1
        return w2, w4

    def _vecdot_topmost_row_blocks(self, vec2, vec4):
        """
        Evaluate the dense off-diagonal field-to-matter blocks.

        vec2 and vec4 have shape (N_photon, nvec). The returned array has
        shape (N_matter, nvec), matching the matter q rows.
        """
        return self.qq_block.T @ vec2 + self.pq_block.T @ vec4

class PolaritonHessianNUFFT(BasePolaritonHessian):
    def __init__(
            self, 
            matter, 
            field, 
            coupling_strength, 
            dtype = np.complex64,
            eps = 1e-6,
            nthreads=None
            ):
        
        self.fft = NUFFT(
            R=matter.sites,
            K=field.k_vector_int,
            Lx=matter.Lx,
            Ly=matter.Ly,
            Lz=matter.Lz,
            Omega_R=coupling_strength,
            eps = eps,
            nthreads=nthreads,
        )

        super().__init__(matter, field, coupling_strength, dtype)
    
    
    def _vecdot_leftmost_column_blocks(self, vec1):
        """
        Evaluate the off-diagonal matter-to-field blocks.
            vec1 (np.ndarray): have shape N_atoms x nvec
        """
        nvec = vec1.shape[1]

        # v_ux (and two others) have shape nvec x N atoms
        v_ux = np.array(
            self.matter.u[:, 0][:, np.newaxis] * vec1,
            dtype=np.complex128,
        )
        v_uy = np.array(
            self.matter.u[:, 1][:, np.newaxis] * vec1,
            dtype=np.complex128,
        )
        v_uz = np.array(
            self.matter.u[:, 2][:, np.newaxis] * vec1,
            dtype=np.complex128,
        )

        v_u = np.hstack([v_ux, v_uy, v_uz]).T

        # should return 3 * nvec x N_photon shape 
        sum_sin, sum_cos = self.fft.sum_over_kvector(v_u)

        # reshape to (3 x nvecs x N_photon) transpose to (nvec x N_photons x 3)
        sum_sin = sum_sin.reshape(3, nvec, -1).transpose(1,2,0)
        sum_cos = sum_cos.reshape(3, nvec, -1).transpose(1,2,0)

        # eval eta \cdot [v.u.f_k(R)], therefore should return shape nvec x N_photon
        vecdot_te = self.g * (sum_sin * self.field.eta[None, :, :]).sum(axis=2)

        vecdot_tm = 0
        q_over_k = (self.field.kappa / self.field.k_val)[None, :] # 1 x N_photons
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

        return w2.T, w4.T

    def _vecdot_topmost_row_blocks(self, vec2, vec4):
        """
        Evaluate the off-diagonal field-to-matter blocks.
        """
        # the input should have the shape N_photon x nvecs, which is transposed
        # to nvecs x N_photon
        v_ = (vec2 * self.wC2[:, None] + 1j * vec4).T
        nvec = v_.shape[0]

        v_te = v_[:, :self.N2 // 2]
        v_tm = v_[:, self.N2 // 2:]

        vte_x = self.field.eta[None, :, 0] * v_te
        vte_y = self.field.eta[None, :, 1] * v_te
        vte_z = self.field.eta[None, :, 2] * v_te

        v_te_components = np.vstack([vte_x, vte_y, vte_z])
        sum_sin_te, _ = self.fft.sum_over_position(v_te_components)
        sum_sin_te = sum_sin_te.reshape(3, nvec, -1).transpose(1, 2, 0)

        vecdot_te = (sum_sin_te * self.matter.u[None, :, :]).sum(axis=2)

        q_over_k = self.field.kappa / self.field.k_val
        z_over_k = self.field.k_vector[:, 2] / self.field.k_val

        vtm_z = v_tm * (self.field.z_vec[None, :, 2] * q_over_k[None, :])
        vtm_x = v_tm * (self.field.kappa_unit[None, :, 0] * z_over_k[None, :])
        vtm_y = v_tm * (self.field.kappa_unit[None, :, 1] * z_over_k[None, :])

        v_tm_components = np.vstack([vtm_z, vtm_x, vtm_y])
        sum_sin_tm, sum_cos_tm = self.fft.sum_over_position(v_tm_components)
        sum_sin_tm = sum_sin_tm.reshape(3, nvec, -1)
        sum_cos_tm = sum_cos_tm.reshape(3, nvec, -1)

        term_cos = sum_cos_tm[0] * self.matter.u[None, :, 2]
        term_sin = (
            sum_sin_tm[1] * self.matter.u[None, :, 0]
            + sum_sin_tm[2] * self.matter.u[None, :, 1]
        )

        vecdot_tm = term_cos - 1j * term_sin
        return (self.g * np.imag(vecdot_te + vecdot_tm)).T


class UnityProjector(LinearOperator):
    def __init__(self, operator_dim, dtype = np.complex128):
        super().__init__(
            shape = (operator_dim, operator_dim),
            dtype = dtype
            )

    def _vecmat(self, x):
        return x

    def _matmat(self, X):
        return X
    
    def _rvecmat(self, x):
        return x

    def _rmatmat(self, X):
        return X

class IndicesProjector(UnityProjector):
    def __init__(
            self, 
            operator = None,
            operator_dim = None, 
            indices = None, 
            projection = None,
            dtype = np.complex128):
        """
        
        """

        super().__init__(operator_dim=operator_dim, dtype=dtype)

        if operator is not None and operator_dim is not None and indices is not None:
            raise Exception('IndicesProjector does not expected all three arguments to be provided!')
        
        elif operator is not None:
            assert isinstance(operator, BasePolaritonHessian)
            operator_dim = operator.shape[0]
            if projection == 'photon':
                indices = operator.photon_half_indices
            elif projection == 'matter':
                indices = operator.matter_half_indices
            else:
                raise Exception("'projection' is expected to be either 'photon' or 'matter'")

        elif operator_dim is not None and indices is not None:
            pass

        else:
            raise Exception

        self.photon_indices = np.zeros(operator_dim, dtype = bool)

        half_dim = operator_dim // 2

        if np.max(indices) >= half_dim:

            self.photon_indices[indices] = True

        elif np.max(indices) < operator_dim // 2:

            self.photon_indices[:half_dim][indices] = True
            self.photon_indices[half_dim:][indices] = True

        self.operator_dim = operator_dim
        self.dtype = dtype

    def _matmat(self, X):
        vec = np.asarray(X, dtype = self.dtype)
        return vec * self.photon_indices[:, np.newaxis]

    def _matvec(self, x):
        x = np.asarray(x)
        if x.ndim == 2 and x.shape[1] == 1:
            return x * self.photon_indices[:, np.newaxis]
        return x * self.photon_indices
    
    def rmatmat(self, X):
        return self._matmat(X)
    
    def rmatvec(self, x):
        return self._rmatvec(x)
