import os, sys
import pickle
import time

path = '/'.join(os.getcwd().split('/')[:-1])
sys.path.append(path)

import numpy as np

from core.utils import power_iteration

class BaseApproxSqrtMatrix:
    def __init__(
            self, 
            matrix, 
            matrix_dim,
            pad_ = 1.05, 
            skip_rescale = False,
            dtype = np.complex128
            ):
        
        if hasattr(matrix, 'vecdot'):
            _M = lambda vec: matrix.vecdot(vec)
        elif isinstance(matrix, np.ndarray) and len(matrix.shape) == 2: 
            _M = lambda vec: vec @ matrix
        else:
            raise Exception("M has to either class equipped with vecdot or 2D array")   

        self.matrix_dim = matrix_dim   

        if skip_rescale:
            self._scaled_M = lambda vec: _M(vec)
            self.pad = 1
        else:
            probe = np.random.normal(size = (self.matrix_dim))
            self.pad = pad_ * power_iteration(operator=_M, vec=probe)

            self._scaled_M = lambda vec: _M(vec) / self.pad

        self.dtype = dtype

class ChebyshevApproxSqrtMatrix(BaseApproxSqrtMatrix):
    def __init__(
            self, 
            matrix, 
            matrix_dim, 
            cheb_deg, 
            pad_ = 1.05, 
            skip_rescale = False,
            dtype = np.complex128
            ):

        chebpoly = np.polynomial.chebyshev.Chebyshev(np.zeros(1))

        data_x = np.linspace(1e-4, 1, 1000)
        data_y = np.sqrt(data_x)

        self.cheb_deg = cheb_deg
        self.chebpoly = chebpoly.fit(
            data_x,
            data_y,
            deg=cheb_deg,
            domain=np.array([0, 1]),
            window=np.array([-1, 1]),
        )

        self.cheb_coef = self.chebpoly.coef

        super().__init__(matrix, matrix_dim, pad_, skip_rescale, dtype)

    def _shifted_scaled_M(self, vec):
        return 2 * self._scaled_M(vec) - vec

    def vecdot(self, vec):

        num_probes = vec.shape[0]
        assert vec.shape[1] == self.matrix_dim

        alpha = np.zeros(
            (self.cheb_deg + 1, num_probes, self.matrix_dim),
            dtype = np.complex128
            )

        alpha[0, :, :] = vec
        alpha[1, :, :] = self._shifted_scaled_M(vec)

        for i in range(2, self.cheb_deg + 1):
            alpha[i, :, :] = 2 * self._shifted_scaled_M(alpha[i-1, :, :]) - alpha[i-2, :, :]

        result = np.sum(alpha * self.cheb_coef[:, np.newaxis, np.newaxis], axis = 0)

        return np.asarray(result * np.sqrt(self.pad), dtype=self.dtype)

    def get_approx_mat(self, M):

        assert isinstance(M, np.ndarray) and len(M.shape) == 2

        M_prev = np.eye(M.shape[0])
        result = M_prev * self.cheb_coef[0]

        M_curr = 2 * M - np.eye(M.shape[0])
        result +=  M_curr * self.cheb_coef[1]

        for i in range(2, self.cheb_deg + 1):
            M_next = 2 * (2 * M - np.eye(M.shape[0])) @ M_curr - M_prev
            result += M_next * self.cheb_coef[i]
            M_prev, M_curr = M_curr, M_next

        return result


class LanczosApproxSqrtMatrix(BaseApproxSqrtMatrix):
    def __init__(
            self,
            matrix,
            matrix_dim,
            lanczos_deg,
            pad_ = 1.05,
            skip_rescale = False,
            dtype = np.complex128
            ):
        self.lanczos_deg = lanczos_deg
        super().__init__(matrix, matrix_dim, pad_, skip_rescale, dtype)

    def _matvec(self, vec):
        out = np.asarray(self._scaled_M(vec))
        if out.shape != vec.shape:
            raise ValueError(
                "scaled matrix operator returned unexpected shape: "
                f"{out.shape} for input {vec.shape}"
            )
        return np.asarray(out, dtype=np.result_type(out.dtype, np.float64))

    def _lanczos_sqrt_batch(self, vec):
        vec = np.asarray(vec, dtype=np.result_type(vec.dtype, np.float64))
        if vec.ndim != 2 or vec.shape[1] != self.matrix_dim:
            raise ValueError(
                f"expected an array of shape (nvec, {self.matrix_dim}), got {vec.shape}"
            )

        nvec = vec.shape[0]
        max_steps = min(self.lanczos_deg, self.matrix_dim)

        beta0 = np.linalg.norm(vec, axis=1)
        nonzero = ~np.isclose(beta0, 0.0)
        if not np.any(nonzero):
            return np.zeros((nvec, self.matrix_dim), dtype=self.dtype)

        q_prev = np.zeros((nvec, self.matrix_dim), dtype=vec.dtype)
        q_curr = np.zeros((nvec, self.matrix_dim), dtype=vec.dtype)
        q_curr[nonzero] = vec[nonzero] / beta0[nonzero, None]

        basis = np.zeros((nvec, max_steps, self.matrix_dim), dtype=vec.dtype)
        alpha = np.zeros((nvec, max_steps), dtype=vec.dtype)
        beta = np.zeros((nvec, max_steps), dtype=vec.dtype)
        active = nonzero.copy()

        for step in range(max_steps):
            basis[active, step, :] = q_curr[active]

            q_next = self._matvec(q_curr) - beta[:, step - 1:step] * q_prev if step > 0 else self._matvec(q_curr)
            alpha_step = np.einsum("ij,ij->i", q_next.conj(), q_curr).real
            q_next = q_next - alpha_step[:, None] * q_curr
            beta_step = np.linalg.norm(q_next, axis=1)

            alpha[:, step] = np.where(active, alpha_step, 0.0)
            beta[:, step] = np.where(active, beta_step, 0.0)

            next_active = active & ~np.isclose(beta_step, 0.0)
            if step + 1 < max_steps and np.any(next_active):
                q_prev[next_active] = q_curr[next_active]
                q_curr[next_active] = q_next[next_active] / beta_step[next_active, None]

                deactivated = active & ~next_active
                if np.any(deactivated):
                    q_prev[deactivated] = 0.0
                    q_curr[deactivated] = 0.0
            elif step + 1 < max_steps:
                q_prev[:] = 0.0
                q_curr[:] = 0.0

            active = next_active
            if not np.any(active):
                break

        T = np.zeros((nvec, max_steps, max_steps), dtype=vec.dtype)
        diag_idx = np.arange(max_steps)
        T[:, diag_idx, diag_idx] = alpha
        if max_steps > 1:
            off_idx = np.arange(max_steps - 1)
            T[:, off_idx, off_idx + 1] = beta[:, :-1]
            T[:, off_idx + 1, off_idx] = beta[:, :-1]

        eigvals, eigvecs = np.linalg.eigh(T)
        if np.any(eigvals[nonzero] < -1e-12):
            raise ValueError(
                "Lanczos tridiagonal has negative eigenvalues; "
                "matrix square root requires a positive semidefinite operator."
            )

        sqrt_eigvals = np.sqrt(np.clip(eigvals, 0.0, None))
        first_col = eigvecs[:, 0, :]
        coeff = np.einsum("nij,nj->ni", eigvecs, sqrt_eigvals * first_col.conj())

        result = beta0[:, None] * np.einsum("nkd,nk->nd", basis, coeff)
        result[~nonzero] = 0.0
        return np.asarray(result, dtype=self.dtype)

    def vecdot(self, vec):
        vec = np.asarray(vec)

        if vec.ndim == 1:
            out = self._lanczos_sqrt_batch(vec[np.newaxis, :])[0]
            return np.asarray(out * np.sqrt(self.pad), dtype=self.dtype)

        if vec.ndim != 2:
            raise ValueError("vec must be 1D or 2D")
        if vec.shape[1] != self.matrix_dim:
            raise ValueError(
                f"last dimension of vec must be {self.matrix_dim}, got {vec.shape[1]}"
            )

        result = self._lanczos_sqrt_batch(vec)
        return np.asarray(result * np.sqrt(self.pad), dtype=self.dtype)
