import os, sys
import pickle
import time

path = '/'.join(os.getcwd().split('/')[:-1])
sys.path.append(path)

import numpy as np
from core.precision import resolve_precision
from scipy.sparse.linalg import LinearOperator
try:
    from cupyx.scipy.sparse.linalg import LinearOperator as CuPyLinearOperator
except ImportError:  # pragma: no cover - cupy is optional
    CuPyLinearOperator = None

        
class LanczosApproxSqrtMatrixMixin:
    """
    Lanczos algorithm for approximating the action of a matrix function, e.g. 
    approximating y = sqrt(M)x without having to explicitly forming sqrt(M).
    
    Parameters:
    -----------
    operator : np.ndarray or LinearOperator
        The operator represent the matrix whose square root action is approximated
    lanczos_deg : int 
        The maximum number of Lanczos iterations
    tol : float
        Tolerance of deviation for which the Lanczos iteration are terminated.
        The deviation is calculated by Root Mean Square Deviation between sqrt{K} @ X
        calculated at the current iteration, and the previous sqrt{K} @ X from the last
        tolerance check.
    check_tol : int
        Compute the tolerance for every N=check_tol iterations
    dtype : 
        Public LinearOperator data type.
    work_dtype :
        Internal Lanczos basis data type. For real symmetric operators applied to
        real probes, this can be a real dtype even if the later HKPM recurrence is
        complex.

    Notes:
    ------
    This is the implementation of the algorithm from this paper: 
    "https://arxiv.org/pdf/1708.07788"
    
        
    """
    def _init_lanczos_sqrt(
            self,
            operator,
            lanczos_deg,
            tol = 1e-5,
            check_tol = 10,
            dtype = np.complex64,
            work_dtype = None,
            lanczos_process = "batch",
            xp = np
            ):
        
        self.xp = xp
        self._M = lambda vec: operator @ vec
        
        self.lanczos_deg = lanczos_deg

        self.operator_dim = operator.shape[0]   

        if lanczos_process not in ("batch", "single"):
            raise ValueError("lanczos_process must be either 'batch' or 'single'")
        self.lanczos_process = lanczos_process

        if not isinstance(check_tol, int) or check_tol <= 0:
            raise ValueError("check_tol must be a positive integer")

        self.tol = tol

        self.check_tol = check_tol

        self.dtype = resolve_precision(dtype).complex_dtype
        if work_dtype is None:
            work_dtype = resolve_precision(dtype).real_dtype
        self.work_dtype = np.dtype(work_dtype)

    def _as_work_array(self, values):
        values = self.xp.asarray(values)
        if np.issubdtype(self.work_dtype, np.floating) and np.issubdtype(
                values.dtype,
                np.complexfloating,
                ):
            imag_norm = self.xp.linalg.norm(self.xp.imag(values))
            if self._scalar(imag_norm) > 1e-10:
                raise ValueError(
                    "LanczosApproxSqrtMatrix received a complex operator output "
                    "while using a real work_dtype. Use a complex work_dtype or "
                    "check that the Hessian action preserves real vectors."
                )
            values = self.xp.real(values)
        return values.astype(self.work_dtype, copy=False)

    def _scalar(self, value):
        if hasattr(value, "item"):
            return value.item()
        return value

    def _batch_lanczos_process(self, vec, lanczos_deg):
        """
        Building the Krylov basis and computing the alpha and beta coefficient
        """
        xp = self.xp
        vec = self._as_work_array(vec)

        # assume vec to have nvecs x N vector
        Mdim = vec.shape[0]
        nvecs = vec.shape[1]

        assert Mdim == self.operator_dim

        alpha_list = xp.full((lanczos_deg, nvecs), xp.nan, dtype=self.work_dtype)

        # beta list will contain [beta_2, beta_3, ..., beta_k, beta_{k+1}], which has k element
        # beta_0 is excluded as it is 0
        # when building the tridiagonal matrix, the last element will be excluded
        beta_list  = xp.full((lanczos_deg, nvecs), xp.nan, dtype=self.work_dtype)

        # list of Q [Q_1, Q_2 , Q_3, ..., Q_k, Q_{k+1}]
        # the first Q_1 is the initially provided vector
        # note that there are one more Q compare to alpha's
        allq_list = xp.full(
                (lanczos_deg + 1, Mdim, nvecs),
                xp.nan,
                dtype=self.work_dtype
                )

        active_list = xp.arange(nvecs)

        vec_norm = xp.linalg.norm(vec, axis = 0)
        if self._scalar(xp.any(xp.isclose(vec_norm, 0.0, atol=1e-14))):
            raise ValueError("LanczosApproxSqrtMatrix cannot normalize zero input vectors")

        q_prev = xp.zeros(vec.shape, dtype=self.work_dtype)
        q_curr = vec / vec_norm[None, :]

        allq_list[0, :, :] = q_curr

        beta_curr = xp.zeros(nvecs, dtype=self.work_dtype)

        def refill_scalars(values, active_indices):
            refill_array = xp.full(nvecs, xp.nan, dtype=values.dtype)
            refill_array[active_indices] = values
            return refill_array

        def refill_vectors(values, active_indices):
            refill_array = xp.full((Mdim, nvecs), xp.nan, dtype=self.work_dtype)
            refill_array[:, active_indices] = values
            return refill_array

        ###########################
        prev_matmat = None
        ############################

        for i in range(lanczos_deg):

            # variable with trailing dash mean array with no drop out element.
            # no trailing mean with dropout element fill in with np.nan

            # extract data of only active probe for q_i, q_{i-1}, and beta_{i}
            q_curr_ = q_curr[:, active_list]
            q_prev_ = q_prev[:, active_list]
            beta_curr_ = beta_curr[active_list]

            # calculating q_{i+1}, which has the shape of N x nvecs
            q_next_ = self._M(q_curr_) - beta_curr_[None, :] * q_prev_
            q_next_ = self._as_work_array(q_next_)

            # calculating alpha_{i}, each is a scalar for each probe, thus has shape nvecs
            alpha_curr_ = xp.einsum('ij,ij->j', q_next_, q_curr_.conj())

            q_next_ = q_next_ - alpha_curr_[None,:] * q_curr_

            # calculating beta_{i+1}, each is a scalar for each probe, thus has shape nvecs
            beta_next_ = xp.linalg.norm(q_next_, axis = 0)

            # add alpha and beta to the list
            alpha_list[i, :] = refill_scalars(alpha_curr_, active_list)

            # drop probes whose next Lanczos vector vanishes
            keep_mask = ~xp.isclose(beta_next_, 0.0, atol=1e-10)
            if not self._scalar(xp.any(keep_mask)):
                break

            q_next_ = q_next_[:, keep_mask] / beta_next_[None, keep_mask]
            beta_next_ = beta_next_[keep_mask]
            active_list = active_list[keep_mask]

            q_next = refill_vectors(q_next_, active_list)
            beta_next = refill_scalars(beta_next_, active_list)

            beta_list[i, :] = beta_next # note that i=0 correspond to beta_2 (the first non-zero beta)
            allq_list[i + 1, :, :] = q_next

            q_curr, q_prev, beta_curr = q_next, q_curr, beta_next

            ###############################################################
            ### Calculating the change in each Lanczos update
            ###############################################################

            if i % self.check_tol == 0:
                curr_matmat = self._compute_matmat_from_lanczos(
                        X = vec, 
                        alpha_list = alpha_list[:i + 1],
                        beta_list = beta_list[:i + 1],
                        allq_list = allq_list[:i + 2],
                        vec_norm = vec_norm
                    )
                
                if prev_matmat is None:
                    prev_matmat = curr_matmat
                    continue
                
                rmsd = xp.sqrt(xp.mean(xp.abs(curr_matmat - prev_matmat)**2))
                rmsd_value = self._scalar(rmsd)
                print(f"Lanczos iteration # {i}, RMSD = ", rmsd_value)

                if rmsd_value < self.tol:
                    break

                prev_matmat = curr_matmat

        return alpha_list, beta_list, allq_list, vec_norm

    def _lanczos_process(self, vec, lanczos_deg):
        """
        Build a Krylov basis for one probe vector.

        This is the low-memory alternative to _batch_lanczos_process.  It
        stores Q with shape (lanczos_deg + 1, operator_dim) for a single vector
        and should be used when the batched Q tensor would exceed device memory.
        """
        xp = self.xp
        vec = self._as_work_array(vec)
        if vec.ndim == 2 and vec.shape[1] == 1:
            vec = vec[:, 0]
        if vec.ndim != 1:
            raise ValueError(
                "LanczosApproxSqrtMatrix._lanczos_process expects one vector, "
                f"got shape {vec.shape}."
            )

        Mdim = vec.shape[0]
        assert Mdim == self.operator_dim

        alpha_list = xp.full(lanczos_deg, xp.nan, dtype=self.work_dtype)
        beta_list = xp.full(lanczos_deg, xp.nan, dtype=self.work_dtype)
        allq_list = xp.full(
                (lanczos_deg + 1, Mdim),
                xp.nan,
                dtype=self.work_dtype
                )

        vec_norm = xp.linalg.norm(vec)
        if self._scalar(xp.isclose(vec_norm, 0.0, atol=1e-14)):
            raise ValueError("LanczosApproxSqrtMatrix cannot normalize a zero input vector")

        q_prev = xp.zeros(vec.shape, dtype=self.work_dtype)
        q_curr = vec / vec_norm
        allq_list[0, :] = q_curr
        beta_curr = xp.asarray(0.0, dtype=self.work_dtype)

        prev_output = None

        for i in range(lanczos_deg):
            q_next = self._M(q_curr[:, None])[:, 0] - beta_curr * q_prev
            q_next = self._as_work_array(q_next)

            alpha_curr = xp.vdot(q_curr, q_next)
            q_next = q_next - alpha_curr * q_curr
            beta_next = xp.linalg.norm(q_next)

            alpha_list[i] = alpha_curr

            if self._scalar(xp.isclose(beta_next, 0.0, atol=1e-10)):
                break

            beta_list[i] = beta_next
            q_next = q_next / beta_next
            allq_list[i + 1, :] = q_next

            q_curr, q_prev, beta_curr = q_next, q_curr, beta_next

            if i % self.check_tol == 0:
                curr_output = self._compute_single_output(
                        alpha=alpha_list[:i + 1],
                        beta=beta_list[:i + 1],
                        allq=allq_list[:i + 2],
                        vec_norm=vec_norm,
                        )

                if prev_output is None:
                    prev_output = curr_output
                    continue

                rmsd = xp.sqrt(xp.mean(xp.abs(curr_output - prev_output)**2))
                rmsd_value = self._scalar(rmsd)
                print(f"Lanczos iteration # {i}, RMSD = ", rmsd_value)

                if rmsd_value < self.tol:
                    break

                prev_output = curr_output

        return alpha_list, beta_list, allq_list, vec_norm

    def _compute_single_output(self, alpha, beta, allq, vec_norm):
        xp = self.xp

        assert len(alpha.shape) == 1
        assert len(beta.shape) == 1
        assert len(allq.shape) == 2
        N = len(alpha)

        assert len(beta) <= len(alpha)
        if len(allq) == len(alpha) + 1:
            allq = allq[:-1, :]
        elif len(allq) != len(alpha):
            raise ValueError(
                "allq must contain either Q_1..Q_k or Q_1..Q_{k+1} "
                f"for {len(alpha)} Lanczos coefficients, got shape {allq.shape}"
            )

        T = xp.zeros((N, N), dtype=xp.result_type(alpha.dtype, beta.dtype))
        xp.fill_diagonal(T, alpha)

        offdiag_len = min(N - 1, len(beta))
        off_diag_idx = xp.arange(offdiag_len)
        T[off_diag_idx, off_diag_idx + 1] = beta[:offdiag_len]
        T[off_diag_idx + 1, off_diag_idx] = beta[:offdiag_len]

        eigvals, eigvecs = xp.linalg.eigh(T)
        if self._scalar(xp.any(eigvals < -1e-12)):
            raise ValueError(
                "Lanczos tridiagonal has negative eigenvalues; "
                "matrix square root requires a positive semidefinite operator."
            )
        eigvals = xp.clip(eigvals, 0.0, None)

        first_eigvec = eigvecs[0, :]
        coef = xp.einsum('ij,j->i', eigvecs, xp.sqrt(eigvals) * first_eigvec.conj())

        output = vec_norm * xp.einsum('kn,k->n',allq, coef)

        return output 

    def _compute_matmat_from_lanczos(self, X, alpha_list, beta_list, allq_list, vec_norm):
        xp = self.xp
        
        output = xp.zeros(X.shape, dtype = self.work_dtype)

        for i in range(X.shape[1]):
            alpha_count = int(self._scalar(xp.sum(~xp.isnan(alpha_list[:, i]))))
            beta_count = int(self._scalar(xp.sum(~xp.isnan(beta_list[:, i]))))
            q_count = int(self._scalar(xp.sum(xp.any(~xp.isnan(allq_list[:, :, i]), axis=1))))

            alpha = alpha_list[:alpha_count, i]
            beta = beta_list[:beta_count, i]
            allq = allq_list[:q_count, :, i]

            output[:, i] = self._compute_single_output(alpha, beta, allq, vec_norm[i])

        return output

    def _matmat(self, X):

        X = self._as_work_array(X)

        if self.lanczos_process == "single":
            xp = self.xp
            output = xp.zeros(X.shape, dtype=self.work_dtype)
            for i in range(X.shape[1]):
                lanczos_result = self._lanczos_process(X[:, i], self.lanczos_deg)
                alpha_list, beta_list, allq_list, vec_norm = lanczos_result

                alpha_count = int(self._scalar(xp.sum(~xp.isnan(alpha_list))))
                beta_count = int(self._scalar(xp.sum(~xp.isnan(beta_list))))
                q_count = int(self._scalar(xp.sum(xp.any(~xp.isnan(allq_list), axis=1))))

                output[:, i] = self._compute_single_output(
                        alpha_list[:alpha_count],
                        beta_list[:beta_count],
                        allq_list[:q_count],
                        vec_norm,
                        )
            return output

        lanczos_result = self._batch_lanczos_process(X, self.lanczos_deg)
        alpha_list, beta_list, allq_list, vec_norm = lanczos_result

        return self._compute_matmat_from_lanczos(X, alpha_list, beta_list, allq_list, vec_norm)

    def _matvec(self, x):
        x = self._as_work_array(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            result = self._matmat(x)[:, 0]
            return result[:, None]
        if x.ndim != 1:
            raise ValueError(
                "LanczosApproxSqrtMatrix._matvec expects a one-dimensional "
                f"vector or a single-column vector, got shape {x.shape}."
            )
        return self._matmat(x[:, None])[:, 0]
    
    def _rmatmat(self, X):
        return self._matmat(X)
    
    def _rmatvec(self, x):
        return self._matvec(x)


class LanczosApproxSqrtMatrixCPU(LanczosApproxSqrtMatrixMixin, LinearOperator):
    def __init__(
            self,
            operator,
            lanczos_deg,
            tol = 1e-5,
            check_tol = 10,
            dtype = np.complex64,
            work_dtype = None,
            lanczos_process = "batch",
            ):
        if not (
                isinstance(operator, LinearOperator)
                or (isinstance(operator, np.ndarray) and len(operator.shape) == 2)
                ):
            raise TypeError("operator must be a scipy LinearOperator or a 2D ndarray")

        self._init_lanczos_sqrt(
                operator=operator,
                lanczos_deg=lanczos_deg,
                tol=tol,
                check_tol=check_tol,
                dtype=dtype,
                work_dtype=work_dtype,
                lanczos_process=lanczos_process,
                xp=np,
                )
        super().__init__(shape=(self.operator_dim, self.operator_dim), dtype=dtype)


class LanczosApproxSqrtMatrixGPU(
        LanczosApproxSqrtMatrixMixin,
        CuPyLinearOperator if CuPyLinearOperator is not None else LinearOperator,
        ):
    def __init__(
            self,
            operator,
            lanczos_deg,
            tol = 1e-5,
            check_tol = 10,
            dtype = np.complex64,
            work_dtype = None,
            lanczos_process = "batch",
            ):
        if CuPyLinearOperator is None:
            raise ImportError("cupy/cupyx is required for LanczosApproxSqrtMatrixGPU")
        if not isinstance(operator, CuPyLinearOperator):
            raise TypeError("operator must be a cupyx LinearOperator for backend='cupy'")

        import cupy as cp

        self._init_lanczos_sqrt(
                operator=operator,
                lanczos_deg=lanczos_deg,
                tol=tol,
                check_tol=check_tol,
                dtype=dtype,
                work_dtype=work_dtype,
                lanczos_process=lanczos_process,
                xp=cp,
                )
        super().__init__(shape=(self.operator_dim, self.operator_dim), dtype=dtype)


def LanczosApproxSqrtMatrix(
        operator,
        lanczos_deg,
        tol = 1e-5,
        check_tol = 10,
        dtype = np.complex64,
        work_dtype = None,
        backend = "numpy",
        lanczos_process = "batch",
        ):
    if backend == "numpy":
        return LanczosApproxSqrtMatrixCPU(
                operator=operator,
                lanczos_deg=lanczos_deg,
                tol=tol,
                check_tol=check_tol,
                dtype=dtype,
                work_dtype=work_dtype,
                lanczos_process=lanczos_process,
                )
    if backend == "cupy":
        return LanczosApproxSqrtMatrixGPU(
                operator=operator,
                lanczos_deg=lanczos_deg,
                tol=tol,
                check_tol=check_tol,
                dtype=dtype,
                work_dtype=work_dtype,
                lanczos_process=lanczos_process,
                )
    raise ValueError("backend must be either 'numpy' or 'cupy'")
