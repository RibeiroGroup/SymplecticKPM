import os, sys
import pickle
import time

path = '/'.join(os.getcwd().split('/')[:-1])
sys.path.append(path)

import numpy as np
from scipy.sparse.linalg import LinearOperator

        
class LanczosApproxSqrtMatrix(LinearOperator):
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
        Data type

    Notes:
    ------
    This is the implementation of the algorithm from this paper: 
    "https://arxiv.org/pdf/1708.07788"
    
        
    """
    def __init__(
            self,
            operator,
            lanczos_deg,
            tol = 1e-5,
            check_tol = 10,
            dtype = np.complex64
            ):
        
        assert isinstance(operator, LinearOperator) or \
            (isinstance(operator, np.ndarray) and len(operator.shape) == 2)
        
        self._M = lambda vec: operator @ vec
        
        self.lanczos_deg = lanczos_deg

        self.operator_dim = operator.shape[0]   

        if not isinstance(check_tol, int) or check_tol <= 0:
            raise ValueError("check_tol must be a positive integer")

        self.tol = tol

        self.check_tol = check_tol

        self.dtype = dtype

        super().__init__(shape = (self.operator_dim, self.operator_dim), dtype = dtype)

    def _batch_lanczos_process(self, vec, lanczos_deg):
        """
        Building the Krylov basis and computing the alpha and beta coefficient
        """
        # assume vec to have nvecs x N vector
        Mdim = vec.shape[0]
        nvecs = vec.shape[1]

        assert Mdim == self.operator_dim

        alpha_list = np.full((lanczos_deg, nvecs), np.nan, dtype=np.complex128)

        # beta list will contain [beta_2, beta_3, ..., beta_k, beta_{k+1}], which has k element
        # beta_0 is excluded as it is 0
        # when building the tridiagonal matrix, the last element will be excluded
        beta_list  = np.full((lanczos_deg, nvecs), np.nan, dtype=np.float64)

        # list of Q [Q_1, Q_2 , Q_3, ..., Q_k, Q_{k+1}]
        # the first Q_1 is the initially provided vector
        # note that there are one more Q compare to alpha's
        allq_list = np.full((lanczos_deg + 1, Mdim, nvecs), np.nan, dtype=np.complex128)

        active_list = np.arange(nvecs)

        vec_norm = np.linalg.norm(vec, axis = 0)
        if np.any(np.isclose(vec_norm, 0.0, atol=1e-14)):
            raise ValueError("LanczosApproxSqrtMatrix cannot normalize zero input vectors")

        q_prev = np.zeros(vec.shape)
        q_curr = vec / vec_norm[None, :]

        allq_list[0, :, :] = q_curr

        beta_curr = np.zeros(nvecs)

        def refill_scalars(values, active_indices):
            refill_array = np.full(nvecs, np.nan, dtype=values.dtype)
            refill_array[active_indices] = values
            return refill_array

        def refill_vectors(values, active_indices):
            refill_array = np.full((Mdim, nvecs), np.nan, dtype=np.result_type(values.dtype, np.complex128))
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

            # calculating alpha_{i}, each is a scalar for each probe, thus has shape nvecs
            alpha_curr_ = np.einsum('ij,ij->j', q_next_, q_curr_.conj())

            q_next_ = q_next_ - alpha_curr_[None,:] * q_curr_

            # calculating beta_{i+1}, each is a scalar for each probe, thus has shape nvecs
            beta_next_ = np.linalg.norm(q_next_, axis = 0)

            # add alpha and beta to the list
            alpha_list[i, :] = refill_scalars(alpha_curr_, active_list)

            # drop probes whose next Lanczos vector vanishes
            keep_mask = ~np.isclose(beta_next_, 0.0, atol=1e-10)
            if not np.any(keep_mask):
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
                
                rmsd = np.sqrt(np.mean(np.abs(curr_matmat - prev_matmat)**2))
                print(f"Lanczos iteration # {i}, RMSD = ", rmsd)

                if rmsd < self.tol:
                    break

                prev_matmat = curr_matmat

        return alpha_list, beta_list, allq_list, vec_norm

    def _compute_single_output(self, alpha, beta, allq, vec_norm):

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

        T = np.zeros((N, N), dtype=np.result_type(alpha.dtype, beta.dtype))
        np.fill_diagonal(T, alpha)

        offdiag_len = min(N - 1, len(beta))
        off_diag_idx = np.arange(offdiag_len)
        T[off_diag_idx, off_diag_idx + 1] = beta[:offdiag_len]
        T[off_diag_idx + 1, off_diag_idx] = beta[:offdiag_len]

        eigvals, eigvecs = np.linalg.eigh(T)
        if np.any(eigvals < -1e-12):
            raise ValueError(
                "Lanczos tridiagonal has negative eigenvalues; "
                "matrix square root requires a positive semidefinite operator."
            )
        eigvals = np.clip(eigvals, 0.0, None)

        first_eigvec = eigvecs[0, :]
        coef = np.einsum('ij,j->i', eigvecs, np.sqrt(eigvals) * first_eigvec.conj())

        output = vec_norm * np.einsum('kn,k->n',allq, coef)

        return output 

    def _compute_matmat_from_lanczos(self, X, alpha_list, beta_list, allq_list, vec_norm):
        
        output = np.zeros(X.shape, dtype = np.complex128)

        for i in range(X.shape[1]):
            alpha_count = np.sum(~np.isnan(alpha_list[:, i]))
            beta_count = np.sum(~np.isnan(beta_list[:, i]))
            q_count = np.sum(np.any(~np.isnan(allq_list[:, :, i]), axis=1))

            alpha = alpha_list[:alpha_count, i]
            beta = beta_list[:beta_count, i]
            allq = allq_list[:q_count, :, i]

            output[:, i] = self._compute_single_output(alpha, beta, allq, vec_norm[i])

        return output

    def _matmat(self, X):

        lanczos_result = self._batch_lanczos_process(X, self.lanczos_deg)
        alpha_list, beta_list, allq_list, vec_norm = lanczos_result

        return self._compute_matmat_from_lanczos(X, alpha_list, beta_list, allq_list, vec_norm)

    def _matvec(self, x):
        x = np.asarray(x)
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
