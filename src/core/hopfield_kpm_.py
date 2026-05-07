import sys, os
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tqdm import tqdm
from dataclasses import dataclass

import numpy as np
import numba as nb
from scipy.sparse.linalg import eigs

from core.utils import power_iteration, symplectic_power_iteration

@dataclass
class KpmResult:
    moment : np.ndarray  # moment of the KPM
    E : np.ndarray       # energy/frequency grid
    Emax : np.float64 | None    # maximum energy/frequency
    Hw_scalar : np.float64
    rho_A : np.ndarray   # DOS prior to division by omega, given as array of values
                         # corresponding to grid of energy/frequency
    rho_ph : np.ndarray  # projected (photonic) DOS, given as array of values
                         # corresponding to grid of energy/frequency
    runtime : dict       # runtime

class HopfieldKPM:
    def __init__(
            self, 
            K, 
            Pi, 
            random_seed = 1, 
            K_dim = None, 
            sqrtK_approx = None,
            pad = 1.05,
            kwargs = {}
            ):
        
        self.rng = np.random.default_rng(seed=random_seed)

        if isinstance(K, np.ndarray):
            assert len(K.shape) == 2 and K.shape[0] == K.shape[1]
            self.K_dim = K.shape[0]
        else:
            assert hasattr(K, 'vecdot') and isinstance(K_dim, int)
            self.K_dim = K_dim
        
        if isinstance(Pi, np.ndarray):
            assert len(Pi.shape) == 2 
            assert Pi.shape[0] == Pi.shape[1]
            assert Pi.shape[0] == self.K_dim
        else:
            assert hasattr(Pi, 'vecdot')

        self.Pi = Pi
        if sqrtK_approx is None:
            D, U = np.linalg.eigh(K)
            self.sqrtK = U @ np.diag(np.sqrt(D)) @ U.T
            self.sqrtK = np.asarray(self.sqrtK, dtype = np.complex128)
        else:
            try:
                self.sqrtK = sqrtK_approx(
                    matrix=K,
                    matrix_dim=self.K_dim, 
                    dtype = np.complex128,
                    **kwargs
                    )
                assert hasattr(self.sqrtK, 'vecdot')
            except:
                raise Exception("sqrtK_approx is inappropriate!")
            
        vec = self.rng.normal(size = (self.K_dim))
        self.Emax = symplectic_power_iteration(
            operator = K,
            vec = vec,
            J = _J
            ) 
        self.Hw_scalar = 1 / (self.Emax * pad)

    def _sqrtK(self, vec) -> np.ndarray:
        if isinstance(self.sqrtK, np.ndarray):
            return vec @ self.sqrtK
        return self.sqrtK.vecdot(vec=vec)

    def _Pi(self, vec) -> np.ndarray:
        if isinstance(self.Pi, np.ndarray):
            return vec @ self.Pi

        vec = np.asarray(vec, dtype=np.result_type(vec.dtype, np.float64))
        out = self.Pi.vecdot(vec)

        if out.shape != vec.shape:
            raise ValueError(
                "Pi.vecdot returned unexpected shape: "
                f"{out.shape} for input {vec.shape}"
            )

        return out
    
    def _J(self, vec) -> np.ndarray:
        """
        Apply the matrix J with form
        [  0   I ]
        [ -I   0 ]
        to vector. The input is assume to be an array of N vector with shape [N, self.K_dim]
        """

        # replace the previous implementation
        # half_dim = self.K_dim // 2
        # return np.hstack([vec[:, half_dim:], -vec[:, :half_dim]])

        return _J(vec = vec, half_dim = self.K_dim // 2)
    
    def _Hw(self, vec) -> np.ndarray:
        return 1j * self._sqrtK(self._J(self._sqrtK(vec))) * self.Hw_scalar

    def _Nw(self, vec : np.ndarray) -> np.ndarray:
        return 1j * self._sqrtK(self._Pi(self._J(self._Pi(self._sqrtK(vec)))))
    
    def compute_moment(self, num_moment, num_probes):
        assert isinstance(num_moment, int) and num_moment > 0
        assert isinstance(num_probes, int) and num_probes > 0

        moment = []

        alpha = _build_probe_vectors(
            self.rng, nvecs = num_probes, K_dim = self.K_dim, probe_projector=None
            )
        alpha = np.asarray(alpha, dtype=np.complex128)

        beta = - self._Nw(alpha)
        alpha_prev = alpha

        moment.append(_trace(beta, alpha_prev))

        if num_moment >= 2:
            alpha_curr = self._Hw(alpha_prev)
            moment.append(_trace(beta, alpha_curr))

            for _ in tqdm(range(2, num_moment)):
                alpha_next = 2 * self._Hw(alpha_curr) - alpha_prev
                moment.append(_trace(beta, alpha_next))
                alpha_prev, alpha_curr = alpha_curr, alpha_next

        self.moment = np.asarray(moment, dtype=np.complex128)
        return self.moment

def construct_approximator(moment, grid_size, Hw_scalar, Emax):

    M = len(moment)

    # Reconstruct spectral density on ε ∈ (-1,1)
    g = jackson_kernel(M)
    eps = np.linspace(0.000001, 0.999999, grid_size)

    # Chebyshev polynomials T_m(ε) via recurrence
    T = np.zeros((M, grid_size))
    T[0, :] = 1.0
    if M > 1:
        T[1, :] = eps
    for m in range(2, M):
        T[m, :] = 2 * eps * T[m - 1, :] - T[m - 2, :]

    # KPM reconstruction (note the 1/(π√(1-ε^2)) weight)
    denom_w = np.pi * np.sqrt(1.0 - eps**2)
    f_eps = (g[0] * moment[0] + 2.0 * np.sum((g[1:, None] * moment[1:, None]) * T[1:, :], axis=0)) / denom_w
    
    E = eps / Hw_scalar #* Emax
    rho_A = f_eps * Hw_scalar #/ Emax

    # Photon-weighted DOS: ρ_ph(E) = ρ_A(E)/E for E>0, else 0.
    eps_floor = 1e-14
    rho_ph = np.where(E > 0.0, rho_A / np.maximum(E, eps_floor), 0.0)

    result = KpmResult(
            moment = moment,
            E = E,
            Emax = Emax,
            Hw_scalar = Hw_scalar,
            rho_A = rho_A,
            rho_ph = rho_ph,
            runtime = None
            )

    return result

def _trace(alpha, beta):
    return np.mean(np.einsum('ij,ij->i', alpha, beta))

def _build_probe_vectors(rng, nvecs, K_dim, probe_projector):
    Z = rng.choice([-1.0, 1.0], size=(nvecs, K_dim))
    projector = None if probe_projector is None else probe_projector()

    if projector is not None:
        Z = np.asarray(projector(Z), dtype=np.float64)
        row_norm = np.linalg.norm(Z, axis=1)
        keep = row_norm > 1e-12

        if not np.any(keep):
            raise ValueError("Projected probe generation produced only zero vectors.")

        Z = Z[keep]

    Q, R = np.linalg.qr(Z.T, mode="reduced")
    diag = np.abs(np.diag(R))

    if diag.size == 0:
        raise ValueError("Probe QR factorization failed to produce any basis vectors.")

    rank_tol = np.finfo(diag.dtype).eps * max(Z.shape) * diag.max()
    rank = max(1, int(np.sum(diag > rank_tol)))

    return Q[:, :rank].T.astype(np.complex128)

def _J(
        vec : np.ndarray,       # input vector
        half_dim : int | None = None,
        ):
    """
    Apply the matrix J with form
    [  0   I ]
    [ -I   0 ]
    to vector. 
    The input is assume to be an array of N vector with shape [N, self.K_dim]
    """
    if vec.ndim == 2:
        out = np.empty_like(vec)
        if half_dim is None:
            half_dim = vec.shape[1] // 2
        out[:, :half_dim] = vec[:, half_dim:]
        out[:, half_dim:] = -vec[:, :half_dim]
        return out
    
    elif vec.ndim == 1:
        out = np.empty_like(vec)
        if half_dim is None:
            half_dim = vec.shape[0] // 2
        out[:half_dim] = vec[half_dim:]
        out[half_dim:] = -vec[:half_dim]
        return out
    
    else:
        raise Exception("_J only accept 1D or 2D array!")


def jackson_kernel(M: int) -> np.ndarray:
    """Jackson kernel coefficients to suppress Gibbs oscillations."""
    m = np.arange(M)
    N = M - 1
    g = ((N - m + 1) * np.cos(np.pi * m / (N + 1)) +
         np.sin(np.pi * (m + 1) / (N + 1)) / np.tan(np.pi / (N + 1))) / (N + 1)
    return g
