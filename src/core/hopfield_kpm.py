import sys, os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tqdm import tqdm
from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import eigs

import core.utils as utils

@dataclass
class KpmResult:
    moment : np.ndarray  # moment of the KPM
    E : np.ndarray       # energy/frequency grid
    Emax : np.float64 | None    # maximum energy/frequency
    rho_A : np.ndarray   # DOS prior to division by omega, given as array of values
                         # corresponding to grid of energy/frequency
    rho_ph : np.ndarray  # projected (photonic) DOS, given as array of values
                         # corresponding to grid of energy/frequency
    runtime : dict       # runtime

class BaseKPM:
    """
    Base class for all KPM method in this script
    Args:
        + seed (int): random seed for generating probe vectors
        + nvecs (int): number of random probe vectors to be used
    """
    def __init__(self, seed, nvecs, K_dim):

        self.seed = None
        self.nvecs = None

        self.K_dim = K_dim

        self.alpha = None
        self.beta = None
        self.alpha_prev = None
        self.alpha_curr = None

        self.curr_moment = 0
        self.moment = []

        self.reset(seed=seed, nvecs=nvecs)

    def _trace(self, alpha, alpha_n):
        return np.mean(np.einsum('ij,ij->i', alpha, alpha_n))

    def reset(self, seed, nvecs):
        if seed is not None:
            self.seed = seed
        elif self.seed is None:
            raise ValueError("A seed must be provided when initializing KPM state.")

        assert isinstance(nvecs , int) and nvecs > 0
        self.nvecs = nvecs

        rng = np.random.default_rng(self.seed)
        # stochastic probe vectors
        self.alpha = rng.choice([-1, 1], size=(self.nvecs, self.K_dim))

        self.alpha_prev = None
        self.alpha_curr = None
        self.beta = None
        self.curr_moment = 0
        self.moment = []

    def _J(self, vec):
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

    def __call__(
            self, max_moment, grid_size = 2000
            ):

        if self.curr_moment == 0:
            self.get_moment(num_moments=max_moment)

        elif self.curr_moment < max_moment:
            self.get_moment(num_moments=max_moment - self.curr_moment)

        moment = np.asarray(self.moment, dtype=np.complex128).real
        
        result = construct_approximator(
                moment = moment[:max_moment],
                grid_size = grid_size,
                Hw_scalar = self.Hw_scalar,
                Emax = self.Emax
                )

        return result

class OriginalKPM(BaseKPM):
    def __init__(self, seed, nvecs, K, K_dim, Pi, pad = 1.01):

        super().__init__(seed, nvecs, K_dim)
        self.pad = pad

        assert isinstance(K, np.ndarray)
        assert K.shape == (K_dim , K_dim)
        assert isinstance(Pi, np.ndarray)
        assert Pi.shape == K.shape 

        D, U = np.linalg.eigh(K)

        try: 
            assert np.all(D > 0)
        except AssertionError:
            raise Exception('The Hessian is not positive-definite!')

        # reassemble for the square of the Hessian matrix
        sqrtK = U @ np.diag(np.sqrt(D)) @ U.T

        self.Hw = 1j * sqrtK @ getJK(sqrtK)
        omega, _ = np.linalg.eigh(self.Hw)

        self.Emax = float(np.max(abs(omega)))

        self.Hw_scalar = 1 / (self.Emax * self.pad)
        self.Hw *= self.Hw_scalar

        self.Nw = 1j * sqrtK @ Pi @ getJK(Pi) @ sqrtK

    def _Hw(self, alpha):
        return alpha @ self.Hw.T

    def _Nw(self, alpha):
        return alpha @ self.Nw.T

    def get_moment(self, num_moments):
        assert isinstance(num_moments, int) and num_moments > 0
        if self.Hw_scalar is None:
            raise ValueError("Emax must be provided before moments can be computed.")

        moments_to_add = num_moments

        if self.curr_moment == 0 and moments_to_add > 0:
            self.beta = -self._Nw(self.alpha)
            self.alpha_prev = self.alpha
            self.moment.append(self._trace(self.beta, self.alpha_prev))
            self.curr_moment = 1
            moments_to_add -= 1

        if self.curr_moment == 1 and moments_to_add > 0:
            self.alpha_curr = self._Hw(self.alpha_prev)
            self.moment.append(self._trace(self.beta, self.alpha_curr))
            self.curr_moment = 2
            moments_to_add -= 1

        for _ in tqdm(range(moments_to_add)):
            alpha_next = 2 * self._Hw(self.alpha_curr) - self.alpha_prev

            self.moment.append(self._trace(self.beta, alpha_next))
            self.curr_moment += 1
            self.alpha_prev, self.alpha_curr = self.alpha_curr, alpha_next

        return self.moment

class FastKPM(BaseKPM):
    def __init__(self, seed, nvecs, K, K_dim, Pi, pad = 1.01):

        super().__init__(seed, nvecs, K_dim)

        self.K = K
        self.Pi = Pi

        try:
            self.Emax = float(K.compute_Emax())
        except AttributeError:
            raise Exception('Expect the Hessian object to have compute_Emax method.')

        self.pad = pad

        assert self.Emax > 0
        self.Hw_scalar = 1 / (self.Emax * pad)

        try:
            self.K.vecdot
        except AttributeError:
            raise Exception('Provided K_operator does not have vecdot method!')

        try:
            self.Pi.vecdot
        except AttributeError:
            raise Exception('Provided Pi_operator does not have vecdot method!')

    def _K(self,vec):
        # Support both operator-style (nvecs x K_dim) and matrix-style (K_dim x nvecs) vecdot.
        out = self.K.vecdot(vec)

        if out.shape != vec.shape:
            raise ValueError(
                "K_operator.vecdot returned unexpected shape: "
                f"{out.shape} for input {vec.shape}"
            )

        return out

    def _Pi(self,vec):
        out = self.Pi.vecdot(vec)

        if out.shape != vec.shape:
            raise ValueError(
                "Pi_operator.vecdot returned unexpected shape: "
                f"{out.shape} for input {vec.shape}"
            )

        return out

    def get_moment(self, num_moments):
        assert isinstance(num_moments, int) and num_moments > 0
        if self.Hw_scalar is None:
            raise ValueError("Emax must be provided before moments can be computed.")

        moments_to_add = num_moments

        if self.curr_moment == 0 and moments_to_add > 0:
            # alpha0 = i Pi J Pi K @ alpha
            alpha0 = 1j * self._Pi(self._J(self._Pi(self._K(self.alpha))))

            self.moment.append(self._trace(self.alpha, alpha0))
            self.curr_moment = 1
            self.alpha_prev = alpha0
            moments_to_add -= 1

        if self.curr_moment == 1 and moments_to_add > 0:
            # alpha1 = (1j / lambda_max) JK @ alpha0
            alpha1 = (1j * self.Hw_scalar) * self._J(self._K(self.alpha_prev))

            self.moment.append(self._trace(self.alpha, alpha1))
            self.curr_moment = 2
            self.alpha_curr = alpha1
            moments_to_add -= 1

        for _ in tqdm(range(moments_to_add)):
            alpha_next = (
                (2j * self.Hw_scalar) * self._J(self._K(self.alpha_curr))
                - self.alpha_prev
            )

            self.moment.append(self._trace(self.alpha, alpha_next))
            self.curr_moment += 1
            self.alpha_prev, self.alpha_curr = self.alpha_curr, alpha_next

        return self.moment


class DenseFastKPM(BaseKPM):
    """
    Dense-matrix specialization of the FastKPM recurrence.

    This keeps the operator-style recurrence used by FastKPM, but removes the
    Python dispatch and generic operator indirection when an explicit Hessian
    matrix and projector matrix are already available.
    """

    def __init__(self, seed, nvecs, K, K_dim, Pi, pad=1.01):
        super().__init__(seed, nvecs, K_dim)

        self.pad = pad

        assert isinstance(K, np.ndarray)
        assert K.shape == (K_dim, K_dim)
        assert isinstance(Pi, np.ndarray)
        assert Pi.shape == (K_dim, K_dim)

        self.K = np.asarray(K, dtype=np.float64)
        self.Pi = np.asarray(Pi, dtype=np.float64)
        self.Kt = np.ascontiguousarray(self.K.T)
        self.Pit = np.ascontiguousarray(self.Pi.T)

        self._compute_Emax()

    def _K(self, vec):
        return vec @ self.Kt

    def _Pi(self, vec):
        return vec @ self.Pit

    def _compute_Emax(self):
        vec = np.random.normal(size=(self.K_dim,))
        self.Emax = utils.power_iteration_(self._K, self._J, vec)

        assert self.Emax > 0
        self.Hw_scalar = 1 / (self.Emax * self.pad)

    def get_moment(self, num_moments):
        assert isinstance(num_moments, int) and num_moments > 0
        if self.Hw_scalar is None:
            raise ValueError("Emax must be provided before moments can be computed.")

        moments_to_add = num_moments

        if self.curr_moment == 0 and moments_to_add > 0:
            alpha0 = 1j * self._Pi(self._J(self._Pi(self._K(self.alpha))))

            self.moment.append(self._trace(self.alpha, alpha0))
            self.curr_moment = 1
            self.alpha_prev = alpha0
            moments_to_add -= 1

        if self.curr_moment == 1 and moments_to_add > 0:
            alpha1 = (1j * self.Hw_scalar) * self._J(self._K(self.alpha_prev))

            self.moment.append(self._trace(self.alpha, alpha1))
            self.curr_moment = 2
            self.alpha_curr = alpha1
            moments_to_add -= 1

        for _ in tqdm(range(moments_to_add)):
            alpha_next = (
                (2j * self.Hw_scalar) * self._J(self._K(self.alpha_curr))
                - self.alpha_prev
            )

            self.moment.append(self._trace(self.alpha, alpha_next))
            self.curr_moment += 1
            self.alpha_prev, self.alpha_curr = self.alpha_curr, alpha_next

        return self.moment

def _J(
        vec : np.ndarray,       # input vector
        half_dim : int          # half of dimension of the 
        ):
    """
    Apply the matrix J with form
    [  0   I ]
    [ -I   0 ]
    to vector. 
    The input is assume to be an array of N vector with shape [N, self.K_dim]
    """
    return np.hstack([vec[:, half_dim:], -vec[:, :half_dim]])

def getJK(K):
    n = int(K.shape[0] / 2)

    JK = np.zeros(K.shape)
    JK[:n,:n] =  K[n:,:n] #
    JK[n:,n:] = -K[:n,n:] #
    JK[n:,:n] = -K[:n,:n]
    JK[:n,n:] =  K[n:,n:]

    return JK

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
            rho_A = rho_A,
            rho_ph = rho_ph,
            runtime = None
            )

    return result

def jackson_kernel(M: int) -> np.ndarray:
    """Jackson kernel coefficients to suppress Gibbs oscillations."""
    m = np.arange(M)
    N = M - 1
    g = ((N - m + 1) * np.cos(np.pi * m / (N + 1)) +
         np.sin(np.pi * (m + 1) / (N + 1)) / np.tan(np.pi / (N + 1))) / (N + 1)
    return g
    
