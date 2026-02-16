from tqdm import tqdm
import os, sys
from dataclasses import dataclass

import numpy as np

@dataclass
class KpmResult:
    moment : np.ndarray  # moment of the KPM
    E : np.ndarray       # energy/frequency grid
    Emax : np.float64    # maximum energy/frequency
    rho_A : np.ndarray   # DOS prior to division by omega, given as array of values
                         # corresponding to grid of energy/frequency
    rho_ph : np.ndarray  # projected (photonic) DOS, given as array of values
                         # corresponding to grid of energy/frequency
    runtime : dict       # runtime

class UnityProjector:
    def __init__(self):
        pass

    def vecdot(self, vec):
        return vec

class PhotonProjector:
    def __init__(self, photon_indices, K_dim):
        """
        Class for the Photon projector matrix
        Args:
            + photon_indices (list): list of indices of photon operator 
                e.g. [4,5,6,7,8]. If the maximum of the photon_indices 
                less than half K_dim
        """

        self.photon_indices = np.zeros(K_dim, dtype = bool)

        half_dim = K_dim // 2

        if np.max(photon_indices) >= half_dim:

            self.photon_indices[photon_indices] = True

        elif np.max(photon_indices) < K_dim // 2:

            self.photon_indices[:half_dim][photon_indices] = True
            self.photon_indices[half_dim:][photon_indices] = True

        self.K_dim = K_dim

    def vecdot(self, vec):

        vec_copy = vec.copy()
        nvec = vec_copy.shape[0]

        photon_indices = np.tile(
                self.photon_indices[np.newaxis, :], (nvec, 1)
                )

        vec_copy[~photon_indices] = 0

        return vec_copy

class KPM:
    def __init__(self, K_operator, K_dim, Pi_operator, Emax, pad = 1.01):
        """
        Kernel Polynomial Method where the operator is suppied instead of the
        matrix.
        Args:
            + K_operator (Python object): object for representing the pseudo-Hessian matrix,
                e.g. core.phonon_coupling.PhononPolaritonHessianOperator or Matrix.
                This object has to have vecdot method, which return the dot product btw K
                and a vector as argument.
            + K_dim (float): dimension of the K matrix
            + Pi_operator (Python object):
        """

        self.K = K_operator
        self.Pi = Pi_operator

        self.K_dim = K_dim

        try:
            self.K.vecdot
        except AttributeError:
            raise Exception('Provided K_operator does not have vecdot method!')

        self.Emax = Emax
        self.Hw_scalar = 1 / (self.Emax * pad)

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

    def _K(self,vec):
        # Support both operator-style (nvecs x K_dim) and matrix-style (K_dim x nvecs) vecdot.
        out = self.K.vecdot(vec)

        if out.shape != vec.shape:
            if out.shape == (vec.shape[1], vec.shape[0]):
                out = out.T
            else:
                raise ValueError(
                    "K_operator.vecdot returned unexpected shape: "
                    f"{out.shape} for input {vec.shape}"
                )

        return out

    def _Pi(self,vec):
        return self.Pi.vecdot(vec)

    def _trace(self, alpha, alpha_n):
        return np.mean(np.einsum('ij,ij->i', alpha, alpha_n))

    def get_moment(self, seed, max_moment, nvecs):

        rng = np.random.default_rng(seed)

        moment = np.zeros(max_moment, dtype=np.complex128)

        # stochastic probe vectors
        alpha = rng.choice([-1,1], size = (nvecs, self.K_dim))

        # alpha0 = i Pi J Pi K @ alpha
        alpha0 = 1j * self._Pi(self._J(self._Pi(self._K(alpha))))

        moment[0] = self._trace(alpha, alpha0)

        # alpha1 = (1j / lambda_max) JK @ alpha0
        if max_moment > 1:
            alpha1 = (1j * self.Hw_scalar) * self._J(self._K(alpha0))

            moment[1] = self._trace(alpha, alpha1)

            alpha_prev = alpha0
            alpha_curr = alpha1

            for i in tqdm(range(2, max_moment)):

                alpha_next = (2j * self.Hw_scalar) * self._J(self._K(alpha_curr)) - alpha_prev

                moment[i] = self._trace(alpha, alpha_next)

                alpha_curr, alpha_prev = alpha_next, alpha_curr

        return moment.real

    def __call__(
            self, seed, max_moment, nvecs, grid_size = 2000
            ):

        moment = self.get_moment(seed, max_moment, nvecs)
        
        result = construct_approximator(
                moment = moment,
                grid_size = grid_size,
                Hw_scalar = self.Hw_scalar,
                Emax = self.Emax
                )

        return result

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
    
