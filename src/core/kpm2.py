import os, sys
from dataclasses import dataclass

import numpy as np

"""
Delete after patch:

 src/core/kpm2.py:88-91 _J is still incorrect for 2D inputs. It returns shape (nvecs, 2, K_dim/2) instead of (nvecs, K_dim). You want horizontal concatenation, not np.stack. Use
    np.hstack([vec[:, K_dim:], -vec[:, :K_dim]]).
  - src/core/kpm2.py:86-90 _J assumes vec already has size 2*K_dim, but your alpha is shape (nvecs, K_dim). In kpm.py, J acts on vectors of length 2n (the full Hessian dimension). So
    either K_dim here should already be the full 2n, or the slice logic needs to match that. Right now it silently produces wrong shapes.
  - src/core/kpm2.py:120-122 moment[1] = ... runs even when max_moment == 1, but alpha1 is only defined when max_moment > 1. That’s a NameError.
  - src/core/kpm2.py:138 uses Hw_scalar instead of self.Hw_scalar (NameError).
  - src/core/kpm2.py:114-116 order of operations: alpha0 = i Pi J Pi K @ alpha — with your current _J shape bug, this will be wrong. Also ensure it matches kpm.py’s alpha0 =
    initial_matrix @ Q where initial_matrix = 1j * Pi J Pi K. Your pipeline is equivalent only if K and Pi are linear operators over full vectors and _J is correct.
  - src/core/kpm2.py:42-51 PhotonProjector.vecdot still mutates the input array in place. That can corrupt alpha/alpha0 across iterations if they’re reused.
  - src/core/kpm2.py:188-191 the __main__ block still calls PhotonProjector with missing Emax and passes a 1D vector; vecdot expects 2D.
"""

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
    def __init__(self, photon_indices, K_dim, Emax):

        self.photon_indices = np.zeros(K_dim, dtype = bool)

        half_dim = K_dim // 2

        if np.max(photon_indices) >= half_dim:

            self.photon_indices[photon_indices] = True

        elif np.max(photon_indices) < K_dim // 2:

            self.photon_indices[:half_dim][photon_indices] = True
            self.photon_indices[half_dim:][photon_indices] = True

        self.K_dim = K_dim

    def vecdot(self, vec):

        nvec = vec.shape[0]

        photon_indices = np.tile(
                self.photon_indices[np.newaxis, :], (nvec, 1)
                )

        vec[~photon_indices] = 0

        return vec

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
        return np.stack([
            vec[:, self.K_dim:],
            - vec[:, :self.K_dim]
            ], axis = 1)

    def _K(self,vec):
        return self.K.vecdot(vec)

    def _Pi(self,vec):
        return self.Pi.vecdot(vec)

    def _trace(self, alpha, alpha_n):
        return np.mean(np.einsum('ij,ij->i', alpha, alpha_n))

    def __call__(
            self, seed, max_moment, nvecs, grid_size = 2000
            ):

        rng = np.random.default_rng(seed)

        moment = np.zeros(max_moment)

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

        for i in range(2, max_moment):

            alpha_next = (2j * self.Hw_scalar) * self._J(self._K(alpha_curr)) - alpha_prev

            moment[i] = self._trace(alpha, alpha_next)

            alpha_curr, alpha_prev = alpha_next, alpha_curr

        moment = moment.real

        E, rho_A, rho_ph = construct_approx_func(
                M = max_moment, mu = moment, grid_size = grid_size, scalar = Hw_scalar
                )

        result = KpmResult(
                moment = moment,
                E = E,
                Emax = self.Emax,
                rho_A = rho_A,
                rho_ph = rho_ph,
                runtime = None
                )

        return result

def construct_approx_func(M, mu, grid_size, scalar):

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
    f_eps = (g[0] * mu[0] + 2.0 * np.sum((g[1:, None] * mu[1:, None]) * T[1:, :], axis=0)) / denom_w
    
    E = eps / scalar #* Emax
    rho_A = f_eps * scalar #/ Emax

    # Photon-weighted DOS: ρ_ph(E) = ρ_A(E)/E for E>0, else 0.
    eps_floor = 1e-14
    rho_ph = np.where(E > 0.0, rho_A / np.maximum(E, eps_floor), 0.0)

    return E, rho_A, rho_ph

def jackson_kernel(M: int) -> np.ndarray:
    """Jackson kernel coefficients to suppress Gibbs oscillations."""
    m = np.arange(M)
    N = M - 1
    g = ((N - m + 1) * np.cos(np.pi * m / (N + 1)) +
         np.sin(np.pi * (m + 1) / (N + 1)) / np.tan(np.pi / (N + 1))) / (N + 1)
    return g
    

if __name__ == '__main__':
    Pi = PhotonProjector(np.array([0,1,2,5,6,7]), K_dim = 10)
    vec = np.arange(1,10+1)
    print(Pi.vecdot(vec))

