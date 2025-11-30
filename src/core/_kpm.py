import time
import numpy as np
from scipy.linalg import inv as invm
from scipy.sparse.linalg import eigsh

class BaseKPM:
    def __init__(self, M):
        assert M.shape[0] == M.shape[1]
        self.M = M

        N = M.shape[0] // 2
        self.N = N

        #self.Emax = eigsh(self.M, 1, return_eigenvectors = False)
        #self.Emin = 1 / eigsh(invm(self.M), 1, return_eigenvectors = False)
        eigval = np.linalg.eigvalsh(M)
        self.Emin, self.Emax = eigval.min(), eigval.max()

    def _scale_to_interval(self, H, pad = 1, lim = None):
        if lim is not None:
            Emin, Emax = lim
        else:
            Emin, Emax = self.Emin, self.Emax

        a = 0.5 * (Emax - Emin) * pad
        b = 0.5 * (Emax + Emin)
        #Hs = (H - b * np.eye(H.shape[0])) / a
        Hs = H / (Emax * pad)

        return Hs, a, b, Emin, Emax

    def projection(self, alpha):
        return alpha

    def trace_T(self, alpha, stoc_vecs):

        foo = np.einsum('ij,ji->i',
                  stoc_vecs,        # nvecs x N
                  self.projection(alpha)) # N x nvecs

        assert len(foo) == stoc_vecs.shape[0]

        return np.mean(foo)

    def __call__(
            self, num_iter, 
            seed = 1, frequency_range = None, 
            nvec = 8, pad = 1.05, grid_size = 4000
            ):
         
        Mat, a, b, Emin, Emax = self._scale_to_interval(self.M, pad)

        # generate random matrix for the Hutchinson evaluation of the matrix trace
        rng = np.random.default_rng(seed)
        stoc_vecs = np.array(
                [rng.choice([-1.0, 1.0], size=self.N * 2) for _ in range(nvec)],
                dtype = np.complex128
                ) # shape = nvecs x n (shape of hessian)
        denom = float(len(stoc_vecs))
        
        # ===== CALCULATING THE CHEBYSHEV MOMENT =====
        mu = np.zeros(num_iter, dtype = np.complex128)

        alpha_prev = stoc_vecs.T
        alpha = Mat @ stoc_vecs.T

        mu[0] = self.trace_T(alpha_prev, stoc_vecs)

        if num_iter >= 1:
            mu[1] = self.trace_T(alpha, stoc_vecs)

        for i in range(2, num_iter):
            alpha_new = 2 * Mat @ alpha - alpha_prev
            mu[i] = self.trace_T(alpha_new, stoc_vecs)
            alpha, alpha_prev = alpha_new, alpha

        mu = np.real(mu)

        # Reconstruct spectral density on ε ∈ (-1,1)
        g = jackson_kernel(num_iter)
        eps = np.linspace(-0.999999, 0.999999, grid_size)

        # Chebyshev polynomials T_m(ε) via recurrence
        T = np.zeros((num_iter, grid_size))
        T[0, :] = 1.0
        if num_iter > 1:
            T[1, :] = eps
        for m in range(2, num_iter):
            T[m, :] = 2 * eps * T[m - 1, :] - T[m - 2, :]

        # KPM reconstruction (note the 1/(π√(1-ε^2)) weight)
        denom_w = np.pi * np.sqrt(1.0 - eps**2)
        f_eps = (g[0] * mu[0] + 2.0 * np.sum((g[1:, None] * mu[1:, None]) * T[1:, :], axis=0)) / denom_w

        # Map back to physical energies E = a ε + b, and scale δ by 1/a
        E = a * eps + b
        rho_A = f_eps / a

        # Photon-weighted DOS: ρ_ph(E) = ρ_A(E)/E for E>0, else 0.
        eps_floor = 1e-14
        rho_ph = np.where(E > 0.0, rho_A / np.maximum(E, eps_floor), 0.0)

        return {
                'E':E, 
                'rho_A':rho_A,
                'rho_ph':rho_ph,
                'scale': (a, b, Emin, Emax),
                'moment': mu
                }

class SymplecticKPM(BaseKPM):
    def __init__(self, hessian):

        # calculate the eigendecomposition of hessian 
        # => ensure the matrix is postive-definite
        D, U = np.linalg.eigh(hessian)
        try: 
            assert np.all(D > 0)
        except AssertionError:
            raise Exception('The Hessian is not positive-definite!')
        # reassemble for the square of the Hessian matrix
        sqrtHess = U @ np.diag(np.sqrt(D)) @ U.T
        self.sqrtHess = sqrtHess
        
        N = hessian.shape[0] // 2

        J = np.block([
            [np.zeros((N,N)), np.eye(N)],
            [-np.eye(N), np.zeros((N,N))]
            ])
        self.J = J

        Hw = 1j * np.array(sqrtHess @ J @ sqrtHess, dtype = np.complex128)

        super().__init__(Hw) 

class HopfieldKPM(SymplecticKPM):
    def __init__(self, hessian, proj):

        super().__init__(hessian) 

        self.Nem = 1j * np.array(self.sqrtHess @ proj @ self.J @ proj @ self.sqrtHess, dtype = np.complex128)

    def projection(self, alpha):
        return self.Nem @ alpha

def jackson_kernel(M: int) -> np.ndarray:
    """Jackson kernel coefficients to suppress Gibbs oscillations."""
    m = np.arange(M)
    N = M - 1
    g = ((N - m + 1) * np.cos(np.pi * m / (N + 1)) +
         np.sin(np.pi * (m + 1) / (N + 1)) / np.tan(np.pi / (N + 1))) / (N + 1)
    return g

if __name__ == "__main__":
    mol_freq = 0.007
    cav_freq = 0.007
    g = 0.0008

    hessian = np.zeros((4,4))
        
    hessian[0,0] = mol_freq**2 + g**2
    hessian[1,1] = cav_freq**2
    hessian[2,2] = 1
    hessian[3,3] = 1

    hessian[0,1] = g * cav_freq
    hessian[1,0] = g * cav_freq

    Pi = np.diag([0,1,0,1])
    """
    hessian = np.array([
        [1.69, 0.70, 0.00, 0.20],
        [0.70, 0.81, 0.00, 0.00],
        [0.00, 0.00, 1.00, 0.25],
        [0.20, 0.00, 0.25, 1.10],
    ])
    Pi = np.diag([1, 0, 1, 0])
    """

    kpm = HopfieldKPM(hessian, Pi)

    print(kpm(512, pad = 1.05, nvec = 512, seed = 123))

