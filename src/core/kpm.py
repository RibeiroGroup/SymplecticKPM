import numpy as np
from scipy.linalg import inv as invm
from scipy.sparse.linalg import eigsh

class HopfieldKPM:
    def __init__(self, hessian, proj):

        assert hessian.shape[0] == hessian.shape[1]
        N = hessian.shape[0] // 2
        self.N = N

        # calculate the eigendecomposition of hessian 
        # => ensure the matrix is postive-definite
        D, U = np.linalg.eigh(hessian)
        try: 
            assert np.all(D > 0)
        except AssertionError:
            raise Exception('The Hessian is not positive-definite!')
        # reassemble for the square of the Hessian matrix
        sqrtHess = U @ np.diag(np.sqrt(D)) @ U.T

        J = np.block([
            [np.zeros((N,N)), np.eye(N)],
            [-np.eye(N), np.zeros((N,N))]
            ])

        self.Hw = 1j * np.array(sqrtHess @ J @ sqrtHess, dtype = np.complex128)

        self.omega_max = eigsh(self.Hw, 1, return_eigenvectors = False)
        self.omega_min = 1 / eigsh(invm(self.Hw), 1, return_eigenvectors = False)

        self.Nem = 1j * np.array(sqrtHess @ proj @ J @ proj @ sqrtHess, dtype = np.complex128)

    def _scale_to_interval(self, H, pad = 1, lim = None):
        if lim is not None:
            Emin, Emax = lim
        else:
            Emin, Emax = self.omega_min, self.omega_max

        a = 0.5 * (Emax - Emin) * pad
        b = 0.5 * (Emax + Emin)
        Hs = (H - b * np.eye(H.shape[0])) / a

        return Hs, a, b, Emin, Emax

    def __call__(
            self, M, 
            seed = 1, frequency_range = None, 
            nvec = 8, pad = 1.05, grid_size = 4000
            ):
         
        Hw, a, b, Emin, Emax = self._scale_to_interval(self.Hw, pad)

        # generate random matrix for the Hutchinson evaluation of the matrix trace
        rng = np.random.default_rng(seed)
        stoc_vecs = np.array(
                [rng.choice([-1.0, 1.0], size=self.N * 2) for _ in range(nvec)],
                dtype = np.complex128
                ) # shape = nvecs x N (shape of hessian)
        denom = float(len(stoc_vecs))
        
        # ===== CALCULATING THE CHEBYSHEV MOMENT =====
        mu = np.zeros(M, dtype = np.complex128)

        alpha_prev = stoc_vecs.T
        alpha = Hw @ stoc_vecs.T

        # function for calculating < r | Nem | alpha>
        collapse = lambda alpha: np.einsum('ij,ji->i',
                        stoc_vecs,        # nvecs x N
                        self.Nem @ alpha, # N x nvecs
                        )
        foo = collapse(alpha_prev)
        assert len(foo) == nvec
        mu[0] = np.mean(foo)

        if M >= 1:
            mu[1] = np.mean(collapse(alpha))

        for i in range(2, M):
            alpha_new = 2 * Hw @ alpha - alpha_prev
            mu[i] = np.mean(collapse(alpha_new))
            alpha, alpha_prev = alpha_new, alpha

        mu = np.real(mu)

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

    proj = np.diag([0,1,0,1])

    kpm = HopfieldKPM(hessian, proj)

    kpm(100)

