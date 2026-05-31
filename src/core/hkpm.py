import numpy as np

from scipy.sparse.linalg import LinearOperator

def generate_stochastic_probes(
        hessian_shape, 
        nvecs, 
        seed,
        dtype = np.complex64
        ):

    rng = np.random.default_rng(seed)
    probes = rng.choice(
        [-1,1], 
        size = (hessian_shape, nvecs)
        )

    return np.asarray(probes, dtype = dtype)

def symplectic_power_iteration(K, J, max_iter = 100, tol = 1e-5):
    """
    Power iteration for the largest symplectic eigenvalue.

    Args:
    + operator: either an object with `vecdot`, or a callable that acts on a
      batch of row vectors
    + vec (np.ndarray): initial vector
    + J: optional callable that applies the symplectic matrix J
    """
    vec = np.asarray(vec)
    assert vec.ndim == 1 and vec.shape[0] % 2 == 0

    b_curr = vec[np.newaxis, :]
    lamb_prev = np.inf

    for _ in range(max_iter):
        Ab = -J @ K @ J @ K, b_curr
        norm = np.linalg.norm(Ab[0])
        if np.isclose(norm, 0.0):
            raise ValueError("power iteration encountered a zero-norm vector.")

        b_next = Ab / norm
        lamb_sq = np.real_if_close(b_next[0].T @ Ab[0] / np.linalg.norm(b_next[0]))
        lamb = np.sqrt(lamb_sq)

        if abs(lamb - lamb_prev) <= tol:
            return float(lamb)

        b_curr = b_next
        lamb_prev = lamb

    return float(lamb_prev)

class BaseHopfieldKPM:
    def __init__(
            self, 
            hessian,
            symplecticJ,
            projector,
            rootK = 'cholesky'
            ):
        
        assert isinstance(hessian, np.ndarray) \
            and len(hessian.shape) == 2\
            and hessian.shape[0] == hessian.shape[1]
        
        self.N = hessian.shape[0]
        self.hessian_shape = hessian.shape
        
        assert isinstance(symplecticJ, LinearOperator) and symplecticJ.shape == self.hessian_shape
        self.J = symplecticJ
        
        if rootK == 'cholesky':
            self.rootK = np.linalg.cholesky(hessian)

        elif rootK == 'exact':
            D, U = np.linalg.eigh(hessian)

            if not np.all(D > 0):
                raise Exception("The Hessian is not positive-definite!")

            self.rootK = U @ np.diag(np.sqrt(D)) @ U.T   

        else:
            raise Exception("Unrecognized method for calculating Root of K. Supported methods are 'cholesky' and 'exact'")
        
        assert isinstance(projector, LinearOperator) and projector.shape == self.hessian.shape
        self.Pi = projector



    def compute_moment(self, M, nvecs, seed = 1):

        probes = generate_stochastic_probes(
            hessian_shape=self.N,
            nvecs=nvecs,
            seed=seed
            )
        
        alpha0 = 1j * self.rootK @ self.Pi @ self.J @ self.Pi @ self.rootK @ probes



        