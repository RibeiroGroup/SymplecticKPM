import sys
import time, tqdm
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from scipy.sparse.linalg import LinearOperator

from core.matrix_func_approx import LanczosApproxSqrtMatrix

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

def symplectic_power_iteration(
        K, 
        J, 
        max_iter = 100, 
        tol = 1e-5,
        dtype = np.complex64
        ):
    """
    Power iteration for the largest symplectic eigenvalue.

    Args:
    + K (np.ndarray or LinearOperator):
    + J (LinearOperator): 
    + max_iteration (int): number of maximum iteration
    + tol (float)
    """

    K_shape = K.shape[0]

    b_curr = np.random.normal(size = K_shape)
    b_curr = np.asarray(b_curr, dtype = dtype)

    lamb_prev = np.inf

    for _ in range(max_iter):
        Ab = - J @ (K @ (J @ (K @ b_curr)))
        norm = np.linalg.norm(Ab)
        if np.isclose(norm, 0.0):
            raise ValueError("power iteration encountered a zero-norm vector.")

        b_next = Ab / norm
        lamb_sq = np.real_if_close(b_next.T @ Ab / np.linalg.norm(b_next))
        lamb = np.sqrt(lamb_sq)

        if abs(lamb - lamb_prev) <= tol:
            return float(lamb)

        b_curr = b_next
        lamb_prev = lamb

    return float(lamb_prev)

class BaseHKPM:
    """
    Base Class for Hopfield Kernel Polynomial Method (HKPM). Not usable.

    Parameters:
    -----------
    hessian: np.ndarray or scipy.sparse.linalg.LinearOperator
        Pseudo-Hessian matrix/operator. Must be or represent a 2D square matrix.
    symplecticJ: scipy.sparse.linalg.LinearOperator
        Symplectic matrix J = [0 & 1 // -1 & 0]
    projector: scipy.sparse.linalg.LinearOperator
        Projection matrix for photon or phonon
    dtype : 
        data type
    pad : float
        padding for re-scaling by the largest eigen-frequency
    power_iteration_param : dict
        parameters for the Power Iteration method for calculating largest eigen-frequency.

    Attributes:
    -----------
    hessian_shape : int
        shape for the Pseudo-Hessian matrix matrix/operator
    J : scipy.sparse.linalg.LinearOperator
        symplectic matrix/operator J
    Pi : scipy.sparse.linalg.LinearOperator
        projector operator
    pad : float
        see pad args
    Hw_scalar : float
        scalar
    dtype : 
        data type
    """
    def __init__(
            self, 
            hessian,
            symplecticJ,
            projector,
            dtype = np.complex64,
            pad = 1.1,
            power_iteration_param = {"max_iter" : 1000, "tol" : 1e-5}
            ):
        
        assert (isinstance(hessian, np.ndarray) or isinstance(hessian, LinearOperator))\
            and (len(hessian.shape) == 2 and hessian.shape[0] == hessian.shape[1])
        
        self.hessian_shape = hessian.shape[0]
        
        assert isinstance(symplecticJ, LinearOperator) and \
            symplecticJ.shape == (self.hessian_shape, self.hessian_shape)
        self.J = symplecticJ
        
        self.Pi = projector
        assert isinstance(projector, LinearOperator) \
            and projector.shape == (self.hessian_shape, self.hessian_shape)

        self.pad = pad
        
        highest_freq = symplectic_power_iteration(
            K = hessian,
            J = self.J,
            dtype = dtype,
            **power_iteration_param
            )
        
        self.Hw_scalar = 1 / (highest_freq * self.pad) + 0j

        self.dtype = dtype
    
    def _trace(self, vec1, vec2):
        """
        Compute the trace of M using stoc vecs X, e.g. <X, M @ X>

        Parameters:
        -----------
        vec1 : np.ndarray 
            Vector 1 of shape hessian_shape x nvecs
        vec2 : np.ndarray
            Vector 2 of shape hessian_shape x nvecs

        Returns:
        --------
        trace: float
            Estimated trace
        """
        return np.mean(np.einsum('ij,ij->j', vec1, vec2))
    
    def _init_transform_probes(self, X):
        """
        Initial transform of the probe vector.

        Parameters:
        -----------
        X : np.ndarray:
            Probes vector. Shape: hessian_shape x nvecs

        Returns:
        --------
        NotImplementedError
        """
        raise NotImplementedError
    
    def _init_step(self, X):
        """
        Initial step of the Chebyshev recurrence.

        Parameters:
        -----------
        X : np.ndarray:
            Probes vector. Shape: hessian_shape x nvecs

        Returns:
        --------
        NotImplementedError
        """
        raise NotImplementedError
    
    def _step(self, X):
        """
        Function for carrying out subsequent update step of the Chebyshev 
        recurrence. Mores pecifically, it is
            alpha_next = 2  * _step(alpha_curr) - alpha_prev

        Parameters:
        -----------
        X : np.ndarray:
            Probes vector. Shape: hessian_shape x nvecs

        Returns:
        --------
        NotImplementedError
        """
        raise NotImplementedError

    def compute_moment(self, M, nvecs, seed = 1):
        """
        Computing the moment of the KPM.

        Parameters:
        -----------
        M : int
            Number of Chebyshev mometns
        nvecs : int
            Number of stochastic probe vectors
        seed : int
            Random seed.

        Returns:
        --------
        moments : np.ndarray
            Moments for calculating the Photon/Vibrational Density of States.
            Shape (M)
        runtime : dict
            Runtime of the method. Is the dictionary of two keys: 
            'init' : time to apply initial transformation to the probe vectors
            'cheb' : time for performing the Chebyshev recurrence.
        """

        probes = generate_stochastic_probes(
            hessian_shape=self.hessian_shape,
            nvecs=nvecs,
            seed=seed
            )
        
        moments = np.zeros(M, dtype = self.dtype)
        
        # time
        start = time.time()

        alpha = self._init_transform_probes(probes)
        print("Finish transforming probe, take ", time.time() - start, " s")

        # time
        init_time = time.time() - start
        start = time.time()

        alpha_prev = self._init_step(alpha)
        moments[0] = self._trace(alpha, alpha_prev)

        alpha_curr = None
        if M > 1:
            alpha_curr = self._step(alpha_prev)
            moments[1] = self._trace(alpha, alpha_curr)

        for i in tqdm.tqdm(range(2, M)):
            alpha_next = 2 * self._step(alpha_curr) - alpha_prev
            moments[i] = self._trace(alpha, alpha_next)

            alpha_curr, alpha_prev = alpha_next, alpha_curr

        self.moments = moments
        self.alpha_curr, self.alpha_prev = alpha_curr, alpha_prev

        # time
        cheb_time = time.time() - start

        runtime = {'init' : init_time, 'cheb' : cheb_time}

        return moments.real, runtime

class OriginalHKPM(BaseHKPM):
    r"""
    Original implementation of the Hopfield Kernel Polynomial Method (HKPM).

    This subclass implements the Chebyshev recurrence by explicitly forming
    the square root of the pseudo-Hessian, ``sqrt(K)``, and the projected
    Hopfield operators used in the original HKPM formulation. The stochastic
    trace estimator and moment recursion are inherited from
    :class:`BaseHKPM`.

    Parameters:
    -----------
    hessian : np.ndarray or scipy.sparse.linalg.LinearOperator
        Pseudo-Hessian matrix/operator ``K``. Must be or represent a square
        positive-definite matrix when ``rootK`` is ``"cholesky"`` or
        ``"exact"``.
    symplecticJ : scipy.sparse.linalg.LinearOperator
        Symplectic matrix/operator ``J`` used to construct the Hopfield
        operator.
    projector : scipy.sparse.linalg.LinearOperator
        Projection operator ``Pi`` selecting the photon or phonon subspace.
    rootK : {"cholesky", "exact"}, optional
        Method used to construct ``sqrt(K)``. ``"cholesky"`` uses
        :func:`numpy.linalg.cholesky`; ``"exact"`` uses an eigendecomposition
        and checks that all eigenvalues are positive.
    pad : float, optional
        Padding factor used by :class:`BaseHKPM` when rescaling by the largest
        symplectic eigen-frequency.
    power_iteration_param : dict, optional
        Parameters forwarded to :func:`symplectic_power_iteration`.

    Attributes:
    -----------
    rootK : np.ndarray
        Explicit matrix square root of the pseudo-Hessian.
    Nw : np.ndarray
        Projected Hopfield operator
        ``1j * sqrt(K) @ Pi @ J @ Pi @ sqrt(K)``.
    Hw : np.ndarray
        Rescaled Hopfield operator
        ``1j * sqrt(K) @ J @ sqrt(K) * Hw_scalar``.

    Raises:
    -------
    Exception
        If ``rootK`` is not supported, or if ``rootK="exact"`` is requested
        for a Hessian with non-positive eigenvalues.

    Notes:
    ------
    This class implements the original HKPM estimator for the projected
    density of states,

    .. math::

        \rho_{\mathrm{ph}}(\omega)
        = \sum_i P_{\mathrm{ph}, i}\,\delta(\omega - \omega_i)
        = \operatorname{Tr}\left[
            N_\omega\,\delta(\omega - H_\omega)
          \right],

    where ``P_ph`` is the projected photon or phonon weight and
    ``omega_i`` are the symplectic eigen-frequencies. The dense operators are
    formed explicitly as

    .. math::

        N_\omega = i\sqrt{K}\,\Pi J \Pi\,\sqrt{K},
        \qquad
        H_\omega = i\sqrt{K}\,J\,\sqrt{K}.

    The Chebyshev recurrence starts from the stochastic probe vectors
    ``alpha``:

    .. math::

        \alpha_0 &= N_\omega \alpha, \\
        \alpha_1 &= H_\omega \alpha_0, \\
        \alpha_{m+1} &= 2 H_\omega \alpha_m - \alpha_{m-1}.

    The ``m``-th moment is estimated by the stochastic trace inner product

    .. math::

        \mu_m = \langle \alpha, \alpha_m \rangle.
    """
    def __init__(
            self,
            hessian,
            symplecticJ,
            projector,
            rootK = 'cholesky',
            pad = 1.1,
            power_iteration_param = {"max_iter" : 1000, "tol" : 1e-5}
            ):
        
        super().__init__(
            hessian = hessian, 
            symplecticJ = symplecticJ, 
            projector = projector,
            pad = pad,
            power_iteration_param = power_iteration_param
            )
        
        assert isinstance(hessian, np.ndarray)

        start = time.time()

        if rootK == 'cholesky':
            self.rootK = np.linalg.cholesky(hessian)

        elif rootK == 'exact':
            D, U = np.linalg.eigh(hessian)

            if not np.all(D > 0):
                raise Exception("The Hessian is not positive-definite!")

            self.rootK = U @ np.diag(np.sqrt(D)) @ U.T   

        else:
            raise Exception(
                "Unrecognized method for calculating Root of K. Supported methods are 'cholesky' and 'exact'"
                )
        
        print("Finish calculating root of Hessian, take: ", time.time() - start, "s")
        
        self.Nw = 1j * (self.rootK @ (self.Pi @ (self.J @ (self.Pi @ self.rootK))))
        self.Hw = 1j * (self.rootK @ (self.J @ self.rootK))
        self.Hw *= self.Hw_scalar

    def _init_transform_probes(self, X):
        return X

    def _init_step(self, X):
        return self.Nw @ X

    def _step(self, X):
        """
        Apply matrix Hw @ X = 1j * sqrt(K) @ J @ sqrt(K) @ X
        """
        return self.Hw @ X

class LanczosHKPM(BaseHKPM): 
    """
    Lanczos-based Hopfield Kernel Polynomial Method (HKPM).

    This subclass avoids explicitly forming ``sqrt(K)``. Instead, it uses
    :class:`core.matrix_func_approx.LanczosApproxSqrtMatrix` to approximate the
    action of the pseudo-Hessian square root on stochastic probe vectors. The
    stochastic trace estimator, spectral scaling, and Chebyshev moment driver
    are inherited from :class:`BaseHKPM`.

    Parameters:
    -----------
    hessian : np.ndarray or scipy.sparse.linalg.LinearOperator
        Pseudo-Hessian matrix/operator ``K``. Must be or represent a square
        positive-semidefinite operator for the Lanczos square-root
        approximation to be well defined.
    symplecticJ : scipy.sparse.linalg.LinearOperator
        Symplectic matrix/operator ``J`` used in the Hopfield recurrence.
    projector : scipy.sparse.linalg.LinearOperator
        Projection operator ``Pi`` selecting the photon or phonon subspace.
    lanczos_deg : int
        Number of Lanczos iterations used to approximate the action of
        ``sqrt(K)`` on the probe vectors.
    pad : float, optional
        Padding factor used by :class:`BaseHKPM` when rescaling by the largest
        symplectic eigen-frequency.
    power_iteration_param : dict, optional
        Parameters forwarded to :func:`symplectic_power_iteration`.

    Attributes:
    -----------
    lanczos_deg : int
        Number of Lanczos iterations used by the square-root approximation.
    rootK : core.matrix_func_approx.LanczosApproxSqrtMatrix
        Linear operator approximating the action of ``sqrt(K)``.

    Notes:
    ------
    This is an enhancement of the original HKPM idea that attempts to avoid
    explicit formation of ``sqrt(K)``. The Chebyshev recurrence on the initial
    probe vectors is

    ``alpha = sqrt(K) @ probes``

    ``alpha_0 = 1j * Pi @ J @ Pi @ alpha``

    ``alpha_1 = 1j * Hw_scalar * J @ K @ alpha_0``

    ``alpha_{i+1} = 2j * Hw_scalar * J @ K @ alpha_i - alpha_{i-1}``

    The ``i``-th moment is estimated from the stochastic trace

    ``mu_i = <alpha, alpha_i>``.
    """
    def __init__(
            self, 
            hessian, 
            symplecticJ, 
            projector, 
            lanczos_deg = 100,
            lanczos_tol = 1e-5,
            pad=1.1, 
            power_iteration_param={ "max_iter": 1000,"tol": 1e-5 }
            ):
        
        super().__init__(
            hessian = hessian, 
            symplecticJ = symplecticJ, 
            projector = projector, 
            pad = pad, 
            power_iteration_param = power_iteration_param
            )
        
        self.lanczos_deg = lanczos_deg

        self.K = hessian

        self.rootK = LanczosApproxSqrtMatrix(
            operator = hessian,
            lanczos_deg = lanczos_deg,
            tol = lanczos_tol,
            dtype = self.dtype
        )

    def _init_transform_probes(self, X):
        return self.rootK @ X
    
    def _init_step(self, X):
        return 1j * (self.Pi @ (self.J @ (self.Pi @ X)))
    
    def _step(self, X):
        return (1j * self.Hw_scalar) * (self.J @ (self.K @ X))

def construct_approximator( 
        kpm : BaseHKPM,
        max_moment = None,
        grid_size = 2000,
        eps_min = 0.000001,
        eps_max = 0.999999
        ):
    
    moment = kpm.moments
    if max_moment is not None:
        assert isinstance(max_moment, int)
        moment = moment[:max_moment]

    Hw_scalar = kpm.Hw_scalar

    M = len(moment)

    g = jackson_kernel(M)
    eps = np.linspace(eps_min, eps_max, grid_size)

    T = np.zeros((M, grid_size))
    T[0, :] = 1.0
    if M > 1:
        T[1, :] = eps
    for m in range(2, M):
        T[m, :] = 2 * eps * T[m - 1, :] - T[m - 2, :]

    denom_w = np.pi * np.sqrt(1.0 - eps**2)
    f_eps = (g[0] * moment[0] + 2.0 * np.sum((g[1:, None] * moment[1:, None]) * T[1:, :], axis=0)) / denom_w

    E = eps / Hw_scalar
    rho_A = f_eps * Hw_scalar

    eps_floor = 1e-14
    rho_ph = np.where(E > 0.0, rho_A / np.maximum(E, eps_floor), 0.0)

    return {
        "E" : E,
        "rho_A" : rho_A,
        "rho_ph" : rho_ph
    }
    

def jackson_kernel(M: int) -> np.ndarray:
    m = np.arange(M)
    N = M - 1
    g = ((N - m + 1) * np.cos(np.pi * m / (N + 1)) +
         np.sin(np.pi * (m + 1) / (N + 1)) / np.tan(np.pi / (N + 1))) / (N + 1)
    return g
