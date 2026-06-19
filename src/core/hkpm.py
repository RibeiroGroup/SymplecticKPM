import sys
import time
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
try:
    from cupyx.scipy.sparse.linalg import LinearOperator as CuPyLinearOperator
except ImportError:  # pragma: no cover - cupy is optional
    CuPyLinearOperator = None

try:
    import tqdm
except ImportError:
    class _TqdmFallback:
        @staticmethod
        def tqdm(iterable, *args, **kwargs):
            return iterable

    tqdm = _TqdmFallback()

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scipy.sparse.linalg import LinearOperator, eigsh

from core.matrix_func_approx import LanczosApproxSqrtMatrix
from core.utils import symplectic_power_iteration


def _is_linear_operator(operator):
    return isinstance(operator, LinearOperator) or (
        CuPyLinearOperator is not None
        and isinstance(operator, CuPyLinearOperator)
    )


def _is_cupy_linear_operator(operator):
    return (
        CuPyLinearOperator is not None
        and isinstance(operator, CuPyLinearOperator)
    )


def _array_module_from_backend(backend):
    if backend == "numpy":
        return np
    if backend == "cupy":
        if CuPyLinearOperator is None:
            raise ImportError("cupy/cupyx is required for backend='cupy'")
        import cupy as cp
        return cp
    raise ValueError("backend must be either 'numpy' or 'cupy'")


def _validate_backend_operator(operator, name, backend):
    if backend == "numpy":
        if not (
                isinstance(operator, LinearOperator)
                or (isinstance(operator, np.ndarray) and len(operator.shape) == 2)
                ):
            raise TypeError(f"{name} must be a scipy LinearOperator or ndarray for backend='numpy'")
    elif backend == "cupy":
        if not _is_cupy_linear_operator(operator):
            raise TypeError(f"{name} must be a cupyx LinearOperator for backend='cupy'")
    else:
        raise ValueError("backend must be either 'numpy' or 'cupy'")


def _eigsh(operator, backend, **kwargs):
    if backend == "numpy":
        return eigsh(operator, **kwargs)
    if backend == "cupy":
        from cupyx.scipy.sparse.linalg import eigsh as cupy_eigsh
        return cupy_eigsh(operator, **kwargs)
    raise ValueError("backend must be either 'numpy' or 'cupy'")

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

@dataclass
class HkpmResult:
    runtime : dict
    moments : np.ndarray
    projector_names : list
    Hw_scalar : float | complex
    metadata : dict = field(default_factory=dict)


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
    projector_names : list of string
        Name of the projection. Serve as book keeping only. 
        Have no impact on the performance.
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
            hessian : np.ndarray | LinearOperator,
            symplecticJ : LinearOperator,
            projector : LinearOperator | list,
            projector_names : list | str | None = None,
            pad : float = 1.1,
            power_iteration_param : dict = {"max_iter" : 1000, "tol" : 1e-5},
            dtype = np.complex64,
            backend = "numpy",
            ):
        self.backend = backend
        self.xp = _array_module_from_backend(backend)

        _validate_backend_operator(hessian, "hessian", backend)
        
        if not (
            (isinstance(hessian, np.ndarray) or _is_linear_operator(hessian))
            and (len(hessian.shape) == 2 and hessian.shape[0] == hessian.shape[1])
        ):
            raise TypeError("hessian must be a square array or LinearOperator")
        
        self.hessian_shape = hessian.shape[0]

        _validate_backend_operator(symplecticJ, "symplecticJ", backend)
        
        if not (
            _is_linear_operator(symplecticJ)
            and symplecticJ.shape == (self.hessian_shape, self.hessian_shape)
        ):
            raise TypeError("symplecticJ must be a compatible LinearOperator")
        self.J = symplecticJ
        
        if isinstance(projector, list):
            for Pi in projector:
                _validate_backend_operator(Pi, "projector", backend)
                if not (
                    _is_linear_operator(Pi)
                    and Pi.shape == (self.hessian_shape, self.hessian_shape)
                ):
                    raise TypeError("all projectors must be compatible LinearOperators")

            self.num_projectors = len(projector)

            if len(projector) == 1:
                projector = projector[0]
                if isinstance(projector_names, list):
                    projector_names = projector_names[0]
            elif projector_names is not None:
                if not isinstance(projector_names, list):
                    raise ValueError(
                        "projector_names must be a list if multiple projectors are provided"
                    )
                if len(projector_names) != self.num_projectors:
                    raise ValueError(
                        "projector_names must have the same length as projector"
                    )

        elif _is_linear_operator(projector):
            _validate_backend_operator(projector, "projector", backend)
            if projector.shape != (self.hessian_shape, self.hessian_shape):
                raise ValueError("projector has an incompatible shape")
            self.num_projectors = 1
            if isinstance(projector_names, list):
                if len(projector_names) != 1:
                    raise ValueError(
                        "projector_names must be a string or a one-element list for one projector"
                    )
                projector_names = projector_names[0]
        else:
            raise Exception("Expected projector to be either LinearOperator or list.")
                
        self.Pi = projector
        self.projector_names = projector_names

        self.pad = pad
        
        highest_freq = symplectic_power_iteration(
            K = hessian,
            J = self.J,
            dtype = dtype,
            backend = backend,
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
        assert len(vec2.shape) == 2
        if len(vec1.shape) == 3:
            return self.xp.mean(self.xp.einsum('mij,ij->mj', vec1, vec2), axis = 1)
        elif len(vec1.shape) == 2:
            return self.xp.mean(self.xp.einsum('ij,ij->j', vec1, vec2))
    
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
    
    def _rstep(self, X):
        raise NotImplementedError

    def _compute_moment(self, M, nvecs, seed = 1):
        
        probes = generate_stochastic_probes(
            hessian_shape=self.hessian_shape,
            nvecs=nvecs,
            seed=seed,
            dtype=self.dtype
            )
        
        if self.num_projectors > 1:
            moments = self.xp.zeros((M, self.num_projectors), dtype = self.dtype)
        else:
            moments = self.xp.zeros(M, dtype = self.dtype)
        
        # time
        start = time.time()

        transformed_probes = self._init_transform_probes(probes)
        print("Finish transforming probe, take ", time.time() - start, " s")

        # time
        init_time = time.time() - start
        start = time.time()

        # yield array of shape either (N_proj X hess_size x nvecs) or hess_size x nvecs
        beta = -self._init_step(transformed_probes) 

        alpha_prev = self.xp.asarray(transformed_probes)
        moments[0] = self._trace(beta, alpha_prev)

        alpha_curr = None
        if M > 1:
            alpha_curr = self._rstep(alpha_prev)
            moments[1] = self._trace(beta, alpha_curr)

        for i in tqdm.tqdm(range(2, M)):
            alpha_next = 2 * self._rstep(alpha_curr) - alpha_prev

            alpha_curr, alpha_prev = alpha_next, alpha_curr

            moments[i] = self._trace(beta, alpha_next)

        self.alpha_curr, self.alpha_prev = alpha_curr, alpha_prev

        # time
        cheb_time = time.time() - start

        runtime = {'init' : init_time, 'cheb' : cheb_time}

        return moments.real, runtime
    
    def compute_moment(self, M, nvecs, seed = 1):
        """
        Computing the moment of the KPM.

        Parameters:
        -----------
        M : int
            Number of Chebyshev moments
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
        
        moments, runtime = self._compute_moment(M, nvecs, seed)
        
        result = HkpmResult(
            moments=moments,
            runtime=runtime,
            projector_names=self.projector_names,
            Hw_scalar=self.Hw_scalar
        )

        return result

class NaiveHKPM(BaseHKPM):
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
            projector_names,
            rootK = 'cholesky',
            pad = 1.1,
            power_iteration_param = {"max_iter" : 1000, "tol" : 1e-5}
            ):
        
        super().__init__(
            hessian = hessian, 
            symplecticJ = symplecticJ, 
            projector = projector,
            projector_names = projector_names,
            pad = pad,
            power_iteration_param = power_iteration_param
            )
        
        self.xp = np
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
        
        if isinstance(self.Pi, list):
            self.Nw = []
            for Pi in self.Pi:
                Nw = 1j * (self.rootK @ (Pi @ (self.J @ (Pi @ self.rootK))))
                self.Nw.append(Nw)
        else:
            self.Nw = 1j * (self.rootK @ (self.Pi @ (self.J @ (self.Pi @ self.rootK))))

        self.Hw = 1j * (self.rootK @ (self.J @ self.rootK))
        self.Hw *= self.Hw_scalar

    def _init_transform_probes(self, X):
        return X

    def _init_step(self, X):
        if isinstance(self.Nw, np.ndarray):
            return self.Nw @ X
        elif isinstance(self.Nw, list):
            result = np.zeros(
                (self.num_projectors, X.shape[0], X.shape[1]),
                dtype = self.dtype
                )
            for i, Nw in enumerate(self.Nw):
                result[i,:,:] = Nw @ X
            return result

    def _step(self, X):
        """
        Apply matrix Hw @ X = 1j * sqrt(K) @ J @ sqrt(K) @ X
        """
        return self.Hw @ X
    
    def _rstep(self, X):
        """
        Apply matrix Hw @ X = 1j * sqrt(K) @ J @ sqrt(K) @ X
        """
        return self._step(X)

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
            projector_names,
            backend = "numpy",
            lanczos_deg = 100,
            lanczos_tol = 1e-5,
            lanczos_dtype = np.float64,
            pad=1.1, 
            power_iteration_param={ "max_iter": 1000,"tol": 1e-5 },
            skip_pd_check = False,
            dtype = np.complex64,
            ):
        
        super().__init__(
            hessian = hessian, 
            symplecticJ = symplecticJ, 
            projector = projector, 
            projector_names = projector_names,
            pad = pad, 
            power_iteration_param = power_iteration_param,
            dtype = dtype,
            backend = backend,
            )
        
        self.lanczos_deg = lanczos_deg
        self.K = hessian

        if not skip_pd_check:
            smallest_eig = _eigsh(
                    hessian,
                    self.backend,
                    which = 'SA',
                    k = 1,
                    return_eigenvectors=False,
                    )[0]
            if hasattr(smallest_eig, "item"):
                smallest_eig = smallest_eig.item()

            try: 
                assert smallest_eig > 0
            except AssertionError:
                raise Exception("Smallest eigenvalues is non-positive. The provided Hessian is not positive-definite!")

        self.rootK = LanczosApproxSqrtMatrix(
            operator = self.K,
            lanczos_deg = lanczos_deg,
            tol = lanczos_tol,
            dtype = self.dtype,
            work_dtype = lanczos_dtype,
            backend = self.backend
        )

    def _init_transform_probes(self, X):
        X = self.xp.asarray(X)
        return self.rootK @ self.xp.asarray(self.xp.real(X), dtype=self.rootK.work_dtype)
    
    def _init_step(self, X):

        if isinstance(self.Pi, list):
            result = self.xp.zeros(
                (self.num_projectors, X.shape[0], X.shape[1]),
                dtype = self.dtype
                )
            for i, Pi in enumerate(self.Pi):
                result[i, :, :] = 1j * (Pi @ (self.J @ (Pi @ X)))
        
        elif _is_linear_operator(self.Pi):
            result = 1j * (self.Pi @ (self.J @ (self.Pi @ X)))
        else:
            raise TypeError("projector must be a LinearOperator or list")

        return self.xp.asarray(result)
    
    def _step(self, X):
        return self.xp.asarray(
            (1j * self.Hw_scalar) * (self.J @ (self.K @ X))
        )
    
    def _rstep(self, X):
        return self.xp.asarray(
            (1j * self.Hw_scalar) * (self.K @ (self.J @ X))
        )
    
    def compute_ipr_moment(self, M, nvecs, phonon_indices, seed=1):
        """
        Compute HKPM moments for many q/p index projectors without forming
        the full projector-expanded beta array.

        For a projector Pi_S that keeps q/p coordinates S and S + N_half,
        the generic HKPM trace uses

            beta = -1j * Pi_S @ J @ Pi_S @ alpha

        where alpha = sqrt(K) @ probes. With the convention
        J @ [q, p] = [p, -q], the projected trace against alpha_n is

            mu_n(S) = 1j * mean_vecs(
                sum_i alpha[i] * alpha_n[i + N_half]
                    - alpha[i + N_half] * alpha_n[i]
            )

        for i in S. This is equivalent to the generic multi-projector path,
        but stores only the recurrence vectors instead of an array with shape
        (num_projectors, hessian_shape, nvecs).
        """

        assert isinstance(phonon_indices, list)

        probes = generate_stochastic_probes(
            hessian_shape=self.hessian_shape,
            nvecs=nvecs,
            seed=seed,
            dtype=self.dtype
            )

        moments = self.xp.zeros((M, self.num_projectors), dtype=self.dtype)

        # time
        start = time.time()

        transformed_probes = self._init_transform_probes(probes)
        print("Finish transforming probe, take ", time.time() - start, " s")


        """
        if not isinstance(self.Pi, list):
            raise TypeError("compute_ipr_moment expects a list of index projectors")

        projector_groups = {}
        for projector_index, Pi in enumerate(self.Pi):
            if not hasattr(Pi, "indices"):
                raise TypeError("compute_ipr_moment requires projectors with an indices attribute")

            indices = self.xp.asarray(Pi.indices, dtype=int)
            if indices.ndim != 1:
                raise ValueError("projector indices must be one-dimensional")
            width = int(indices.shape[0])
            if width not in projector_groups:
                projector_groups[width] = {"columns": [], "indices": []}
            projector_groups[width]["columns"].append(projector_index)
            projector_groups[width]["indices"].append(indices)

        for group in projector_groups.values():
            group["columns"] = self.xp.asarray(group["columns"], dtype=int)
            group["indices"] = self.xp.stack(group["indices"], axis=0)

        # time
        start = time.time()

        transformed_probes = self._init_transform_probes(probes)
        print("Finish transforming probe, take ", time.time() - start, " s")

        # time
        init_time = time.time() - start
        start = time.time()

        alpha_ref = self.xp.asarray(transformed_probes)
        alpha_prev = alpha_ref
        for group in projector_groups.values():
            columns = group["columns"]
            indices = group["indices"]
            moments[0, columns] = 1j * self.xp.mean(self.xp.sum(
                alpha_ref[indices, :] * alpha_prev[half_dim + indices, :]
                - alpha_ref[half_dim + indices, :] * alpha_prev[indices, :],
                axis=1,
            ), axis=1)

        alpha_curr = None
        if M > 1:
            alpha_curr = self._rstep(alpha_prev)
            for group in projector_groups.values():
                columns = group["columns"]
                indices = group["indices"]
                moments[1, columns] = 1j * self.xp.mean(self.xp.sum(
                    alpha_ref[indices, :] * alpha_curr[half_dim + indices, :]
                    - alpha_ref[half_dim + indices, :] * alpha_curr[indices, :],
                    axis=1,
                ), axis=1)

        for i in tqdm.tqdm(range(2, M)):
            alpha_next = 2 * self._rstep(alpha_curr) - alpha_prev

            alpha_curr, alpha_prev = alpha_next, alpha_curr

            for group in projector_groups.values():
                columns = group["columns"]
                indices = group["indices"]
                moments[i, columns] = 1j * self.xp.mean(self.xp.sum(
                    alpha_ref[indices, :] * alpha_next[half_dim + indices, :]
                    - alpha_ref[half_dim + indices, :] * alpha_next[indices, :],
                    axis=1,
                ), axis=1)

        self.alpha_curr, self.alpha_prev = alpha_curr, alpha_prev

        # time
        cheb_time = time.time() - start

        runtime = {'init' : init_time, 'cheb' : cheb_time}

        result = HkpmResult(
            moments=moments.real,
            runtime=runtime,
            projector_names=self.projector_names,
            Hw_scalar=self.Hw_scalar
        )

        return result
        """

def construct_approximator( 
        kpm_result : BaseHKPM | HkpmResult,
        projector_selection : int | str = None,
        max_moment = None,
        grid_size = 2000,
        eps_min = 0.000001,
        eps_max = 0.999999
        ):
    """
    Construct the approximated function from Chebyshev moments calculated 
    from HKPM method. 

    Parameters:
    -----------
    """

    moments = kpm_result.moments
    Hw_scalar = kpm_result.Hw_scalar

    max_moment = moments.shape[0] if max_moment is None else max_moment
    if not isinstance(max_moment, int):
        raise TypeError("max_moment must be an integer")
    if max_moment <= 0:
        raise ValueError("max_moment must be positive")
    if max_moment > moments.shape[0]:
        raise ValueError("max_moment exceeds the number of available moments")

    if moments.ndim == 2:
        if projector_selection is None:
            if moments.shape[1] != 1:
                raise ValueError(
                    "projector_selection is required when moments contain multiple projectors"
                )
            index = 0
        elif isinstance(projector_selection, str):
            if kpm_result.projector_names is None:
                raise ValueError("projector_names are required for string projector_selection")
            indices = [
                i for i, selection in enumerate(kpm_result.projector_names) 
                if selection == projector_selection
                ]
            if len(indices) != 1:
                raise ValueError(
                    f"Expected exactly one projector named {projector_selection!r}, found {len(indices)}"
                )
            index = indices[0]
        elif isinstance(projector_selection, int):
            index = projector_selection
        else:
            raise ValueError("projector_selection must be None, int, or str")

        moments = moments[:max_moment, index]
    elif moments.ndim == 1:
        if projector_selection is not None:
            raise ValueError("projector_selection is only valid for 2D moment arrays")
        moments = moments[:max_moment]
    else:
        raise ValueError("moments must be a 1D or 2D array")

    if len(moments) == 0:
        raise ValueError("At least one moment is required")

    M = len(moments)

    g = jackson_kernel(M)
    eps = np.linspace(eps_min, eps_max, grid_size)

    T = np.zeros((M, grid_size))
    T[0, :] = 1.0
    if M > 1:
        T[1, :] = eps
    for m in range(2, M):
        T[m, :] = 2 * eps * T[m - 1, :] - T[m - 2, :]

    denom_w = np.pi * np.sqrt(1.0 - eps**2)
    f_eps = (g[0] * moments[0] + 2.0 * np.sum((g[1:, None] * moments[1:, None]) * T[1:, :], axis=0)) / denom_w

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
    """
    
    """
    if M <= 0:
        raise ValueError("M must be positive")
    if M == 1:
        return np.ones(1)

    m = np.arange(M)
    N = M - 1
    g = ((N - m + 1) * np.cos(np.pi * m / (N + 1)) +
         np.sin(np.pi * (m + 1) / (N + 1)) / np.tan(np.pi / (N + 1))) / (N + 1)
    return g
