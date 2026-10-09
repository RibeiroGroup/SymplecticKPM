import sys
import time
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np
from core.precision import resolve_precision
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
    # Generate the temporary random array in the smallest practical integer
    # dtype.  ``Generator.choice`` otherwise produces an int64 array, which
    # can briefly be as large as the final complex probe matrix.
    probes = rng.choice(
        np.array([-1, 1], dtype=np.int8),
        size=(hessian_shape, nvecs),
    )

    return probes.astype(dtype, copy=False)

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
        precision = resolve_precision(dtype)
        dtype = precision.complex_dtype
        self.real_dtype = precision.real_dtype
        self.complex_dtype = precision.complex_dtype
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
        # Lanczos returns a new array.  Drop the original probes before the
        # recurrence allocates its other full-size work vectors.  For methods
        # returning the input itself, transformed_probes keeps it alive.
        del probes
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
            alpha_next = self._rstep(alpha_curr)
            alpha_next *= 2
            alpha_next -= alpha_prev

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
            lanczos_process = "batch",
            lanczos_dtype = None,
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
        
        if lanczos_dtype is None:
            lanczos_dtype = resolve_precision(dtype).real_dtype
        self.lanczos_deg = lanczos_deg
        self.lanczos_process = lanczos_process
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
            lanczos_process = lanczos_process,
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

    def _ipr_local_moment(self, alpha_ref, alpha_m, indices):
        """
        Compute the individual atom moment from Chebyshev vector
            [-v_N ... -v_{2N}] * [a_1 ... a_{N}] + [v_1 ... v_N] * [a_{i+N} ... a_{2N}]
        See method compute_ipr. The result is average over probe vector.

        Parameters:
        -----------
        alpha_ref : np.ndarray
            Reference vector on the left of the inner product
        alpha_m : np.ndarray
            Vector who is computed in Chebyshev recurrence.
        indices : list | np.ndarray
            Indices of phonon/photon/whatever in which IPR is computed.

        Returns:
        --------
        moments : np.ndarray
            Shape len(indices). i-th element correspond to the moment if the
            projector for i-th atom/photon is used in the process.
        """
        half_dim = self.hessian_shape // 2
        q_indices = indices
        p_indices = half_dim + indices

        return 1j * self.xp.mean(
            alpha_ref[q_indices, :] * alpha_m[p_indices, :]
            - alpha_ref[p_indices, :] * alpha_m[q_indices, :],
            axis=1,
        )
    
    def compute_ipr(
            self, 
            M, 
            nvecs, 
            projector, 
            seed,
            batch_size = 10000,
            grid_size = 2000,
            eps_min = 0.000001,
            eps_max = 0.999999,
            group_size = 1,
            projector_names = None,
            calculate_ipr = True,
            group_partition = None):
        r"""
        Compute Inverse Participation Ratio (IPR) from batched local DOS.

        Parameters:
        -----------
        M : int 
            Number of Chebyshev moment
        nvecs : int
            Number of random probe vectors per independent probe set. The IPR
            path uses two sets, so the total number of probes is ``2 * nvecs``.
        projector : IndicesProjectorCPU | IndicesProjectorGPU | list
            One projector, or a list of projectors, containing the q-half
            indices used for the local DOS.
        seed : int
            Random seed.
        batch_size : int
            Number of projector groups reconstructed in memory at a time.
        grid_size : int
            Number of points in the reconstructed energy grid.
        group_size : int | list of int
            Number of adjacent projector indices that define one coarse-grained
            site. The default ``1`` computes IPR across individual oscillator
            indices. For molecules with three adjacent dipole oscillators, use
            ``group_size=3`` to reconstruct one local DOS per molecule. A list
            supplies one group size per projector.
        group_partition : tuple[int, int] | None
            Optional (worker rank, worker count) partition of unique groups.
            Workers must share probes and Hw_scalar; add their DOS sums before
            deriving IPR. Channel counts describe only the assigned groups.
        projector_names : str | list of str | None
            Names used for multiple-projector result channels.

        Returns:
        --------
        dict
            Dictionary with ``E``, ``rho_sum``, ``rho2_sum``, and runtime
            information. When ``calculate_ipr`` is true, it also contains the
            derived ``ipr`` array. ``rho_sum`` and ``rho2_sum`` are sufficient
            to reconstruct it later as ``rho2_sum / rho_sum**2``.
        
        Notes:
        ------
        The computation of IPR begins with the computation of projected DOS on each provided
        group of indices. With ``group_size=1`` each group contains one index:
            \rho_i(\omega) = \sum_m w_i \delta_(\omega - \omega_m)
        This corresponding to using projector operator \Pi_i that:
            \Pi_i [v_1 ... v_N v_{N+1} ... v_{2N}]^T = [0 ... v_i ... 0 ... v_{i+N} ... 0]^T
        The moment is then:
            \mu_n = v^T \Pi_i J \Pi_i a
            = [0 ... -v_{i+N} ... 0 ... v_{i} ... 0]^T [0 ... a_{i} ... 0 ... a_{i+N} ... 0]^T
            = -v_{i+N} * a_{i} + v_{i} * a_{i+N}
        where a = T_n(v)
        This suggests that this can be done in batch by:
            [-v_N ... -v_{2N}] * [a_1 ... a_{N}] + [v_1 ... v_N] * [a_{i+N} ... a_{2N}]
        with * is the element-wise multiplication.

        For ``group_size > 1``, adjacent indices are first summed at the moment
        level, corresponding to a coarse projector ``Pi_group = sum_i Pi_i``.
        The IPR numerator then uses ``sum_group rho_group(omega)^2`` rather
        than the oscillator-level ``sum_i rho_i(omega)^2``.

        The squared local DOS term is estimated with a cross product of two
        independent stochastic estimates. This avoids the ``Var(rho_i)`` bias
        from squaring one noisy estimate directly.
        """
        if not isinstance(M, int):
            raise TypeError("M must be an integer")
        if M <= 0:
            raise ValueError("M must be positive")
        if not isinstance(nvecs, int):
            raise TypeError("nvecs must be an integer")
        if nvecs <= 0:
            raise ValueError("nvecs must be positive")
        if not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        multiple_projectors = isinstance(projector, (list, tuple))
        projectors = list(projector) if multiple_projectors else [projector]
        if not projectors:
            raise ValueError("projector must not be empty")

        # group size is, for example, the number of dipoles per number
        # one molecule
        if isinstance(group_size, int):
            group_sizes = [group_size] * len(projectors)
        elif isinstance(group_size, (list, tuple)):
            group_sizes = list(group_size)
            if len(group_sizes) != len(projectors):
                raise ValueError("group_size must have one entry per projector")
        else:
            raise TypeError("group_size must be an integer or a list of integers")
        if any(not isinstance(size, int) for size in group_sizes):
            raise TypeError("every group_size must be an integer")
        if any(size <= 0 for size in group_sizes):
            raise ValueError("every group_size must be positive")

        if projector_names is None:
            names = [f"projector_{i}" for i in range(len(projectors))]
        elif isinstance(projector_names, str):
            if len(projectors) != 1:
                raise ValueError("projector_names must contain one name per projector")
            names = [projector_names]
        else:
            names = list(projector_names)
            if len(names) != len(projectors):
                raise ValueError("projector_names must contain one name per projector")
        if any(not isinstance(name, str) for name in names):
            raise TypeError("every projector name must be a string")
        if len(set(names)) != len(names):
            raise ValueError("projector names must be unique")

        unique_groups = []
        unique_group_ids = {}
        channel_group_ids = []
        channel_metadata = []
        # iterate over all the projectors names, itself, and the group_size
        for name, Pi, size in zip(names, projectors, group_sizes):
            if not hasattr(Pi, "indices"):
                raise TypeError("every projector must provide an indices attribute")
            # get the indices of sites projected by the requested projector
            indices = self.xp.asarray(Pi.indices, dtype=int)
            if indices.ndim != 1:
                raise ValueError("projector indices must be one-dimensional")

            # get length of the projected indices
            num_indices = int(indices.shape[0])
            if not multiple_projectors and num_indices == 0:
                raise ValueError("projector indices must not be empty")
            if num_indices % size != 0:
                raise ValueError(
                    f"number of indices for projector {name!r} must be divisible "
                    f"by its group_size ({size})"
                )

            ids = []
            host_indices = indices.tolist()
            # size is group_size of the current projector
            # iterate group each group of indices, e.g. [0 3 6 ...] for first mol.
            for start_index in range(0, num_indices, size):
                group = tuple(int(i) for i in host_indices[start_index:start_index + size])
                # iterate group each indices in the group, e.g. [0,1,2]

                # note that the process only count the unique groups of indices
                group_id = unique_group_ids.get(group)

                if group_id is None:
                    # assign the unique_group_id as the len of the unique_group
                    # e.g. unique_group_id[(0,1,2)] = 0
                    # e.g. unique_group_id[(3,4,5)] = 1, since unique_group=[(0,1,2)]
                    group_id = len(unique_groups)
                    unique_group_ids[group] = group_id
                    # note that unique_group grow, thus the id
                    # for each group increase
                    # the unique_group is, e.g., [(0,1,2), ...]
                    unique_groups.append(group)
                # ids for the whole projector (called channel), for offset?
                # ids = [0,1,2,3,...] for they are unique ID of group
                ids.append(group_id)

            # channel_group_ids are list of list of
            # unique ID of group belong to the projector
            # e.g. [[0,1,2], [3,4,5]]
            channel_group_ids.append(ids)
            channel_metadata.append({
                "name": name,
                "num_indices": num_indices,
                "group_size": size,
                "num_groups": len(ids),
                "available": bool(ids),
            })

        if group_partition is None:
            partition_rank, partition_count = 0, 1
        else:
            partition_rank, partition_count = group_partition
            if (not isinstance(partition_rank, int)
                    or not isinstance(partition_count, int)
                    or partition_count <= 0
                    or not 0 <= partition_rank < partition_count):
                raise ValueError("group_partition must be (rank, count), with 0 <= rank < count")
        # Partition unique groups before reconstructing them so overlapping
        # channels always assign the same group to the same worker.
        selected_ids = list(range(partition_rank, len(unique_groups), partition_count))
        selected_id_set = set(selected_ids)
        for metadata, ids in zip(channel_metadata, channel_group_ids):
            local_ids = [i for i in ids if i in selected_id_set]
            metadata["num_groups"] = len(local_ids)
            metadata["num_indices"] = sum(len(unique_groups[i]) for i in local_ids)
            metadata["available"] = bool(local_ids)
        total_unique_groups = len(unique_groups)
        num_unique_groups = len(selected_ids)
        group_channel_ids = [[] for _ in unique_groups]
        for channel_index, group_ids in enumerate(channel_group_ids):
            for group_id in group_ids:
                group_channel_ids[group_id].append(channel_index)

        # parameters for function reconstructed
        real_dtype = resolve_precision(self.dtype).real_dtype
        g = self.xp.asarray(jackson_kernel(M), dtype=real_dtype)
        eps = self.xp.linspace(eps_min, eps_max, grid_size, dtype=real_dtype)

        # generate T(w) for grid of frequency w
        T = self.xp.zeros((M, grid_size), dtype=real_dtype)
        T[0, :] = 1.0
        if M > 1:
            T[1, :] = eps
        for m in range(2, M):
            T[m, :] = 2 * eps * T[m - 1, :] - T[m - 2, :]

        weighted_T = g[:, None] * T
        if M > 1:
            weighted_T[1:, :] *= 2.0

        denom_w = self.xp.pi * self.xp.sqrt(1.0 - eps**2)
        Hw_scalar = float(np.real(self.Hw_scalar))
        E = eps / Hw_scalar
        eps_floor = 1e-14
        rho_scale = self.xp.where(
            E > 0.0,
            Hw_scalar / self.xp.maximum(E, eps_floor),
            0.0,
        )

        # Start to compute the moments with two independent probe sets.  The
        # cross product removes the positive bias in squared local DOS estimates.
        probes_a = generate_stochastic_probes(
            hessian_shape=self.hessian_shape,
            nvecs=nvecs,
            seed=seed,
            dtype=self.dtype
            )
        probes_b = generate_stochastic_probes(
            hessian_shape=self.hessian_shape,
            nvecs=nvecs,
            seed=seed + 1,
            dtype=self.dtype
            )

        start = time.time()

        transformed_probes_a = self._init_transform_probes(probes_a)
        transformed_probes_b = self._init_transform_probes(probes_b)
        print("Finish transforming probe sets, take ", time.time() - start, " s")

        init_time = time.time() - start
        start = time.time()

        # Each channel accumulates over its referenced local groups. Overlapping
        # projectors share the same reconstructed group DOS.
        rho_sums = [self.xp.zeros(grid_size, dtype=real_dtype) for _ in projectors]
        rho2_sums = [self.xp.zeros(grid_size, dtype=real_dtype) for _ in projectors]

        alpha_ref_a = self.xp.asarray(transformed_probes_a)
        alpha_ref_b = self.xp.asarray(transformed_probes_b)
        alpha_curr_a = None
        alpha_prev_a = None
        alpha_curr_b = None
        alpha_prev_b = None

        # Batches contain unique local groups, which may have different sizes.
        for batch_start in tqdm.tqdm(range(0, num_unique_groups, batch_size)):
            # generate all indices in one batch of unique groups
            batch_stop = min(batch_start + batch_size, num_unique_groups)
            batch_ids = selected_ids[batch_start:batch_stop]
            batch_groups = [unique_groups[i] for i in batch_ids]
            batch_width = len(batch_groups)

            group_offsets_host = []
            flat_indices_host = []

            for group in batch_groups:
                #  offset e.g. [0, 3, 6] for groups [[0,1,2],[3,4,5],[6,7,8]]
                group_offsets_host.append(len(flat_indices_host))
                # generate a flat list of indices, e.g. [0,1,2,3,4,5,6,7,8]
                flat_indices_host.extend(group)

            flat_batch_indices = self.xp.asarray(flat_indices_host, dtype=int)
            group_offsets = self.xp.asarray(group_offsets_host, dtype=int)

            moments_a = self.xp.zeros((M, batch_width), dtype=self.dtype)
            moments_b = self.xp.zeros((M, batch_width), dtype=self.dtype)

            def grouped_local_moment(alpha_ref, alpha_m):
                # get local moment for each modes
                local = self._ipr_local_moment(
                    alpha_ref,
                    alpha_m,
                    flat_batch_indices,
                )
                # using reduceat to sum the array segment-size for each segment
                # defined in group_offsets.
                # e.g. group_offsets = [0,3,5,...]
                # return sum local[0:3].sum(). loca[3:5].sum(), ...
                return self.xp.add.reduceat(local, group_offsets)

            # from here is the regular recurrence to compute the moment of the Chebyshev
            # except the _ipr_local_moment is used. This method will produce multiple
            # moments with same number as the specified indices. i-th moment is the moment
            # produce by running the process with projector on the sole i-th photon/phonon.
            alpha_prev_a = alpha_ref_a
            alpha_prev_b = alpha_ref_b
            moments_a[0, :] = grouped_local_moment(alpha_ref_a, alpha_prev_a)
            moments_b[0, :] = grouped_local_moment(alpha_ref_b, alpha_prev_b)

            alpha_curr_a = None
            alpha_curr_b = None
            if M > 1:
                alpha_curr_a = self._rstep(alpha_prev_a)
                alpha_curr_b = self._rstep(alpha_prev_b)
                moments_a[1, :] = grouped_local_moment(alpha_ref_a, alpha_curr_a)
                moments_b[1, :] = grouped_local_moment(alpha_ref_b, alpha_curr_b)

            for i in tqdm.tqdm(range(2, M)):
                alpha_next_a = 2 * self._rstep(alpha_curr_a) - alpha_prev_a
                alpha_next_b = 2 * self._rstep(alpha_curr_b) - alpha_prev_b

                alpha_curr_a, alpha_prev_a = alpha_next_a, alpha_curr_a
                alpha_curr_b, alpha_prev_b = alpha_next_b, alpha_curr_b

                moments_a[i, :] = grouped_local_moment(alpha_ref_a, alpha_next_a)
                moments_b[i, :] = grouped_local_moment(alpha_ref_b, alpha_next_b)

            # calculating rho, a.k.a. the DOS
            rho_batch_a = (moments_a.real.astype(real_dtype, copy=False).T @ weighted_T) / denom_w
            del moments_a
            rho_batch_b = (moments_b.real.astype(real_dtype, copy=False).T @ weighted_T) / denom_w
            del moments_b

            rho_batch_a = rho_batch_a * rho_scale
            rho_batch_b = rho_batch_b * rho_scale

            # position is its local indices inside the current batch arrays, associated
            # with a group
            # list of local indices within the batch, for each projector
            channel_batch_positions = [[] for _ in projectors]

            # since the batch is over the unique_groups, the index of the batch
            # also corresponding to the unique ID of the group
            for position, group_id in enumerate(batch_ids):
                # group_channel_ids: group index -> channel (projector, named with index)
                for channel_index in group_channel_ids[group_id]:
                    # iterate over the channel index that contain certain group
                    # add the position, e.g., local index in the batch
                    # this list mapping : channel's index -> position (local idx of group)
                    channel_batch_positions[channel_index].append(position)

            reduction_itemsize = self.xp.dtype(real_dtype).itemsize
            target_reduction_bytes = 128 * 1024**2
            reduction_chunk_size = max(
                1,
                target_reduction_bytes // (grid_size * reduction_itemsize),
            )

            for channel_index, batch_positions in enumerate(channel_batch_positions):
                # loop over each channel, skip those without group in this batch
                if not batch_positions:
                    continue
                # get the batch of positions, e.g. local idx points to group
                positions = self.xp.asarray(batch_positions, dtype=int)
                for chunk_start in range(0, len(batch_positions), reduction_chunk_size):
                    chunk_stop = min(
                        chunk_start + reduction_chunk_size,
                        len(batch_positions),
                    )
                    chunk_positions = positions[chunk_start:chunk_stop]
                    rho_chunk_a = rho_batch_a[chunk_positions]
                    rho_chunk_b = rho_batch_b[chunk_positions]
                    rho_sums[channel_index] += 0.5 * (
                        self.xp.sum(rho_chunk_a, axis=0)
                        + self.xp.sum(rho_chunk_b, axis=0)
                    )
                    rho_chunk_a *= rho_chunk_b
                    rho2_sums[channel_index] += self.xp.sum(rho_chunk_a, axis=0)

        self.alpha_curr, self.alpha_prev = alpha_curr_a, alpha_prev_a

        cheb_time = time.time() - start
        runtime = {'init' : init_time, 'cheb' : cheb_time}
        channels = {}
        for metadata, rho_sum, rho2_sum in zip(
                channel_metadata, rho_sums, rho2_sums):
            channel = {
                "rho_sum": rho_sum.real,
                "rho2_sum": rho2_sum.real,
                "metadata": metadata,
            }
            if calculate_ipr:
                try:
                    denominator = rho_sum * rho_sum
                    # CuPy's divide ufunc does not support NumPy's ``where=``
                    # keyword on all supported versions. Indexing nonzero
                    # entries keeps the operation portable.
                    ipr = self.xp.zeros_like(rho_sum)
                    nonzero = denominator != 0.0
                    ipr[nonzero] = rho2_sum[nonzero] / denominator[nonzero]
                    channel["ipr"] = ipr.real
                    metadata["ipr_available"] = True
                    metadata["ipr_error"] = None
                except Exception as exc:
                    channel["ipr"] = None
                    metadata["ipr_available"] = False
                    metadata["ipr_error"] = f"{type(exc).__name__}: {exc}"
            channels[metadata["name"]] = channel

        common_metadata = {
                "M" : M,
                "nvecs" : nvecs,
                "probe_sets" : 2,
                "batch_size" : batch_size,
                "grid_size" : grid_size,
                "num_unique_groups": num_unique_groups,
                "total_unique_groups": total_unique_groups,
                "group_partition": (partition_rank, partition_count),
                "channels": {
                    metadata["name"]: metadata
                    for metadata in channel_metadata
                },
            }
        if multiple_projectors:
            return {
                "E": E,
                "projector_names": names,
                "channels": channels,
                "runtime": runtime,
                "metadata": common_metadata,
            }

        channel = channels[names[0]]
        result = {
            "E": E,
            "rho_sum": channel["rho_sum"],
            "rho2_sum": channel["rho2_sum"],
            "runtime": runtime,
            "metadata": {
                **common_metadata,
                "num_indices": channel_metadata[0]["num_indices"],
                "group_size": channel_metadata[0]["group_size"],
                "num_groups": channel_metadata[0]["num_groups"],
            },
        }
        if calculate_ipr:
            result["ipr"] = channel["ipr"]
        return result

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
    Return Jackson damping for M Chebyshev moments indexed 0 through M - 1.

    With theta = pi / M, the coefficients are
    g_m = ((M - m) cos(m theta) + sin(m theta) cot(theta)) / M.
    Thus g_0 = 1 and, for M > 1, g_{M-1} = 0 up to roundoff.
    """
    if M <= 0:
        raise ValueError("M must be positive")
    if M == 1:
        return np.ones(1)

    m = np.arange(M)
    theta = np.pi / M
    g = ((M - m) * np.cos(m * theta) +
         np.sin(m * theta) / np.tan(theta)) / M
    return g


class DeltaKernel:
    r"""
    Approximate the PDOS : rho(\omega) = \sum_m w_m * delta(\omega - \omega_m).
    
    ``HKPM.construct_approximator`` expects ``Hw_scalar`` to be the inverse
    frequency scale used to map physical frequencies into Chebyshev eps.
    Frequencies are kept in atomic units here, matching ``result["omega"]``.
    """
    def __init__(self, omega, weights, num_moments=3000, pad=1.1):
        omega = np.asarray(omega, dtype=float)
        weights = np.asarray(weights, dtype=float)
        if omega.shape != weights.shape:
            raise ValueError("omega and weights must have the same shape")
        if np.any(omega < 0):
            raise ValueError("omega must be non-negative")

        self.Hw_scalar = 1.0 / (np.max(omega) * pad)
        self.omega_scaled = omega * self.Hw_scalar
    
        self.moments = np.zeros(num_moments)

        T_prev = np.ones(len(self.omega_scaled))
        self.moments[0] = np.sum(weights * T_prev)

        T_curr = self.omega_scaled
        self.moments[1] = np.sum(weights * T_curr)

        for i in range(2, num_moments):
            T_next = 2 * self.omega_scaled * T_curr - T_prev
            self.moments[i] = np.sum(weights * T_next)
            T_prev, T_curr = T_curr, T_next
