import os

import numpy as np

from core import constant as CONST
from core.precision import resolve_precision
from core.field1D import (
    ElectromagneticFieldHessian,
    ElectromagneticFieldHessianGPU,
    cp,
    cufinufft,
    finufft,
    generate_hessian_matrix,
)


class BaseField:
    """
    Base class for fields whose extended modes are evaluated with a 2D NUFFT.

    Subclasses define their mode geometry and polarization vectors, while this
    class owns the cavity dimensions, volume normalization, array backend,
    NUFFT configuration, bare-field Hessian construction, and the interface
    used by coupled Hessian operators.

    Parameters
    ----------
    Lx, Ly, Lz : float
        Field dimensions along the Cartesian axes.
    kx : array_like, shape (n_kx,)
        Wavevectors along the short, densely contracted x axis.
    kyz : array_like, shape (n_kyz, 2)
        Wavevector pairs along the two NUFFT-transformed axes. The complete
        mode grid is the Cartesian product of ``kx`` and ``kyz``.
    ignore_V : bool, optional
        Use unit mode-volume normalization instead of ``Lx * Ly * Lz``.
    nufft_eps : float, optional
        Requested FINUFFT/cuFINUFFT tolerance.
    nufft_nthreads : int or None, optional
        Number of CPU NUFFT threads. If omitted, ``OMP_NUM_THREADS`` is used
        when it contains a positive integer.
    backend : {"numpy", "cupy"}, optional
        Array and NUFFT backend.

    Notes
    -----
    A concrete subclass supplies its mode normalization, polarizations, and
    forward/transpose coupling contractions. The separable mode grid and its
    physical/scaled coordinate conventions are fixed here so all 2D field
    implementations can use the same Hessian-facing interface.
    """

    def __init__(
        self,
        Lx,
        Ly,
        Lz,
        kx,
        kyz,
        ignore_V=False,
        nufft_eps=1e-9,
        nufft_nthreads=None,
        backend="numpy",
        dtype=np.complex128,
    ):
        #
        self.nufft_eps = nufft_eps
        self.nufft_nthreads = self._resolve_nthreads(nufft_nthreads)
        self.backend = self._normalize_backend(backend)
        self.xp = np if self.backend == "numpy" else cp
        self.precision = resolve_precision(dtype)
        self.real_dtype = self.precision.real_dtype
        self.complex_dtype = self.precision.complex_dtype
        self.dtype = self.complex_dtype

        if self.backend == "numpy" and self.nufft_nthreads is None:
            self.nufft_nthreads = 1

        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.V = 1 if ignore_V else Lx * Ly * Lz

        kx = np.asarray(kx, dtype=self.real_dtype)
        kyz = np.asarray(kyz, dtype=self.real_dtype)
        if kx.ndim != 1:
            raise ValueError("kx must be one-dimensional")
        if kyz.ndim != 2 or kyz.shape[1] != 2:
            raise ValueError("kyz must have shape (n_modes, 2)")

        # Physical wavevector units, 2*pi/L, used to nondimensionalize each
        # component. Denote dk
        # For example, dkx = 2 \pi / Lx
        # It is used in _scale_kx method
        self._kx_wavevector_scale = self._wavevector_scale(self.Lx)
        self._kyz_wavevector_scale = np.array(
            [self._wavevector_scale(self.Ly), self._wavevector_scale(self.Lz)],
            dtype=self.real_dtype,

        )
        # The ``_scaled_*`` arrays are the input wavevectors divided
        # by these units; they contain dimensionless mode coordinates.
        # For example, scaled_kx = kx / dkx, for kx is PHYSICAL wavevector
        self._scaled_kx = self._scale_kx(kx)
        self._scaled_kyz = self._scale_kyz(kyz)

        k_vectors = self._assemble_kvectors(kx, kyz)
        #
        self.k = np.sqrt(np.einsum("ki,ki->k", k_vectors, k_vectors))
        self.kc = np.sqrt(k_vectors[:, 0] ** 2 + k_vectors[:, 1] ** 2)
        self.kappa = np.sqrt(k_vectors[:, 1] ** 2 + k_vectors[:, 2] ** 2)
        self.omega = self.k * CONST.c
        self.N_photon = 2 * len(self.k)

        self._backend_static_cache = None
        self._nufft_geometry_cache = {}
        self._nufft_plan_cache = {}

    @staticmethod
    def _normalize_backend(backend):
        backend = str(backend).lower()
        if backend == "numpy":
            return backend
        if backend == "cupy":
            if cp is None:
                raise ImportError("cupy is required for field backend='cupy'")
            return backend
        raise ValueError("backend must be either 'numpy' or 'cupy'")

    def _is_gpu_backend(self):
        return self.backend == "cupy"

    def _as_backend_array(self, values, dtype=None):
        return self.xp.asarray(values, dtype=dtype)

    def _as_backend_contiguous(self, values, dtype=None):
        if self._is_gpu_backend():
            return cp.ascontiguousarray(cp.asarray(values), dtype=dtype)
        return np.ascontiguousarray(values, dtype=dtype)

    @staticmethod
    def _read_nthreads():
        value = os.environ.get("OMP_NUM_THREADS")
        if value is None:
            return None
        try:
            nthreads = int(value)
        except ValueError:
            return None
        return nthreads if nthreads > 0 else None

    @classmethod
    def _resolve_nthreads(cls, nthreads):
        if nthreads is None:
            return cls._read_nthreads()
        try:
            nthreads = int(nthreads)
        except (TypeError, ValueError):
            return None
        return nthreads if nthreads > 0 else None

    def _check_R(self, R, shape1=3):
        R = self._as_backend_array(R)
        if R.ndim != 2 or R.shape[1] != shape1:
            raise ValueError(f"R must have shape (n_samples, {shape1})")
        return R

    def _eval_mode_function_TE(self, R):
        raise NotImplementedError

    def _eval_mode_function_TM(self, R):
        raise NotImplementedError

    def _mode_prefactor(self):
        raise NotImplementedError

    def get_hessian(self, form, dtype=None, backend=None):
        """Construct the bare electromagnetic-field Hessian.

        The TE and TM polarizations have the same mode frequencies, so
        ``self.omega`` is repeated once for each polarization. In canonical
        field coordinates ``(q, p)``, the resulting Hessian is diagonal with
        blocks ``diag(omega**2, 1)``.

        Parameters
        ----------
        form : {"matrix", "operator"}
            Return a dense diagonal matrix or a matrix-free linear operator.
        dtype : numpy.dtype, optional
            Numerical data type of the returned Hessian. The default is
            ``numpy.complex64``.
        backend : {"numpy", "cupy"} or None, optional
            Backend used for the operator form. If ``None``, use the field's
            configured backend. The dense matrix form is always a NumPy array.

        Returns
        -------
        numpy.ndarray or scipy.sparse.linalg.LinearOperator
            Bare-field Hessian with shape
            ``(2 * N_photon, 2 * N_photon)``. A CuPy-backed linear operator is
            returned when ``form="operator"`` and ``backend="cupy"``.

        Raises
        ------
        ValueError
            If ``form`` or ``backend`` is unsupported.
        ImportError
            If the CuPy operator is requested but CuPy/CuPyX is unavailable.
        """
        backend = self.backend if backend is None else self._normalize_backend(backend)
        dtype = self.complex_dtype if dtype is None else dtype
        frequencies = np.tile(self.omega, 2)
        if form == "matrix":
            return generate_hessian_matrix(frequencies=frequencies, dtype=dtype)
        if form == "operator":
            if backend == "cupy":
                return ElectromagneticFieldHessianGPU(
                    frequencies=frequencies,
                    dtype=dtype,
                )
            return ElectromagneticFieldHessian(
                frequencies=frequencies,
                dtype=dtype,
            )
        raise ValueError(f"Unsupported Hessian form: {form}")

    def _get_block_scale(self, k0, block):
        if block == "phi":
            return 137 * k0
        if block == "pi":
            return self.xp.ones_like(k0)
        raise ValueError("block must be either 'phi' or 'pi'")

    def _nufft2d(self):
        """
        Return the one-shot NUFFT callable for legacy callers.
        """
        if self._is_gpu_backend():
            if cufinufft is None:
                raise ImportError("cufinufft is required for field backend='cupy'")
            return cufinufft.nufft2d3
        if finufft is None:
            raise ImportError("finufft is required for field NUFFT sums: pip install finufft")
        return finufft.nufft2d3

    def _plan_nufft2d(self, Ryz, nvecs):
        """
        Build reusable 2D type-3 NUFFT plans for the current ``Ryz`` grid.
        """
        geometry = self._nufft_geometry(Ryz)
        self.nufft_plan = {
            "sum_over_modes": self._get_nufft_plan("sum_over_modes", geometry, nvecs),
            "sum_over_atoms": self._get_nufft_plan("sum_over_atoms", geometry, nvecs),
        }
        return self.nufft_plan

    def _nufft_plan_options(self, nvecs):
        options = {
            "n_trans": int(nvecs),
            "eps": self.nufft_eps,
            "isign": +1,
            "dtype": self.complex_dtype.name,
        }
        if self._is_gpu_backend():
            # cuFINUFFT defaults to device 0 independently of CuPy's device.
            options["gpu_device_id"] = int(cp.cuda.runtime.getDevice())
        elif self.nufft_nthreads is not None:
            options["nthreads"] = self.nufft_nthreads
        return options

    def _new_nufft_plan(self, nvecs):
        if self._is_gpu_backend():
            if cufinufft is None:
                raise ImportError("cufinufft is required for field backend='cupy'")
            try:
                return cufinufft.Plan(3, 2, **self._nufft_plan_options(nvecs))
            except RuntimeError as exc:
                raise RuntimeError(
                    "cufinufft failed to create a 2D type-3 reusable plan "
                    f"with n_trans={int(nvecs)}, eps={self.nufft_eps}, "
                    f"dtype='{self.complex_dtype.name}'"
                ) from exc
        if finufft is None:
            raise ImportError("finufft is required for field NUFFT sums: pip install finufft")
        return finufft.Plan(3, 2, **self._nufft_plan_options(nvecs))

    def _get_nufft_plan(self, direction, geometry, nvecs):
        """
        Return a cached plan for one NUFFT direction and batch size.

        FINUFFT/cuFINUFFT plans bind both source and target points. The Hessian
        path calls the same transforms repeatedly for fixed ``Ryz`` while only
        the coefficient arrays change, so cache by geometry identity and
        ``n_trans``.
        """
        if direction not in {"sum_over_modes", "sum_over_atoms"}:
            raise ValueError("direction must be 'sum_over_modes' or 'sum_over_atoms'")

        key = (direction, geometry["cache_key"], int(nvecs))
        if key in self._nufft_plan_cache:
            return self._nufft_plan_cache[key]

        plan = self._new_nufft_plan(nvecs)
        if direction == "sum_over_modes":
            plan.setpts(
                geometry["scaled_ky"],
                geometry["scaled_kz"],
                s=geometry["target_y"],
                t=geometry["target_z"],
            )
        else:
            plan.setpts(
                geometry["source_y"],
                geometry["source_z"],
                s=geometry["scaled_ky"],
                t=geometry["scaled_kz"],
            )
        self._nufft_plan_cache[key] = plan
        return plan

    def _execute_nufft_plan(self, direction, geometry, values):
        plan = self._get_nufft_plan(direction, geometry, values.shape[0])
        return plan.execute(values)

    def _backend_static_arrays(self):
        """Return cached field-mode arrays resident on the active backend 
        (e.g. GPU if requested).

        The scaled wavevectors and mode prefactors do not change between
        coupling or Hessian operations. On the first call, this method converts
        them to arrays belonging to ``self.xp`` and caches the result. For the
        CuPy backend, this creates one GPU-resident copy of the original NumPy
        data and avoids repeated CPU-to-GPU transfers. For the NumPy backend,
        ``numpy.asarray`` may reuse compatible input arrays without copying.

        Returns
        -------
        dict
            Backend arrays named ``scaled_kx``, ``scaled_kyz``, and
            ``mode_prefactor``. The prefactor has shape ``(n_kx, n_kyz)`` for
            broadcasting over the separable mode grid.
        """
        if self._backend_static_cache is None:

            n_kx = len(self._scaled_kx)
            n_kyz = len(self._scaled_kyz)
            # scaled \tilde{kx} = kx / dkx (for NUFFT)
            scaled_kx = self._as_backend_array(self._scaled_kx)
            # similarly
            scaled_kyz = self._as_backend_array(self._scaled_kyz)

            self._backend_static_cache = {
                "scaled_kx": scaled_kx,
                "scaled_kyz": scaled_kyz,
                "mode_prefactor": self._as_backend_array(
                    self._mode_prefactor().reshape(n_kx, n_kyz)
                ),
            }
        return self._backend_static_cache

    def _nufft_geometry(self, Ryz, y_sign=1):
        """Prepare and cache the geometry for two-dimensional NUFFT operations.

        The method converts the atomic ``(y, z)`` coordinates and the
        dimensionless ``(ky, kz)`` mode coordinates to contiguous arrays on the
        active backend. It also computes the mode phase required by the shifted
        cavity-coordinate convention. The same geometry is used to configure
        both the mode-to-atom and atom-to-mode NUFFT plans.

        Parameters
        ----------
        Ryz : array_like, shape (2,) or (n_samples, 2)
            Atomic coordinates in the ``(y, z)`` plane. A single coordinate
            pair is promoted to a one-row matrix.
        y_sign : {-1, 1}, optional
            Sign applied to the y coordinates and their associated phase.
            ``-1`` supplies the reflected-y geometry needed by sine/cosine
            contractions; the default is ``1``.

        Returns
        -------
        dict
            Cached NUFFT geometry containing the source and target coordinates,
            scaled mode coordinates, phase corrections, sample count, original
            ``Ryz`` reference, and the key used by the geometry and plan caches.
            Array values reside on the field's active NumPy or CuPy backend.

        Raises
        ------
        ValueError
            If ``Ryz`` does not have a supported shape or ``y_sign`` is not
            either ``-1`` or ``1``.

        Notes
        -----
        Cache lookup uses the identity of the normalized ``Ryz`` array, in
        addition to its shape, dtype, backend, and ``y_sign``. Reusing the same
        array object therefore avoids rebuilding the geometry and NUFFT plans.
        Do not modify that array in place after it has been cached.
        """
        Ryz = self._as_ryz_matrix(Ryz)
        if y_sign not in {-1, 1}:
            raise ValueError("y_sign must be either -1 or 1")

        # Generate cache that serve as key for hash map to retrieve 
        # the geometry of NUFFT calculations
        cache_key = (
            self.backend,
            id(Ryz),
            tuple(Ryz.shape),
            str(Ryz.dtype),
            y_sign,
        )

        if cache_key in self._nufft_geometry_cache:
            return self._nufft_geometry_cache[cache_key]

        Ryz_backend = self._as_backend_array(Ryz, dtype=self.real_dtype)
        source_y = self._as_backend_contiguous(
            y_sign * Ryz_backend[:, 0],
            dtype=self.real_dtype,
        )
        source_z = self._as_backend_contiguous(Ryz_backend[:, 1], dtype=self.real_dtype)

        static = self._backend_static_arrays()
        # scaled_k refer to scaled k-vector, 
        scaled_kyz = static["scaled_kyz"]
        scaled_ky = self._as_backend_contiguous(scaled_kyz[:, 0], dtype=self.real_dtype)
        scaled_kz = self._as_backend_contiguous(scaled_kyz[:, 1], dtype=self.real_dtype)

        # while k_scale refer to unit: 2 * pi/L
        kyz_scale = self._as_backend_array(self._kyz_wavevector_scale, dtype=self.real_dtype)

        # phase associate with rescaling the coordinates:
        # tilde{R} = (2 * pi  / L)* (R - L / 2) \in [-pi, pi] 
        # hence, the phase is exp(i * dk * L/2); dk = 2 * pi / L
        phase_offset = 0.5 * self._as_backend_array(
            np.array([self.Ly, self.Lz], dtype=self.real_dtype)
        ) * kyz_scale
        phase = self.xp.exp(
            1j * (
                y_sign * scaled_kyz[:, 0] * phase_offset[0]
                + scaled_kyz[:, 1] * phase_offset[1]
            )
        )

        geometry = {
            "cache_key": cache_key,
            "Ryz_ref": Ryz,
            "n_samples": Ryz.shape[0],
            "source_y": source_y,
            "source_z": source_z,
            "target_y": source_y,
            "target_z": source_z,
            "scaled_ky": scaled_ky,
            "scaled_kz": scaled_kz,
            "mode_phase": phase,
            "atom_phase": phase,
        }
        self._nufft_geometry_cache[cache_key] = geometry
        return geometry

    def _as_rx_vector(self, Rx):
        """Normalize x-coordinate data to a one-dimensional NumPy array.

        Parameters
        ----------
        Rx : scalar or array_like
            Scaled x coordinates. A scalar is promoted to a one-element array.
            CuPy input is copied from GPU to CPU before normalization.

        Returns
        -------
        numpy.ndarray, shape (n_rx,)
            One-dimensional coordinates with dtype ``numpy.float64``.

        Raises
        ------
        ValueError
            If the normalized input is not one-dimensional.
        """
        if cp is not None and isinstance(Rx, cp.ndarray):
            Rx = cp.asnumpy(Rx)
        Rx = np.asarray(Rx, dtype=self.real_dtype)
        if Rx.ndim == 0:
            Rx = Rx[None]
        if Rx.ndim != 1:
            raise ValueError("Rx must be one-dimensional")
        return Rx

    def _as_ryz_matrix(self, Ryz):
        """Normalize paired y-z coordinates to a two-dimensional array.

        Parameters
        ----------
        Ryz : array_like, shape (2,) or (n_ryz, 2)
            Scaled ``(y, z)`` coordinate pairs. A single pair is promoted to
            shape ``(1, 2)``.

        Returns
        -------
        numpy.ndarray or cupy.ndarray, shape (n_ryz, 2)
            Coordinate matrix on the same CPU or GPU backend as the input.
            Non-CuPy input is converted to NumPy with dtype ``float64``.

        Raises
        ------
        ValueError
            If the input is neither one coordinate pair nor a matrix whose
            second dimension has length two.
        """
        if cp is not None and isinstance(Ryz, cp.ndarray):
            if Ryz.ndim == 1:
                if len(Ryz) != 2:
                    raise ValueError("Ryz must have shape (2,) or (n_yz, 2)")
                return Ryz[None, :]
            if Ryz.ndim == 2 and Ryz.shape[1] == 2:
                return Ryz
            raise ValueError("Ryz must have shape (2,) or (n_yz, 2)")

        Ryz = np.asarray(Ryz, dtype=self.real_dtype)
        if Ryz.ndim == 1:
            if len(Ryz) != 2:
                raise ValueError("Ryz must have shape (2,) or (n_yz, 2)")
            return Ryz[None, :]
        if Ryz.ndim == 2 and Ryz.shape[1] == 2:
            return Ryz
        raise ValueError("Ryz must have shape (2,) or (n_yz, 2)")

    @staticmethod
    def _as_rx_ryz_vector_data(values, n_rx, n_ryz, component_dim, name):
        """Normalize vector data on a separable ``Rx``-``Ryz`` position grid.

        Parameters
        ----------
        values : array_like
            Vector data supplied in flattened or grid form. For a single
            x coordinate, ``(n_ryz, component_dim)`` is also accepted.
        n_rx : int
            Number of x coordinates in the position grid.
        n_ryz : int
            Number of y-z coordinate pairs in the position grid.
        component_dim : int
            Number of vector components stored at each grid point.
        name : str
            Input name used in validation error messages.

        Returns
        -------
        numpy.ndarray or cupy.ndarray, shape (n_rx, n_ryz, component_dim)
            Data reshaped to the explicit position-grid layout while preserving
            its NumPy or CuPy backend and dtype.

        Raises
        ------
        ValueError
            If ``values`` does not match any supported input shape.

        Notes
        -----
        A two-dimensional array with shape
        ``(n_rx * n_ryz, component_dim)`` is interpreted with ``Ryz`` as the
        fast-varying position index.
        """
        if cp is not None and isinstance(values, cp.ndarray):
            values = cp.asarray(values)
        else:
            values = np.asarray(values)
        if values.ndim == 2 and values.shape == (n_ryz, component_dim) and n_rx == 1:
            return values[None, :, :]
        if values.ndim == 2 and values.shape == (n_rx * n_ryz, component_dim):
            return values.reshape(n_rx, n_ryz, component_dim)
        if values.ndim == 3 and values.shape == (n_rx, n_ryz, component_dim):
            return values
        raise ValueError(
            f"{name} must have shape ({n_ryz}, {component_dim}) for one Rx, "
            f"({n_rx * n_ryz}, {component_dim}), or "
            f"({n_rx}, {n_ryz}, {component_dim})"
        )

    def _sum_over_modes_kyz_batch(self, coefficients, Ryz):
        """Evaluate batched mode-to-position sums over the ``(ky, kz)`` modes.

        Each row of ``coefficients`` defines an independent two-dimensional
        type-3 NUFFT,

        ``f_t(r) = sum_m c[t, m] * exp(i * k_m dot r)``,

        evaluated at every coordinate pair in ``Ryz``. Before execution, the
        coefficients are multiplied by the cached phase that restores the
        half-cavity coordinate shift.

        Parameters
        ----------
        coefficients : array_like, shape (n_terms, n_kyz)
            Mode coefficients for ``n_terms`` independent transforms, where
            ``n_kyz == len(self._scaled_kyz)``.
        Ryz : array_like, shape (2,) or (n_ryz, 2)
            Scaled and centered ``(y, z)`` target coordinates. A single pair is
            promoted to shape ``(1, 2)``.

        Returns
        -------
        numpy.ndarray or cupy.ndarray, shape (n_terms, n_ryz)
            Complex position-space sums on the active backend.

        Raises
        ------
        ValueError
            If ``coefficients`` is not two-dimensional with one column per
            ``(ky, kz)`` mode, or if ``Ryz`` has an unsupported shape.
        ImportError
            If the NUFFT package required by the configured backend is
            unavailable.

        Notes
        -----
        Coefficients are converted to contiguous ``complex128`` arrays before
        execution. Geometry and NUFFT plans are cached for repeated calls with
        the same ``Ryz`` object and batch size.
        """
        coefficients = self._as_backend_array(coefficients)
        geometry = self._nufft_geometry(Ryz)

        if coefficients.ndim != 2 or coefficients.shape[1] != len(self._scaled_kyz):
            raise ValueError("coefficients must have shape (n_terms, len(self.kyz))")

        # add the phase of coordinate scaling to the coefficients of the NUFFT sum
        coefficients = self._as_backend_contiguous(
            coefficients * geometry["mode_phase"][None, :],
            dtype=self.complex_dtype,
        )
        result = self._execute_nufft_plan("sum_over_modes", geometry, coefficients)
        return result

    def _sum_over_atoms_kyz_batch(self, values, Ryz):
        """Transpose counterpart of :meth:`_sum_over_modes_kyz_batch`."""
        values = self._as_backend_array(values)
        geometry = self._nufft_geometry(Ryz)

        if values.ndim != 2 or values.shape[1] != geometry["n_samples"]:
            raise ValueError("values must have shape (n_terms, len(Ryz))")

        values = self._as_backend_contiguous(values, dtype=self.complex_dtype)

        result = self._execute_nufft_plan("sum_over_atoms", geometry, values)
        return geometry["atom_phase"][None, :] * result

    def _sum_over_modes_kyz_trig_batch(self, coefficients, Ryz, parity):
        """Evaluate batched y-trigonometric, z-plane-wave mode sums.

        For each coefficient row, this method evaluates either

        ``sum_m c[t, m] * sin(ky_m * y) * exp(i * kz_m * z)``

        or the corresponding expression with ``cos(ky_m * y)``. The
        trigonometric dependence is reconstructed from two plane-wave NUFFTs
        evaluated with positive and negative y geometry:

        ``sin(theta) = (exp(i*theta) - exp(-i*theta)) / (2i)``

        and

        ``cos(theta) = (exp(i*theta) + exp(-i*theta)) / 2``.

        Parameters
        ----------
        coefficients : array_like, shape (n_terms, n_kyz)
            Mode coefficients for ``n_terms`` independent transforms, with one
            column per stored ``(ky, kz)`` mode.
        Ryz : array_like, shape (2,) or (n_ryz, 2)
            Scaled and centered ``(y, z)`` target coordinates. A single pair is
            promoted to shape ``(1, 2)``.
        parity : array_like of {"sin", "cos"}, shape (n_terms,)
            Selects the y dependence independently for each coefficient row.

        Returns
        -------
        numpy.ndarray or cupy.ndarray, shape (n_terms, n_ryz)
            Complex position-space sums on the active backend.

        Raises
        ------
        ValueError
            If ``parity`` does not contain exactly one valid entry per
            coefficient row, if the coefficient shape does not match the mode
            grid, or if ``Ryz`` has an unsupported shape.
        ImportError
            If the NUFFT package required by the configured backend is
            unavailable.

        Notes
        -----
        Both reflected and unreflected NUFFT geometries and plans are cached for
        reuse with the same ``Ryz`` object and batch size.
        """
        coefficients = self._as_backend_array(coefficients)
        parity = np.asarray(parity)
        if coefficients.ndim != 2 or parity.shape != (coefficients.shape[0],):
            raise ValueError("parity must have one entry per coefficient row")
        if np.any((parity != "sin") & (parity != "cos")):
            raise ValueError("parity entries must be either 'sin' or 'cos'")

        plus = self._sum_over_modes_kyz_batch(coefficients, Ryz)
        minus_geometry = self._nufft_geometry(Ryz, y_sign=-1)
        minus_coefficients = self._as_backend_contiguous(
            coefficients * minus_geometry["mode_phase"][None, :],
            dtype=self.complex_dtype,
        )
        minus = self._execute_nufft_plan(
            "sum_over_modes",
            minus_geometry,
            minus_coefficients,
        )

        result = self.xp.empty_like(plus)
        sin_rows = self._as_backend_array(parity == "sin")
        result[sin_rows] = (plus[sin_rows] - minus[sin_rows]) / (2j)
        result[~sin_rows] = (plus[~sin_rows] + minus[~sin_rows]) / 2
        return result

    def _sum_over_atoms_kyz_trig_batch(self, values, Ryz, parity):
        """Transpose counterpart of :meth:`_sum_over_modes_kyz_trig_batch`."""
        values = self._as_backend_array(values)
        parity = np.asarray(parity)
        if values.ndim != 2 or parity.shape != (values.shape[0],):
            raise ValueError("parity must have one entry per value row")
        if np.any((parity != "sin") & (parity != "cos")):
            raise ValueError("parity entries must be either 'sin' or 'cos'")

        plus = self._sum_over_atoms_kyz_batch(values, Ryz)
        minus_geometry = self._nufft_geometry(Ryz, y_sign=-1)
        minus_values = self._as_backend_contiguous(values, dtype=self.complex_dtype)
        minus = self._execute_nufft_plan(
            "sum_over_atoms",
            minus_geometry,
            minus_values,
        )
        minus = minus_geometry["atom_phase"][None, :] * minus

        result = self.xp.empty_like(plus)
        sin_rows = self._as_backend_array(parity == "sin")
        result[sin_rows] = (plus[sin_rows] - minus[sin_rows]) / (2j)
        result[~sin_rows] = (plus[~sin_rows] + minus[~sin_rows]) / 2
        return result
    @staticmethod
    def _wavevector_scale(length):
        """
        Return the fundamental periodic wavevector scale for a field dimension.

        Parameters
        ----------
        length : float
            Field dimension associated with the wavevector component: ``Lx``
            for ``kx``, ``Ly`` for ``ky``, or ``Lz`` for ``kz``.

        Returns
        -------
        float
            Wavevector scale ``2 * pi / length``. The small padding factor
            keeps scaled coordinates just inside numerical transform bounds.
        """
        return 2.0 * np.pi / (length * (1.0 + 1e-12))

    def _scale_kx(self, kx):
        """
        Scale kx vector 
        """
        return np.asarray(kx, dtype=self.real_dtype) / self._kx_wavevector_scale

    def _scale_kyz(self, kyz):
        """
        Scale kyz vector 
        """
        return np.asarray(kyz, dtype=self.real_dtype) / self._kyz_wavevector_scale[None, :]

    def scaled_to_original_wavevectors(self, scaled_kx=None, scaled_kyz=None):
        """
        Convert scaled cavity wavevectors back to physical wavevectors.
        """
        if scaled_kx is None:
            scaled_kx = self._scaled_kx
        if scaled_kyz is None:
            scaled_kyz = self._scaled_kyz
        kx = np.asarray(scaled_kx, dtype=self.real_dtype) * self._kx_wavevector_scale
        kyz = np.asarray(scaled_kyz, dtype=self.real_dtype) * self._kyz_wavevector_scale[None, :]
        return kx, kyz

    @property
    def scaled_kx(self):
        return self._scaled_kx

    @property
    def scaled_kyz(self):
        return self._scaled_kyz

    @property
    def scaled_k_vectors(self):
        return self._assemble_kvectors(self._scaled_kx, self._scaled_kyz)

    @property
    def kx(self):
        kx, _ = self.scaled_to_original_wavevectors()
        return kx

    @property
    def kyz(self):
        _, kyz = self.scaled_to_original_wavevectors()
        return kyz

    @property
    def k_vectors(self):
        kx, kyz = self.scaled_to_original_wavevectors()
        return self._assemble_kvectors(kx, kyz)

    @staticmethod
    def _assemble_kvectors(kx, kyz):
        """
        Build the full mode list from separable x and yz wavevector grids.

        The returned array is the Cartesian product of ``kx`` and ``kyz``. The
        ``kyz`` index is the fast axis, matching the reshape convention used by
        the NUFFT coupling helpers.

        Parameters
        ----------
        kx : array_like, shape (n_kx,)
            Physical x components of the wavevectors.
        kyz : array_like, shape (n_kyz, 2)
            Physical ``(ky, kz)`` wavevector pairs.

        Returns
        -------
        ndarray, shape (n_kx * n_kyz, 3)
            Full wavevector list ordered as ``(kx_i, ky_j, kz_j)`` for each
            ``kx_i`` and each ``kyz_j``.
        """
        kx_column = np.repeat(kx, len(kyz))[:, None]
        kyz_block = np.tile(kyz, (len(kx), 1))
        return np.hstack([kx_column, kyz_block])

    def _scaled_position_offset(self):
        return 0.5 * np.array([self.Lx, self.Ly, self.Lz]) * np.array(
            [
                self._kx_wavevector_scale,
                self._kyz_wavevector_scale[0],
                self._kyz_wavevector_scale[1],
            ]
        )

    def _scale_positions(self, R):
        R = self._check_R(R)
        scale = self._as_backend_array(
            [
                self._kx_wavevector_scale,
                self._kyz_wavevector_scale[0],
                self._kyz_wavevector_scale[1],
            ],
            dtype=self.real_dtype,
        )
        ref = 0.5 * self._as_backend_array(
            [self.Lx, self.Ly, self.Lz], dtype=self.real_dtype
        )
        return (R - ref[None, :]) * scale[None, :]

    def _scaled_kxR(self, R, index=None):
        """
        Compute k dot R from scaled coordinates.

        ``R`` must already be scaled as ``scale * (R_original - L / 2)``.
        The stored wavevectors are scaled as ``k_original / scale``.  The
        removed origin shift is added back here so the returned phase argument
        is exactly ``k_original * R_original``.
        """
        R = self._check_R(R)
        xp = self.xp
        scaled_k_vectors = self._as_backend_array(self.scaled_k_vectors)
        offset = self._as_backend_array(self._scaled_position_offset())
        if index is None:
            return xp.einsum("ki,mi->km", scaled_k_vectors, R) + xp.einsum(
                "ki,i->k",
                scaled_k_vectors,
                offset,
            )[:, None]
        if not isinstance(index, int) or index < 0 or index >= 3:
            raise ValueError("index must be an integer in [0, 2]")
        return (
            xp.einsum("k,m->km", scaled_k_vectors[:, index], R[:, index])
            + scaled_k_vectors[:, index, None] * offset[index]
        )

    def _scaled_kxR_backend(self, R, index=None):
        return self._scaled_kxR(R, index=index)

    def eval_mode_function(self, R, scaled=False):
        """
        Evaluate TE/TM mode functions.

        Parameters
        ----------
        R : ndarray, shape (n_samples, 3)
            Positions. By default these are physical positions in the cavity
            box. If ``scaled=True``, they must already be scaled as
            ``scale * (R_original - L / 2)`` on every axis.
        scaled : bool, optional
            Set to True when passing positions from
            ``EnsembleYzWCO6.scaled_atom_positions()``.
        """
        if not scaled:
            R = self._scale_positions(R)
        return self._eval_mode_function_TE(R), self._eval_mode_function_TM(R)

    def eval_mode_function_scaled(self, R):
        """
        Evaluate TE/TM mode functions for already scaled positions.

        ``R`` must be scaled as ``scale * (R_original - L / 2)``. This is the
        coordinate convention used by the NUFFT coupling helpers.
        """
        return self.eval_mode_function(R, scaled=True)


    def _coupling_sum_precompute(self, Rx, block):
        """Precompute the x-dependent standing-wave factors for coupling sums.

        ``Rx`` uses the centered, dimensionless coordinate convention
        ``delta_kx * (x - Lx/2)``. This method restores the removed half-cavity
        offset and evaluates ``sin(kx*x)`` and ``cos(kx*x)`` for every
        combination of x coordinate and stored x wavevector.

        Parameters
        ----------
        Rx : scalar or array_like, shape (n_rx,)
            Scaled and centered x coordinates. A scalar is promoted to a
            one-element array.
        block : str
            Coupling-block identifier, normally ``"phi"`` or ``"pi"``. It is
            stored with the result so reuse with a different block can be
            detected.

        Returns
        -------
        dict
            Precomputed data with the following entries:

            ``block``
                The coupling-block identifier supplied by the caller.
            ``Rx``
                A NumPy copy of the normalized x coordinates.
            ``sin_x``, ``cos_x``
                Contiguous arrays on the active backend, each with shape
                ``(n_rx, n_kx)``.

        Raises
        ------
        ValueError
            If ``Rx`` cannot be normalized to a one-dimensional array.

        Notes
        -----
        The returned dictionary can be passed as ``precomputed_data`` to the
        forward and transpose coupling contractions, avoiding repeated
        trigonometric evaluations for fixed x coordinates.
        """
        xp = self.xp
        Rx = self._as_rx_vector(Rx)
        Rx_backend = self._as_backend_array(Rx)

        phase_offset = 0.5 * self.Lx * self._kx_wavevector_scale
        x = Rx_backend[:, None] * self._as_backend_array(self._scaled_kx)[None, :]
        x = x + phase_offset * self._as_backend_array(self._scaled_kx)[None, :]

        return {
            "block": block,
            "Rx": Rx.copy(),
            "sin_x": self._as_backend_contiguous(xp.sin(x)),
            "cos_x": self._as_backend_contiguous(xp.cos(x)),
        }

    def _check_precomputed_sum_block(self, Rx, block, precomputed_data):
        """Create or validate precomputed x-dependent coupling factors.

        When no precomputed data is supplied, this method generates the
        standing-wave factors with :meth:`_coupling_sum_precompute`. Otherwise,
        it verifies that the data belongs to the requested coupling block and x
        coordinates and that its sine and cosine arrays match the current mode
        grid.

        Parameters
        ----------
        Rx : scalar or array_like, shape (n_rx,)
            Scaled and centered x coordinates used by the coupling contraction.
            A scalar is promoted to a one-element array.
        block : str
            Coupling-block identifier, normally ``"phi"`` or ``"pi"``.
        precomputed_data : dict or None
            Previously generated data containing ``block``, ``Rx``, ``sin_x``,
            and ``cos_x``. If ``None``, new data is generated.

        Returns
        -------
        dict
            Newly generated or validated precomputed data. ``sin_x`` and
            ``cos_x`` each have shape ``(n_rx, n_kx)``.

        Raises
        ------
        ValueError
            If ``Rx`` is invalid, the data was generated for another block or
            set of x coordinates, or the trigonometric arrays have incompatible
            shapes.
        KeyError
            If supplied data is missing ``sin_x`` or ``cos_x``.
        """
        Rx = self._as_rx_vector(Rx)
        if precomputed_data is None:
            precomputed_data = self._coupling_sum_precompute(Rx, block)
        elif precomputed_data.get("block") != block:
            raise ValueError("precomputed_data was generated for a different block")
        elif not np.allclose(precomputed_data.get("Rx"), Rx):
            raise ValueError("precomputed_data was generated for a different Rx")

        expected_shape = (Rx.shape[0], len(self._scaled_kx))
        if precomputed_data["sin_x"].shape != expected_shape:
            raise ValueError("precomputed_data has incompatible sin_x shape")
        if precomputed_data["cos_x"].shape != expected_shape:
            raise ValueError("precomputed_data has incompatible cos_x shape")
        return precomputed_data

    def _coupling_sum(
        self,
        Rx,
        Ryz,
        U,
        vector,
        block,
        precomputed_data=None,
    ):
        raise NotImplementedError

    def _coupling_sum_transpose(
        self,
        Rx,
        Ryz,
        U,
        vector,
        block,
        precomputed_data=None,
    ):
        raise NotImplementedError


class FabryPerotCavity(BaseField):
    """
    Fabry-Perot cavity with mirrors normal to the x axis.

    This implementation stores modes as the Cartesian product of ``kx`` and
    ``kyz``.  The ``kyz`` axis is the fast mode axis, and coupling contractions
    use 2D NUFFT over ``(ky, kz)`` plus cached dense factors along ``kx``.

    Parameters
    ----------
    Lx, Ly, Lz : float
        Cavity lengths along the x, y, and z axes.
    kx : array_like, shape (n_kx,)
        Physical x components of the cavity wavevectors. These are wavevectors
        such as ``n * pi / Lx``, not integer mode numbers. This axis is assumed
        to be small and is handled by cached dense factors.
    kyz : array_like, shape (n_kyz, 2)
        Physical ``(ky, kz)`` wavevector pairs. These are wavevectors such as
        ``2 * pi * n / L`` along periodic axes, not integer mode numbers. This
        axis may be large and is handled by 2D NUFFT contractions.
    ignore_V : bool, optional
        If True, use unit mode-volume normalization. If False, use the physical
        cavity volume ``Lx * Ly * Lz`` in the mode prefactor.
    nufft_eps : float, optional
        Requested FINUFFT/cuFINUFFT tolerance for coupling contractions.
    nufft_nthreads : int or None, optional
        Number of CPU NUFFT threads. If None, the value is read from
        ``OMP_NUM_THREADS`` when available.
    backend : {"numpy", "cupy"}, optional
        Array backend. ``"numpy"`` uses FINUFFT on CPU, and ``"cupy"`` uses
        cuFINUFFT on GPU.

    Attributes
    ----------
    k_vectors : ndarray, shape (n_kx * n_kyz, 3)
        Full Cartesian product of ``kx`` and ``kyz`` wavevectors.
    k, omega : ndarray
        Wavevector magnitudes and photon frequencies, with ``omega = c * k``.
    N_photon : int
        Number of photon canonical coordinates per q or p block, including TE
        and TM polarizations.

    Notes
    -----
    Passing integer mode indices directly as ``kx`` or ``kyz`` can make the
    rescaled type-3 NUFFT wavevectors enormous and may force FINUFFT into a
    very large allocation. Convert mode indices to physical wavevectors before
    constructing the cavity.
    """

    def __init__(
        self,
        Lx,
        Ly,
        Lz,
        kx,
        kyz,
        ignore_V=False,
        nufft_eps=1e-9,
        nufft_nthreads=None,
        backend="numpy",
        dtype=np.complex128,
    ):
        super().__init__(
            Lx=Lx,
            Ly=Ly,
            Lz=Lz,
            kx=kx,
            kyz=kyz,
            ignore_V=ignore_V,
            nufft_eps=nufft_eps,
            nufft_nthreads=nufft_nthreads,
            backend=backend,
            dtype=dtype,
        )

        self._mode_prefactor_values = np.full(
            len(self.k), np.sqrt(1 / self.V), dtype=self.real_dtype
        )
        self._kyz_mode_data_cache = {}

    def _mode_prefactor(self):
        """
        Return the electromagnetic mode normalization prefactor.

        The prefactor is ``1 / sqrt(V)`` for every mode, where ``V`` is either
        the cavity volume ``Lx * Ly * Lz`` or one when ``ignore_V=True``.

        Returns
        -------
        ndarray, shape (n_modes,)
            Real mode prefactors ordered consistently with ``self.k_vectors``.
        """
        return self._mode_prefactor_values

    def _kappa_unit(self):
        """
        Return the in-plane unit wavevector for each cavity mode.

        For a mode ``k = (kx, ky, kz)``, this returns
        ``kappa_hat = (0, ky, kz) / sqrt(ky**2 + kz**2)``. Modes with zero
        in-plane wavevector use ``z_hat`` as a deterministic fallback so that
        TE/TM polarization vectors remain well defined.

        Returns
        -------
        ndarray, shape (n_modes, 3)
            Unit vectors in the yz plane, ordered consistently with
            ``self.k_vectors``.
        """
        kappa_unit = np.zeros_like(self.k_vectors, dtype=float)
        nonzero = ~np.isclose(self.kappa, 0.0)
        kappa_unit[nonzero, 1] = self.k_vectors[nonzero, 1] / self.kappa[nonzero]
        kappa_unit[nonzero, 2] = self.k_vectors[nonzero, 2] / self.kappa[nonzero]
        kappa_unit[~nonzero, 2] = 1.0
        return kappa_unit

    def _eta(self):
        """
        Return the TE polarization unit vector for each cavity mode.

        The vector is defined as ``eta = kappa_hat cross x_hat`` for
        ``kappa_hat = (0, ky, kz) / sqrt(ky**2 + kz**2)``. Since ``kappa_hat``
        lies in the yz plane, ``eta`` also lies in the yz plane and is
        perpendicular to ``kappa_hat``. The zero-kappa fallback from
        ``_kappa_unit`` gives ``eta = y_hat``.

        Returns
        -------
        ndarray, shape (n_modes, 3)
            TE polarization vectors ordered consistently with
            ``self.k_vectors``.
        """
        kappa_unit = self._kappa_unit()
        eta = np.zeros_like(kappa_unit)
        eta[:, 1] = kappa_unit[:, 2]
        eta[:, 2] = -kappa_unit[:, 1]
        return eta

    def _eval_mode_function_TE(self, R):
        """
        Evaluate the TE mode profile from scaled positions.

        ``R`` is expected to have shape ``(n_samples, 3)`` and to be scaled as
        ``scale * (R_original - L / 2)`` for each axis.  Use
        :meth:`eval_mode_function` with ``scaled=False`` for physical positions.

            f_TE(k, R) = prefactor * sin(kx * x)
                * exp(1j * (ky * y + kz * z)) * eta,

        where eta = kappa_hat cross x_hat, with kappa = (0, ky, kz).
        """
        xp = self.xp
        R = self._check_R(R)
        prefactor = self._as_backend_array(self._mode_prefactor())
        phase = xp.exp(1j * (self._scaled_kxR(R, 1) + self._scaled_kxR(R, 2)))
        standing = xp.sin(self._scaled_kxR(R, 0))
        eta = self._as_backend_array(self._eta())
        scalar = (prefactor[:, None] * standing * phase)[:, :, None]
        return scalar * eta[:, None, :]

    def _eval_mode_function_TM(self, R):
        """
        Evaluate the TM mode profile from scaled positions.

        ``R`` is expected to have shape ``(n_samples, 3)`` and to be scaled as
        ``scale * (R_original - L / 2)`` for each axis.  Use
        :meth:`eval_mode_function` with ``scaled=False`` for physical positions.

            f_TM(k, R) = prefactor * exp(1j * (ky * y + kz * z))
                * [
                    cos(kx * x) * (kappa / k) * x_hat
                    - 1j * sin(kx * x) * (kx / k) * kappa_hat
                  ],

        where kappa_hat is the unit vector along (0, ky, kz).
        """
        xp = self.xp
        R = self._check_R(R)
        prefactor = self._as_backend_array(self._mode_prefactor())
        phase = xp.exp(1j * (self._scaled_kxR(R, 1) + self._scaled_kxR(R, 2)))
        standing_sin = xp.sin(self._scaled_kxR(R, 0))
        standing_cos = xp.cos(self._scaled_kxR(R, 0))

        kappa_unit = self._as_backend_array(self._kappa_unit())
        kx = self._as_backend_array(self.k_vectors[:, 0])
        normal = xp.zeros_like(self._as_backend_array(self.k_vectors))
        normal[:, 0] = 1.0

        kappa = self._as_backend_array(self.kappa)
        k = self._as_backend_array(self.k)
        k_is_zero = xp.isclose(k, 0.0)
        k_safe = xp.where(k_is_zero, 1.0, k)
        normal_scale = xp.where(k_is_zero, 0.0, kappa / k_safe)
        parallel_scale = xp.where(k_is_zero, 0.0, kx / k_safe)

        normal_term = (
            prefactor[:, None, None]
            * standing_cos[:, :, None]
            * phase[:, :, None]
            * normal_scale[:, None, None]
            * normal[:, None, :]
        )
        parallel_term = (
            -1j
            * prefactor[:, None, None]
            * standing_sin[:, :, None]
            * phase[:, :, None]
            * parallel_scale[:, None, None]
            * kappa_unit[:, None, :]
        )
        return normal_term + parallel_term

    def _kyz_mode_data(self, block):
        """
        Compute kyz
        """
        if block in self._kyz_mode_data_cache:
            return self._kyz_mode_data_cache[block]

        xp = self.xp
        static = self._backend_static_arrays()
        kx = (static["scaled_kx"] * self._kx_wavevector_scale)[:, None]
        kyz_scale = self._as_backend_array(self._kyz_wavevector_scale, dtype=self.real_dtype)
        kyz = static["scaled_kyz"] * kyz_scale[None, :]
        ky = kyz[:, 0][None, :]
        kz = kyz[:, 1][None, :]

        # in-plane wavevector magnitude
        kappa = xp.sqrt(ky**2 + kz**2)
        # total wavevector magnitude
        k0 = xp.sqrt(kx**2 + kappa**2)
        # flag for whether the in-plane wavevector is zero
        kappa_is_zero = xp.isclose(kappa, 0.0)

        kappa_safe = xp.where(kappa_is_zero, 1.0, kappa)
        kappa_unit_y = xp.where(kappa_is_zero, 0.0, ky / kappa_safe)
        kappa_unit_z = xp.where(kappa_is_zero, 1.0, kz / kappa_safe)

        k0_is_zero = xp.isclose(k0, 0.0)
        k0_safe = xp.where(k0_is_zero, 1.0, k0)

        mode_base = self._get_block_scale(k0, block) * static["mode_prefactor"]
        data = {
            "mode_base": mode_base,
            "kappa_unit_y": kappa_unit_y,
            "kappa_unit_z": kappa_unit_z,
            "kappa_over_k0": xp.where(k0_is_zero, 0.0, kappa / k0_safe),
            "kx_over_k0": xp.where(k0_is_zero, 0.0, kx / k0_safe),
        }
        self._kyz_mode_data_cache[block] = data
        return data

    def _coupling_sum(self, Rx, Ryz, U, vector, block, precomputed_data=None):
        """
        Compute the matrix-vector multiplication of the coupling block.

        Parameters:
        -----------
        Rx : np.ndarray
            Position along the x-dimension. This is assume to be a short array.
        Ryz : np.ndarray
            Position along the y and z-dimension. This is assume to be a very large array.
        U : np.ndarray
            Array of dipole moment
        vector : np.ndarray
            The vector for computing the matrix-vector multiplication.
        block : str
            Indicate the coupling block.
        precomputed_data : dict | None
            Precomputed data for the calculation along the x-dimension
        """
        xp = self.xp
        Ryz = self._as_ryz_matrix(Ryz)
        vector = self._as_backend_array(vector)
        if vector.ndim != 2 or vector.shape[0] != 2 * len(self.k):
            raise ValueError("vector must have shape (2 * len(self.k), nvecs)")

        precomputed_data = self._check_precomputed_sum_block(Rx, block, precomputed_data)
        Rx = precomputed_data["Rx"]
        n_Rx = Rx.shape[0]
        n_Ryz = Ryz.shape[0]
        n_kx = len(self._scaled_kx)
        n_kyz = len(self._scaled_kyz)
        nvecs = vector.shape[1]
        
        # ensure that the dipole array U has the shape (n_Rx, nRyz, 3)
        U = self._as_backend_array(
            self._as_rx_ryz_vector_data(U, n_Rx, n_Ryz, 3, "U")
        )

        # separate the vector 
        vec_te = vector[:len(self.k), :].reshape(n_kx, n_kyz, nvecs)
        vec_tm = vector[len(self.k):, :].reshape(n_kx, n_kyz, nvecs)

        mode_data = self._kyz_mode_data(block)
        mode_base = mode_data["mode_base"]
        kappa_unit_y = mode_data["kappa_unit_y"]
        kappa_unit_z = mode_data["kappa_unit_z"]
        kappa_over_k0 = mode_data["kappa_over_k0"]
        kx_over_k0 = mode_data["kx_over_k0"]
        sin_x = precomputed_data["sin_x"]
        cos_x = precomputed_data["cos_x"]

        result = xp.empty((n_Rx, n_Ryz, nvecs), dtype=xp.result_type(vector, mode_base, 1j))
        for r in range(n_Rx):
            sin_r = sin_x[r, :, None]
            cos_r = cos_x[r, :, None]
            coeffs = xp.stack(
                [
                    xp.einsum("ij,ijv->jv", mode_base * sin_r * kappa_unit_z, vec_te),
                    xp.einsum("ij,ijv->jv", -mode_base * sin_r * kappa_unit_y, vec_te),
                    xp.einsum("ij,ijv->jv", mode_base * cos_r * kappa_over_k0, vec_tm),
                    xp.einsum(
                        "ij,ijv->jv",
                        -1j * mode_base * sin_r * kx_over_k0 * kappa_unit_y,
                        vec_tm,
                    ),
                    xp.einsum(
                        "ij,ijv->jv",
                        -1j * mode_base * sin_r * kx_over_k0 * kappa_unit_z,
                        vec_tm,
                    ),
                ],
                axis=0,
            )
            coeffs = self._as_backend_contiguous(
                coeffs.transpose(0, 2, 1).reshape(5 * nvecs, n_kyz)
            )
            mode_sums = self._sum_over_modes_kyz_batch(
                coeffs,
                Ryz,
            ).reshape(5, nvecs, n_Ryz).transpose(0, 2, 1)

            result[r] = (
                U[r, :, 1, None] * mode_sums[0]
                + U[r, :, 2, None] * mode_sums[1]
                + U[r, :, 0, None] * mode_sums[2]
                + U[r, :, 1, None] * mode_sums[3]
                + U[r, :, 2, None] * mode_sums[4]
            )

        return result.reshape(n_Rx * n_Ryz, nvecs), precomputed_data

    def _coupling_sum_transpose(self, Rx, Ryz, U, vector, block, precomputed_data=None):
        xp = self.xp
        Ryz = self._as_ryz_matrix(Ryz)
        precomputed_data = self._check_precomputed_sum_block(Rx, block, precomputed_data)
        Rx = precomputed_data["Rx"]
        n_Rx = Rx.shape[0]
        n_Ryz = Ryz.shape[0]
        n_kx = len(self._scaled_kx)
        n_kyz = len(self._scaled_kyz)

        U = self._as_backend_array(
            self._as_rx_ryz_vector_data(U, n_Rx, n_Ryz, 3, "U")
        )
        vector = self._as_backend_array(vector)
        if vector.ndim == 2:
            nvecs = vector.shape[1]
        elif vector.ndim == 3:
            nvecs = vector.shape[2]
        else:
            raise ValueError("vector must be a 2D or 3D array")
        vector = self._as_backend_array(
            self._as_rx_ryz_vector_data(vector, n_Rx, n_Ryz, nvecs, "vector")
        )

        mode_data = self._kyz_mode_data(block)
        mode_base = mode_data["mode_base"]
        kappa_unit_y = mode_data["kappa_unit_y"]
        kappa_unit_z = mode_data["kappa_unit_z"]
        kappa_over_k0 = mode_data["kappa_over_k0"]
        kx_over_k0 = mode_data["kx_over_k0"]
        sin_x = precomputed_data["sin_x"]
        cos_x = precomputed_data["cos_x"]

        result_te = xp.zeros((n_kx, n_kyz, nvecs), dtype=xp.result_type(vector, mode_base, 1j))
        result_tm = xp.zeros_like(result_te)

        for r in range(n_Rx):
            atom_values = xp.stack(
                [
                    vector[r] * U[r, :, 0, None],
                    vector[r] * U[r, :, 1, None],
                    vector[r] * U[r, :, 2, None],
                ],
                axis=0,
            )
            atom_values = self._as_backend_contiguous(
                atom_values.transpose(0, 2, 1).reshape(3 * nvecs, n_Ryz)
            )
            atom_sums = self._sum_over_atoms_kyz_batch(
                atom_values,
                Ryz,
            ).reshape(3, nvecs, n_kyz).transpose(0, 2, 1)

            sum_u0, sum_u1, sum_u2 = atom_sums
            sin_r = sin_x[r, :, None]
            cos_r = cos_x[r, :, None]
            result_te += (
                mode_base[:, :, None] * sin_r[:, :, None] * kappa_unit_z[:, :, None]
                * sum_u1[None, :, :]
                - mode_base[:, :, None] * sin_r[:, :, None] * kappa_unit_y[:, :, None]
                * sum_u2[None, :, :]
            )
            result_tm += (
                mode_base[:, :, None] * cos_r[:, :, None] * kappa_over_k0[:, :, None]
                * sum_u0[None, :, :]
                - 1j
                * mode_base[:, :, None]
                * sin_r[:, :, None]
                * kx_over_k0[:, :, None]
                * kappa_unit_y[:, :, None]
                * sum_u1[None, :, :]
                - 1j
                * mode_base[:, :, None]
                * sin_r[:, :, None]
                * kx_over_k0[:, :, None]
                * kappa_unit_z[:, :, None]
                * sum_u2[None, :, :]
            )

        result = xp.vstack([
            result_te.reshape(len(self.k), nvecs),
            result_tm.reshape(len(self.k), nvecs),
        ])
        return result, precomputed_data


class WaveGuide(BaseField):
    """Rectangular waveguide using dense x and 2D NUFFT yz contractions."""

    def __init__(
        self,
        Lx,
        Ly,
        Lz,
        kx,
        kyz,
        ignore_V=True,
        nufft_eps=1e-9,
        nufft_nthreads=None,
        backend="numpy",
        dtype=np.complex128,
    ):
        super().__init__(
            Lx=Lx,
            Ly=Ly,
            Lz=Lz,
            kx=kx,
            kyz=kyz,
            ignore_V=ignore_V,
            nufft_eps=nufft_eps,
            nufft_nthreads=nufft_nthreads,
            backend=backend,
            dtype=dtype,
        )
        if np.any(np.isclose(self.kc, 0.0)):
            raise ValueError("TM0 mode is not allowed in WaveGuide")

        normalization = np.where(np.isclose(self.k_vectors[:, 0], 0.0), 1.0, 2.0)
        normalization *= np.where(np.isclose(self.k_vectors[:, 1], 0.0), 1.0, 2.0)
        self._mode_prefactor_values = np.asarray(
            np.sqrt(normalization / self.V), dtype=self.real_dtype
        )
        self._waveguide_mode_data_cache = {}

    def _mode_prefactor(self):
        return self._mode_prefactor_values

    def _eval_mode_function_TE(self, R):
        R = self._check_R(R)
        prefactor = self._mode_prefactor()
        x = self._scaled_kxR(R, 0)
        y = self._scaled_kxR(R, 1)
        phase_z = np.exp(1j * self._scaled_kxR(R, 2))
        kx = self.k_vectors[:, 0]
        ky = self.k_vectors[:, 1]
        fx = -(prefactor * ky / self.kc)[:, None] * np.cos(x) * np.sin(y) * phase_z
        fy = (prefactor * kx / self.kc)[:, None] * np.sin(x) * np.cos(y) * phase_z
        return np.stack([fx, fy, np.zeros_like(fx)], axis=2)

    def _eval_mode_function_TM(self, R):
        R = self._check_R(R)
        prefactor = 2 / self.V
        x = self._scaled_kxR(R, 0)
        y = self._scaled_kxR(R, 1)
        phase_z = np.exp(1j * self._scaled_kxR(R, 2))
        kx = self.k_vectors[:, 0]
        ky = self.k_vectors[:, 1]
        kz = self.k_vectors[:, 2]
        transverse = (1j * prefactor * kz / (self.kc * self.k))[:, None]
        longitudinal = (prefactor * self.kc / self.k)[:, None]
        fx = transverse * kx[:, None] * np.cos(x) * np.sin(y) * phase_z
        fy = transverse * ky[:, None] * np.sin(x) * np.cos(y) * phase_z
        fz = longitudinal * np.sin(x) * np.sin(y) * phase_z
        return np.stack([fx, fy, fz], axis=2)

    def _waveguide_mode_data(self, block):
        if block in self._waveguide_mode_data_cache:
            return self._waveguide_mode_data_cache[block]

        xp = self.xp
        static = self._backend_static_arrays()
        kx = (static["scaled_kx"] * self._kx_wavevector_scale)[:, None]
        scale = self._as_backend_array(self._kyz_wavevector_scale, dtype=self.real_dtype)
        kyz = static["scaled_kyz"] * scale[None, :]
        ky = kyz[:, 0][None, :]
        kz = kyz[:, 1][None, :]
        kc = xp.sqrt(kx**2 + ky**2)
        k0 = xp.sqrt(kc**2 + kz**2)
        kc_safe = xp.where(xp.isclose(kc, 0.0), 1.0, kc)
        k0_safe = xp.where(xp.isclose(k0, 0.0), 1.0, k0)
        block_scale = self._get_block_scale(k0, block)
        prefactor_te = static["mode_prefactor"]
        prefactor_tm = 2 / self.V
        data = {
            "te_x": -block_scale * prefactor_te * ky / kc_safe,
            "te_y": block_scale * prefactor_te * kx / kc_safe,
            "tm_x": 1j * block_scale * prefactor_tm * kz * kx / (k0_safe * kc_safe),
            "tm_y": 1j * block_scale * prefactor_tm * kz * ky / (k0_safe * kc_safe),
            "tm_z": block_scale * prefactor_tm * kc / k0_safe,
        }
        self._waveguide_mode_data_cache[block] = data
        return data

    def _coupling_sum(self, Rx, Ryz, U, vector, block, precomputed_data=None):
        xp = self.xp
        Ryz = self._as_ryz_matrix(Ryz)
        vector = self._as_backend_array(vector)
        if vector.ndim != 2 or vector.shape[0] != 2 * len(self.k):
            raise ValueError("vector must have shape (2 * len(self.k), nvecs)")
        precomputed_data = self._check_precomputed_sum_block(Rx, block, precomputed_data)
        Rx = precomputed_data["Rx"]
        n_rx, n_ryz = len(Rx), len(Ryz)
        n_kx, n_kyz = len(self._scaled_kx), len(self._scaled_kyz)
        nvecs = vector.shape[1]
        U = self._as_backend_array(
            self._as_rx_ryz_vector_data(U, n_rx, n_ryz, 3, "U")
        )
        vec_te = vector[:len(self.k)].reshape(n_kx, n_kyz, nvecs)
        vec_tm = vector[len(self.k):].reshape(n_kx, n_kyz, nvecs)
        data = self._waveguide_mode_data(block)
        parity = np.repeat(["sin", "cos", "sin", "cos", "sin"], nvecs)
        result = xp.empty((n_rx, n_ryz, nvecs), dtype=xp.result_type(vector, 1j))

        for r in range(n_rx):
            sin_r = precomputed_data["sin_x"][r, :, None]
            cos_r = precomputed_data["cos_x"][r, :, None]
            coefficients = xp.stack(
                [
                    xp.einsum("ij,ijv->jv", data["te_x"] * cos_r, vec_te),
                    xp.einsum("ij,ijv->jv", data["te_y"] * sin_r, vec_te),
                    xp.einsum("ij,ijv->jv", data["tm_x"] * cos_r, vec_tm),
                    xp.einsum("ij,ijv->jv", data["tm_y"] * sin_r, vec_tm),
                    xp.einsum("ij,ijv->jv", data["tm_z"] * sin_r, vec_tm),
                ],
                axis=0,
            )
            coefficients = self._as_backend_contiguous(
                coefficients.transpose(0, 2, 1).reshape(5 * nvecs, n_kyz)
            )
            sums = self._sum_over_modes_kyz_trig_batch(
                coefficients, Ryz, parity
            ).reshape(5, nvecs, n_ryz).transpose(0, 2, 1)
            result[r] = (
                U[r, :, 0, None] * (sums[0] + sums[2])
                + U[r, :, 1, None] * (sums[1] + sums[3])
                + U[r, :, 2, None] * sums[4]
            )
        return result.reshape(n_rx * n_ryz, nvecs), precomputed_data

    def _coupling_sum_transpose(
        self, Rx, Ryz, U, vector, block, precomputed_data=None
    ):
        xp = self.xp
        Ryz = self._as_ryz_matrix(Ryz)
        precomputed_data = self._check_precomputed_sum_block(Rx, block, precomputed_data)
        Rx = precomputed_data["Rx"]
        n_rx, n_ryz = len(Rx), len(Ryz)
        n_kx, n_kyz = len(self._scaled_kx), len(self._scaled_kyz)
        U = self._as_backend_array(
            self._as_rx_ryz_vector_data(U, n_rx, n_ryz, 3, "U")
        )
        vector = self._as_backend_array(vector)
        if vector.ndim == 2:
            nvecs = vector.shape[1]
        elif vector.ndim == 3:
            nvecs = vector.shape[2]
        else:
            raise ValueError("vector must be a 2D or 3D array")
        vector = self._as_backend_array(
            self._as_rx_ryz_vector_data(vector, n_rx, n_ryz, nvecs, "vector")
        )
        data = self._waveguide_mode_data(block)
        result_te = xp.zeros((n_kx, n_kyz, nvecs), dtype=xp.result_type(vector, 1j))
        result_tm = xp.zeros_like(result_te)
        parity = np.repeat(["sin", "cos", "sin"], nvecs)

        for r in range(n_rx):
            atom_values = xp.stack(
                [
                    vector[r] * U[r, :, 0, None],
                    vector[r] * U[r, :, 1, None],
                    vector[r] * U[r, :, 2, None],
                ],
                axis=0,
            )
            atom_values = self._as_backend_contiguous(
                atom_values.transpose(0, 2, 1).reshape(3 * nvecs, n_ryz)
            )
            atom_sums = self._sum_over_atoms_kyz_trig_batch(
                atom_values, Ryz, parity
            ).reshape(3, nvecs, n_kyz).transpose(0, 2, 1)
            sum_ux_sin, sum_uy_cos, sum_uz_sin = atom_sums
            sin_r = precomputed_data["sin_x"][r, :, None]
            cos_r = precomputed_data["cos_x"][r, :, None]
            result_te += (
                data["te_x"][:, :, None] * cos_r[:, :, None] * sum_ux_sin[None]
                + data["te_y"][:, :, None] * sin_r[:, :, None] * sum_uy_cos[None]
            )
            result_tm += (
                data["tm_x"][:, :, None] * cos_r[:, :, None] * sum_ux_sin[None]
                + data["tm_y"][:, :, None] * sin_r[:, :, None] * sum_uy_cos[None]
                + data["tm_z"][:, :, None] * sin_r[:, :, None] * sum_uz_sin[None]
            )
        result = xp.vstack(
            [
                result_te.reshape(len(self.k), nvecs),
                result_tm.reshape(len(self.k), nvecs),
            ]
        )
        return result, precomputed_data
