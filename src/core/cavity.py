import numpy as np

from core import constant as CONST
from core.electromagnetic import (
    BaseField,
    ElectromagneticFieldHessian,
    ElectromagneticFieldHessianGPU,
    cp,
    cufinufft,
    finufft,
    generate_hessian_matrix,
)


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
    ):
        self.nufft_eps = nufft_eps
        self.nufft_nthreads = self._resolve_nthreads(nufft_nthreads)
        self.backend = self._normalize_backend(backend)
        self.xp = np if self.backend == "numpy" else cp
        if self.backend == "numpy" and self.nufft_nthreads is None:
            self.nufft_nthreads = 1

        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.V = 1 if ignore_V else Lx * Ly * Lz

        kx = np.asarray(kx, dtype=np.float64)
        kyz = np.asarray(kyz, dtype=np.float64)
        if kx.ndim != 1:
            raise ValueError("kx must be one-dimensional")
        if kyz.ndim != 2 or kyz.shape[1] != 2:
            raise ValueError("kyz must have shape (n_modes, 2)")

        self._kx_wavevector_scale = self._wavevector_scale(self.Lx)
        self._kyz_wavevector_scale = np.array(
            [self._wavevector_scale(self.Ly), self._wavevector_scale(self.Lz)],
            dtype=np.float64,
        )
        self._scaled_kx = self._scale_kx(kx)
        self._scaled_kyz = self._scale_kyz(kyz)

        k_vectors = self._assemble_kvectors(kx, kyz)
        self.k = np.sqrt(np.einsum("ki,ki->k", k_vectors, k_vectors))
        self.kc = np.sqrt(k_vectors[:, 0] ** 2 + k_vectors[:, 1] ** 2)
        self.kappa = np.sqrt(k_vectors[:, 1] ** 2 + k_vectors[:, 2] ** 2)
        self.omega = self.k * CONST.c
        self.N_photon = 2 * len(self.k)

        self._mode_prefactor_values = np.full(len(self.k), np.sqrt(1 / self.V), dtype=float)
        self._backend_static_cache = None
        self._nufft_geometry_cache = {}
        self._nufft_plan_cache = {}
        self._kyz_mode_data_cache = {}

    @staticmethod
    def _wavevector_scale(length):
        return 2.0 * np.pi / (length * (1.0 + 1e-12))

    def _scale_kx(self, kx):
        return np.asarray(kx, dtype=np.float64) / self._kx_wavevector_scale

    def _scale_kyz(self, kyz):
        return np.asarray(kyz, dtype=np.float64) / self._kyz_wavevector_scale[None, :]

    def scaled_to_original_wavevectors(self, scaled_kx=None, scaled_kyz=None):
        """
        Convert scaled cavity wavevectors back to physical wavevectors.
        """
        if scaled_kx is None:
            scaled_kx = self._scaled_kx
        if scaled_kyz is None:
            scaled_kyz = self._scaled_kyz
        kx = np.asarray(scaled_kx, dtype=np.float64) * self._kx_wavevector_scale
        kyz = np.asarray(scaled_kyz, dtype=np.float64) * self._kyz_wavevector_scale[None, :]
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
        scale = np.array(
            [
                self._kx_wavevector_scale,
                self._kyz_wavevector_scale[0],
                self._kyz_wavevector_scale[1],
            ]
        )
        ref = 0.5 * np.array([self.Lx, self.Ly, self.Lz])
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
        scaled_k_vectors = self.scaled_k_vectors
        offset = self._scaled_position_offset()
        if index is None:
            return np.einsum("ki,mi->km", scaled_k_vectors, R) + np.einsum(
                "ki,i->k",
                scaled_k_vectors,
                offset,
            )[:, None]
        if not isinstance(index, int) or index < 0 or index >= 3:
            raise ValueError("index must be an integer in [0, 2]")
        return (
            np.einsum("k,m->km", scaled_k_vectors[:, index], R[:, index])
            + scaled_k_vectors[:, index, None] * offset[index]
        )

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
        R = self._check_R(R)
        prefactor = self._mode_prefactor()
        phase = np.exp(1j * (self._scaled_kxR(R, 1) + self._scaled_kxR(R, 2)))
        standing = np.sin(self._scaled_kxR(R, 0))
        eta = self._eta()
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
        R = self._check_R(R)
        prefactor = self._mode_prefactor()
        phase = np.exp(1j * (self._scaled_kxR(R, 1) + self._scaled_kxR(R, 2)))
        standing_sin = np.sin(self._scaled_kxR(R, 0))
        standing_cos = np.cos(self._scaled_kxR(R, 0))

        kappa_unit = self._kappa_unit()
        kx = self.k_vectors[:, 0]
        normal = np.zeros_like(self.k_vectors)
        normal[:, 0] = 1.0

        normal_scale = np.divide(
            self.kappa,
            self.k,
            out=np.zeros_like(self.kappa),
            where=~np.isclose(self.k, 0.0),
        )
        parallel_scale = np.divide(
            kx,
            self.k,
            out=np.zeros_like(kx),
            where=~np.isclose(self.k, 0.0),
        )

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

    def get_hessian(self, form, dtype=np.complex64, backend=None):
        """
        Generate Hessian matrix/operator of the bare cavity field.
        """
        backend = self.backend if backend is None else self._normalize_backend(backend)
        frequencies = np.tile(self.omega, 2)
        if form == "matrix":
            return generate_hessian_matrix(frequencies=frequencies, dtype=dtype)
        if form == "operator":
            if backend == "cupy":
                return ElectromagneticFieldHessianGPU(frequencies=frequencies, dtype=dtype)
            return ElectromagneticFieldHessian(frequencies=frequencies, dtype=dtype)
        raise ValueError(f"Unsupported Hessian form: {form}")

    def _nufft2d(self):
        """
        Return the one-shot NUFFT callable for legacy callers.
        """
        if self._is_gpu_backend():
            if cufinufft is None:
                raise ImportError("cufinufft is required for cavity backend='cupy'")
            return cufinufft.nufft2d3
        if finufft is None:
            raise ImportError("finufft is required for cavity NUFFT sums: pip install finufft")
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
            "dtype": "complex128",
        }
        if not self._is_gpu_backend() and self.nufft_nthreads is not None:
            options["nthreads"] = self.nufft_nthreads
        return options

    def _new_nufft_plan(self, nvecs):
        if self._is_gpu_backend():
            if cufinufft is None:
                raise ImportError("cufinufft is required for cavity backend='cupy'")
            try:
                return cufinufft.Plan(3, 2, **self._nufft_plan_options(nvecs))
            except RuntimeError as exc:
                raise RuntimeError(
                    "cufinufft failed to create a 2D type-3 reusable plan "
                    f"with n_trans={int(nvecs)}, eps={self.nufft_eps}, "
                    "dtype='complex128'"
                ) from exc
        if finufft is None:
            raise ImportError("finufft is required for cavity NUFFT sums: pip install finufft")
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
        """
        Return cavity arrays copied to the active backend.
        """
        if self._backend_static_cache is None:
            n_kx = len(self._scaled_kx)
            n_kyz = len(self._scaled_kyz)
            scaled_kx = self._as_backend_array(self._scaled_kx)
            scaled_kyz = self._as_backend_array(self._scaled_kyz)
            self._backend_static_cache = {
                "scaled_kx": scaled_kx,
                "scaled_kyz": scaled_kyz,
                "mode_prefactor": self._as_backend_array(
                    self._mode_prefactor().reshape(n_kx, n_kyz)
                ),
            }
        return self._backend_static_cache

    def _nufft_geometry(self, Ryz):
        Ryz = self._as_ryz_matrix(Ryz)
        cache_key = (
            self.backend,
            id(Ryz),
            tuple(Ryz.shape),
            str(Ryz.dtype),
        )
        if cache_key in self._nufft_geometry_cache:
            return self._nufft_geometry_cache[cache_key]

        Ryz_backend = self._as_backend_array(Ryz, dtype=np.float64)
        source_y = self._as_backend_contiguous(Ryz_backend[:, 0], dtype=np.float64)
        source_z = self._as_backend_contiguous(Ryz_backend[:, 1], dtype=np.float64)

        static = self._backend_static_arrays()
        scaled_kyz = static["scaled_kyz"]
        scaled_ky = self._as_backend_contiguous(scaled_kyz[:, 0], dtype=np.float64)
        scaled_kz = self._as_backend_contiguous(scaled_kyz[:, 1], dtype=np.float64)
        kyz_scale = self._as_backend_array(self._kyz_wavevector_scale, dtype=np.float64)
        phase_offset = 0.5 * self._as_backend_array(
            np.array([self.Ly, self.Lz], dtype=np.float64)
        ) * kyz_scale
        phase = self.xp.exp(
            1j * (
                scaled_kyz[:, 0] * phase_offset[0]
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
        if cp is not None and isinstance(Rx, cp.ndarray):
            Rx = cp.asnumpy(Rx)
        Rx = np.asarray(Rx, dtype=np.float64)
        if Rx.ndim == 0:
            Rx = Rx[None]
        if Rx.ndim != 1:
            raise ValueError("Rx must be one-dimensional")
        return Rx

    def _as_ryz_matrix(self, Ryz):
        if cp is not None and isinstance(Ryz, cp.ndarray):
            if Ryz.ndim == 1:
                if len(Ryz) != 2:
                    raise ValueError("Ryz must have shape (2,) or (n_yz, 2)")
                return Ryz[None, :]
            if Ryz.ndim == 2 and Ryz.shape[1] == 2:
                return Ryz
            raise ValueError("Ryz must have shape (2,) or (n_yz, 2)")

        Ryz = np.asarray(Ryz, dtype=np.float64)
        if Ryz.ndim == 1:
            if len(Ryz) != 2:
                raise ValueError("Ryz must have shape (2,) or (n_yz, 2)")
            return Ryz[None, :]
        if Ryz.ndim == 2 and Ryz.shape[1] == 2:
            return Ryz
        raise ValueError("Ryz must have shape (2,) or (n_yz, 2)")

    @staticmethod
    def _as_rx_ryz_vector_data(values, n_rx, n_ryz, component_dim, name):
        """
        Convert values data to be a 3D array.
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
        """
        Compute the NUFFT sum over modes.
        
        Parameters:
        -----------
        coefficients : np.ndarray
            c in the formula
        Ryz : np.ndarray
            y and z target coordinates with shape (n_yz, 2).
        """
        coefficients = self._as_backend_array(coefficients)
        geometry = self._nufft_geometry(Ryz)

        if coefficients.ndim != 2 or coefficients.shape[1] != len(self._scaled_kyz):
            raise ValueError("coefficients must have shape (n_terms, len(self.kyz))")

        coefficients = self._as_backend_contiguous(
            coefficients * geometry["mode_phase"][None, :],
            dtype=np.complex128,
        )
        result = self._execute_nufft_plan("sum_over_modes", geometry, coefficients)
        return result

    def _sum_over_atoms_kyz_batch(self, values, Ryz):
        values = self._as_backend_array(values)
        geometry = self._nufft_geometry(Ryz)

        if values.ndim != 2 or values.shape[1] != geometry["n_samples"]:
            raise ValueError("values must have shape (n_terms, len(Ryz))")

        values = self._as_backend_contiguous(values, dtype=np.complex128)

        result = self._execute_nufft_plan("sum_over_atoms", geometry, values)
        return geometry["atom_phase"][None, :] * result

    def _kyz_mode_data(self, block):
        """
        Compute kyz
        """
        if block in self._kyz_mode_data_cache:
            return self._kyz_mode_data_cache[block]

        xp = self.xp
        static = self._backend_static_arrays()
        kx = (static["scaled_kx"] * self._kx_wavevector_scale)[:, None]
        kyz_scale = self._as_backend_array(self._kyz_wavevector_scale, dtype=np.float64)
        kyz = static["scaled_kyz"] * kyz_scale[None, :]
        ky = kyz[:, 0][None, :]
        kz = kyz[:, 1][None, :]

        kappa = xp.sqrt(ky**2 + kz**2)
        k0 = xp.sqrt(kx**2 + kappa**2)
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

    def _coupling_sum_precompute(self, Rx, block):
        """
        Precompute the sin(Rx * kx) and cos(Rx * kx) block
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
