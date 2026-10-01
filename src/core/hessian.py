import inspect

import numpy as np

from scipy.sparse.linalg import LinearOperator, aslinearoperator

from core import constant as CONST
from core.precision import resolve_precision

try:
    import tqdm
except ImportError:  # pragma: no cover - tqdm is optional
    class _TqdmFallback:
        @staticmethod
        def tqdm(iterable, *args, **kwargs):
            return iterable

    tqdm = _TqdmFallback()

try:
    import cupy as cp
    from cupyx.scipy.sparse.linalg import LinearOperator as CuPyLinearOperator
except ImportError:  # pragma: no cover - cupy is optional
    cp = None
    CuPyLinearOperator = None

def _as_real_matrix(matrix, name, dtype):
    # convert matrix to real matrix
    matrix = np.asarray(matrix)
    if np.iscomplexobj(matrix):
        if not np.allclose(matrix.imag, 0.0):
            raise ValueError(f"{name} Hessian matrix must be real-valued")
        matrix = matrix.real
    return np.asarray(matrix, dtype=resolve_precision(dtype).real_dtype)


def _as_hessian_matrix(system, name, dtype):
    if hasattr(system, "get_hessian"):
        try:
            return _as_real_matrix(system.get_hessian(form="matrix", dtype=dtype), name, dtype)
        except TypeError:
            return _as_real_matrix(system.get_hessian(form="matrix"), name, dtype)

    if name == "field":
        frequencies = _field_frequencies(system)
        diagonal = np.hstack([frequencies**2, np.ones_like(frequencies)])
        return np.diag(diagonal).astype(dtype, copy=False)

    raise AttributeError(f"{name} must provide get_hessian(form='matrix')")


def _is_linear_operator(operator):
    return isinstance(operator, LinearOperator) or (
        CuPyLinearOperator is not None and isinstance(operator, CuPyLinearOperator)
    )


def _as_hessian_operator(system, name, dtype, backend="numpy"):
    if hasattr(system, "get_hessian"):
        try:
            operator = system.get_hessian(form="operator", dtype=dtype, backend=backend)
        except TypeError:
            try:
                operator = system.get_hessian(form="operator", dtype=dtype)
            except TypeError:
                operator = system.get_hessian(form="operator")
        if backend == "cupy":
            if CuPyLinearOperator is not None and isinstance(operator, CuPyLinearOperator):
                return operator
            raise TypeError(f"{name} Hessian operator does not support backend='cupy'")
        return operator if _is_linear_operator(operator) else aslinearoperator(operator)

    if backend == "cupy":
        raise AttributeError(f"{name} must provide get_hessian(form='operator', backend='cupy')")

    return aslinearoperator(_as_hessian_matrix(system, name, dtype))


def _field_frequencies(field):
    if hasattr(field, "omega"):
        return np.tile(np.asarray(field.omega, dtype=np.float64), 2)
    if hasattr(field, "k"):
        return np.tile(np.asarray(field.k, dtype=np.float64) * CONST.c, 2)
    raise AttributeError("field must provide either omega or k")


def _n_photon(field):
    if hasattr(field, "N_photon"):
        return int(field.N_photon)
    return len(_field_frequencies(field))


def _validate_coupling_strength(phonon, coupling_strength, dtype=np.complex128):
    """Validate microscopic coupling strength ``g`` in atomic units."""
    if coupling_strength is None:
        raise ValueError("coupling_strength is required")
    coupling = np.asarray(
        coupling_strength, dtype=resolve_precision(dtype).real_dtype
    )
    if coupling.ndim == 0:
        return float(coupling)
    if coupling.shape != (len(phonon),):
        raise ValueError(
            "coupling_strength must be scalar or have shape "
            f"({len(phonon)},), got {coupling.shape}"
        )
    return coupling


def _physical_atom_data(phonon):
    R = np.asarray(phonon.atom_positions())
    u = np.asarray(phonon.u)
    N = len(phonon)

    if R.shape[0] == N and u.shape[0] == N:
        return R, u

    raise ValueError(
        "phonon atom_positions() and u must contain N physical atoms"
    )


def _scaled_atom_data(phonon):
    if not hasattr(phonon, "scaled_atom_positions"):
        return _physical_atom_data(phonon)

    R = np.asarray(phonon.scaled_atom_positions())
    u = np.asarray(phonon.u)
    N = len(phonon)

    if R.shape[0] == N and u.shape[0] == N:
        return R, u

    raise ValueError(
        "phonon scaled_atom_positions() and u must contain N scaled atoms"
    )


def _coupling_atom_grid_data(phonon):
    R, u = _physical_atom_data(phonon)

    if hasattr(phonon, "N_bundle") and hasattr(phonon, "N_chain"):
        n_bundle = int(phonon.N_bundle)
        n_chain = int(phonon.N_chain)
        if R.shape[0] != n_bundle * n_chain or u.shape[0] != n_bundle * n_chain:
            raise ValueError(
                "bundle atom_positions() and u must have shape "
                "(N_bundle * N_chain, ...)"
            )

        R_grid = R.reshape(n_bundle, n_chain, 3)
        U_grid = u.reshape(n_bundle, n_chain, 3)
        Rxy = R_grid[:, 0, :2]
        Rz = R_grid[0, :, 2]

        if not np.allclose(R_grid[:, :, :2], Rxy[:, None, :]):
            raise ValueError("bundle chains must have fixed xy coordinates")
        if not np.allclose(R_grid[:, :, 2], Rz[None, :]):
            raise ValueError("bundle chains must share the same z grid")

        return (
            np.asarray(Rxy, dtype=np.float64),
            np.asarray(Rz, dtype=np.float64),
            U_grid,
        )

    return (
        np.asarray(R[0, :2], dtype=np.float64),
        np.asarray(R[:, 2], dtype=np.float64),
        np.asarray(u),
    )


def _ordered_unique_coordinates(values):
    unique = []
    for value in np.asarray(values, dtype=np.float64):
        if not any(np.isclose(value, stored) for stored in unique):
            unique.append(float(value))
    return np.asarray(unique, dtype=np.float64)


def _coupling_atom_rx_ryz_data(phonon):
    R, u = _scaled_atom_data(phonon)

    Rx = _ordered_unique_coordinates(R[:, 0])
    if len(Rx) < 1:
        raise ValueError("phonon scaled atom positions must contain at least one x coordinate")

    Ryz_groups = []
    U_groups = []
    for x in Rx:
        mask = np.isclose(R[:, 0], x)
        Ryz_groups.append(np.asarray(R[mask, 1:3], dtype=np.float64))
        U_groups.append(np.asarray(u[mask]))

    Ryz = Ryz_groups[0]
    for group in Ryz_groups[1:]:
        if group.shape != Ryz.shape or not np.allclose(group, Ryz):
            raise ValueError(
                "Rx/Ryz coupling requires all x slices to share the same Ryz grid"
            )

    if len(Rx) == 1:
        return Rx, Ryz, U_groups[0]

    return Rx, Ryz, np.stack(U_groups, axis=0)

def _matter_position_dipole_data(matter):
    # get the atoms/molecules' postions and dipole orientation
    if hasattr(matter, "scaled_atom_positions"):
        # NUFFT-scaled position
        R = np.asarray(matter.scaled_atom_positions())
        u = np.asarray(matter.u)
        return R, u, True
    # get physical, non-scaled position
    R, u = _physical_atom_data(matter)
    return R, u, False


def _eval_mode_function(field, R, matter=None, scaled=False):
    if scaled:
        try:
            return field.eval_mode_function(R, scaled=True)
        except TypeError:
            if matter is None:
                raise
            R = np.asarray(matter.atom_positions())
            return field.eval_mode_function(R)
    return field.eval_mode_function(R)


def get_qf(matter, field):
    R, u, eval_scaled = _matter_position_dipole_data(matter)

    fTE, fTM = _eval_mode_function(field, R, matter=matter, scaled=eval_scaled)

    # evaluate the dot product between the mode profile (TE, TM) and the 
    # dipole orientation
    q_fTE = np.einsum('kni,ni->kn', fTE, u)
    q_fTM = np.einsum('kni,ni->kn', fTM, u)
    q_f = np.vstack([q_fTE, q_fTM])
    return q_f


def get_self_dse_diagonal(q_f, coupling_strength):
    """
    Return the self-dipole, mode-summed DSE diagonal, given by:
        DSE(i) = g_i**2 SUM_k |u_i . f_k(R_i)|**2
    For index i of the dipole
    """
    return (coupling_strength ** 2) * np.sum(np.abs(q_f) ** 2, axis=0)


def get_self_dse_diagonal_from_system(
    matter,
    field,
    coupling_strength,
    max_mode_atom_elements=10_000_000,
):
    """
    Compute the self-only DSE diagonal without materializing the full
    ``(N_photon, N_matter)`` mode-projection matrix.
    """
    R, u, eval_scaled = _matter_position_dipole_data(matter)
    N_matter = len(matter)
    if R.shape[0] != N_matter or u.shape[0] != N_matter:
        raise ValueError("matter positions and dipoles must match len(matter)")

    max_mode_atom_elements = int(max_mode_atom_elements)
    if max_mode_atom_elements < 1:
        raise ValueError("max_mode_atom_elements must be positive")

    if hasattr(field, "k"):
        n_base_modes = len(field.k)
    else:
        n_base_modes = _n_photon(field) // 2
    chunk_size = max(1, int(max_mode_atom_elements) // max(1, n_base_modes))

    if getattr(field, "backend", "numpy") == "cupy" and _can_compute_dse_on_gpu(field):
        return _get_self_dse_diagonal_from_system_gpu(
            R,
            u,
            field,
            coupling_strength,
            chunk_size,
        )

    real_dtype = getattr(field, "real_dtype", np.dtype(np.float64))
    dse = np.empty(N_matter, dtype=real_dtype)

    chunks = range(0, N_matter, chunk_size)
    for start in tqdm.tqdm(
        chunks,
        desc=f"DSE chunks ({getattr(field, 'backend', 'numpy')})",
        unit="chunk",
    ):
        stop = min(start + chunk_size, N_matter)
        R_chunk = R[start:stop]
        if eval_scaled:
            try:
                fTE, fTM = field.eval_mode_function(R_chunk, scaled=True)
            except TypeError:
                R_chunk = np.asarray(matter.atom_positions())[start:stop]
                fTE, fTM = field.eval_mode_function(R_chunk)
        else:
            fTE, fTM = field.eval_mode_function(R_chunk)

        u_chunk = u[start:stop]
        q_fTE = np.einsum("kni,ni->kn", fTE, u_chunk)
        q_fTM = np.einsum("kni,ni->kn", fTM, u_chunk)
        dse[start:stop] = (
            np.sum(np.abs(q_fTE) ** 2, axis=0)
            + np.sum(np.abs(q_fTM) ** 2, axis=0)
        )

    return (coupling_strength ** 2) * dse


def _can_compute_dse_on_gpu(field):
    return (
        cp is not None
        and getattr(field, "backend", "numpy") == "cupy"
        and field.__class__.__name__ == "FabryPerotCavity"
    )


def _get_self_dse_diagonal_from_system_gpu(
    R,
    u,
    field,
    coupling_strength,
    chunk_size,
):
    xp = field.xp
    N_matter = R.shape[0]
    real_dtype = getattr(field, "real_dtype", np.dtype(np.float64))
    dse = xp.empty(N_matter, dtype=real_dtype)

    chunks = range(0, N_matter, chunk_size)
    for start in tqdm.tqdm(
        chunks,
        desc="DSE chunks (cupy)",
        unit="chunk",
    ):
        stop = min(start + chunk_size, N_matter)
        fTE, fTM = field.eval_mode_function(
            field._as_backend_array(R[start:stop], dtype=real_dtype),
            scaled=True,
        )
        u_chunk = field._as_backend_array(u[start:stop])
        q_fTE = xp.einsum("kni,ni->kn", fTE, u_chunk)
        q_fTM = xp.einsum("kni,ni->kn", fTM, u_chunk)
        dse[start:stop] = (
            xp.sum(xp.abs(q_fTE) ** 2, axis=0)
            + xp.sum(xp.abs(q_fTM) ** 2, axis=0)
        )
        cp.cuda.Stream.null.synchronize()

    return (field._as_backend_array(coupling_strength) ** 2) * dse


def get_interaction_matrices(
        matter,
        field,
        q_f,
        coupling_strength : float,
        dtype = np.complex128,
        ):
    """
    Generate matrices block that that describe the light-matter coupling
    in the Hessian matrix.
    
    Parameters:
    -----------
    matter : EnsembleYzWCO6 or BasePhonon
        Instances of object that represent molecular ensemble or Dyson phonon chain
    field : BaseField
        Instances of any field
    coupling_strength : float
        Coupling strength in internal atomic unit
    dtype : 
        data type. Default np.complex 128

    Returns:
    --------
    I_q_phi : np.ndarray
        The Hessian blocks for the coupling terms q * phi
    I_q_pi : np.ndarray
        The Hessian blocks for the coupling terms q * pi
    """

    g = coupling_strength

    wk = np.tile(field.k * CONST.c, 2)[:,None]

    # generate 
    I_q_phi = np.imag(q_f) * wk * g

    I_q_pi = np.real(q_f) * g

    return I_q_phi.astype(dtype, copy=False), I_q_pi.astype(dtype, copy=False)


class BaseHessian(LinearOperator):
    """Pseudo-Hessian using microscopic coupling strength ``g`` in a.u."""

    def __init__(
        self,
        phonon,
        field,
        coupling_strength=None,
        dtype=np.complex128,
    ):
        self.phonon = phonon
        self.field = field
        self.precision = resolve_precision(dtype)
        self.real_dtype = self.precision.real_dtype
        self.complex_dtype = self.precision.complex_dtype
        dtype = self.complex_dtype
        self.g = _validate_coupling_strength(phonon, coupling_strength, dtype)
        self.N_phonon = len(phonon)
        self.N_photon = _n_photon(field)
        self.N = self.N_phonon + self.N_photon

        self._phonon_hessian = _as_hessian_operator(phonon, "phonon", dtype)
        self._field_hessian = _as_hessian_operator(field, "field", dtype)

        if self._phonon_hessian.shape != (2 * self.N_phonon, 2 * self.N_phonon):
            raise ValueError("phonon Hessian operator has an unexpected shape")
        if self._field_hessian.shape != (2 * self.N_photon, 2 * self.N_photon):
            raise ValueError("field Hessian operator has an unexpected shape")

        self.phonon_half_indices = np.arange(self.N_phonon)
        self.photon_half_indices = np.arange(self.N_phonon, self.N)

        self.q_f = get_qf(matter=phonon, field=field)
        self.photon_omega_squared = np.asarray(
            _field_frequencies(field) ** 2, dtype=self.real_dtype
        )

        super().__init__(shape=(2 * self.N, 2 * self.N), dtype=dtype)

    def _split(self, X):
        return (
            X[: self.N_phonon, :],
            X[self.N_phonon : self.N, :],
            X[self.N : self.N + self.N_phonon, :],
            X[self.N + self.N_phonon :, :],
        )

    def _diagonal_matmat(self, q_phonon, q_photon, p_phonon, p_photon):
        result = np.zeros(
            (2 * self.N, q_phonon.shape[1]),
            dtype=np.result_type(q_phonon, q_photon, p_phonon, p_photon, self.dtype),
        )

        phonon_result = self._phonon_hessian.matmat(
            np.vstack([q_phonon, p_phonon])
        )
        field_result = self._field_hessian.matmat(np.vstack([q_photon, p_photon]))

        result[: self.N_phonon, :] = phonon_result[: self.N_phonon, :]

        result[self.N : self.N + self.N_phonon, :] = phonon_result[self.N_phonon :, :]
        result[self.N_phonon : self.N, :] = field_result[: self.N_photon, :]
        result[self.N + self.N_phonon :, :] = field_result[self.N_photon :, :]

        return result

    def _phonon_to_photon(self, q_phonon):
        # Map phonon coordinates into the field q/p coupling blocks.
        raise NotImplementedError

    def _photon_to_phonon(self, q_photon, p_photon):
        # Apply the transpose coupling blocks back onto phonon coordinates.
        raise NotImplementedError

    def _matmat(self, X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"_matmat expects a 2D array, got shape {X.shape}")
        if X.shape[0] != self.shape[1]:
            raise ValueError(
                f"_matmat received {X.shape[0]} rows; expected {self.shape[1]}"
            )

        q_phonon, q_photon, p_phonon, p_photon = self._split(X)
        result = self._diagonal_matmat(q_phonon, q_photon, p_phonon, p_photon)

        q_photon_from_phonon, p_photon_from_phonon = self._phonon_to_photon(q_phonon)
        result[self.N_phonon : self.N, :] += q_photon_from_phonon
        result[self.N + self.N_phonon :, :] += p_photon_from_phonon
        # Add Dq = B.T @ (Bq / omega**2) + C.T @ Cq using the same return pass.
        result[: self.N_phonon, :] += self._photon_to_phonon(
            q_photon + q_photon_from_phonon / self.photon_omega_squared[:, None],
            p_photon + p_photon_from_phonon,
        )

        return result

    def _matvec(self, x):
        x = np.asarray(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError(
                "BaseHessian._matvec expects a one-dimensional vector or a "
                f"single-column vector, got shape {x.shape}"
            )
        if x.shape[0] != self.shape[1]:
            raise ValueError(
                f"BaseHessian._matvec received length {x.shape[0]}; "
                f"expected {self.shape[1]}"
            )

        result = self._matmat(x[:, None])[:, 0]
        if input_was_column:
            return result[:, None]
        return result

    def _rmatvec(self, x):
        return self._matvec(x)

    def _rmatmat(self, X):
        return self._matmat(X)


class HessianDenseCoupling(BaseHessian):
    """
    Operator pseudo-Hessian with phonon/field blocks as operators and dense
    coupling blocks. ``coupling_strength`` is the microscopic coupling ``g``
    in atomic units, either scalar or one value per phonon coordinate.
    """
    def __init__(
        self,
        phonon,
        field,
        coupling_strength=None,
        dtype=np.complex128,
    ):
        super().__init__(
            phonon,
            field,
            coupling_strength=coupling_strength,
            dtype=dtype,
        )

        self.I_q_phi, self.I_q_pi = get_interaction_matrices(
            matter=phonon,
            field=field,
            q_f=self.q_f,
            coupling_strength=self.g,
            dtype=dtype,
        )

        if self.I_q_phi.shape != (self.N_photon, self.N_phonon):
            raise ValueError("I_q_phi has an unexpected shape")
        if self.I_q_pi.shape != (self.N_photon, self.N_phonon):
            raise ValueError("I_q_pi has an unexpected shape")

    def _phonon_to_photon(self, q_phonon):
        # Dense interaction matrices store the q-phonon to q/p-photon blocks.
        return self.I_q_phi @ q_phonon, self.I_q_pi @ q_phonon

    def _photon_to_phonon(self, q_photon, p_photon):
        # Use the transpose blocks so the off-diagonal coupling is symmetric.
        return self.I_q_phi.T @ q_photon + self.I_q_pi.T @ p_photon


class HessianNUFFTCouplingMixin:
    """
    Operator pseudo-Hessian with NUFFT-evaluated coupling blocks.

    ``coupling_strength`` is the microscopic coupling ``g`` in atomic units,
    either scalar or one value per phonon coordinate.
    """
    @staticmethod
    def _helper_geometry(helper):
        parameters = inspect.signature(helper).parameters
        if "Rx" in parameters and "Ryz" in parameters:
            return "rx_ryz"
        if "Rxy" in parameters and "Rz" in parameters:
            return "rxy_rz"
        raise TypeError(
            "field coupling helpers must accept either (Rxy, Rz, U, ...) "
            "or (Rx, Ryz, U, ...)"
        )

    def _init_nufft_coupling(
        self,
        phonon,
        field,
        coupling_strength=None,
        dtype=np.complex128,
    ):
        self.precision = resolve_precision(dtype)
        self.real_dtype = self.precision.real_dtype
        self.complex_dtype = self.precision.complex_dtype
        dtype = self.complex_dtype
        required = ("_coupling_sum", "_coupling_sum_transpose")
        missing = [name for name in required if not hasattr(field, name)]
        if missing:
            raise AttributeError(
                "field must provide NUFFT coupling helpers: " + ", ".join(missing)
            )

        self._coupling_geometry = self._helper_geometry(field._coupling_sum)
        transpose_geometry = self._helper_geometry(field._coupling_sum_transpose)
        if transpose_geometry != self._coupling_geometry:
            raise TypeError("field coupling helpers use incompatible geometry signatures")

        if self._coupling_geometry == "rx_ryz":
            self.Rx, self.Ryz, self.U = _coupling_atom_rx_ryz_data(phonon)
            self.Rx = self.xp.asarray(self.Rx, dtype=self.real_dtype)
            self.Ryz = self.xp.asarray(self.Ryz, dtype=self.real_dtype)
        else:
            self.Rxy, self.Rz, self.U = _coupling_atom_grid_data(phonon)
            self.Rxy = self.xp.asarray(self.Rxy, dtype=self.real_dtype)
            self.Rz = self.xp.asarray(self.Rz, dtype=self.real_dtype)
        self.U = self.xp.asarray(self.U, dtype=self.real_dtype)

        self._coupling_sum_cache = {}
        self._coupling_sum_transpose_cache = {}

        self.phonon = phonon
        self.field = field
        g = _validate_coupling_strength(phonon, coupling_strength, dtype)
        self.g = g
        if not np.isscalar(self.g):
            self.g = self.xp.asarray(self.g)
        self.N_phonon = len(phonon)
        self.N_photon = _n_photon(field)
        self.N = self.N_phonon + self.N_photon
        self.dtype = dtype

        self._phonon_hessian = _as_hessian_operator(
            phonon,
            "phonon",
            dtype,
            backend=self.backend,
        )
        self._field_hessian = _as_hessian_operator(
            field,
            "field",
            dtype,
            backend=self.backend,
        )

        if self._phonon_hessian.shape != (2 * self.N_phonon, 2 * self.N_phonon):
            raise ValueError("phonon Hessian operator has an unexpected shape")
        if self._field_hessian.shape != (2 * self.N_photon, 2 * self.N_photon):
            raise ValueError("field Hessian operator has an unexpected shape")

        self.phonon_half_indices = self.xp.arange(self.N_phonon)
        self.photon_half_indices = self.xp.arange(self.N_phonon, self.N)
        self.photon_omega_squared = self.xp.asarray(
            _field_frequencies(field) ** 2,
            dtype=self.real_dtype,
        )

    def _split(self, X):
        return (
            X[: self.N_phonon, :],
            X[self.N_phonon : self.N, :],
            X[self.N : self.N + self.N_phonon, :],
            X[self.N + self.N_phonon :, :],
        )

    def _diagonal_matmat(self, q_phonon, q_photon, p_phonon, p_photon):
        result = self.xp.zeros(
            (2 * self.N, q_phonon.shape[1]),
            dtype=self.xp.result_type(q_phonon, q_photon, p_phonon, p_photon, self.dtype),
        )

        phonon_result = self._phonon_hessian.matmat(
            self.xp.vstack([q_phonon, p_phonon])
        )
        field_result = self._field_hessian.matmat(
            self.xp.vstack([q_photon, p_photon])
        )

        result[: self.N_phonon, :] = phonon_result[: self.N_phonon, :]
        result[self.N : self.N + self.N_phonon, :] = phonon_result[self.N_phonon :, :]
        result[self.N_phonon : self.N, :] = field_result[: self.N_photon, :]
        result[self.N + self.N_phonon :, :] = field_result[self.N_photon :, :]

        return result

    @staticmethod
    def _cache_keyword(helper):
        parameters = inspect.signature(helper).parameters
        if "precomputed_block" in parameters:
            return "precomputed_block"
        if "precomputed_data" in parameters:
            return "precomputed_data"
        return None

    def _call_field_helper(self, helper, vector, block, cache):
        """
        Use to call helper method of electromagnetic class to compute the 
        the coupling sum, e.g. the fourier sum involving the field mode function.

        Parameters:
        -----------
        helper : BaseField._coupling_sum or BaseField.coupling_sum_transpose
            Method of BaseField class for calculating coupling sum
        vector : xp.ndarray
            Vector
        block : str
            'Pi' or 'Pi' for computing coupling block q-Pi or q-Phi
        cache : np.ndarray
            Precomputed block.
        """
        kwargs = {"block": block}
        cache_keyword = self._cache_keyword(helper)
        if cache is not None and cache_keyword is not None:
            kwargs[cache_keyword] = cache

        if self._coupling_geometry == "rx_ryz":
            values, cache = helper(
                self.Rx,
                self.Ryz,
                self.U,
                vector,
                **kwargs,
            )
        else:
            values, cache = helper(
                self.Rxy,
                self.Rz,
                self.U,
                vector,
                **kwargs,
            )
        return values, cache

    def _project(self, values, projection):
        if projection == "imag":
            return self.xp.imag(values)
        if projection == "real":
            return self.xp.real(values)
        raise ValueError("projection must be either 'real' or 'imag'")

    def _call_projected_field_helper(self, helper, vector, block, cache, projection):
        """
        The helper is the field function for computing a coupling sum.
        """
        if self.xp.iscomplexobj(vector):
            # Process the real and imaginary components sequentially.  The
            # previous hstack-based implementation doubled both the NUFFT
            # input batch and its output at peak memory usage.
            real_values, cache = self._call_field_helper(
                helper, self.xp.real(vector), block, cache
            )
            result = self._project(real_values, projection).astype(
                self.complex_dtype, copy=False
            )
            del real_values

            imag_values, cache = self._call_field_helper(
                helper, self.xp.imag(vector), block, cache
            )
            result += 1j * self._project(imag_values, projection)
            return result, cache

        values, cache = self._call_field_helper(helper, vector, block, cache)
        return self._project(values, projection), cache

    def _scale_phonon_rows(self, values):
        if np.isscalar(self.g):
            return self.g * values
        return self.g[:, None] * values

    def _phonon_to_photon(self, q_phonon):
        # The transpose field helper sums atom-side phonon amplitudes into
        # photon phi/pi blocks; imag(phi) and real(pi) match the dense path.
        q_phonon = self._scale_phonon_rows(q_phonon)
        phi, self._coupling_sum_transpose_cache["phi"] = self._call_projected_field_helper(
            self.field._coupling_sum_transpose,
            q_phonon,
            "phi",
            self._coupling_sum_transpose_cache.get("phi"),
            "imag",
        )
        pi, self._coupling_sum_transpose_cache["pi"] = self._call_projected_field_helper(
            self.field._coupling_sum_transpose,
            q_phonon,
            "pi",
            self._coupling_sum_transpose_cache.get("pi"),
            "real",
        )

        return phi, pi

    def _photon_to_phonon(self, q_photon, p_photon):
        # The forward field helper applies photon phi/pi blocks to atoms, then
        # adds both projections into the phonon coordinate block.
        phi, self._coupling_sum_cache["phi"] = self._call_projected_field_helper(
            self.field._coupling_sum,
            q_photon,
            "phi",
            self._coupling_sum_cache.get("phi"),
            "imag",
        )
        pi, self._coupling_sum_cache["pi"] = self._call_projected_field_helper(
            self.field._coupling_sum,
            p_photon,
            "pi",
            self._coupling_sum_cache.get("pi"),
            "real",
        )

        return self._scale_phonon_rows(phi + pi)

    def _matmat(self, X):
        X = self.xp.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"_matmat expects a 2D array, got shape {X.shape}")
        if X.shape[0] != self.shape[1]:
            raise ValueError(
                f"_matmat received {X.shape[0]} rows; expected {self.shape[1]}"
            )

        q_phonon, q_photon, p_phonon, p_photon = self._split(X)
        result = self._diagonal_matmat(q_phonon, q_photon, p_phonon, p_photon)

        q_photon_from_phonon, p_photon_from_phonon = self._phonon_to_photon(q_phonon)
        result[self.N_phonon : self.N, :] += q_photon_from_phonon
        result[self.N + self.N_phonon :, :] += p_photon_from_phonon
        # Reuse Bq and Cq for the full DSE, with no additional NUFFT calls:
        # B.T @ Q + C.T @ P + Dq = B.T @ (Q + Bq / omega**2) + C.T @ (P + Cq).
        result[: self.N_phonon, :] += self._photon_to_phonon(
            q_photon + q_photon_from_phonon / self.photon_omega_squared[:, None],
            p_photon + p_photon_from_phonon,
        )

        return result.astype(self.dtype, copy=False)

    def _matvec(self, x):
        x = self.xp.asarray(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError(
                "HessianNUFFTCoupling._matvec expects a one-dimensional vector "
                f"or a single-column vector, got shape {x.shape}"
            )
        if x.shape[0] != self.shape[1]:
            raise ValueError(
                f"HessianNUFFTCoupling._matvec received length {x.shape[0]}; "
                f"expected {self.shape[1]}"
            )

        result = self._matmat(x[:, None])[:, 0]
        if input_was_column:
            return result[:, None]
        return result

    def _rmatvec(self, x):
        return self._matvec(x)

    def _rmatmat(self, X):
        return self._matmat(X)


class HessianNUFFTCouplingCPU(HessianNUFFTCouplingMixin, LinearOperator):
    backend = "numpy"
    xp = np

    def __init__(
        self,
        phonon,
        field,
        coupling_strength=None,
        dtype=np.complex128,
    ):
        self._init_nufft_coupling(
            phonon=phonon,
            field=field,
            coupling_strength=coupling_strength,
            dtype=dtype,
        )
        super().__init__(shape=(2 * self.N, 2 * self.N), dtype=dtype)


class HessianNUFFTCouplingGPU(
    HessianNUFFTCouplingMixin,
    CuPyLinearOperator if CuPyLinearOperator is not None else LinearOperator,
):
    backend = "cupy"

    def __init__(
        self,
        phonon,
        field,
        coupling_strength=None,
        dtype=np.complex128,
    ):
        if cp is None or CuPyLinearOperator is None:
            raise ImportError("cupy/cupyx is required for HessianNUFFTCouplingGPU")
        if getattr(field, "backend", "numpy") != "cupy":
            raise ValueError("field must be constructed with backend='cupy' for HessianNUFFTCouplingGPU")

        self.xp = cp
        self._init_nufft_coupling(
            phonon=phonon,
            field=field,
            coupling_strength=coupling_strength,
            dtype=dtype,
        )
        super().__init__(shape=(2 * self.N, 2 * self.N), dtype=dtype)


def HessianNUFFTCoupling(
        phonon,
        field,
        coupling_strength=None,
        dtype=np.complex128,
        backend="numpy",
        ):
    """Construct a NUFFT Hessian with full DSE and microscopic ``g`` in a.u."""
    if backend == "numpy":
        return HessianNUFFTCouplingCPU(
            phonon=phonon,
            field=field,
            coupling_strength=coupling_strength,
            dtype=dtype,
        )
    if backend == "cupy":
        return HessianNUFFTCouplingGPU(
            phonon=phonon,
            field=field,
            coupling_strength=coupling_strength,
            dtype=dtype,
        )
    raise ValueError("backend must be either 'numpy' or 'cupy'")

def generate_hessian_matrix(
    phonon,
    field,
    coupling_strength=None,
    dtype=np.float64,
):
    """
    Build the dense pseudo-Hessian in [q_phonon, q_photon, p_phonon, p_photon]
    ordering.

    Parameters:
    -----------
    phonon : object
        Matter/phonon system with ``len(phonon) == N_phonon`` and a
        ``get_hessian(form="matrix")`` method returning a
        ``(2 * N_phonon, 2 * N_phonon)`` matrix. The object must also provide
        dipole directions ``u`` and either ``scaled_atom_positions()`` or
        ``atom_positions()`` for the light-matter coupling.
    field : object
        Cavity/field system with ``N_photon`` or mode frequencies inferable
        from ``omega`` or ``k``. The field must provide mode functions through
        ``eval_mode_function`` and optionally ``get_hessian(form="matrix")``;
        otherwise a diagonal free-field Hessian is constructed.
    coupling_strength : float or ndarray
        Coupling strength ``g`` in internal atomic units. A scalar applies the
        same coupling to every phonon site. An array must have shape
        ``(N_phonon,)`` and gives site-resolved coupling strengths.
    dtype : data-type, optional
        Output matrix dtype. Defaults to ``np.float64``.

    Returns:
    --------
    hessian : ndarray
        Dense matrix with shape ``(2 * (N_phonon + N_photon),
        2 * (N_phonon + N_photon))``.

    Notes:
    ------
    The off-diagonal light-matter blocks are
    ``q_phonon <-> q_photon = I_q_phi`` and
    ``q_phonon <-> p_photon = I_q_pi``, where ``I_q_phi`` contains the
    imaginary mode-function projection multiplied by ``omega_k * g`` and
    ``I_q_pi`` contains the real mode-function projection multiplied by ``g``.

    The full dipole self-energy is added to the phonon coordinate block:
    ``D = Re(G).T @ Re(G) + Im(G).T @ Im(G)``, where ``G = q_f * g``.
    This includes both intra- and intermolecular cross terms.
    """
    N_phonon = len(phonon)
    N_photon = _n_photon(field)
    N = N_phonon + N_photon

    g = _validate_coupling_strength(phonon, coupling_strength)

    phonon_hessian = _as_hessian_matrix(phonon, "phonon", dtype)
    field_hessian = _as_hessian_matrix(field, "field", dtype)

    if phonon_hessian.shape != (2 * N_phonon, 2 * N_phonon):
        raise ValueError("phonon Hessian has an unexpected shape")
    if field_hessian.shape != (2 * N_photon, 2 * N_photon):
        raise ValueError("field Hessian has an unexpected shape")

    # get the u \cdot f(R) \in R^{Nk x Nm}, Nk = # photon modes, Nm = # matter modes
    q_f = get_qf(matter = phonon, field = field)
    I_q_phi, I_q_pi = get_interaction_matrices(
        matter=phonon,
        field=field,
        q_f = q_f,
        coupling_strength=g,
        dtype=dtype,
    )

    if I_q_phi.shape != (N_photon, N_phonon):
        raise ValueError("I_q_phi has an unexpected shape")
    if I_q_pi.shape != (N_photon, N_phonon):
        raise ValueError("I_q_pi has an unexpected shape")

    hessian = np.zeros((2 * N, 2 * N), dtype=dtype)
    q_phonon = slice(0, N_phonon)
    q_photon = slice(N_phonon, N)
    p_phonon = slice(N, N + N_phonon)
    p_photon = slice(N + N_phonon, 2 * N)

    # Explicit full DSE serves as a reference for the matrix-free implementation.
    G = q_f * g
    dse = G.real.T @ G.real + G.imag.T @ G.imag

    hessian[q_phonon, q_phonon] = phonon_hessian[:N_phonon, :N_phonon]
    hessian[q_phonon, q_phonon] += dse

    hessian[p_phonon, p_phonon] = phonon_hessian[N_phonon:, N_phonon:]

    hessian[q_photon, q_photon] = field_hessian[:N_photon, :N_photon]

    hessian[p_photon, p_photon] = field_hessian[N_photon:, N_photon:]

    hessian[q_phonon, q_photon] = I_q_phi.T
    hessian[q_photon, q_phonon] = I_q_phi
    hessian[q_phonon, p_photon] = I_q_pi.T
    hessian[p_photon, q_phonon] = I_q_pi

    return hessian
