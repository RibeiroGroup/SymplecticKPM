import inspect

import numpy as np

from scipy.sparse.linalg import LinearOperator, aslinearoperator

from core import constant as CONST

try:
    import cupy as cp
    from cupyx.scipy.sparse.linalg import LinearOperator as CuPyLinearOperator
except ImportError:  # pragma: no cover - cupy is optional
    cp = None
    CuPyLinearOperator = None

def _as_real_matrix(matrix, name):
    # convert matrix to real matrix
    matrix = np.asarray(matrix)
    if np.iscomplexobj(matrix):
        if not np.allclose(matrix.imag, 0.0):
            raise ValueError(f"{name} Hessian matrix must be real-valued")
        matrix = matrix.real
    return np.asarray(matrix, dtype=np.float64)


def _as_hessian_matrix(system, name, dtype):
    if hasattr(system, "get_hessian"):
        try:
            return _as_real_matrix(system.get_hessian(form="matrix", dtype=dtype), name)
        except TypeError:
            return _as_real_matrix(system.get_hessian(form="matrix"), name)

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


def _physical_atom_data(phonon):
    R = np.asarray(phonon.atom_positions())
    u = np.asarray(phonon.u)
    N = len(phonon)

    if R.shape[0] == N + 2 and u.shape[0] == N + 2:
        return R[1:-1, :], u[1:-1, :], R, u
    if R.shape[0] == N and u.shape[0] == N:
        return R, u, R, u

    raise ValueError(
        "phonon atom_positions() and u must contain either N physical atoms "
        "or N+2 atoms with one FFT padding atom at each end"
    )


def _fft_atom_grid_data(phonon):
    R, u, R_padded, u_padded = _physical_atom_data(phonon)

    if R_padded.shape[0] == R.shape[0] + 2:
        return (
            np.asarray(R_padded[0, :2], dtype=np.float64),
            np.asarray(R_padded[:, 2], dtype=np.float64),
            np.asarray(u_padded),
            True,
        )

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
            False,
        )

    return (
        np.asarray(R_padded[0, :2], dtype=np.float64),
        np.asarray(R_padded[:, 2], dtype=np.float64),
        np.asarray(u_padded),
        False,
    )


def get_interaction_matrices(
        matter, 
        field,
        coupling_strength : float,
        exclude_edges = True,
        dtype = np.complex128,
        ):

    g = coupling_strength

    if exclude_edges:
        R, u, _, _ = _physical_atom_data(matter)
    else:
        R = np.asarray(matter.atom_positions())
        u = np.asarray(matter.u)

    fTE, fTM = field.eval_mode_function(R)
    q_fTE = np.einsum('kni,ni->kn', fTE, u)
    q_fTM = np.einsum('kni,ni->kn', fTM, u)
    q_f = np.vstack([q_fTE, q_fTM])

    wk = np.tile(field.k * CONST.c, 2)[:,None]

    I_q_phi = np.imag(q_f) * wk * g

    I_q_pi = np.real(q_f) * g

    return I_q_phi.astype(dtype, copy=False), I_q_pi.astype(dtype, copy=False)

class BaseHessian(LinearOperator):
    def __init__(self, phonon, field, coupling_strength, dtype=np.complex128):
        self.phonon = phonon
        self.field = field
        self.g = coupling_strength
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
        raise NotImplementedError

    def _photon_to_phonon(self, q_photon, p_photon):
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
        result[: self.N_phonon, :] += self._photon_to_phonon(q_photon, p_photon)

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
    coupling blocks from core.interaction.Interaction.
    """
    def __init__(self, phonon, field, coupling_strength, dtype=np.complex128):
        super().__init__(phonon, field, coupling_strength, dtype=dtype)

        self.I_q_phi, self.I_q_pi = get_interaction_matrices(
            matter=phonon,
            field=field,
            coupling_strength=coupling_strength,
            exclude_edges=True,
            dtype=dtype,
        )

        if self.I_q_phi.shape != (self.N_photon, self.N_phonon):
            raise ValueError("I_q_phi has an unexpected shape")
        if self.I_q_pi.shape != (self.N_photon, self.N_phonon):
            raise ValueError("I_q_pi has an unexpected shape")

    def _phonon_to_photon(self, q_phonon):
        return self.I_q_phi @ q_phonon, self.I_q_pi @ q_phonon

    def _photon_to_phonon(self, q_photon, p_photon):
        return self.I_q_phi.T @ q_photon + self.I_q_pi.T @ p_photon


class HessianFFTCouplingMixin:
    """
    Operator pseudo-Hessian with FFT-evaluated coupling blocks.

    The phonon chain may include one padded atom at each end. Those endpoints are
    kept in the FFT grid, but the physical input/output vectors are zero-padded
    before the transform and sliced back to the unpadded atoms afterwards.
    """
    def _init_fft_coupling(
        self,
        phonon,
        field,
        coupling_strength,
        dtype=np.complex128,
        sum_method=None,
    ):
        required = ("_fft_sum", "_fft_sum_transpose")
        missing = [name for name in required if not hasattr(field, name)]
        if missing:
            raise AttributeError(
                "field must provide FFT coupling helpers: " + ", ".join(missing)
            )

        self.Rxy, self.Rz, self.U, self._has_padding = _fft_atom_grid_data(phonon)
        self.sum_method = sum_method
        self._fft_sum_cache = {}
        self._fft_sum_transpose_cache = {}

        self.phonon = phonon
        self.field = field
        self.g = coupling_strength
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

    def _pad_phonon_batch(self, q_phonon):
        if not self._has_padding:
            return q_phonon
        padded = self.xp.zeros((self.N_phonon + 2, q_phonon.shape[1]), dtype=q_phonon.dtype)
        padded[1:-1, :] = q_phonon
        return padded

    def _unpad_phonon_batch(self, values):
        if self._has_padding:
            return values[1:-1, :]
        return values

    @staticmethod
    def _cache_keyword(helper):
        parameters = inspect.signature(helper).parameters
        if "precomputed_block" in parameters:
            return "precomputed_block"
        if "precomputed_data" in parameters:
            return "precomputed_data"
        return None

    def _call_field_helper(self, helper, vector, block, cache):
        kwargs = {"block": block, "method": self.sum_method}
        cache_keyword = self._cache_keyword(helper)
        if cache is not None and cache_keyword is not None:
            kwargs[cache_keyword] = cache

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
        The helper is the field function for computing FFT sum.
        """
        if self.xp.iscomplexobj(vector):
            nvecs = vector.shape[1]
            values, cache = self._call_field_helper(
                helper,
                self.xp.hstack([self.xp.real(vector), self.xp.imag(vector)]),
                block,
                cache,
            )
            return (
                self._project(values[:, :nvecs], projection)
                + 1j * self._project(values[:, nvecs:], projection),
                cache,
            )

        values, cache = self._call_field_helper(helper, vector, block, cache)
        return self._project(values, projection), cache

    def _phonon_to_photon(self, q_phonon):
        q_padded = self._pad_phonon_batch(q_phonon)

        phi, self._fft_sum_transpose_cache["phi"] = self._call_projected_field_helper(
            self.field._fft_sum_transpose,
            q_padded,
            "phi",
            self._fft_sum_transpose_cache.get("phi"),
            "imag",
        )
        pi, self._fft_sum_transpose_cache["pi"] = self._call_projected_field_helper(
            self.field._fft_sum_transpose,
            q_padded,
            "pi",
            self._fft_sum_transpose_cache.get("pi"),
            "real",
        )

        return self.g * phi, self.g * pi

    def _photon_to_phonon(self, q_photon, p_photon):
        phi, self._fft_sum_cache["phi"] = self._call_projected_field_helper(
            self.field._fft_sum,
            q_photon,
            "phi",
            self._fft_sum_cache.get("phi"),
            "imag",
        )
        pi, self._fft_sum_cache["pi"] = self._call_projected_field_helper(
            self.field._fft_sum,
            p_photon,
            "pi",
            self._fft_sum_cache.get("pi"),
            "real",
        )

        return self._unpad_phonon_batch(self.g * (phi + pi))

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
        result[: self.N_phonon, :] += self._photon_to_phonon(q_photon, p_photon)

        return result.astype(self.dtype, copy=False)

    def _matvec(self, x):
        x = self.xp.asarray(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError(
                "HessianFFTCoupling._matvec expects a one-dimensional vector "
                f"or a single-column vector, got shape {x.shape}"
            )
        if x.shape[0] != self.shape[1]:
            raise ValueError(
                f"HessianFFTCoupling._matvec received length {x.shape[0]}; "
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


class HessianFFTCouplingCPU(HessianFFTCouplingMixin, LinearOperator):
    backend = "numpy"
    xp = np

    def __init__(
        self,
        phonon,
        field,
        coupling_strength,
        dtype=np.complex128,
        sum_method=None,
    ):
        self._init_fft_coupling(
            phonon=phonon,
            field=field,
            coupling_strength=coupling_strength,
            dtype=dtype,
            sum_method=sum_method,
        )
        super().__init__(shape=(2 * self.N, 2 * self.N), dtype=dtype)


class HessianFFTCouplingGPU(
    HessianFFTCouplingMixin,
    CuPyLinearOperator if CuPyLinearOperator is not None else LinearOperator,
):
    backend = "cupy"

    def __init__(
        self,
        phonon,
        field,
        coupling_strength,
        dtype=np.complex128,
        sum_method=None,
    ):
        if cp is None or CuPyLinearOperator is None:
            raise ImportError("cupy/cupyx is required for HessianFFTCouplingGPU")
        if getattr(field, "backend", "numpy") != "cupy":
            raise ValueError("field must be constructed with backend='cupy' for HessianFFTCouplingGPU")

        self.xp = cp
        self._init_fft_coupling(
            phonon=phonon,
            field=field,
            coupling_strength=coupling_strength,
            dtype=dtype,
            sum_method=sum_method,
        )
        super().__init__(shape=(2 * self.N, 2 * self.N), dtype=dtype)


def HessianFFTCoupling(
        phonon,
        field,
        coupling_strength,
        dtype=np.complex128,
        sum_method=None,
        backend="numpy",
        ):
    if backend == "numpy":
        return HessianFFTCouplingCPU(
            phonon=phonon,
            field=field,
            coupling_strength=coupling_strength,
            dtype=dtype,
            sum_method=sum_method,
        )
    if backend == "cupy":
        return HessianFFTCouplingGPU(
            phonon=phonon,
            field=field,
            coupling_strength=coupling_strength,
            dtype=dtype,
            sum_method=sum_method,
        )
    raise ValueError("backend must be either 'numpy' or 'cupy'")


def HessianNUFFTCoupling(
        phonon,
        field,
        coupling_strength,
        dtype=np.complex128,
        backend="numpy",
        ):
    return HessianFFTCoupling(
        phonon=phonon,
        field=field,
        coupling_strength=coupling_strength,
        dtype=dtype,
        sum_method="nufft",
        backend=backend,
    )

def generate_hessian_matrix(phonon, field, coupling_strength, dtype=np.float64):
    """
    Build the dense pseudo-Hessian in [q_phonon, q_photon, p_phonon, p_photon]
    ordering. Padded endpoint atoms, when present, are excluded from the
    physical coupling blocks.
    """
    N_phonon = len(phonon)
    N_photon = _n_photon(field)
    N = N_phonon + N_photon

    phonon_hessian = _as_hessian_matrix(phonon, "phonon", dtype)
    field_hessian = _as_hessian_matrix(field, "field", dtype)

    if phonon_hessian.shape != (2 * N_phonon, 2 * N_phonon):
        raise ValueError("phonon Hessian has an unexpected shape")
    if field_hessian.shape != (2 * N_photon, 2 * N_photon):
        raise ValueError("field Hessian has an unexpected shape")

    I_q_phi, I_q_pi = get_interaction_matrices(
        matter=phonon,
        field=field,
        coupling_strength=coupling_strength,
        exclude_edges=True,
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

    hessian[q_phonon, q_phonon] = phonon_hessian[:N_phonon, :N_phonon]
    hessian[p_phonon, p_phonon] = phonon_hessian[N_phonon:, N_phonon:]
    hessian[q_photon, q_photon] = field_hessian[:N_photon, :N_photon]
    hessian[p_photon, p_photon] = field_hessian[N_photon:, N_photon:]

    hessian[q_phonon, q_photon] = I_q_phi.T
    hessian[q_photon, q_phonon] = I_q_phi
    hessian[q_phonon, p_photon] = I_q_pi.T
    hessian[p_photon, q_phonon] = I_q_pi

    return hessian
