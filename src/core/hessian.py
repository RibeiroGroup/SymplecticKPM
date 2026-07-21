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


def _phonon_frequencies(phonon):
    if hasattr(phonon, "frequencies"):
        return np.asarray(phonon.frequencies, dtype=np.float64)
    if hasattr(phonon, "pinning") and hasattr(phonon, "masses"):
        masses = np.asarray(phonon.masses, dtype=np.float64)
        pinning = np.asarray(phonon.pinning, dtype=np.float64)
        return np.sqrt(pinning / masses)
    raise AttributeError(
        "phonon must provide frequencies, or pinning and masses, "
        "to compute coupling strength from rabi_splitting_cm"
    )


def _resolve_coupling_strength(phonon, coupling_strength, rabi_splitting_cm):
    if coupling_strength is not None and rabi_splitting_cm is not None:
        raise ValueError("provide either coupling_strength or rabi_splitting_cm, not both")
    if rabi_splitting_cm is None:
        if coupling_strength is None:
            raise ValueError("coupling_strength or rabi_splitting_cm is required")
        coupling = coupling_strength
    else:
        if not hasattr(phonon, "masses"):
            raise AttributeError("phonon must provide masses to compute coupling strength")

        coupling = CONST.compute_coupling_strength(
            rabi_splitting_cm,
            N=len(phonon),
            masses=np.asarray(phonon.masses, dtype=np.float64),
            frequencies_au=_phonon_frequencies(phonon),
        )

    coupling = np.asarray(coupling, dtype=np.float64)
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


def get_interaction_matrices(
        matter,
        field,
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

    # get the atoms/molecules' postions and dipole orientation
    if hasattr(matter, "scaled_atom_positions"):
        # NUFFT-scaled position
        R = np.asarray(matter.scaled_atom_positions())
        u = np.asarray(matter.u)
        eval_scaled = True
    else:
        # get physical, non-scaled position
        R, u = _physical_atom_data(matter)
        eval_scaled = False

    if eval_scaled:
        try:
            fTE, fTM = field.eval_mode_function(R, scaled=True)
        except TypeError:
            R = np.asarray(matter.atom_positions())
            fTE, fTM = field.eval_mode_function(R)
    else:
        fTE, fTM = field.eval_mode_function(R)

    # evaluate the dot product between the mode profile (TE, TM) and the 
    # dipole orientation
    q_fTE = np.einsum('kni,ni->kn', fTE, u)
    q_fTM = np.einsum('kni,ni->kn', fTM, u)
    q_f = np.vstack([q_fTE, q_fTM])

    wk = np.tile(field.k * CONST.c, 2)[:,None]

    # generate 
    I_q_phi = np.imag(q_f) * wk * g

    I_q_pi = np.real(q_f) * g

    return I_q_phi.astype(dtype, copy=False), I_q_pi.astype(dtype, copy=False)


class BaseHessian(LinearOperator):
    def __init__(
        self,
        phonon,
        field,
        coupling_strength=None,
        dtype=np.complex128,
        rabi_splitting_cm=None,
    ):
        self.phonon = phonon
        self.field = field
        self.g = _resolve_coupling_strength(
            phonon,
            coupling_strength=coupling_strength,
            rabi_splitting_cm=rabi_splitting_cm,
        )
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
        if np.isscalar(self.g):
            result[: self.N_phonon, :] += (self.g ** 2) * q_phonon
        else:
            result[: self.N_phonon, :] += (self.g[:, None] ** 2) * q_phonon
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
    def __init__(
        self,
        phonon,
        field,
        coupling_strength=None,
        dtype=np.complex128,
        rabi_splitting_cm=None,
    ):
        super().__init__(
            phonon,
            field,
            coupling_strength=coupling_strength,
            dtype=dtype,
            rabi_splitting_cm=rabi_splitting_cm,
        )

        self.I_q_phi, self.I_q_pi = get_interaction_matrices(
            matter=phonon,
            field=field,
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
        rabi_splitting_cm=None,
    ):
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
        else:
            self.Rxy, self.Rz, self.U = _coupling_atom_grid_data(phonon)

        self._coupling_sum_cache = {}
        self._coupling_sum_transpose_cache = {}

        self.phonon = phonon
        self.field = field
        self.g = _resolve_coupling_strength(
            phonon,
            coupling_strength=coupling_strength,
            rabi_splitting_cm=rabi_splitting_cm,
        )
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
        if np.isscalar(self.g):
            result[: self.N_phonon, :] += (self.g ** 2) * q_phonon
        else:
            result[: self.N_phonon, :] += (self.g[:, None] ** 2) * q_phonon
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
        result[: self.N_phonon, :] += self._photon_to_phonon(q_photon, p_photon)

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
        rabi_splitting_cm=None,
    ):
        self._init_nufft_coupling(
            phonon=phonon,
            field=field,
            coupling_strength=coupling_strength,
            dtype=dtype,
            rabi_splitting_cm=rabi_splitting_cm,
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
        rabi_splitting_cm=None,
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
            rabi_splitting_cm=rabi_splitting_cm,
        )
        super().__init__(shape=(2 * self.N, 2 * self.N), dtype=dtype)


def HessianNUFFTCoupling(
        phonon,
        field,
        coupling_strength=None,
        dtype=np.complex128,
        backend="numpy",
        rabi_splitting_cm=None,
        ):
    if backend == "numpy":
        return HessianNUFFTCouplingCPU(
            phonon=phonon,
            field=field,
            coupling_strength=coupling_strength,
            dtype=dtype,
            rabi_splitting_cm=rabi_splitting_cm,
        )
    if backend == "cupy":
        return HessianNUFFTCouplingGPU(
            phonon=phonon,
            field=field,
            coupling_strength=coupling_strength,
            dtype=dtype,
            rabi_splitting_cm=rabi_splitting_cm,
        )
    raise ValueError("backend must be either 'numpy' or 'cupy'")

def generate_hessian_matrix(
    phonon,
    field,
    coupling_strength=None,
    dtype=np.float64,
    rabi_splitting_cm=None,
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
    coupling_strength : float or ndarray, optional
        Coupling strength ``g`` in internal atomic units. A scalar applies the
        same coupling to every phonon site. An array must have shape
        ``(N_phonon,)`` and gives site-resolved coupling strengths.
    dtype : data-type, optional
        Output matrix dtype. Defaults to ``np.float64``.
    rabi_splitting_cm : float, optional
        Alternative way to compute ``g`` from a Rabi splitting. Provide either
        ``coupling_strength`` or ``rabi_splitting_cm``, not both.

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

    The dipole self-energy is added to the phonon coordinate block as
    ``H[q_phonon, q_phonon] += diag(g_i**2)``. For scalar coupling this is
    ``g**2`` times the identity on the phonon coordinate block.
    """
    N_phonon = len(phonon)
    N_photon = _n_photon(field)
    N = N_phonon + N_photon

    g = _resolve_coupling_strength(
        phonon,
        coupling_strength=coupling_strength,
        rabi_splitting_cm=rabi_splitting_cm,
    )

    phonon_hessian = _as_hessian_matrix(phonon, "phonon", dtype)
    field_hessian = _as_hessian_matrix(field, "field", dtype)

    if phonon_hessian.shape != (2 * N_phonon, 2 * N_phonon):
        raise ValueError("phonon Hessian has an unexpected shape")
    if field_hessian.shape != (2 * N_photon, 2 * N_photon):
        raise ValueError("field Hessian has an unexpected shape")

    I_q_phi, I_q_pi = get_interaction_matrices(
        matter=phonon,
        field=field,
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

    dse_diagonal = np.full(N_phonon, g ** 2) if np.isscalar(g) else g ** 2

    hessian[q_phonon, q_phonon] = phonon_hessian[:N_phonon, :N_phonon]
    hessian[q_phonon, q_phonon] += np.diag(dse_diagonal)

    hessian[p_phonon, p_phonon] = phonon_hessian[N_phonon:, N_phonon:]

    hessian[q_photon, q_photon] = field_hessian[:N_photon, :N_photon]

    hessian[p_photon, p_photon] = field_hessian[N_photon:, N_photon:]

    hessian[q_phonon, q_photon] = I_q_phi.T
    hessian[q_photon, q_phonon] = I_q_phi
    hessian[q_phonon, p_photon] = I_q_pi.T
    hessian[p_photon, q_phonon] = I_q_pi

    return hessian
