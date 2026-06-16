import numpy as np
from scipy.sparse.linalg import LinearOperator

try:
    from cupyx.scipy.sparse.linalg import LinearOperator as CuPyLinearOperator
except ImportError:  # pragma: no cover - cupy is optional
    CuPyLinearOperator = None


def _validate_dim(dim, operator_dim):
    if dim is None:
        dim = operator_dim
    elif operator_dim is not None and dim != operator_dim:
        raise ValueError("dim and operator_dim must match when both are provided")
    if dim is None:
        raise ValueError("dim or operator_dim must be provided")
    if dim <= 0:
        raise ValueError("dim must be positive")
    return dim


def _scalar(value):
    if hasattr(value, "item"):
        return value.item()
    return value


def _indices_mask(dim, indices, dtype, xp=np):
    if dim % 2 != 0:
        raise ValueError("dim must be even for q/p projector masks")
    if indices is None:
        raise ValueError("indices must be provided")

    indices = xp.asarray(indices, dtype=int)
    half_dim = dim // 2
    if indices.ndim != 1:
        raise ValueError("indices must be one-dimensional")
    if _scalar(xp.any(indices < 0)) or _scalar(xp.any(indices >= dim)):
        raise ValueError("indices must be in [0, dim)")

    keep_mask = xp.zeros(dim, dtype=dtype)
    if indices.size and _scalar(xp.max(indices)) >= half_dim:
        keep_mask[indices] = 1
    else:
        keep_mask[indices] = 1
        keep_mask[half_dim + indices] = 1
    return indices, keep_mask


class ProjectorMixin:
    def _init_projector(self, keep_mask, xp):
        self.xp = xp
        self.keep_mask = xp.asarray(keep_mask, dtype=self.dtype)

    def _matmat(self, X):
        X = self.xp.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"_matmat expects a 2D array, got shape {X.shape}")
        if X.shape[0] != self.dim:
            raise ValueError(f"_matmat received {X.shape[0]} rows; expected {self.dim}")
        return X * self.keep_mask[:, None]

    def _matvec(self, x):
        x = self.xp.asarray(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError(f"_matvec expects a 1D array, got shape {x.shape}")
        if x.shape[0] != self.dim:
            raise ValueError(f"_matvec received length {x.shape[0]}; expected {self.dim}")
        result = x * self.keep_mask
        if input_was_column:
            return result[:, None]
        return result

    def _rmatmat(self, X):
        return self._matmat(X)

    def _rmatvec(self, x):
        return self._matvec(x)


class UnityProjectorCPU(ProjectorMixin, LinearOperator):
    def __init__(self, dim=None, operator_dim=None, dtype=np.complex128):
        dim = _validate_dim(dim, operator_dim)

        self.dim = dim
        self.operator_dim = dim
        self.dtype = dtype

        keep_mask = np.ones(dim, dtype=dtype)
        self._init_projector(keep_mask=keep_mask, xp=np)
        super().__init__(shape=(dim, dim), dtype=dtype)


class UnityProjectorGPU(
        ProjectorMixin,
        CuPyLinearOperator if CuPyLinearOperator is not None else LinearOperator,
        ):
    def __init__(self, dim=None, operator_dim=None, dtype=np.complex128):
        if CuPyLinearOperator is None:
            raise ImportError("cupy/cupyx is required for UnityProjectorGPU")

        import cupy as cp

        dim = _validate_dim(dim, operator_dim)

        self.dim = dim
        self.operator_dim = dim
        self.dtype = dtype

        keep_mask = np.ones(dim, dtype=dtype)
        self._init_projector(keep_mask=keep_mask, xp=cp)
        super().__init__(shape=(dim, dim), dtype=dtype)


class IndicesProjectorCPU(UnityProjectorCPU):
    def __init__(self, dim, indices, dtype=np.complex128):
        indices, keep_mask = _indices_mask(dim, indices, dtype, xp=np)

        self.indices = indices
        self.dim = dim
        self.operator_dim = dim
        self.dtype = dtype

        self._init_projector(keep_mask=keep_mask, xp=np)
        LinearOperator.__init__(self, shape=(dim, dim), dtype=dtype)


class IndicesProjectorGPU(UnityProjectorGPU):
    def __init__(self, dim, indices, dtype=np.complex128):
        if CuPyLinearOperator is None:
            raise ImportError("cupy/cupyx is required for IndicesProjectorGPU")

        import cupy as cp

        indices, keep_mask = _indices_mask(dim, indices, dtype, xp=cp)

        self.indices = indices.astype(cp.int64, copy=False)
        self.dim = dim
        self.operator_dim = dim
        self.dtype = dtype

        self._init_projector(keep_mask=keep_mask, xp=cp)
        CuPyLinearOperator.__init__(self, shape=(dim, dim), dtype=dtype)


def _projection_indices(operator, projection):
    if projection == 'photon':
        if not hasattr(operator, 'photon_half_indices'):
            raise AttributeError("operator must provide photon_half_indices")
        return operator.photon_half_indices
    elif projection in ('matter', 'phonon'):
        if hasattr(operator, 'phonon_half_indices'):
            return operator.phonon_half_indices
        elif hasattr(operator, 'matter_half_indices'):
            return operator.matter_half_indices
        else:
            raise AttributeError(
                "operator must provide phonon_half_indices or matter_half_indices"
            )
    else:
        raise ValueError(
            "'projection' is expected to be 'photon', 'phonon', or 'matter'"
        )


class OperatorProjectorCPU(IndicesProjectorCPU):
    def __init__(self, operator, projection, dtype=np.complex128):
        operator_dim = operator.shape[0]
        indices = _projection_indices(operator, projection)

        super().__init__(dim=operator_dim, indices=indices, dtype=dtype)


class OperatorProjectorGPU(IndicesProjectorGPU):
    def __init__(self, operator, projection, dtype=np.complex128):
        operator_dim = operator.shape[0]
        indices = _projection_indices(operator, projection)

        super().__init__(dim=operator_dim, indices=indices, dtype=dtype)


def UnityProjector(dim=None, operator_dim=None, dtype=np.complex128, backend="numpy"):
    if backend == "numpy":
        return UnityProjectorCPU(dim=dim, operator_dim=operator_dim, dtype=dtype)
    if backend == "cupy":
        return UnityProjectorGPU(dim=dim, operator_dim=operator_dim, dtype=dtype)
    raise ValueError("backend must be either 'numpy' or 'cupy'")


def IndicesProjector(dim, indices, dtype=np.complex128, backend="numpy"):
    if backend == "numpy":
        return IndicesProjectorCPU(dim=dim, indices=indices, dtype=dtype)
    if backend == "cupy":
        return IndicesProjectorGPU(dim=dim, indices=indices, dtype=dtype)
    raise ValueError("backend must be either 'numpy' or 'cupy'")


def OperatorProjector(operator, projection, dtype=np.complex128, backend="numpy"):
    if backend == "numpy":
        return OperatorProjectorCPU(operator=operator, projection=projection, dtype=dtype)
    if backend == "cupy":
        return OperatorProjectorGPU(operator=operator, projection=projection, dtype=dtype)
    raise ValueError("backend must be either 'numpy' or 'cupy'")
