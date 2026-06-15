import numpy as np
from scipy.sparse.linalg import LinearOperator

class UnityProjector(LinearOperator):
    def __init__(self, dim = None, operator_dim = None, dtype = np.complex128):
        
        if dim is None:
            dim = operator_dim
        elif operator_dim is not None and dim != operator_dim:
            raise ValueError("dim and operator_dim must match when both are provided")
        if dim is None:
            raise ValueError("dim or operator_dim must be provided")
        if dim <= 0:
            raise ValueError("dim must be positive")
        
        self.keep_mask = np.ones(dim, dtype = dtype)
        self.dim = dim
        self.operator_dim = dim
        self.dtype = dtype

        super().__init__(
            shape = (dim, dim),
            dtype = dtype
            )
        
    def _matmat(self, X):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"_matmat expects a 2D array, got shape {X.shape}")
        if X.shape[0] != self.dim:
            raise ValueError(f"_matmat received {X.shape[0]} rows; expected {self.dim}")
        return X * self.keep_mask[:, None]

    def _matvec(self, x):
        x = np.asarray(x)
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

class IndicesProjector(UnityProjector):
    def __init__(self, dim, indices, dtype = np.complex128):

        super().__init__(dim=dim, dtype=dtype)

        if dim % 2 != 0:
            raise ValueError("dim must be even for q/p projector masks")
        if indices is None:
            raise ValueError("indices must be provided")

        indices = np.asarray(indices, dtype=int)
        half_dim = dim // 2
        if indices.ndim != 1:
            raise ValueError("indices must be one-dimensional")
        if np.any(indices < 0) or np.any(indices >= dim):
            raise ValueError("indices must be in [0, dim)")

        self.indices = indices

        self.keep_mask = np.zeros(dim, dtype = dtype)
        if indices.size and np.max(indices) >= half_dim:
            self.keep_mask[indices] = 1
        else:
            self.keep_mask[indices] = 1
            self.keep_mask[half_dim + indices] = 1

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

class OperatorProjector(IndicesProjector):
    def __init__(
            self, 
            operator,
            projection,
            dtype = np.complex128):

        operator_dim = operator.shape[0]
        indices = _projection_indices(operator, projection)

        super().__init__(dim=operator_dim, indices=indices, dtype=dtype)
