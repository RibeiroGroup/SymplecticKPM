import numpy as np
from scipy.sparse.linalg import LinearOperator

class UnityProjector(LinearOperator):
    def __init__(self, operator_dim, dtype = np.complex128):
        if operator_dim is None:
            raise ValueError("operator_dim must be provided")
        super().__init__(
            shape = (operator_dim, operator_dim),
            dtype = dtype
            )

    def _matvec(self, x):
        return x

    def _matmat(self, X):
        return X
    
    def _rmatvec(self, x):
        return x

    def _rmatmat(self, X):
        return X

class IndicesProjector(UnityProjector):
    def __init__(
            self, 
            operator = None,
            operator_dim = None, 
            indices = None, 
            projection = None,
            dtype = np.complex128):
        """
        
        """

        if operator is not None and (operator_dim is not None or indices is not None):
            raise ValueError(
                "Provide either operator with projection or operator_dim with indices, not both."
            )
        
        if operator is not None:
            operator_dim = operator.shape[0]
            if projection == 'photon':
                indices = operator.photon_half_indices
            elif projection in ('matter', 'phonon'):
                if hasattr(operator, 'phonon_half_indices'):
                    indices = operator.phonon_half_indices
                elif hasattr(operator, 'matter_half_indices'):
                    indices = operator.matter_half_indices
                else:
                    raise AttributeError(
                        "operator must provide phonon_half_indices or matter_half_indices"
                    )
            else:
                raise ValueError(
                    "'projection' is expected to be 'photon', 'phonon', or 'matter'"
                )

        elif operator_dim is not None and indices is not None:
            pass

        else:
            raise ValueError(
                "Expected either operator with projection or operator_dim with indices"
            )

        super().__init__(operator_dim=operator_dim, dtype=dtype)

        indices = np.asarray(indices, dtype=int)
        self.photon_indices = np.zeros(operator_dim, dtype = bool)

        half_dim = operator_dim // 2

        if indices.size == 0:
            pass

        elif np.max(indices) >= half_dim:

            self.photon_indices[indices] = True

        else:

            self.photon_indices[:half_dim][indices] = True
            self.photon_indices[half_dim:][indices] = True

        self.operator_dim = operator_dim
        self.dtype = dtype
        self.indices = indices

    def _matmat(self, X):
        vec = np.asarray(X, dtype = self.dtype)
        return vec * self.photon_indices[:, np.newaxis]

    def _matvec(self, x):
        x = np.asarray(x)
        if x.ndim == 2 and x.shape[1] == 1:
            return x * self.photon_indices[:, np.newaxis]
        return x * self.photon_indices
    
    def _rmatmat(self, X):
        return self._matmat(X)
    
    def _rmatvec(self, x):
        return self._matvec(x)
