import re
import math

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

import numpy as np

def _get_array_module(backend):
    if backend == "numpy":
        return np
    if backend == "cupy":
        try:
            import cupy as cp
        except ImportError as exc:  # pragma: no cover - cupy is optional
            raise ImportError("cupy is required for backend='cupy'") from exc
        return cp
    raise ValueError("backend must be either 'numpy' or 'cupy'")


def _scalar(value):
    if hasattr(value, "item"):
        return value.item()
    return value


def symplectic_power_iteration(
        K, 
        J, 
        max_iter = 100, 
        tol = 1e-5,
        dtype = np.complex64,
        backend = "numpy",
        ):
    """
    Power iteration for the largest symplectic eigenvalue.

    Args:
    + K (np.ndarray or LinearOperator):
    + J (LinearOperator): 
    + max_iteration (int): number of maximum iteration
    + tol (float)
    + backend (str): "numpy" or "cupy"
    """
    xp = _get_array_module(backend)

    K_shape = K.shape[0]

    b_curr = xp.random.normal(size = K_shape)
    b_curr = xp.asarray(b_curr, dtype = dtype)

    lamb_prev = float("inf")

    for _ in range(max_iter):
        Ab = - J @ (K @ (J @ (K @ b_curr)))
        norm = xp.linalg.norm(Ab)
        if bool(_scalar(xp.isclose(norm, 0.0))):
            raise ValueError("power iteration encountered a zero-norm vector.")

        b_next = Ab / norm
        lamb_sq = xp.real((b_next.T @ Ab) / xp.linalg.norm(b_next))
        lamb = xp.sqrt(lamb_sq)
        lamb_value = float(_scalar(lamb))

        if abs(lamb_value - lamb_prev) <= tol:
            return lamb_value

        b_curr = b_next
        lamb_prev = lamb_value

    return lamb_prev

def power_iteration(operator, vec, max_iter = 1000, tol = 1e-10):
    """
    Power iteration for the eigenvalue of largest magnitude.

    Args:
    + operator: either a square matrix, an object with `vecdot`, or a callable
      that acts on a vector
    + vec (np.ndarray): initial vector
    """
    vec = np.asarray(vec)
    assert vec.ndim == 1

    if hasattr(operator, "vecdot"):
        matvec = lambda x: np.asarray(operator.vecdot(x[np.newaxis, :]))[0]
    elif callable(operator):
        matvec = lambda x: np.asarray(operator(x))
    else:
        matrix = np.asarray(operator)
        assert matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1]
        assert vec.shape[0] == matrix.shape[1]
        matvec = lambda x: matrix @ x

    b_curr = vec / np.linalg.norm(vec)
    lamb_prev = np.inf

    for _ in range(max_iter):
        Ab = matvec(b_curr)
        norm = np.linalg.norm(Ab)
        if np.isclose(norm, 0.0):
            raise ValueError("power iteration encountered a zero-norm vector.")

        b_next = Ab / norm
        lamb = np.real_if_close(b_next.T @ matvec(b_next))

        if abs(lamb - lamb_prev) <= tol:
            return float(lamb)

        b_curr = b_next
        lamb_prev = lamb

    return float(lamb_prev)

class BaseKernelDOS:
    def __init__(self, discrete_points, scale = None):
        self.xref = discrete_points
        self.nref = len(self.xref)
        if scale is None:
            self.scale = np.ones(self.nref)
        else:
            assert scale.shape[0] == self.nref
            self.scale = scale

    def kernel(self, x, xref):
        pass

    def __call__(self, x, batch_size = 100):
    
        num_batch = math.ceil(len(self.xref) / batch_size)

        result = 0

        for i in tqdm(range(num_batch)):

            xref = np.tile(self.xref[np.newaxis , i * batch_size : (i+1) * batch_size], (len(x), 1))

            n = xref.shape[1]

            scale = np.tile(self.scale[np.newaxis, i * batch_size : (i+1) * batch_size], (len(x), 1))

            x_ = np.tile(x[:, np.newaxis], (1 , n))

            result += np.sum(self.kernel(x_, xref) * scale, axis = 1)

        return result

class GaussianKernelDOS(BaseKernelDOS):
    def __init__(self, discrete_points, scale = None, gamma = None):
        if isinstance(gamma, np.ndarray):
            assert len(gamma) == len(discrete_points)
            self.gamma = gamma
        elif isinstance(gamma, float):
            self.gamma = gamma
        elif gamma is None:
            pass
        else:
            raise Exception('Not support data type: ', type(gamma))

        super().__init__(discrete_points, scale)

    def kernel(self, x, xref):
        if isinstance(self.gamma, np.ndarray):
            gamma = np.tile(self.gamma[np.newaxis, :], (len(x), 1))

        else:
            gamma = self.gamma

        denom = np.sqrt(2 * np.pi) * gamma

        gauss = np.exp(-0.5 * (x - xref) ** 2 / gamma ** 2)

        return gauss / denom
