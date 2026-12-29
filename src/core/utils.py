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
