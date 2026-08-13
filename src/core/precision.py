"""Shared numerical precision policy for core operators."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Precision:
    name: str
    real_dtype: np.dtype
    complex_dtype: np.dtype


SINGLE = Precision("single", np.dtype(np.float32), np.dtype(np.complex64))
DOUBLE = Precision("double", np.dtype(np.float64), np.dtype(np.complex128))


def resolve_precision(precision="double"):
    """Return the precision policy named by a string or implied by a dtype."""
    if isinstance(precision, Precision):
        return precision
    if isinstance(precision, str):
        name = precision.lower()
        if name == "single":
            return SINGLE
        if name == "double":
            return DOUBLE
        raise ValueError("precision must be either 'single' or 'double'")

    dtype = np.dtype(precision)
    if dtype in (np.dtype(np.float32), np.dtype(np.complex64)):
        return SINGLE
    if dtype in (np.dtype(np.float64), np.dtype(np.complex128)):
        return DOUBLE
    raise TypeError(f"unsupported numerical dtype: {dtype}")


def real_dtype(dtype):
    return resolve_precision(dtype).real_dtype


def complex_dtype(dtype):
    return resolve_precision(dtype).complex_dtype
