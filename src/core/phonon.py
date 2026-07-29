import numpy as np

from scipy.sparse.linalg import LinearOperator

try:
    from cupyx.scipy.sparse.linalg import LinearOperator as CuPyLinearOperator
except ImportError:  # pragma: no cover - cupy is optional
    CuPyLinearOperator = None

from core import constant as CONST
from core.linear_phonon import BasePhonon

class Phonon2D(BasePhonon):
    def __init__(
        self, 
        Lx, 
        Ly, 
        Lz,
        Ny,
        Nz, 
        spring_constants,
        pinning,
        masses,
        random_seed,
        xy_dipole = True,
        padding = 0,
        xy_position = None,
    ):
        
        super().__init__(Lx, Ly, Lz, random_seed)

        assert Ny > 1, "Phonon2D requires Ny > 1"
        assert Nz > 1, "Phonon2D requires Nz > 1"
