import sys, os
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tqdm import tqdm
from dataclasses import dataclass

import numpy as np
import numba as nb
from scipy.sparse.linalg import eigs

import core.utils as utils

@dataclass
class KpmResult:
    moment : np.ndarray  # moment of the KPM
    E : np.ndarray       # energy/frequency grid
    Emax : np.float64 | None    # maximum energy/frequency
    Hw_scalar : np.float64
    rho_A : np.ndarray   # DOS prior to division by omega, given as array of values
                         # corresponding to grid of energy/frequency
    rho_ph : np.ndarray  # projected (photonic) DOS, given as array of values
                         # corresponding to grid of energy/frequency
    runtime : dict       # runtime

class HopfieldKPM:
    def __init__(self):
        pass

def _trace(alpha, beta):
    return np.mean(np.einsum('ij,ij->i', alpha, beta))

def _build_probe_vectors(rng, nvecs, K_dim, ):
    Z = rng.choice([-1.0, 1.0], size=(nvecs, K_dim))
    projector = self._probe_projector()

    if projector is not None:
        Z = np.asarray(projector(Z), dtype=np.float64)
        row_norm = np.linalg.norm(Z, axis=1)
        keep = row_norm > 1e-12

        if not np.any(keep):
            raise ValueError("Projected probe generation produced only zero vectors.")

        Z = Z[keep]

    Q, R = np.linalg.qr(Z.T, mode="reduced")
    diag = np.abs(np.diag(R))

    if diag.size == 0:
        raise ValueError("Probe QR factorization failed to produce any basis vectors.")

    rank_tol = np.finfo(diag.dtype).eps * max(Z.shape) * diag.max()
    rank = max(1, int(np.sum(diag > rank_tol)))

    return Q[:, :rank].T.astype(np.complex128)