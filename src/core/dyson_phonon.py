"""
Class for representing Dyson's disordered linear phonon chain with Hamiltonian

H = \sum_{i=1}^{N} p_i^2 / (2 m_i)
    + \sum_{i=1}^{N-1} (K_i / 2) (x_i - x_{i+1})^2
    + \sum_{i=1}^{N} (k_i / 2) x_i^2

In canonical coordinates ordered as

(q_1, ..., q_N, p_1, ..., p_N),

the pseudo-Hessian has block form

Hess = [ H_q    0 ]
       [  0    H_p]

where

H_p = diag(1/m_1, ..., 1/m_N)

and the position block H_q is the symmetric tridiagonal matrix

H_q =
[ K_1 + k_1        -K_1             0              0          ...        0       ]
[ -K_1        K_1 + K_2 + k_2      -K_2            0          ...        0       ]
[  0               -K_2        K_2 + K_3 + k_3    -K_3        ...        0       ]
[  .                 .               .               .           .         .       ]
[  0                ...          -K_{N-2}   K_{N-2}+K_{N-1}+k_{N-1}  -K_{N-1}    ]
[  0                ...             0             -K_{N-1}       K_{N-1}+k_N     ]
"""

import os, sys
import copy
from dataclasses import dataclass

import numpy as np
import numba as nb

from core.utils import symplectic_power_iteration

def random_vector_on_unit_sphere(N, seed = 1):

    rng = np.random.default_rng(seed = seed) 

    random_vec = []

    while len(random_vec) < N:

        test = rng.normal(size = 3)

        norm = np.linalg.norm(test)

        if np.isclose(norm, 1e-5):
            continue

        random_vec.append(test / norm)

    return np.vstack(random_vec)

class DysonLinearPhonon:
    """
    Class for Dyson linear disordered phonon chain
    Args:
        + dimension (tuple of three floats): dimensions of the box that contain the phonon
            chain along the x,y, and z direction
        + 
    """
    def __init__(
        self, 
        dimension,
        N, 
        a,
        spring_constants,
        masses,
        random_seed,
        pinning = None,
        orientation = np.array([1,0,0]),
        dipole_orientation = None
    ):

        assert isinstance(spring_constants, np.ndarray)  
        assert len(spring_constants) == N - 1
        assert np.all(spring_constants >= 0)

        assert isinstance(masses, np.ndarray) 
        assert len(masses) == N
        assert np.all(masses > 0)

        if pinning is None:
            pinning = np.zeros(N, dtype = np.float64)

        assert isinstance(pinning, np.ndarray)
        assert len(pinning) == N
        assert np.all(pinning >= 0)

        assert N > 1, "DysonLinearPhonon requires N > 1"
    
        orientation = np.asarray(orientation, dtype=np.float64)
        if orientation.shape != (3,):
            raise ValueError("orientation must be a length-3 vector")
        orientation_norm = np.linalg.norm(orientation)
        if np.isclose(orientation_norm, 0.0):
            raise ValueError("orientation must be non-zero")
        orientation = orientation / orientation_norm

        Lx, Ly, Lz = dimension
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz

        # center the phonon cube at the center of the space
        center = np.array([Lx, Ly, Lz]) / 2 
        # determine the initial grid point with indices (0, 0, 0)
        coord = center - orientation * N/2 * a
        
        # enumerate all possible indices
        self.sites_idx = np.arange(N)

        self.N = N

        site_offsets = np.array(copy.deepcopy(self.sites_idx), dtype=np.float64)[:, None] * a
        self.sites = coord[None, :] + site_offsets * orientation[None, :]
        if np.any(self.sites < 0) or np.any(self.sites[:, 0] > Lx) or np.any(self.sites[:, 1] > Ly) or np.any(self.sites[:, 2] > Lz):
            raise ValueError(
                "DysonLinearPhonon sites must remain inside the box defined by "
                f"dimension={dimension}; got site coordinate range "
                f"min={self.sites.min(axis=0)}, max={self.sites.max(axis=0)}"
            )
        self.orientation = orientation

        if dipole_orientation is None:
            self.u = random_vector_on_unit_sphere(len(self.sites), seed = random_seed)
        else:
            rng = np.random.default_rng(seed = random_seed)
            self.u = np.zeros((N,3))
            if dipole_orientation == 'x':
                self.u[:,0] = rng.uniform(low = -1, high = 1, size = N)
            elif dipole_orientation == 'y':
                self.u[:,1] = rng.uniform(low = -1, high = 1, size = N)
            elif dipole_orientation == 'z':
                self.u[:,2] = rng.uniform(low = -1, high = 1, size = N)
            else:
                raise Exception("Does not recognize dipole_orientation ", dipole_orientation)

        self.masses = masses
        self.spring_constants = spring_constants
        self.pinning = pinning

    def __len__(self):
        return len(self.sites)

    def _J(self, vec):
        """
        Apply the matrix J with form
        [  0   I ]
        [ -I   0 ]
        to vector. The input is assume to be an array of N vector with shape [N, self.K_dim]
        """
        half_dim = len(self)
        return np.hstack([vec[:, half_dim:], -vec[:, :half_dim]])

    def generate_hessian(self, return_operator = False):

        return generate_hessian(self, return_operator = return_operator)

def generate_hessian(phonon, return_operator):
    if return_operator:
        return HessianOperator(
                spring_constants = phonon.spring_constants,
                masses = phonon.masses,
                pinning = phonon.pinning
                )

    hessian = np.zeros((2 * phonon.N, 2 * phonon.N))

    K = phonon.spring_constants
    k = phonon.pinning

    diagonal = np.hstack([
            [K[0] + k[0]], 
            [K[i - 1] + K[i] + k[i] for i in range(1, len(K))],
            [K[-1] + k[-1]],
            1 / phonon.masses,
        ])

    np.fill_diagonal(hessian, diagonal)

    for i in range(1, len(K) + 1):

        hessian[i,i-1] = -K[i-1]
        hessian[i-1,i] = -K[i-1]

    return hessian

@dataclass
class HessianOperator:
    spring_constants : np.ndarray
    masses          : np.ndarray
    pinning         : np.ndarray

    def __post_init__(self):

        assert len(self.spring_constants) == len(self.masses) - 1
        assert len(self.pinning) == len(self.masses)
        self.N = len(self.masses)

    def _J(self, vec):
        half_dim = self.N
        return np.hstack([vec[:, half_dim:], -vec[:, :half_dim]])

    def vecdot(self, vec):
        vec = np.asarray(vec)

        if vec.ndim != 2:
            raise ValueError("vec must be a 2D batch array")
        if vec.shape[1] != self.N * 2:
            raise ValueError(
                f"vec has unexpected width {vec.shape[1]} for operator dimension {2 * self.N}"
            )

        q = vec[:, : self.N]
        p = vec[:, self.N :]

        result = np.zeros(vec.shape, dtype=np.result_type(vec.dtype, np.float64))
        result_q = result[:, : self.N]
        result_p = result[:, self.N :]

        result_q += self.pinning[None, :] * q
        result_q[:, :-1] += self.spring_constants[None, :] * (q[:, :-1] - q[:, 1:])
        result_q[:, 1:] += self.spring_constants[None, :] * (q[:, 1:] - q[:, :-1])
        result_p += (1.0 / self.masses)[None, :] * p

        return result

    def compute_Emax(self):
        vec = np.random.normal(size=(2 * self.N))
        return symplectic_power_iteration(self, vec)
