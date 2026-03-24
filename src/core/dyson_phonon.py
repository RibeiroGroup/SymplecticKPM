"""
Class for representing Dyson's disordered linear phonon chain with Hamiltonian

H = \sum_{i=1}^{N} p_i^2 / (2 m_i)
    + \sum_{i=1}^{N-1} (K_i / 2) (x_i - x_{i+1})^2

In canonical coordinates ordered as

(q_1, ..., q_N, p_1, ..., p_N),

the pseudo-Hessian has block form

Hess = [ H_q    0 ]
       [  0    H_p]

where

H_p = diag(1/m_1, ..., 1/m_N)

and the position block H_q is the symmetric tridiagonal matrix

H_q =
[ K_1          -K_1          0            0        ...         0      ]
[ -K_1     K_1 + K_2        -K_2          0        ...         0      ]
[  0           -K_2     K_2 + K_3       -K_3      ...         0      ]
[  .             .            .            .        .          .      ]
[  0            ...       -K_{N-2}   K_{N-2}+K_{N-1}   -K_{N-1}      ]
[  0            ...          0          -K_{N-1}      K_{N-1}        ]
"""

import os, sys
import copy
from dataclasses import dataclass

import numpy as np
import numba as nb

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
    def __init__(
        self, 
        dimension,
        N, a,
        spring_constant_range,
        mass_range,
        random_seed
    ):

        assert isinstance(spring_constant_range, list) and len(spring_constant_range) == 2

        assert isinstance(mass_range, list) and len(mass_range) == 2
        assert N > 1, "DysonLinearPhonon requires N > 1"
    
        Lx, Ly, Lz = dimension
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz

        # center the phonon cube at the center of the space
        center = np.array([Lx, Ly, Lz]) / 2 
        # determine the initial grid point with indices (0, 0, 0)
        coord = center - np.array([N/2, 0, 0]) * a
        
        # enumerate all possible indices
        self.sites_idx = np.arange(N)

        self.N = N

        x_sites = np.array(copy.deepcopy(self.sites_idx), dtype=np.float64)
        x_sites = coord[0] + x_sites * a

        self.sites = np.zeros((N, 3), dtype=np.float64)
        self.sites[:, 0] = x_sites
        self.sites[:, 1] = coord[1]
        self.sites[:, 2] = coord[2]

        self.u = random_vector_on_unit_sphere(len(self.sites), seed = random_seed)
        
        rng = np.random.default_rng(seed = random_seed + 1)

        self.spring_constant = rng.uniform(*spring_constant_range, size = len(self.sites) - 1)

        self.masses = rng.uniform(*mass_range, size = len(self.sites))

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
                spring_constant = phonon.spring_constant,
                masses = phonon.masses
                )

    hessian = np.zeros((2 * phonon.N, 2 * phonon.N))

    K = phonon.spring_constant

    diagonal = np.hstack([
            [K[0]], 
            [K[i - 1] + K[i] for i in range(1, len(K))],
            [K[-1]],
            1 / phonon.masses,
        ])

    np.fill_diagonal(hessian, diagonal)

    for i in range(1, len(K) + 1):

        hessian[i,i-1] = -K[i-1]
        hessian[i-1,i] = -K[i-1]

    return hessian

@dataclass
class HessianOperator:
    spring_constant : np.ndarray
    masses          : np.ndarray

    def __post_init__(self):

        assert len(self.spring_constant) == len(self.masses) - 1
        self.N = len(self.masses)

    def vecdot(self, vec):

        assert len(vec.shape) == 2
        assert vec.shape[1] == self.N * 2

        return _nn_vecdot(
                vec, 
                K = self.spring_constant, 
                N = self.N, 
                M = self.masses
                ) 

@nb.jit(cache = True)
def _nn_vecdot(vec, K, N, M):
    return_vec = np.zeros(vec.shape)

    for i in range(N):

        if i != 0:
            return_vec[:,i] += K[i-1] * vec[:, i]
            return_vec[:,i] += - K[i-1] * vec[:,i-1]

        if i != len(K):
            return_vec[:,i] += K[i] * vec[:, i]
            return_vec[:,i] += - K[i] * vec[:,i+1]

        return_vec[:, i + N] += (1 / M[i]) * vec[:, i + N]

    return return_vec
