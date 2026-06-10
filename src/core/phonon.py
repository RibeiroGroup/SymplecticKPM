r"""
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

import copy

import numpy as np

from scipy.sparse.linalg import LinearOperator

def _random_vector_on_unit_sphere(rng, N, size = 3, pad_to = 3):

    random_vec = []

    assert size >= 2

    while len(random_vec) < N:

        test = rng.normal(size = size)

        norm = np.linalg.norm(test)

        if np.isclose(norm, 1e-5):
            continue

        random_vec.append(test / norm)

    random_vec = np.vstack(random_vec)
    if pad_to > size:
        random_vec = np.pad(random_vec,((0,0), (0,pad_to - size)), 'constant', constant_values=0)

    return random_vec

def _sampling_spring_constants_from_gamma(rng, alpha, theta, n_bonds):

    return rng.gamma(shape=alpha, scale=theta, size=n_bonds)

class BasePhonon:
    def __init__(self, Lx, Ly, Lz,):

        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.masses = None

    def __len__(self):
        if self.masses is None:
            raise NotImplementedError
        return len(self.masses)

class LinearPhononChain(BasePhonon):
    """
    Class for a Dyson linear disordered phonon chain. The chain will lay along
    the z-axis, meaning that all atoms will have the same x,y coordinates, and 
    varied z.

    Args:
        dimension (tuple of three floats): Dimensions of the simulation box along
            the x, y, and z directions.
        N (int): Number of atoms in the linear phonon chain.
        a (float): Spacing between neighboring atoms in the chain.
        spring_constants (float, np.ndarray, or dict): Nearest-neighbor spring
            constants. A float is broadcast to every bond, an array must have
            length N - 1, and a dict must provide gamma-distribution parameters
            "alpha" and "theta".
        masses (float or np.ndarray): Atomic masses. A float is broadcast to all
            atoms; an array must have length N.
        random_seed (int): Seed used for spring sampling and dipole orientations.
        pinning (float or np.ndarray): On-site pinning constants. A float is
            broadcast to all atoms; an array must have length N.
        orientation (np.ndarray): Length-3 vector giving the chain direction in
            the simulation box. The vector is normalized internally.
    """
    def __init__(
        self, 
        Lx, 
        Ly, 
        Lz,
        N, 
        spring_constants,
        masses,
        random_seed,
        xy_dipole = True,
        padding = 0,
        xy_position = None,
        pinning = 0.0
    ):
        
        super().__init__(Lx, Ly, Lz)

        assert N > 1, "DysonLinearPhonon requires N > 1"

        rng = np.random.default_rng(seed = random_seed) 

        if isinstance(spring_constants, dict):
            assert "theta" in spring_constants and "alpha" in spring_constants
            spring_constants = _sampling_spring_constants_from_gamma(
                rng = rng,
                alpha = spring_constants['alpha'],
                theta = spring_constants['theta'],
                n_bonds = N - 1
            )
        
        self.spring_constants = self._process_array_data(spring_constants, N - 1)
        self.masses = self._process_array_data(masses, N)
        self.pinning = self._process_array_data(pinning, N)

        N_padded = N+2

        self.atom_indices = np.arange(0, N_padded, 1)

        if xy_position is None:
            self.Rxy = np.array([Lx / 2, Ly / 2])
        else:
            assert isinstance(xy_position, np.ndarray) and len(xy_position) == 2
            self.Rxy = xy_position

        self.atoms_spacing = (Lz - padding) / (N + 1)

        self.Rz = np.zeros(N_padded)
        self.Rz[1:-1] = self.atom_indices[1:-1] * self.atoms_spacing
        self.Rz[-1] = Lz

        self.u = np.zeros((N+2, 3))
        
        if xy_dipole:
            self.u[1:-1, :] = _random_vector_on_unit_sphere(rng, N, size = 2, pad_to = 3)
        else:
            self.u[1:-1, :] = _random_vector_on_unit_sphere(rng, N, size = 3, pad_to = 3)

    def atom_positions(self):
        Rxy = np.tile(self.Rxy[None, :],(len(self.Rz), 1))
        Rz = self.Rz[:, None]
        return np.hstack([Rxy, Rz])

    def _process_array_data(self, data, data_len) -> np.ndarray:

        if isinstance(data, float) or isinstance(data, int):
            assert data >= 0
            return np.asarray(np.tile(np.array([data]), data_len))
        
        elif isinstance(data, np.ndarray):
            assert len(data) == data_len and np.all(data >= 0)
            return np.asarray(data)
        
        elif isinstance(data, list):
            return self._process_array_data(np.asarray(data), data_len)

        else:
            raise Exception

    def get_hessian(self, form, dtype = np.complex64):
        if form == 'matrix':
            return generate_hessian_matrix(
                spring_constants = self.spring_constants,
                masses = self.masses,
                pinning = self.pinning,
                dtype = dtype
                )
        elif form == 'operator':
            return LinearPhononChainHessian(
                spring_constants = self.spring_constants,
                masses = self.masses,
                pinning = self.pinning,
                dtype = dtype
            )
        raise ValueError(f"Unsupported Hessian form: {form}")

def generate_hessian_matrix(spring_constants, masses, pinning, dtype = np.complex64):

    assert len(pinning) == len(masses) and len(spring_constants) == len(masses) - 1

    N_half = len(masses)

    hessian = np.zeros((2 * N_half, 2 * N_half))

    K = spring_constants
    k = pinning

    diagonal = np.hstack([
            [K[0] + k[0]], 
            [K[i - 1] + K[i] + k[i] for i in range(1, len(K))],
            [K[-1] + k[-1]],
            1 / masses,
        ])

    np.fill_diagonal(hessian, diagonal)

    for i in range(1, len(K) + 1):

        hessian[i,i-1] = -K[i-1]
        hessian[i-1,i] = -K[i-1]

    return np.asarray(hessian, dtype = dtype)

class BasePhononHessian(LinearOperator):
    def __init__(self, dtype, shape):
        super().__init__(dtype, shape)

class LinearPhononChainHessian(BasePhononHessian):
    def __init__(
            self, 
            spring_constants : np.ndarray, 
            pinning : np.ndarray, 
            masses : np.ndarray,
            dtype = np.complex64
            ):

        assert len(pinning) == len(masses) and len(spring_constants) == len(masses) - 1

        self.N_half = len(masses)

        self.pinning = pinning
        self.masses = masses
        self.spring_constants = spring_constants
        self.dtype = dtype

        super().__init__(
            shape = (2 * self.N_half, 2 * self.N_half), 
            dtype = dtype
            )
        
    def _matvec(self, x):

        x = np.asarray(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError(
                "LinearPhononChainHessian._matvec expects a one-dimensional "
                f"vector or a single-column vector, got shape {x.shape}."
            )
        if x.shape[0] != self.shape[1]:
            raise ValueError(
                "LinearPhononChainHessian._matvec received a vector with "
                f"incompatible length {x.shape[0]}; expected {self.shape[1]}."
            )

        result = self._matmat(x[:, None])[:, 0]
        if input_was_column:
            return result[:, None]
        return result
    
    def _matmat(self, X):
        X = np.asarray(X)

        q = X[: self.N_half, :]
        p = X[self.N_half :, :]

        result = np.zeros(X.shape, dtype=self.dtype)
        result_q = result[: self.N_half, :]
        result_p = result[self.N_half :, :]

        result_q += self.pinning[:, None] * q
        result_q[:-1, :] += self.spring_constants[:, None] * (q[:-1, :] - q[ 1:, :])
        result_q[1 :, :] += self.spring_constants[:, None] * (q[ 1:, :] - q[:-1, :])
        result_p += (1.0 / self.masses)[:, None] * p

        return result
    
    def _rmatvec(self, x):
        return self._matvec(x)

    def _rmatmat(self, X):
        return self._matmat(X)
