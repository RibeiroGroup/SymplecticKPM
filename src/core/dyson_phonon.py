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

def _random_vector_on_unit_sphere(rng, N):

    random_vec = []

    while len(random_vec) < N:

        test = rng.normal(size = 3)

        norm = np.linalg.norm(test)

        if np.isclose(norm, 1e-5):
            continue

        random_vec.append(test / norm)

    return np.vstack(random_vec)

def _sampling_spring_constants_from_gamma(rng, alpha, theta, n_bonds):

    return rng.gamma(shape=alpha, scale=theta, size=n_bonds)

def convert_freq_to_spring_const(freq_au, mass = 1):
    return mass * freq_au**2

class LinearPhononChain:
    """
    Class for a Dyson linear disordered phonon chain.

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
        dimension,
        N, 
        a,
        spring_constants,
        masses,
        random_seed,
        pinning = 0.0,
        orientation = np.array([1,0,0])
    ):

        assert N > 1, "DysonLinearPhonon requires N > 1"
        self.N = N

        rng = np.random.default_rng(seed = random_seed) 

        if np.isscalar(spring_constants):
            spring_constants = np.ones(N - 1) * spring_constants
        elif isinstance(spring_constants, dict):
            assert "theta" in spring_constants and "alpha" in spring_constants
            spring_constants = _sampling_spring_constants_from_gamma(
                rng = rng,
                alpha = spring_constants['alpha'],
                theta = spring_constants['theta'],
                n_bonds = N - 1
            )
        else:
            spring_constants = np.asarray(spring_constants, dtype=np.float64)
        assert len(spring_constants) == N - 1 and np.all(spring_constants >= 0)
        self.spring_constants = spring_constants

        self.masses = masses * np.ones(N) if np.isscalar(masses) else np.asarray(masses, dtype=np.float64)
        assert isinstance(self.masses, np.ndarray) and len(self.masses) == N and np.all(self.masses > 0)

        self.pinning = pinning * np.ones(N) if np.isscalar(pinning) else np.asarray(pinning, dtype=np.float64)
        assert isinstance(self.pinning, np.ndarray) and len(self.pinning) == N and np.all(self.pinning >= 0)

        orientation = np.asarray(orientation, dtype=np.float64)
        if orientation.shape != (3,):
            raise ValueError("orientation must be a length-3 vector")
        orientation_norm = np.linalg.norm(orientation)
        if np.isclose(orientation_norm, 0.0):
            raise ValueError("orientation must be non-zero")
        orientation = orientation / orientation_norm

        assert len(dimension) == 3
        self.Lx, self.Ly, self.Lz = dimension

        # center the phonon cube at the center of the space
        center = np.array([self.Lx, self.Ly, self.Lz]) / 2 
        # determine the initial grid point with indices (0, 0, 0)
        coord = center - orientation * N/2 * a
        
        # enumerate all possible indices
        self.sites_idx = np.arange(N)

        site_offsets = np.array(copy.deepcopy(self.sites_idx), dtype=np.float64)[:, None] * a
        self.sites = coord[None, :] + site_offsets * orientation[None, :]
        if np.any(self.sites < 0) or np.any(self.sites[:, 0] > self.Lx) \
            or np.any(self.sites[:, 1] > self.Ly) or np.any(self.sites[:, 2] > self.Lz):

            """
            Verify that all the atoms in the phonon chain is inside the simulations box.
            """

            raise ValueError(
                "DysonLinearPhonon sites must remain inside the box defined by "
                f"dimension={dimension}; got site coordinate range "
                f"min={self.sites.min(axis=0)}, max={self.sites.max(axis=0)}"
            )
        
        self.orientation = orientation

        self.u = _random_vector_on_unit_sphere(
            rng = rng,
            N = len(self.sites)
            )
        
    def __len__(self):
        return len(self.sites)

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

class LinearPhononChainHessian(LinearOperator):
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
