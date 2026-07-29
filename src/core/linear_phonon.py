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

import numpy as np

from scipy.sparse.linalg import LinearOperator

try:
    from cupyx.scipy.sparse.linalg import LinearOperator as CuPyLinearOperator
except ImportError:  # pragma: no cover - cupy is optional
    CuPyLinearOperator = None


class BasePhonon:
    r"""
    Base Phonon class.

    Parameters:
    -----------
    Lx, Ly, Lz : floats
        Dimension of the simulation box along the x,y, and z directions.
    random_seed : int:
        Random seed.

    Attributes:
    -----------
    Lx, Ly, Lz : floats
        dimensions
    masses : float
        Masses of the atoms in the phonon chain.
    rng : np.random,default_rng
        Random Number Generators
    """
    def __init__(self, Lx, Ly, Lz, random_seed):

        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.masses = None

        self.rng = np.random.default_rng(seed = random_seed) 

    def __len__(self):
        """
        Get the number of atoms in the phonon structure.
        """
        if self.masses is None:
            raise NotImplementedError
        return len(self.masses)

    def _process_array_data(self, data, data_len) -> np.ndarray:
        """
        Helper function for asserting 
        """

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
        
    def _sampling_spring_constants_from_gamma(self, alpha, theta, n_bonds):

        return self.rng.gamma(shape=alpha, scale=theta, size=n_bonds)
    
    def _random_vector_on_unit_sphere(self,N, size = 3, pad_to = 3):
        """
        
        """

        random_vec = []

        assert size >= 2

        while len(random_vec) < N:

            test = self.rng.normal(size = size)

            norm = np.linalg.norm(test)

            if np.isclose(norm, 1e-5):
                continue

            random_vec.append(test / norm)

        random_vec = np.vstack(random_vec)
        if pad_to > size:
            random_vec = np.pad(
                random_vec, 
                ((0,0), (0,pad_to - size)), 
                'constant', 
                constant_values=0
                )

        return random_vec
    
    def _process_spring_constants(self, N, spring_constants, n_bonds = None):
        if n_bonds is None:
            n_bonds = N - 1

        if isinstance(spring_constants, dict):
            assert "theta" in spring_constants and "alpha" in spring_constants
            spring_constants = self._sampling_spring_constants_from_gamma(
                alpha = spring_constants['alpha'],
                theta = spring_constants['theta'],
                n_bonds = n_bonds
            )
        
        spring_constants = self._process_array_data(spring_constants, n_bonds)

        return spring_constants

class LinearPhononChain(BasePhonon):
    """
    Class for a Dyson linear disordered phonon chain along the z direction.

    Parameters:
    -----------
    Lx, Ly, Lz : floats
        Dimensions of the simulation box along the x, y, and z directions.
    N : int 
        Number of atoms in the linear phonon chain.
    a : float  
        Spacing between neighboring atoms in the chain. 
    spring_constants : float, np.ndarray or dict
        Nearest-neighbor spring constants. Options:
        - float: the spring constants are uniformly the provided values
        - dictionary with ket "alpha" and "theta"
    masses : float or np.ndarray
        Atomic masses. A float is broadcast to all atoms; an array must have length N.
    random_seed : int
        Seed used for spring sampling and dipole orientations.
    pinning : float or np.ndarray
        On-site pinning constants. A float is broadcast to all atoms; an array must have 
        length N.
    padding : float
        The total distance reserved between the physical chain and the two edges
        of the box in z-direction.
    xy_positons : tuple (float, float)
        The x and y coordinate of the chain
    xy_dipole : bool 
        Whether to 
    """
    def __init__(
        self, 
        Lx, 
        Ly, 
        Lz,
        N, 
        spring_constants,
        pinning,
        masses,
        random_seed,
        xy_dipole = True,
        padding = 0,
        xy_position = None,
    ):
        
        super().__init__(Lx, Ly, Lz, random_seed)

        assert N > 1, "DysonLinearPhonon requires N > 1"

        self.spring_constants = self._process_spring_constants(N, spring_constants)

        self.masses = self._process_array_data(masses, N)
        self.pinning = self._process_array_data(pinning, N)

        self.atom_indices = np.arange(1, N + 1, 1)

        if xy_position is None:
            self.Rxy = np.array([Lx / 2, Ly / 2])
        else:
            assert isinstance(xy_position, np.ndarray) and len(xy_position) == 2
            self.Rxy = xy_position

        self.atoms_spacing = (Lz - padding) / (N + 1)

        self.Rz = self.atom_indices * self.atoms_spacing

        self.u = np.zeros((N, 3))
        
        if xy_dipole:
            self.u[:, :] = self._random_vector_on_unit_sphere(
                N, size = 2, pad_to = 3
                )
        else:
            self.u[:, :] = self._random_vector_on_unit_sphere(
                N, size = 3, pad_to = 3
                )

    def atom_positions(self):
        Rxy = np.tile(self.Rxy[None, :],(len(self.Rz), 1))
        Rz = self.Rz[:, None]
        return np.hstack([Rxy, Rz])

    def get_hessian(self, form, dtype = np.complex64, backend = "numpy"):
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
                dtype = dtype,
                backend = backend,
            )
        raise ValueError(f"Unsupported Hessian form: {form}")
    
def generate_hessian_matrix(
        spring_constants, 
        masses, 
        pinning, 
        dtype = np.complex64
        ):

    assert len(pinning) == len(masses) and len(spring_constants) == len(masses) - 1

    N_half = len(masses)

    hessian = np.zeros((2 * N_half, 2 * N_half))

    K = spring_constants
    k = pinning

    # Note: The i-th element of the diagonal is K[i] + K[i-1]
    # Hence, it can be constructed by: for i in 0 -> N-1 (note K array only has N-1)
    # add D[i] += K[i], D[i+1] += K[i]

    diagonal = np.hstack([
            [K[0] + k[0]], 
            [K[i - 1] + K[i] + k[i] for i in range(1, len(K))],
            [K[-1] + k[-1]],
            1 / masses,
        ])

    np.fill_diagonal(hessian, diagonal)

    # similar here: for i in 0, N-1
    # H[i, i+1] -= K[i] , ...similarly

    for i in range(1, len(K) + 1):

        hessian[i,i-1] = -K[i-1]
        hessian[i-1,i] = -K[i-1]

    return np.asarray(hessian, dtype = dtype)


class LinearPhononChainHessianMixin:
    def _init_linear_chain_data(self, spring_constants, pinning, masses):
        xp = self.xp
        spring_constants = xp.asarray(spring_constants)
        pinning = xp.asarray(pinning)
        masses = xp.asarray(masses)

        if len(pinning) != len(masses) or len(spring_constants) != len(masses) - 1:
            raise ValueError(
                "pinning and masses must have the same length, and "
                "spring_constants must have length len(masses) - 1"
            )

        self.N_half = len(masses)
        self.pinning = pinning
        self.masses = masses
        self.spring_constants = spring_constants

    def _matvec(self, x):
        x = self.xp.asarray(x)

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
        X = self.xp.asarray(X)

        q = X[: self.N_half, :]
        p = X[self.N_half :, :]

        result = self.xp.zeros(X.shape, dtype=self.dtype)
        result_q = result[: self.N_half, :]
        result_p = result[self.N_half :, :]

        result_q += self.pinning[:, None] * q
        result_q[:-1, :] += self.spring_constants[:, None] * (q[:-1, :] - q[1:, :])
        result_q[1:, :] += self.spring_constants[:, None] * (q[1:, :] - q[:-1, :])
        result_p += (1.0 / self.masses)[:, None] * p

        return result

    def _rmatvec(self, x):
        return self._matvec(x)

    def _rmatmat(self, X):
        return self._matmat(X)

class LinearPhononChainHessianCPU(LinearPhononChainHessianMixin, LinearOperator):
    def __init__(
            self, 
            spring_constants : np.ndarray, 
            pinning : np.ndarray, 
            masses : np.ndarray,
            dtype = np.complex64
            ):

        self.xp = np
        self._init_linear_chain_data(spring_constants, pinning, masses)
        self.dtype = dtype

        super().__init__(
            shape = (2 * self.N_half, 2 * self.N_half), 
            dtype = dtype
            )


class LinearPhononChainHessianGPU(LinearPhononChainHessianMixin, CuPyLinearOperator if CuPyLinearOperator is not None else LinearOperator):
    def __init__(
            self,
            spring_constants : np.ndarray,
            pinning : np.ndarray,
            masses : np.ndarray,
            dtype = np.complex64
            ):
        if CuPyLinearOperator is None:
            raise ImportError("cupy/cupyx is required for LinearPhononChainHessianGPU")

        import cupy as cp

        self.xp = cp
        self._init_linear_chain_data(spring_constants, pinning, masses)
        self.dtype = dtype

        super().__init__(
            shape=(2 * self.N_half, 2 * self.N_half),
            dtype=dtype,
        )


def LinearPhononChainHessian(
        spring_constants : np.ndarray,
        pinning : np.ndarray,
        masses : np.ndarray,
        dtype = np.complex64,
        backend = "numpy",
        ):
    if backend == "numpy":
        return LinearPhononChainHessianCPU(
            spring_constants=spring_constants,
            pinning=pinning,
            masses=masses,
            dtype=dtype,
        )
    if backend == "cupy":
        return LinearPhononChainHessianGPU(
            spring_constants=spring_constants,
            pinning=pinning,
            masses=masses,
            dtype=dtype,
        )
    raise ValueError("backend must be either 'numpy' or 'cupy'")
