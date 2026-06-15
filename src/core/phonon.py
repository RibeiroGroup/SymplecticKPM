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
        The total distance from the chain to the two edges of the box. This mean that
        half of this value will be the distance of one edge of the chain to the edge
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
            self.u[1:-1, :] = self._random_vector_on_unit_sphere(
                N, size = 2, pad_to = 3
                )
        else:
            self.u[1:-1, :] = self._random_vector_on_unit_sphere(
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
    
class BundleLinearPhononChain2D(BasePhonon):
    def __init__(
            self,
            Lx, 
            Ly, 
            Lz,
            N, 
            N_bundle,
            bundle_direction,
            spring_constants,
            pinning,
            masses,
            random_seed,
            xy_dipole = True,
            padding = 0,
            inter_chain_spring_constants = None,
            ):
        
        super().__init__(
            Lx=Lx, 
            Ly=Ly, 
            Lz=Lz,
            random_seed=random_seed,
        )

        if N_bundle < 1:
            raise ValueError("N_bundle must be positive")
        if bundle_direction not in ("x", "y"):
            raise ValueError("bundle_direction must be either 'x' or 'y'")

        linear_chain_kwargs = {
            'Lx':Lx, 'Ly':Ly, 'Lz':Lz, 'N':N, 'spring_constants':spring_constants,
            'masses':masses, 'xy_dipole':xy_dipole, 'padding':padding,
            'pinning':pinning
        }

        center_xy = np.array([Lx / 2, Ly / 2], dtype=float)
        direction_idx = {'x':0, 'y':1}[bundle_direction]
        chain_offsets = np.arange(N_bundle, dtype=float) - (N_bundle - 1) / 2

        self.chains = []

        for i, offset in enumerate(chain_offsets):
            xy_coord = center_xy.copy()
            atoms_spacing = (Lz - padding) / (N + 1)
            xy_coord[direction_idx] += offset * atoms_spacing
            chain = LinearPhononChain(
                random_seed=random_seed + i,
                xy_position=xy_coord,
                **linear_chain_kwargs
            )
            self.chains.append(chain)

        self.N_chain = N
        self.N_bundle = N_bundle
        self.bundle_direction = bundle_direction
        self.atoms_spacing = self.chains[0].atoms_spacing
        self.bundle_spacing = self.atoms_spacing

        self.spring_constants = np.vstack(
            [chain.spring_constants for chain in self.chains]
        )
        self.masses = np.hstack([chain.masses for chain in self.chains])
        self.pinning = np.hstack([chain.pinning for chain in self.chains])
        self.u = np.vstack([chain.u[1:-1, :] for chain in self.chains])
        self.R = np.vstack([chain.atom_positions()[1:-1, :] for chain in self.chains])

        if inter_chain_spring_constants is None:
            if isinstance(spring_constants, (np.ndarray, list)):
                raise ValueError(
                    "inter_chain_spring_constants must be provided when "
                    "spring_constants is an array; intra-chain springs have "
                    "N - 1 bonds, but inter-chain springs need N bonds."
                )
            inter_chain_spring_constants = spring_constants

        if N_bundle == 1:
            self.inter_chains_spring_constants = np.empty((0, N))
        else:
            inter_chain_spring_constants_array = np.asarray(inter_chain_spring_constants)
            if (
                inter_chain_spring_constants_array.ndim == 2
                and inter_chain_spring_constants_array.shape == (N_bundle - 1, N)
            ):
                self.inter_chains_spring_constants = inter_chain_spring_constants_array
            else:
                self.inter_chains_spring_constants = np.vstack(
                    [
                        self._process_spring_constants(
                            N,
                            inter_chain_spring_constants,
                            n_bonds=N,
                        )
                        for _ in range(N_bundle - 1)
                    ]
                )

    def atom_positions(self):
        return self.R.copy()

    def get_hessian(self, form, dtype = np.complex64, backend = "numpy"):
        if form == 'matrix':
            return generate_bundle_hessian_matrix(
                intra_chain_spring_constants=self.spring_constants,
                inter_chain_spring_constants=self.inter_chains_spring_constants,
                masses=self.masses,
                pinning=self.pinning,
                dtype=dtype,
            )
        elif form == 'operator':
            return BundlePhononChainHessian(
                intra_chain_spring_constants=self.spring_constants,
                inter_chain_spring_constants=self.inter_chains_spring_constants,
                masses=self.masses,
                pinning=self.pinning,
                dtype=dtype,
                backend=backend,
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


def generate_bundle_hessian_matrix(
        intra_chain_spring_constants,
        inter_chain_spring_constants,
        masses,
        pinning,
        dtype = np.complex64,
        ):

    intra_chain_spring_constants = np.asarray(intra_chain_spring_constants)
    inter_chain_spring_constants = np.asarray(inter_chain_spring_constants)
    
    masses = np.asarray(masses)
    pinning = np.asarray(pinning)

    if intra_chain_spring_constants.ndim != 2:
        raise ValueError("intra_chain_spring_constants must have shape (N_bundle, N - 1)")
    N_bundle, n_intra_bonds = intra_chain_spring_constants.shape
    N_chain = n_intra_bonds + 1
    N_half = N_bundle * N_chain

    if inter_chain_spring_constants.shape != (N_bundle - 1, N_chain):
        raise ValueError("inter_chain_spring_constants must have shape (N_bundle - 1, N)")
    if masses.shape != (N_half,) or pinning.shape != (N_half,):
        raise ValueError("masses and pinning must have shape (N_bundle * N,)")

    hessian = np.zeros((2 * N_half, 2 * N_half), dtype=dtype)
    q_block = hessian[:N_half, :N_half]
    p_block = hessian[N_half:, N_half:]

    np.fill_diagonal(q_block, pinning)
    np.fill_diagonal(p_block, 1.0 / masses)

    for chain_idx in range(N_bundle):
        offset = chain_idx * N_chain
        for site_idx, spring_constant in enumerate(intra_chain_spring_constants[chain_idx]):
            _add_spring_to_q_block(
                q_block,
                offset + site_idx,
                offset + site_idx + 1,
                spring_constant,
            )

    for chain_idx in range(N_bundle - 1):
        offset_lower = chain_idx * N_chain
        offset_upper = (chain_idx + 1) * N_chain
        for site_idx, spring_constant in enumerate(inter_chain_spring_constants[chain_idx]):
            _add_spring_to_q_block(
                q_block,
                offset_lower + site_idx,
                offset_upper + site_idx,
                spring_constant,
            )

    return hessian


def _add_spring_to_q_block(q_block, index_i, index_j, spring_constant):
    q_block[index_i, index_i] += spring_constant
    q_block[index_j, index_j] += spring_constant
    q_block[index_i, index_j] -= spring_constant
    q_block[index_j, index_i] -= spring_constant

class BasePhononHessian(LinearOperator):
    def __init__(self, dtype, shape):
        self.xp = np
        super().__init__(dtype=dtype, shape=shape)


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


class BundlePhononChainHessianMixin:
    def _init_bundle_data(
            self,
            intra_chain_spring_constants,
            inter_chain_spring_constants,
            pinning,
            masses,
            ):
        xp = self.xp
        intra_chain_spring_constants = xp.asarray(intra_chain_spring_constants)
        inter_chain_spring_constants = xp.asarray(inter_chain_spring_constants)
        pinning = xp.asarray(pinning)
        masses = xp.asarray(masses)

        if intra_chain_spring_constants.ndim != 2:
            raise ValueError("intra_chain_spring_constants must have shape (N_bundle, N - 1)")

        self.N_bundle, n_intra_bonds = intra_chain_spring_constants.shape
        self.N_chain = n_intra_bonds + 1
        self.N_half = self.N_bundle * self.N_chain

        if inter_chain_spring_constants.shape != (self.N_bundle - 1, self.N_chain):
            raise ValueError("inter_chain_spring_constants must have shape (N_bundle - 1, N)")
        if masses.shape != (self.N_half,) or pinning.shape != (self.N_half,):
            raise ValueError("masses and pinning must have shape (N_bundle * N,)")

        self.intra_chain_spring_constants = intra_chain_spring_constants
        self.inter_chain_spring_constants = inter_chain_spring_constants
        self.pinning = pinning.reshape(self.N_bundle, self.N_chain)
        self.masses = masses.reshape(self.N_bundle, self.N_chain)

    def _matvec(self, x):
        x = self.xp.asarray(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError(
                "BundlePhononChainHessian._matvec expects a one-dimensional "
                f"vector or a single-column vector, got shape {x.shape}."
            )
        if x.shape[0] != self.shape[1]:
            raise ValueError(
                "BundlePhononChainHessian._matvec received a vector with "
                f"incompatible length {x.shape[0]}; expected {self.shape[1]}."
            )

        result = self._matmat(x[:, None])[:, 0]
        if input_was_column:
            return result[:, None]
        return result

    def _matmat(self, X):
        """
        q_(Chain#1, atom#1)
        q_(Chain#1, atom#2)
        """
        X = self.xp.asarray(X)
        if X.ndim != 2:
            raise ValueError(
                "BundlePhononChainHessian._matmat expects a 2D array, "
                f"got shape {X.shape}."
            )
        if X.shape[0] != self.shape[1]:
            raise ValueError(
                "BundlePhononChainHessian._matmat received an array with "
                f"incompatible row count {X.shape[0]}; expected {self.shape[1]}."
            )

        nvecs = X.shape[1]
        q = X[: self.N_half, :].reshape(self.N_bundle, self.N_chain, nvecs)
        p = X[self.N_half :, :].reshape(self.N_bundle, self.N_chain, nvecs)

        result_q = self.pinning[:, :, None] * q
        result_p = (1.0 / self.masses)[:, :, None] * p

        intra = self.intra_chain_spring_constants[:, :, None]
        result_q[:, :-1, :] += intra * (q[:, :-1, :] - q[:, 1:, :])
        result_q[:, 1:, :] += intra * (q[:, 1:, :] - q[:, :-1, :])

        if self.N_bundle > 1:
            inter = self.inter_chain_spring_constants[:, :, None]
            result_q[:-1, :, :] += inter * (q[:-1, :, :] - q[1:, :, :])
            result_q[1:, :, :] += inter * (q[1:, :, :] - q[:-1, :, :])

        return self.xp.vstack([
            result_q.reshape(self.N_half, nvecs),
            result_p.reshape(self.N_half, nvecs),
        ]).astype(self.dtype, copy=False)

    def _rmatvec(self, x):
        return self._matvec(x)

    def _rmatmat(self, X):
        return self._matmat(X)


class BundlePhononChainHessianCPU(BundlePhononChainHessianMixin, LinearOperator):
    def __init__(
            self,
            intra_chain_spring_constants : np.ndarray,
            inter_chain_spring_constants : np.ndarray,
            pinning : np.ndarray,
            masses : np.ndarray,
            dtype = np.complex64
            ):
        self.xp = np
        self._init_bundle_data(
            intra_chain_spring_constants,
            inter_chain_spring_constants,
            pinning,
            masses,
        )
        self.dtype = dtype

        super().__init__(
            shape=(2 * self.N_half, 2 * self.N_half),
            dtype=dtype,
        )


class BundlePhononChainHessianGPU(BundlePhononChainHessianMixin, CuPyLinearOperator if CuPyLinearOperator is not None else LinearOperator):
    def __init__(
            self,
            intra_chain_spring_constants : np.ndarray,
            inter_chain_spring_constants : np.ndarray,
            pinning : np.ndarray,
            masses : np.ndarray,
            dtype = np.complex64
            ):
        if CuPyLinearOperator is None:
            raise ImportError("cupy/cupyx is required for BundlePhononChainHessianGPU")

        import cupy as cp

        self.xp = cp
        self._init_bundle_data(
            intra_chain_spring_constants,
            inter_chain_spring_constants,
            pinning,
            masses,
        )
        self.dtype = dtype

        super().__init__(
            shape=(2 * self.N_half, 2 * self.N_half),
            dtype=dtype,
        )


def BundlePhononChainHessian(
        intra_chain_spring_constants : np.ndarray,
        inter_chain_spring_constants : np.ndarray,
        pinning : np.ndarray,
        masses : np.ndarray,
        dtype = np.complex64,
        backend = "numpy",
        ):
    if backend == "numpy":
        return BundlePhononChainHessianCPU(
            intra_chain_spring_constants=intra_chain_spring_constants,
            inter_chain_spring_constants=inter_chain_spring_constants,
            pinning=pinning,
            masses=masses,
            dtype=dtype,
        )
    if backend == "cupy":
        return BundlePhononChainHessianGPU(
            intra_chain_spring_constants=intra_chain_spring_constants,
            inter_chain_spring_constants=inter_chain_spring_constants,
            pinning=pinning,
            masses=masses,
            dtype=dtype,
        )
    raise ValueError("backend must be either 'numpy' or 'cupy'")
    
