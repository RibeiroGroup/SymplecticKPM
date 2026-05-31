import sys, os
import copy

import itertools
from dataclasses import dataclass

import numpy as np
import numba as nb

from core.utils import symplectic_power_iteration

path = '/'.join(os.getcwd().split('/')[:-1])
sys.path.append(path + '/core')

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

class Phonon:
    def __init__(
            self, 
            dimension,              # (float, float, float): dimension of the simulation box
            a,                      # float: distance between grid points
            Nx, Ny, Nz,             # int: number of grid point for each direction x, y, z 
            mass,                   # float or dict: if float, it is the reduced mass of the oscillator
                                    # if dict, it give the 
            frequencies,              # float: frequencies of the oscillator 
            disp = None,            # float: dispersive parameter. None will ignore the phonon dispersive
            energy_disorder = 0,    # float: energy disorder
            random_seed = 1         # int: random seed
            ):
        """
        A class for phonon.
        """

        Lx, Ly, Lz = dimension
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz

        # center the phonon cube at the center of the space
        center = np.array([Lx, Ly, Lz]) / 2 
        # determine the initial grid point with indices (0, 0, 0)
        coord = center - np.array([Nx/2, Ny/2, Nz/2]) * a
        
        # enumerate all possible indices
        self.sites_idx = [
                list(i) for i in itertools.product(
                    np.arange(Nx), np.arange(Ny), np.arange(Nz)
                    )
                ]

        self.sites_idx = np.array(self.sites_idx)

        self.Nx = Nx
        self.Ny = Ny
        self.Nz = Nz

        self.sites = np.array(
                copy.deepcopy(self.sites_idx), dtype = np.float64
                )

        for i, _N in enumerate([Nx, Ny, Nz]):
            if _N == 1:
                self.sites[:, i] = coord[i]
            elif _N > 1:
                self.sites[:, i] = coord[i] + self.sites[:, i] * a
            else:
                raise Exception

            try:
                Li = [Lx, Ly, Lz][i]
                assert np.all(self.sites[:,i] < Li) and np.all(self.sites[:,i] > 0)
            except AssertionError:
                _ax = ['x','y','z'][i]
                raise Exception(f'Not all grid points are contained in the dimension. Please reduce a or increase {_ax}')

        self.a = a

        self.N_phonon = len(self.sites)

        # generate the array of reduced mass of the oscillators
        if isinstance(mass, dict):
            # Isotopic disorder: sample per-site masses from the provided
            # discrete distribution {mass_value: probability}.
            if len(mass) == 0:
                raise ValueError("mass dictionary must not be empty")

            mass_values = np.array(list(mass.keys()), dtype = np.float64)
            mass_prob = np.array(list(mass.values()), dtype = np.float64)

            if np.any(mass_values <= 0):
                raise ValueError("all mass values must be positive")
            if np.any(mass_prob < 0):
                raise ValueError("mass probabilities must be non-negative")

            prob_sum = mass_prob.sum()
            if prob_sum <= 0:
                raise ValueError("mass probabilities must sum to a positive value")
            mass_prob = mass_prob / prob_sum

            rng_mass = np.random.default_rng(random_seed)
            self.masses = rng_mass.choice(mass_values, size = len(self.sites), p = mass_prob)
        else:
            if not np.isscalar(mass):
                raise TypeError("mass must be a scalar or a dict {mass: probability}")
            if mass <= 0:
                raise ValueError("mass must be positive")
            self.masses = np.array([mass] * len(self.sites), dtype = np.float64)

        self.frequencies = np.array([frequencies] * len(self.sites), dtype = np.float64)

        if energy_disorder:

            assert energy_disorder > 0 and energy_disorder < 1

            rng = np.random.default_rng(random_seed)

            dwm = rng.normal(size = len(self.sites)) * frequencies * energy_disorder

            self.frequencies += dwm

        self.u = random_vector_on_unit_sphere(len(self.sites), seed = random_seed)

        if disp is None:
            self.dispersive = False
            self.nn_pairs = []

        else:
            assert isinstance(disp, (float, np.floating))
            self.dispersive = True

            self.Gamma = float(disp)

            ##### DETERMINE ALL OF THE NEAREST-NEIGHBOR PAIRS #####

            # generate the 3D array by mapping the 1D array np.arange(N_phonon)
            # i -> (jx, jy, jz) where jz = i % Nz, jy = (i // Nz) % Ny, 
            # jx = ((i // Ny) // Nz) % Nx
            idx_lattice = np.arange(self.N_phonon).reshape(self.Nx, self.Ny, self.Nz) 
            #idx_lattice = self.sites_idx

            nn_pairs_x = []
            nn_pairs_y = []
            nn_pairs_z = []

            for z in range(self.Nz):
                # get a xy slice of the 3d array
                idx_slice = idx_lattice[:,:,z]

                # pairs of elements with the same y-indices but are different by 1 in x-indices are neighbors
                nn_pairs_x += list(zip(idx_slice[:-1,:].flatten(), idx_slice[1:,:].flatten()))

                # pairs of elements with the same x-indices but are different by 1 in y-indices are neighbors
                nn_pairs_y += list(zip(idx_slice[:,:-1].flatten(), idx_slice[:,1:].flatten()))

            for y in range(self.Ny):
                # get xz slice of the 3D array
                idx_slice = idx_lattice[:,y,:]

                # pairs of elements with the same x-indices but are different by 1 in z-indices are neighbors
                nn_pairs_z += list(zip(idx_slice[:,:-1].flatten(), idx_slice[:,1:].flatten()))

                # skip the neighbors along the x-axis since they are determined above.

            print('Number of nearest-neighbor pairs: ' + str(len(nn_pairs_x) + len(nn_pairs_y) + len(nn_pairs_z)))

            self.nn_pairs = nn_pairs_x + nn_pairs_y + nn_pairs_z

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

            
@dataclass
class HessianOperator:

    masses : np.ndarray
    frequencies : np.ndarray
    N_phonon : int
    nn_pairs : tuple = ()
    nn_value : float = 0.0

    @property
    def N(self):
        return self.N_phonon

    def _J(self, vec):
        half_dim = self.N
        return np.hstack([vec[:, half_dim:], -vec[:, :half_dim]])

    def vecdot(self, vec):
        """
        Accept vec with shape:
        - (2 * N_phonon,)
        - (n_vectors, 2 * N_phonon)
        """
        vec = np.asarray(vec)
        expected_dim = 2 * self.N_phonon

        if vec.ndim not in (1, 2):
            raise ValueError("vec must be 1D or 2D")
        if vec.shape[-1] != expected_dim:
            raise ValueError(f"last dimension of vec must be {expected_dim}")

        hess = np.hstack([
            self.masses * self.frequencies ** 2,
            1.0 / self.masses
        ])
        result = hess * vec

        if self.nn_value == 0.0 or len(self.nn_pairs) == 0:
            return result

        if vec.ndim == 1:
            result += _nn_vecdot(vec, self.nn_pairs, values = self.nn_value)
        else:
            result += _nn_vecdot_batch(vec, self.nn_pairs, values = self.nn_value)

        return result

    def compute_Emax(self):
        vec = np.random.normal(size=(2 * self.N))
        return symplectic_power_iteration(self, vec)

def generate_hessian(phonon : Phonon, return_operator = False):
    N_phonon = phonon.N_phonon

    nn_pairs = tuple(phonon.nn_pairs) if phonon.dispersive else ()
    nn_value = phonon.Gamma / phonon.a**2 if phonon.dispersive else 0.0

    if return_operator:
        return HessianOperator(
            masses = phonon.masses,
            frequencies = phonon.frequencies,
            N_phonon = N_phonon,
            nn_pairs = nn_pairs,
            nn_value = nn_value
        )

    p_block = np.diag(1.0 / phonon.masses)
    q_block = np.diag(phonon.masses * phonon.frequencies**2)

    if phonon.dispersive:
        nn_block = np.zeros((N_phonon, N_phonon), dtype = np.float64)
        for idx1, idx2 in phonon.nn_pairs:
            nn_block[idx1, idx2] -= nn_value
            nn_block[idx2, idx1] -= nn_value
            nn_block[idx1, idx1] += nn_value
            nn_block[idx2, idx2] += nn_value
        q_block += nn_block

    z_block = np.zeros((N_phonon, N_phonon), dtype = np.float64)
    return np.block([
        [q_block, z_block],
        [z_block, p_block]
    ])


@nb.njit(cache = True)
def _nn_vecdot(vector, nn_pairs, values):

    return_vec = np.zeros(vector.shape)

    for idx1, idx2 in nn_pairs:

        return_vec[idx1] -= values * vector[idx2]
        return_vec[idx2] -= values * vector[idx1]

        return_vec[idx1] += values * vector[idx1]
        return_vec[idx2] += values * vector[idx2]
    
    return return_vec

@nb.njit(cache = True)
def _nn_vecdot_batch(vectors, nn_pairs, values):

    return_vec = np.zeros(vectors.shape)

    for idx1, idx2 in nn_pairs:

        return_vec[:, idx1] -= values * vectors[:, idx2]
        return_vec[:, idx2] -= values * vectors[:, idx1]

        return_vec[:, idx1] += values * vectors[:, idx1]
        return_vec[:, idx2] += values * vectors[:, idx2]

    return return_vec


