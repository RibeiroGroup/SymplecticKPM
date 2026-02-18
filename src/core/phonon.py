import sys, os
import copy

import itertools
from dataclasses import dataclass

import numpy as np
import numba as nb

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
            frequency,              # float: frequency of the oscillator 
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
            self.M = rng_mass.choice(mass_values, size = len(self.sites), p = mass_prob)
        else:
            if not np.isscalar(mass):
                raise TypeError("mass must be a scalar or a dict {mass: probability}")
            if mass <= 0:
                raise ValueError("mass must be positive")
            self.M = np.array([mass] * len(self.sites), dtype = np.float64)

        self.frequency = frequency
        self.wM = np.array([frequency] * len(self.sites), dtype = np.float64)

        if energy_disorder:

            assert energy_disorder > 0 and energy_disorder < 1

            rng = np.random.default_rng(random_seed)

            dwm = rng.normal(size = len(self.sites)) * self.frequency * energy_disorder

            self.wM += dwm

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

        self.hessian_matrix = None

    def __len__(self):
        return len(self.sites)

    def sample_point_in_grid(self):

        random_deviation = np.hstack([
            np.random.uniform(0, self.a, size = (self.N_phonon,1)),
            np.random.uniform(0, self.a, size = (self.N_phonon,1)),
            np.random.uniform(0, self.a, size = (self.N_phonon,1))
            ])

        return self.sites + random_deviation

    def construct_hessian_matrix(self):
        """
        Construct the Hessian matrix for the Phonon, e.g. matrix K such that:
            K_ij = \partial^2 H / (\partial X_i \partial X_j)
        for X is the array of canonical variable p, q:  
            (q_1, q_2, ..., q_N, p_1, p_2, ..., p_N)
        For dispersive / nearest neighbor terms
            L * (\phi_{i+1} - \phi_{i})^2 / (2a) 
            = L * (\phi_{i+1}^2 / 2a + \phi_{i}^2 / 2a - \phi_{i+1} \phi_i / a)
        the diagonal term:
            NN_{i,i} = L / a 
        and the off-diagonal term
            NN_{i, i+1} = -L / a
        """

        p_block = np.diag(1.0 / self.M)

        q_block = np.diag(self.M * self.wM**2)

        if self.dispersive:

            # adding the nearest neighbor interaction block

            nn_block = np.zeros((self.N_phonon, self.N_phonon), dtype = np.float64)

            # use a scalar nearest-neighbor prefactor (uniform lattice coupling).
            lambda_nn = self.Gamma

            for phi1, phi2 in self.nn_pairs:

                nn_block[phi1, phi2] -= lambda_nn / self.a**2
                nn_block[phi2, phi1] -= lambda_nn / self.a**2

                # double because this is the diagonal term
                nn_block[phi1, phi1] += lambda_nn / self.a**2
                nn_block[phi2, phi2] += lambda_nn / self.a**2

            q_block += nn_block

        z_block = np.zeros((self.N_phonon, self.N_phonon), dtype = np.float64)

        self.hessian_matrix = np.block([
            [q_block, z_block],
            [z_block, p_block]
            ])

    def hessian_vecdot(self, vector):

        hessian_dim = 2 * self.N_phonon
        vector = np.asarray(vector)

        if vector.ndim not in (1, 2):
            raise ValueError("vector must be 1D or 2D with shape (n_vectors, hessian_dim)")
        if vector.shape[-1] != hessian_dim:
            raise ValueError(f"last dimension of vector must be {hessian_dim}")

        p_block = 1.0 / self.M
        q_block = self.M * self.wM**2
        hess_diag = np.hstack([q_block, p_block])

        result = hess_diag * vector

        if self.dispersive:
            if vector.ndim == 1:
                result += _nn_vecdot(vector, self.nn_pairs, values = self.Gamma / self.a**2)
            else:
                result += _nn_vecdot_batch(vector, self.nn_pairs, values = self.Gamma / self.a**2)

        return result

    def vecdot(self, vector):

        vector = np.asarray(vector)
        hessian_dim = 2 * self.N_phonon
        if vector.ndim not in (1, 2):
            raise ValueError("vector must be 1D or 2D with shape (n_vectors, hessian_dim)")
        if vector.shape[-1] != hessian_dim:
            raise ValueError(f"last dimension of vector must be {hessian_dim}")

        if self.hessian_matrix is not None:
            if vector.ndim == 1:
                return self.hessian_matrix @ vector
            return vector @ self.hessian_matrix.T

        else:
            return self.hessian_vecdot(vector)

    def _J(self, vec):
        """
        Apply the matrix J with form
        [  0   I ]
        [ -I   0 ]
        to vector. The input is assume to be an array of N vector with shape [N, self.K_dim]
        """
        half_dim = len(self)
        return np.hstack([vec[:, half_dim:], -vec[:, :half_dim]])

    def power_iteration(
        self, vec, max_iter = 100, tol = 1e-5
        ):
        """
        Using of the power iteration to search the largest eigenvalue
        of the operator.
        """
        assert len(vec.shape) == 1 and len(vec) == self.N * 2

        b_curr = vec[np.newaxis,:]

        eigenvalues = []
        lamb_prev = 100

        for i in range(max_iter):
            Ab = -self._J(self.vecdot(self._J(self.vecdot(b_curr))))

            b_next = Ab / np.linalg.norm(Ab[0])

            lamb = b_next[0].T @ Ab[0] / np.linalg.norm(b_next[0])
            lamb = np.sqrt(lamb)

            eigenvalues.append(lamb)

            if abs(lamb - lamb_prev) <= tol:
                break

            b_curr = b_next
            lamb_prev = lamb

        return eigenvalues[-1]
            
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


