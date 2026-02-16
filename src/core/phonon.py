import sys, os
import copy

import itertools
from dataclasses import dataclass

import numpy as np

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

        for i, _N in enumerate(Nx, Ny, Nz):
            if _N == 1:
                self.sites[:, i] = coord[i]
            elif _N > 1:
                self.sites[:, i] = coord[i] + self.sites[:, i] * a
            else:
                raise Exception

            try:
                assert np.all(self.sites[:,i] < Lx) and np.all(self.sites[:,i] > 0)
            except AssertionError:
                _ax = ['x','y','z'][i]
                raise Exception(f'Not all grid points are contained in the dimension. Please reduce a or increase {_ax}')

        self.a = a

        self.N_phonon = len(self.sites)

        self.M = np.array([mass] * len(self.sites))

        self.wM = np.array([frequency] * len(self.sites))

        if energy_disorder:

            assert energy_diorder > 0 and energy_disorder < 1

            rng = np.random.default_rng(random_seed)

            dwm = rng.normal(size = len(self.sites)) * self.frequency * energy_disorder

            self.wM += dwm

        self.u = random_vector_on_unit_sphere(len(self.sites), seed = random_seed)

        if disp is None:
            self.dispersive = False

        else:
            assert isinstance(disp, float)
            self.dispersive = True

            self.Gamma = disp

            ##### DETERMINE ALL OF THE NEAREST-NEIGHBOR PAIRS #####

            # generate the 3D array by mapping the 1D array np.arange(N_phonon)
            # i -> (jx, jy, jz) where jz = i % Nz, jy = (i // Nz) % Ny, 
            # jx = ((i // Ny) // Nz) % Nx
            # idx_lattice = np.arange(N_phonon).reshape(self.Nx, self.Ny, self.Nz) 

            idx_lattice = self.sites_idx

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

    def sample_point_in_grid(self):

        random_deviation = np.hstack([
            np.random.uniform(0, self.a, size = (self.N_phonon,1)),
            np.random.uniform(0, self.a, size = (self.N_phonon,1)),
            np.random.uniform(0, self.a, size = (self.N_phonon,1))
            ])

        return self.sites + random_deviation

    def get_hessian_matrix(self):

        p_block = np.diag(
                np.ones((self.N_phonon, self.N_phonon)) / self.M
                )

        q_block = np.ones((self.N_phonon, self.N_phonon)) * self.M * self.wM**2

        if self.dispersive:

            # adding the nearest neighbor interaction block

            pass


    def apply_hessian_operator(self, vector):

        pass


