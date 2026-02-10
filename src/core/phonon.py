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
            cavity_box,             # (float, float, float): dimension of the simulation box
            a,                      # float: distance between grid points
            Nx, Ny, Nz,             # int: number of grid point for each direction x, y, z 
            mass,                   # float: reduced mass of the oscillator
            frequency,              # float: frequency of the oscillator 
            disp = None,            # float: dispersive parameter. None will ignore the phonon dispersive
            energy_disorder = 0,    # float: energy disorder
            center = True,          # boolean: whether to center the phonon grid in the simulation box
            random_seed = 1         # int: random seed
            ):
        """
        A class for phonon.
        """

        Lx, Ly, Lz = cavity_box
        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz

        if center:
            center = np.array([Lx, Ly, Lz]) / 2 
            coord = center - np.array([Nx/2, Ny/2, Nz/2]) * a
        else:
            assert isinstance(coord, float)
        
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

        if Nx == 1:
            self.sites[:, 0] = coord[0]
        elif Nx > 1:
            self.sites[:, 0] = coord[0] + self.sites[:, 0] * a
        else:
            raise Exception

        if Ny == 1:
            self.sites[:, 1] = coord[1]
        elif Ny > 1:
            self.sites[:, 1] = coord[1] + self.sites[:, 1] * a
        else:
            raise Exception

        if Nz == 1:
            self.sites[:, 2] = coord[2]
        elif Nz > 1:
            self.sites[:, 2] = coord[2] + self.sites[:, 2] * a
        else:
            raise Exception

        assert np.all(self.sites[:,0] < Lx) and np.all(self.sites[:,0] > 0)
        assert np.all(self.sites[:,1] < Ly) and np.all(self.sites[:,1] > 0)
        assert np.all(self.sites[:,2] < Lz) and np.all(self.sites[:,2] > 0)

        self.a = a

        self.N_phonon = len(self.sites)

        self.M = mass

        self.wM = np.array([frequency] * len(self.sites))

        if energy_disorder:

            assert energy_diorder > 0 and energy_disorder < 1

            rng = np.random.default_rng(random_seed)

            dwm = rng.normal(size = len(self.sites)) * self.frequency * energy_disorder

            self.wM += dwm

        self.u = random_vector_on_unit_sphere(len(self.sites), seed = random_seed)

        self.Gamma = disp

    def sample_point_in_grid(self):

        random_deviation = np.hstack([
            np.random.uniform(0, self.a, size = (self.N_phonon,1)),
            np.random.uniform(0, self.a, size = (self.N_phonon,1)),
            np.random.uniform(0, self.a, size = (self.N_phonon,1))
            ])

        return self.sites + random_deviation

    def get_hessian_matrix(self):

        hessian = np.zeros((self.N_phonon, self.N_phonon))

        
        
    def apply_hessian_operator(self, vector):

        pass


#######################################################################
#######################################################################

def construct_interaction_block(
    phonon, field, g, N_phonon, N_photon,
    batch_size_m = 256, batch_size_l = 256, dtype = np.float32
):

    N1 = N_phonon
    N2 = N_photon
    N22 = N2 // 2
    N = N1 + N2
    
    num_batch_l = math.ceil(N22 / batch_size_l)
    num_batch_m = math.ceil(N1 / batch_size_m)

    assert batch_size_l <= N22
    assert batch_size_m <= N1
    
    q_phi_block = np.zeros((N2, N1), dtype = dtype)
    p_phi_block = np.zeros((N2, N1), dtype = dtype)
    
    for i in range(num_batch_m):
        for j in range(num_batch_l):
    
            # calculate the start and end index of the matter
            start_idx_m = batch_size_m * i
            if i == num_batch_m - 1:
                end_idx_m = N1
                current_batch_size_m = N1 % batch_size_l
            else:
                end_idx_m = batch_size_m * (i + 1)
                current_batch_size_m = batch_size_m
    
            # calculate the start and end index of the photon
            start_idx_l = batch_size_l * j
            if j == num_batch_l - 1:
                end_idx_l = N22
                current_batch_size_l = N22 % batch_size_l
            else:
                end_idx_l = batch_size_l * (j + 1)
                current_batch_size_l = batch_size_l
            
            fte, ftm = field.eval_mode(
                phonon.sites[start_idx_m : end_idx_m],
                [i for i in range(batch_size_l * j, end_idx_l)]
            )
            
            u = np.tile(
                phonon.u[batch_size_m * i : end_idx_m][np.newaxis, :,:], 
                (current_batch_size_l,1,1)
            )
            
            g_fte_dot_u = np.einsum('kmi,kmi->km', fte, u)
            g_fte_dot_u *= g
            
            g_ftm_dot_u = np.einsum('kmi,kmi->km', ftm, u)
            g_ftm_dot_u *= g
    
            omega = np.tile(field.omega[start_idx_l : end_idx_l][:,np.newaxis], (1, current_batch_size_m))
    
            q_phi_block[start_idx_l : end_idx_l, start_idx_m : end_idx_m] = g_fte_dot_u.imag * omega
            q_phi_block[start_idx_l + N22 : end_idx_l + N22, start_idx_m : end_idx_m] = g_ftm_dot_u.imag * omega
    
            p_phi_block[start_idx_l : end_idx_l, start_idx_m : end_idx_m] = g_fte_dot_u.real
            p_phi_block[start_idx_l + N22 : end_idx_l + N22, start_idx_m : end_idx_m] = g_ftm_dot_u.real

    return q_phi_block, p_phi_block

