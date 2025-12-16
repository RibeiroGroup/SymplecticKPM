import sys, os

path = '/'.join(os.getcwd().split('/')[:-1])
sys.path.append(path + '/core')

import copy

import itertools
from dataclasses import dataclass

import numpy as np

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

@dataclass
class PhononPolaritonHessian:
    N_phonon :          int
    N_photon :          int
    diagonal :          np.ndarray
    nn_block :          np.ndarray
    dse_block :         np.ndarray
    p_phi_block :       np.ndarray
    q_phi_block :       np.ndarray

    def __call__(self, omit_dse = False, omit_nn = False):

        n = self.N_phonon + self.N_photon
        Hess = np.zeros((2 * n, 2 * n))

        np.fill_diagonal(Hess, self.diagonal)

        if not omit_dse:
            Hess[: self.N_phonon, : self.N_phonon] += self.dse_block

        if not omit_nn:
            Hess[: self.N_phonon, : self.N_phonon] += self.nn_block

        Hess[: self.N_phonon, self.N_phonon : self.N_phonon + self.N_photon] = self.q_phi_block.T
        Hess[self.N_phonon : self.N_phonon + self.N_photon, : self.N_phonon] = self.q_phi_block

        Hess[: self.N_phonon, n + self.N_phonon : ] = self.p_phi_block.T
        Hess[n + self.N_phonon : , : self.N_phonon] = self.p_phi_block

        return Hess

    def half_size(self):
        return self.N_phonon + self.N_photon


class Phonon:
    def __init__(
            self, xcoord, ycoord, zcoord, 
            x_ngrid, y_ngrid, z_ngrid, 
            mass, frequency, grid_deviation = 0, random_seed = 1
            ):

        try:
            assert isinstance(xcoord, tuple) and len(xcoord) == 2
            x1,x2 = xcoord 

            assert isinstance(ycoord, tuple) and len(ycoord) == 2
            y1,y2 = ycoord 

            assert isinstance(zcoord, tuple) and len(zcoord) == 2
            z1,z2 = zcoord 

        except AssertionError:
            raise Exception('Expect xcoord, ycoord, zcoord are tuple of length 2!')
        
        self.sites_idx = [
                list(i) for i in itertools.product(
                    np.arange(x_ngrid), np.arange(y_ngrid), np.arange(z_ngrid)
                    )
                ]
        self.sites_idx = np.array(self.sites_idx)

        self.x_ngrid = x_ngrid
        self.y_ngrid = y_ngrid
        self.z_ngrid = z_ngrid

        self.sites = np.array(
                copy.deepcopy(self.sites_idx), dtype = np.float64
                )

        assert grid_deviation <= 1.0
        dev = grid_deviation

        if x_ngrid == 1:
            self.sites[:, 0] = x1
            dx = x2 - x1
        elif x_ngrid > 1:
            dx = (x2 - x1) / (x_ngrid)
            self.sites[:, 0] = x1 + self.sites[:, 0] * dx 
            #self.sites[:, 0] += np.random.normal(size = self.sites.shape[0]) * dx * dev
        else:
            raise Exception

        if y_ngrid == 1:
            self.sites[:, 1] = y1
            dy = y2 - y1
        elif y_ngrid > 1:
            dy = (y2 - y1) / (y_ngrid)
            self.sites[:, 1] = y1 + self.sites[:, 1] * dy 
            #self.sites[:, 1] += np.random.normal(size = self.sites.shape[0]) * dy * dev
        else:
            raise Exception

        if z_ngrid == 1:
            self.sites[:, 2] = z1
            dz = z2 - z1
        elif z_ngrid > 1:
            dz = (z2 - z1) / (z_ngrid)
            self.sites[:, 2] = z1 + self.sites[:, 2] * dz 
            #self.sites[:, 2] += np.random.normal(size = self.sites.shape[0]) * dz * dev
        else:
            raise Exception

        self.dx = dx
        self.dy = dy
        self.dz = dz

        self.N_phonon = len(self.sites)

        self.M = mass

        self.wM = frequency

        self.u = random_vector_on_unit_sphere(len(self.sites), seed = random_seed)

    def sample_point_in_grid(self):

        random_deviation = np.hstack([
            np.random.uniform(0, self.dx, size = (self.N_phonon,1)),
            np.random.uniform(0, self.dy, size = (self.N_phonon,1)),
            np.random.uniform(0, self.dz, size = (self.N_phonon,1))
            ])

        return self.sites + random_deviation

    def get_hessian(
            self, field, Omega_R, 
            coupling_disorder = 0, energy_disorder = 0,
            random_position = False, alpha = 0.1
            ):

        #===== INITIALIZATION =====
        N_phonon = len(self.sites)
        N_photon = len(field.omega) * 2

        wC = np.tile(field.omega, 2)

        wM = np.array([self.wM] * N_phonon)

        #===== ADD ENERGETIC DISORDER =====
        if energy_disorder > 0:
            assert energy_disorder <= 1
            wM += np.random.normal(size = N_phonon) * wM * energy_disorder

        #===== CALCULATING f_kl(R) - SPATIAL PROFILE OF THE FIELD =====
        if random_position is False:
            R = self.sites
        elif random_position is True:
            R = self.sample_point_in_grid()
        else:
            raise Exception('Expect use_grid_points to be a boolean!')
        # fte, ftm has shape [K, N, 3]
        fte, ftm = field.eval_mode_function(R)

        # now, the array of all mode function has shape [2K, N ,3]
        mode_func = np.vstack([fte, ftm])

        #===== FORMING THE DIAGONAL OF THE HESSIAN MATRIX =====
        diagonal = np.hstack([
            self.M * wM**2,
            wC**2,
            [1 / self.M] * N_phonon,
            [1] * len(field.omega) * 2
            ])

        #===== FORMING THE DIPOLE SELF-ENERGY =====
        dse_block = np.diag([Omega_R ** 2 / 2] * N_phonon) 

        Omega_R = Omega_R * np.ones((N_photon, N_phonon))

        #===== ADDING THE COUPLING STRENGTH VARIATIONAL DISORDER =====
        if coupling_disorder > 0:
            Omega_R1 = Omega_R + np.random.normal(size = (N_photon, N_phonon)) * Omega_R * coupling_disorder
            Omega_R2 = Omega_R + np.random.normal(size = (N_photon, N_phonon)) * Omega_R * coupling_disorder
        else:
            Omega_R1 = Omega_R
            Omega_R2 = Omega_R

        #===== CALCULATING THE TERM u . f_kl(R) =====
        # calculate the dot product u.f_{kl}, result in array with shape 
        # 2K x N or N_photon x N_phonon
        fk_dot_u = np.einsum('kni,ni->kn', mode_func, self.u)

        wC_ = np.tile(wC[:,np.newaxis], (1, N_phonon))

        # ===== FORMING THE q . phi AND p. phi BLOCK =====
        q_phi_block = Omega_R1 * wC_ * np.imag(fk_dot_u)

        p_phi_block = Omega_R2 * np.real(fk_dot_u)

        # ===== CALCULATING DISPERSIVE/NEAREST NEIGHBOR BLOCK =====
        Lambda = alpha * self.M * self.wM**2

        nn_block = np.zeros((N_phonon, N_phonon))

        idx_lattice = np.arange(N_phonon).reshape(self.x_ngrid, self.y_ngrid, self.z_ngrid) 

        nn_pairs_x = []
        nn_pairs_y = []
        nn_pairs_z = []

        for z in range(self.z_ngrid):
            idx_slice = idx_lattice[:,:,z]

            nn_pairs_x += list(zip(idx_slice[:-1,:].flatten(), idx_slice[1:,:].flatten()))
            nn_pairs_y += list(zip(idx_slice[:,:-1].flatten(), idx_slice[:,1:].flatten()))

        for y in range(self.y_ngrid):
            idx_slice = idx_lattice[:,y,:]

            nn_pairs_z += list(zip(idx_slice[:,:-1].flatten(), idx_slice[:,1:].flatten()))

        print('Number of nearest-neighbor pairs: ' + str(len(nn_pairs_x) + len(nn_pairs_y) + len(nn_pairs_z)))

        nn_pairs_ = [nn_pairs_x, nn_pairs_y, nn_pairs_z]
        dd = [self.dx, self.dy, self.dz]

        for i,nn_pairs in enumerate(nn_pairs_):

            d = dd[i]

            for pair in nn_pairs:

                phi1, phi2 = pair

                nn_block[phi1, phi2] -= 2 * Lambda / d**2

                nn_block[phi2, phi1] -= 2 * Lambda / d**2

                nn_block[phi1, phi1] += Lambda / d**2

                nn_block[phi2, phi2] += Lambda / d**2

        # ===========

        return PhononPolaritonHessian(
                N_phonon = N_phonon, 
                N_photon = N_photon,
                diagonal = diagonal,
                dse_block = dse_block,
                p_phi_block = p_phi_block,
                q_phi_block = q_phi_block,
                nn_block = nn_block
                )



