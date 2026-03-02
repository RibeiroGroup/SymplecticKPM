import copy
import numpy as np
import itertools
from dataclasses import dataclass

import constant as CONST

def repeat_x3(array):
    array = np.tile(
        array[:,np.newaxis], (1,3))
    return array

class OpticalCavity:
    """
    Note that the mirrors are assumed to placed along the z axis, the
    wavevector are computed from integers [nx, ny, nz] as :
        kx = 2 * pi * nx / Lx (same for kz)
        kz = kz = pi * nz / Lz
    Args:
        + k_vector_int (np.array): size K x 3 with K is the number of vectors.
            Each vector is the integer [nx, ny, nz] that is used to computed the
            k-vector, NOT the k-vectors
        + Lx, Ly, Lz (floats): dimensions of the box in x, y. and z directions
    """
    def __init__(self, Lx, Ly, Lz, k_vector_int = None):

        self.box_dim = np.array([Lx, Ly, Lz])
        self.V = Lx * Ly * Lz

        if k_vector_int is not None:
            self.k_vector_int = k_vector_int
            _ = self.calculate_kvector(k_vector_int, update = True)

    def calculate_kvector(self, k_vector_int, dos = None, update = True):
        """
        Calculating the k-vectors from the list of integers k_vector_int
        """

        k_vector = np.zeros(k_vector_int.shape)

        k_vector[:,0] = k_vector_int[:,0] * 2 * np.pi / self.box_dim[0]
        k_vector[:,1] = k_vector_int[:,1] * 2 * np.pi / self.box_dim[1]
        k_vector[:,2] = k_vector_int[:,2] * 1 * np.pi / self.box_dim[2]

        omega = CONST.c * np.sqrt(
            np.einsum('ki,ki->k', k_vector, k_vector) )

        ##################################################################################
        # update the list of k-vectors as well as kappa and z-vec
        if update: 

            self.k_vector = k_vector
            self.k_vector_int = k_vector_int
            self.omega = omega
            self.n_modes = self.k_vector.shape[0]

            self.k_val = np.sqrt(np.einsum("ni,ni->n",self.k_vector,self.k_vector)) 

            # calculating in-plane wavevector kappa vector 
            self.kappa_vec = np.hstack([self.k_vector[:,:2], np.zeros((self.n_modes,1))])

            # magnitude of the in-plane wavevector
            kappa = np.sqrt(np.einsum("ki,ki->k", self.kappa_vec, self.kappa_vec))

            # calculating kz 
            self.kz = self.k_vector[:,-1]

            # calculating unit vector
            # unit vector along the z axis
            z_vec = []

            kappa_unit = [] # unit vector along kappa
            eta = []        # unit vector kappa x z_vec (cross product)

            for i, k in enumerate(self.kappa_vec):
                if kappa[i] == 0.0:
                    # if x and y entries of k vector are zeroes, 
                    kappa_unit.append(np.array([1,0,0]))
                    eta.append(np.array([0,1,0]))
                    z_vec.append(np.array([0,0,1]))
                else:
                    kappa_unit.append(k / kappa[i])

                    # eta = kappa_unit x z_unit (x = cross product)
                    e = np.zeros(3)
                    e[0] =  k[1] / kappa[i]
                    e[1] = -k[0] / kappa[i]

                    eta.append(e)

                    if self.kz[i] == 0:
                        z_vec.append(np.array([0,0,1/np.sqrt(2)]))
                    else:
                        z_vec.append(np.array([0,0,1]))

            # stacking the list of kappa_unit vector just computed
            self.kappa_unit = np.vstack(kappa_unit)
            # stacking the list of eta vector just computed
            self.eta = np.vstack(eta)
            # and z_vec
            self.z_vec = np.vstack(z_vec)

            self.kappa = kappa

        ##################################################################################

        return k_vector, omega

    def eval_mode_function(self, R, return_norm_only = False, k_indices = None):
        """
        Evaluate the mode function of the electromagnetic field
        at the given spatial position
        Args:
        + R (np.ndarray): position
        + k_indices (list[int] or None): optional subset of modes to evaluate

        Returns:
        + (np.dnarray, np.ndarray): mode function for TE and TM mode, bundled into a tuple.
            Each is a 2d array with shape [K, N, 3] for K is the number of k-vectors, M is
            the number of position
        """

        if k_indices is None:
            kappa_vec       = self.kappa_vec
            kappa_unit      = self.kappa_unit
            kappa           = self.kappa
            eta             = self.eta
            z_vec           = self.z_vec
            kz              = self.kz
            k_val           = self.k_val
        else:
            k_indices = np.asarray(k_indices)
            kappa_vec       = self.kappa_vec[k_indices]
            kappa_unit      = self.kappa_unit[k_indices]
            kappa           = self.kappa[k_indices]
            eta             = self.eta[k_indices]
            z_vec           = self.z_vec[k_indices]
            kz              = self.kz[k_indices]
            k_val           = self.k_val[k_indices]

        expkz = np.exp(1j * np.einsum("kj,mj->km",kappa_vec,R))

        # calculating the TE mode
        # k = #k-vec, i = 1 (# polarize), m = #atoms, j = 3
        f_te = expkz * np.sin(np.einsum("k,m->km",kz,R[:,-1].ravel()))

        if not return_norm_only:
            f_te = np.tile(f_te[:,:,np.newaxis], (1,1,3))
            eta = np.tile(eta[:,np.newaxis,:], (1,len(R),1))

            f_te = f_te * eta

        #TM mode, shape (k, i, m, j), 
        # k = #k-vec, m = #atoms, i = 1 (# polarize), j = 3
        coskz = np.cos(np.einsum("k,m->km",kz,R[:,-1].ravel())) * expkz

        sinkz = np.sin(np.einsum("k,m->km",kz,R[:,-1].ravel())) * expkz

        if return_norm_only:
            f_tm = coskz - 1j * sinkz
        else:
            sinkz = np.tile(sinkz[:,:,np.newaxis],(1,1,3))
            coskz = np.tile(coskz[:,:,np.newaxis],(1,1,3))

            # calculating the (kappa / k) . z_vec       and tiling the result
            z_vec = z_vec * repeat_x3(kappa / k_val)
            z_vec = np.tile(z_vec[:,np.newaxis,:], (1,len(R),1))

            # calculating the (   kz / k) . kappa_unit  and tiling the result
            kappa = repeat_x3(kz / k_val) * kappa_unit
            kappa = np.tile(kappa[:,np.newaxis,:], (1,len(R),1))

            f_tm = coskz * z_vec - 1j * sinkz * kappa

        """
        # concatenate along the i axis => 2 polarize
        f_r = np.concatenate((f_te, f_tm), axis = 1)

        if reshape:
            f_r = f_r.reshape(len(k_val) * 2, R.shape[0], 3)
        """

        return f_te, f_tm

    def eval_mode(self, R, k_indices = None):
        return self.eval_mode_function(R, k_indices = k_indices)

    def hessian_vecdot(self, vec):
        """
        Fast diagonal Hessian-vector product for the cavity block.
        The cavity Hessian is block-diagonal in canonical coordinates:
            diag([omega^2 (TE/TM), 1 (TE/TM)]).
        """

        vec = np.asarray(vec)

        n_photon = 2 * self.n_modes
        hessian_dim = 2 * n_photon

        if vec.ndim not in (1, 2):
            raise ValueError("vec must be 1D or 2D with shape (n_vectors, hessian_dim)")
        if vec.shape[-1] != hessian_dim:
            raise ValueError(f"last dimension of vec must be {hessian_dim}")

        wC2 = np.tile(self.omega, 2)
        hess_diag = np.hstack([wC2 ** 2, np.ones(n_photon)])

        return vec * hess_diag

    def vecdot(self, vec):
        return self.hessian_vecdot(vec)

def calculate_cavity_length(cavity_freq):
    return np.pi / (CONST.convert_wavenumber(cavity_freq) / CONST.c)

def generate_all_kvector(cavity, max_frequency, min_frequency = 0):

    Lx, Ly, Lz = cavity.box_dim

    nxmax = int(CONST.convert_wavenumber(max_frequency) * Lx / (np.pi * CONST.c)) + 1
    nymax = int(CONST.convert_wavenumber(max_frequency) * Ly / (np.pi * CONST.c)) + 1
    nzmax = int(CONST.convert_wavenumber(max_frequency) * Lz / (np.pi * CONST.c)) + 1

    k_vec_int = np.array(list(itertools.product(
        np.arange(nxmax), np.arange(nymax), np.arange(0, nzmax)
    )))

    #q_comb = np.array(
    #    list(itertools.combinations_with_replacement(np.arange(nxmax), 2))
    #)

    #k_vec_int = np.vstack(
    #    [np.hstack([q_comb, np.ones((q_comb.shape[0], 1)) * z]) for z in np.arange(0,nzmax)]
    #)
    
    k_vec_int = np.delete(k_vec_int, 0, axis = 0)

    _, omega = cavity.calculate_kvector(k_vec_int)
    omega = CONST.to_cm(omega)
    
    k_vec_int = k_vec_int[(omega < max_frequency) * (omega > min_frequency)]

    return k_vec_int
    
@dataclass
class EMHessianOperator:

    frequencies :   np.ndarray 
    N_photon :      int

    def vecdot(self, vec):
        """
        Accept vec with shape:
        - (2 * N_photon,)
        - (n_vectors, 2 * N_photon)
        """
        vec = np.asarray(vec)
        expected_dim = 2 * self.N_photon

        if vec.ndim not in (1, 2):
            raise ValueError("vec must be 1D or 2D")
        if vec.shape[-1] != expected_dim:
            raise ValueError(f"last dimension of vec must be {expected_dim}")

        hess = np.hstack([
            self.frequencies ** 2, 
            np.ones(self.N_photon)
            ])
        return hess * vec

def generate_hessian(optical_cavity : OpticalCavity, return_operator = False):
    wC = np.tile(optical_cavity.omega, 2)
    N_photon = len(optical_cavity.k_vector_int) * 2
    if return_operator:
        return EMHessianOperator(frequencies = wC, N_photon = N_photon)
    else:
        photon_hessian = np.block([
            [np.diag(wC**2), np.zeros((N_photon, N_photon))],
            [np.zeros((N_photon, N_photon)), np.eye(N_photon)]
        ])
        return photon_hessian

