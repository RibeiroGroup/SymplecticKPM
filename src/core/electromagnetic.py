import copy
import numpy as np
import itertools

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

    def eval_mode_function(self, R, return_norm_only = False):
        """
        Evaluate the mode function of the electromagnetic field
        at the given spatial position
        Args:
        + R (np.ndarray): position

        Returns:
        + (np.dnarray, np.ndarray): mode function for TE and TM mode, bundled into a tuple.
            Each is a 2d array with shape [K, N, 3] for K is the number of k-vectors, M is
            the number of position
        """

        kappa_vec       = self.kappa_vec
        kappa_unit      = self.kappa_unit
        kappa           = self.kappa
        eta             = self.eta
        z_vec           = self.z_vec
        kz              = self.kz
        k_val           = self.k_val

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

    def eval_te_mode(self, R, k_indices = None):
        if k_indices is None:
            kappa_vec       = self.kappa_vec
            kappa_unit      = self.kappa_unit
            kappa           = self.kappa
            eta             = self.eta
            z_vec           = self.z_vec
            kz              = self.kz
            k_val           = self.k_val
        else:
            assert isinstance(k_indices, list)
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

        f_te = np.tile(f_te[:,:,np.newaxis], (1,1,3))
        eta = np.tile(eta[:,np.newaxis,:], (1,len(R),1))

        f_te = f_te * eta

        return f_te.real, f_te.imag

    def eval_tm_mode(self, R, k_indices = None):
        if k_indices is None:
            kappa_vec       = self.kappa_vec
            kappa_unit      = self.kappa_unit
            kappa           = self.kappa
            eta             = self.eta
            z_vec           = self.z_vec
            kz              = self.kz
            k_val           = self.k_val
        else:
            assert isinstance(k_indices, list)
            kappa_vec       = self.kappa_vec[k_indices]
            kappa_unit      = self.kappa_unit[k_indices]
            kappa           = self.kappa[k_indices]
            eta             = self.eta[k_indices]
            z_vec           = self.z_vec[k_indices]
            kz              = self.kz[k_indices]
            k_val           = self.k_val[k_indices]

        expkz = np.exp(1j * np.einsum("kj,mj->km",kappa_vec,R))

        #TM mode, shape (k, i, m, j), 
        # k = #k-vec, m = #atoms, i = 1 (# polarize), j = 3
        coskz = np.cos(np.einsum("k,m->km",kz,R[:,-1].ravel())) * expkz

        sinkz = np.sin(np.einsum("k,m->km",kz,R[:,-1].ravel())) * expkz

        sinkz = np.tile(sinkz[:,:,np.newaxis],(1,1,3))
        coskz = np.tile(coskz[:,:,np.newaxis],(1,1,3))

        # calculating the (kappa / k) . z_vec       and tiling the result
        z_vec = z_vec * repeat_x3(kappa / k_val)
        z_vec = np.tile(z_vec[:,np.newaxis,:], (1,len(R),1))

        # calculating the (   kz / k) . kappa_unit  and tiling the result
        kappa = repeat_x3(kz / k_val) * kappa_unit
        kappa = np.tile(kappa[:,np.newaxis,:], (1,len(R),1))

        f_tm = coskz * z_vec - 1j * sinkz * kappa

        return f_tm.real, f_tm.imag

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
    
################################
### FOR TESTING PURPOSE ONLY ### 
################################

def cavity_single_mode_function(k, R):
    assert k.shape[0] == 3 and len(k.shape) == 1
    assert R.shape[0] == 3 and len(R.shape) == 1

    # let q be the vector [k[0], k[1], 0]
    q = np.concatenate([k[0:2], [0]])

    # calculating norm of k vector & q; and the z component of k
    k_norm = np.sqrt(np.dot(k,k))
    q_norm = np.sqrt(np.dot(q,q))
    kz = k[2]

    qk = (q_norm / k_norm)
    zk = (kz / k_norm)    

    nz = np.array([0,0,1])

    # nq is unit vector of the in-plane wavevector
    # eta is the polarization of the TE mode, e.g. n_q x n_z
    if q_norm == 0:
        nq = np.array([1,0,0])
        eta = np.array([0,1,0])

    else:
        nq = q / q_norm
        eta = np.array([q[1], -q[0], 0]) / q_norm

        if k[2] == 0:
            qk /= np.sqrt(2)
            zk /= np.sqrt(2)

    kz_dotz = R[-1] * k[-1]

    q_dotR = np.sum(q * R)

    fte = np.exp(1j * q_dotR) * np.sin(kz_dotz) * eta

    ftm = np.exp(1j * q_dotR) * (qk * np.cos(kz_dotz) * nz - 1j * zk * np.sin(kz_dotz) * nq)

    return fte, ftm
            
