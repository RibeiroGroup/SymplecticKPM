import copy
import numpy as np
import itertools

import constant as CONST

def repeat_x3(array):
    array = np.tile(
        array[:,np.newaxis], (1,3))
    return array

class MultimodeOpticalCavity:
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

        if update: 
            self.k_vector = k_vector
            self.omega = omega
            self.n_modes = self.k_vector.shape[0]

        return k_vector, omega

    def eval_mode_function(self, R, reshape = True, return_norm_only = False):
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
        k_val = np.sqrt(np.einsum("ni,ni->n",self.k_vector,self.k_vector)) 

        # calculating in-plane wavevector kappa vector 
        kappa_vec = np.hstack([self.k_vector[:,:2], np.zeros((self.n_modes,1))])
        # magnitude of the in-plane wavevector
        kappa = np.sqrt(np.einsum("ki,ki->k",kappa_vec,kappa_vec))

        # calculating kz 
        kz = self.k_vector[:,-1]

        # calculating unit vector
        # unit vector along the z axis
        z_vec = []

        kappa_unit = [] # unit vector along kappa
        eta = []        # unit vector kappa x z_vec (cross product)

        for i, k in enumerate(kappa_vec):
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

                if kz[i] == 0:
                    z_vec.append(np.array([0,0,1/np.sqrt(2)]))
                else:
                    z_vec.append(np.array([0,0,1]))

        # stacking the list of kappa_unit vector just computed
        kappa_unit = np.vstack(kappa_unit)
        # stacking the list of eta vector just computed
        eta = np.vstack(eta)
        # and z_vec
        z_vec = np.vstack(z_vec)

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

def kvec_generator(
        max_nx, max_ny, max_nz = 1, pace = 1, nz_pace = 1, 
        tm0 = None, max_nx0 = 0, max_ny0 = 0, tm0_pace = 1
        ):
    '''
    Generating k_vector_int (vector of integer (nx, ny, nz) for calculating k_vector)
    Args:
        + max_nx (int): maximum value for n_x (not appicable for tm0 mode)
        + max_ny (int): maximum value for n_y (not appicable for tm0 mode)
        + max_nz (int): maximum value for n_z (not appicable for tm0 mode)
        + pace (int)
    '''

    kvec_list = []
    if tm0:
        assert max_nx0 > 0 or max_ny0 > 0
        for i in range(0, max_nx0 + tm0_pace, tm0_pace):
            for j in range(0, max_ny0 + tm0_pace, tm0_pace):
                kvec_list.append([i,j,0])

        kvec_list.remove([0,0,0])

    # [kx, ky, 1]-type 
    for k in range(nz_pace, max_nz + nz_pace, nz_pace):
        for i in range(0, max_nx + pace, pace):
            for j in range(0, max_ny + pace, pace):
                kvec_list.append([i ,j ,k])

    return np.array(kvec_list)

def kvec_generator2(
        base_freq, max_freq, Lx,
        te1_pace = 1, tm0_pace = 1
        ):
    """
    k_x = 2 * n_x * pi / Lx
    k_z = n_z * pi / Lz
    For TMO mode: k = [kx, 0, 0]
        \omega = c kx
    For TE1/TM1 mode: k = [kx, 0, 1]
        \omega = c \sqrt{ (2 * n_x * pi / Lx)^2 + (n_z * pi / Lz)^2}
    """
    c = 137

    base_k = base_freq / c
    max_k = max_freq / c

    max_tm0_nx = int(np.floor(base_k * Lx / (2 * np.pi)))
    max_te1_nx = int(np.ceil(Lx * np.sqrt(max_k**2 - base_k**2) / (2*np.pi)))

    return np.array(
            [[i,0,0] for i in range(1,max_tm0_nx + tm0_pace, tm0_pace)] \
                    + [[i,0,1] for i in range(0,max_te1_nx + te1_pace, te1_pace)]
            )
    
def calculate_cavity_length(cavity_freq):
    return np.pi / (CONST.convert_wavenumber(cavity_freq) / CONST.c)

def get_cavity(Lx, Ly, Lz, max_cavity_freq, min_cavity_freq = 0):
    cavity = MultimodeOpticalCavity(Lx = Lx, Ly = Ly, Lz = Lz)
    
    nxmax = int(max_cavity_freq * Lx / (np.pi * 137)) + 1
    nzmax = int(max_cavity_freq * Lz / (np.pi * 137)) + 1
    
    #k_vec_int = np.array(list(itertools.product(
    #    np.arange(nxmax), np.arange(nymax), np.arange(0, nzmax)
    #)))
    
    q_comb = np.array(
        list(itertools.combinations_with_replacement(np.arange(nxmax), 2))
    )
    k_vec_int = np.vstack(
        [np.hstack([q_comb, np.ones((q_comb.shape[0], 1)) * z]) for z in np.arange(0,nzmax)]
    )
    
    k_vec_int = np.delete(k_vec_int, 0, axis = 0)
    
    _, omega = cavity.calculate_kvector(k_vec_int)
    
    k_vec_int = k_vec_int[(omega < max_cavity_freq) * (omega > min_cavity_freq)]
    _, omega = cavity.calculate_kvector(k_vec_int, update = True)

    return cavity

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
            
if __name__ == '__main__':
    """
    Benzene active modes: [0.01413824 0.01414164]
    Complex active modes: [0.01417095 0.01418425]
    """

    Lz = np.pi * 1 / (0.01413824 / CONST.c)
    Lx = 0.5e6
    Ly = 0.5e6

    k_vector_int = kvec_generator(2,0,1, True)
    print(k_vector_int.shape)

    field = MultimodeOpticalCavity(
        Lx=Lx, Ly=Ly, Lz=Lz, k_vector_int=k_vector_int,
        )
    k_vec = field.k_vector
    print(k_vec.shape)
    print(CONST.to_cm(field.omega))

    np.random.seed(100)
    R = np.random.rand(1,3)
    fte, ftm = field.eval_mode_function(R)

    for n in range(len(k_vec)):
        print(n,'--',k_vec[n])

        print(fte[n])
        print(ftm[n])

        print('___________')
        fte_, ftm_ = cavity_single_mode_function(k_vec[n], R[0])
        print(fte_)
        print(ftm_)

        print('###########')



