import copy
import numpy as np
import constant as CONST

def repeat_x3(array):
    array = np.tile(
        array[:,np.newaxis], (1,3))
    return array

def cavity_single_mode_function(k, R):
    assert k.shape[0] == 3 and len(k.shape) == 1

    k_norm = np.sqrt(np.dot(k,k))
    q = np.concatenate([k[0:2], [0]])
    q_norm = np.sqrt(np.dot(q,q))
    kz = k[2]

    # q is in-plane wavevector
    # eta is the polarization of the TE mode, e.g. n_q x n_z
    if q_norm == 0:
        nq = np.array([1,0,0])
        eta = np.array([0,1,0])

    else:
        nq = q / q_norm
        eta = np.array([q[1], -q[0], 0]) / q_norm

    N = R.shape[0]
    # reacast every unit vector to shape (N, 3)
    nq = np.tile(nq[np.newaxis,:], (N,1))
    eta = np.tile(eta[np.newaxis,:], (N,1))
    nz = np.tile(np.array([[0,0,1]]), (N, 1))

    #repeat all dot product (e.g. kz & z, q & R) to size n x 3
    kz_dotz = R[:,2] * k[-1]
    kz_dotz = np.tile(kz_dotz[:,np.newaxis], (1,3))

    q_dotR = np.einsum('i,ni->n', q, R)
    q_dotR = np.tile(q_dotR[:,np.newaxis], (1,3))

    qk = (q_norm / k_norm) * np.ones((N,3))
    zk = (kz / k_norm) * np.ones((N,3))

    # putting everything together to final TE, TM modes
    fte = np.exp(1j * q_dotR) * np.sin(kz_dotz) * eta

    ftm = np.exp(1j * q_dotR) * (qk * np.cos(kz_dotz) * nz - 1j * zk * np.sin(kz_dotz) * nq)

    return fte, ftm
            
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
    def __init__(
        self, Lx, Ly, Lz, k_vector_int
        ):

        self.box_dim = np.array([Lx, Ly, Lz])
        self.calculate_kvector(k_vector_int, update = True)

    def calculate_kvector(self, k_vector_int, update = True):

        k_vector = np.zeros(k_vector_int.shape)

        k_vector[:,0] = k_vector_int[:,0] * 2 * np.pi / self.box_dim[0]
        k_vector[:,1] = k_vector_int[:,1] * 2 * np.pi / self.box_dim[1]
        k_vector[:,2] = k_vector_int[:,2] * 1 * np.pi / self.box_dim[2]

        if update: 
            self.update_kvector(k_vector)
            self.n_modes = self.k_vector.shape[0]

        return k_vector

    def update_kvector(self, k_vector):
        self.k_vector = k_vector

    def eval_mode_function(self, molecule, reshape = True):
        """
        Args:
        + molecule (MoleculeEnsemble object):
        """
        R = molecule.sites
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

        f_te = np.tile(f_te[:,np.newaxis,:,np.newaxis], (1,1,1,3))
        eta = np.tile(eta[:,np.newaxis,np.newaxis,:], (1,1,len(R),1))

        f_te = f_te * eta

        #TM mode, shape (k, i, m, j), 
        # k = #k-vec, m = #atoms, i = 1 (# polarize), j = 3
        coskz = np.cos(np.einsum("k,m->km",kz,R[:,-1].ravel())) * expkz
        coskz = np.tile(coskz[:,np.newaxis,:,np.newaxis],(1,1,1,3))

        sinkz = np.sin(np.einsum("k,m->km",kz,R[:,-1].ravel())) * expkz
        sinkz = np.tile(sinkz[:,np.newaxis,:,np.newaxis],(1,1,1,3))

        # calculating the (kappa / k) . z_vec       and tiling the result
        z_vec = z_vec * repeat_x3(kappa / k_val)
        z_vec = np.tile(z_vec[:,np.newaxis,np.newaxis,:], (1,1,len(R),1))

        # calculating the (   kz / k) . kappa_unit  and tiling the result
        kappa = repeat_x3(kz / k_val) * kappa_unit
        kappa = np.tile(kappa[:,np.newaxis,np.newaxis,:], (1,1,len(R),1))

        f_tm = coskz * z_vec - 1j * sinkz * kappa

        # concatenate along the i axis => 2 polarize
        f_r = np.concatenate((f_te, f_tm), axis = 1)

        if reshape:
            f_r = f_r.reshape(len(k_val) * 2, R.shape[0], 3)

        return f_r

    def get_omega(self, repeat = True, in_cm = False):
        omega = CONST.c * np.sqrt(
            np.einsum('ki,ki->k', self.k_vector, self.k_vector) )
        if repeat:
            omega  = np.repeat(omega, 2)
        if in_cm:
            omega = CONST.convert_wavenumber_cm(omega)
        return omega

    def get_hessian_diag(self):
        dqdq = (self.get_omega())**2
        dpdp = np.repeat(
                np.ones(self.k_vector.shape[0]), 2
            )

        return dqdq, dpdp

def generate_kvector_int(max_q):
    kvec_list = []
    # [kx, ky, 1]-type 
    for i in range(max_q):
        for j in range(max_q):
            kvec_list.append([i,j,1])

    return np.array(kvec_list)

#def stratify_kvec(max_q):

if __name__ == '__main__':
    """
    Benzene active modes: [0.01413824 0.01414164]
    Complex active modes: [0.01417095 0.01418425]
    """
    print(
        CONST.convert_wavenumber(np.array([3103, 3111]))
        )

    Lz = np.pi * 1 / (0.01413824 / CONST.c)
    Lx = Lz # 3000000
    Ly = Lz # 3000000

    k_vector_int = np.array([
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
        [2, 0, 1], [0, 2, 1], [2, 1, 1], [1, 2, 1],
        [2, 2, 1],
        [3, 0, 1], [0, 3, 1], [3, 1, 1], [1, 3, 1],
        [3, 2, 1], [2, 3, 1], [3, 3, 1]
    ])

    field = MultimodeOpticalCavity(
        Lx=Lx, Ly=Ly, Lz=Lz, k_vector_int=k_vector_int
        )
    k_vec = field.k_vector

    np.random.seed(100)
    R = np.random.rand(1,3)
    fr = field.eval_cavity_mode_function(R)
    print(fr[6])

    print('___________')
    fte,ftm = cavity_single_mode_function(k_vec[6], R)    
    print(fte)
    print(ftm)




