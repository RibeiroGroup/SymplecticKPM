import numpy as np
from scipy.sparse.linalg import LinearOperator

import scipy.constants as CONST

# Hartree energy
Eh,_,_ = CONST.physical_constants['Hartree energy']
m_au,_,_ = CONST.physical_constants['atomic mass constant']
a0,_,_ = CONST.physical_constants['Bohr radius']

# Boltzmann constant in a.u.: Eh/K
Kb = CONST.k / Eh
CONST_c = 137

class BaseField:
    def __init__(self, Lx, Ly, Lz, k_vector_int = None):
        self.Lx = Lx
        self.Ly = Ly
        self.Lz = Lz
        self.V = Lx * Ly * Lz

        if k_vector_int is not None:
            _ = self.update_kvector(k_vector_int)

        self.k_prefactor = None
    
    def __len__(self):
        return self.N_photon

    def update_N_photon(self, k_vector_int):

        self.N_photon = len(k_vector_int) * 2

    def process_kvector(self, k_vector_int):
        """
        Calculating the k-vectors from the list of integers k_vector_int
        """
        if k_vector_int.ndim != 2 or k_vector_int.shape[1] != 3:
            raise ValueError("k_vector_int must have shape (n_modes, 3)")

        if isinstance(self.k_prefactor, np.ndarray):
            assert self.k_prefactor.ndim == 1 and len(self.k_prefactor) == 3
            dim = np.array([self.Lx, self.Ly, self.Lz])
            k_vector = k_vector_int * (np.pi * self.k_prefactor / dim)[None, :]
        else:
            raise NotImplementedError("self.k_prefactor is None. The class may not be implemented!")

        omega = CONST_c * np.sqrt(np.einsum('ki,ki->k', k_vector, k_vector) )

        return k_vector, omega

    def update_kvector(self, k_vector_int):
    
        k_vector, omega = self.process_kvector(k_vector_int)

        self.k_vector = k_vector
        self.k_vector_int = k_vector_int
        self.omega = omega
        self.n_modes = self.k_vector.shape[0]

        self.k_val = np.sqrt(np.einsum("ni,ni->n",self.k_vector,self.k_vector)) 

    def get_hessian(self, form, dtype = np.complex64):

        frequencies = np.tile(self.omega, 2)
        if form == 'matrix':
            return generate_hessian_matrix(frequencies=frequencies, dtype = dtype)
        elif form == 'operator':
            return OpticalCavityHessian(frequencies=frequencies, dtype = dtype)
        raise ValueError(f"Unsupported Hessian form: {form}")

class OpticalCavity(BaseField):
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

        super().__init__(Lx, Ly, Lz, k_vector_int)    

        self.k_prefactor = np.array([2,2,1])

    def update_kvector(self, k_vector_int):

        super().update_kvector(k_vector_int)
    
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

        self.update_N_photon(k_vector_int)

    def eval_mode_function(self, R):
        """
        Evaluate the mode function of the electromagnetic field at the given spatial position
            f_te(R) = exp(kappa . Rxy) * sin(kz * Rz) * eta
            f_tm(R) = exp(kappa . Rxy) * [
                (|q| / |k|) * cos(kz * Rz) - i * (kz / |k|) * sin(kz * Rz)
                ]
        Args:
        + R (np.ndarray): position
        + k_indices (list[int] or None): optional subset of modes to evaluate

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

        f_te = np.tile(f_te[:,:,np.newaxis], (1,1,3))
        eta = np.tile(eta[:,np.newaxis,:], (1,len(R),1))

        f_te = f_te * eta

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

        return f_te, f_tm

class WaveGuide1D(BaseField):
    def __init__(self, Lx, Ly, Lz, k_vector_int=None):

        super().__init__(Lx, Ly, Lz, k_vector_int)

        self.k_prefactor = np.array([1,1,2])

    def update_kvector(self, k_vector_int):

        super().update_kvector(k_vector_int)

    def eval_mode_function(self, z):
        """
        f(z; k, TM) = 
        """


def generate_hessian_matrix(frequencies, dtype = np.complex64):

    N_half = len(frequencies)

    hessian = np.zeros((2 * N_half, 2 * N_half))
    diagonal = np.hstack([frequencies ** 2, np.ones(N_half)])

    np.fill_diagonal(hessian, diagonal)

    return np.asarray(hessian, dtype = dtype)

class OpticalCavityHessian(LinearOperator):
    def __init__(
            self,
            frequencies : np.ndarray,
            dtype = np.complex64
            ):

        self.frequencies = np.asarray(frequencies, dtype=np.float64)
        self.N_half = len(self.frequencies)
        self.dtype = dtype

        super().__init__(
            shape = (2 * self.N_half, 2 * self.N_half),
            dtype = dtype
            )

    def _matvec(self, x):

        x = np.asarray(x)
        input_was_column = x.ndim == 2 and x.shape[1] == 1
        if input_was_column:
            x = x[:, 0]
        elif x.ndim != 1:
            raise ValueError(
                "OpticalCavityHessian._matvec expects a one-dimensional vector "
                f"or a single-column vector, got shape {x.shape}."
            )
        if x.shape[0] != self.shape[1]:
            raise ValueError(
                "OpticalCavityHessian._matvec received a vector with incompatible "
                f"length {x.shape[0]}; expected {self.shape[1]}."
            )

        result = self._matmat(x[:, None])[:, 0]
        if input_was_column:
            return result[:, None]
        return result

    def _matmat(self, X):
        X = np.asarray(X)

        q = X[: self.N_half, :]
        p = X[self.N_half :, :]

        result = np.zeros(X.shape, dtype=self.dtype)
        result_q = result[: self.N_half, :]
        result_p = result[self.N_half :, :]

        result_q += (self.frequencies ** 2)[:, None] * q
        result_p += p

        return result

    def _rmatvec(self, x):
        return self._matvec(x)

    def _rmatmat(self, X):
        return self._matmat(X)

def repeat_x3(array):
    array = np.tile(
        array[:,np.newaxis], (1,3))
    return array

def calculate_cavity_length(cavity_freq):
    return np.pi / (convert_wavenumber(cavity_freq) / CONST_c)

def calculate_cavity_Lx(maximum_freq, base_freq, max_nx):
    wx = np.sqrt(maximum_freq**2 - base_freq**2) / (2 * max_nx)
    return calculate_cavity_length(wx)

def convert_wavenumber(array):
    """
    Convert wavenumber in cm^-1 to frequency in (time a.u.)^-1
    Args:
    + array (np.array or list): array of wavenumbers
    """
    array = np.array(array)
    freq =  (CONST.c * 10**2) * array * CONST.h / Eh
    return freq

def to_cm(array):
    """
    Convert wavenumber back to  cm^-1 from (time a.u.)^-1
    Args:
    + array (np.array or list): array of wavenumbers
    """
    array = np.array(array)
    freq =  array / ((CONST.c * 10**2) * CONST.h / Eh)
    return freq
