import numpy as np

class BaseField:
    def __init__(self, Lx, Ly, Lz):

        self.Lx, self.Ly, self.Lz = Lx, Ly, Lz
        self.V = Lx * Ly * Lz

class WaveGuide(BaseField):
    def __init__(
            self, 
            Lx, 
            Ly, 
            Lz,
            mnl_vectors,
            ignore_V = False
            ):

        super().__init__(Lx, Ly, Lz)
        if ignore_V: self.V = 1

        if not isinstance(mnl_vectors, np.ndarray) or mnl_vectors.ndim != 2 or mnl_vectors.shape[1] != 3:
            raise ValueError("mnl_vectors must be a numpy array with shape (n_modes, 3)")

        dim = np.array([[Lx, Ly, Lz / 2]])
        self.mnl_vectors = mnl_vectors
        self.k_vectors = np.pi * mnl_vectors / dim
        
        self.kc = np.sqrt(self.k_vectors[:,0] ** 2 + self.k_vectors[:,1] ** 2)
        self.k = np.sqrt(np.einsum("ki,ki->k", self.k_vectors, self.k_vectors))

        if np.any(self.kc == 0.0):
            raise ValueError("TM0 mode is not allow in WaveGuide! ")

        self.pre_factor = np.array(
                [1 if i == 0 else 2 for i in self.k_vectors[:,0]]
            ) * np.array(
                [1 if i == 0 else 2 for i in self.k_vectors[:,1]]
            )

    def _kxR(self, R, index = None):

        if index is None:
            return np.einsum('ki,mi->km',self.k_vectors, R)
        else:
            if not isinstance(index, int) or index < 0 or index >= 3:
                raise ValueError("index must be an integer in [0, 2]")
            return np.einsum('k,m->km',self.k_vectors[:,index], R[:,index])

    def _check_R(self, R):
        R = np.asarray(R)
        if R.ndim != 2 or R.shape[1] != 3:
            raise ValueError("R must have shape (n_samples, 3)")
        return R

    def _mode_prefactor(self):
        return np.sqrt(self.pre_factor / self.V)

    def _eval_mode_function_TE(self, R):

        R = self._check_R(R)

        n_samples = R.shape[0]

        prefactor = self._mode_prefactor()
        phase = np.exp(1j * self._kxR(R, 2))
        
        fx = -(prefactor * self.k_vectors[:,1] / self.kc)[:, None] * \
            np.cos(self._kxR(R, 0)) * np.sin(self._kxR(R, 1)) * phase
        
        fy = (prefactor * self.k_vectors[:,0] / self.kc)[:, None] * \
            np.sin(self._kxR(R, 0)) * np.cos(self._kxR(R, 1)) * phase
        
        fz = np.zeros((len(self.k_vectors), n_samples), dtype = complex)

        return np.concatenate(
            [fx[:,:,None], fy[:,:,None], fz[:,:,None]],
            axis = 2
            )

    def _eval_mode_function_TM(self, R, orientation = None):

        R = self._check_R(R)

        prefactor = self._mode_prefactor()
        phase = np.exp(1j * self._kxR(R, 2))

        x = self._kxR(R, 0)
        y = self._kxR(R, 1)

        transverse_scale = (1j * prefactor * self.k_vectors[:, 2] / (self.kc * self.k))[:, None]
        longitudinal_scale = (prefactor * self.kc / self.k)[:, None]

        d_scalar_x = self.k_vectors[:, 0, None] * np.cos(x) * np.sin(y) * phase
        fx = transverse_scale * d_scalar_x

        d_scalar_y = self.k_vectors[:, 1, None] * np.sin(x) * np.cos(y) * phase
        fy = transverse_scale * d_scalar_y

        scalar = np.sin(x) * np.sin(y) * phase
        fz = longitudinal_scale * scalar

        return np.concatenate(
            [fx[:,:,None], fy[:,:,None], fz[:,:,None]],
            axis = 2
            )

    def eval_mode_function(self, R):
        return self._eval_mode_function_TE(R), self._eval_mode_function_TM(R)
    
    def eval_mode_function_z_projection(self, R):

        R = self._check_R(R)

        prefactor = self._mode_prefactor()
        phase = np.exp(1j * self._kxR(R, 2))

        x = self._kxR(R, 0)
        y = self._kxR(R, 1)

        longitudinal_scale = (prefactor * self.kc / self.k)[:, None]

        scalar = np.sin(x) * np.sin(y) * phase
        fz = longitudinal_scale * scalar

        return fz