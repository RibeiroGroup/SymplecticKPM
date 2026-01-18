import time
import os, sys
import argparse
import numpy as np

sys.path.append(os.getcwd() + '/core')

import phonon as PHON
import electromagnetic as EM
import constant as CONST

from core.nufft import NUFFT

parser = argparse.ArgumentParser()
parser.add_argument("--N_phonon" , '-n', type=int, default=100)
args = parser.parse_args()

N_phonon = args.N_phonon
wM = 400 # 1/cm
wM_ = CONST.convert_wavenumber(wM)

# reduced mass
red_mass = 1.6e-26 / 9.109e-31

#######################################
# CAVITY DIMENSION AND INITIALIZATION #
#######################################

Lz = EM.calculate_cavity_length(wM)

# Length of the cavity along x and y direction
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
LxScale = 0.2
Lx = Lz * LxScale * N_phonon

Ly = Lx

Lx = np.max([Lx, Lz])
Ly = np.max([Ly, Lz])
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
maximum_cavity_frequency = 1000 # cm^{-1}
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

field = EM.OpticalCavity(Lx = Lx, Ly = Ly, Lz = Lz)

################## 
# FIELD K-VECTOR #
##################

kvector = np.array([[i,0,1] for i in range(N_phonon // 2)])
num_kvec = kvector.shape[0]

field.calculate_kvector(kvector, update = True)

###############################
# PHONON GRID INITIALIZATION ##
###############################

# distance between two grid points
a_x = (Lx - 20) / N_phonon
Ny = 1
Nz = 1
a = a_x

phonon = PHON.Phonon(
    cavity_box = (Lx, Ly, Lz), a = a, Nx = N_phonon, Ny = Ny, Nz = Nz,
    mass = red_mass, frequency = wM_, random_seed = 1
)

##### EVALUATION OF THE FIELD MODE FUNCTION #####
start = time.time()

fte, ftm = field.eval_mode_function(phonon.sites)

fte_dot_u = np.einsum('kmi,mi->km',fte,phonon.u) 
ftm_dot_u = np.einsum('kmi,mi->km',ftm,phonon.u)

##### TARGET #####

nvec = 10
rng = np.random.default_rng(100)
stocvec = rng.choice([0,1], size = (nvec,N_phonon))

target = np.imag(fte_dot_u) @ stocvec.T
target2 = np.imag(ftm_dot_u) @ stocvec.T

print('Runtime: ', time.time() - start)



##### CONSTRUCTING A HESSIAN OPERATOR #####

class PhononPolaritonHessianOperator:
    def __init__(self, phonon, field):

        self.fft = NUFFT(
            R = phonon.sites, 
            K = field.k_vector_int ,
            Lx = phonon.Lx, 
            Ly = phonon.Ly, 
            Lz = phonon.Lz, 
            Omega_R = 1
            )

        self.phonon = phonon
        self.field = field

        self.N1 = self.phonon.N_phonon
        self.N2 = len(self.field.k_vector) * 2
        self.N = self.N1 + self.N2
        
        self.diagonal = np.hstack([
            [phonon.wM ** 2] * len(self.phonon.sites),
            np.tile(field.omega, 2) ** 2,
            [1 / (phonon.M)]  * len(self.phonon.sites),
            [1] * len(field.omega) * 2
            ])

    def _vecdot_diagonal(self, vec):

        diagonal = self.diagonal[np.newaxis, :] 

        return vec * diagonal

    def _vecdot_leftmost_column_blocks(self, vec1):

        self.v_ux = np.array(
                np.tile(self.phonon.u[:,0][np.newaxis,:], (nvec,1)) * vec1, dtype = np.complex128
                )

        self.v_uy = np.array(
                np.tile(self.phonon.u[:,1][np.newaxis,:], (nvec,1)) * vec1, dtype = np.complex128
                )

        self.v_uz = np.array(
                np.tile(self.phonon.u[:,2][np.newaxis,:], (nvec,1)) * vec1, dtype = np.complex128
                )

        sum_sin_x, sum_cos_x = fast_mode.sum_over_kvector(v_ux) # shape nvec x n_kvec
        sum_sin_y, sum_cos_y = fast_mode.sum_over_kvector(v_uy)
        sum_sin_z, sum_cos_z = fast_mode.sum_over_kvector(v_uz)

        sum_sin = np.stack([sum_sin_x, sum_sin_y, sum_sin_z], axis=2)  # (nvec, n_kvec, 3)
        sum_cos = np.stack([sum_cos_x, sum_cos_y, sum_cos_z], axis=2)  # (nvec, n_kvec, 3)
        
        # TE mode

        vecdot_te = Omega_R * (sum_sin * field.eta[None, :, :]).sum(axis=2)         # (nvec, n_kvec)

        # TM mode
        vecdot_tm = 0

        q_over_k = (field.kappa / field.k_val)[None, :]
        vecdot_tm += Omega_R * (sum_cos * field.z_vec[None, :, :]).sum(axis=2) * q_over_k         # (nvec, n_kvec)

        z_over_k = (field.k_vector[:,2] / field.k_val)[None, :]
        vecdot_tm -= 1j * * Omega_R * (sum_sin * field.kappa_unit[None, :, :]).sum(axis=2) * z_over_k        # (nvec, n_kvec)

        w2 = np.vstack([vecdot_te.imag, vecdot_tm.imag])
        w4 = np.vstack([vecdot_te.real, vecdot_tm.real])

        return w2, w4

    def _vecdot_topmost_row_blocks(self, vec1):

        pass

    def vecdot(self, vec):
        """
        Evaluate the multiplication between the pseudo-Hessian matrix and the probe vector
        """
        
        assert len(vec.shape) == 2 and vec.shape[1] == 2 * self.N
        nvec = vec.shape[0]

        result = np.zeros(vec.shape)

        vec1 = vec[:, self.N1]
        vec2 = vec[:, self.N1 : self.N]
        vec3 = vec[:, self.N  : self.N + self.N1]
        vec4 = vec[:, self.N + self.N1 : 2 * self.N]
        
        w_diagonal = self._vecdot_diagonal(vec)

        w2, w4 = self._vecdot_leftmost_column_blocks(vec1)

##### APPLYING FINUFFT #####


print(np.sum(tm_sum.imag))
print(np.sum(target2))
