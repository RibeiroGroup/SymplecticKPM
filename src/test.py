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

hessian = phonon.get_hessian(field, Omega_R = 1)

target = hessian() @ stocvec.T

##### CONSTRUCTING A HESSIAN OPERATOR #####

class PhononPolaritonHessianOperator:
    """
    Object for representing the Pseudo-Hessian matrix as an operator.
    Note that the Hessian matrix has the form:
    [ Phi  I^T  0    R^T ]
    [ I    Q_C  0    0   ]
    [ 0    0    Pi   0   ]
    [ R    0    0    P_C ]
    for Phi the block of matter matter position-like operator
        Pi is the block of matter matter momentum-like operator
        Q_C, P_C are block of photon position and momentum operator
        I, R are the imaginary and real of the photon - phonon interaction
    """
    def __init__(self, phonon, field, Omega_R):
        """
        Args:
            + phonon (core.phonon.Phonon).
            + field (core.electromagnetic.OpticalCavity)
            + Omega_R (float): the coupling strength
        """

        self.fft = NUFFT(
            R = phonon.sites, 
            K = field.k_vector_int ,
            Lx = phonon.Lx, 
            Ly = phonon.Ly, 
            Lz = phonon.Lz, 
            Omega_R = Omega_R
            )

        self.phonon = phonon
        self.field = field

        # Number of phonon modes
        self.N1 = self.phonon.N_phonon
        # Number of EM modes (half of which is the number of k-vectors)
        self.N2 = len(self.field.k_vector) * 2

        self.N = self.N1 + self.N2

        self.wC = field.omega
        self.wC2 = np.tile(self.wC, 2)
        
        self.diagonal = np.hstack([
            [phonon.M * phonon.wM ** 2] * len(self.phonon.sites),
            self.wC2 ** 2,
            [1 / (phonon.M)]  * len(self.phonon.sites),
            [1] * len(field.omega) * 2
            ])

        self.g = Omega_R

    def _vecdot_diagonal(self, vec):
        """
        Helper method for calculating the matrix-vector product between
        the Hessian diagonal and the stochastic vector.
        """

        dse = np.array([self.g ** 2 / 2] * self.N1) 

        diagonal = self.diagonal.copy()

        diagonal[:self.N1] += dse

        diagonal = diagonal[np.newaxis, :] 

        return vec * diagonal

    def _vecdot_leftmost_column_blocks(self, vec1, nvec):
        """
        Helper method for evaluating the leftmost column operation on
        the stochastic vector (see matrix form above), excluding the diagonal part

        sum over position r: w(k) = u(r) v e^{ikr}, v is stochsatic vector
        """

        v_ux = np.array(
                np.tile(self.phonon.u[:,0][np.newaxis,:], (nvec,1)) * vec1, dtype = np.complex128
                )

        v_uy = np.array(
                np.tile(self.phonon.u[:,1][np.newaxis,:], (nvec,1)) * vec1, dtype = np.complex128
                )

        v_uz = np.array(
                np.tile(self.phonon.u[:,2][np.newaxis,:], (nvec,1)) * vec1, dtype = np.complex128
                )

        sum_sin_x, sum_cos_x = self.fft.sum_over_kvector(v_ux) # shape nvec x n_kvec
        sum_sin_y, sum_cos_y = self.fft.sum_over_kvector(v_uy)
        sum_sin_z, sum_cos_z = self.fft.sum_over_kvector(v_uz)

        sum_sin = np.stack([sum_sin_x, sum_sin_y, sum_sin_z], axis=2)  # (nvec, n_kvec, 3)
        sum_cos = np.stack([sum_cos_x, sum_cos_y, sum_cos_z], axis=2)  # (nvec, n_kvec, 3)
        
        # TE mode

        vecdot_te = self.g * (sum_sin * self.field.eta[None, :, :]).sum(axis=2)         # (nvec, n_kvec)

        # TM mode
        vecdot_tm = 0

        q_over_k = (self.field.kappa / self.field.k_val)[None, :]
        vecdot_tm += self.g * (sum_cos * self.field.z_vec[None, :, :]).sum(axis=2) * q_over_k         # (nvec, n_kvec)

        z_over_k = (self.field.k_vector[:,2] / self.field.k_val)[None, :]
        vecdot_tm -= 1j * self.g * (sum_sin * self.field.kappa_unit[None, :, :]).sum(axis=2) * z_over_k        # (nvec, n_kvec)

        w2 = np.hstack([vecdot_te.imag, vecdot_tm.imag]) * self.wC2[None, :]

        w4 = np.hstack([vecdot_te.real, vecdot_tm.real])

        return w2, w4

    def _vecdot_topmost_row_blocks(self, vec2, vec4, nvec):
        """
        Helper method for evaluating the topmost column operation on
        the stochastic vector (see matrix form above), excluding the diagonal part

        sum over k-vector k: 
            w(r) = wC(k) v_k Im(epsilon_k e^{ikr}) +  v'_k Re(epsilon_k e^{ikr})

        Note to AI: Making use of the formula:
        Im((wC*vec2 + 1j*vec4) * f(R)) = wC * vec2 * Im[f(R)] + vec4 * Re[f(R)]
        """

        v_ = vec2 * self.wC2[None, :] + 1j * vec4

        v_TE = v_[:, : self.N2 // 2] # let K = self.N2 // 2 = number of kvector
        v_TM = v_[:, self.N2 // 2 :]

        # TE mode evaluation for each dimension. Each vector will have dim nvec x K
        vTE_x = self.field.eta[None, :, 0] * v_TE
        vTE_y = self.field.eta[None, :, 1] * v_TE
        vTE_z = self.field.eta[None, :, 2] * v_TE

        sum_sin_te_x, _ = self.fft.sum_over_position(vTE_x) # dim = nvec x self.N1
        sum_sin_te_y, _ = self.fft.sum_over_position(vTE_y) # self.N1 == number of phonon
        sum_sin_te_z, _ = self.fft.sum_over_position(vTE_z)

        vecdot_te = (
            sum_sin_te_x * self.phonon.u[None, :, 0]
            + sum_sin_te_y * self.phonon.u[None, :, 1]
            + sum_sin_te_z * self.phonon.u[None, :, 2]
        )

        # TM mode evaluation: f_tm = cos(kz z) * z_vec - i sin(kz z) * kappa
        q_over_k = (self.field.kappa / self.field.k_val)
        z_over_k = (self.field.k_vector[:, 2] / self.field.k_val)

        vTM_z = v_TM * (self.field.z_vec[None, :, 2] * q_over_k[None, :])
        _, sum_cos_tm_z = self.fft.sum_over_position(vTM_z)
        term_cos = sum_cos_tm_z * self.phonon.u[None, :, 2]

        vTM_x = v_TM * (self.field.kappa_unit[None, :, 0] * z_over_k[None, :])
        vTM_y = v_TM * (self.field.kappa_unit[None, :, 1] * z_over_k[None, :])

        sum_sin_tm_x, _ = self.fft.sum_over_position(vTM_x)
        sum_sin_tm_y, _ = self.fft.sum_over_position(vTM_y)
        term_sin = (
            sum_sin_tm_x * self.phonon.u[None, :, 0]
            + sum_sin_tm_y * self.phonon.u[None, :, 1]
        )

        vecdot_tm = term_cos - 1j * term_sin

        w1 = self.g * np.imag(vecdot_te + vecdot_tm)

        return w1


    def vecdot(self, vec):
        """
        Evaluate the multiplication between the pseudo-Hessian matrix and the probe vector
        """
        
        assert len(vec.shape) == 2 and vec.shape[1] == 2 * self.N
        nvec = vec.shape[0]

        result = np.zeros(vec.shape)

        vec1 = vec[:,         : self.N1]
        vec2 = vec[:, self.N1 : self.N ]
        vec3 = vec[:, self.N  : self.N + self.N1]
        vec4 = vec[:, self.N + self.N1 : 2 * self.N]
        
        w = self._vecdot_diagonal(vec)

        w2, w4 = self._vecdot_leftmost_column_blocks(vec1, nvec)

        w[: , self.N1 : self.N] += w2
        w[: , self.N + self.N1 : 2 * self.N] += w4

        w1 = self._vecdot_topmost_row_blocks(vec2, vec4, nvec)
        w[:, : self.N1] += w1

        return w.T

##### TESTING THE HESSIAN OPERATOR #####
hessian_operator = PhononPolaritonHessianOperator(field = field, phonon = phonon, Omega_R = 1)

w = hessian_operator.vecdot(stocvec)

# sanity check: summed absolute difference should be near zero
diff_sum = np.sum(np.abs(target - w))
max_sum = np.max(np.abs(target - w))
print("Sum abs diff (target - operator):", diff_sum)
print("max abs diff (target - operator):", max_sum)
