import os, sys
import numpy as np

sys.path.append(os.getcwd() + '/core')

import phonon as PHON
import electromagnetic as EM
import constant as CONST
from core.nufft import NUFFT

N_phonon = 200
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

print(Lx)
print(Ly)
print(Lz)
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

fte, ftm = field.eval_mode_function(phonon.sites)

fte_dot_u = np.einsum('kmi,mi->km',fte,phonon.u) 
ftm_dot_u = np.einsum('kmi,mi->km',ftm,phonon.u)

##### TARGET #####

nvec = 10
rng = np.random.default_rng(100)
stocvec = rng.choice([0,1], size = (nvec,N_phonon))

target = np.imag(fte_dot_u) @ stocvec.T
print(target.shape)

##### APPLYING FINUFFT #####

fast_mode = NUFFT(
        R = phonon.sites, 
        K = field.k_vector_int ,
        Lx = phonon.Lx, 
        Ly = phonon.Ly, 
        Lz = phonon.Lz, 
        Omega_R = 1
        )

v_ux = np.array(
        np.tile(phonon.u[:,0][np.newaxis,:], (nvec,1)) * stocvec, dtype = np.complex128
        )

v_uy = np.array(
        np.tile(phonon.u[:,1][np.newaxis,:], (nvec,1)) * stocvec, dtype = np.complex128
        )

v_uz = np.array(
        np.tile(phonon.u[:,2][np.newaxis,:], (nvec,1)) * stocvec, dtype = np.complex128
        )

sum_sin_x, sum_cos_x = fast_mode.sum_over_kvector(v_ux) # shape nvec x n_kvec
sum_sin_y, sum_cos_y = fast_mode.sum_over_kvector(v_uy)
sum_sin_z, sum_cos_z = fast_mode.sum_over_kvector(v_uz)

sum_sin = np.concatenate([sum_sin_x, sum_sin_y, sum_sin_z])

# TE mode

