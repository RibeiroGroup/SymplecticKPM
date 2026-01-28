import time
import os, sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

from scipy.sparse.linalg import eigs

sys.path.append(os.getcwd() + '/core')

import phonon as PHON
import phonon_coupling as POL
import electromagnetic as EM
import constant as CONST

import kpm as KPM
import kpm2 as KPM2

parser = argparse.ArgumentParser()
parser.add_argument("--N_phonon" , '-n', type=int, default=100)
args = parser.parse_args()

N_phonon = args.N_phonon
wM = 400 # 1/cm
wM_ = CONST.convert_wavenumber(wM)

# reduced mass
red_mass = 1.6e-26 / 9.109e-31

#@@@@@@@@@@@@@@@@@@@@
# ADJUSTABLE PARAMETERS
#@@@@@@@@@@@@@@@@@@@@
# COUPLING STRENGTH #
#@@@@@@@@@@@@@@@@@@@@
Omega_R = CONST.convert_wavenumber(200) * np.sqrt(red_mass / N_phonon)
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
maximum_cavity_frequency = 1000 # cm^{-1}
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
# Ratio of Lx and Lz
LxScale = 0.5 
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

#######################################
# CAVITY DIMENSION AND INITIALIZATION #
#######################################

Lz = EM.calculate_cavity_length(wM)

Lx = Lz * LxScale * N_phonon

Ly = Lx

Lx = np.max([Lx, Lz])
Ly = np.max([Ly, Lz])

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

# constructing the Hessian matrix and operator instances
hessian_matrix = POL.construct_hessian_matrix(
    field = field, phonon = phonon, 
    Omega_R = Omega_R
)

hessian_operator = POL.PhononPolaritonHessianOperator(
    phonon = phonon, field = field, Omega_R = Omega_R
)

np.linalg.cholesky(hessian_matrix())
jk = KPM.getJK(hessian_matrix())
Emax = abs(eigs(-1j * jk, 1, return_eigenvectors = False)[0].real)

K_dim = (hessian_matrix.N_photon + hessian_matrix.N_phonon) * 2

Pi = KPM2.PhotonProjector(
    K_dim  = K_dim,
    photon_indices = hessian_matrix.photon_indices
)

matrix_kpm = KPM2.KPM(
    K_dim = K_dim, 
    K_operator = hessian_operator,
    Pi_operator = Pi,
    Emax = Emax
    )

matrix_kpm_result = matrix_kpm(
    seed = 1, max_moment = 400, nvecs = 16
)

print(matrix_kpm_result.rho_ph)

fig,ax = plt.subplots()

ax.plot(
    CONST.to_cm(matrix_kpm_result.E),
    matrix_kpm_result.rho_ph
)

fig.savefig('figure/test.jpeg', dpi = 600)
