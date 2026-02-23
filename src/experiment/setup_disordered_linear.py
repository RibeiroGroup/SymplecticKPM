import time
import pickle
import argparse
import sys, os

import numpy as np
import numba
from scipy.sparse.linalg import eigs

sys.path.append(os.getcwd() + '/core')

import phonon as PHON
import electromagnetic as EM
import phonon_coupling as POL
import constant as CONST

pickle_out_path = f'experiment/disordered_linear_systems/pickle_jar/S{args.seed}_N{N_phonon}.pkl'

##############################################
# NUMEBER PHONONs INDEPENDENT PARAMETER ######
##############################################
# Using MgO transverse optical mode from literature
wM = 400 # 1/cm
wM_ = CONST.convert_wavenumber(wM)

# MgO reduced mass
red_mass = 1.6e-26 / 9.109e-31

Lz = EM.calculate_cavity_length(wM + args.off_res)

Lx = Ly = Lz * args.LxScale * N_phonon

########################
# CAVITY FIELD SETTING #
########################

field = EM.OpticalCavity(Lx = Lx, Ly = Ly, Lz = Lz)

kvector = np.array([[i,0,1] for i in range(N_phonon // 2)])

print('There are a total of ',len(kvector), ' k-vectors.')

field.calculate_kvector(kvector, update = True)

###############################
# PHONON GRID INITIALIZATION ##
###############################

# distance between two grid points
a_x = (Lx - 20) / N_phonon
Ny = Nz = 1

phonon = PHON.Phonon(
    cavity_box = (Lx, Ly, Lz), a = a_x, Nx = N_phonon, Ny = Ny, Nz = Nz,
    mass = red_mass, frequency = wM_, random_seed = args.seed
)

g = CONST.convert_wavenumber(wM * args.g) * np.sqrt(red_mass) / np.sqrt(N_phonon)

hessian_matrix = POL.construct_hessian_matrix(
    phonon = phonon, field = field, Omega_R = g
    )

np.linalg.cholesky(hessian_matrix())

mJKJK = -getJK(hessian_matrix()) @ getJK(hessian_matrix())
Emax2 = np.sqrt(eigs(mJKJK,1,return_eigenvectors = False)[0].real)
print(Emax2)

print('##### PREVIEW MODE #####')
print('----- FIELD        -----')
w_field = CONST.to_cm(field.omega)
print('Minimum cavity frequency: ', np.min(w_field))
print('Maximum cavity frequency: ', np.max(w_field))
print('Number of photonic modes: ', len(w_field))

print('----- PHONON        -----')
print('Number of Phonon grid point', len(phonon.sites))

system = {
    'phonon' : phonon,
    'field' : field,
    'Omega_R' : g,
    'Emax' : Emax2
}

with open(pickle_out_path, 'wb') as handle:
    pickle.dump(system, handle)
