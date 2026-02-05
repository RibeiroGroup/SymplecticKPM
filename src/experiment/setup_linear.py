############################################
# RUNNING SCRIPT FOR SYSTEM #1 #############
############################################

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
import kpm2 as KPM
from kpm import getJK
import phonon_coupling as POL
import symplectic as SYM
import constant as CONST

sys.path.append(os.getcwd() + '/experiment')

import warnings
warnings.filterwarnings("ignore", category = numba.NumbaPerformanceWarning)

parser = argparse.ArgumentParser(description = '''
    Set up and store a series of 1D (linear) phonon system.
    ''')

parser.add_argument('seed', type = int)
parser.add_argument(
    '--min-phonon', type = int, default = 100, 
    help = 'Minimum number of Phonon grid along the x (or y, depend on system_dim) direction'
)
parser.add_argument(
    '--max-phonon', type = int, default = 2000, 
    help = 'Maximum number of Phonon grid along the x (or y, depend on system_dim) direction'
)
parser.add_argument(
    '--pace', type = int, default = 100, 
    help = 'Pacing Number of Phonon'
)
parser.add_argument(
    '--off_res', '-o', type = float, default = 0, help = 'How much the cavity is off-resonant compared to the phonon mode?'
)
parser.add_argument(
    '--g', '-g', type = float, default = 0.25, help = 'Rabi splitting as multiplier of phonon frequency (400/cm)'
)
parser.add_argument('--LxScale', type = float, default = 0.5, help = 'scale parameter a for Lx = a * Lz * N_phonon')

args = parser.parse_args()
##############################################
# NUMEBER PHONONs INDEPENDENT PARAMETER ######
##############################################
# Using MgO transverse optical mode from literature
wM = 400 # 1/cm
wM_ = CONST.convert_wavenumber(wM)

# MgO reduced mass
red_mass = 1.6e-26 / 9.109e-31

Lz = EM.calculate_cavity_length(wM + args.off_res)


for N_phonon in np.arange(args.min_phonon, args.max_phonon + args.pace, args.pace):
    # Length of the cavity along x and y direction
    # The length of the cavity along these directions are 
    # taken as ratio with the Lz cavity length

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

    pickle_out_path = f'experiment/linear_systems/pickle_jar/S{args.seed}_N{N_phonon}.pkl'
    with open(pickle_out_path, 'wb') as handle:
        pickle.dump(system, handle)

    print('Save system to: ', pickle_out_path)
