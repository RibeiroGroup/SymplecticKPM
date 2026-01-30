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

import output as OUT

import warnings
warnings.filterwarnings("ignore", category = numba.NumbaPerformanceWarning)

parser = argparse.ArgumentParser()

parser.add_argument('seed', type = int)
parser.add_argument(
    '--system_dim', '-dim', type = int, default = 1, help = 'Number of dimension of the system (1 or 3 only)'
)
parser.add_argument(
    '--N_phonon', '-N', type = int, default = 100, 
    help = 'Number of Phonon grid along the x (or y, depend on system_dim) direction'
)
parser.add_argument(
    '--Ny_phonon', '-Ny', type = int, default = 10, 
    help = 'Number of Phonon grid along the x (or y, depend on system_dim) direction'
)
parser.add_argument(
    '--Nz_phonon', '-Nz', type = int, default = 1, help = 'Number of Phonon grid along the z direction'
)

parser.add_argument(
    '--off_res', '-o', type = float, default = 0, help = 'How much the cavity is off-resonant compared to the phonon mode?'
)
parser.add_argument(
    '--g', '-g', type = float, default = 0.25, help = 'Rabi splitting as multiplier of phonon frequency (400/cm)'
)
parser.add_argument('--LxScale', type = float, default = 0.2, help = 'scale parameter a for Lx = a * Lz')
parser.add_argument('--LyScale', type = float, default = 0.2, help = 'scale parameter a for Ly = a * Lz')
parser.add_argument('--max_freq', type = float, default = 2000, help = 'maximum cavity frequency')

args = parser.parse_args()

system_dim = args.system_dim
assert system_dim == 1 or system_dim == 3

##############################################
# PHONON FREQUENCY AND NUMBER OF GRID POINTS #
##############################################
# Using MgO transverse optical mode from literature
wM = 400 # 1/cm
wM_ = CONST.convert_wavenumber(wM)

# reduced mass
red_mass = 1.6e-26 / 9.109e-31

#######################################
# CAVITY DIMENSION AND INITIALIZATION #
#######################################
Lz = EM.calculate_cavity_length(wM + args.off_res)

# Length of the cavity along x and y direction
# The length of the cavity along these directions are 
# taken as ratio with the Lz cavity length
LxScale = args.LxScale
Lx = Lz * LxScale * args.N_phonon

LyScale = args.LyScale
Ly = Lz * LyScale * args.Ny_phonon if args.system_dim == 3 else Lx

Lx = np.max([Lx, Lz])
Ly = np.max([Ly, Lz])

print('CAVITY length alon x-dim Lx = ', Lx)
print('CAVITY length alon x-dim Lx = ', Ly)
print('CAVITY length alon x-dim Lx = ', Lz)

########################
# CAVITY FIELD SETTING #
########################

# maximum cavity frequency
maximum_cavity_frequency = args.max_freq 

field = EM.OpticalCavity(Lx = Lx, Ly = Ly, Lz = Lz)

if system_dim == 1:
    kvector = np.array([[i,0,1] for i in range(args.N_phonon // 2)])

elif system_dim == 3:
    kvector = EM.generate_all_kvector(field, maximum_cavity_frequency) 

print('There are a total of ',len(kvector), ' k-vectors.')

field.calculate_kvector(kvector, update = True)

###############################
# PHONON GRID INITIALIZATION ##
###############################

N_phonon = args.N_phonon

# distance between two grid points
a_x = (Lx - 20) / N_phonon
if system_dim == 1:
    Ny = 1
    Nz = 1
    a = a_x
else:
    Ny = args.Ny_phonon
    a_y = (Ly - 20) / Ny
    Nz = args.Nz_phonon
    a_z = (Lz - 20) / Nz
    a = np.min([a_x, a_y, a_z])

phonon = PHON.Phonon(
    cavity_box = (Lx, Ly, Lz), a = a, Nx = N_phonon, Ny = Ny, Nz = Nz,
    mass = red_mass, frequency = wM_, random_seed = args.seed
)

g = CONST.convert_wavenumber(wM * args.g) * np.sqrt(red_mass) / np.sqrt(N_phonon)

hessian_operator = POL.PhononPolaritonHessianOperator(
    phonon = phonon, field = field, Omega_R = g, nthreads = None
    )

rng = np.random.default_rng(args.seed)

stocvec = rng.normal(size = hessian_operator.N * 2)

Emax = hessian_operator.power_iteration(stocvec, max_iter = 100, tol = 1e-5)
print(Emax)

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
    'Emax' : Emax
}

with open(f'experiment/pickle_system/system_{args.seed}.pkl', 'wb') as handle:
    pickle.dump(system, handle)
