"""
This is a script for generating a 1D linear phonon chain and a multimode optical cavity.
Usage example:

+ Generating a order linear phonon chain
python setup_linear.py 1 --min-phonon 1000 --max-phonon 5001 --pace 200 --output linear_systems

+ Generating a disordered linear phonon chain
python setup_linear.py 1 --min-phonon 1000 --max-phonon 1001 --pace 100 --output disordered_linear0 --energy-disorder 0.1 --isotope
python setup_linear.py 1 --min-phonon 1000 --max-phonon 1001 --pace 100 --output disordered_linear1 --energy-disorder 0.1 --phonon-disp 5e7 --isotope
python setup_linear.py 1 --min-phonon 1000 --max-phonon 1001 --pace 100 --output disordered_linear3 --energy-disorder 0.1 --phonon-disp 15e7 --isotope
"""

import time
import pickle
import argparse
import sys, os

import numpy as np
import numba
from scipy.sparse.linalg import eigs

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(REPO_ROOT, 'src', 'core'))

import phonon as PHON
import electromagnetic as EM
import phonon_coupling as POL
import kpm as KPM
import constant as CONST

parser = argparse.ArgumentParser(description = '''
    Set up and store a series of 1D (linear) phonon system.
    ''')

parser.add_argument('seed', type = int)
parser.add_argument(
    '--min-phonon', type = int, default = 100, 
    help = 'Minimum number of Phonon grid along the x direction'
)
parser.add_argument(
    '--max-phonon', type = int, default = 2000, 
    help = 'Maximum number of Phonon grid along the x direction'
)
parser.add_argument(
    '--pace', type = int, default = 100, 
    help = 'Pacing Number of Phonon'
)

parser.add_argument(
        '--energy-disorder', type = float, default = 0,
        help = 'Energy disorder in phonon. Percentage of the Rabi splitting.'
        )
parser.add_argument(
        '--phonon-disp', type = float, default = None,
        help = 'Dispersive phonon, Recommend value: 500e5-1500e5'
        )
parser.add_argument('--isotope', action = 'store_true')

parser.add_argument(
    '--off_res', type = float, default = 0, help = 'How much the cavity is off-resonant compared to the phonon mode?'
)
parser.add_argument(
    '--g', '-g', type = float, default = 0.25, help = 'Rabi splitting as multiplier of phonon frequency (400/cm)'
)
parser.add_argument('--LxScale', type = float, default = 0.5, help = 'scale parameter a for Lx = a * Lz * N_phonon')

parser.add_argument('--output', '-o', type = str, help = 'Output folder')

args = parser.parse_args()
##############################################
# NUMEBER PHONONs INDEPENDENT PARAMETER ######
##############################################
# Using MgO transverse optical mode from literature
wM = 400 # 1/cm
wM_ = CONST.convert_wavenumber(wM)

# MgO reduced mass
mgo_redmass = lambda mmg: (mmg * 16 * 1.66054e-27 / (mmg + 16))  / 9.109e-31
mean_red_mass = mgo_redmass(24 * 0.79 + 25 * 0.1 + 26 * 0.11)
if args.isotope:
    red_mass = {
        mgo_redmass(24) : 0.79,
        mgo_redmass(25) : 0.10,
        mgo_redmass(26) : 0.11,
    }
else:
    red_mass = mean_red_mass

Lz = EM.calculate_cavity_length(wM + args.off_res)

PICKLE_FOLDER = f'experiment/{args.output}/pickle_jar/'
if not os.path.isdir(PICKLE_FOLDER):
    os.makedirs(PICKLE_FOLDER, exist_ok = True)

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
        dimension = (Lx, Ly, Lz), a = a_x, Nx = N_phonon, Ny = Ny, Nz = Nz,
        mass = red_mass, frequency = wM_, random_seed = args.seed,
        energy_disorder = args.energy_disorder, 
        disp = args.phonon_disp
    )

    g = CONST.convert_wavenumber(wM * args.g) * np.sqrt(mean_red_mass) / np.sqrt(N_phonon)

    hessian_matrix = POL.construct_hessian_matrix(
        phonon = phonon, field = field, Omega_R = g
        )

    np.linalg.cholesky(hessian_matrix())

    mJKJK = -KPM.getJK(hessian_matrix()) @ KPM.getJK(hessian_matrix())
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
        'Emax' : Emax2,
        'disp' : args.phonon_disp,
        'energy_diorder' : args.energy_disorder,
        'isotope' : args.isotope
    }

    pickle_out_path = PICKLE_FOLDER + f'S{args.seed}_N{N_phonon}.pkl'
    with open(pickle_out_path, 'wb') as handle:
        pickle.dump(system, handle)

    print('Save system to: ', pickle_out_path)
