"""
Script for setting up a system of phonon in a cavity
Usage:
python experiment/setup_linear.py 1 
"""
import time
import pickle
import argparse
import sys, os

import numpy as np
import numba
from scipy.sparse.linalg import eigs

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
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
    '--phonon-range', type = int, nargs = 3, metavar = ('MIN', 'MAX', 'PACE'),
    default = [1000, 2000, 500],
    help = 'Three values: minimum, maximum, and pacing number of phonon grid along x direction'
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
    '--off-res', type = float, default = 0, help = 'How much the cavity is off-resonant compared to the phonon mode?'
)

parser.add_argument(
    '--g', '-g', type = float, default = 0.25, help = 'Rabi splitting as multiplier of phonon frequency (400/cm)'
)
parser.add_argument('--LxScale', type = float, default = 0.5, help = 'scale parameter a for Lx = a * Lz * N_phonon')

parser.add_argument('--output', '-o', type = str, help = 'Output folder')

parser.add_argument('--photon-dim', type = int, default = 1)

parser.add_argument('--max-wf', type= float, default = 1000)
parser.add_argument('--min-wf', type= float, default = 0)

args = parser.parse_args()

if args.output is None:
    parser.error("--output is required")


def calculate_cavity_length(cavity_freq):
    return np.pi / (CONST.convert_wavenumber(cavity_freq) / CONST.c)


def generate_all_kvector(cavity, max_frequency, min_frequency = 0):
    Lx, Ly, Lz = cavity.box_dim

    nxmax = int(CONST.convert_wavenumber(max_frequency) * Lx / (np.pi * CONST.c)) + 1
    nymax = int(CONST.convert_wavenumber(max_frequency) * Ly / (np.pi * CONST.c)) + 1
    nzmax = int(CONST.convert_wavenumber(max_frequency) * Lz / (np.pi * CONST.c)) + 1

    k_vec_int = np.array(list(itertools.product(
        np.arange(nxmax), np.arange(nymax), np.arange(0, nzmax)
    )))

    k_vec_int = np.delete(k_vec_int, 0, axis = 0)

    _, omega = cavity.calculate_kvector(k_vec_int)
    omega = CONST.to_cm(omega)

    return k_vec_int[(omega < max_frequency) * (omega > min_frequency)]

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

Lz = calculate_cavity_length(wM + args.off_res)

min_phonon, max_phonon, pace = args.phonon_range
for N_phonon in np.arange(min_phonon, max_phonon + pace, pace):
    # Length of the cavity along x and y direction
    # The length of the cavity along these directions are 
    # taken as ratio with the Lz cavity length

    Lx = Ly = Lz * args.LxScale * N_phonon

    ########################
    # CAVITY FIELD SETTING #
    ########################

    field = EM.OpticalCavity(Lx = Lx, Ly = Ly, Lz = Lz)

    if args.photon_dim == 1:
        kvector = np.array([[i,0,1] for i in range(N_phonon // 2)])
    elif args.photon_dim == 3:
        kvector = generate_all_kvector(field, max_frequency = args.max_wf, min_frequency = args.min_wf)
    else:
        raise Exception

    print('There are a total of ',len(kvector), ' k-vectors.')

    field.calculate_kvector(kvector, update = True)
    if len(kvector) >= 5000:
        raise Exception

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
    print(field.box_dim)

    print('----- PHONON        -----')
    print('Number of Phonon grid point', len(phonon.sites))

    system = {
        'phonon' : phonon,
        'field' : field,
        'Omega_R' : g,
        'Emax' : Emax2,
        'disp' : args.phonon_disp,
        'energy_disorder' : args.energy_disorder,
        'isotope' : args.isotope
    }

    pickle_out_path = f'{args.output}/S{args.seed}_N{N_phonon}.pkl'
    os.makedirs(os.path.dirname(pickle_out_path), exist_ok = True)

    with open(pickle_out_path, 'wb') as handle:
        pickle.dump(system, handle)

    print('Save system to: ', pickle_out_path)
