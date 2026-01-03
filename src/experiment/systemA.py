############################################
# RUNNING SCRIPT FOR SYSTEM #1 #############
############################################
# A = Avoided Crossing
# This script consider the cavity 

import time
import pickle
import argparse
import sys, os

import numpy as np
import numba

sys.path.append(os.getcwd() + '/core')

import phonon as PHON
import electromagnetic as EM
import kpm as KPM
import polariton as POL
import symplectic as SYM
import constant as CONST

sys.path.append(os.getcwd() + '/experiment')

import output as OUT

import warnings
warnings.filterwarnings("ignore", category = numba.NumbaPerformanceWarning)

parser = argparse.ArgumentParser()

parser.add_argument('seed', type = int)
parser.add_argument(
    '--run_williamson', '-d', type = bool, default = False, help = 'run Williamson'
    )
parser.add_argument(
    '--run_kpm1', '-k1', type = bool, default = False, help = 'Run KPM1 (the original one with square of Hessian)'
    )
parser.add_argument(
    '--run_kpm2', '-k2', type = bool, default = False, help = 'Run KPM2 (the faster one)'
    )
parser.add_argument(
    '--M', '-M', type = int, default = 256, help = 'Number of Chebyshev terms in KPM method'
    )
parser.add_argument(
    '--nvecs', '-n', type = int, default = 64, help = 'Number of stochastic vectors'
    )
parser.add_argument(
    '--g', '-g', type = float, default = 0.25, help = 'Rabi splitting as multiplier of phonon frequency (400/cm)'
)
parser.add_argument(
    '--note', type = str, default = None, help = 'Note to append to file name'
)

args = parser.parse_args()

if args.run_williamson or args.run_kpm1 or args.run_kpm2:
    preview_mode = False
else:
    preview_mode = True

##############################################
# PHONON FREQUENCY AND NUMBER OF GRID POINTS #
##############################################

# Adjustable parameter
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
N_phonon = 1000 
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

# Using MgO transverse optical mode from literature
wM = 400 # 1/cm
wM_ = CONST.convert_wavenumber(wM)

# distance between two grid points - Adjustable parameter
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
a = 7.96 * 5e3
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

# reduced mass
red_mass = 1.6e-26 / 9.109e-31

#######################################
# CAVITY DIMENSION AND INITIALIZATION #
#######################################

Lz = EM.calculate_cavity_length(wM)

# Length of the cavity along x and y direction
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
Lx = Ly = Lz * 400
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

field = EM.OpticalCavity(Lx = Lx, Ly = Ly, Lz = Lz)

################## 
# FIELD K-VECTOR #
##################

# Fix the number of k vector equal to the number of phonon grid points
kvector = np.array([[i,0,1] for i in range(N_phonon // 2)])

field.calculate_kvector(kvector, update = True)

###############################
# CAVITY FIELD INITIALIZATION #
###############################

phonon = PHON.Phonon(
    cavity_box = (Lx, Ly, Lz), a = a, Nx = N_phonon, Ny = 1, Nz = 1,
    mass = red_mass, frequency = wM_, random_seed = args.seed
)

if preview_mode is True:
    print('##### PREVIEW MODE #####')
    w_field = CONST.to_cm(field.omega)
    print('Minimum cavity frequency: ', np.min(w_field))
    print('Maximum cavity frequency: ', np.max(w_field))
    raise Exception('Use -d and -k1 / -k2 to request Williamson or KPM run or both!')

assert(args.g > 0)

hessian = phonon.get_hessian(
    field, 
    CONST.convert_wavenumber(wM * args.g) * np.sqrt(red_mass) / np.sqrt(N_phonon),
    random_position = False, coupling_disorder = 0.0,
    energy_disorder = 0.0, alpha = 0
)

Pi = np.diag(
    np.hstack([
        [0] * hessian.N_phonon,
        [1] * hessian.N_photon,
        [0] * hessian.N_phonon,
        [1] * hessian.N_photon
    ])
)

if args.run_williamson:

    print('##### Run Williamson routine #####')
    start = time.time()
        
    D, S = SYM.full_williamson(hessian())

    pol_freq = np.diag(D)[:D.shape[0] // 2]

    sort_idx = np.argsort(pol_freq)

    pol_freq = pol_freq[sort_idx]

    mode_content = SYM.get_mode_content(hessian, S)

    photon_content = np.sum(
        mode_content[:, hessian.N_phonon: hessian.N_phonon + hessian.N_photon],
        axis = 1
    )

    photon_content = photon_content[sort_idx]

    williamson_result = SYM.WilliamsonOutput(
        D = D, S = S, frequencies = pol_freq, photon_content = photon_content
    )

    runtime1 = time.time() - start
    print('----- Williamson routine runtime:', runtime1)

else:
    # run cholesky decomposition to prevent Hessian being not positive definite
    np.linalg.cholesky(hessian)

if args.run_kpm1:

    print('##### Run KPM - Alg#1 routine #####')
    start = time.time()

    kpm1_result = KPM.kpm(hessian(), Pi, args.M, nvecs = args.nvecs, pad = 1.01)

    runtime2 = time.time() - start
    print('----- KPM - Alg#1 runtime:', runtime2)

if args.run_kpm2:

    print('##### Run KPM - Alg#2 routine #####')
    start = time.time()

    kpm2_result = KPM.kpm2(hessian(), Pi, args.M, nvecs = args.nvecs, pad = 1.01)

    runtime3 = time.time() - start
    print('----- KPM - Alg#2 runtime:', runtime3)

result = {
    'seed' : args.seed,
    'field' : field,
    "williamson" : williamson_result,
    'kpm1' : kpm1_result,
    'kpm2' : kpm2_result,
    'runtime' : {'williamson':runtime1, 'kpm1':runtime2, 'kpm2':runtime3}
}

write_path = os.getcwd() + '/experiment/pickle_jar/systemA_' + str(args.seed) + '.pkl'
print('Write to path: ', write_path)
with open(write_path,'wb') as handle:
    pickle.dump(result, handle)
    



