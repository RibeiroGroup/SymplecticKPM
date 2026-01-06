############################################
# RUNNING SCRIPT FOR SYSTEM #1 #############
############################################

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
    '--run_williamson', '-w', type = int, default = 0, help = 'run Williamson'
    )
parser.add_argument(
    '--run_kpm1', '-k1', type = int, default = 0, help = 'Run KPM1 (the original one with square of Hessian)'
    )
parser.add_argument(
    '--run_kpm2', '-k2', type = int, default = 0, help = 'Run KPM2 (the faster one)'
    )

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
    '--M', '-M', type = int, default = 500, help = 'Number of Chebyshev terms in KPM method'
    )
parser.add_argument(
    '--nvecs', '-n', type = int, default = 64, help = 'Number of stochastic vectors'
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

parser.add_argument(
    '--subroot', '-r', type = str, default = None, help = 'Save into a subfolder of pickle_jar.'
)
parser.add_argument(
    '--notes', type = str, default = None, help = 'Note to append to file name'
)

args = parser.parse_args()

if args.run_williamson or args.run_kpm1 or args.run_kpm2:
    preview_mode = False
else:
    preview_mode = True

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
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
LxScale = args.LxScale
Lx = Lz * LxScale * args.N_phonon

LyScale = args.LyScale
Ly = Lz * LyScale * args.Ny_phonon if args.system_dim == 3 else Lx

Lx = np.max([Lx, Lz])
Ly = np.max([Ly, Lz])

print(Lx)
print(Ly)
print(Lz)
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
maximum_cavity_frequency = args.max_freq # cm^{-1}
#@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@

field = EM.OpticalCavity(Lx = Lx, Ly = Ly, Lz = Lz)

################## 
# FIELD K-VECTOR #
##################

if system_dim == 1:
    kvector = np.array([[i,0,1] for i in range(args.N_phonon // 2)])

elif system_dim == 3:
    kvector = EM.generate_all_kvector(field, maximum_cavity_frequency) 

print(kvector)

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

if preview_mode is True:
    print('##### PREVIEW MODE #####')
    print('----- FIELD        -----')
    w_field = CONST.to_cm(field.omega)
    print('Minimum cavity frequency: ', np.min(w_field))
    print('Maximum cavity frequency: ', np.max(w_field))
    print('Number of photonic modes: ', len(w_field))

    print('----- PHONON        -----')
    print('Number of Phonon grid point', len(phonon.sites))

    #np.linalg.cholesky(hessian())
    #print('##### Cholesky test #####')
    #print('Completed! Matrix is positive definite!')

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
    print('##### Skip Williamson routine #####')
    np.linalg.cholesky(hessian())
    williamson_result = None
    runtime1 = None

if args.run_kpm1:

    print('##### Run KPM - Alg#1 routine #####')
    start = time.time()

    kpm1_result = KPM.kpm(hessian(), Pi, args.M, nvecs = args.nvecs, pad = 1.01)

    runtime2 = time.time() - start
    print('----- KPM - Alg#1 runtime:', runtime2)

else:
    print('##### Skip KPM1 routine #####')
    kpm1_result = None
    runtime2 = None

if args.run_kpm2:

    print('##### Run KPM - Alg#2 routine #####')
    start = time.time()

    kpm2_result = KPM.kpm2(hessian(), Pi, args.M, nvecs = args.nvecs, pad = 1.01)

    runtime3 = time.time() - start
    print('----- KPM - Alg#2 runtime:', runtime3)

else:
    print('##### Skip KPM2 routine #####')
    kpm2_result = None
    runtime3 = None

result = {
    'seed' : args.seed,
    'field' : field,
    "williamson" : williamson_result,
    'kpm1' : kpm1_result,
    'kpm2' : kpm2_result,
    'runtime' : {'williamson':runtime1, 'kpm1':runtime2, 'kpm2':runtime3},
    'notes' : args.notes
}

if args.system_dim == 1:
    system_name = '/systemA_'
elif args.system_dim == 3:
    system_name = '/systemB_'

if args.subroot is None:
    write_path = os.getcwd() + '/pickle_jar' + system_name + str(args.seed) + '_N' + str(N_phonon) + '.pkl'
else:
    write_path = os.getcwd() + '/pickle_jar/' + args.subroot + system_name + str(args.seed) + '_N' + str(N_phonon) + '.pkl'

print('Write to path: ', write_path)
with open(write_path,'wb') as handle:
    pickle.dump(result, handle)
    



