import time
import os, sys
import pickle
import argparse

import numpy as np

sys.path.append(os.getcwd() + '/core')

import phonon as PHON
import phonon_coupling as POL
import electromagnetic as EM
import constant as CONST

from core.nufft import NUFFT

parser = argparse.ArgumentParser()
parser.add_argument("--N_phonon" , '-n', type=int, default=100)
args = parser.parse_args()

print("OMP_NUM_THREADS:", os.environ.get("OMP_NUM_THREADS", "<unset>"))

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
    mass = red_mass, frequency = wM_, random_seed = 100
)

##### EVALUATION OF THE FIELD MODE FUNCTION #####
start = time.time()

fte, ftm = field.eval_mode_function(phonon.sites)

##### TARGET #####

start = time.time()

hessian = POL.construct_hessian_matrix(phonon, field, Omega_R = 1)


from mpi4py import MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

rng = np.random.default_rng(100 + rank)
stocvec = rng.normal(size = (32, N_phonon * 4))

target = hessian() @ stocvec.T

print('HESSIAN MATRIX dotvec RUNTIME', time.time() - start)

##### CONSTRUCTING A HESSIAN OPERATOR #####

##### TESTING THE HESSIAN OPERATOR #####
start = time.time()

hessian_operator = POL.PhononPolaritonHessianOperator(field = field, phonon = phonon, Omega_R = 1)

with open('pickle_jar/hessian_operator.pkl','wb') as handle:
    pickle.dump(hessian_operator, handle)

w = hessian_operator.vecdot(stocvec)

print('HESSIAN OPERATOR dotvec RUNTIME', time.time() - start)

# sanity check: summed absolute difference should be near zero
diff_sum = np.sum(np.abs(target - w))
diff_mean = np.mean(np.abs(target - w))
max_sum = np.max(np.abs(target - w))

print(target.shape)
print("Sum abs diff (target - operator):", diff_sum)
print("Mean abs diff (target - operator):", diff_mean)
print("max abs diff (target - operator):", max_sum)
