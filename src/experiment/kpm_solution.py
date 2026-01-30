import time
import pickle
import argparse
import sys, os

import numpy as np
sys.path.append(os.getcwd() + '/core')

import phonon as PHON
import electromagnetic as EM
import kpm2 as KPM
import phonon_coupling as POL
import symplectic as SYM
import constant as CONST

sys.path.append(os.getcwd() + '/experiment')

from mpi4py import MPI

parser = argparse.ArgumentParser()
parser.add_argument('seed', type = int)
parser.add_argument('--nthreads', type = int)
parser.add_argument('--nvecs', type = int, required = True)

args = parser.parse_args()

# initializing MPI work
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

random_seed = args.seed + rank

premade_system = f'experiment/pickle_system/system_{args.seed}.pkl'

with open(premade_system, 'rb') as handle:
    system = pickle.load(handle)

hessian_operator = POL.PhononPolaritonHessianOperator(
    phonon = system['phonon'], 
    field = system['field'],
    Omega_R = system['Omega_R'],
    nthreads = args.nthreads
    )

Pi = KPM.PhotonProjector(
    photon_indices = hessian_operator.photon_indices,
    K_dim = hessian_operator.N * 2
    )

kpm = KPM.KPM(
    K_operator = hessian_operator, 
    K_dim = hessian_operator.N * 2 ,
    Pi_operator = Pi,
    Emax = system['Emax']
)

# The random seed will depend on the rank of the job 
N_phonon = len(system['phonon'].sites)
N_photon = len(system['field'].k_vector) * 2

rng = np.random.default_rng(random_seed)

stocvec = rng.normal(size = (N_photon + N_phonon) * 2)
stocvec_bundle = rng.normal(size = (args.nvecs, (N_photon + N_phonon) * 2))

start = time.time()

# get_moment will return an 1D array with len of max_moment
moment_local = kpm.get_moment(random_seed, max_moment = 10, nvecs = 2)

if rank == 0:
    print('runtime ', time.time() - start)
    moment_sum = comm.allreduce(moment_local, op = MPI.SUM)
    moment_avg = moment_sum / size

    kpm.construct_approximator(moment_avg, 2000)
