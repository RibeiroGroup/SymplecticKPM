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

from mpi4py import MPI

parser = argparse.ArgumentParser()
parser.add_argument('seed', type = int)
parser.add_argument('--nthreads', type = int)
parser.add_argument('--nvecs', type = int, required = True)
parser.add_argument('--operator', '-op', action = 'store_true')

args = parser.parse_args()

# initializing MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

random_seed = args.seed + rank

ROOT = f'experiment/linear_systems/pickle_jar'

# pickle_jar is the list of pkl file in ROOT
pickle_jar = [
    os.path.join(ROOT, f)
    for f in os.listdir(ROOT)
    if f.endswith('.pkl')
]

for pickle_path in pickle_jar:

    name = (pickle_path.split('/')[-1]).split('.')[0]
    print("Initiating system ", name)

    result_pickled = f'experiment/linear_systems/result_kpm_mpi/{name}_{args.seed}.pkl'

    if os.path.isfile(result_pickled):
        print('Found pickle file, skip!')

    with open(pickle_path, 'rb') as handle:
        system = pickle.load(handle)

    if args.operator:
        hessian = POL.PhononPolaritonHessianOperator(
            phonon = system['phonon'], 
            field = system['field'],
            Omega_R = system['Omega_R'],
            nthreads = args.nthreads
            )
    else:
        hessian = POL.construct_hessian_matrix(
            phonon = system['phonon'], 
            field = system['field'],
            Omega_R = system['Omega_R'],
            )

    Pi = KPM.PhotonProjector(
        photon_indices = hessian.photon_indices,
        K_dim = hessian.N * 2
        )

    kpm = KPM.KPM(
        K_operator = hessian, 
        K_dim = hessian.N * 2 ,
        Pi_operator = Pi,
        Emax = system['Emax']
    )

    # The random seed will depend on the rank of the job 
    N_phonon = len(system['phonon'].sites)
    N_photon = len(system['field'].k_vector) * 2

    start = time.time()

    # get_moment will return an 1D array with len of max_moment
    moment_local = kpm.get_moment(random_seed, max_moment = 400, nvecs = args.nvecs)
    moment_sum = comm.allreduce(moment_local, op = MPI.SUM)
    moment_avg = moment_sum / size

    print('runtime ', time.time() - start)

    if rank == 0:

        kpm_result = kpm.construct_approximator(
            moment_avg, 2000
            )

        result = {
            'kpm_result' : kpm_result,
            'runtime' : time.time() - start
        }

        print('Done, writing pickle file.')

        with open(result_pickled,'wb') as handle:
            pickle.dump(result, handle)
