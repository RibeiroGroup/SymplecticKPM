import time
import pickle
import argparse
import sys, os

import numpy as np
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(REPO_ROOT, 'src', 'core'))

import phonon as PHON
import electromagnetic as EM
import kpm2 as KPM
import phonon_coupling as POL
import symplectic as SYM
import constant as CONST

from mpi4py import MPI

parser = argparse.ArgumentParser()
parser.add_argument('pkl_jar', type = str, help = 'Path to the pickle jar containing system pickle files')
parser.add_argument('--seed','-s', type = int, help = 'Base random seed')
parser.add_argument('--nthreads', type = int)
parser.add_argument('--nvecs', type = int, required = True)
parser.add_argument('--operator', '-op', action = 'store_true')
parser.add_argument('--system-seed', type = str, default = None)

args = parser.parse_args()

# initializing MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# deterministic, different per rank, reproducible per args.seed
seed_seq = np.random.SeedSequence(args.seed)
rank_seed = seed_seq.spawn(size)[rank].generate_state(1)[0]
random_seed = int(rank_seed)

#

ROOT = f'experiment/linear_systems/pickle_jar'
OUT_ROOT = 'experiment/linear_systems/result_kpm_mpi'
ROOT = args.pkl_jar

if not os.path.isdir(ROOT):
    raise FileNotFoundError(f'pickle jar directory not found: {ROOT}')

# pickle_jar is the list of pkl file in ROOT
def selection(f): 
    end = f.endswith('.pkl')
    start = True

    if args.system_seed is not None:
        start = f.startswith(f'S{args.system_seed}_')

    return (start and end and os.path.isfile(os.path.join(ROOT, f)))

pickle_jar = sorted([
    os.path.join(ROOT, f)
    for f in os.listdir(ROOT)
    if selection(f)
])

os.makedirs(OUT_ROOT, exist_ok = True)

for pickle_path in pickle_jar:

    name = (pickle_path.split('/')[-1]).split('.')[0]
    print("Initiating system ", name)

    result_pickled = f'{OUT_ROOT}/{name}_{args.seed}.pkl'

    if os.path.isfile(result_pickled):
        print('Found pickle file, skip!')
        continue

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
    moment_local = kpm.get_moment(random_seed, max_moment = 500, nvecs = args.nvecs)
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
