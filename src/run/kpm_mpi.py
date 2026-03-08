import time
import pickle
import argparse
import os
import sys

import numpy as np
from mpi4py import MPI

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(REPO_ROOT))

import core.kpm2 as KPM
import core.phonon_coupling as POL
import run.utils as run_utils

parser = argparse.ArgumentParser()
parser.add_argument('pkl_jar',
    type = str,
    help = 'Path relative to experiment/, e.g. linear_1Dfield/pickle_jar'
)
parser.add_argument(
    '--path', type = str, default = None, 
    help = 'Specific .pkl file in pickle_jar to process'
    )
parser.add_argument('--seed', '-s', type = int, required = True, help = 'Random seed')
parser.add_argument('--nvecs', type = int, default = 1)
parser.add_argument('--moment', type = int, default = 500)
parser.add_argument('--grid-size', type = int, default = 2000)
parser.add_argument('--nthreads', type = int, default = 1)
parser.add_argument('--operator', action = 'store_true')

args = parser.parse_args()

## MPI setup
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Fixed defaults (single-argument script)
seed = args.seed
nvecs = args.nvecs
max_moment = args.moment
grid_size = args.grid_size

# Deterministic per-rank seed
seed_seq = np.random.SeedSequence(seed)
rank_seed = seed_seq.spawn(size)[rank].generate_state(1)[0]
random_seed = int(rank_seed)

pickle_jar = sorted(run_utils.get_pickle(args.path))

os.makedirs(args.out_path, exist_ok = True)
OUT_ROOT = args.out_path

try:
    assert args.kpm or args.sym
except AssertionError:
    raise Exception('Either KPM or Symplectic run has to be requested.')

if args.kpm and args.seed is None:
    parser.error("--seed is required when --kpm is set")


for pickle_path in pickle_jar:
    name = os.path.splitext(os.path.basename(pickle_path))[0]
    print("Initiating system ", name)

    result_pickled = os.path.join(OUT_ROOT, f'{name}_{seed}.pkl')
    # Keep all ranks in the same branch before collective MPI calls.
    result_exists = comm.bcast(os.path.isfile(result_pickled) if rank == 0 else None, root = 0)
    if result_exists:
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
        K_dim = hessian.N * 2,
        Pi_operator = Pi,
        Emax = system['Emax']
    )

    start = time.time()
    moment_local = kpm.get_moment(random_seed, max_moment = max_moment, nvecs = nvecs)
    moment_sum = comm.allreduce(moment_local, op = MPI.SUM)
    moment_avg = moment_sum / size
    runtime = time.time() - start
    print('runtime ', runtime)

    if rank == 0:
        kpm_result = KPM.construct_approximator(
            moment = moment_avg,
            grid_size = grid_size,
            Hw_scalar = kpm.Hw_scalar,
            Emax = kpm.Emax
        )

        result = {
            'kpm_result' : kpm_result,
            'runtime' : runtime
        }

        print('Done, writing pickle file.')
        with open(result_pickled, 'wb') as handle:
            pickle.dump(result, handle)
