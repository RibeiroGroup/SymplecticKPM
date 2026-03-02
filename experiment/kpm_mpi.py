import time
import pickle
import argparse
import os
import sys

import numpy as np
from mpi4py import MPI

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(REPO_ROOT, 'src', 'core'))

import kpm2 as KPM
import phonon_coupling as POL

parser = argparse.ArgumentParser()
parser.add_argument('pkl_jar',
    type = str,
    help = 'Path relative to experiment/, e.g. linear_1Dfield/pickle_jar'
)
parser.add_argument('--file-name', type = str, default = None, help = 'Specific .pkl file in pickle_jar to process')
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

# Get the path to the pickle_jar
ROOT = args.pkl_jar
if not os.path.isabs(ROOT):
    ROOT = os.path.join(REPO_ROOT, 'experiment', ROOT)
ROOT = os.path.normpath(ROOT)

if not os.path.isdir(ROOT):
    raise FileNotFoundError(f'pickle jar directory not found: {ROOT}')

def get_pickle_paths(root):
    if args.file_name is not None:
        pickle_path = os.path.join(root, args.file_name)
        if os.path.isfile(pickle_path):
            return [pickle_path]
        return []

    return sorted([
        os.path.join(root, f)
        for f in os.listdir(root)
        if f.endswith('.pkl') and os.path.isfile(os.path.join(root, f))
    ])

pickle_jar = get_pickle_paths(ROOT)

# Accept either "<name>/pickle_jar" or just "<name>".
if not pickle_jar:
    nested_pickle_jar = os.path.join(ROOT, 'pickle_jar')
    if os.path.isdir(nested_pickle_jar):
        ROOT = nested_pickle_jar
        pickle_jar = get_pickle_paths(ROOT)

if not pickle_jar:
    raise FileNotFoundError(f'No .pkl files found in: {ROOT}')

OUT_ROOT = os.path.join(os.path.dirname(ROOT), 'result_kpm_mpi')
os.makedirs(OUT_ROOT, exist_ok = True)

print(pickle_jar)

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
