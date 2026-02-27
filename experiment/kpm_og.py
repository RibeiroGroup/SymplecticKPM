import time
import pickle
import argparse
import sys, os

import numpy as np
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(REPO_ROOT, 'src', 'core'))

import phonon as PHON
import electromagnetic as EM
import kpm as KPM
import phonon_coupling as POL
import symplectic as SYM
import constant as CONST

from mpi4py import MPI

parser = argparse.ArgumentParser()
parser.add_argument('seed', type = int)
parser.add_argument('--nvecs', type = int, required = True)

args = parser.parse_args()

# initializing MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

if size != 1: raise Exception

ROOT = f'experiment/linear_systems/pickle_jar'

# pickle_jar is the list of pkl file in ROOT
pickle_jar = [
    os.path.join(ROOT, f)
    for f in os.listdir(ROOT)
    if f.endswith('.pkl')
]

for pickle_path in pickle_jar:

    name = (pickle_path.split('/')[-1]).split('.')[0]
    print(name)

    with open(pickle_path, 'rb') as handle:
        system = pickle.load(handle)

    hessian = POL.construct_hessian_matrix(
        phonon = system['phonon'], 
        field = system['field'],
        Omega_R = system['Omega_R'],
        )

    Pi = np.diag(
        np.hstack([
            [0] * hessian.N_phonon,
            [1] * hessian.N_photon,
            [0] * hessian.N_phonon,
            [1] * hessian.N_photon
        ])
    )

    start = time.time()

    kpm_result = KPM.kpm2(
        K = hessian(), Pi = Pi, M = 500, nvecs = args.nvecs, seed = args.seed
    )

    runtime = time.time() - start

    result = {
        'kpm_result' : kpm_result,
        'runtime' : runtime
    }

    pickle_path = f'experiment/linear_systems/result_kpm_og/{name}_{args.seed}.pkl'
    with open(pickle_path, 'wb') as handle:
        pickle.dump(result, handle)
    print('Save result to path ', pickle_path)
