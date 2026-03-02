import time
import pickle
import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(REPO_ROOT, 'src', 'core'))

import kpm2 as KPM
import phonon_coupling as POL

parser = argparse.ArgumentParser()

parser.add_argument('pkl_jar', type = str, help = 'Path to the pickle jar containing system pickle files')
parser.add_argument('--file-name', type = str, default = None, help = 'Specific .pkl file in pickle_jar to process')
parser.add_argument('--seed', '-s', type = int, required = True, help = 'Random seed')
parser.add_argument('--nvecs', type = int, default = 1)
parser.add_argument('--moment', '-m', type = int, default = 500)
parser.add_argument('--system-seed', type = str, default = None)

args = parser.parse_args()

ROOT = args.pkl_jar
if not os.path.isabs(ROOT):
    ROOT = os.path.join(REPO_ROOT, 'experiment', ROOT)
ROOT = os.path.normpath(ROOT)

if not os.path.isdir(ROOT):
    raise FileNotFoundError(f'pickle jar directory not found: {ROOT}')

def selection(filename):
    if args.file_name is not None:
        return filename == args.file_name and os.path.isfile(os.path.join(ROOT, filename))

    end = filename.endswith('.pkl')
    start = True

    if args.system_seed is not None:
        start = filename.startswith(f'S{args.system_seed}_')

    return start and end and os.path.isfile(os.path.join(ROOT, filename))


pickle_jar = sorted([
    os.path.join(ROOT, f)
    for f in os.listdir(ROOT)
    if selection(f)
])

# Accept either "<name>/pickle_jar" or just "<name>".
if not pickle_jar:
    nested_pickle_jar = os.path.join(ROOT, 'pickle_jar')
    if os.path.isdir(nested_pickle_jar):
        ROOT = nested_pickle_jar
        pickle_jar = sorted([
            os.path.join(ROOT, f)
            for f in os.listdir(ROOT)
            if selection(f)
        ])

if not pickle_jar:
    raise FileNotFoundError(f'No .pkl files found in: {ROOT}')

OUT_ROOT = os.path.join(os.path.dirname(ROOT), 'result_kpm_og')
os.makedirs(OUT_ROOT, exist_ok = True)

for pickle_path in pickle_jar:
    name = os.path.splitext(os.path.basename(pickle_path))[0]
    print("Initiating system ", name)

    result_pickled = f'{OUT_ROOT}/{name}_{args.seed}.pkl'
    if os.path.isfile(result_pickled):
        print('Found pickle file, skip!')
        continue

    with open(pickle_path, 'rb') as handle:
        system = pickle.load(handle)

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
    kpm_result = kpm(
        seed = args.seed,
        max_moment = args.moment,
        nvecs = args.nvecs,
        grid_size = 2000
    )
    runtime = time.time() - start
    print('runtime ', runtime)

    result = {
        'kpm_result' : kpm_result,
        'runtime' : runtime
    }

    print('Done, writing pickle file.')
    with open(result_pickled, 'wb') as handle:
        pickle.dump(result, handle)
