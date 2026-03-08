import time
import pickle
import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(REPO_ROOT)

import run.utils as run_utils
import core.kpm as KPM
import core.symplectic as SYM
import core.phonon_coupling as POL

import core.constant as CONST

parser = argparse.ArgumentParser()

parser.add_argument(
    'path', type = str, help = 'Path to the pickle jar containing system pickle files'
    )
parser.add_argument(
    '--out-path', '-o', type = str, required = True, help = 'Path to the folder contain the result calculation'
)
parser.add_argument(
    "--sym", '-s', action = 'store_true', help = 'Toggle to run symplectic diagonalization'
)
parser.add_argument(
    "--kpm", '-k', action = 'store_true', help = 'Toggle to run KPM calculation'
)
parser.add_argument(
    '--seed', type = int, help = 'Random seed, only apply to KPM method'
    )
parser.add_argument(
    '--nvecs', type = int, default = 16
    )
parser.add_argument(
    '--moment', '-m', type = int, default = 500
    )

args = parser.parse_args()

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

    with open(pickle_path, 'rb') as handle:
        system = pickle.load(handle)

    hessian = POL.construct_hessian_matrix(
        phonon = system['phonon'],
        field = system['field'],
        Omega_R = system['Omega_R'],
    )

    kpm_pickle = f'{OUT_ROOT}/kpm_{name}_{args.seed}.pkl'
    sym_pickle = f'{OUT_ROOT}/sym_{name}.pkl'

    if args.kpm and not os.path.isfile(kpm_pickle):

        Pi = np.diag(np.hstack([
            np.zeros(hessian.N_phonon),
            np.ones(hessian.N_photon),
            np.zeros(hessian.N_phonon),
            np.ones(hessian.N_photon)
        ]))


        start = time.time()
        kpm_result = KPM.kpm2(K = hessian(), Pi = Pi, M = args.moment)
        runtime = time.time() - start

        print('runtime ', runtime)

        result = {
            'kpm_result' : kpm_result,
            'runtime' : runtime
        }

        print('Done, writing pickle file.')

        with open(kpm_pickle, 'wb') as handle:
            pickle.dump(result, handle)

    else:
        print('Skip KPM!')

    if args.sym and not os.path.isfile(sym_pickle):

        if os.path.isfile(sym_pickle):
            print('Found pickle file, skip!')
            continue

        start = time.time()

        D, S = SYM.full_williamson(hessian())

        runtime = time.time() - start

        print('runtime ', runtime)

        mode_content = SYM.get_mode_content(hessian, S)

        photon_content = np.sum(
            mode_content[:, hessian.N_phonon: hessian.N_phonon + hessian.N_photon],
            axis = 1
        )

        pol_freq = np.diag(D)[: D.shape[0] // 2]

        sort_idx = np.argsort(pol_freq)

        pol_freq = CONST.to_cm(pol_freq)[sort_idx]

        photon_content_ = photon_content[sort_idx]

        result = {
            'runtime' : runtime,
            'pol_freq' : pol_freq,
            'photon_content' : photon_content_
        }

        print('Done, writing pickle file.')

        with open(sym_pickle, 'wb') as handle:
            pickle.dump(result, handle)
    else:
        print('Skip SYM!')
