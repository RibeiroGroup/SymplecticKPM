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

parser.add_argument(
    'seed'
)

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
    '--M', '-M', type = int, default = 500, help = 'Number of Chebyshev terms in KPM method'
    )
parser.add_argument(
    '--nvecs', '-n', type = int, default = 64, help = 'Number of stochastic vectors'
    )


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
    



