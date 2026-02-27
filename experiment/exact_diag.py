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

result = {
    "williamson" : williamson_result,
    'runtime' : runtime1
}

print('Write to path: ', write_path)
with open(write_path,'wb') as handle:
    pickle.dump(result, handle)
    



