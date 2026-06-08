import pickle
import time
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

import core.polariton_hessian as POL

import core.polariton_hessian_matrix as POLM

import core.hkpm as KPM

import core.symplectic as SYM

import src.core._electromagnetic as EM

import src.core.phonon as MAT

def parse_args():
    parser = argparse.ArgumentParser(
        description="""
        Run HKPM method over a grid of values of number of phonon and 
        number of photons. Naive or Lanczos implementation of the KPM 
        is run for each system, yielding runtime and moment/Hw_scalar data
        for reconstructing the approximated functions. The output data
        is saved to the path provided by --output.
        """
    )

    parser.add_argument(
        '--N', '-N', nargs = 3, type = int, 
        metavar = ('min', 'max', 'step'), required = True,
        help = "Sweep phonon counts over range(min, max, step). min must be > 1."
    )

    parser.add_argument(
        '--N-photon', type = int, default = None, required = False
    )

    parser.add_argument(
        '--phonon-photon-ratio', type = float, default = 1,
        help = "Ratio field.N_photon / N_phonon. field.N_photon includes both TE and TM polarizations."
    )

    parser.add_argument(
        '--nufft-eps', type = float, default = 5,
        help = "e for which nufft eps = 10^{-e}. Hence increase to increase accuracy and the runtime."
    )

    parser.add_argument(
        '--methods', nargs = '+',
        choices = ['naive', 'lanczos-dense', 'lanczos-nufft'],
        default = ['naive', 'lanczos-dense'],
        help = "HKPM implementations to run for each system."
    )

    parser.add_argument(
        '--output', type = Path, default = Path('sweep.pkl'),
        help = "Path to the pickle file that stores sweep results."
    )

    args = parser.parse_args()
    validate_args(parser, args)

    return args

def validate_args(parser, args):
    N_min, N_max, N_step = args.N

    if N_min <= 1:
        parser.error("--N min must be greater than 1.")
    if N_step <= 0:
        parser.error("--N step must be positive.")
    if N_min >= N_max:
        parser.error("--N min must be less than max.")
    if args.phonon_photon_ratio <= 0:
        parser.error("--phonon-photon-ratio must be positive.")
    if args.nufft_eps <= 0:
        parser.error("--nufft-eps must be positive.")

def get_photon_mode_count(N_phonon, phonon_photon_ratio):
    N_photon_target = N_phonon * phonon_photon_ratio
    return max(1, int(N_photon_target / 2 + 0.5))

def get_system(N_photon_modes, N_phonon):

    Lx = EM.calculate_cavity_Lx(
        maximum_freq = 2000, 
        base_freq = 600, 
        max_nx = N_photon_modes
        )
    Lz = EM.calculate_cavity_length(600)

    field = EM.OpticalCavity(
        Lx, Lx, Lz, k_vector_int = [[i, 0, 1] for i in range(N_photon_modes)]
    )

    theta = MAT.convert_freq_to_spring_const(EM.convert_wavenumber(200), mass = 1)
    pinning = MAT.convert_freq_to_spring_const(EM.convert_wavenumber(600), mass = 1)

    phonon = MAT.LinearPhononChain(
        dimension=(Lx, Lx, Lz),
        N = N_phonon,
        spring_constants={
            'theta' : theta,
            'alpha' : 1
            },
        a = (Lx - 20) / N_phonon,
        masses = 1,
        random_seed=1,
        pinning = pinning
        )

    coupling_strength = POL.calculate_rabi_splitting(
        coupling_strength_au=float(EM.convert_wavenumber(200)),
        phonon = phonon
        )
    
    return phonon, field, coupling_strength

def hkpm(N_phonon, field, phonon, coupling_strength, method, nufft_eps):

    assert method in ['naive', 'lanczos-dense', 'lanczos-nufft']

    if method == 'naive':
        hessian_obj = POLM.construct_hessian_matrix(
            matter=phonon, field=field, Omega_R=coupling_strength
        )
        hessian = np.asarray(hessian_obj(), dtype = np.complex64)
    elif method == 'lanczos-dense':
        hessian = POL.PolaritonHessianDense(
            matter = phonon, field = field,
            coupling_strength = coupling_strength,
            dtype = np.complex64
        )
    elif method == 'lanczos-nufft':
        hessian = POL.PolaritonHessianNUFFT(
            matter = phonon, field = field,
            coupling_strength = coupling_strength,
            dtype = np.complex64, 
            eps = 10**-nufft_eps
        )

    symplecticJ = SYM.symplecticJ(
        N_half = N_phonon + field.N_photon,
        dtype = np.complex64
        )

    photon_projector = POL.IndicesProjector(
        operator_dim = hessian.shape[0],
        indices = np.arange(N_phonon, N_phonon + field.N_photon),
        dtype = np.complex64
    )

    if method == 'naive':
        start = time.time()

        kpm = KPM.NaiveHKPM(
            hessian = hessian,
            symplecticJ = symplecticJ,
            rootK = 'exact',
            projector = photon_projector
        )

        init_time = time.time() - start

    elif 'lanczos' in method:
        start = time.time()

        kpm = KPM.LanczosHKPM(
            hessian = hessian,
            symplecticJ = symplecticJ,
            projector = photon_projector,
            lanczos_deg = 100,
            lanczos_tol = 1e-6
        )

        init_time = time.time() - start

    moments, runtime = kpm.compute_moment(M = 500, nvecs = 16)

    runtime = {"init" : init_time, 'kpm' : runtime}

    kpm_result = {'moments' : moments, 'Hw_scalar' : kpm.Hw_scalar}

    return kpm_result, runtime

if __name__ == '__main__':
    args = parse_args()

    N_min, N_max, N_step = args.N

    kpm_result_compilation = {}

    runtime_compilation = {}

    system_compilation = {}

    for N in np.arange(N_min, N_max, N_step):
        N_phonon = int(N)

        if args.N_photon is None:
            N_photon_modes = get_photon_mode_count(
                N_phonon = N_phonon,
                phonon_photon_ratio = args.phonon_photon_ratio
                )
        else:
            N_photon_modes = args.N_photon // 2

        phonon, field, g = get_system(
            N_phonon = N_phonon, 
            N_photon_modes = N_photon_modes
            )
        
        kpm_result_data = {}
        runtime_data = {}
        
        for method in args.methods:
            kpm_result, runtime = hkpm(
                N_phonon=N_phonon,
                phonon=phonon,
                field=field,
                coupling_strength=g,
                method = method,
                nufft_eps = args.nufft_eps
            )

            kpm_result_data.update({method : kpm_result})
            runtime_data.update({method : runtime})
        
        kpm_result_compilation.update({N : kpm_result_data})
        runtime_compilation.update({N : runtime_data})
        system_compilation.update({
            N : {
                'N_phonon': N_phonon,
                'N_photon_target': N_phonon * args.phonon_photon_ratio,
                'N_photon_modes': N_photon_modes,
                'N_photon': field.N_photon,
                'actual_phonon_photon_ratio': field.N_photon / N_phonon,
            }
        })

    payload = {
        'kpm_result': kpm_result_compilation,
        'runtime': runtime_compilation,
        'system': system_compilation,
        'args': vars(args),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'wb') as handle:
        pickle.dump(payload, handle)

            
