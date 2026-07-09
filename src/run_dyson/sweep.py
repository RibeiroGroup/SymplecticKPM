import pickle
import time
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

import core.constant as CONST
import core.utils as utils

from core.phonon import LinearPhononChain
from core.electromagnetic import WaveGuide, FabryPerotCavity
from core.hessian import HessianNUFFTCoupling, HessianDenseCoupling
from core.hkpm import LanczosHKPM

from core.projector import IndicesProjector
from core.symplectic import full_williamson

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--N', '-N', nargs = 3, type = int, 
        metavar = ('min', 'max', 'step'), required = True,
        help = "Sweep phonon counts over range(min, max, step). min must be > 1."
    )
    
    parser.add_argument(
        "--num-runs", '-n', type = int
    )

    parser.add_argument(
        '--methods',
        choices = ['symplectic', 'lanczos-dense', 'lanczos-nufft'],
        help = "HKPM implementations to run for each system."
    )

    parser.add_argument(
        '--optical-system', '-o',
        choices = ['waveguide', 'cavity']
    )

    parser.add_argument(
        "--phonon-parameters", '-m', nargs = 3, type = int, 
        metavar = ('pin_freq', 'alpha', 'theta'), required = True,

    )

    args = parser.parse_args()

    return args

def get_hessian(args):

    N = args.N

    Lx = Ly = CONST.calculate_cavity_length(500)
    Lz = CONST.calculate_cavity_Lx(5000,500,N+2)

    mean_K = CONST.convert_freq_to_spring_const(
        CONST.convert_wavenumber(500), 1
    )

    phonon = LinearPhononChain(
        Lx = Lx,Ly = Lz, Lz = Lz, N = N,
        padding = 100, spring_constants=0, 
        masses = 1, random_seed = 1,
        pinning = mean_K,
        xy_dipole = True
    )

    g = CONST.calculate_rabi_splitting(
        CONST.convert_wavenumber(200), 
        N = len(phonon),
        masses = phonon.masses
        )

    kz_array = np.array(
        [(l * 2 * np.pi / Lz) for l in range(N//2)]
        )

    if args.optical_system == 'waveguide':
        field = WaveGuide(
            Lx = Lx, Ly = Ly, Lz = Lz,
            kxy = np.array([[np.pi * 1 / Lx, 0]]), kz = kz_array,
            ignore_V=True, sum_method='nufft'
        )
    elif args.optical_system == 'cavity':
        field = FabryPerotCavity(
            Lx = Lx, Ly = Ly, Lz = Lz,
            kxy = np.array([[np.pi * 1 / Lx, 0]]), kz = kz_array,
            ignore_V=True, sum_method='nufft'
        )

def _solve_with_hkpm(self, hessian, projector):

if __name__ == '__main__':
    args = parse_args()

    
