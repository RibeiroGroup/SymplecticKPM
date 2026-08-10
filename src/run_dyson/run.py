import pickle
import time
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
DEFAULT_OUTPUT_DIR = REPO_ROOT.parent / "datadump"

import numpy as np

import core.constant as CONST

from core.linear_phonon import LinearPhononChain
from core.field1D import WaveGuide, FabryPerotCavity
from core.hessian import HessianNUFFTCoupling, HessianDenseCoupling
from core.hkpm import LanczosHKPM

from core.projector import OperatorProjector
from core.symplectic import full_williamson, get_photon_content, symplecticJ, get_mode_content

"""
Script for running calculation for the phonon- and photon-projected Density of
States for a 1D Dyson phonon chain coupled to a 1D field.
By default, output pickles are written to ``<repo parent>/datadump`` with names
like ``waveguide-lanczos-fft.pkl``. Passing ``--output`` can select either a
directory or a full pickle path.

To vary the Dyson's chain parameters (theta and alpha) while keeping the mean of the
distribution constant:
    choose alpha1
    theta_cm1 <- theta_cm0 / sqrt(alpha1 / alpha0)
It is more convenient to choose alpha1 / alpha0 = 0.25, 0.81, 4, 9, 16, ...
"""

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--output', '-O', type = str,
        default = ''
    )

    parser.add_argument(
        '--force', '-F',
        action = 'store_true',
        help = "Overwrite an existing matching entry in the output pickle."
    )

    parser.add_argument(
        '--optic-type', '-o', required = True,
        choices = ['waveguide', 'cavity']
    )

    parser.add_argument(
        '--method', '-m',
        required = True,
        choices = ['symplectic', 'lanczos-dense', 'lanczos-fft'],
        help = ""
    )

    parser.add_argument(
        '--backend',
        choices=['numpy', 'cupy'],
        default='numpy',
        help="Execution backend for Lanczos HKPM recurrence. GPU support is only for lanczos-fft.",
    )

    parser.add_argument(
        '--N', '-N', type = int, required = True,
        help = "Number of phonon atoms, which is also the number of photons modes"
    )

    parser.add_argument(
        '--seed', '-s', type = int, required = True
    )

    parser.add_argument(
        '--phonon-type', '-t', type = str, required = True, 
        choices=["dyson", "ordered"]
    )

    parser.add_argument(
        '--phonon-freq', '-fm', type = float, default = 500,
        help = "set the pinning frequency of the Dyson's chain or the frequency of the ordered chain."
    )

    parser.add_argument(
        "--coupling-strength-cm", '-g', type=float, required=True,
        help="Light-matter coupling strength in cm^-1.",
    )
    
    parser.add_argument(
        '--field-freq', '-ff', type = float, default = None
    )

    parser.add_argument(
        '--max-field-freq', type = float, default = 5000
    )

    parser.add_argument(
        "--dyson-parameters", nargs = 2, type = float, 
        metavar = ('alpha', 'theta_cm'), default = None,
    )

    parser.add_argument(
        "--masses", type = float, default = 1
    )

    parser.add_argument(
        "--padding", type = float, default = 100
    )

    parser.add_argument(
        "--kpm-moments", type = int, default = 3000
    )

    parser.add_argument(
        "--nvecs", type = int, default = 16
    )

    args = parser.parse_args()

    return args

def _result_keys(args):
    effective_field_freq = args.phonon_freq if args.field_freq is None else args.field_freq
    if args.phonon_type == 'dyson':
        if args.dyson_parameters is None:
            raise ValueError("--dyson-parameters is required for --phonon-type dyson")
        alpha, theta_cm = args.dyson_parameters
        setup_key = (
            'dyson',
            args.phonon_freq,
            effective_field_freq,
            alpha,
            theta_cm,
            args.coupling_strength_cm,
        )
    elif args.phonon_type == 'ordered':
        setup_key = ("ordered", args.phonon_freq, effective_field_freq, args.coupling_strength_cm)
    else: raise Exception

    run_key = args.N
    return setup_key, run_key, args.seed

def _result_dictionary(args, result):
    setup_key, run_key, seed_key = _result_keys(args)

    result_dictionary = {
        setup_key : {
            run_key : {seed_key : result}
        }
    }
    return result_dictionary

def _update_existing_result(exist_result, result_dict):
    for setup_key, setup_result in result_dict.items():
        exist_setup = exist_result.setdefault(setup_key, {})
        for run_key, run_result in setup_result.items():
            exist_run = exist_setup.setdefault(run_key, {})
            exist_run.update(run_result)

    return exist_result

def _output_path(args):
    backend_suffix = "-gpu" if args.backend == "cupy" else ""
    output_name = f"{args.optic_type}-{args.method}{backend_suffix}.pkl"
    output = args.output or str(DEFAULT_OUTPUT_DIR)
    output_path = Path(output)
    if output_path.is_dir():
        output_path = output_path / output_name
    elif output_path.suffix == "":
        output_path.mkdir(parents=True, exist_ok=True)
        output_path = output_path / output_name

    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path

def _write_result(args, result_dict):
    output_path = _output_path(args)

    if output_path.exists():
        with output_path.open('rb') as handle:
            existing_result = pickle.load(handle)
    else:
        existing_result = {}

    result = _update_existing_result(existing_result, result_dict)

    with output_path.open('wb') as handle:
        pickle.dump(result, handle)

    return output_path

def _result_exists(args):
    output_path = _output_path(args)
    if not output_path.exists():
        return False, output_path

    with output_path.open('rb') as handle:
        existing_result = pickle.load(handle)

    setup_key, run_key, seed_key = _result_keys(args)
    exists = (
        setup_key in existing_result
        and run_key in existing_result[setup_key]
        and seed_key in existing_result[setup_key][run_key]
    )

    return exists, output_path

def _process_field_parameters(args):

    base_frequency = args.phonon_freq if args.field_freq is None else args.field_freq
    max_frequency = args.max_field_freq

    N = args.N
    if N <= 1:
        raise ValueError("--N must be larger than 1")
    if N % 2 != 0:
        raise ValueError("--N must be even so the 1D field has N photon modes")

    Lx = Ly = CONST.calculate_cavity_length(base_frequency)
    Lz = CONST.calculate_cavity_Lx(max_frequency, base_frequency, N+2)

    kz_array = np.array(
        [(l * 2 * np.pi / Lz) for l in range(N//2)]
    )

    kxy = np.array([
        [np.pi * 1 / Lx, 0]
        ])

    field_parameters = {
        'Lx' : Lx, 'Ly' : Ly, 'Lz' : Lz,
        'kz' : kz_array,
        'kxy' : kxy,
        'ignore_V' : True,
    }

    return field_parameters

def _process_phonon_parameters(args, Lx, Ly, Lz):

    N = args.N 

    kappa = CONST.convert_freq_to_spring_const(
        CONST.convert_wavenumber(args.phonon_freq), args.masses
    )

    if args.phonon_type == 'dyson':
        if args.dyson_parameters is None:
            raise ValueError("--dyson-parameters is required for --phonon-type dyson")

        alpha, theta_cm = args.dyson_parameters

        theta = CONST.convert_freq_to_spring_const(
            CONST.convert_wavenumber(theta_cm), 1
        )

        spring_constants = {"alpha" : alpha, "theta" : theta}
    
    elif args.phonon_type == 'ordered':

        spring_constants = 0

    else: raise Exception

    phonon_parameters = {
        'Lx': Lx,
        'Ly': Ly,
        'Lz': Lz,
        "N" : N,
        "random_seed" : args.seed,
        "spring_constants" : spring_constants,
        "masses" : args.masses,
        "xy_dipole" : True if args.optic_type == 'waveguide' else False,
        "padding" : args.padding,
        "pinning" : kappa
    }
    return phonon_parameters

def _construct_phonon(phonon_parameters):

    phonon = LinearPhononChain(**phonon_parameters)

    return phonon

def _construct_field(field_parameters, optic_type, backend="numpy"):
    field_parameters = dict(field_parameters)
    field_parameters["backend"] = backend
    
    if optic_type == 'waveguide':
        field = WaveGuide(**field_parameters)
    elif optic_type == 'cavity':
        field = FabryPerotCavity(**field_parameters)
    else: raise Exception

    return field

def _construct_hessian(method, phonon, field, g, backend="numpy"):
    if method == 'lanczos-dense':
        if backend != "numpy":
            raise ValueError("lanczos-dense is CPU-only; use --backend numpy")
        return HessianDenseCoupling(phonon=phonon, field=field, coupling_strength=g)
    if method == 'lanczos-fft':
        return HessianNUFFTCoupling(
            phonon=phonon,
            field=field,
            coupling_strength=g,
            backend=backend,
        )
    raise ValueError(f"Unsupported HKPM method: {method}")


def _coupling_strength(args, phonon):
    return CONST.compute_coupling_strength(
        args.coupling_strength_cm,
        N=args.N,
        masses=phonon.masses,
        frequencies_au=np.full(len(phonon), CONST.convert_wavenumber(args.phonon_freq)),
    )

def _as_numpy_hkpm_result(kpm_result):
    try:
        import cupy as cp
    except ImportError:
        return kpm_result

    if isinstance(kpm_result.moments, cp.ndarray):
        kpm_result.moments = cp.asnumpy(kpm_result.moments)
    return kpm_result


def _shape_of(value):
    if value is None:
        return None
    shape = getattr(value, "shape", None)
    if shape is None:
        try:
            return (len(value),)
        except TypeError:
            return None
    return tuple(int(dim) for dim in shape)


def _phonon_positions_shape(phonon):
    if hasattr(phonon, "atom_positions"):
        return _shape_of(phonon.atom_positions())
    return _shape_of(getattr(phonon, "R", None))


def _hkpm_metadata(args, phonon, field, H_operator, projector, J):
    if isinstance(projector, list):
        projector_types = [type(Pi).__name__ for Pi in projector]
    else:
        projector_types = type(projector).__name__

    return {
        "backend": args.backend,
        "method": args.method,
        "H_shape": tuple(int(dim) for dim in H_operator.shape),
        "H_type": type(H_operator).__name__,
        "J_type": type(J).__name__,
        "projector_type": projector_types,
        "field_N_photon": getattr(field, "N_photon", None),
        "field_k_vectors_shape": _shape_of(getattr(field, "k_vectors", None)),
        "field_k_shape": _shape_of(getattr(field, "k", None)),
        "field_freq": args.field_freq,
        "effective_field_freq": args.phonon_freq if args.field_freq is None else args.field_freq,
        "max_field_freq": args.max_field_freq,
        "phonon_N": len(phonon),
        "phonon_positions_shape": _phonon_positions_shape(phonon),
        "kpm_moments": args.kpm_moments,
        "nvecs": args.nvecs,
        "seed": args.seed,
        "coupling_strength_cm": args.coupling_strength_cm,
    }


def _construct_hessian_operator(
        args,
        phonon, 
        field, 
        g,
        field_gpu=None):
    
    if args.backend == "cupy" and args.method != "lanczos-fft":
        raise ValueError("--backend cupy is only supported for --method lanczos-fft")

    if args.backend == "cupy":
        if field_gpu is None:
            raise ValueError("field_gpu is required for --backend cupy")
        H_operator = _construct_hessian(
            args.method,
            phonon,
            field_gpu,
            g,
            backend="cupy",
        )
    else:
        H_operator = _construct_hessian(args.method, phonon, field, g, backend="numpy")

    return H_operator

def _solve_with_hkpm(
        args, 
        field,
        phonon,
        H_operator, 
        projector, 
        projector_names, 
        field_gpu=None
        ):
    
    J = symplecticJ(N=H_operator.shape[0], dtype=np.complex128, backend=args.backend)

    hkpm_params = {
        'lanczos_deg': 80,
        'lanczos_tol': 1e-8,
        'power_iteration_param': {'max_iter': 200, 'tol': 1e-5},
    }

    lanczos_hkpm = LanczosHKPM(
        hessian=H_operator,
        symplecticJ=J,
        projector=projector,
        projector_names = projector_names,
        backend=args.backend,
        skip_pd_check=True,
        **hkpm_params
    )

    moment_params = {
        'M': args.kpm_moments,
        'nvecs': args.nvecs,
        'seed': args.seed,
    }
    kpm_result = lanczos_hkpm.compute_moment(**moment_params)
    kpm_result.metadata = _hkpm_metadata(
        args=args,
        phonon=phonon,
        field=field_gpu if args.backend == "cupy" else field,
        H_operator=H_operator,
        projector=projector,
        J=J,
    )

    return _as_numpy_hkpm_result(kpm_result)

def _solve_with_symplectic(
        phonon, field, g, full_mode_content = False
        ):
    """
    Solve the polariton system with symplectic diagonalization.

    Parameters:
    phonon :
        Phonon
    field :
        Field
    g : float
        Coupling strength
    """

    # building the Hessian matrix
    H_operator = HessianDenseCoupling(phonon=phonon, field=field, coupling_strength=g)
    H_dense = np.real_if_close(H_operator @ np.eye(H_operator.shape[0]))
    H_dense = np.asarray(H_dense, dtype=np.float64)

    start = time.time()
    D, S = full_williamson(H_dense)
    runtime = {'diag': time.time() - start}

    N_modes = H_operator.shape[0] // 2
    omega = np.real(np.diag(D)[:N_modes])
    q_photon_slice = slice(
        H_operator.N_phonon,
        H_operator.N_phonon + H_operator.N_photon,
    )
    if full_mode_content:
        mode_content = np.real(get_mode_content(H_dense, S))

        return {
            'omega': omega,
            'mode_content': mode_content,
            'runtime': runtime,
        }
    
    else:
        photon_weight = np.real(get_photon_content(H_dense, S, qf_slice=q_photon_slice))

        return {
            'omega': omega,
            'photon_weight': photon_weight,
            'runtime': runtime,
        }

if __name__ == '__main__':
    args = parse_args()

    if args.backend == "cupy" and args.method != "lanczos-fft":
        raise ValueError("--backend cupy is only supported for --method lanczos-fft")

    exists, output_path = _result_exists(args)
    if exists and not args.force:
        print(f"Skip existing {args.method} result in {output_path}")
        sys.exit(0)
    if exists and args.force:
        print(f"Force rewriting existing {args.method} result in {output_path}")

    field_params = _process_field_parameters(args)
    phonon_params = _process_phonon_parameters(
        args, Lx = field_params['Lx'], Ly = field_params['Ly'], Lz = field_params['Lz']
        )
    
    field = _construct_field(field_params, optic_type=args.optic_type, backend="numpy")
    field_gpu = None
    if args.backend == "cupy":
        field_gpu = _construct_field(field_params, optic_type=args.optic_type, backend="cupy")
    matter = _construct_phonon(phonon_params)

    g = _coupling_strength(args, matter)

    if args.method == 'symplectic':
        result = _solve_with_symplectic(matter, field, g)
    else:
        H_operator = _construct_hessian_operator(
            args,
            phonon=matter,
            field=field,
            g=g,
            field_gpu=field_gpu,
        )

        projector = [
            OperatorProjector(operator=H_operator, projection='photon', backend=args.backend),
            OperatorProjector(operator=H_operator, projection='phonon', backend=args.backend),
        ]

        projector_names = ['photon', 'phonon']

        result = _solve_with_hkpm(
            args=args, 
            field=field,
            phonon=matter,
            H_operator=H_operator, 
            projector=projector, 
            projector_names=projector_names,
            field_gpu=field_gpu
            )

    result_dict = _result_dictionary(args, result)
    output_path = _write_result(args, result_dict)
    print(f"Wrote {args.method} result to {output_path}")

    
