import argparse
import pickle
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
DEFAULT_OUTPUT_DIR = REPO_ROOT.parent / "datadump"

import numpy as np

import core.constant as CONST

from core.hkpm import LanczosHKPM
from core.linear_phonon import BundleLinearPhononChain2D
from core.projector import UnityProjector
from core.symplectic import full_williamson, symplecticJ


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run phonon-only vibrational DOS calculations."
    )

    parser.add_argument(
        "--output", "-O", type=str,
        default="",
    )

    parser.add_argument(
        "--force", "-F",
        action="store_true",
        help="Overwrite an existing matching entry in the output pickle.",
    )

    parser.add_argument(
        "--method", "-m",
        default='lanczos-fft',
        choices=["symplectic", "lanczos", "lanczos-dense", "lanczos-fft"],
        help="Calculation method for the phonon-only vibrational DOS.",
    )

    parser.add_argument(
        "--backend",
        choices=["numpy", "cupy"],
        default="numpy",
        help="Execution backend for Lanczos HKPM recurrence.",
    )

    parser.add_argument(
        "--N", "-N", type=int, required=True,
        help="Number of phonon atoms per run.py-compatible lattice unit.",
    )

    parser.add_argument(
        "--N-bundle", "-Nb", type=int, default=1,
        help="Number of bundled phonon chains.",
    )

    parser.add_argument(
        "--seed", "-s", type=int, required=True,
    )

    parser.add_argument(
        "--phonon-type", "-t", type=str, required=True,
        choices=["dyson", "ordered"],
    )

    parser.add_argument(
        "--phonon-freq", "-fm", type=float, default=500,
        help="Set the pinning frequency of the Dyson chain or the ordered chain.",
    )

    parser.add_argument(
        "--max-field-freq", type=float, default=5000,
        help="Use the same Lz construction as run.py without constructing a field.",
    )

    parser.add_argument(
        "--dyson-parameters", nargs=2, type=float,
        metavar=("alpha", "theta_cm"), default=None,
    )

    parser.add_argument(
        "--masses", type=float, default=1,
    )

    parser.add_argument(
        "--padding", type=float, default=100,
    )

    parser.add_argument(
        "--bundle-direction",
        choices=["x", "y"],
        default="x",
    )

    parser.add_argument(
        "--xy-dipole",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Control the same phonon dipole-orientation switch used by run.py.",
    )

    parser.add_argument(
        "--kpm-moments", type=int, default=3000,
    )

    parser.add_argument(
        "--nvecs", type=int, default=16,
    )

    return parser.parse_args()


def _result_keys(args):
    if args.phonon_type == "dyson":
        if args.dyson_parameters is None:
            raise ValueError("--dyson-parameters is required for --phonon-type dyson")
        alpha, theta_cm = args.dyson_parameters
        phonon_parameters = ("dyson", args.phonon_freq, alpha, theta_cm)
    elif args.phonon_type == "ordered":
        phonon_parameters = ("ordered", args.phonon_freq)
    else:
        raise Exception

    return phonon_parameters, (args.N, args.N_bundle), args.seed


def _result_dictionary(args, result):
    phonon_key, system_key, seed_key = _result_keys(args)

    return {
        phonon_key: {
            system_key: {seed_key: result}
        }
    }


def _update_existing_result(exist_result, result_dict):
    for phonon_key, phonon_result in result_dict.items():
        exist_phonon = exist_result.setdefault(phonon_key, {})
        for system_key, system_result in phonon_result.items():
            exist_system = exist_phonon.setdefault(system_key, {})
            exist_system.update(system_result)

    return exist_result


def _output_path(args):
    backend_suffix = "-gpu" if args.backend == "cupy" else ""
    output_name = f"phonon-{args.method}{backend_suffix}.pkl"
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
        with output_path.open("rb") as handle:
            existing_result = pickle.load(handle)
    else:
        existing_result = {}

    result = _update_existing_result(existing_result, result_dict)

    with output_path.open("wb") as handle:
        pickle.dump(result, handle)

    return output_path


def _result_exists(args):
    output_path = _output_path(args)
    if not output_path.exists():
        return False, output_path

    with output_path.open("rb") as handle:
        existing_result = pickle.load(handle)

    phonon_key, system_key, seed_key = _result_keys(args)
    exists = (
        phonon_key in existing_result
        and system_key in existing_result[phonon_key]
        and seed_key in existing_result[phonon_key][system_key]
    )

    return exists, output_path


def _process_box_parameters(args):
    base_frequency = args.phonon_freq
    max_frequency = args.max_field_freq

    Lx = Ly = CONST.calculate_cavity_length(base_frequency)
    Lz = CONST.calculate_cavity_Lx(max_frequency, base_frequency, args.N + 2)

    return Lx, Ly, Lz


def _process_phonon_parameters(args, Lx, Ly, Lz):
    N = args.N

    kappa = CONST.convert_freq_to_spring_const(
        CONST.convert_wavenumber(args.phonon_freq), args.masses
    )

    if args.phonon_type == "dyson":
        if args.dyson_parameters is None:
            raise ValueError("--dyson-parameters is required for --phonon-type dyson")

        alpha, theta_cm = args.dyson_parameters

        theta = CONST.convert_freq_to_spring_const(
            CONST.convert_wavenumber(theta_cm), 1
        )

        spring_constants = {"alpha": alpha, "theta": theta}
    elif args.phonon_type == "ordered":
        spring_constants = 0
    else:
        raise Exception

    return {
        "Lx": Lx,
        "Ly": Ly,
        "Lz": Lz,
        "N": N,
        "N_bundle": args.N_bundle,
        "bundle_direction": args.bundle_direction,
        "random_seed": args.seed,
        "spring_constants": spring_constants,
        "masses": args.masses,
        "xy_dipole": args.xy_dipole,
        "padding": args.padding,
        "pinning": kappa,
    }


def _construct_phonon(phonon_parameters):
    return BundleLinearPhononChain2D(**phonon_parameters)


def _construct_hessian(phonon, backend="numpy", dtype=np.complex128):
    return phonon.get_hessian(form="operator", dtype=dtype, backend=backend)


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


def _hkpm_metadata(args, phonon, H_operator, projector, J):
    return {
        "backend": args.backend,
        "method": args.method,
        "H_shape": tuple(int(dim) for dim in H_operator.shape),
        "H_type": type(H_operator).__name__,
        "J_type": type(J).__name__,
        "projector_type": type(projector).__name__,
        "phonon_N": getattr(phonon, "N", None),
        "phonon_N_chain": getattr(phonon, "N_chain", None),
        "phonon_N_bundle": getattr(phonon, "N_bundle", None),
        "phonon_R_shape": _shape_of(getattr(phonon, "R", None)),
        "kpm_moments": args.kpm_moments,
        "nvecs": args.nvecs,
        "seed": args.seed,
    }


def _solve_with_hkpm(args, phonon):
    H_operator = _construct_hessian(
        phonon,
        backend=args.backend,
        dtype=np.complex128,
    )
    projector = UnityProjector(
        dim=H_operator.shape[0],
        dtype=np.complex128,
        backend=args.backend,
    )
    J = symplecticJ(
        N=H_operator.shape[0],
        dtype=np.complex128,
        backend=args.backend,
    )

    hkpm_params = {
        "lanczos_deg": 80,
        "lanczos_tol": 1e-8,
        "power_iteration_param": {"max_iter": 200, "tol": 1e-5},
    }

    lanczos_hkpm = LanczosHKPM(
        hessian=H_operator,
        symplecticJ=J,
        projector=projector,
        projector_names="phonon",
        backend=args.backend,
        skip_pd_check=True,
        **hkpm_params,
    )

    moment_params = {
        "M": args.kpm_moments,
        "nvecs": args.nvecs,
        "seed": args.seed,
    }

    start = time.time()
    kpm_result = lanczos_hkpm.compute_moment(**moment_params)
    kpm_result.runtime["total"] = time.time() - start
    kpm_result.metadata = _hkpm_metadata(
        args=args,
        phonon=phonon,
        H_operator=H_operator,
        projector=projector,
        J=J,
    )

    return _as_numpy_hkpm_result(kpm_result)


def _solve_with_symplectic(phonon):
    H_dense = phonon.get_hessian(form="matrix", dtype=np.float64)
    H_dense = np.asarray(np.real_if_close(H_dense), dtype=np.float64)

    start = time.time()
    D, S = full_williamson(H_dense)
    runtime = {"diag": time.time() - start}

    N_modes = H_dense.shape[0] // 2
    omega = np.real(np.diag(D)[:N_modes])

    return {
        "omega": omega,
        "runtime": runtime,
    }


if __name__ == "__main__":
    args = parse_args()

    if args.backend == "cupy" and args.method == "symplectic":
        raise ValueError("--backend cupy is only supported for Lanczos methods")

    exists, output_path = _result_exists(args)
    if exists and not args.force:
        print(f"Skip existing {args.method} result in {output_path}")
        sys.exit(0)
    if exists and args.force:
        print(f"Force rewriting existing {args.method} result in {output_path}")

    Lx, Ly, Lz = _process_box_parameters(args)
    phonon_params = _process_phonon_parameters(args, Lx=Lx, Ly=Ly, Lz=Lz)
    matter = _construct_phonon(phonon_params)

    if args.method == "symplectic":
        result = _solve_with_symplectic(matter)
    else:
        result = _solve_with_hkpm(args, matter)

    result_dict = _result_dictionary(args, result)
    output_path = _write_result(args, result_dict)
    print(f"Wrote {args.method} phonon-only result to {output_path}")
