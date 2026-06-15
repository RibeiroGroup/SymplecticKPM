import argparse
import pickle
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

import core.constant as CONST

from core.hkpm import LanczosHKPM
from core.phonon import BundleLinearPhononChain2D, BundlePhononChainHessian
from core.projector import UnityProjector
from core.symplectic import symplecticJ


try:
    import cupy as cp
except ImportError as exc:  # pragma: no cover - depends on local GPU install
    cp = None
    CUPY_IMPORT_ERROR = exc
else:
    CUPY_IMPORT_ERROR = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run phonon-only Lanczos HKPM with GPU Chebyshev recurrence."
    )
    parser.add_argument("--output", "-O", type=str, default="")
    parser.add_argument("--N", "-N", type=int, required=True)
    parser.add_argument("--N-bundle", "-Nb", type=int, default=1)
    parser.add_argument("--bundle-direction", choices=["x", "y"], default="x")
    parser.add_argument("--seed", "-s", type=int, required=True)
    parser.add_argument(
        "--phonon-type",
        "-t",
        type=str,
        required=True,
        choices=["dyson", "ordered"],
    )
    parser.add_argument(
        "--phonon-freq",
        "-fm",
        type=float,
        default=500,
        help="Pinning frequency in cm^-1.",
    )
    parser.add_argument(
        "--dyson-parameters",
        nargs=2,
        type=float,
        metavar=("alpha", "theta_cm"),
        default=None,
    )
    parser.add_argument("--masses", type=float, default=1.0)
    parser.add_argument("--padding", type=float, default=100.0)
    parser.add_argument("--Lx", type=float, default=None)
    parser.add_argument("--Ly", type=float, default=None)
    parser.add_argument("--Lz", type=float, default=None)
    parser.add_argument("--kpm-moments", type=int, default=3000)
    parser.add_argument("--nvecs", type=int, default=16)
    parser.add_argument("--lanczos-deg", type=int, default=80)
    parser.add_argument("--lanczos-tol", type=float, default=1e-8)
    parser.add_argument("--power-max-iter", type=int, default=200)
    parser.add_argument("--power-tol", type=float, default=1e-5)
    parser.add_argument("--dtype", choices=["complex64", "complex128"], default="complex128")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def _dtype(name):
    if name == "complex64":
        return np.complex64
    if name == "complex128":
        return np.complex128
    raise ValueError(f"Unsupported dtype {name!r}")


def _box_lengths(args):
    default_length = CONST.calculate_cavity_length(args.phonon_freq)
    return (
        default_length if args.Lx is None else args.Lx,
        default_length if args.Ly is None else args.Ly,
        default_length if args.Lz is None else args.Lz,
    )


def _spring_and_pinning(args):
    pinning = CONST.convert_freq_to_spring_const(
        CONST.convert_wavenumber(args.phonon_freq),
        args.masses,
    )

    if args.phonon_type == "ordered":
        return 0.0, pinning

    if args.dyson_parameters is None:
        raise ValueError("--dyson-parameters is required for --phonon-type dyson")

    alpha, theta_cm = args.dyson_parameters
    theta = CONST.convert_freq_to_spring_const(
        CONST.convert_wavenumber(theta_cm),
        1.0,
    )
    return {"alpha": alpha, "theta": theta}, pinning


def construct_phonon(args):
    Lx, Ly, Lz = _box_lengths(args)
    spring_constants, pinning = _spring_and_pinning(args)

    return BundleLinearPhononChain2D(
        Lx=Lx,
        Ly=Ly,
        Lz=Lz,
        N=args.N,
        N_bundle=args.N_bundle,
        bundle_direction=args.bundle_direction,
        spring_constants=spring_constants,
        pinning=pinning,
        masses=args.masses,
        random_seed=args.seed,
        xy_dipole=True,
        padding=args.padding,
    )


def construct_operators(phonon, dtype):
    K_cpu = BundlePhononChainHessian(
        intra_chain_spring_constants=phonon.spring_constants,
        inter_chain_spring_constants=phonon.inter_chains_spring_constants,
        pinning=phonon.pinning,
        masses=phonon.masses,
        dtype=dtype,
        backend="numpy",
    )
    J_cpu = symplecticJ(N=K_cpu.shape[0], dtype=dtype, backend="numpy")
    Pi_cpu = UnityProjector(dim=K_cpu.shape[0], dtype=dtype)

    K_gpu = BundlePhononChainHessian(
        intra_chain_spring_constants=phonon.spring_constants,
        inter_chain_spring_constants=phonon.inter_chains_spring_constants,
        pinning=phonon.pinning,
        masses=phonon.masses,
        dtype=dtype,
        backend="cupy",
    )
    J_gpu = symplecticJ(N=K_cpu.shape[0], dtype=dtype, backend="cupy")

    return K_cpu, J_cpu, Pi_cpu, K_gpu, J_gpu


def run_hkpm(args):
    if cp is None:
        raise ImportError("cupy/cupyx is required for run_gpu.py") from CUPY_IMPORT_ERROR

    dtype = _dtype(args.dtype)
    phonon = construct_phonon(args)
    K_cpu, J_cpu, Pi_cpu, K_gpu, J_gpu = construct_operators(phonon, dtype)

    hkpm = LanczosHKPM(
        hessian=K_cpu,
        symplecticJ=J_cpu,
        projector=Pi_cpu,
        projector_names="phonon",
        hessian_GPU=K_gpu,
        symplecticJ_GPU=J_gpu,
        lanczos_deg=args.lanczos_deg,
        lanczos_tol=args.lanczos_tol,
        power_iteration_param={
            "max_iter": args.power_max_iter,
            "tol": args.power_tol,
        },
        skip_pd_check=True,
        dtype=dtype,
    )

    start = time.time()
    result = hkpm.compute_moment(
        M=args.kpm_moments,
        nvecs=args.nvecs,
        seed=args.seed,
    )
    if isinstance(result.moments, cp.ndarray):
        result.moments = cp.asnumpy(result.moments)
    result.runtime["total"] = time.time() - start

    return {
        "result": result,
        "params": {
            "N": args.N,
            "N_bundle": args.N_bundle,
            "bundle_direction": args.bundle_direction,
            "seed": args.seed,
            "phonon_type": args.phonon_type,
            "phonon_freq": args.phonon_freq,
            "dyson_parameters": args.dyson_parameters,
            "masses": args.masses,
            "padding": args.padding,
            "kpm_moments": args.kpm_moments,
            "nvecs": args.nvecs,
            "lanczos_deg": args.lanczos_deg,
            "lanczos_tol": args.lanczos_tol,
            "dtype": args.dtype,
        },
    }


def output_path(args):
    output = args.output or "bundle-phonon-lanczos-gpu.pkl"
    path = Path(output)
    if path.is_dir():
        path = path / "bundle-phonon-lanczos-gpu.pkl"
    elif path.suffix == "":
        path.mkdir(parents=True, exist_ok=True)
        path = path / "bundle-phonon-lanczos-gpu.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_result(args, payload):
    path = output_path(args)
    if args.skip_existing and path.exists():
        print(f"Skip existing result in {path}")
        return path

    with path.open("wb") as handle:
        pickle.dump(payload, handle)
    return path


if __name__ == "__main__":
    args = parse_args()
    payload = run_hkpm(args)
    path = write_result(args, payload)
    print(f"Wrote bundle phonon-only GPU Lanczos HKPM result to {path}")
