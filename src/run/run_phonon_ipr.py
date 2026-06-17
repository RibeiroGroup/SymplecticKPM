import argparse
import importlib.util
import pickle
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
DEFAULT_OUTPUT_DIR = REPO_ROOT.parent / "datadump"

import numpy as np

import core.constant as CONST
from core.hkpm import LanczosHKPM, construct_approximator
from core.projector import IndicesProjector, UnityProjector
from core.symplectic import full_williamson, get_mode_content, symplecticJ


def _load_run_phonon_module():
    spec = importlib.util.spec_from_file_location(
        "phonon_run",
        Path(__file__).resolve().with_name("run_phonon.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN_PHONON = _load_run_phonon_module()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run bare phonon IPR calculations."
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
        required=True,
        choices=["symplectic", "lanczos", "lanczos-dense", "lanczos-fft"],
        help="Calculation method for the bare phonon IPR.",
    )

    parser.add_argument(
        "--backend",
        choices=["numpy", "cupy"],
        default="numpy",
        help="Execution backend for Lanczos HKPM recurrence.",
    )

    parser.add_argument(
        "--N", "-N", type=int, required=True,
        help="Number of phonon atoms per bundle chain.",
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
        help="Use the same box construction as run_phonon.py.",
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
    )

    parser.add_argument(
        "--kpm-moments", type=int, default=3000,
    )

    parser.add_argument(
        "--nvecs", type=int, default=16,
    )

    parser.add_argument(
        "--width", "-w", type=int, default=10,
        help="Number of phonon sites in each coarse-grained IPR projector.",
    )

    parser.add_argument(
        "--grid-size", type=int, default=5000,
        help="Frequency grid size for reconstructing HKPM IPR.",
    )

    parser.add_argument(
        "--max-moment", type=int, default=None,
        help="Maximum number of HKPM moments to use for reconstruction.",
    )

    parser.add_argument(
        "--ipr-threshold", type=float, default=1e-1,
        help="Set reconstructed IPR to zero where the coarse-grained DOS is below this threshold.",
    )

    parser.add_argument(
        "--symplectic-threshold", type=float, default=1e-2,
        help="Set exact-mode IPR to zero where the phonon content is below this threshold.",
    )

    return parser.parse_args()


def _result_keys(args):
    phonon_key, system_key, seed_key = RUN_PHONON._result_keys(args)
    ipr_system_key = system_key + (args.width,)
    return phonon_key, ipr_system_key, seed_key


def _result_dictionary(args, result):
    phonon_key, system_key, seed_key = _result_keys(args)
    return {
        phonon_key: {
            system_key: {seed_key: result}
        }
    }


def _output_path(args):
    backend_suffix = "-gpu" if args.backend == "cupy" else ""
    output_name = f"phonon-{args.method}-ipr{backend_suffix}.pkl"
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

    result = RUN_PHONON._update_existing_result(existing_result, result_dict)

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


def _construct_phonon(args):
    Lx, Ly, Lz = RUN_PHONON._process_box_parameters(args)
    phonon_params = RUN_PHONON._process_phonon_parameters(args, Lx=Lx, Ly=Ly, Lz=Lz)
    return RUN_PHONON._construct_phonon(phonon_params)


def _as_numpy_hkpm_result(kpm_result):
    try:
        import cupy as cp
    except ImportError:
        return kpm_result

    if isinstance(kpm_result.moments, cp.ndarray):
        kpm_result.moments = cp.asnumpy(kpm_result.moments)
    return kpm_result


def _as_real_array(values, name):
    values = np.real_if_close(values)
    if np.iscomplexobj(values):
        if not np.allclose(values.imag, 0.0):
            raise ValueError(f"{name} has a non-negligible imaginary component")
        values = values.real
    return np.asarray(values, dtype=np.float64)


def _inverse_participation_ratio(weights):
    numerator = np.sum(weights, axis=-1) ** 2
    denominator = np.sum(weights**2, axis=-1)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator > 0,
    )


def _solve_symplectic_ipr(args, phonon):
    H_dense = phonon.get_hessian(form="matrix", dtype=np.float64)
    H_dense = np.asarray(np.real_if_close(H_dense), dtype=np.float64)

    start = time.time()
    D, S = full_williamson(H_dense)
    diag_time = time.time() - start

    omega = np.real(np.diag(D)[: H_dense.shape[0] // 2])
    mode_content = np.real(get_mode_content(H_dense, S))
    phonon_content_by_site = mode_content[:, :len(phonon)]
    phonon_weight = np.sum(phonon_content_by_site, axis=1)
    ipr = _inverse_participation_ratio(phonon_content_by_site)
    ipr = np.where(phonon_weight < args.symplectic_threshold, 0.0, ipr)

    return {
        "omega": omega,
        "omega_cm": CONST.to_cm(omega),
        "ipr": ipr,
        "phonon_weight": phonon_weight,
        "runtime": {
            "diag": diag_time,
        },
        "metadata": {
            "method": args.method,
            "backend": args.backend,
            "width": args.width,
            "symplectic_threshold": args.symplectic_threshold,
            "phonon_N": len(phonon),
            "phonon_N_chain": getattr(phonon, "N_chain", None),
            "phonon_N_bundle": getattr(phonon, "N_bundle", None),
        },
    }


def _site_projectors(args, H_operator):
    width = args.width
    if width <= 0:
        raise ValueError("--width must be positive")

    phonon_indices = np.arange(H_operator.shape[0] // 2)
    if len(phonon_indices) % width != 0:
        raise ValueError(
            f"--width={width} must evenly divide the number of phonon sites "
            f"({len(phonon_indices)})"
        )

    num_grids = len(phonon_indices) // width
    projectors = []
    labels = []
    for grid_index in range(num_grids):
        start = grid_index * width
        stop = start + width
        projectors.append(
            IndicesProjector(
                dim=H_operator.shape[0],
                indices=phonon_indices[start:stop],
                backend=args.backend,
            )
        )
        labels.append(f"site {grid_index}")

    projectors.append(
        UnityProjector(
            dim=H_operator.shape[0],
            dtype=np.complex128,
            backend=args.backend,
        )
    )
    labels.append("phonon")

    return projectors, labels, {
        "num_grids": num_grids,
        "width": width,
    }


def _solve_hkpm_ipr(args, phonon):
    H_operator = RUN_PHONON._construct_hessian(
        phonon,
        backend=args.backend,
        dtype=np.complex128,
    )
    projectors, projector_names, coarse_grain = _site_projectors(args, H_operator)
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
        projector=projectors,
        projector_names=projector_names,
        backend=args.backend,
        skip_pd_check=True,
        **hkpm_params,
    )

    start = time.time()
    kpm_result = lanczos_hkpm.compute_moment(
        M=args.kpm_moments,
        nvecs=args.nvecs,
        seed=args.seed,
    )
    kpm_result.runtime["total"] = time.time() - start
    kpm_result.metadata = {
        "backend": args.backend,
        "method": args.method,
        "H_shape": tuple(int(dim) for dim in H_operator.shape),
        "H_type": type(H_operator).__name__,
        "J_type": type(J).__name__,
        "projector_names": projector_names,
        "phonon_N": len(phonon),
        "phonon_N_chain": getattr(phonon, "N_chain", None),
        "phonon_N_bundle": getattr(phonon, "N_bundle", None),
        "kpm_moments": args.kpm_moments,
        "nvecs": args.nvecs,
        "seed": args.seed,
    }
    kpm_result = _as_numpy_hkpm_result(kpm_result)

    start = time.time()
    rho_sum = None
    rho_square_sum = None
    energy = None
    for grid_index in range(coarse_grain["num_grids"]):
        dos = construct_approximator(
            kpm_result,
            projector_selection=f"site {grid_index}",
            max_moment=args.max_moment,
            grid_size=args.grid_size,
        )
        amplitude = _as_real_array(
            CONST.convert_wavenumber(dos["rho_ph"]),
            f"site {grid_index} DOS",
        )
        if rho_sum is None:
            energy = _as_real_array(dos["E"], "energy grid")
            rho_sum = np.zeros_like(amplitude, dtype=np.float64)
            rho_square_sum = np.zeros_like(amplitude, dtype=np.float64)
        rho_sum += amplitude
        rho_square_sum += amplitude**2

    ipr = np.divide(
        rho_sum**2,
        rho_square_sum,
        out=np.zeros_like(rho_sum, dtype=np.float64),
        where=rho_square_sum > 0,
    )
    ipr = np.where(rho_sum < args.ipr_threshold, 0.0, ipr)

    phonon_dos = construct_approximator(
        kpm_result,
        projector_selection="phonon",
        max_moment=args.max_moment,
        grid_size=args.grid_size,
    )

    kpm_result.metadata = {
        **getattr(kpm_result, "metadata", {}),
        "ipr": {
            "coarse_grain": coarse_grain,
            "grid_size": args.grid_size,
            "max_moment": args.max_moment,
            "ipr_threshold": args.ipr_threshold,
        },
    }

    return {
        "E": energy,
        "E_cm": CONST.to_cm(energy),
        "ipr": ipr,
        "rho_site_sum": rho_sum,
        "rho_site_square_sum": rho_square_sum,
        "phonon_dos": {
            "rho_ph": _as_real_array(
                CONST.convert_wavenumber(phonon_dos["rho_ph"]),
                "phonon DOS",
            ),
            "rho_A": _as_real_array(phonon_dos["rho_A"], "phonon rho_A"),
        },
        "coarse_grain": coarse_grain,
        "kpm_result": kpm_result,
        "runtime": {
            **kpm_result.runtime,
            "ipr_reconstruction": time.time() - start,
        },
        "metadata": {
            "method": args.method,
            "backend": args.backend,
            "H_shape": tuple(int(dim) for dim in H_operator.shape),
            "H_type": type(H_operator).__name__,
            "projector_names": projector_names,
            "phonon_N": len(phonon),
        },
    }


if __name__ == "__main__":
    args = parse_args()

    if args.backend == "cupy" and args.method == "symplectic":
        raise ValueError("--backend cupy is only supported for Lanczos methods")

    exists, output_path = _result_exists(args)
    if exists and not args.force:
        print(f"Skip existing {args.method} bare-phonon IPR result in {output_path}")
        sys.exit(0)
    if exists and args.force:
        print(f"Force rewriting existing {args.method} bare-phonon IPR result in {output_path}")

    phonon = _construct_phonon(args)

    if args.method == "symplectic":
        result = _solve_symplectic_ipr(args, phonon)
    else:
        result = _solve_hkpm_ipr(args, phonon)

    result_dict = _result_dictionary(args, result)
    output_path = _write_result(args, result_dict)
    print(f"Wrote {args.method} bare-phonon IPR result to {output_path}")
