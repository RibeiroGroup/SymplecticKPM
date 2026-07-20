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
import core.hkpm as HKPM
from core.projector import IndicesProjector


"""
CLI-based script for running IPR calculation
"""

def _load_run_module():
    spec = importlib.util.spec_from_file_location(
        "polariton_run",
        Path(__file__).resolve().with_name("run.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = _load_run_module()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run polariton IPR calculations."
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
        "--optic-type", "-o", required=True,
        choices=["waveguide", "cavity"],
    )

    parser.add_argument(
        "--method", "-m",
        required=True,
        choices=["symplectic", "lanczos-dense", "lanczos-fft"],
        help="Calculation method for the IPR.",
    )

    parser.add_argument(
        "--backend",
        choices=["numpy", "cupy"],
        default="numpy",
        help="Execution backend for Lanczos HKPM recurrence. GPU support is only for lanczos-fft.",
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
        "--coupling-strength-cm", "-g", type=float, required=True,
        help="Light-matter coupling strength in cm^-1.",
    )

    parser.add_argument(
        "--field-freq", "-ff", type=float, default=None,
    )

    parser.add_argument(
        "--max-field-freq", type=float, default=5000,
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
        "--kpm-moments", type=int, default=3000,
    )

    parser.add_argument(
        "--nvecs", type=int, default=16,
    )

    parser.add_argument(
        "--batch-size", type=int, required=True,
        help="Number of phonon-site projectors reconstructed in memory at a time for HKPM IPR.",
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
        help="Set reconstructed IPR to zero where the total local DOS is below this threshold.",
    )

    parser.add_argument(
        "--symplectic-threshold", type=float, default=1e-2,
        help="Set exact-mode IPR to zero where the phonon content is below this threshold.",
    )

    return parser.parse_args()


def _result_keys(args):
    return RUN._result_keys(args)


def _result_dictionary(args, result):
    setup_key, run_key, seed_key = _result_keys(args)
    return {
        setup_key: {
            run_key: {seed_key: result}
        }
    }


def _output_path(args):
    backend_suffix = "-gpu" if args.backend == "cupy" else ""
    output_name = f"{args.optic_type}-{args.method}-ipr{backend_suffix}.pkl"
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

    result = RUN._update_existing_result(existing_result, result_dict)

    with output_path.open("wb") as handle:
        pickle.dump(result, handle)

    return output_path


def _result_exists(args):
    output_path = _output_path(args)
    if not output_path.exists():
        return False, output_path

    with output_path.open("rb") as handle:
        existing_result = pickle.load(handle)

    setup_key, run_key, seed_key = _result_keys(args)
    exists = (
        setup_key in existing_result
        and run_key in existing_result[setup_key]
        and seed_key in existing_result[setup_key][run_key]
    )

    return exists, output_path


def _construct_system(args):
    field_params = RUN._process_field_parameters(args)
    phonon_params = RUN._process_phonon_parameters(
        args,
        Lx=field_params["Lx"],
        Ly=field_params["Ly"],
        Lz=field_params["Lz"],
    )

    field = RUN._construct_field(field_params, optic_type=args.optic_type, backend="numpy")
    field_gpu = None
    if args.backend == "cupy":
        field_gpu = RUN._construct_field(field_params, optic_type=args.optic_type, backend="cupy")
    phonon = RUN._construct_phonon(phonon_params)

    g = RUN._coupling_strength(args, phonon)

    return phonon, field, field_gpu, g


def _inverse_participation_ratio(weights):
    numerator = np.sum(weights, axis=-1) ** 2
    denominator = np.sum(weights**2, axis=-1)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator > 0,
    )


def _symplectic_pdos_ipr(args, omega, site_weights):
    num_moments = _ipr_moment_count(args)
    grid_size = args.grid_size
    rho_site = np.zeros((site_weights.shape[1], grid_size), dtype=np.float64)
    energy = None

    for site_index in range(site_weights.shape[1]):
        pdos = HKPM.construct_approximator(
            HKPM.DeltaKernel(
                omega,
                site_weights[:, site_index],
                num_moments=num_moments,
            ),
            grid_size=grid_size,
        )
        if energy is None:
            energy = pdos["E"]
        rho_site[site_index, :] = np.real(pdos["rho_A"])

    rho_sum = np.sum(rho_site, axis=0)
    rho_square_sum = np.sum(rho_site**2, axis=0)
    ipr = np.divide(
        rho_sum**2,
        rho_square_sum,
        out=np.zeros_like(rho_sum, dtype=np.float64),
        where=rho_square_sum > 0.0,
    )
    ipr = np.where(rho_sum < args.ipr_threshold, 0.0, ipr)

    return {
        "E": energy,
        "E_cm": CONST.to_cm(energy),
        "ipr": ipr,
        "rho_site": rho_site,
        "rho_site_sum": rho_sum,
        "rho_site_square_sum": rho_square_sum,
    }


def _as_real_array(values, name):
    values = _as_numpy_array(values)
    values = np.real_if_close(values)
    if np.iscomplexobj(values):
        if not np.allclose(values.imag, 0.0):
            raise ValueError(f"{name} has a non-negligible imaginary component")
        values = values.real
    return np.asarray(values, dtype=np.float64)


def _as_numpy_array(values):
    try:
        import cupy as cp
    except ImportError:
        cp = None

    if cp is not None and isinstance(values, cp.ndarray):
        return cp.asnumpy(values)
    return np.asarray(values)


def _as_numpy_ipr_result(ipr_result):
    return {
        key: _as_numpy_array(value) if hasattr(value, "shape") else value
        for key, value in ipr_result.items()
    }


def _solve_symplectic_ipr(args, phonon, field, g):
    """
    Solving for IPR with symplectic diagonalization.
    """
    start = time.time()
    result = RUN._solve_with_symplectic(
        phonon,
        field,
        g,
        full_mode_content=True,
    )

    mode_content = result["mode_content"]
    phonon_content_by_site = np.real(mode_content[:, :len(phonon)])
    phonon_weight = np.sum(phonon_content_by_site, axis=1)
    mode_ipr = _inverse_participation_ratio(phonon_content_by_site)
    mode_ipr = np.where(phonon_weight < args.symplectic_threshold, 0.0, mode_ipr)
    pdos_ipr = _symplectic_pdos_ipr(
        args,
        result["omega"],
        phonon_content_by_site,
    )

    return {
        "E": pdos_ipr["E"],
        "E_cm": pdos_ipr["E_cm"],
        "ipr": pdos_ipr["ipr"],
        "rho_site": pdos_ipr["rho_site"],
        "rho_site_sum": pdos_ipr["rho_site_sum"],
        "rho_site_square_sum": pdos_ipr["rho_site_square_sum"],
        "omega": result["omega"],
        "omega_cm": CONST.to_cm(result["omega"]),
        "mode_ipr": mode_ipr,
        "phonon_weight": phonon_weight,
        "runtime": {
            **result["runtime"],
            "ipr": time.time() - start,
        },
        "metadata": {
            "method": args.method,
            "backend": args.backend,
            "symplectic_threshold": args.symplectic_threshold,
            "coupling_strength_cm": args.coupling_strength_cm,
            "phonon_N": len(phonon),
            "phonon_R_shape": RUN._shape_of(getattr(phonon, "R", None)),
            "grid_size": args.grid_size,
            "max_moment": args.max_moment,
            "effective_moments": _ipr_moment_count(args),
            "ipr_threshold": args.ipr_threshold,
            "dos_representation": "delta_kernel_grid",
            "mode_dos_representation": "discrete_delta",
        },
    }


def _phonon_projector(args, H_operator):
    phonon_indices = H_operator.phonon_half_indices
    try:
        import cupy as cp
    except ImportError:
        cp = None
    if cp is not None and isinstance(phonon_indices, cp.ndarray):
        phonon_indices_for_slicing = cp.asnumpy(phonon_indices)
    else:
        phonon_indices_for_slicing = np.asarray(phonon_indices)

    projector = IndicesProjector(
        dim=H_operator.shape[0],
        indices=phonon_indices_for_slicing,
        backend=args.backend,
    )

    return projector, "phonon", {
        "num_indices": len(phonon_indices_for_slicing),
    }


def _ipr_moment_count(args):
    return args.max_moment if args.max_moment is not None else args.kpm_moments


def _solve_hkpm_ipr(args, phonon, field, field_gpu, g):
    H_operator = RUN._construct_hessian_operator(
        args,
        phonon=phonon,
        field=field,
        g=g,
        field_gpu=field_gpu,
    )
    projector, projector_names, coarse_grain = _phonon_projector(args, H_operator)

    J = RUN.symplecticJ(N=H_operator.shape[0], dtype=np.complex128, backend=args.backend)

    hkpm_params = {
        'lanczos_deg': 80,
        'lanczos_tol': 1e-8,
        'power_iteration_param': {'max_iter': 200, 'tol': 1e-5},
    }

    lanczos_hkpm = RUN.LanczosHKPM(
        hessian=H_operator,
        symplecticJ=J,
        projector=projector,
        projector_names=projector_names,
        backend=args.backend,
        skip_pd_check=True,
        **hkpm_params
    )

    start = time.time()
    ipr_result = lanczos_hkpm.compute_ipr(
        M=_ipr_moment_count(args),
        nvecs=args.nvecs,
        projector=projector,
        seed=args.seed,
        batch_size=args.batch_size,
        grid_size=args.grid_size,
    )
    ipr_result = _as_numpy_ipr_result(ipr_result)

    metadata = RUN._hkpm_metadata(
        args=args,
        phonon=phonon,
        field=field_gpu if args.backend == "cupy" else field,
        H_operator=H_operator,
        projector=projector,
        J=J,
    )
    metadata = {
        **metadata,
        "ipr": {
            "coarse_grain": coarse_grain,
            "grid_size": args.grid_size,
            "batch_size": args.batch_size,
            "max_moment": args.max_moment,
            "effective_moments": _ipr_moment_count(args),
            "ipr_threshold": args.ipr_threshold,
        },
    }
    ipr_result["metadata"] = {
        **ipr_result.get("metadata", {}),
        **metadata,
    }

    energy = _as_real_array(ipr_result["E"], "energy grid")
    rho_sum = _as_real_array(ipr_result["rho_sum"], "rho_sum")
    rho_square_sum = _as_real_array(ipr_result["rho2_sum"], "rho2_sum")
    ipr = _as_real_array(ipr_result["ipr"], "ipr")
    ipr = np.where(rho_sum < args.ipr_threshold, 0.0, ipr)

    return {
        "E": energy,
        "E_cm": CONST.to_cm(energy),
        "ipr": ipr,
        "rho_site_sum": rho_sum,
        "rho_site_square_sum": rho_square_sum,
        "ipr_result": ipr_result,
        "coarse_grain": coarse_grain,
        "runtime": {
            **ipr_result["runtime"],
            "ipr_total": time.time() - start,
        },
        "metadata": metadata,
    }


if __name__ == "__main__":
    args = parse_args()

    if args.backend == "cupy" and args.method != "lanczos-fft":
        raise ValueError("--backend cupy is only supported for --method lanczos-fft")

    exists, output_path = _result_exists(args)
    if exists and not args.force:
        print(f"Skip existing {args.method} IPR result in {output_path}")
        sys.exit(0)
    if exists and args.force:
        print(f"Force rewriting existing {args.method} IPR result in {output_path}")

    phonon, field, field_gpu, g = _construct_system(args)

    if args.method == "symplectic":
        result = _solve_symplectic_ipr(args, phonon, field, g)
    else:
        result = _solve_hkpm_ipr(args, phonon, field, field_gpu, g)

    result_dict = _result_dictionary(args, result)
    output_path = _write_result(args, result_dict)
    print(f"Wrote {args.method} IPR result to {output_path}")
