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
CLI-based script for running W(CO)6 / W(13CO)6 cavity IPR calculations.
"""


def _load_run_module():
    spec = importlib.util.spec_from_file_location(
        "wco6_run",
        Path(__file__).resolve().with_name("run.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = _load_run_module()


def parse_args():
    parser = argparse.ArgumentParser(description="Run W(CO)6 cavity IPR calculations.")

    parser.add_argument("--output", "-O", type=str, default="")
    parser.add_argument(
        "--force", "-F",
        action="store_true",
        help="Overwrite an existing matching entry in the output pickle.",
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
        "--N-yz", "--n-yz", "-N",
        dest="N_yz",
        type=int,
        default=None,
        help="Initial square-grid size for ky/kz integer indices, as in molecules.ipynb.",
    )
    parser.add_argument(
        "--composition", "-c",
        nargs=2,
        type=int,
        metavar=("N_WCO6", "N_W13CO6"),
        help=(
            "Number of W(CO)6 and W(13CO)6 molecules. If omitted, both counts "
            "are calculated from the trimmed k-vector count and --dipole-kvec-ratio."
        ),
    )
    parser.add_argument(
        "--dipole-kvec-ratio", "-r",
        type=float,
        default=1.0,
        help="Ratio used when deriving molecule counts from the trimmed k-vector count.",
    )
    parser.add_argument("--seed", "-s", type=int, required=True)
    parser.add_argument(
        "--dipole-moment",
        type=float,
        default=1.0,
        help="Transition dipole magnitude passed to EnsembleYzWCO6.",
    )
    parser.add_argument(
        "--frequency-disorder-std-cm",
        type=float,
        default=0.0,
        help=(
            "Standard deviation in cm^-1 for molecule-level normal frequency "
            "disorder. The default 0 keeps bare molecular frequencies."
        ),
    )
    parser.add_argument(
        "--x-coordinate",
        type=float,
        default=None,
        help="Fixed x coordinate of the molecular plane. Defaults to Lx / 2.",
    )

    parser.add_argument(
        "--coupling-strength-cm", "-g",
        type=float,
        required=True,
        help="Light-matter coupling strength in cm^-1.",
    )
    parser.add_argument(
        "--field-freq", "-ff",
        type=float,
        default=1930.0,
        help="Base cavity frequency in cm^-1.",
    )
    parser.add_argument(
        "--max-field-freq",
        type=float,
        default=3000.0,
        help="Maximum cavity frequency used to set the y/z box length.",
    )
    parser.add_argument(
        "--cavity-freq-cutoff",
        type=float,
        default=None,
        help=(
            "Maximum retained cavity frequency in cm^-1. Defaults to --max-field-freq. "
            "Modes at or above this frequency are trimmed before molecule counts are derived."
        ),
    )
    parser.add_argument(
        "--field-dim",
        type=int,
        choices=[1, 2],
        default=1,
        help=(
            "Dimension of the in-plane k-vector set. If 1D, one of ky/kz is "
            "varied and the other is fixed. If 2D, both ky and kz are varied."
        ),
    )
    parser.add_argument(
        "--field-axis",
        choices=["z", "y"],
        default="z",
        help="For --field-dim 1, choose whether to enumerate kz or ky.",
    )
    parser.add_argument(
        "--n-kyz",
        type=int,
        default=None,
        help="Number of kyz cavity modes. Defaults to len(matter) // 2.",
    )
    parser.add_argument(
        "--kx-index",
        type=int,
        default=1,
        help="Standing-wave x mode index, with kx = index * pi / Lx.",
    )
    parser.add_argument(
        "--ky-index",
        type=int,
        default=0,
        help="Fixed periodic y mode index when --field-dim 1 --field-axis z.",
    )
    parser.add_argument(
        "--kz-index",
        type=int,
        default=0,
        help="Fixed periodic z mode index when --field-dim 1 --field-axis y.",
    )
    parser.add_argument(
        "--ignore-V",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use unit mode-volume normalization.",
    )
    parser.add_argument(
        "--nufft-eps",
        type=float,
        default=RUN.DEFAULT_NUFFT_EPS,
        help="Requested FINUFFT/cuFINUFFT tolerance for cavity coupling contractions.",
    )

    parser.add_argument("--kpm-moments", type=int, default=3000)
    parser.add_argument("--nvecs", type=int, default=16)
    parser.add_argument(
        "--sqrt-lanczos-process",
        choices=["batch", "single"],
        default="batch",
        help=(
            "How LanczosApproxSqrtMatrix applies sqrt(K) to HKPM probes. "
            "'batch' is faster but stores all probe Krylov bases at once; "
            "'single' processes one probe at a time to reduce memory."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        required=True,
        help="Number of matter-site projectors reconstructed in memory at a time for HKPM IPR.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=5000,
        help="Frequency grid size for reconstructing HKPM IPR.",
    )
    parser.add_argument(
        "--max-moment",
        type=int,
        default=None,
        help="Maximum number of HKPM moments to use for reconstruction.",
    )
    parser.add_argument(
        "--ipr-threshold",
        type=float,
        default=1e-1,
        help="Set reconstructed IPR to zero where the total local DOS is below this threshold.",
    )
    parser.add_argument(
        "--ipr-group-size",
        type=int,
        default=1,
        help=(
            "Number of adjacent matter oscillator indices grouped into one IPR site. "
            "Use 3 for molecule-level W(CO)6 delocalization."
        ),
    )
    parser.add_argument(
        "--symplectic-threshold",
        type=float,
        default=1e-2,
        help="Set exact-mode IPR to zero where the matter content is below this threshold.",
    )

    return parser.parse_args()


def _result_key(args):
    return RUN._result_key(args)


def _result_keys(args):
    """Compatibility name for callers; returns the simplified flat key."""
    return _result_key(args)


def _result_dictionary(args, result):
    return {_result_key(args): result}


def _output_path(args):
    backend_suffix = "-gpu" if args.backend == "cupy" else ""
    output_name = f"wco6-{args.method}-ipr{backend_suffix}.pkl"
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

    exists = _result_key(args) in existing_result
    return exists, output_path


def _construct_system(args):
    return RUN._construct_system(args)


def _inverse_participation_ratio(weights):
    numerator = np.sum(weights, axis=-1) ** 2
    denominator = np.sum(weights**2, axis=-1)
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator > 0,
    )


def _group_site_weights(weights, group_size):
    if not isinstance(group_size, int):
        raise TypeError("--ipr-group-size must be an integer")
    if group_size <= 0:
        raise ValueError("--ipr-group-size must be positive")
    if weights.shape[-1] % group_size != 0:
        raise ValueError("number of matter oscillators must be divisible by --ipr-group-size")
    if group_size == 1:
        return weights
    grouped_shape = (*weights.shape[:-1], weights.shape[-1] // group_size, group_size)
    return np.sum(weights.reshape(grouped_shape), axis=-1)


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


def _as_numpy_array(values):
    try:
        import cupy as cp
    except ImportError:
        cp = None

    if cp is not None and isinstance(values, cp.ndarray):
        return cp.asnumpy(values)
    return np.asarray(values)


def _as_real_array(values, name):
    values = _as_numpy_array(values)
    values = np.real_if_close(values)
    if np.iscomplexobj(values):
        if not np.allclose(values.imag, 0.0):
            raise ValueError(f"{name} has a non-negligible imaginary component")
        values = values.real
    return np.asarray(values, dtype=np.float64)


def _as_numpy_ipr_result(ipr_result):
    return {
        key: _as_numpy_array(value) if hasattr(value, "shape") else value
        for key, value in ipr_result.items()
    }


def _solve_symplectic_ipr(args, matter, field):
    start = time.time()
    result = RUN._solve_with_symplectic(
        matter,
        field,
        args.coupling_strength_cm,
        full_mode_content=True,
    )

    mode_content = result["mode_content"]
    matter_content_by_site = np.real(mode_content[:, :len(matter)])
    photon_weight = np.real(np.sum(mode_content[:, len(matter):], axis=1))
    grouped_matter_content = _group_site_weights(
        matter_content_by_site,
        args.ipr_group_size,
    )
    matter_weight = np.sum(grouped_matter_content, axis=1)
    mode_ipr = _inverse_participation_ratio(grouped_matter_content)
    mode_ipr = np.where(matter_weight < args.symplectic_threshold, 0.0, mode_ipr)
    pdos_ipr = _symplectic_pdos_ipr(
        args,
        result["omega"],
        grouped_matter_content,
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
        "matter_weight": matter_weight,
        "vibrational_weight": matter_weight,
        "photon_weight": photon_weight,
        "vibrational_dos": {
            "omega": result["omega"],
            "omega_cm": CONST.to_cm(result["omega"]),
            "weight": matter_weight,
            "representation": "discrete_delta",
        },
        "photon_dos": {
            "omega": result["omega"],
            "omega_cm": CONST.to_cm(result["omega"]),
            "weight": photon_weight,
            "representation": "discrete_delta",
        },
        "runtime": {
            **result["runtime"],
            "ipr": time.time() - start,
        },
        "metadata": {
            "system": "wco6",
            "method": args.method,
            "backend": args.backend,
            "symplectic_threshold": args.symplectic_threshold,
            "coupling_strength_cm": args.coupling_strength_cm,
            "frequency_disorder_std_cm": getattr(
                args,
                "frequency_disorder_std_cm",
                0.0,
            ),
            "frequency_offsets_cm": np.asarray(
                getattr(matter, "frequency_offsets_cm", [])
            ),
            "molecule_frequencies_cm": np.asarray(
                getattr(matter, "molecule_frequencies_cm", [])
            ),
            "matter_N": len(matter),
            "matter_R_shape": RUN._shape_of(getattr(matter, "R", None)),
            "composition": RUN._composition_tuple(args),
            "ipr_group_size": args.ipr_group_size,
            "num_ipr_groups": grouped_matter_content.shape[1],
            "grid_size": args.grid_size,
            "max_moment": args.max_moment,
            "effective_moments": _ipr_moment_count(args),
            "ipr_threshold": args.ipr_threshold,
            "dos_representation": "delta_kernel_grid",
            "mode_dos_representation": "discrete_delta",
        },
    }


def _matter_projector(args, H_operator):
    matter_indices = H_operator.phonon_half_indices
    try:
        import cupy as cp
    except ImportError:
        cp = None
    if cp is not None and isinstance(matter_indices, cp.ndarray):
        matter_indices_for_slicing = cp.asnumpy(matter_indices)
    else:
        matter_indices_for_slicing = np.asarray(matter_indices)

    projector = IndicesProjector(
        dim=H_operator.shape[0],
        indices=matter_indices_for_slicing,
        backend=args.backend,
    )
    return projector, "matter", {"num_indices": len(matter_indices_for_slicing)}


def _ipr_moment_count(args):
    return args.max_moment if args.max_moment is not None else args.kpm_moments


def _solve_hkpm_ipr(args, matter, field, field_gpu):
    H_operator = RUN._construct_hessian_operator(
        args,
        matter=matter,
        field=field,
        field_gpu=field_gpu,
    )
    projector, projector_names, coarse_grain = _matter_projector(args, H_operator)
    J = RUN.symplecticJ(N=H_operator.shape[0], dtype=np.complex128, backend=args.backend)

    hkpm_params = {
        "lanczos_deg": 80,
        "lanczos_tol": 1e-8,
        "lanczos_process": args.sqrt_lanczos_process,
        "power_iteration_param": {"max_iter": 200, "tol": 1e-5},
    }
    lanczos_hkpm = RUN.LanczosHKPM(
        hessian=H_operator,
        symplecticJ=J,
        projector=projector,
        projector_names=projector_names,
        backend=args.backend,
        skip_pd_check=True,
        **hkpm_params,
    )

    start = time.time()
    ipr_result = lanczos_hkpm.compute_ipr(
        M=_ipr_moment_count(args),
        nvecs=args.nvecs,
        projector=projector,
        seed=args.seed,
        batch_size=args.batch_size,
        grid_size=args.grid_size,
        group_size=args.ipr_group_size,
    )
    ipr_result = _as_numpy_ipr_result(ipr_result)

    metadata = RUN._hkpm_metadata(
        args=args,
        matter=matter,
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
            "group_size": args.ipr_group_size,
            "max_moment": args.max_moment,
            "effective_moments": _ipr_moment_count(args),
            "ipr_threshold": args.ipr_threshold,
            "probe_sets": ipr_result.get("metadata", {}).get("probe_sets"),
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

    matter, field, field_gpu = _construct_system(args)

    if args.method == "symplectic":
        result = _solve_symplectic_ipr(args, matter, field)
    else:
        result = _solve_hkpm_ipr(args, matter, field, field_gpu)

    result_dict = _result_dictionary(args, result)
    output_path = _write_result(args, result_dict)
    print(f"Wrote {args.method} IPR result to {output_path}")
