import argparse
import importlib.util
import pickle
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
DEFAULT_OUTPUT_DIR = REPO_ROOT.parent / "datadump"
MOLECULE_IPR_GROUP_SIZE = 3
PHOTON_IPR_GROUP_SIZE = 2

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
        "--precision",
        choices=["single", "double"],
        default="double",
        help="Numerical precision used by fields, Hessians, and solvers.",
    )
    parser.add_argument(
        "--N-yz", "--n-yz", "-N",
        dest="N_yz",
        type=int,
        required=True,
        help=(
            "Positive ky/kz integer-index extent. Indices run symmetrically "
            "from -(N_yz - 1) through N_yz - 1."
        ),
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
        "--kx-index",
        type=int,
        default=1,
        help="Standing-wave x mode index, with kx = index * pi / Lx.",
    )
    parser.add_argument(
        "--positive-k-components",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Retain only transverse k-vectors with strictly positive ky and kz "
            "components. Disabled by default."
        ),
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
        help="Number of local matter or photon projectors reconstructed in memory at a time for HKPM IPR.",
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


def _group_site_weights(weights, group_size):
    if not isinstance(group_size, int):
        raise TypeError("group_size must be an integer")
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if weights.shape[-1] % group_size != 0:
        raise ValueError("number of local indices must be divisible by group_size")
    if group_size == 1:
        return weights
    grouped_shape = (*weights.shape[:-1], weights.shape[-1] // group_size, group_size)
    return np.sum(weights.reshape(grouped_shape), axis=-1)


def _symplectic_pdos_sums(args, omega, site_weights):
    num_moments = _ipr_moment_count(args)
    grid_size = args.grid_size
    real_dtype = RUN.resolve_precision(
        getattr(args, "precision", "double")
    ).real_dtype
    rho_sum = np.zeros(grid_size, dtype=real_dtype)
    rho_sum_square = np.zeros(grid_size, dtype=real_dtype)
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
            energy = np.asarray(pdos["E"], dtype=real_dtype)
        rho_site = np.asarray(np.real(pdos["rho_A"]), dtype=real_dtype)
        rho_sum += rho_site
        rho_sum_square += rho_site**2

    return {
        "E": energy,
        "E_cm": CONST.to_cm(energy),
        "rho_sum": rho_sum,
        "rho2_sum": rho_sum_square,
    }


def _unavailable_rho_channel(name):
    return {
        "name": name,
        "available": False,
        "num_indices": 0,
        "num_groups": 0,
    }


def _add_empty_rho_arrays(channel, energy):
    channel.update({
        "E": energy,
        "E_cm": CONST.to_cm(energy),
        "rho_sum": np.zeros_like(energy),
        "rho2_sum": np.zeros_like(energy),
    })


def _symplectic_rho_channel(args, name, omega, site_weights):
    if site_weights.shape[1] == 0:
        return _unavailable_rho_channel(name)

    total_weight = np.sum(site_weights, axis=1)
    weight_square_sum = np.sum(site_weights**2, axis=1)
    participation_ratio = np.divide(
        total_weight**2,
        weight_square_sum,
        out=np.zeros_like(total_weight, dtype=np.float64),
        where=weight_square_sum > 0.0,
    )
    pdos_sums = _symplectic_pdos_sums(args, omega, site_weights)
    return {
        "name": name,
        "available": True,
        "num_indices": site_weights.shape[1],
        "num_groups": site_weights.shape[1],
        "weight": total_weight,
        "weight_square_sum": weight_square_sum,
        "participation_ratio": participation_ratio,
        **pdos_sums,
    }


def _as_numpy_array(values):
    try:
        import cupy as cp
    except ImportError:
        cp = None

    if cp is not None and isinstance(values, cp.ndarray):
        return cp.asnumpy(values)
    return np.asarray(values)


def _as_real_array(values, name, dtype=None):
    values = _as_numpy_array(values)
    values = np.real_if_close(values)
    if np.iscomplexobj(values):
        if not np.allclose(values.imag, 0.0):
            raise ValueError(f"{name} has a non-negligible imaginary component")
        values = values.real
    return np.asarray(values, dtype=dtype)


def _as_numpy_ipr_result(ipr_result):
    if isinstance(ipr_result, dict):
        return {
            key: _as_numpy_ipr_result(value)
            for key, value in ipr_result.items()
        }
    if isinstance(ipr_result, list):
        return [_as_numpy_ipr_result(value) for value in ipr_result]
    if hasattr(ipr_result, "shape"):
        return _as_numpy_array(ipr_result)
    return ipr_result


def _solve_symplectic_ipr(args, matter, field, coupling_strength):
    start = time.time()
    result = RUN._solve_with_symplectic(
        matter,
        field,
        coupling_strength,
        full_mode_content=True,
        dtype=RUN.resolve_precision(
            getattr(args, "precision", "double")
        ).complex_dtype,
    )

    mode_content = result["mode_content"]
    matter_content_by_site = np.real(mode_content[:, :len(matter)])
    grouped_matter_content = _group_site_weights(
        matter_content_by_site,
        MOLECULE_IPR_GROUP_SIZE,
    )
    oscillator_species = np.repeat(matter.molecule_species, 3)
    species_contents = {
        species_name: _group_site_weights(
            matter_content_by_site[:, oscillator_species == species_index],
            MOLECULE_IPR_GROUP_SIZE,
        )
        for species_index, species_name in enumerate(matter.species)
    }
    photon_content = np.real(mode_content[:, len(matter):])
    if photon_content.shape[1] % PHOTON_IPR_GROUP_SIZE != 0:
        raise ValueError("photon coordinate count must contain paired TE/TM modes")
    num_wavevectors = photon_content.shape[1] // PHOTON_IPR_GROUP_SIZE
    photon_content_by_site = photon_content[:, :num_wavevectors]
    photon_content_by_site = photon_content_by_site + photon_content[:, num_wavevectors:]
    rho_by_projector = {
        "matter": _symplectic_rho_channel(
            args,
            "matter",
            result["omega"],
            grouped_matter_content,
        ),
        **{
            species_name: _symplectic_rho_channel(
                args,
                species_name,
                result["omega"],
                species_content,
            )
            for species_name, species_content in species_contents.items()
        },
        "photon": _symplectic_rho_channel(
            args,
            "photon",
            result["omega"],
            photon_content_by_site,
        ),
    }
    for channel in rho_by_projector.values():
        if not channel["available"]:
            _add_empty_rho_arrays(channel, rho_by_projector["matter"]["E"])
    matter_channel = rho_by_projector["matter"]
    photon_channel = rho_by_projector["photon"]
    matter_weight = matter_channel["weight"]
    photon_weight = photon_channel["weight"]
    matter_weight_square_sum = matter_channel["weight_square_sum"]
    photon_weight_square_sum = photon_channel["weight_square_sum"]
    matter_participation_ratio = matter_channel["participation_ratio"]
    photon_participation_ratio = photon_channel["participation_ratio"]

    return {
        "rho_by_projector": rho_by_projector,
        "omega": result["omega"],
        "omega_cm": CONST.to_cm(result["omega"]),
        "matter_weight": matter_weight,
        "vibrational_weight": matter_weight,
        "photon_weight": photon_weight,
        "matter_weight_square_sum": matter_weight_square_sum,
        "vibrational_weight_square_sum": matter_weight_square_sum,
        "photon_weight_square_sum": photon_weight_square_sum,
        "matter_participation_ratio": matter_participation_ratio,
        "vibrational_participation_ratio": matter_participation_ratio,
        "photon_participation_ratio": photon_participation_ratio,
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
            "rho_reconstruction": time.time() - start,
        },
        "metadata": {
            "system": "wco6",
            "method": args.method,
            "backend": args.backend,
            "precision": getattr(args, "precision", "double"),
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
            "molecule_ipr_group_size": MOLECULE_IPR_GROUP_SIZE,
            "photon_ipr_group_size": PHOTON_IPR_GROUP_SIZE,
            "num_ipr_groups": grouped_matter_content.shape[1],
            "grid_size": args.grid_size,
            "max_moment": args.max_moment,
            "effective_moments": _ipr_moment_count(args),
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
        dtype=H_operator.dtype,
    )
    return projector, "matter", {"num_indices": len(matter_indices_for_slicing)}


def _ipr_projectors(args, matter, H_operator):
    matter_projector, matter_name, _ = _matter_projector(args, H_operator)
    species_projectors, species_names = RUN._species_projectors(
        matter,
        H_operator,
        backend=args.backend,
    )
    photon_indices = _as_numpy_array(H_operator.photon_half_indices)
    if len(photon_indices) % PHOTON_IPR_GROUP_SIZE != 0:
        raise ValueError("photon index count must contain paired TE/TM modes")
    num_wavevectors = len(photon_indices) // PHOTON_IPR_GROUP_SIZE
    photon_indices = np.column_stack(
        [photon_indices[:num_wavevectors], photon_indices[num_wavevectors:]]
    ).reshape(-1)
    photon_projector = IndicesProjector(
        dim=H_operator.shape[0],
        indices=photon_indices,
        backend=args.backend,
        dtype=H_operator.dtype,
    )
    return {
        matter_name: (matter_projector, MOLECULE_IPR_GROUP_SIZE),
        **{
            name: (projector, MOLECULE_IPR_GROUP_SIZE)
            for name, projector in zip(species_names, species_projectors)
        },
        "photon": (photon_projector, PHOTON_IPR_GROUP_SIZE),
    }


def _ipr_moment_count(args):
    return args.max_moment if args.max_moment is not None else args.kpm_moments


def _solve_hkpm_ipr(args, matter, field, field_gpu, coupling_strength):
    H_operator = RUN._construct_hessian_operator(
        args,
        matter=matter,
        field=field,
        field_gpu=field_gpu,
        coupling_strength=coupling_strength,
    )
    projectors = _ipr_projectors(args, matter, H_operator)
    projector, _ = projectors["matter"]
    projector_names = "matter"
    precision = RUN.resolve_precision(getattr(args, "precision", "double"))
    J = RUN.symplecticJ(
        N=H_operator.shape[0], dtype=precision.complex_dtype, backend=args.backend
    )

    hkpm_params = {
        "lanczos_deg": 80,
        "lanczos_tol": 1e-5 if precision.name == "single" else 1e-8,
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
        dtype=precision.complex_dtype,
        lanczos_dtype=precision.real_dtype,
        **hkpm_params,
    )

    start = time.time()
    projector_names = list(projectors)
    ipr_result = lanczos_hkpm.compute_ipr(
        M=_ipr_moment_count(args),
        nvecs=args.nvecs,
        projector=[projectors[name][0] for name in projector_names],
        projector_names=projector_names,
        seed=args.seed,
        batch_size=args.batch_size,
        grid_size=args.grid_size,
        group_size=[projectors[name][1] for name in projector_names],
        calculate_ipr=False,
    )
    ipr_result = _as_numpy_ipr_result(ipr_result)
    real_dtype = precision.real_dtype
    energy = _as_real_array(ipr_result["E"], "energy grid", dtype=real_dtype)
    rho_by_projector = {}
    for name in projector_names:
        channel_result = ipr_result["channels"][name]
        channel_metadata = channel_result["metadata"]
        if not channel_metadata["available"]:
            channel = _unavailable_rho_channel(name)
            channel["group_size"] = channel_metadata["group_size"]
            _add_empty_rho_arrays(channel, energy)
            rho_by_projector[name] = channel
            continue
        rho_sum = _as_real_array(
            channel_result["rho_sum"], f"{name} rho_sum", dtype=real_dtype
        )
        rho_square_sum = _as_real_array(
            channel_result["rho2_sum"],
            f"{name} rho2_sum",
            dtype=real_dtype,
        )
        rho_by_projector[name] = {
            "name": name,
            "available": True,
            "num_indices": channel_metadata["num_indices"],
            "num_groups": channel_metadata["num_groups"],
            "group_size": channel_metadata["group_size"],
            "E": energy,
            "E_cm": CONST.to_cm(energy),
            "rho_sum": rho_sum,
            "rho2_sum": rho_square_sum,
        }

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
        "rho_reconstruction": {
            "channels": {
                name: {
                    "available": channel["available"],
                    "num_indices": channel["num_indices"],
                    "num_groups": channel["num_groups"],
                    "group_size": channel.get("group_size"),
                }
                for name, channel in rho_by_projector.items()
            },
            "grid_size": args.grid_size,
            "batch_size": args.batch_size,
            "molecule_group_size": MOLECULE_IPR_GROUP_SIZE,
            "photon_group_size": PHOTON_IPR_GROUP_SIZE,
            "max_moment": args.max_moment,
            "effective_moments": _ipr_moment_count(args),
            "probe_sets": ipr_result.get("metadata", {}).get("probe_sets"),
            "num_unique_groups": ipr_result.get("metadata", {}).get(
                "num_unique_groups"
            ),
        },
    }
    return {
        "rho_by_projector": rho_by_projector,
        "runtime": {
            **ipr_result["runtime"],
            "rho_total": time.time() - start,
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
    coupling_strength = RUN._resolve_coupling_strength(
        matter,
        args.coupling_strength_cm,
    )

    if args.method == "symplectic":
        result = _solve_symplectic_ipr(args, matter, field, coupling_strength)
    else:
        result = _solve_hkpm_ipr(
            args,
            matter,
            field,
            field_gpu,
            coupling_strength,
        )

    result = RUN._record_peak_rss(result)
    result_dict = _result_dictionary(args, result)
    output_path = _write_result(args, result_dict)
    print(f"Wrote {args.method} IPR result to {output_path}")
