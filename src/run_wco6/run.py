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

from core.cavity import FabryPerotCavity
from core.hessian import HessianDenseCoupling, HessianNUFFTCoupling
from core.hkpm import LanczosHKPM
from core.molecules import EnsembleYzWCO6
from core.projector import OperatorProjector
from core.symplectic import full_williamson, get_mode_content, get_photon_content, symplecticJ


"""
Script for running W(CO)6 / W(13CO)6 cavity projected density-of-states
calculations.  By default, output pickles are written to
``<repo parent>/datadump`` with names like ``wco6-lanczos-fft.pkl``.
Passing ``--output`` can select either a directory or a full pickle path.
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Run W(CO)6 cavity DOS calculations.")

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
        help="Calculation method.",
    )
    parser.add_argument(
        "--backend",
        choices=["numpy", "cupy"],
        default="numpy",
        help="Execution backend for Lanczos HKPM recurrence. GPU support is only for lanczos-fft.",
    )

    parser.add_argument(
        "--composition", "-c",
        nargs=2,
        type=int,
        required=True,
        metavar=("N_WCO6", "N_W13CO6"),
        help="Number of W(CO)6 and W(13CO)6 molecules.",
    )
    parser.add_argument("--seed", "-s", type=int, required=True)
    parser.add_argument(
        "--dipole-moment",
        type=float,
        default=1.0,
        help="Transition dipole magnitude passed to EnsembleYzWCO6.",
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

    parser.add_argument("--kpm-moments", type=int, default=3000)
    parser.add_argument("--nvecs", type=int, default=16)

    return parser.parse_args()


def _composition_tuple(args):
    composition = tuple(int(value) for value in args.composition)
    if len(composition) != 2 or min(composition) < 0 or sum(composition) < 1:
        raise ValueError("--composition must contain two non-negative counts with nonzero total")
    return composition


def _matter_oscillator_count(args):
    return 3 * sum(_composition_tuple(args))


def _n_kyz(args):
    if args.n_kyz is not None:
        if args.n_kyz < 1:
            raise ValueError("--n-kyz must be positive")
        return args.n_kyz
    return max(1, _matter_oscillator_count(args) // 2)


def _kyz_indices(args):
    n_kyz = _n_kyz(args)
    if args.field_dim == 1:
        if args.field_axis == "z":
            return [(args.ky_index, j) for j in range(n_kyz)]
        if args.field_axis == "y":
            return [(i, args.kz_index) for i in range(n_kyz)]
        raise ValueError("--field-axis must be either 'z' or 'y'")

    n_ky = int(np.ceil(np.sqrt(n_kyz)))
    n_kz = int(np.ceil(n_kyz / n_ky))
    return [(i, j) for i in range(n_ky) for j in range(n_kz)][:n_kyz]


def _result_keys(args):
    setup_key = (
        "wco6",
        _composition_tuple(args),
        args.field_freq,
        args.max_field_freq,
        args.coupling_strength_cm,
        args.dipole_moment,
    )
    run_key = (
        _n_kyz(args),
        args.field_dim,
        args.field_axis,
        args.kx_index,
        args.ky_index,
        args.kz_index,
    )
    return setup_key, run_key, args.seed


def _result_dictionary(args, result):
    setup_key, run_key, seed_key = _result_keys(args)
    return {
        setup_key: {
            run_key: {seed_key: result}
        }
    }


def _update_existing_result(exist_result, result_dict):
    for setup_key, setup_result in result_dict.items():
        exist_setup = exist_result.setdefault(setup_key, {})
        for run_key, run_result in setup_result.items():
            exist_run = exist_setup.setdefault(run_key, {})
            exist_run.update(run_result)
    return exist_result


def _output_path(args):
    backend_suffix = "-gpu" if args.backend == "cupy" else ""
    output_name = f"wco6-{args.method}{backend_suffix}.pkl"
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

    setup_key, run_key, seed_key = _result_keys(args)
    exists = (
        setup_key in existing_result
        and run_key in existing_result[setup_key]
        and seed_key in existing_result[setup_key][run_key]
    )
    return exists, output_path


def _process_field_parameters(args):
    if args.kx_index < 1:
        raise ValueError("--kx-index must be positive")

    nx = np.array([args.kx_index], dtype=np.float64)

    nyz = np.array(
        [[i,j] for i, j in _kyz_indices(args)],
        dtype=np.float64,
    )

    Lx = CONST.calculate_cavity_length(args.field_freq)

    max_ny = np.max(nyz[:,0])
    max_nz = np.max(nyz[:,1])
    max_nyz = np.sqrt(max_ny**2 + max_nz**2)
    if np.isclose(max_nyz, 0.0):
        raise ValueError(
            "Cannot infer Lyz when all generated ky/kz indices are zero. "
            "Increase --n-kyz or choose a nonzero --ky-index/--kz-index."
        )

    Lyz = CONST.calculate_cavity_Lx(
        args.max_field_freq,
        args.field_freq,
        max_nyz,
    )

    kx = nx * np.pi / Lx

    kyz = nyz * 2 * np.pi / Lyz

    return {
        "Lx": Lx,
        "Ly": Lyz,
        "Lz": Lyz,
        "kx": kx,
        "kyz": kyz,
        "ignore_V": args.ignore_V,
    }


def _process_molecule_parameters(args, Lx, Ly, Lz):
    return {
        "dimensions": np.array([Lx, Ly, Lz], dtype=np.float64),
        "compositions": np.array(_composition_tuple(args), dtype=int),
        "x_coordinate": args.x_coordinate,
        "dipole_moment": args.dipole_moment,
        "random_seed": args.seed,
    }


def _construct_matter(molecule_parameters):
    return EnsembleYzWCO6(**molecule_parameters)


def _construct_field(field_parameters, backend="numpy"):
    field_parameters = dict(field_parameters)
    field_parameters["backend"] = backend
    return FabryPerotCavity(**field_parameters)


def _construct_system(args):
    field_params = _process_field_parameters(args)
    molecule_params = _process_molecule_parameters(
        args,
        Lx=field_params["Lx"],
        Ly=field_params["Ly"],
        Lz=field_params["Lz"],
    )

    field = _construct_field(field_params, backend="numpy")
    field_gpu = None
    if args.backend == "cupy":
        field_gpu = _construct_field(field_params, backend="cupy")
    matter = _construct_matter(molecule_params)
    g = _coupling_strength(args, matter)
    return matter, field, field_gpu, g


def _construct_hessian(method, matter, field, g, backend="numpy"):
    if method == "lanczos-dense":
        if backend != "numpy":
            raise ValueError("lanczos-dense is CPU-only; use --backend numpy")
        return HessianDenseCoupling(phonon=matter, field=field, coupling_strength=g)
    if method == "lanczos-fft":
        return HessianNUFFTCoupling(
            phonon=matter,
            field=field,
            coupling_strength=g,
            backend=backend,
        )
    raise ValueError(f"Unsupported HKPM method: {method}")


def _coupling_strength(args, matter):
    return CONST.calculate_rabi_splitting(
        CONST.convert_wavenumber(args.coupling_strength_cm),
        N=len(matter),
        masses=matter.masses,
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


def _hkpm_metadata(args, matter, field, H_operator, projector, J):
    if isinstance(projector, list):
        projector_types = [type(Pi).__name__ for Pi in projector]
    else:
        projector_types = type(projector).__name__

    return {
        "system": "wco6",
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
        "max_field_freq": args.max_field_freq,
        "n_kyz": _n_kyz(args),
        "field_dim": args.field_dim,
        "field_axis": args.field_axis,
        "kx_index": args.kx_index,
        "ky_index": args.ky_index,
        "kz_index": args.kz_index,
        "composition": _composition_tuple(args),
        "matter_N": len(matter),
        "matter_R_shape": _shape_of(getattr(matter, "R", None)),
        "dipole_moment": args.dipole_moment,
        "kpm_moments": args.kpm_moments,
        "nvecs": args.nvecs,
        "seed": args.seed,
        "coupling_strength_cm": args.coupling_strength_cm,
    }


def _construct_hessian_operator(args, matter, field, g, field_gpu=None):
    if args.backend == "cupy" and args.method != "lanczos-fft":
        raise ValueError("--backend cupy is only supported for --method lanczos-fft")

    if args.backend == "cupy":
        if field_gpu is None:
            raise ValueError("field_gpu is required for --backend cupy")
        return _construct_hessian(
            args.method,
            matter,
            field_gpu,
            g,
            backend="cupy",
        )

    return _construct_hessian(args.method, matter, field, g, backend="numpy")


def _solve_with_hkpm(args, field, matter, H_operator, projector, projector_names, field_gpu=None):
    J = symplecticJ(N=H_operator.shape[0], dtype=np.complex128, backend=args.backend)

    hkpm_params = {
        "lanczos_deg": 80,
        "lanczos_tol": 1e-8,
        "power_iteration_param": {"max_iter": 200, "tol": 1e-5},
    }
    lanczos_hkpm = LanczosHKPM(
        hessian=H_operator,
        symplecticJ=J,
        projector=projector,
        projector_names=projector_names,
        backend=args.backend,
        skip_pd_check=True,
        **hkpm_params,
    )

    kpm_result = lanczos_hkpm.compute_moment(
        M=args.kpm_moments,
        nvecs=args.nvecs,
        seed=args.seed,
    )
    kpm_result.metadata = _hkpm_metadata(
        args=args,
        matter=matter,
        field=field_gpu if args.backend == "cupy" else field,
        H_operator=H_operator,
        projector=projector,
        J=J,
    )
    return _as_numpy_hkpm_result(kpm_result)


def _solve_with_symplectic(matter, field, g, full_mode_content=False):
    H_operator = HessianDenseCoupling(phonon=matter, field=field, coupling_strength=g)
    H_dense = np.real_if_close(H_operator @ np.eye(H_operator.shape[0]))
    H_dense = np.asarray(H_dense, dtype=np.float64)

    start = time.time()
    D, S = full_williamson(H_dense)
    runtime = {"diag": time.time() - start}

    N_modes = H_operator.shape[0] // 2
    omega = np.real(np.diag(D)[:N_modes])
    q_photon_slice = slice(
        H_operator.N_phonon,
        H_operator.N_phonon + H_operator.N_photon,
    )
    if full_mode_content:
        return {
            "omega": omega,
            "mode_content": np.real(get_mode_content(H_dense, S)),
            "runtime": runtime,
        }

    return {
        "omega": omega,
        "photon_weight": np.real(get_photon_content(H_dense, S, qf_slice=q_photon_slice)),
        "runtime": runtime,
    }


if __name__ == "__main__":
    args = parse_args()

    if args.backend == "cupy" and args.method != "lanczos-fft":
        raise ValueError("--backend cupy is only supported for --method lanczos-fft")

    exists, output_path = _result_exists(args)
    if exists and not args.force:
        print(f"Skip existing {args.method} result in {output_path}")
        sys.exit(0)
    if exists and args.force:
        print(f"Force rewriting existing {args.method} result in {output_path}")

    matter, field, field_gpu, g = _construct_system(args)

    if args.method == "symplectic":
        result = _solve_with_symplectic(matter, field, g)
    else:
        H_operator = _construct_hessian_operator(
            args,
            matter=matter,
            field=field,
            g=g,
            field_gpu=field_gpu,
        )
        projector = [
            OperatorProjector(operator=H_operator, projection="photon", backend=args.backend),
            OperatorProjector(operator=H_operator, projection="matter", backend=args.backend),
        ]
        result = _solve_with_hkpm(
            args=args,
            field=field,
            matter=matter,
            H_operator=H_operator,
            projector=projector,
            projector_names=["photon", "matter"],
            field_gpu=field_gpu,
        )

    result_dict = _result_dictionary(args, result)
    output_path = _write_result(args, result_dict)
    print(f"Wrote {args.method} result to {output_path}")
