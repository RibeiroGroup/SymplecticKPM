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
from core.hkpm import construct_approximator
from core.projector import IndicesProjector, OperatorProjector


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
    phonon_key, system_key, seed_key = RUN._result_keys(args)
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

    phonon_key, system_key, seed_key = _result_keys(args)
    exists = (
        phonon_key in existing_result
        and system_key in existing_result[phonon_key]
        and seed_key in existing_result[phonon_key][system_key]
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

    g = CONST.calculate_rabi_splitting(
        CONST.convert_wavenumber(200),
        N=args.N,
        masses=phonon.masses,
    )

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


def _as_real_array(values, name):
    values = np.real_if_close(values)
    if np.iscomplexobj(values):
        if not np.allclose(values.imag, 0.0):
            raise ValueError(f"{name} has a non-negligible imaginary component")
        values = values.real
    return np.asarray(values, dtype=np.float64)


def _solve_symplectic_ipr(args, phonon, field, g):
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
    ipr = _inverse_participation_ratio(phonon_content_by_site)
    ipr = np.where(phonon_weight < args.symplectic_threshold, 0.0, ipr)

    return {
        "omega": result["omega"],
        "omega_cm": CONST.to_cm(result["omega"]),
        "ipr": ipr,
        "phonon_weight": phonon_weight,
        "runtime": {
            **result["runtime"],
            "ipr": time.time() - start,
        },
        "metadata": {
            "method": args.method,
            "backend": args.backend,
            "width": args.width,
            "symplectic_threshold": args.symplectic_threshold,
            "phonon_N": len(phonon),
            "phonon_R_shape": RUN._shape_of(getattr(phonon, "R", None)),
        },
    }


def _site_projectors(args, H_operator):
    width = args.width
    if width <= 0:
        raise ValueError("--width must be positive")

    phonon_indices = H_operator.phonon_half_indices
    try:
        import cupy as cp
    except ImportError:
        cp = None
    if cp is not None and isinstance(phonon_indices, cp.ndarray):
        phonon_indices_for_slicing = cp.asnumpy(phonon_indices)
    else:
        phonon_indices_for_slicing = np.asarray(phonon_indices)

    if len(phonon_indices_for_slicing) % width != 0:
        raise ValueError(
            f"--width={width} must evenly divide the number of phonon sites "
            f"({len(phonon_indices_for_slicing)})"
        )

    num_grids = len(phonon_indices_for_slicing) // width
    projectors = []
    labels = []
    for grid_index in range(num_grids):
        start = grid_index * width
        stop = start + width
        projectors.append(
            IndicesProjector(
                dim=H_operator.shape[0],
                indices=phonon_indices_for_slicing[start:stop],
                backend=args.backend,
            )
        )
        labels.append(f"site {grid_index}")

    projectors.extend([
        OperatorProjector(operator=H_operator, projection="photon", backend=args.backend),
        OperatorProjector(operator=H_operator, projection="phonon", backend=args.backend),
    ])
    labels.extend(["photon", "phonon"])

    return projectors, labels, {
        "num_grids": num_grids,
        "width": width,
    }


def _solve_hkpm_ipr(args, phonon, field, field_gpu, g):
    H_operator = RUN._construct_hessian_operator(
        args,
        phonon=phonon,
        field=field,
        g=g,
        field_gpu=field_gpu,
    )
    projectors, projector_names, coarse_grain = _site_projectors(args, H_operator)

    J = RUN.symplecticJ(N=H_operator.shape[0], dtype=np.complex128, backend=args.backend)

    hkpm_params = {
        'lanczos_deg': 80,
        'lanczos_tol': 1e-8,
        'power_iteration_param': {'max_iter': 200, 'tol': 1e-5},
    }

    lanczos_hkpm = RUN.LanczosHKPM(
        hessian=H_operator,
        symplecticJ=J,
        projector=projectors,
        projector_names=projector_names,
        backend=args.backend,
        skip_pd_check=True,
        **hkpm_params
    )

    kpm_result = lanczos_hkpm.compute_ipr_moment(
        M=args.kpm_moments,
        nvecs=args.nvecs,
        seed=args.seed,
    )
    kpm_result.metadata = RUN._hkpm_metadata(
        args=args,
        phonon=phonon,
        field=field_gpu if args.backend == "cupy" else field,
        H_operator=H_operator,
        projector=projectors,
        J=J,
    )
    kpm_result = RUN._as_numpy_hkpm_result(kpm_result)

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
    photon_dos = construct_approximator(
        kpm_result,
        projector_selection="photon",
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
        "photon_dos": {
            "rho_ph": _as_real_array(
                CONST.convert_wavenumber(photon_dos["rho_ph"]),
                "photon DOS",
            ),
            "rho_A": _as_real_array(photon_dos["rho_A"], "photon rho_A"),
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
            "field_N_photon": getattr(field_gpu if args.backend == "cupy" else field, "N_photon", None),
        },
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
