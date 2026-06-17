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
from core.projector import UnityProjector
from core.symplectic import symplecticJ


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
        description="Run bare electromagnetic-field DOS through HKPM."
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
        default="lanczos",
        choices=["lanczos", "lanczos-dense", "lanczos-fft"],
        help="HKPM method label. Bare-field runs use the same diagonal field Hessian for all choices.",
    )

    parser.add_argument(
        "--backend",
        choices=["numpy", "cupy"],
        default="numpy",
        help="Execution backend for Lanczos HKPM recurrence.",
    )

    parser.add_argument(
        "--N", "-N", type=int, required=True,
        help="Polariton-compatible phonon count used only to build the matching field grid.",
    )

    parser.add_argument(
        "--N-bundle", "-Nb", type=int, default=1,
        help="Polariton-compatible bundle count used only to build the matching field grid.",
    )

    parser.add_argument(
        "--seed", "-s", type=int, required=True,
    )

    parser.add_argument(
        "--phonon-type", "-t", type=str, default="ordered",
        choices=["dyson", "ordered"],
        help="Accepted for CLI compatibility; not used by the bare-field calculation.",
    )

    parser.add_argument(
        "--phonon-freq", "-fm", type=float, default=500,
        help="Reference frequency used by run.py field construction when --field-freq is omitted.",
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
        help="Accepted for CLI compatibility; not used by the bare-field calculation.",
    )

    parser.add_argument(
        "--masses", type=float, default=1,
        help="Accepted for CLI compatibility; not used by the bare-field calculation.",
    )

    parser.add_argument(
        "--padding", type=float, default=100,
        help="Accepted for CLI compatibility; not used by the bare-field calculation.",
    )

    parser.add_argument(
        "--kpm-moments", type=int, default=3000,
    )

    parser.add_argument(
        "--nvecs", type=int, default=16,
    )

    parser.add_argument(
        "--grid-size", type=int, default=5000,
        help="Frequency grid size for reconstructing the DOS from HKPM moments.",
    )

    parser.add_argument(
        "--max-moment", type=int, default=None,
        help="Maximum number of moments to use for DOS reconstruction.",
    )

    return parser.parse_args()


def _result_keys(args):
    base_frequency = args.phonon_freq if args.field_freq is None else args.field_freq
    field_key = (
        args.optic_type,
        base_frequency,
        args.max_field_freq,
    )
    system_key = (args.N, args.N_bundle)
    return field_key, system_key, args.seed


def _result_dictionary(args, result):
    field_key, system_key, seed_key = _result_keys(args)
    return {
        field_key: {
            system_key: {seed_key: result}
        }
    }


def _output_path(args):
    backend_suffix = "-gpu" if args.backend == "cupy" else ""
    output_name = f"{args.optic_type}-field-{args.method}{backend_suffix}.pkl"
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

    field_key, system_key, seed_key = _result_keys(args)
    exists = (
        field_key in existing_result
        and system_key in existing_result[field_key]
        and seed_key in existing_result[field_key][system_key]
    )

    return exists, output_path


def _construct_field(args):
    field_params = RUN._process_field_parameters(args)
    return RUN._construct_field(
        field_params,
        optic_type=args.optic_type,
        backend=args.backend,
    )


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


def _exact_field_frequencies(field):
    frequencies = np.tile(np.asarray(field.omega), 2)
    return _as_real_array(frequencies, "field frequencies")


def _solve_with_hkpm(args, field):
    H_operator = field.get_hessian(
        form="operator",
        dtype=np.complex128,
        backend=args.backend,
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
        projector_names="photon",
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
        "projector_type": type(projector).__name__,
        "field_N_photon": getattr(field, "N_photon", None),
        "field_k_vectors_shape": _shape_of(getattr(field, "k_vectors", None)),
        "field_k_shape": _shape_of(getattr(field, "k", None)),
        "field_omega_shape": _shape_of(getattr(field, "omega", None)),
        "kpm_moments": args.kpm_moments,
        "nvecs": args.nvecs,
        "seed": args.seed,
    }

    kpm_result = _as_numpy_hkpm_result(kpm_result)

    dos = construct_approximator(
        kpm_result,
        max_moment=args.max_moment,
        grid_size=args.grid_size,
    )
    exact_frequency = _exact_field_frequencies(field)

    return {
        "kpm_result": kpm_result,
        "E": _as_real_array(dos["E"], "energy grid"),
        "E_cm": CONST.to_cm(_as_real_array(dos["E"], "energy grid")),
        "rho_A": _as_real_array(dos["rho_A"], "rho_A"),
        "rho_ph": _as_real_array(dos["rho_ph"], "rho_ph"),
        "rho_ph_per_cm": _as_real_array(
            CONST.convert_wavenumber(dos["rho_ph"]),
            "rho_ph per cm",
        ),
        "exact_frequency": exact_frequency,
        "exact_frequency_cm": CONST.to_cm(exact_frequency),
        "runtime": kpm_result.runtime,
        "metadata": {
            **kpm_result.metadata,
            "grid_size": args.grid_size,
            "max_moment": args.max_moment,
        },
    }


if __name__ == "__main__":
    args = parse_args()

    exists, output_path = _result_exists(args)
    if exists and not args.force:
        print(f"Skip existing {args.method} bare-field result in {output_path}")
        sys.exit(0)
    if exists and args.force:
        print(f"Force rewriting existing {args.method} bare-field result in {output_path}")

    field = _construct_field(args)
    result = _solve_with_hkpm(args, field)

    result_dict = _result_dictionary(args, result)
    output_path = _write_result(args, result_dict)
    print(f"Wrote {args.method} bare-field result to {output_path}")
