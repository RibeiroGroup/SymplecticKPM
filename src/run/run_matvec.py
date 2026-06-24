import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_PATH = Path(__file__).resolve().with_name("run.py")
sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")


def _load_run_helpers():
    spec = importlib.util.spec_from_file_location("polariton_run_helpers", RUN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = _load_run_helpers()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Time bare Hessian operator applications H @ X."
    )

    parser.add_argument(
        "--optic-type",
        "-o",
        required=True,
        choices=["waveguide", "cavity"],
    )
    parser.add_argument(
        "--method",
        "-m",
        required=True,
        choices=["lanczos-dense", "lanczos-fft"],
        help="Which Hessian coupling implementation to benchmark.",
    )
    parser.add_argument(
        "--backend",
        choices=["numpy", "cupy"],
        default="numpy",
        help="Execution backend. CuPy is supported only for lanczos-fft.",
    )
    parser.add_argument(
        "--N",
        "-N",
        type=int,
        default=None,
        help="Number of phonon atoms; field mode count follows run.py.",
    )
    parser.add_argument(
        "--N-start",
        type=int,
        default=None,
        help="First N in an inclusive sweep.",
    )
    parser.add_argument(
        "--N-end",
        type=int,
        default=None,
        help="Last N in an inclusive sweep.",
    )
    parser.add_argument(
        "--N-step",
        type=int,
        default=None,
        help="Step size for an inclusive N sweep.",
    )
    parser.add_argument(
        "--N-bundle",
        "-Nb",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--phonon-type",
        "-t",
        required=True,
        choices=["dyson", "ordered"],
    )
    parser.add_argument(
        "--phonon-freq",
        "-fm",
        type=float,
        default=500,
    )
    parser.add_argument(
        "--field-freq",
        "-ff",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--max-field-freq",
        type=float,
        default=5000,
    )
    parser.add_argument(
        "--dyson-parameters",
        nargs=2,
        type=float,
        metavar=("alpha", "theta_cm"),
        default=None,
    )
    parser.add_argument(
        "--coupling-strength-cm",
        "-g",
        type=float,
        required=True,
    )
    parser.add_argument(
        "--masses",
        type=float,
        default=1,
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=100,
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=1,
        help="Seed for the random benchmark input.",
    )
    parser.add_argument(
        "--nvecs",
        type=int,
        default=1,
        help="Number of columns in X. Use HKPM nvecs to time batched matmat.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Untimed H @ X calls before measuring.",
    )
    parser.add_argument(
        "--repeat",
        "-r",
        type=int,
        default=10,
        help="Number of timed H @ X calls.",
    )
    parser.add_argument(
        "--probe-dtype",
        choices=["float64", "complex64", "complex128"],
        default="complex64",
        help="Input X dtype. HKPM Chebyshev vectors are complex.",
    )
    parser.add_argument(
        "--output",
        "-O",
        type=str,
        default="",
        help="Optional JSON path for benchmark results.",
    )

    args = parser.parse_args()

    if args.backend == "cupy" and args.method != "lanczos-fft":
        raise ValueError("--backend cupy is only supported for --method lanczos-fft")
    if args.method == "lanczos-dense" and args.backend != "numpy":
        raise ValueError("lanczos-dense is CPU-only; use --backend numpy")
    range_args = [args.N_start, args.N_end, args.N_step]
    has_range = any(value is not None for value in range_args)
    if args.N is None and not has_range:
        raise ValueError("Provide either --N or --N-start/--N-end/--N-step")
    if args.N is not None and has_range:
        raise ValueError("Use either --N or --N-start/--N-end/--N-step, not both")
    if has_range and any(value is None for value in range_args):
        raise ValueError("--N-start, --N-end, and --N-step must be provided together")
    if args.N is not None and args.N <= 0:
        raise ValueError("--N must be positive")
    if has_range:
        if args.N_start <= 0 or args.N_end <= 0:
            raise ValueError("--N-start and --N-end must be positive")
        if args.N_step <= 0:
            raise ValueError("--N-step must be positive")
        if args.N_start > args.N_end:
            raise ValueError("--N-start must be less than or equal to --N-end")
    if args.nvecs <= 0:
        raise ValueError("--nvecs must be positive")
    if args.warmup < 0:
        raise ValueError("--warmup must be non-negative")
    if args.repeat <= 0:
        raise ValueError("--repeat must be positive")

    return args


def _n_values(args):
    if args.N is not None:
        return [args.N]
    return list(range(args.N_start, args.N_end + 1, args.N_step))


def _args_for_n(args, n_value):
    values = vars(args).copy()
    values["N"] = n_value
    return argparse.Namespace(**values)


def _array_module(backend):
    if backend == "numpy":
        return np
    import cupy as cp
    return cp


def _synchronize(backend):
    if backend == "cupy":
        import cupy as cp

        cp.cuda.Stream.null.synchronize()


def _random_probe(shape, nvecs, dtype_name, backend, seed):
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype_name)

    if np.issubdtype(dtype, np.complexfloating):
        real = rng.standard_normal((shape, nvecs))
        imag = rng.standard_normal((shape, nvecs))
        probe = real + 1j * imag
    else:
        probe = rng.standard_normal((shape, nvecs))

    probe = probe.astype(dtype, copy=False)

    if backend == "cupy":
        import cupy as cp

        return cp.asarray(probe)
    return probe


def _build_operator(args):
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
    coupling_strength = RUN._coupling_strength(args, phonon)
    operator = RUN._construct_hessian_operator(
        args,
        phonon=phonon,
        field=field,
        g=coupling_strength,
        field_gpu=field_gpu,
    )

    return operator, field_gpu if args.backend == "cupy" else field, phonon


def _metadata(args, operator, field, phonon):
    return {
        "backend": args.backend,
        "method": args.method,
        "optic_type": args.optic_type,
        "N": args.N,
        "N_bundle": args.N_bundle,
        "operator_type": type(operator).__name__,
        "operator_shape": tuple(int(dim) for dim in operator.shape),
        "field_N_photon": getattr(field, "N_photon", None),
        "field_k_shape": tuple(getattr(field, "k", np.array([])).shape),
        "phonon_R_shape": tuple(getattr(phonon, "R", np.array([])).shape),
        "nvecs": args.nvecs,
        "probe_dtype": args.probe_dtype,
        "warmup": args.warmup,
        "repeat": args.repeat,
    }


def run_benchmark(args):
    operator, field, phonon = _build_operator(args)
    probe = _random_probe(
        shape=operator.shape[1],
        nvecs=args.nvecs,
        dtype_name=args.probe_dtype,
        backend=args.backend,
        seed=args.seed,
    )

    for _ in range(args.warmup):
        _ = operator @ probe
    _synchronize(args.backend)

    times = []
    for _ in range(args.repeat):
        _synchronize(args.backend)
        start = time.perf_counter()
        result = operator @ probe
        _synchronize(args.backend)
        times.append(time.perf_counter() - start)

    xp = _array_module(args.backend)
    result_norm = float(xp.linalg.norm(result).get()) if args.backend == "cupy" else float(np.linalg.norm(result))

    timing = {
        "times": times,
        "mean": float(np.mean(times)),
        "std": float(np.std(times)),
        "min": float(np.min(times)),
        "max": float(np.max(times)),
        "result_norm": result_norm,
    }

    return {
        "metadata": _metadata(args, operator, field, phonon),
        "timing": timing,
    }


def run_sweep(args):
    n_values = _n_values(args)
    results = []

    for n_value in n_values:
        print(f"Timing N={n_value}", file=sys.stderr)
        results.append(run_benchmark(_args_for_n(args, n_value)))

    return {
        "sweep": {
            "N_values": n_values,
            "N_start": args.N_start,
            "N_end": args.N_end,
            "N_step": args.N_step,
            "backend": args.backend,
            "method": args.method,
            "optic_type": args.optic_type,
            "phonon_type": args.phonon_type,
            "nvecs": args.nvecs,
            "warmup": args.warmup,
            "repeat": args.repeat,
            "probe_dtype": args.probe_dtype,
        },
        "results": results,
    }


def main():
    args = parse_args()
    n_values = _n_values(args)
    if len(n_values) == 1 and args.N is not None:
        result = run_benchmark(args)
    else:
        result = run_sweep(args)

    print(json.dumps(result, indent=2))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as handle:
            json.dump(result, handle, indent=2)
        print(f"Wrote benchmark result to {output_path}")


if __name__ == "__main__":
    main()
