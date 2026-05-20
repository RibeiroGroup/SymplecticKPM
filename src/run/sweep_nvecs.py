import argparse
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import run.solve_from_input as RUN

"""
Script for running scan of number of probes vector
"""

def parse_args():
    parser = argparse.ArgumentParser(
        description="Sweep KPM probe counts for a JSON solve_from_input configuration."
    )
    parser.add_argument("input", type=str, help="Path to a JSON input file.")
    parser.add_argument(
        "--start",
        type=int,
        default=100,
        help="Starting number of probe vectors.",
    )
    parser.add_argument(
        "--stop",
        type=int,
        default=1000,
        help="Final number of probe vectors.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=50,
        help="Step size for the probe-count sweep.",
    )
    parser.add_argument(
        "--nvecs-list",
        type=int,
        nargs="+",
        default=None,
        help="Explicit list of probe counts to run. Overrides --start/--stop/--step.",
    )
    parser.add_argument(
        "--reference-nvecs",
        type=int,
        default=None,
        help="Reference probe count used for convergence metrics. Defaults to --stop.",
    )
    parser.add_argument(
        "--probe-type",
        type=str,
        default=None,
        choices=["hutchinson", "orthogonal", "hadamard", "complex", 'complex_discrete', 'mub'],
        help="Probe ensemble to use. Defaults to tasks.kpm.probe_type from the input, or 'hutchinson'.",
    )
    parser.add_argument(
        "--out-path",
        type=str,
        default=None,
        help="Output pickle path. The filename is suffixed with the selected probe type.",
    )
    return parser.parse_args()


def build_output_path(out_root, out_path_arg, probe_type):
    sweep_dir = out_root / "sweep"

    if out_path_arg is None:
        return sweep_dir / f"find_nvecs_fast_{probe_type}.pkl"

    out_path = Path(out_path_arg).resolve()
    return out_path.parent / "sweep" / f"{out_path.stem}_{probe_type}{out_path.suffix}"


def projection_metrics(result, reference):
    metrics = {}

    for projection, payload in result["projections"].items():
        if isinstance(payload, dict):
            moment_data = payload["moment"]
        else:
            moment_data = payload.moment
        moment = np.asarray(moment_data, dtype=np.complex128)

        reference_payload = reference["projections"][projection]
        if isinstance(reference_payload, dict):
            ref_moment_data = reference_payload["moment"]
        else:
            ref_moment_data = reference_payload.moment
        ref_moment = np.asarray(ref_moment_data, dtype=np.complex128)

        denom = max(np.linalg.norm(ref_moment), 1e-16)
        metrics[projection] = {
            "moment_l2_rel": float(np.linalg.norm(moment - ref_moment) / denom),
            "moment_max_abs": float(np.max(np.abs(moment - ref_moment))),
            "moment_norm": float(np.linalg.norm(moment)),
            "moment_ref_norm": float(np.linalg.norm(ref_moment)),
        }

    return metrics


def main():
    args = parse_args()

    if args.nvecs_list is None:
        if args.start <= 0 or args.stop <= 0 or args.step <= 0:
            raise ValueError("--start, --stop, and --step must be positive.")
        if args.start > args.stop:
            raise ValueError("--start must be less than or equal to --stop.")

    input_path = Path(args.input).resolve()
    config = RUN.load_config(input_path)

    tasks = config.get("tasks", {})
    if not tasks.get("kpm", {}).get("enabled", False):
        raise ValueError("tasks.kpm.enabled must be true in the input JSON.")

    hessian_kind = config.get("hessian", {}).get("kind", "matrix")
    if hessian_kind == "operator":
        raise ValueError("find_nvecs requires hessian.kind = 'matrix'.")

    out_root = Path(config.get("output_dir", input_path.with_suffix("").name)).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_path, out_root / input_path.name)

    system = RUN.build_system(config)
    hessian = RUN.build_hessian(
        system,
        hessian_kind=hessian_kind,
        nthreads=config.get("hessian", {}).get("nthreads"),
    )

    kpm_cfg = dict(tasks["kpm"])
    kpm_cfg["hessian_kind"] = hessian_kind
    kpm_cfg["fast_kpm"] = True
    kpm_cfg["projection"] = 'photon'
    probe_type = str(args.probe_type or kpm_cfg.get("probe_type", "hutchinson"))
    kpm_cfg["probe_type"] = probe_type
    out_path = build_output_path(out_root, args.out_path, probe_type)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.nvecs_list is not None:
        if any(nvecs <= 0 for nvecs in args.nvecs_list):
            raise ValueError("--nvecs-list entries must all be positive.")
        sweep_nvecs = sorted(set(args.nvecs_list))
    else:
        sweep_nvecs = list(range(args.start, args.stop + 1, args.step))

    reference_nvecs = args.reference_nvecs if args.reference_nvecs is not None else sweep_nvecs[-1]
    if reference_nvecs <= 0:
        raise ValueError("--reference-nvecs must be positive.")
    if reference_nvecs not in sweep_nvecs:
        sweep_nvecs.append(reference_nvecs)
        sweep_nvecs = sorted(set(sweep_nvecs))

    print(f"[find_nvecs] building reference with num_probes={reference_nvecs}")
    reference_cfg = dict(kpm_cfg)
    reference_cfg["num_probes"] = reference_nvecs
    reference_result = RUN.run_kpm(hessian, system, reference_cfg)

    sweep_results = []
    wall_start = time.time()

    for nvecs in sweep_nvecs:
        run_cfg = dict(kpm_cfg)
        run_cfg["num_probes"] = nvecs

        print(f"[find_nvecs] running num_probes={nvecs}")
        result = RUN.run_kpm(hessian, system, run_cfg)

        entry = {
            "num_probes": nvecs,
            "runtime": result["runtime"],
            "metrics": projection_metrics(result, reference_result),
            "result": result,
        }
        sweep_results.append(entry)

    payload = {
        "input_path": str(input_path),
        "output_dir": str(out_root),
        "reference_num_probes": reference_nvecs,
        "num_moment": int(kpm_cfg["num_moment"]),
        "projection": kpm_cfg.get("projection", "both"),
        "fast_kpm": True,
        "probe_type": probe_type,
        "sweep": sweep_results,
        "reference": reference_result,
        "total_runtime": time.time() - wall_start,
    }

    with open(out_path, "wb") as handle:
        pickle.dump(payload, handle)

    print(f"[find_nvecs] wrote {out_path}")


if __name__ == "__main__":
    main()
