#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Python subprocess driver equivalent to run_system.sh."
    )
    parser.add_argument(
        "N", type = int,
        help="Number of phonon atoms",
    )
    parser.add_argument(
        "system_type",
        nargs="?",
        choices=("order", "disorder"),
        default="order",
        help="System type to generate.",
    )
    parser.add_argument(
        "solver",
        nargs="?",
        choices=("solve_small", "kpm_mpi"),
        default="solve_small",
        help="Solver backend to run.",
    )
    parser.add_argument(
        "--gamma", "-g",
        nargs="?",
        default=1,
        type = int,
        help="Gamma parameter for spring constant distribution.",
    )
    parser.add_argument(
        "--fast-kpm",
        action="store_true",
        help="Pass --fast-kpm to run/solve_small.py. Only valid with solve_small.",
    )
    parser.add_argument(
        "--sym",
        action="store_true",
        help="Pass --sym to run/solve_small.py. Only valid with solve_small.",
    )
    return parser.parse_args()


def run(cmd, cwd):
    print("Running:", " ".join(str(part) for part in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    args = parse_args()
    if args.fast_kpm and args.solver != "solve_small":
        raise SystemExit("--fast-kpm is only supported with solve_small")
    if args.sym and args.solver != "solve_small":
        raise SystemExit("--sym is only supported with solve_small")

    cwd = Path(__file__).resolve().parent

    N = args.N
    N_cav = N // 2
    mass = 1
    pfv = 0
    cfreq = 600
    g = 100
    moment = 1000
    nvecs1 = 32
    nvecs2 = 64
    seed = 1
    grid_size = 2000

    cx = 1 #max(500 * 4 // N, 1)

    mpi_ranks = os.environ.get("MPI_RANKS", "14")
    print('mpi_ranks', mpi_ranks)

    mpi_threads = os.environ.get("MPI_THREADS", "1")
    print('mpi_threads', mpi_threads)

    mpi_launcher = os.environ.get("MPI_LAUNCHER", "mpiexec")

    if args.system_type == "order":
        pfreq = 296
        pin = 100
        gamma = 0
        run_base = Path("experiment/order")
        extra_pickle_args = []
    else:
        meanfreq = 600
        gamma = args.gamma
        pfreq = meanfreq // gamma
        pin = 598
        run_base = Path("experiment/disorder")
        extra_pickle_args = ["-rsc", "--gamma", str(gamma)]

    if args.solver == "solve_small":
        nvecs = nvecs1
        upper_root = f"standard/g{g}_pfv{pfv}"
        extra_solver_args = []
        if args.fast_kpm:
            nvecs = nvecs2
            upper_root = f"standard_fast/g{g}_pfv{pfv}"
            extra_solver_args.append("--fast-kpm")
    else:
        nvecs = nvecs2
        upper_root = f"kpm_mpi/g{g}_pfv{pfv}"
        extra_solver_args = []
        if args.fast_kpm:
            upper_root = f"kpm_mpi_fast/g{g}_pfv{pfv}"

    run_id = f"{upper_root}/N{N}_cx{cx}_pf{pfreq}_pin{pin}_gamma{gamma}_seed{seed}"
    run_root = run_base / run_id
    system_root = run_root
    phonon_root = run_root / "phonon_dos"
    pdos_root = run_root / "polariton"
    pickle_path = system_root / "system.pkl"

    print(f"Generating {args.system_type} system", flush=True)
    system_root.mkdir(parents=True, exist_ok=True)
    phonon_root.mkdir(parents=True, exist_ok=True)
    pdos_root.mkdir(parents=True, exist_ok=True)

    params = {
        "system_type": args.system_type,
        "N": N,
        "N_cav": N_cav,
        "mass": mass,
        "pfreq": pfreq,
        "pin": pin,
        "cfreq": cfreq,
        "g": g,
        "moment": moment,
        "nvecs": nvecs,
        "seed": seed,
        "solver": args.solver,
        "fast_kpm": args.fast_kpm,
        "sym": args.sym,
    }
    with open(run_root / "params.json", "w", encoding="utf-8") as handle:
        json.dump(params, handle, indent=2)

    run(
        [
            sys.executable,
            "experiment/pickle_dyson_phonon.py",
            "-N",
            str(N),
            "-f",
            str(pfreq),
            "-m",
            str(mass),
            "-g",
            str(g),
            "-s",
            "1",
            "-p",
            str(pin),
            "-pfv",
            str(pfv),
            *extra_pickle_args,
            "--N-cav",
            str(N_cav),
            "-cz",
            str(cfreq),
            "-cx",
            str(cx),
            "-o",
            str(pickle_path),
            "--xyz",
            "x",
        ],
        cwd,
    )

    print(f"Finished {args.system_type} system. Saved to {pickle_path}", flush=True)
    print("Solving Density of States for Phonon", flush=True)

    if args.solver == "solve_small":
        run(
            [
                sys.executable,
                "run/solve_small.py",
                str(pickle_path),
                "-o",
                str(phonon_root),
                "--phonon",
                "--mode-content",
                "--kpm",
                "--seed",
                str(seed),
                "--nvecs",
                str(nvecs),
                "-m",
                str(moment),
                "-f",
                *(["--sym"] if args.sym else []),
                *extra_solver_args,
            ],
            cwd,
        )

        print("Solving photonic Density of States for Phonon-Microcavity System", flush=True)
        run(
            [
                sys.executable,
                "run/solve_small.py",
                str(pickle_path),
                "-o",
                str(pdos_root),
                "--mode-content",
                "--kpm",
                "--seed",
                str(seed),
                "--nvecs",
                str(nvecs),
                "-m",
                str(moment),
                "-f",
                *(["--sym"] if args.sym else []),
                *extra_solver_args,
            ],
            cwd,
        )
    else:
        print("Solving Density of States for Phonon with MPI-KPM", flush=True)
        run(
            [
                mpi_launcher,
                "-n",
                str(mpi_ranks),
                sys.executable,
                "run/kpm_mpi.py",
                str(pickle_path),
                "-o",
                str(phonon_root),
                "--phonon",
                "--seed",
                str(seed),
                "--nvecs",
                str(nvecs),
                "-m",
                str(moment),
                "--grid-size",
                str(grid_size),
                "--nthreads",
                str(mpi_threads),
                *(["--fast-kpm"] if args.fast_kpm else []),
                '-f'
            ],
            cwd,
        )

        print("Solving photonic Density of States for Phonon-Microcavity System with MPI-KPM", flush=True)
        run(
            [
                mpi_launcher,
                "-n",
                str(mpi_ranks),
                sys.executable,
                "run/kpm_mpi.py",
                str(pickle_path),
                "-o",
                str(pdos_root),
                "--seed",
                str(seed),
                "--nvecs",
                str(nvecs),
                "-m",
                str(moment),
                "--grid-size",
                str(grid_size),
                "--nthreads",
                str(mpi_threads),
                *(["--fast-kpm"] if args.fast_kpm else []),
                '-f'
            ],
            cwd,
        )

    print(f"{args.system_type.capitalize()} run complete with {args.solver}. Outputs stored in {run_root}", flush=True)


if __name__ == "__main__":
    main()
