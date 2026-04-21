import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import core.hopfield_kpm as KPM
import core.phonon_coupling as POL
import core.polariton_hessian_operator as PHO
import run.utils as run_utils


def parse_args():
    parser = argparse.ArgumentParser(
        prog="kpm_mpi",
        description="Run MPI-distributed KPM on pickled system files.",
    )

    parser.add_argument(
        "path",
        type=str,
        help="Path to a system pickle file or a directory containing system pickles.",
    )
    parser.add_argument(
        "--phonon",
        action="store_true",
        help="Solve the phonon system only.",
    )
    parser.add_argument(
        "--out-path",
        "-o",
        type=str,
        required=True,
        help="Directory where result pickle files will be written.",
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        required=True,
        help="Base random seed for MPI-distributed KPM.",
    )
    parser.add_argument(
        "--nvecs",
        type=int,
        default=1,
        help="Number of stochastic vectors per MPI rank.",
    )
    parser.add_argument(
        "--moment",
        "-m",
        type=int,
        default=500,
        help="Number of Chebyshev moments for KPM.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=2000,
        help="Number of points in the reconstructed spectral grid.",
    )
    parser.add_argument(
        "--nthreads",
        type=int,
        default=1,
        help="Number of threads used by the operator-based Hessian.",
    )
    parser.add_argument(
        "--operator",
        action="store_true",
        help="Use the operator Hessian instead of the dense matrix.",
    )

    args = parser.parse_args()

    if args.nvecs <= 0:
        parser.error("--nvecs must be positive")
    if args.moment <= 0:
        parser.error("--moment must be positive")
    if args.grid_size <= 0:
        parser.error("--grid-size must be positive")
    if args.nthreads <= 0:
        parser.error("--nthreads must be positive")

    return args


def load_system(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def build_hessian(system, args):
    if args.phonon:
        return system["phonon"].generate_hessian(return_operator=args.operator)

    if args.operator:
        return POL.PhononPolaritonHessianOperator(
            phonon=system["phonon"],
            field=system["field"],
            Omega_R=system["Omega_R"],
            nthreads=args.nthreads,
        )

    return POL.construct_hessian_matrix(
        phonon=system["phonon"],
        field=system["field"],
        Omega_R=system["Omega_R"],
    )


def build_projector(hessian, project_photon=True, phonon_only=False):
    if phonon_only:
        return PHO.UnityProjector()

    return PHO.PhotonProjector(
        photon_indices=(
            hessian.photon_indices if project_photon else hessian.phonon_indices
        ),
        K_dim=hessian.N * 2,
    )


def build_kpm(system, hessian, project_photon=True, phonon_only=False):
    projector = build_projector(
        hessian,
        project_photon=project_photon,
        phonon_only=phonon_only,
    )
    return KPM.FastKPM(
        K_operator=hessian,
        K_dim=hessian.N * 2,
        Pi_operator=projector,
        Emax=system["Emax"],
    )


def get_rank_seed(seed, size, rank):
    seed_seq = np.random.SeedSequence(seed)
    return int(seed_seq.spawn(size)[rank].generate_state(1)[0])


def run_kpm(system, hessian, args, comm, rank, size, project_photon=True):
    kpm = build_kpm(
        system,
        hessian,
        project_photon=project_photon,
        phonon_only=args.phonon,
    )
    rank_seed = get_rank_seed(args.seed, size, rank)

    start = time.time()
    moment_local = kpm.get_moment(
        rank_seed,
        max_moment=args.moment,
        nvecs=args.nvecs,
    )
    moment_sum = comm.allreduce(moment_local, op=MPI.SUM)
    moment_avg = moment_sum / size
    runtime = time.time() - start

    if rank != 0:
        return None

    kpm_result = KPM.construct_approximator(
        moment=moment_avg,
        grid_size=args.grid_size,
        Hw_scalar=kpm.Hw_scalar,
        Emax=kpm.Emax,
    )

    return {
        "kpm_result": kpm_result,
        "runtime": runtime,
    }


def write_pickle(path, payload):
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def process_system(pickle_path, out_root, args, comm, rank, size):
    name = Path(pickle_path).stem
    print(f"Initiating system {name}")

    system = load_system(pickle_path)
    hessian = build_hessian(system, args)

    if args.phonon:
        result_path = out_root / f"kpm_{name}_{args.seed}.pkl"
        result_exists = comm.bcast(result_path.is_file() if rank == 0 else None, root=0)
        if result_exists:
            print("Found pickle file, skip!")
            return

        result = run_kpm(system, hessian, args, comm, rank, size)

        if rank == 0:
            print("runtime", result["runtime"])
            print("Done, writing pickle file.")
            write_pickle(result_path, result)
        return

    photon_path = out_root / f"kpm_photon_{name}_{args.seed}.pkl"
    phonon_path = out_root / f"kpm_phonon_{name}_{args.seed}.pkl"
    result_exists = comm.bcast(
        photon_path.is_file() and phonon_path.is_file() if rank == 0 else None,
        root=0,
    )
    if result_exists:
        print("Found pickle files, skip!")
        return

    photon_result = run_kpm(
        system,
        hessian,
        args,
        comm,
        rank,
        size,
        project_photon=True,
    )
    phonon_result = run_kpm(
        system,
        hessian,
        args,
        comm,
        rank,
        size,
        project_photon=False,
    )

    if rank == 0:
        print("runtime", photon_result["runtime"])
        print("Done, writing pickle file.")
        write_pickle(photon_path, photon_result)

        print("runtime", phonon_result["runtime"])
        print("Done, writing pickle file.")
        write_pickle(phonon_path, phonon_result)


def main():
    args = parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    pickle_paths = sorted(run_utils.get_pickle(args.path))

    out_root = Path(args.out_path)
    out_root.mkdir(parents=True, exist_ok=True)

    for pickle_path in pickle_paths:
        process_system(pickle_path, out_root, args, comm, rank, size)


if __name__ == "__main__":
    main()
