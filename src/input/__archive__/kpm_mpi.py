import argparse
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from mpi4py import MPI

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import src.core.hopfield_kpm__ as KPM
import core.phonon_coupling as POL
import core.polariton_hessian_matrix as POLM
import src.core.polariton_hessian as PHO
import run.utils as run_utils


@dataclass
class DenseBatchOperator:
    matrix: np.ndarray

    @property
    def N(self):
        return self.matrix.shape[0] // 2

    def vecdot(self, vec):
        vec = np.asarray(vec)

        if vec.ndim != 2:
            raise ValueError("vec must be a 2D batch array")
        if vec.shape[1] != self.matrix.shape[0]:
            raise ValueError(
                "vec has unexpected width: "
                f"{vec.shape[1]} for matrix dimension {self.matrix.shape[0]}"
            )

        return vec @ self.matrix.T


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
        "--force",
        "-f",
        action="store_true",
        help="Overwrite existing result pickle files.",
    )
    parser.add_argument(
        "--fast-kpm",
        action="store_true",
        help="Use DenseFastKPM on the explicit Hessian matrix instead of operator FastKPM.",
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
    if args.fast_kpm and args.phonon:
        return system["phonon"].generate_hessian(return_operator=False)

    if args.fast_kpm:
        return POLM.construct_hessian_matrix(
            matter=system["phonon"],
            field=system["field"],
            Omega_R=system["Omega_R"],
        )

    if args.phonon:
        hessian = system["phonon"].generate_hessian(return_operator=True)
        return hessian

    return POL.PhononPolaritonHessianOperator(
        phonon=system["phonon"],
        field=system["field"],
        Omega_R=system["Omega_R"],
        nthreads=args.nthreads,
    )


def build_projector(hessian, project_photon=True, phonon_only=False):
    if isinstance(hessian, np.ndarray):
        return np.eye(hessian.shape[0], dtype=np.float64)

    if args_fast_kpm := hasattr(hessian, "N_matter"):
        return POLM.get_projector(
            N_matter=hessian.N_matter,
            N_photon=hessian.N_photon,
            project_photon=project_photon,
        )

    if phonon_only:
        return PHO.UnityProjector()

    return PHO.PhotonProjector(
        photon_indices=(
            hessian.photon_indices if project_photon else hessian.phonon_indices
        ),
        K_dim=hessian.N * 2,
    )


def build_kpm(seed, system, hessian, project_photon=True, phonon_only=False):
    projector = build_projector(
        hessian,
        project_photon=project_photon,
        phonon_only=phonon_only,
    )

    if isinstance(projector, np.ndarray):
        hessian_matrix = hessian if isinstance(hessian, np.ndarray) else hessian
        if isinstance(hessian_matrix, np.ndarray):
            K_dim = hessian_matrix.shape[0]
        elif hasattr(hessian_matrix, "full_size"):
            K_dim = hessian_matrix.full_size()
        else:
            raise TypeError("DenseFastKPM requires an ndarray or object with full_size().")
        return KPM.DenseFastKPM(
            seed=seed,
            nvecs=1,
            K=hessian_matrix,
            K_dim=K_dim,
            Pi=projector,
        )

    return KPM.FastKPM(
        seed=seed,
        nvecs=1,
        K=hessian,
        K_dim=hessian.N * 2,
        Pi=projector
    )


def get_rank_seed(seed, size, rank):
    seed_seq = np.random.SeedSequence(seed)
    return int(seed_seq.spawn(size)[rank].generate_state(1)[0])


def run_kpm(seed, system, hessian, args, comm, rank, size, project_photon=True):
    init_start = time.time()

    kpm = build_kpm(
        seed,
        system,
        hessian,
        project_photon=project_photon,
        phonon_only=args.phonon,
    )
    rank_seed = get_rank_seed(seed, size, rank)
    kpm.reset(seed=rank_seed, nvecs=args.nvecs)
    init_runtime_local = time.time() - init_start
    init_runtime = comm.reduce(init_runtime_local, op=MPI.MAX, root=0)

    kpm_start = time.time()
    moment_local = np.asarray(kpm.get_moment(num_moments=args.moment), dtype=np.float64)
    moment_sum = comm.allreduce(moment_local, op=MPI.SUM)
    moment_avg = moment_sum / size
    kpm_runtime_local = time.time() - kpm_start
    kpm_runtime = comm.reduce(kpm_runtime_local, op=MPI.MAX, root=0)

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
        "runtime": {
            "init_runtime": init_runtime,
            "kpm_runtime": kpm_runtime,
        },
        "mpi": {
            "size": size,
            "nvecs_per_rank": args.nvecs,
            "total_nvecs": size * args.nvecs,
            "seed": seed
        },
    }


def write_pickle(path, payload):
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def log(rank, message):
    if rank == 0:
        print(message, flush=True)


def process_system(pickle_path, out_root, args, comm, rank, size):
    name = Path(pickle_path).stem
    if args.phonon:
        targets = [out_root / f"kpm_{name}_{args.seed}.pkl"]
    else:
        targets = [
            out_root / f"kpm_photon_{name}_{args.seed}.pkl",
            out_root / f"kpm_phonon_{name}_{args.seed}.pkl",
        ]

    should_skip = comm.bcast(
        all(path.is_file() for path in targets) and not args.force if rank == 0 else None,
        root=0,
    )
    if should_skip:
        log(rank, f"Skipping {name}: output pickle files already exist.")
        return

    log(rank, f"Initiating system {name}")

    system = load_system(pickle_path)
    hessian = build_hessian(system, args)

    if args.phonon:
        result_path = targets[0]
        result = run_kpm(args.seed, system, hessian, args, comm, rank, size)

        if rank == 0:
            log(rank, f"init runtime {result['runtime']['init_runtime']:.6f}s")
            log(rank, f"kpm runtime {result['runtime']['kpm_runtime']:.6f}s")
            log(rank, f"Writing {result_path.name}")
            write_pickle(result_path, result)
        return

    photon_path, phonon_path = targets

    photon_result = run_kpm(
        args.seed,
        system,
        hessian,
        args,
        comm,
        rank,
        size,
        project_photon=True,
    )
    phonon_result = run_kpm(
        args.seed,
        system,
        hessian,
        args,
        comm,
        rank,
        size,
        project_photon=False,
    )

    if rank == 0:
        log(rank, f"photon init runtime {photon_result['runtime']['init_runtime']:.6f}s")
        log(rank, f"photon kpm runtime {photon_result['runtime']['kpm_runtime']:.6f}s")
        log(rank, f"Writing {photon_path.name}")
        write_pickle(photon_path, photon_result)

        log(rank, f"phonon init runtime {phonon_result['runtime']['init_runtime']:.6f}s")
        log(rank, f"phonon kpm runtime {phonon_result['runtime']['kpm_runtime']:.6f}s")
        log(rank, f"Writing {phonon_path.name}")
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
