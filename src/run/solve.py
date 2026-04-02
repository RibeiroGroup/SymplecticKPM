import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import core.constant as CONST
import core.kpm2 as KPM
import core.phonon_coupling as POL
import core.symplectic as SYM
import run.utils as run_utils


def parse_args():
    parser = argparse.ArgumentParser(
        prog="solve",
        description="Run KPM and/or symplectic diagonalization on pickled system files.",
    )

    parser.add_argument(
        "path",
        type=str,
        help="Path to a system pickle file or a directory containing system pickles.",
    )
    parser.add_argument(
        "--out-path",
        "-o",
        type=str,
        required=True,
        help="Directory where result pickle files will be written.",
    )
    parser.add_argument(
        "--sym",
        "-s",
        action="store_true",
        help="Run symplectic diagonalization.",
    )
    parser.add_argument(
        "--kpm",
        "-k",
        action="store_true",
        help="Run KPM projected DOS calculation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed used for KPM.",
    )
    parser.add_argument(
        "--nvecs",
        type=int,
        default=16,
        help="Number of stochastic vectors for KPM.",
    )
    parser.add_argument(
        "--moment",
        "-m",
        type=int,
        default=500,
        help="Number of Chebyshev moments for KPM.",
    )

    args = parser.parse_args()

    if not args.kpm and not args.sym:
        parser.error("at least one of --kpm or --sym must be set")
    if args.kpm and args.seed is None:
        parser.error("--seed is required when --kpm is set")
    if args.nvecs <= 0:
        parser.error("--nvecs must be positive")
    if args.moment <= 0:
        parser.error("--moment must be positive")

    return args


def load_system(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def build_hessian(system):
    return POL.construct_hessian_matrix(
        phonon=system["phonon"],
        field=system["field"],
        Omega_R=system["Omega_R"],
    )


def build_photon_projector(hessian):
    return np.diag(
        np.hstack(
            [
                np.zeros(hessian.N_phonon),
                np.ones(hessian.N_photon),
                np.zeros(hessian.N_phonon),
                np.ones(hessian.N_photon),
            ]
        )
    )


def run_kpm(hessian, args):
    projector = build_photon_projector(hessian)

    start = time.time()
    kpm_result = KPM.kpm(
        K=hessian(),
        Pi=projector,
        M=args.moment,
        nvecs=args.nvecs,
        seed=args.seed,
    )
    runtime = time.time() - start

    return {
        "kpm_result": kpm_result,
        "runtime": runtime,
    }


def run_symplectic(hessian):
    start = time.time()
    D, S = SYM.full_williamson(hessian())
    runtime = time.time() - start

    mode_content = SYM.get_mode_content(hessian, S)
    photon_content = np.sum(
        mode_content[:, hessian.N_phonon : hessian.N_phonon + hessian.N_photon],
        axis=1,
    )

    pol_freq = np.diag(D)[: D.shape[0] // 2]
    sort_idx = np.argsort(pol_freq)

    return {
        "runtime": runtime,
        "pol_freq": CONST.to_cm(pol_freq)[sort_idx],
        "photon_content": photon_content[sort_idx],
    }


def write_pickle(path, payload):
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def process_system(pickle_path, out_root, args):
    name = Path(pickle_path).stem
    print(f"Initiating system {name}")

    system = load_system(pickle_path)
    hessian = build_hessian(system)

    if args.kpm:
        kpm_path = out_root / f"kpm_{name}_{args.seed}.pkl"
        if kpm_path.is_file():
            print("Skip KPM!")
        else:
            result = run_kpm(hessian, args)
            print("runtime", result["runtime"])
            print("Done, writing pickle file.")
            write_pickle(kpm_path, result)

    if args.sym:
        sym_path = out_root / f"sym_{name}.pkl"
        if sym_path.is_file():
            print("Skip SYM!")
        else:
            result = run_symplectic(hessian)
            print("runtime", result["runtime"])
            print("Done, writing pickle file.")
            write_pickle(sym_path, result)


def main():
    args = parse_args()
    pickle_paths = sorted(run_utils.get_pickle(args.path))

    out_root = Path(args.out_path)
    out_root.mkdir(parents=True, exist_ok=True)

    for pickle_path in pickle_paths:
        process_system(pickle_path, out_root, args)


if __name__ == "__main__":
    main()
