"""
script for solving small system. 
Since the script utilizing matrix-based method (both Williamson's decomposition
and KPM), it is only appropriate for small to medium size system (less than 10000 phonon
and photon).
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import core.constant as CONST

import core.hopfield_kpm as HKPM

import core.polariton_hessian_matrix as POL
import core.polariton_hessian_operator as PHO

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
            '--phonon',
            action = 'store_true',
            help = 'Solving Phonon system only'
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
    parser.add_argument(
        "--fast-kpm",
        action="store_true",
        help="Use DenseFastKPM instead of OriginalKPM.",
    )

    parser.add_argument(
        "--force", '-f',
        action = 'store_true',
        help = 'Ignore the result pickle, force the calculation.'
            )

    parser.add_argument(
        "--mode-content",
        action = 'store_true',
        help = 'Save the full mode content. WARNING: large matrix.'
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


def build_hessian(system, phonon_only = False):
    if phonon_only:
        return system['phonon'].generate_hessian(return_operator = False)
    else:
        return POL.construct_hessian_matrix(
            matter=system["phonon"],
            field=system["field"],
            Omega_R=system["Omega_R"],
        )


def build_projector(hessian, project_photon=True, phonon_only=False, use_operator=False):
    if phonon_only:
        if use_operator:
            return PHO.UnityProjector()
        return np.eye(hessian.shape[0], dtype=np.float64)

    if use_operator:
        if project_photon:
            indices = np.arange(hessian.N_matter, hessian.N_matter + hessian.N_photon)
        else:
            indices = np.arange(0, hessian.N_matter)

        return PHO.PhotonProjector(
            photon_indices=indices,
            K_dim=hessian.full_size(),
        )

    return POL.get_projector(
        N_matter=hessian.N_matter,
        N_photon=hessian.N_photon,
        project_photon = project_photon
    )

def run_kpm(hessian, args, project_photon = True):
    init_start = time.time()
    projector = build_projector(
        hessian,
        project_photon=project_photon,
        phonon_only=args.phonon,
        use_operator=args.fast_kpm,
    )

    if args.fast_kpm:
        K = hessian
        if isinstance(K, np.ndarray):
            K_dim = K.shape[0]
        else:
            K = hessian()
            K_dim = K.shape[0]
            #K_dim = K.full_size()

        kpm = HKPM.DenseFastKPM(
            seed=args.seed,
            nvecs=args.nvecs,
            K=K,
            K_dim=K_dim,
            Pi=projector,
        )
    else:
        hessian_matrix = hessian if isinstance(hessian, np.ndarray) else hessian()
        kpm = HKPM.OriginalKPM(
            seed=args.seed,
            nvecs=args.nvecs,
            K=hessian_matrix,
            K_dim=hessian_matrix.shape[0],
            Pi=projector,
        )
    init_runtime = time.time() - init_start

    kpm_start = time.time()
    kpm_result = kpm(max_moment=args.moment)
    kpm_runtime = time.time() - kpm_start
    kpm_result.runtime = {
        "init_runtime": init_runtime,
        "kpm_runtime": kpm_runtime,
    }

    return {
        "kpm_result": kpm_result,
        "runtime": {
            "init_runtime": init_runtime,
            "kpm_runtime": kpm_runtime,
        },
    }


def run_symplectic(hessian, phonon_only, save_mode_content):
    hessian_matrix = hessian if isinstance(hessian, np.ndarray) else hessian()

    start = time.time()
    D, S = SYM.full_williamson(hessian_matrix)
    runtime = time.time() - start

    pol_freq = np.diag(D)[: D.shape[0] // 2]
    sort_idx = np.argsort(pol_freq)

    result = {
        "runtime": runtime,
        "pol_freq": CONST.to_cm(pol_freq)[sort_idx],
    }

    if not phonon_only:

        mode_content = SYM.get_mode_content(hessian, S)

        photon_content = np.sum(
            mode_content[:, hessian.N_matter : hessian.N_matter + hessian.N_photon],
            axis=1,
        )
        result["photon_content"] = photon_content[sort_idx]

    else:

        mode_content = SYM.get_mode_content(hessian, S)

    if save_mode_content:
        result['mode_content'] = np.round(
            mode_content.real, decimals = 5
            )

    return result


def write_pickle(path, payload):
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def process_system(pickle_path, out_root, args):
    name = Path(pickle_path).stem
    print(f"Initiating system {name}")

    system = load_system(pickle_path)
    hessian = build_hessian(system, phonon_only=args.phonon)

    if args.kpm:
        if args.phonon:
            kpm_phonon_path = out_root / f"kpm_{name}_{args.seed}.pkl"
            if kpm_phonon_path.is_file() and not args.force:
                print("Skip KPM!")
            else:
                result = run_kpm(hessian, args)
                print("init runtime", result["runtime"]["init_runtime"])
                print("kpm runtime", result["runtime"]["kpm_runtime"])
                print("Done, writing pickle file.")
                write_pickle(kpm_phonon_path, result)
        else:
            kpm_photon_path = out_root / f"kpm_photon_{name}_{args.seed}.pkl"
            kpm_phonon_path = out_root / f"kpm_phonon_{name}_{args.seed}.pkl"
            if kpm_photon_path.is_file() and kpm_phonon_path.is_file() and not args.force:
                print("Skip KPM!")
            else:
                result = run_kpm(hessian, args, project_photon = True)
                print("init runtime", result["runtime"]["init_runtime"])
                print("kpm runtime", result["runtime"]["kpm_runtime"])
                print("Done, writing pickle file.")
                write_pickle(kpm_photon_path, result)

                result = run_kpm(hessian, args, project_photon = False)
                print("init runtime", result["runtime"]["init_runtime"])
                print("kpm runtime", result["runtime"]["kpm_runtime"])
                print("Done, writing pickle file.")
                write_pickle(kpm_phonon_path, result)

    if args.sym:
        sym_path = out_root / f"sym_{name}.pkl"
        if sym_path.is_file() and not args.force:
            print("Skip SYM!")
        else:
            result = run_symplectic(
                hessian, 
                phonon_only=args.phonon, 
                save_mode_content = args.mode_content
                )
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
