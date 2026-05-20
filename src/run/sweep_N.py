import argparse
import json
import pickle
import shutil
import sys
from copy import deepcopy
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np

import core.constant as CONST
import run.solve_from_input as RUN


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sweep phonon N in a solve_from_input JSON template and set N_cav = N // 2."
    )
    parser.add_argument("input", type=str, help="Path to a JSON input template.")
    parser.add_argument(
        "--start",
        type=int,
        required=True,
        help="Starting phonon N.",
    )
    parser.add_argument(
        "--stop",
        type=int,
        required=True,
        help="Final phonon N.",
    )
    parser.add_argument(
        "--step",
        type=int,
        required=True,
        help="Step size for N.",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default=None,
        help="Root directory for per-N output folders. Defaults to the template output_dir.",
    )
    parser.add_argument(
        "--write-config-only",
        action="store_true",
        help="Only write per-N JSON configs without running solve_from_input.",
    )
    parser.add_argument(
        "--match-cavity-max-to-phonon",
        action="store_true",
        help=(
            "Run a phonon-only KPM prepass and set cavity.generation.freq_x_cm so the "
            "maximum sequence_x cavity frequency is bounded by the phonon Emax."
        ),
    )
    return parser.parse_args()


def iter_n_values(start, stop, step):
    if start <= 0 or stop <= 0 or step <= 0:
        raise ValueError("--start, --stop, and --step must be positive.")
    if start > stop:
        raise ValueError("--start must be less than or equal to --stop.")
    for value in range(start, stop + 1, step):
        yield value


def build_case_config(template, n_value, out_root):
    config = deepcopy(template)

    config["phonon"]["N"] = int(n_value)

    cavity_cfg = config.get("cavity", {})
    if cavity_cfg.get("enabled", True):
        generation = cavity_cfg.setdefault("generation", {})
        generation["N_cav"] = int(n_value // 2)

    case_out_dir = out_root / f"N{n_value}"
    config["output_dir"] = str(case_out_dir)

    return config, case_out_dir


def build_phonon_only_system(config):
    cavity_cfg = config.get("cavity")

    if cavity_cfg is None or not cavity_cfg.get("enabled", True):
        phonon = RUN.build_phonon(config["phonon"])
    else:
        field = RUN.build_cavity(cavity_cfg, config.get("phonon", {}).get("dimension"))
        phonon = RUN.build_phonon(config["phonon"], dimension=field.box_dim)

    return {
        "phonon": phonon,
        "field": None,
        "Omega_R": None,
        "phonon_only": True,
    }


def compute_freq_x_cm_for_target_max(freq_max_cm, n_cav, freq_z_cm, nz):
    if n_cav <= 1:
        raise ValueError("Need N_cav > 1 to infer freq_x_cm from a target maximum frequency.")

    min_allowed = nz * freq_z_cm
    if freq_max_cm <= min_allowed:
        raise ValueError(
            "Target phonon maximum frequency is not large enough to accommodate the cavity z mode: "
            f"target={freq_max_cm:.12g} cm^-1, nz*freq_z_cm={min_allowed:.12g} cm^-1."
        )

    return float(np.sqrt(freq_max_cm ** 2 - min_allowed ** 2) / (2 * (n_cav - 1)))


def tune_cavity_freq_x_from_phonon_kpm(config):
    cavity_cfg = config.get("cavity", {})
    if not cavity_cfg.get("enabled", True):
        return None

    generation = cavity_cfg.setdefault("generation", {})
    if generation.get("mode", "sequence_x") != "sequence_x":
        raise ValueError("--match-cavity-max-to-phonon only supports cavity.generation.mode = 'sequence_x'.")
    if "freq_z_cm" not in generation:
        raise ValueError("cavity.generation.freq_z_cm is required for --match-cavity-max-to-phonon.")

    kpm_cfg = dict(config.get("tasks", {}).get("kpm", {}))
    if not kpm_cfg.get("enabled", False):
        raise ValueError("tasks.kpm.enabled must be true to run the phonon prepass.")

    phonon_system = build_phonon_only_system(config)
    phonon_hessian = RUN.build_hessian(phonon_system, hessian_kind="matrix")

    kpm_cfg["projection"] = "all"
    kpm_cfg["hessian_kind"] = "matrix"
    phonon_kpm = RUN.run_kpm(phonon_hessian, phonon_system, kpm_cfg)

    phonon_projection = phonon_kpm["projections"]["all"]
    if isinstance(phonon_projection, dict):
        phonon_emax_au = float(phonon_projection["Emax"])
    else:
        phonon_emax_au = float(phonon_projection.Emax)
    phonon_emax_cm = float(CONST.to_cm(phonon_emax_au))

    n_cav = int(generation["N_cav"])
    nz = int(generation.get("nz", 1))
    freq_z_cm = float(generation["freq_z_cm"])
    freq_x_cm = compute_freq_x_cm_for_target_max(
        freq_max_cm=phonon_emax_cm,
        n_cav=n_cav,
        freq_z_cm=freq_z_cm,
        nz=nz,
    )
    generation["freq_x_cm"] = freq_x_cm

    return {
        "phonon_kpm": phonon_kpm,
        "phonon_emax_au": phonon_emax_au,
        "phonon_emax_cm": phonon_emax_cm,
        "freq_x_cm": freq_x_cm,
        "n_cav": n_cav,
        "nz": nz,
        "freq_z_cm": freq_z_cm,
    }


def run_case(config, config_path):
    out_dir = Path(config["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, out_dir / Path(config_path).name)

    system = RUN.build_system(config)
    hessian_kind = config.get("hessian", {}).get("kind", "matrix")
    hessian = RUN.build_hessian(
        system,
        hessian_kind=hessian_kind,
        nthreads=config.get("hessian", {}).get("nthreads"),
    )

    if config.get("save_system_pickle", False):
        RUN.write_pickle(out_dir / "system.pkl", system)

    if config.get("save_hessian_matrix", False):
        RUN.write_pickle(out_dir / "hessian.pkl", RUN.dense_hessian_matrix(hessian, system))

    tasks = config.get("tasks", {})

    if tasks.get("kpm", {}).get("enabled", False):
        kpm_cfg = dict(tasks["kpm"])
        kpm_cfg["hessian_kind"] = hessian_kind
        result = RUN.run_kpm(hessian, system, kpm_cfg)
        RUN.write_pickle(out_dir / "kpm.pkl", result)
        print(f"KPM written to {out_dir / 'kpm.pkl'}")

    if tasks.get("symplectic", {}).get("enabled", False):
        result = RUN.run_symplectic(hessian, system, tasks["symplectic"])
        RUN.write_pickle(out_dir / "symplectic.pkl", result)
        print(f"Symplectic result written to {out_dir / 'symplectic.pkl'}")


def main():
    args = parse_args()
    template_path = Path(args.input).resolve()

    with open(template_path, "r", encoding="utf-8") as handle:
        template = json.load(handle)

    default_root = Path(template.get("output_dir", template_path.with_suffix("").name)).resolve()
    out_root = Path(args.out_root).resolve() if args.out_root is not None else default_root
    out_root.mkdir(parents=True, exist_ok=True)

    for n_value in iter_n_values(args.start, args.stop, args.step):
        config, case_out_dir = build_case_config(template, n_value, out_root)
        case_out_dir.mkdir(parents=True, exist_ok=True)

        prepass_info = None
        if args.match_cavity_max_to_phonon:
            prepass_info = tune_cavity_freq_x_from_phonon_kpm(config)
            if prepass_info is not None:
                with open(case_out_dir / "phonon_prepass_kpm.pkl", "wb") as handle:
                    pickle.dump(prepass_info["phonon_kpm"], handle)

        case_config_path = case_out_dir / f"system{n_value}.json"
        with open(case_config_path, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")

        msg = (
            f"[sweep_N] prepared N={n_value}, "
            f"N_cav={config.get('cavity', {}).get('generation', {}).get('N_cav')}, "
            f"output_dir={case_out_dir}"
        )
        if prepass_info is not None:
            msg += (
                f", phonon_emax_cm={prepass_info['phonon_emax_cm']:.12g}, "
                f"freq_x_cm={prepass_info['freq_x_cm']:.12g}"
            )
        print(msg)

        if not args.write_config_only:
            run_case(config, case_config_path)


if __name__ == "__main__":
    main()
