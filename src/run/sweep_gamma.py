import argparse
import json
import math
import shutil
import sys
from copy import deepcopy
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import run.solve_from_input as RUN


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Sweep phonon.disorder.gamma in a solve_from_input JSON template and set "
            "phonon.phonon_freq_cm = phonon_freq_cm_template / sqrt(gamma) so the spring-constant mean stays constant."
        )
    )
    parser.add_argument("input", type=str, help="Path to a JSON input template.")
    parser.add_argument(
        "--start",
        type=float,
        required=True,
        help="Starting gamma value.",
    )
    parser.add_argument(
        "--stop",
        type=float,
        required=True,
        help="Final gamma value.",
    )
    parser.add_argument(
        "--step",
        type=float,
        required=True,
        help="Step size for gamma.",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        required = True
    )
    parser.add_argument(
        "--write-config-only",
        action="store_true",
        help="Only write per-gamma JSON configs without running solve_from_input-compatible calculations.",
    )
    return parser.parse_args()


def iter_gamma_values(start, stop, step):
    if start <= 0 or stop <= 0 or step <= 0:
        raise ValueError("--start, --stop, and --step must be positive.")
    if start > stop:
        raise ValueError("--start must be less than or equal to --stop.")

    values = []
    current = float(start)
    tolerance = abs(step) * 1e-9
    while current <= stop + tolerance:
        values.append(round(current, 12))
        current += step
    return values


def gamma_tag(gamma_value):
    text = format(float(gamma_value), ".12g")
    return text.replace("-", "m").replace(".", "p")


def build_case_config(template, gamma_value, out_root):
    config = deepcopy(template)

    phonon_cfg = config.setdefault("phonon", {})
    disorder_cfg = phonon_cfg.setdefault("disorder", {})
    disorder_cfg["mode"] = "gamma"
    disorder_cfg["gamma"] = float(gamma_value)

    base_phonon_freq_cm = float(template["phonon"]["phonon_freq_cm"])
    phonon_cfg["phonon_freq_cm"] = base_phonon_freq_cm / math.sqrt(float(gamma_value))

    tag = gamma_tag(gamma_value)
    case_out_dir = out_root / f"gamma{tag}"
    config["output_dir"] = str(case_out_dir)

    return config, case_out_dir, tag


def run_case(config, config_path):
    out_dir = Path(config["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    src_config_path = Path(config_path).resolve()
    dst_config_path = out_dir / src_config_path.name
    if src_config_path != dst_config_path.resolve():
        shutil.copy2(src_config_path, dst_config_path)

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
        kpm_path = out_dir / RUN.kpm_output_filename(kpm_cfg)
        RUN.write_pickle(kpm_path, result)
        print(f"KPM written to {kpm_path}")

    if tasks.get("symplectic", {}).get("enabled", False):
        symplectic_cfg = dict(tasks["symplectic"])
        result = RUN.run_symplectic(hessian, system, symplectic_cfg)
        symplectic_path = out_dir / RUN.symplectic_output_filename(symplectic_cfg)
        RUN.write_pickle(symplectic_path, result)
        print(f"Symplectic result written to {symplectic_path}")


def main():
    args = parse_args()
    template_path = Path(args.input).resolve()

    with open(template_path, "r", encoding="utf-8") as handle:
        template = json.load(handle)

    if "phonon" not in template:
        raise ValueError("Template must define a phonon section.")
    if "phonon_freq_cm" not in template["phonon"]:
        raise ValueError("Template phonon section must define phonon_freq_cm.")

    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    gamma_values = iter_gamma_values(args.start, args.stop, args.step)
    template_stem = template_path.stem

    for gamma_value in gamma_values:
        config, case_out_dir, tag = build_case_config(template, gamma_value, out_root)
        case_out_dir.mkdir(parents=True, exist_ok=True)

        case_config_path = case_out_dir / f"{template_stem}_gamma{tag}.json"
        with open(case_config_path, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")

        print(
            "[sweep_gamma] prepared "
            f"gamma={gamma_value:.12g}, "
            f"phonon_freq_cm={config['phonon']['phonon_freq_cm']:.12g}, "
            f"output_dir={case_out_dir}"
        )

        if not args.write_config_only:
            run_case(config, case_config_path)


if __name__ == "__main__":
    main()
