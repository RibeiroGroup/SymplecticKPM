import argparse
import copy
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import core.constant as CONST
from core.hopfield_kpm import OriginalKPM, DenseFastKPM
from core.hopfield_kpm_ import HopfieldKPM, construct_approximator as construct_hopfield_approximator
from core.matrix_func_approx import LanczosApproxSqrtMatrix
import core.polariton_hessian_matrix as POL
import core.symplectic as SYM

from core.dyson_phonon import DysonLinearPhonon
from core.electromagnetic import OpticalCavity
from core.utils import generate_all_kvector, to_cm

"""
Script for running simulation with parameters specified by the JSON input file.
"""

def parse_args():
    """
    Script CLI arguments:
    + input : path to the JSON input file
    """
    parser = argparse.ArgumentParser(
        description="Build a phonon/polariton system from JSON input and run KPM and/or symplectic diagonalization."
    )
    parser.add_argument("input", type=str, help="Path to a JSON input file.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting existing output files.",
    )
    return parser.parse_args()


def load_config(path):
    """
    Read the JSON file and store as a dictionary
    """
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def get_phonon_random_seeds(config):
    phonon_cfg = config.get("phonon", {})
    raw_seed = phonon_cfg.get("random_seed", 1)

    if np.isscalar(raw_seed):
        return [int(raw_seed)]

    seeds = [int(seed) for seed in raw_seed]
    if not seeds:
        raise ValueError("phonon.random_seed must not be empty.")
    return seeds


def config_for_phonon_seed(config, random_seed):
    seed_config = copy.deepcopy(config)
    seed_config.setdefault("phonon", {})["random_seed"] = int(random_seed)
    return seed_config


def ensure_array(spec, size, name):
    if np.isscalar(spec):
        return np.full(size, spec, dtype=np.float64)

    arr = np.asarray(spec, dtype=np.float64)
    if arr.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {arr.shape}")
    return arr


def orientation_from_label(label):
    mapping = {
        "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
        "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
    }
    if label not in mapping:
        raise ValueError(f"Unsupported axis label: {label}")
    return mapping[label]


def build_spring_constants(config, n_bonds, mean_spring, rng):
    """
    Generate spring constants
    """
    disorder = config.get("disorder", {})
    mode = disorder.get("mode", "ordered")

    if "spring_constants" in config:
        return ensure_array(config["spring_constants"], n_bonds, "spring_constants")

    if mode == "ordered":
        return np.full(n_bonds, mean_spring, dtype=np.float64)

    if mode == "gamma":
        gamma = float(disorder.get("gamma", 1.0))
        if gamma <= 0:
            raise ValueError("phonon.disorder.gamma must be positive")
        return rng.gamma(shape=gamma, scale=mean_spring, size=n_bonds)

    raise ValueError(f"Unsupported phonon disorder mode: {mode}")


def build_pinning(config, n_sites, mean_mass, rng):
    if "pinning" in config:
        return ensure_array(config["pinning"], n_sites, "pinning")

    pin_freq_cm = float(config.get("pin_freq_cm", 0.0))
    pin_freq_au = float(CONST.convert_wavenumber(pin_freq_cm))

    pin_freqs = np.full(n_sites, pin_freq_au, dtype=np.float64)
    pin_freq_variance_cm = float(config.get("pin_freq_variance_cm", 0.0))
    if pin_freq_variance_cm != 0.0:
        pin_freqs += rng.normal(
            scale=float(CONST.convert_wavenumber(pin_freq_variance_cm)),
            size=n_sites,
        )
        if np.any(pin_freqs < 0):
            raise ValueError(
                "Sampled pinning frequencies must be non-negative; reduce pin_freq_variance_cm or increase pin_freq_cm."
            )

    return mean_mass * pin_freqs**2


def build_phonon(config, dimension=None):
    n_sites = int(config["N"])
    random_seed = int(config.get("random_seed", 1))
    rng = np.random.default_rng(seed=random_seed)

    if dimension is None:
        if "dimension" not in config:
            raise ValueError("phonon.dimension is required unless inherited from the cavity.")
        dimension = tuple(config["dimension"])
    else:
        dimension = tuple(dimension)

    masses = ensure_array(config["masses"], n_sites, "masses")
    if config.get("mass_unit") == "dalton":
        masses = np.asarray(CONST.convert_mass(masses), dtype=np.float64)
    else:
        masses = np.asarray(masses, dtype=np.float64)

    mean_mass = float(np.mean(masses))

    orientation_cfg = config.get("orientation", "x")
    if isinstance(orientation_cfg, str):
        orientation = orientation_from_label(orientation_cfg)
    else:
        orientation = np.asarray(orientation_cfg, dtype=np.float64)

    if "a" in config:
        spacing = float(config["a"])
    else:
        axis = int(np.argmax(np.abs(orientation)))
        offset = float(config.get("offset", 0.0))
        phonon_length = float(dimension[axis]) - 2.0 * offset
        if phonon_length <= 0:
            raise ValueError("phonon dimension minus offset must remain positive")
        spacing = phonon_length / n_sites

    if "spring_constants" in config:
        spring_constants = ensure_array(config["spring_constants"], n_sites - 1, "spring_constants")
    else:
        phonon_freq_cm = config.get("phonon_freq_cm")
        if phonon_freq_cm is None:
            raise ValueError("Provide phonon_freq_cm when spring_constants are not explicitly given.")
        phonon_freq_au = float(CONST.convert_wavenumber(phonon_freq_cm))
        mean_spring = mean_mass * phonon_freq_au**2
        spring_constants = build_spring_constants(config, n_sites - 1, mean_spring, rng)

    pinning = build_pinning(config, n_sites, mean_mass, rng)

    phonon = DysonLinearPhonon(
        dimension=dimension,
        N=n_sites,
        a=spacing,
        spring_constants=np.asarray(spring_constants, dtype=np.float64),
        masses=masses,
        random_seed=random_seed,
        pinning=np.asarray(pinning, dtype=np.float64),
        orientation=orientation,
        dipole_orientation=config.get("dipole_orientation"),
    )
    phonon.a = spacing
    return phonon


def build_cavity(config, default_dimension):
    generation = config.get("generation", {})

    if "dimension" in config:
        dimension = tuple(config["dimension"])
    elif {"freq_x_cm", "freq_z_cm"} <= set(generation):
        lx = float(CONST.calculate_cavity_length(generation["freq_x_cm"]))
        ly = lx
        lz = float(CONST.calculate_cavity_length(generation["freq_z_cm"]))
        dimension = (lx, ly, lz)
    else:
        dimension = tuple(default_dimension)

    cavity = OpticalCavity(*dimension)

    if "k_vector_int" in config:
        k_vector_int = np.asarray(config["k_vector_int"], dtype=int)
    else:
        mode = generation.get("mode", "sequence_x")
        if mode == "sequence_x":
            n_cav = int(generation["N_cav"])
            nz = int(generation.get("nz", 1))
            k_vector_int = np.array([[i, 0, nz] for i in range(n_cav)], dtype=int)
        elif mode == "frequency_window":
            max_frequency = float(generation["max_frequency_cm"])
            min_frequency = float(generation.get("min_frequency_cm", 0.0))
            k_vector_int = generate_all_kvector(
                cavity=cavity,
                max_frequency=max_frequency,
                min_frequency=min_frequency,
            )
        else:
            raise ValueError(f"Unsupported cavity generation mode: {mode}")

    cavity.calculate_kvector(k_vector_int, update=True)
    return cavity


def build_system(config):

    cavity_cfg = config.get("cavity")
    
    if cavity_cfg is None or not cavity_cfg.get("enabled", True):
        phonon = build_phonon(config["phonon"])
        return {
            "phonon": phonon,
            "field": None,
            "Omega_R": None,
            "phonon_only": True,
        }

    field = build_cavity(cavity_cfg, config.get("phonon", {}).get("dimension"))

    phonon = build_phonon(config["phonon"], dimension=field.box_dim)

    if "Omega_R" in config:
        omega_r = float(config["Omega_R"])
        print(f"[coupling] Omega_R (input, a.u.) = {omega_r:.12g}")
    elif "coupling_strength_cm" in config:
        coupling_strength = float(CONST.convert_wavenumber(config["coupling_strength_cm"]))
        mean_mass = float(np.mean(np.asarray(phonon.masses, dtype=np.float64)))
        omega_r = float(coupling_strength * np.sqrt(mean_mass) / np.sqrt(phonon.N))
        print(
            "[coupling] "
            f"coupling_strength_cm = {float(config['coupling_strength_cm']):.12g}, "
            f"coupling_strength_au = {coupling_strength:.12g}, "
            f"mean_mass_au = {mean_mass:.12g}, "
            f"N = {phonon.N}, "
            f"Omega_R = {omega_r:.12g}, {to_cm(omega_r):.12g}"
        )
    else:
        raise ValueError(
            "Provide either Omega_R or coupling_strength_cm for coupled phonon-cavity calculations."
        )

    return {
        "phonon": phonon,
        "field": field,
        "Omega_R": omega_r,
        "phonon_only": False,
    }


def build_hessian(system, hessian_kind, nthreads=None):
    phonon = system["phonon"]

    if system["phonon_only"]:
        return phonon.generate_hessian(return_operator=(hessian_kind == "operator"))

    Omega_R = system["Omega_R"]

    field = system["field"]
    if hessian_kind == "matrix":
        return POL.construct_hessian_matrix(
            matter=phonon,
            field=field,
            Omega_R=Omega_R,
        )

    if hessian_kind == "operator":
        import core.polariton_hessian_operator as PHO

        return PHO.PolaritonHessianOperator(
            matter=phonon,
            field=field,
            coupling_strength=Omega_R,
            nthreads=nthreads,
        )

    raise ValueError(f"Unsupported hessian kind: {hessian_kind}")


def hessian_dimension(hessian, system):
    if isinstance(hessian, np.ndarray):
        return hessian.shape[0]
    if hasattr(hessian, "full_size"):
        return hessian.full_size()
    if hasattr(hessian, "N"):
        return 2 * hessian.N
    if system["phonon_only"]:
        return 2 * system["phonon"].N
    return 2 * (system["phonon"].N + system["field"].N_photon)


def dense_hessian_matrix(hessian, system):
    if isinstance(hessian, np.ndarray):
        return hessian
    if hasattr(hessian, "__call__"):
        return np.asarray(hessian(), dtype=np.float64)
    raise TypeError(
        "This path requires a dense Hessian matrix. "
        "Set hessian.kind to 'matrix' for KPM, symplectic diagonalization, "
        "or Hessian matrix export."
    )


def build_projector(system, dim, projection, use_operator):
    if projection == "all":
        if use_operator:
            import core.polariton_hessian_operator as PHO

            return PHO.UnityProjector()
        return np.eye(dim, dtype=np.float64)

    if system["phonon_only"]:
        if use_operator:
            import core.polariton_hessian_operator as PHO

            return PHO.UnityProjector()
        return np.eye(dim, dtype=np.float64)

    n_matter = system["phonon"].N
    n_photon = system["field"].N_photon

    if use_operator:
        import core.polariton_hessian_operator as PHO

        if projection == "photon":
            indices = np.arange(n_matter, n_matter + n_photon)
        elif projection == "phonon":
            indices = np.arange(0, n_matter)
        else:
            raise ValueError(f"Unsupported projection: {projection}")

        return PHO.PhotonProjector(photon_indices=indices, K_dim=dim)

    if projection == "photon":
        return POL.get_projector(N_matter=n_matter, N_photon=n_photon, project_photon=True)
    if projection == "phonon":
        return POL.get_projector(N_matter=n_matter, N_photon=n_photon, project_photon=False)
    raise ValueError(f"Unsupported projection: {projection}")


def get_kpm_projections(system, projection):
    if system["phonon_only"]:
        return ["all"]
    if projection == "both":
        return ["photon", "phonon"]
    if projection == "all":
        return ["all"]
    return [projection]


def run_kpm(hessian, system, cfg):
    start = time.time()

    if cfg.get("hessian_kind", "matrix") == "operator":
        raise ValueError(
            "OriginalKPM, DenseFastKPM, and HopfieldKPM require a dense Hessian matrix. "
            "Set tasks.kpm to use hessian.kind = 'matrix'."
        )

    projections = get_kpm_projections(system, cfg.get("projection", "both"))
    dim = hessian_dimension(hessian, system)

    use_fast_kpm = bool(cfg.get("fast_kpm", False))
    approx_sqrtK = cfg.get("approx_sqrtK", False)
    lanczos_deg = int(cfg.get("lanczos_deg", 100))

    if use_fast_kpm and approx_sqrtK:
        raise ValueError(
            "tasks.kpm.fast_kpm and tasks.kpm.approx_sqrtK are mutually exclusive. "
            "Select only one KPM implementation."
        )

    probe_type = str(cfg.get("probe_type", "hutchinson"))
    random_seed = int(cfg.get("random_seed", 1))
    hessian_matrix = dense_hessian_matrix(hessian, system)

    result = {
        "num_moment": int(cfg["num_moment"]),
        "num_probes": int(cfg["num_probes"]),
        "runtime": {},
        "projections": {},
    }

    init_runtime = 0.0
    solve_runtime = 0.0

    for projection in projections:
        proj_start = time.time()
        projector = build_projector(system, dim, projection, use_operator=False)
        if use_fast_kpm:
            kpm = DenseFastKPM(
                seed=random_seed,
                nvecs=int(cfg["num_probes"]),
                K=hessian_matrix,
                K_dim=hessian_matrix.shape[0],
                Pi=projector,
                pad=float(cfg.get("pad", 1.05)),
                probe_type=probe_type,
            )
        elif approx_sqrtK:
            kpm = HopfieldKPM(
                random_seed=random_seed,
                nvecs=int(cfg["num_probes"]),
                K=hessian_matrix,
                K_dim=hessian_matrix.shape[0],
                Pi=projector,
                pad=float(cfg.get("pad", 1.05)),
                sqrtK_approx=LanczosApproxSqrtMatrix,
                kwargs={"lanczos_deg":lanczos_deg}
            )
        else:
            kpm = OriginalKPM(
                seed=random_seed,
                nvecs=int(cfg["num_probes"]),
                K=hessian_matrix,
                K_dim=hessian_matrix.shape[0],
                Pi=projector,
                pad=float(cfg.get("pad", 1.05)),
                probe_type=probe_type,
            )
        init_runtime += time.time() - proj_start

        solve_start = time.time()
        if approx_sqrtK and not use_fast_kpm:
            moment = kpm.compute_moment(int(cfg["num_moment"]))
            kpm_result = construct_hopfield_approximator(
                moment=moment,
                grid_size=int(cfg.get("grid_size", 2000)),
                Hw_scalar=kpm.Hw_scalar,
                Emax=kpm.Emax,
            )
        else:
            kpm_result = kpm(max_moment=int(cfg["num_moment"]))
        solve_runtime += time.time() - solve_start

        kpm_result.runtime = {
            "init_runtime": init_runtime,
            "kpm_runtime": solve_runtime,
        }
        result["projections"][projection] = kpm_result

    result["runtime"]["init_runtime"] = init_runtime
    result["runtime"]["kpm_runtime"] = solve_runtime
    result["runtime"]["total_runtime"] = time.time() - start
    result["used_fast_kpm"] = use_fast_kpm
    result["used_hopfield_kpm"] = bool(approx_sqrtK and not use_fast_kpm)
    result["probe_type"] = probe_type
    result["config"] = {
        "num_moment": int(cfg["num_moment"]),
        "num_probes": int(cfg["num_probes"]),
        "pad": float(cfg.get("pad", 1.05)),
        "probe_type": probe_type,
        "random_seed": random_seed,
        "fast_kpm": use_fast_kpm,
        "approx_sqrtK": bool(approx_sqrtK),
        "lanczos_deg": lanczos_deg,
        "hessian_kind": cfg.get("hessian_kind", "matrix"),
    }

    return result


def run_symplectic(hessian, system, cfg):
    hessian_matrix = dense_hessian_matrix(hessian, system)

    start = time.time()
    D, S = SYM.full_williamson(hessian_matrix)
    runtime = time.time() - start

    pol_freq = np.diag(D)[: D.shape[0] // 2]
    sort_idx = np.argsort(pol_freq)

    result = {
        "runtime": runtime,
        "freq_au": pol_freq[sort_idx],
        "freq_cm": CONST.to_cm(pol_freq)[sort_idx],
        "config": {
            "save_mode_content": bool(cfg.get("save_mode_content", False)),
        },
    }

    if not system["phonon_only"]:
        mode_content = SYM.get_mode_content(hessian_matrix, S)
        n_matter = system["phonon"].N
        n_photon = system["field"].N_photon
        photon_content = np.sum(
            mode_content[:, n_matter : n_matter + n_photon],
            axis=1,
        )
        result["photon_content"] = photon_content[sort_idx]

        if cfg.get("save_mode_content", False):
            result["mode_content"] = np.round(mode_content.real, decimals=5)

    elif cfg.get("save_mode_content", False):
        mode_content = SYM.get_mode_content(hessian_matrix, S)
        result["mode_content"] = np.round(mode_content.real, decimals=5)

    return result


def write_pickle(path, payload):
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def output_path_for_seed(path, random_seed, multi_seed):
    if not multi_seed:
        return path
    return path.with_name(f"{path.stem}_{int(random_seed)}{path.suffix}")


def normalized_physical_config(config):
    data = json.loads(json.dumps(config))
    for key in ("output_dir", "tasks", "save_system_pickle", "save_hessian_matrix", "hessian"):
        data.pop(key, None)
    return data


def kpm_output_filename(cfg):
    if bool(cfg.get("fast_kpm", False)):
        return "kpm_fast.pkl"
    if bool(cfg.get("approx_sqrtK", False)):
        return "kpm_lanczos.pkl"
    return "kpm.pkl"


def symplectic_output_filename(cfg):
    return "symplectic.pkl"


def normalized_kpm_config(cfg):
    if not cfg:
        return None

    return {
        "num_moment": int(cfg["num_moment"]),
        "num_probes": int(cfg["num_probes"]),
        "pad": float(cfg.get("pad", 1.05)),
        "probe_type": str(cfg.get("probe_type", "hutchinson")),
        "random_seed": int(cfg.get("random_seed", 1)),
        "fast_kpm": bool(cfg.get("fast_kpm", False)),
        "approx_sqrtK": bool(cfg.get("approx_sqrtK", False)),
        "lanczos_deg": int(cfg.get("lanczos_deg", 100)),
        "hessian_kind": cfg.get("hessian_kind", "matrix"),
    }


def normalized_symplectic_config(cfg):
    if not cfg:
        return None
    return {
        "save_mode_content": bool(cfg.get("save_mode_content", False)),
    }


def normalized_kpm_input_consistency(config):
    tasks = config.get("tasks", {})
    kpm_cfg = tasks.get("kpm", {})
    if not kpm_cfg.get("enabled", False):
        return None

    return {
        "num_moment": int(kpm_cfg["num_moment"]),
        "num_probes": int(kpm_cfg["num_probes"]),
    }


def ensure_same_input_system(existing_input_path, config):
    existing_config = load_config(existing_input_path)
    if normalized_physical_config(existing_config) != normalized_physical_config(config):
        raise ValueError(
            "Existing input JSON in the output directory describes a different physical system: "
            f"{existing_input_path}"
        )

    if normalized_kpm_input_consistency(existing_config) != normalized_kpm_input_consistency(config):
        raise ValueError(
            "Existing input JSON in the output directory has different KPM num_moment or num_probes: "
            f"{existing_input_path}"
        )

    return existing_config


def merge_kpm_results(existing_result, new_result):
    merged = dict(existing_result)
    merged_projections = dict(existing_result.get("projections", {}))
    merged_projections.update(new_result.get("projections", {}))
    merged["projections"] = merged_projections

    merged["num_moment"] = new_result.get("num_moment", existing_result.get("num_moment"))
    merged["num_probes"] = new_result.get("num_probes", existing_result.get("num_probes"))
    merged["used_fast_kpm"] = new_result.get("used_fast_kpm", existing_result.get("used_fast_kpm"))
    merged["used_hopfield_kpm"] = new_result.get(
        "used_hopfield_kpm", existing_result.get("used_hopfield_kpm")
    )
    merged["probe_type"] = new_result.get("probe_type", existing_result.get("probe_type"))
    merged["config"] = new_result.get("config", existing_result.get("config"))

    existing_runtime = existing_result.get("runtime", {})
    new_runtime = new_result.get("runtime", {})
    merged["runtime"] = {
        "init_runtime": float(existing_runtime.get("init_runtime", 0.0))
        + float(new_runtime.get("init_runtime", 0.0)),
        "kpm_runtime": float(existing_runtime.get("kpm_runtime", 0.0))
        + float(new_runtime.get("kpm_runtime", 0.0)),
        "total_runtime": float(existing_runtime.get("total_runtime", 0.0))
        + float(new_runtime.get("total_runtime", 0.0)),
    }

    return merged


def plan_outputs(
    input_path,
    out_dir,
    config,
    system,
    phonon_random_seed,
    multi_seed,
    input_config_for_consistency,
):
    tasks = config.get("tasks", {})
    copied_input_path = out_dir / input_path.name

    if copied_input_path.exists():
        ensure_same_input_system(copied_input_path, input_config_for_consistency)

    plan = {
        "copy_input": True,
        "write_system_pickle": bool(config.get("save_system_pickle", False)),
        "write_hessian_pickle": bool(config.get("save_hessian_matrix", False)),
        "run_symplectic": False,
        "run_kpm": False,
        "kpm_existing_result": None,
        "kpm_cfg": None,
        "completed_outputs": [],
    }

    system_path = output_path_for_seed(out_dir / "system.pkl", phonon_random_seed, multi_seed)
    if plan["write_system_pickle"] and system_path.exists():
        plan["write_system_pickle"] = False
        plan["completed_outputs"].append(system_path)

    hessian_path = output_path_for_seed(out_dir / "hessian.pkl", phonon_random_seed, multi_seed)
    if plan["write_hessian_pickle"] and hessian_path.exists():
        plan["write_hessian_pickle"] = False
        plan["completed_outputs"].append(hessian_path)

    symplectic_cfg = tasks.get("symplectic", {})
    symplectic_path = output_path_for_seed(
        out_dir / symplectic_output_filename(symplectic_cfg),
        phonon_random_seed,
        multi_seed,
    )
    if symplectic_cfg.get("enabled", False):
        if symplectic_path.exists():
            existing_result = load_pickle(symplectic_path)
            existing_symplectic_cfg = existing_result.get("config")
            current_symplectic_cfg = normalized_symplectic_config(symplectic_cfg)
            if (
                existing_symplectic_cfg is not None
                and existing_symplectic_cfg != current_symplectic_cfg
            ):
                raise ValueError(
                    f"Existing symplectic output in {symplectic_path} was generated with a different task configuration."
                )
            plan["completed_outputs"].append(symplectic_path)
        else:
            plan["run_symplectic"] = True

    kpm_cfg = tasks.get("kpm", {})
    if kpm_cfg.get("enabled", False):
        kpm_path = output_path_for_seed(
            out_dir / kpm_output_filename(kpm_cfg),
            phonon_random_seed,
            multi_seed,
        )
        requested_projections = get_kpm_projections(system, kpm_cfg.get("projection", "both"))
        missing_projections = list(requested_projections)
        existing_result = None
        current_kpm_cfg = dict(kpm_cfg)
        current_kpm_cfg["hessian_kind"] = config.get("hessian", {}).get("kind", "matrix")

        if kpm_path.exists():
            existing_result = load_pickle(kpm_path)
            existing_kpm_cfg = existing_result.get("config")
            if (
                existing_kpm_cfg is not None
                and existing_kpm_cfg != normalized_kpm_config(current_kpm_cfg)
            ):
                raise ValueError(
                    f"Existing KPM output in {kpm_path} was generated with a different task configuration."
                )

            completed_projections = set(existing_result.get("projections", {}))
            missing_projections = [
                projection
                for projection in requested_projections
                if projection not in completed_projections
            ]

            if not missing_projections:
                plan["completed_outputs"].append(kpm_path)

        if missing_projections:
            plan["run_kpm"] = True
            plan["kpm_existing_result"] = existing_result
            plan["kpm_cfg"] = dict(kpm_cfg)
            if len(missing_projections) == 1:
                plan["kpm_cfg"]["projection"] = missing_projections[0]
            elif set(missing_projections) == {"photon", "phonon"}:
                plan["kpm_cfg"]["projection"] = "both"
            else:
                plan["kpm_cfg"]["projection"] = missing_projections[0]

    return plan


def execute_single_seed(input_path, out_dir, config, input_config, random_seed, multi_seed, force):
    system = build_system(config)
    if force:
        plan = {
            "copy_input": True,
            "write_system_pickle": bool(config.get("save_system_pickle", False)),
            "write_hessian_pickle": bool(config.get("save_hessian_matrix", False)),
            "run_kpm": bool(config.get("tasks", {}).get("kpm", {}).get("enabled", False)),
            "run_symplectic": bool(config.get("tasks", {}).get("symplectic", {}).get("enabled", False)),
            "kpm_existing_result": None,
            "kpm_cfg": dict(config.get("tasks", {}).get("kpm", {})),
            "completed_outputs": [],
        }
    else:
        plan = plan_outputs(
            input_path,
            out_dir,
            config,
            system,
            random_seed,
            multi_seed,
            input_config,
        )

    if plan["completed_outputs"]:
        completed_str = ", ".join(str(path) for path in plan["completed_outputs"])
        print(f"[seed={random_seed}] Skipping existing output file(s): {completed_str}")

    if plan["copy_input"]:
        shutil.copy2(input_path, out_dir / input_path.name)

    if not (
        plan["write_system_pickle"]
        or plan["write_hessian_pickle"]
        or plan["run_kpm"]
        or plan["run_symplectic"]
    ):
        print(f"[seed={random_seed}] All requested outputs already exist.")
        return

    hessian_kind = config.get("hessian", {}).get("kind", "matrix")
    hessian = None

    if plan["write_hessian_pickle"] or plan["run_kpm"] or plan["run_symplectic"]:
        hessian = build_hessian(
            system,
            hessian_kind=hessian_kind,
            nthreads=config.get("hessian", {}).get("nthreads"),
        )

    if plan["write_system_pickle"]:
        system_path = output_path_for_seed(out_dir / "system.pkl", random_seed, multi_seed)
        write_pickle(system_path, system)
        print(f"[seed={random_seed}] System written to", system_path)

    if plan["write_hessian_pickle"]:
        hessian_path = output_path_for_seed(out_dir / "hessian.pkl", random_seed, multi_seed)
        write_pickle(hessian_path, dense_hessian_matrix(hessian, system))
        print(f"[seed={random_seed}] Hessian written to", hessian_path)

    if plan["run_kpm"]:
        kpm_cfg = dict(plan["kpm_cfg"])
        kpm_cfg["hessian_kind"] = hessian_kind
        kpm_path = output_path_for_seed(out_dir / kpm_output_filename(kpm_cfg), random_seed, multi_seed)
        result = run_kpm(hessian, system, kpm_cfg)
        if plan["kpm_existing_result"] is not None:
            result = merge_kpm_results(plan["kpm_existing_result"], result)
        write_pickle(kpm_path, result)
        print(f"[seed={random_seed}] KPM written to", kpm_path)

    if plan["run_symplectic"]:
        symplectic_path = output_path_for_seed(
            out_dir / symplectic_output_filename(config["tasks"]["symplectic"]),
            random_seed,
            multi_seed,
        )
        result = run_symplectic(hessian, system, config["tasks"]["symplectic"])
        write_pickle(symplectic_path, result)
        print(f"[seed={random_seed}] Symplectic result written to", symplectic_path)


def main():
    args = parse_args()
    input_path = Path(args.input).resolve()
    config = load_config(input_path)

    out_dir = Path(config.get("output_dir", input_path.with_suffix("").name)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    phonon_random_seeds = get_phonon_random_seeds(config)
    multi_seed = len(phonon_random_seeds) > 1

    for random_seed in phonon_random_seeds:
        seed_config = config_for_phonon_seed(config, random_seed)
        execute_single_seed(
            input_path=input_path,
            out_dir=out_dir,
            config=seed_config,
            input_config=config,
            random_seed=random_seed,
            multi_seed=multi_seed,
            force=args.force,
        )


if __name__ == "__main__":
    main()
