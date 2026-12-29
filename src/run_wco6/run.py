import argparse
import platform
import resource
import sys
import threading
import time
from pathlib import Path
from contextlib import nullcontext

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from run_wco6.gpu_memory import PeakGPUMemoryMonitor
DEFAULT_OUTPUT_DIR = REPO_ROOT.parent / "SYMP_KPM_PRODUCTION_DATA" / "datadump"
DEFAULT_NUFFT_EPS = 1e-5

import numpy as np

from catalog import ResultEntry, source_identity

import core.constant as CONST

from core.field2D import FabryPerotCavity
from core.hessian import HessianDenseCoupling, HessianNUFFTCoupling
from core.hkpm import LanczosHKPM
from core.molecules import EnsembleYzWCO6
from core.projector import IndicesProjector, OperatorProjector
from core.precision import resolve_precision
from core.symplectic import full_williamson_optimized, get_mode_content, symplecticJ


"""
Script for running W(CO)6 / W(13CO)6 cavity projected density-of-states
calculations.  By default, output pickles are written to
``<repo>/SYMP_KPM_PRODUCTION_DATA/datadump`` with a readable prefix and configuration hash.
``--output`` selects a directory; a .pkl path supplies a filename prefix.
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Run W(CO)6 cavity DOS calculations.")

    parser.add_argument("--output", "-O", type=str, default="",
                        help="Output directory, or .pkl filename prefix (a configuration hash is appended).")
    parser.add_argument("--study", help="Searchable study label; does not affect configuration identity.")
    parser.add_argument("--label", help="Searchable run label, e.g. control or high_nvecs.")
    parser.add_argument(
        "--force", "-F",
        action="store_true",
        help="Replace the result for this exact configuration only.",
    )

    parser.add_argument(
        "--method", "-m",
        required=True,
        choices=["symplectic", "lanczos-dense", "lanczos-fft"],
        help="Calculation method.",
    )
    parser.add_argument(
        "--backend",
        choices=["numpy", "cupy"],
        default="numpy",
        help="Execution backend for Lanczos HKPM recurrence. GPU support is only for lanczos-fft.",
    )
    parser.add_argument(
        "--precision",
        choices=["single", "double"],
        default="double",
        help="Numerical precision used by fields, Hessians, and solvers.",
    )
    parser.add_argument(
        "--N-yz", "--n-yz", "-N",
        dest="N_yz",
        type=int,
        required=True,
        help=(
            "Positive ky/kz integer-index extent. Indices run symmetrically "
            "from -(N_yz - 1) through N_yz - 1."
        ),
    )
    parser.add_argument(
        "--composition", "-c",
        nargs=2,
        type=int,
        metavar=("N_WCO6", "N_W13CO6"),
        help=(
            "Number of W(CO)6 and W(13CO)6 molecules. If omitted, both counts "
            "are calculated from the trimmed k-vector count and --dipole-kvec-ratio."
        ),
    )
    parser.add_argument(
        "--dipole-kvec-ratio", "-r",
        type=float,
        default=1.0,
        help="Ratio used when deriving molecule counts from the trimmed k-vector count.",
    )
    parser.add_argument("--seed", "-s", type=int, required=True)
    parser.add_argument(
        "--dipole-moment",
        type=float,
        default=1.0,
        help="Transition dipole magnitude passed to EnsembleYzWCO6.",
    )
    parser.add_argument(
        "--frequency-disorder-std-cm",
        type=float,
        default=0.0,
        help=(
            "Standard deviation in cm^-1 for molecule-level normal frequency "
            "disorder. The default 0 keeps bare molecular frequencies."
        ),
    )
    parser.add_argument(
        "--x-coordinate",
        type=float,
        default=None,
        help="Fixed x coordinate of the molecular plane. Defaults to Lx / 2.",
    )

    parser.add_argument(
        "--coupling-strength-cm", "-g",
        type=float,
        required=True,
        help="Light-matter coupling strength in cm^-1.",
    )
    parser.add_argument(
        "--field-freq", "-ff",
        type=float,
        default=1930.0,
        help="Lower/base cavity frequency in cm^-1, used to set Lx.",
    )
    parser.add_argument(
        "--max-field-freq",
        type=float,
        default=3000.0,
        help="Upper generated-grid cavity frequency in cm^-1, used to set the y/z box length.",
    )
    parser.add_argument(
        "--cavity-freq-cutoff",
        type=float,
        default=None,
        help=(
            "Maximum retained cavity frequency in cm^-1. Defaults to --max-field-freq. "
            "Modes at or above this frequency are trimmed before molecule counts are derived."
        ),
    )
    parser.add_argument(
        "--kx-index",
        type=int,
        default=1,
        help="Standing-wave x mode index, with kx = index * pi / Lx.",
    )
    parser.add_argument(
        "--positive-k-components",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Keep only transverse modes with positive ky and kz integer "
            "components. Disabled by default."
        ),
    )
    parser.add_argument(
        "--ignore-V",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use unit mode-volume normalization.",
    )
    parser.add_argument(
        "--nufft-eps",
        type=float,
        default=DEFAULT_NUFFT_EPS,
        help="Requested FINUFFT/cuFINUFFT tolerance for cavity coupling contractions.",
    )

    parser.add_argument("--kpm-moments", type=int, default=5000)
    parser.add_argument("--nvecs", type=int, default=16)
    parser.add_argument(
        "--sqrt-lanczos-process",
        choices=["batch", "single"],
        default="batch",
        help=(
            "How LanczosApproxSqrtMatrix applies sqrt(K) to HKPM probes. "
            "'batch' is faster but stores all probe Krylov bases at once; "
            "'single' processes one probe at a time to reduce memory."
        ),
    )
    parser.add_argument(
        "--full-mode-content",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "For --method symplectic, include the full mode-content matrix in "
            "the output pickle. Disabled by default because the matrix can be large."
        ),
    )

    return parser.parse_args()


def peak_rss_mb():
    """Return the process-lifetime RSS high-water mark in MiB."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return rss / 1024**2
    return rss / 1024


def current_rss_mb():
    """Return current resident memory in MiB on Linux.

    ``ru_maxrss`` cannot be reset at the start of a calculation phase. Reading
    ``/proc/self/statm`` lets :class:`PeakRSSMonitor` measure a new high-water
    mark after Hessian construction without retaining an earlier DSE peak.
    """
    try:
        resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
    except (OSError, IndexError, ValueError):
        return peak_rss_mb()
    return resident_pages * resource.getpagesize() / 1024**2


class PeakRSSMonitor:
    """Sample current RSS and retain the peak over an explicit time window."""

    def __init__(self, interval=0.01):
        self.interval = float(interval)
        self.peak_mb = None
        self._stop_event = threading.Event()
        self._thread = None

    def _sample(self):
        rss_mb = current_rss_mb()
        if self.peak_mb is None or rss_mb > self.peak_mb:
            self.peak_mb = rss_mb

    def _run(self):
        while not self._stop_event.wait(self.interval):
            self._sample()

    def __enter__(self):
        self._stop_event.clear()
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()


def _record_peak_rss(result, peak_mb=None):
    if peak_mb is None:
        peak_mb = peak_rss_mb()
    if hasattr(result, "metadata"):
        result.metadata["peak_rss_mb"] = peak_mb
    else:
        result.setdefault("metadata", {})["peak_rss_mb"] = peak_mb
    print(f"Peak RSS: {peak_mb:.1f} MB")
    return result


def _composition_tuple(args):
    if args.composition is None:
        composition = _composition_from_kvectors(args)
    else:
        composition = tuple(int(value) for value in args.composition)
    if len(composition) != 2 or min(composition) < 0 or sum(composition) < 1:
        raise ValueError("--composition must contain two non-negative counts with nonzero total")
    return composition


def _frequency_cutoff(args):
    cutoff = getattr(args, "cavity_freq_cutoff", None)
    return args.max_field_freq if cutoff is None else cutoff


def _nufft_eps(args):
    return getattr(args, "nufft_eps", DEFAULT_NUFFT_EPS)


def _field_layout(args):
    real_dtype = resolve_precision(
        getattr(args, "precision", "double")
    ).real_dtype
    if args.field_freq <= 0:
        raise ValueError("--field-freq must be positive")
    if args.max_field_freq <= args.field_freq:
        raise ValueError("--max-field-freq must be larger than --field-freq")
    if _nufft_eps(args) <= 0:
        raise ValueError("--nufft-eps must be positive")

    cutoff = _frequency_cutoff(args)
    if cutoff <= args.field_freq:
        raise ValueError("--cavity-freq-cutoff must be larger than --field-freq")

    Lx = CONST.calculate_cavity_length(args.field_freq)
    nx = np.array([args.kx_index], dtype=real_dtype)
    kx = nx * np.pi / Lx

    N_yz = args.N_yz
    if N_yz < 1:
        raise ValueError("--N-yz must be positive")
    transverse_indices = range(-(N_yz - 1), N_yz)
    nyz = np.array(
        [[i, j] for j in transverse_indices for i in transverse_indices],
        dtype=real_dtype,
    )
    n_kyz_initial = int(len(nyz))
    positive_k_components = getattr(args, "positive_k_components", False)
    if positive_k_components:
        nyz = nyz[np.all(nyz > 0, axis=1)]
        if len(nyz) == 0:
            raise ValueError(
                "No transverse k-vectors remain after applying "
                "--positive-k-components. Increase --N-yz or disable the option."
            )
    n_kyz_positive_filtered = int(len(nyz))
    max_nyz = np.sqrt(2 * N_yz**2)

    Lyz = CONST.calculate_cavity_Lx(
        args.max_field_freq,
        args.field_freq,
        max_nyz,
    )
    kyz = nyz * 2 * np.pi / Lyz
    k_vectors = FabryPerotCavity._assemble_kvectors(kx, kyz)
    omega_cm = CONST.to_cm(np.linalg.norm(k_vectors, axis=1) * CONST.c)
    keep = omega_cm < cutoff
    if not np.any(keep):
        raise ValueError(
            "No cavity k-vectors remain after applying --cavity-freq-cutoff. "
            "Increase the cutoff or adjust the generated grid."
        )

    return {
        "Lx": Lx,
        "Lyz": Lyz,
        "kx": kx,
        "kyz": kyz[keep],
        "k_vectors": k_vectors[keep],
        "omega_cm": omega_cm[keep],
        "n_kyz_initial": n_kyz_initial,
        "n_kyz": int(np.count_nonzero(keep)),
        "positive_k_components": positive_k_components,
        "n_kyz_positive_filtered": n_kyz_positive_filtered,
        "N_yz": N_yz,
        "cavity_freq_cutoff": cutoff,
    }


def _composition_from_kvectors(args):
    if getattr(args, "dipole_kvec_ratio", 1.0) <= 0:
        raise ValueError("--dipole-kvec-ratio must be positive")
    n_each = int(_field_layout(args)["n_kyz"] * 1 / 3 * getattr(args, "dipole_kvec_ratio", 1.0))
    if n_each < 1:
        raise ValueError(
            "Derived molecule count is zero. Increase --N-yz, increase "
            "--cavity-freq-cutoff, or increase --dipole-kvec-ratio."
        )
    return (n_each, n_each)


def _result_config(args, observable="ldos"):
    """Resolve defaults before hashing; keep output locations and labels out of identity."""
    layout = _field_layout(args)
    config = {
        key: value for key, value in vars(args).items()
        if key not in {"output", "force", "study", "label"}
    }
    config.update({
        "schema_version": 1,
        "system": "wco6",
        "observable": observable,
        "composition": list(_composition_tuple(args)),
        "cavity_freq_cutoff": float(layout["cavity_freq_cutoff"]),
        "x_coordinate": float(layout["Lx"] / 2 if args.x_coordinate is None else args.x_coordinate),
        "Lx": float(layout["Lx"]),
        "Lyz": float(layout["Lyz"]),
        "n_kyz": int(layout["n_kyz"]),
        "source": source_identity(REPO_ROOT),
    })
    # The ratio only determines the population when --composition is omitted.
    config.pop("dipole_kvec_ratio", None)
    config["moments"] = config.pop("kpm_moments")
    if observable == "ipr":
        max_moment = config.pop("max_moment")
        if max_moment is not None:
            config["moments"] = max_moment
    return config


def _catalog_entry(args, observable="ldos"):
    return ResultEntry(
        args.output or DEFAULT_OUTPUT_DIR, _result_config(args, observable),
        study=getattr(args, "study", None), label=getattr(args, "label", None),
    )


def _process_field_parameters(args):
    if args.kx_index < 1:
        raise ValueError("--kx-index must be positive")

    layout = _field_layout(args)

    precision = resolve_precision(getattr(args, "precision", "double"))
    return {
        "Lx": layout["Lx"],
        "Ly": layout["Lyz"],
        "Lz": layout["Lyz"],
        "kx": layout["kx"],
        "kyz": layout["kyz"],
        "ignore_V": args.ignore_V,
        "nufft_eps": _nufft_eps(args),
        "dtype": precision.complex_dtype,
    }


def _process_molecule_parameters(args, Lx, Ly, Lz):
    precision = resolve_precision(getattr(args, "precision", "double"))
    return {
        "dimensions": np.array([Lx, Ly, Lz], dtype=precision.real_dtype),
        "compositions": np.array(_composition_tuple(args), dtype=int),
        "x_coordinate": args.x_coordinate,
        "dipole_moment": args.dipole_moment,
        "frequency_disorder_std_cm": getattr(
            args,
            "frequency_disorder_std_cm",
            0.0,
        ),
        "random_seed": args.seed,
        "dtype": precision.complex_dtype,
    }


def _construct_matter(molecule_parameters):
    return EnsembleYzWCO6(**molecule_parameters)


def _construct_field(field_parameters, backend="numpy"):
    field_parameters = dict(field_parameters)
    field_parameters["backend"] = backend
    return FabryPerotCavity(**field_parameters)


def _construct_system(args):
    field_params = _process_field_parameters(args)
    molecule_params = _process_molecule_parameters(
        args,
        Lx=field_params["Lx"],
        Ly=field_params["Ly"],
        Lz=field_params["Lz"],
    )

    field = _construct_field(field_params, backend="numpy")
    field_gpu = None
    if args.backend == "cupy":
        field_gpu = _construct_field(field_params, backend="cupy")
    matter = _construct_matter(molecule_params)
    return matter, field, field_gpu


def _resolve_coupling_strength(matter, rabi_splitting_cm):
    """Resolve a shared per-species Rabi splitting into microscopic ``g``.

    Each molecular species is normalized by its own number of dipole-active
    coordinates.  Both species therefore have the requested collective Rabi
    splitting, while their microscopic coupling strengths differ with mass.
    """
    oscillator_species = np.repeat(np.asarray(matter.molecule_species), 3)
    if oscillator_species.shape != (len(matter),):
        raise ValueError("oscillator species labels do not match the matter dimension")

    real_dtype = getattr(matter, "real_dtype", np.dtype(np.float64))
    coupling = np.empty(len(matter), dtype=real_dtype)
    for species_index in np.unique(oscillator_species):
        mask = oscillator_species == species_index
        coupling[mask] = CONST.compute_coupling_strength(
            rabi_splitting_cm,
            N=int(np.count_nonzero(mask)),
            masses=np.asarray(matter.masses[mask], dtype=real_dtype),
            frequencies_au=np.asarray(matter.frequencies[mask], dtype=real_dtype),
        )
    return coupling


def _construct_hessian(method, matter, field, g, backend="numpy", dtype=np.complex128):
    """Construct a Hessian from microscopic coupling strength ``g`` in a.u."""
    if method == "lanczos-dense":
        if backend != "numpy":
            raise ValueError("lanczos-dense is CPU-only; use --backend numpy")
        return HessianDenseCoupling(
            phonon=matter,
            field=field,
            coupling_strength=g,
            dtype=dtype,
        )
    if method == "lanczos-fft":
        return HessianNUFFTCoupling(
            phonon=matter,
            field=field,
            coupling_strength=g,
            backend=backend,
            dtype=dtype,
        )
    raise ValueError(f"Unsupported HKPM method: {method}")


def _as_numpy_hkpm_result(kpm_result):
    try:
        import cupy as cp
    except ImportError:
        return kpm_result

    if isinstance(kpm_result.moments, cp.ndarray):
        kpm_result.moments = cp.asnumpy(kpm_result.moments)
    return kpm_result


def _shape_of(value):
    if value is None:
        return None
    shape = getattr(value, "shape", None)
    if shape is None:
        try:
            return (len(value),)
        except TypeError:
            return None
    return tuple(int(dim) for dim in shape)


def _hkpm_metadata(args, matter, field, H_operator, projector, J):
    if isinstance(projector, list):
        projector_types = [type(Pi).__name__ for Pi in projector]
    else:
        projector_types = type(projector).__name__
    layout = _field_layout(args)

    return {
        "system": "wco6",
        "backend": args.backend,
        "precision": getattr(args, "precision", "double"),
        "method": args.method,
        "H_shape": tuple(int(dim) for dim in H_operator.shape),
        "H_type": type(H_operator).__name__,
        "J_type": type(J).__name__,
        "projector_type": projector_types,
        "field_N_photon": getattr(field, "N_photon", None),
        "field_k_vectors": np.asarray(getattr(field, "k_vectors", layout["k_vectors"])),
        "field_k": np.asarray(getattr(field, "k", np.linalg.norm(layout["k_vectors"], axis=1))),
        "field_omega_cm": np.asarray(CONST.to_cm(getattr(field, "omega", CONST.convert_wavenumber(layout["omega_cm"])))),
        "field_k_vectors_shape": _shape_of(getattr(field, "k_vectors", None)),
        "field_k_shape": _shape_of(getattr(field, "k", None)),
        "field_freq": args.field_freq,
        "max_field_freq": args.max_field_freq,
        "cavity_freq_cutoff": layout["cavity_freq_cutoff"],
        "nufft_eps": _nufft_eps(args),
        "N_yz": layout["N_yz"],
        "n_kyz_initial": layout["n_kyz_initial"],
        "positive_k_components": layout["positive_k_components"],
        "n_kyz_positive_filtered": layout["n_kyz_positive_filtered"],
        "n_kyz": layout["n_kyz"],
        "dipole_kvec_ratio": getattr(args, "dipole_kvec_ratio", None),
        "field_dim": 2,
        "kx_index": args.kx_index,
        "composition": _composition_tuple(args),
        "matter_N": len(matter),
        "matter_R_shape": _shape_of(getattr(matter, "R", None)),
        "dipole_moment": args.dipole_moment,
        "frequency_disorder_std_cm": getattr(
            args,
            "frequency_disorder_std_cm",
            0.0,
        ),
        "frequency_offsets_cm": np.asarray(
            getattr(matter, "frequency_offsets_cm", [])
        ),
        "molecule_frequencies_cm": np.asarray(
            getattr(matter, "molecule_frequencies_cm", [])
        ),
        "kpm_moments": args.kpm_moments,
        "nvecs": args.nvecs,
        "sqrt_lanczos_process": args.sqrt_lanczos_process,
        "seed": args.seed,
        "coupling_strength_cm": args.coupling_strength_cm,
    }


def _symplectic_metadata(args, matter, field):
    layout = _field_layout(args)
    return {
        "system": "wco6",
        "backend": "numpy",
        "precision": getattr(args, "precision", "double"),
        "method": args.method,
        "field_N_photon": getattr(field, "N_photon", None),
        "field_k_vectors": np.asarray(getattr(field, "k_vectors", layout["k_vectors"])),
        "field_k": np.asarray(getattr(field, "k", np.linalg.norm(layout["k_vectors"], axis=1))),
        "field_omega_cm": np.asarray(CONST.to_cm(getattr(field, "omega", CONST.convert_wavenumber(layout["omega_cm"])))),
        "field_k_vectors_shape": _shape_of(getattr(field, "k_vectors", None)),
        "field_k_shape": _shape_of(getattr(field, "k", None)),
        "field_freq": args.field_freq,
        "max_field_freq": args.max_field_freq,
        "cavity_freq_cutoff": layout["cavity_freq_cutoff"],
        "nufft_eps": _nufft_eps(args),
        "N_yz": layout["N_yz"],
        "n_kyz_initial": layout["n_kyz_initial"],
        "positive_k_components": layout["positive_k_components"],
        "n_kyz_positive_filtered": layout["n_kyz_positive_filtered"],
        "n_kyz": layout["n_kyz"],
        "dipole_kvec_ratio": getattr(args, "dipole_kvec_ratio", None),
        "field_dim": 2,
        "kx_index": args.kx_index,
        "composition": _composition_tuple(args),
        "matter_N": len(matter),
        "matter_R_shape": _shape_of(getattr(matter, "R", None)),
        "dipole_moment": args.dipole_moment,
        "frequency_disorder_std_cm": getattr(
            args,
            "frequency_disorder_std_cm",
            0.0,
        ),
        "frequency_offsets_cm": np.asarray(
            getattr(matter, "frequency_offsets_cm", [])
        ),
        "molecule_frequencies_cm": np.asarray(
            getattr(matter, "molecule_frequencies_cm", [])
        ),
        "seed": args.seed,
        "coupling_strength_cm": args.coupling_strength_cm,
        "full_mode_content": getattr(args, "full_mode_content", False),
    }


def _construct_hessian_operator(args, matter, field, coupling_strength, field_gpu=None):
    complex_dtype = resolve_precision(
        getattr(args, "precision", "double")
    ).complex_dtype
    if args.backend == "cupy" and args.method != "lanczos-fft":
        raise ValueError("--backend cupy is only supported for --method lanczos-fft")

    if args.backend == "cupy":
        if field_gpu is None:
            raise ValueError("field_gpu is required for --backend cupy")
        return _construct_hessian(
            args.method,
            matter,
            field_gpu,
            coupling_strength,
            backend="cupy",
            dtype=complex_dtype,
        )

    return _construct_hessian(
        args.method,
        matter,
        field,
        coupling_strength,
        backend="numpy",
        dtype=complex_dtype,
    )


def _species_projectors(matter, H_operator, backend="numpy"):
    # attribute molecule_species are indices [ 0 ... 1 ... ]
    # for 0 or 1 are indices of species in the attribute species
    oscillator_species = np.repeat(matter.molecule_species, 3)
    if len(oscillator_species) != H_operator.N_phonon:
        raise ValueError(
            "The molecular species mapping does not match the matter oscillator count"
        )

    projectors = []
    for species_index in range(len(matter.species)):
        # get indices where oscillators' match the species'
        indices = H_operator.phonon_half_indices[
            oscillator_species == species_index
        ]
        projectors.append(
            IndicesProjector(
                dim=H_operator.shape[0],
                indices=indices,
                backend=backend,
                dtype=H_operator.dtype,
            )
        )
    return projectors, list(matter.species)


def _solve_with_hkpm(args, field, matter, H_operator, projector, projector_names, field_gpu=None):
    precision = resolve_precision(getattr(args, "precision", "double"))
    J = symplecticJ(
        N=H_operator.shape[0], dtype=precision.complex_dtype, backend=args.backend
    )

    hkpm_params = {
        "lanczos_deg": 80,
        "lanczos_tol": 1e-5 if precision.name == "single" else 1e-8,
        "lanczos_process": args.sqrt_lanczos_process,
        "power_iteration_param": {"max_iter": 200, "tol": 1e-5},
    }
    lanczos_hkpm = LanczosHKPM(
        hessian=H_operator,
        symplecticJ=J,
        projector=projector,
        projector_names=projector_names,
        backend=args.backend,
        skip_pd_check=True,
        dtype=precision.complex_dtype,
        lanczos_dtype=precision.real_dtype,
        **hkpm_params,
    )

    kpm_result = lanczos_hkpm.compute_moment(
        M=args.kpm_moments,
        nvecs=args.nvecs,
        seed=args.seed,
    )
    kpm_result.metadata = _hkpm_metadata(
        args=args,
        matter=matter,
        field=field_gpu if args.backend == "cupy" else field,
        H_operator=H_operator,
        projector=projector,
        J=J,
    )
    return _as_numpy_hkpm_result(kpm_result)


def _construct_dense_symplectic_hessian(
    matter, field, g, dtype=np.complex128
):
    precision = resolve_precision(dtype)
    H_operator = HessianDenseCoupling(
        phonon=matter,
        field=field,
        coupling_strength=g,
        dtype=precision.complex_dtype,
    )
    H_dense = np.real_if_close(H_operator @ np.eye(H_operator.shape[0]))
    H_dense = np.asarray(H_dense, dtype=precision.real_dtype)
    return H_operator, H_dense


def _solve_with_symplectic(
    matter,
    field,
    g,
    full_mode_content=False,
    dtype=np.complex128,
    H_operator=None,
    H_dense=None,
):
    if (H_operator is None) != (H_dense is None):
        raise ValueError("H_operator and H_dense must be provided together")
    if H_operator is None:
        H_operator, H_dense = _construct_dense_symplectic_hessian(
            matter, field, g, dtype=dtype
        )

    start = time.time()
    D, S = full_williamson_optimized(H_dense)
    runtime = {"diag": time.time() - start}

    N_modes = H_operator.shape[0] // 2
    omega = np.real(np.diag(D)[:N_modes])
    q_photon_slice = slice(
        H_operator.N_phonon,
        H_operator.N_phonon + H_operator.N_photon,
    )
    mode_content = np.real(get_mode_content(H_dense, S))
    result = {
        "omega": omega,
        "photon_weight": np.real(np.sum(mode_content[:, q_photon_slice], axis=1)),
        "runtime": runtime,
    }
    if full_mode_content:
        result["mode_content"] = mode_content
    return result


if __name__ == "__main__":
    args = parse_args()

    if args.backend == "cupy" and args.method != "lanczos-fft":
        raise ValueError("--backend cupy is only supported for --method lanczos-fft")

    entry = _catalog_entry(args)
    exists, output_path = entry.exists(), entry.path
    if exists and not args.force:
        print(f"Skip existing {args.method} result in {output_path}")
        sys.exit(0)
    if exists and args.force:
        print(f"Force rewriting existing {args.method} result in {output_path}")

    monitor = nullcontext()
    if args.backend == "cupy":
        import cupy as cp
        monitor = PeakGPUMemoryMonitor(cp)
    with monitor as gpu_memory:
        matter, field, field_gpu = _construct_system(args)
        g = _resolve_coupling_strength(matter, args.coupling_strength_cm)

        if args.method == "symplectic":
            symplectic_dtype = resolve_precision(args.precision).complex_dtype
            H_operator, H_dense = _construct_dense_symplectic_hessian(
                matter, field, g, dtype=symplectic_dtype
            )
            with PeakRSSMonitor() as rss_monitor:
                result = _solve_with_symplectic(
                    matter,
                    field,
                    g,
                    full_mode_content=args.full_mode_content,
                    dtype=symplectic_dtype,
                    H_operator=H_operator,
                    H_dense=H_dense,
                )
            result["metadata"] = _symplectic_metadata(args, matter, field)
        else:
            H_operator = _construct_hessian_operator(
                args,
                matter=matter,
                field=field,
                field_gpu=field_gpu,
                coupling_strength=g,
            )
            with PeakRSSMonitor() as rss_monitor:
                species_projectors, species_names = _species_projectors(
                    matter,
                    H_operator,
                    backend=args.backend,
                )
                projector = [
                    OperatorProjector(
                        operator=H_operator,
                        projection="photon",
                        backend=args.backend,
                        dtype=H_operator.dtype,
                    ),
                    *species_projectors,
                ]
                result = _solve_with_hkpm(
                    args=args,
                    field=field,
                    matter=matter,
                    H_operator=H_operator,
                    projector=projector,
                    projector_names=["photon", *species_names],
                    field_gpu=field_gpu,
                )

    if gpu_memory is not None:
        gpu_memory.record(result)

    result = _record_peak_rss(result, peak_mb=rss_monitor.peak_mb)
    output_path = entry.save(result, force=args.force)
    print(f"Wrote {args.method} result to {output_path}")
