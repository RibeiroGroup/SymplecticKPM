import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.constant import convert_mass, convert_wavenumber
from core.dyson_phonon import DysonLinearPhonon
from core.kpm import getJK
from core.phonon import Phonon
from core.phonon_coupling import construct_hessian_matrix


def parse_args():
    """
    Parsing arguments
    """
    parser = argparse.ArgumentParser(
        prog="pickle_system",
        description="Generate a pickled phonon-polariton system from CLI arguments.",
    )

    parser.add_argument(
        "phonon_type",
        choices=["dyson_phonon", "phonon"],
        help="Type of phonon model to build.",
    )
    parser.add_argument(
        "--N",
        "-N",
        type=int,
        required=True,
        help="Number of phonon sites or modes.",
    )
    parser.add_argument(
        "--phonon-freq",
        "-f",
        type=float,
        required=True,
        help="Characteristic phonon frequency in cm^-1.",
    )
    parser.add_argument(
        "--energetic-disorder",
        "-ed",
        type=float,
        default=0.0,
        help=(
            "Energetic disorder as a fraction of the phonon frequency. "
            "Ignored for Dyson phonon."
        ),
    )
    parser.add_argument(
        "--isotope-disorder",
        action="store_true",
        help="Sample site masses from a two-isotope distribution. Ignored for Dyson phonon.",
    )
    parser.add_argument(
        "--isotope-mass",
        type=float,
        default=None,
        help="Second isotope mass in Dalton, used only with --isotope-disorder.",
    )
    parser.add_argument(
        "--isotope-fraction",
        type=float,
        default=0.5,
        help="Probability of sampling the second isotope mass.",
    )
    parser.add_argument(
        "--glassy", action = 'store_true',
        help="Use exponential disorder in the Dyson spring constants and masses.",
    )
    parser.add_argument(
        '--gamma', type = int, default = 1
    )
    parser.add_argument(
        "--mass", '-m',
        type=float,
        default=9.6,
        help="Mean oscillator mass in Dalton.",
    )
    parser.add_argument(
        "--coupling-str", '-g',
        type=float,
        default=0.0,
        help="Light-matter coupling strength as a fraction of --phonon-freq.",
    )
    parser.add_argument(
        "--random-seed", '-s',
        type=int,
        default=1,
        help="Random seed used for phonon disorder and orientation sampling.",
    )
    parser.add_argument(
        "--spacing",
        type=float,
        default=None,
        help="Override lattice spacing in bohr.",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=20.0,
        help="Unused x-length reserved at the box edge for the regular Phonon model.",
    )
    parser.add_argument(
        "--dispersion",
        type=float,
        default=None,
        help="Nearest-neighbor dispersive coefficient for the regular Phonon model.",
    )
    parser.add_argument(
        "--cavity-path",
        "-cav",
        type=str,
        required=True,
        help="Path to the pickled cavity object used as the field geometry.",
    )
    parser.add_argument(
        "--out-path",
        "-o",
        type=str,
        required=True,
        help="Output path for the system pickle file.",
    )
    #parser.add_argument(
    #    "--operator-hessian",
    #    "-op", action = 'store_true',
    #    help = 'Toggle the contruction of Hessian as an operator'
    #)

    args = parser.parse_args()

    if args.N <= 0:
        parser.error("--N must be positive")
    if args.energetic_disorder < 0 or args.energetic_disorder >= 1:
        parser.error("--energetic-disorder must be in [0, 1)")
    if not 0.0 <= args.isotope_fraction <= 1.0:
        parser.error("--isotope-fraction must be between 0 and 1")
    if args.isotope_disorder and args.isotope_mass is None:
        parser.error("--isotope-mass is required with --isotope-disorder")
    if args.mass <= 0:
        parser.error("--mass must be positive")
    if args.isotope_mass is not None and args.isotope_mass <= 0:
        parser.error("--isotope-mass must be positive")

    return args


def load_cavity(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def build_phonon(args, cavity):
    dimension = tuple(np.asarray(cavity.box_dim, dtype=np.float64))
    Lx, Ly, Lz = [float(value) for value in dimension]
    freq_au = float(convert_wavenumber(args.phonon_freq))
    mean_mass_au = float(convert_mass(args.mass))
    rng = np.random.default_rng(seed=args.random_seed)

    if args.phonon_type == "phonon":
        spacing = args.spacing
        if spacing is None:
            x_spacing = (Lx - args.padding) / args.N
            if x_spacing <= 0:
                x_spacing = Lx / args.N
            singleton_limit = 0.9 * min(Ly, Lz)
            spacing = min(x_spacing, singleton_limit)
        if spacing <= 0:
            raise ValueError("regular phonon spacing must be positive")

        mass = mean_mass_au
        if args.isotope_disorder:
            isotope_mass_au = float(convert_mass(args.isotope_mass))
            mass = {
                mean_mass_au: 1.0 - args.isotope_fraction,
                isotope_mass_au: args.isotope_fraction,
            }

        phonon = Phonon(
            dimension=dimension,
            a=spacing,
            Nx=args.N,
            Ny=1,
            Nz=1,
            mass=mass,
            frequencies=freq_au,
            disp=args.dispersion,
            energy_disorder=args.energetic_disorder,
            random_seed=args.random_seed,
        )
        phonon.M = np.asarray(phonon.masses, dtype=np.float64)
        phonon.wM = np.asarray(phonon.frequencies, dtype=np.float64)
        return phonon

    spacing = args.spacing if args.spacing is not None else Lx / args.N
    if spacing <= 0:
        raise ValueError("Dyson phonon spacing must be positive")

    mean_spring = mean_mass_au * freq_au ** 2
    if args.glassy:
        spring_constants = rng.gamma(shape=args.gamma, scale=mean_spring, size=args.N - 1)
        masses = rng.gamma(shape=args.gamma, scale=mean_mass_au, size=args.N)
    else:
        spring_constants = np.full(args.N - 1, mean_spring, dtype=np.float64)
        masses = np.full(args.N, mean_mass_au, dtype=np.float64)

    phonon = DysonLinearPhonon(
        dimension=dimension,
        N=args.N,
        a=spacing,
        spring_constants=np.asarray(spring_constants, dtype=np.float64),
        masses=np.asarray(masses, dtype=np.float64),
        random_seed=args.random_seed,
    )
    phonon.a = spacing
    phonon.M = np.asarray(phonon.masses, dtype=np.float64)
    phonon.wM = np.zeros(args.N, dtype=np.float64)
    return phonon


def compute_omega_r(phonon, phonon_freq_cm, coupling_fraction):
    if coupling_fraction == 0.0:
        return 0.0
    mean_mass = float(np.mean(np.asarray(phonon.masses, dtype=np.float64)))
    return float(
        convert_wavenumber(phonon_freq_cm * coupling_fraction)
        * np.sqrt(mean_mass)
        / np.sqrt(phonon.N)
    )


def compute_emax(system):

    if len(system['phonon']) > 10000:
        raise Exception('Size of the system > 10000. Terminated!')

    hessian = construct_hessian_matrix(
        phonon=system["phonon"],
        field=system["field"],
        Omega_R=system["Omega_R"],
    )
    jk = np.asarray(getJK(hessian()), dtype=np.complex128)
    return float(abs(eigs(-1j * jk, 1, return_eigenvectors=False)[0].real))


def main():
    args = parse_args()
    cavity = load_cavity(args.cavity_path)
    phonon = build_phonon(args, cavity)
    omega_r = compute_omega_r(
        phonon=phonon,
        phonon_freq_cm=args.phonon_freq,
        coupling_fraction=args.coupling_str,
    )

    system = {
        "phonon": phonon,
        "field": cavity,
        "cavity": cavity,
        "Omega_R": omega_r,
        "metadata": {
            "phonon_type": args.phonon_type,
            "N": args.N,
            "phonon_freq_cm": args.phonon_freq,
            "mass_dalton": args.mass,
            "coupling_fraction": args.coupling_str,
            "random_seed": args.random_seed,
            "glassy": args.glassy,
            "energetic_disorder": args.energetic_disorder,
            "isotope_disorder": args.isotope_disorder,
            "spacing": args.spacing,
            "dispersion": args.dispersion,
        },
    }
    system["Emax"] = compute_emax(system)

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as handle:
        pickle.dump(system, handle)


if __name__ == "__main__":
    main()
