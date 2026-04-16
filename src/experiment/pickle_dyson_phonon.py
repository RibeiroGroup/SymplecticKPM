import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.constant import convert_mass, convert_wavenumber
from core.dyson_phonon import DysonLinearPhonon
from core.electromagnetic import OpticalCavity
from core.kpm import getJK
from core.phonon_coupling import construct_hessian_matrix
from core.utils import calculate_cavity_length


def parse_args():
    parser = argparse.ArgumentParser(
        prog="pickle_dyson_phonon",
        description="Generate a pickled Dyson phonon-polariton system from CLI arguments.",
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
        "--random-spring-constant",
        "-rsc", action = "store_true",
        help = "Randomize the spring constant" 
            )
    parser.add_argument(
        "--mass",
        "-m",
        type=float,
        default=9.6,
        help="Mean oscillator mass in Dalton.",
    )
    parser.add_argument(
        "--random-mass",
        "-rm", action = "store_true",
        help = "Randomize the mass" 
            )
    parser.add_argument(
        "--pin-freq", '-p',
        type = float, default = 0,
        help = 'Pinning frequency for the phonon chain'
            )
    parser.add_argument(
        "--pin-freq-variance", '-pfv', type = float, default = 0.0
        )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Shape parameter for the gamma distribution of spring strengths and masses.",
    )
    parser.add_argument(
        "--coupling-str",
        "-g",
        type=float,
        default=0.0,
        help="Light-matter coupling strength as frequency in cm^{-1}",
    )
    parser.add_argument(
        "--random-seed",
        "-s",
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
            "--offset", type = float, default = 100,
            help = 'The distance between the phonon chain the mirror/cavity edge'
            )
    parser.add_argument(
            '--xyz', type = str, default = 'z',
            choices = ('x', 'y', 'z'),
            help = 'Orientation of the phonon chain. Values: x, y, or z'
            )
    parser.add_argument(
        "--cavity-path",
        "-cav",
        type=str,
        default=None,
        help="Path to a pickled cavity object. If omitted, cavity parameters must be provided.",
    )
    parser.add_argument(
        "--N-cav",
        type=int,
        default=None,
        help="Number of cavity k-vectors to construct when --cavity-path is omitted.",
    )
    parser.add_argument(
        "--cavity-freq-z",
        "-cz",
        type=float,
        default=None,
        help="Cavity frequency along z, used to compute the z length.",
    )
    parser.add_argument(
        "--cavity-freq-x",
        "-cx",
        type=float,
        default=None,
        help="Cavity frequency along x and y, used to compute the x/y lengths.",
    )
    parser.add_argument(
        "--out-path",
        "-o",
        type=str,
        required=True,
        help="Output path for the system pickle file.",
    )

    args = parser.parse_args()

    if args.N <= 1:
        parser.error("--N must be greater than 1 for DysonLinearPhonon")
    if args.mass <= 0:
        parser.error("--mass must be positive")
    if args.gamma <= 0:
        parser.error("--gamma must be positive")
    if args.coupling_str < 0:
        parser.error("--coupling-str must be non-negative")
    if args.pin_freq < 0:
        parser.error("--pin-freq must be non-negative")

    if args.cavity_path is None:
        if args.N_cav is None or args.cavity_freq_x is None or args.cavity_freq_z is None:
            parser.error(
                "--N-cav, --cavity-freq-x, and --cavity-freq-z are required when --cavity-path is omitted"
            )
        if args.N_cav <= 0:
            parser.error("--N-cav must be positive")
    elif args.N_cav is not None and args.N_cav <= 0:
        parser.error("--N-cav must be positive")

    return args


def load_cavity(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def construct_cavity(args):
    l_x = float(calculate_cavity_length(args.cavity_freq_x))
    l_y = l_x
    l_z = float(calculate_cavity_length(args.cavity_freq_z))

    cavity = OpticalCavity(l_x, l_y, l_z)
    k_vector_int = np.array([[i, 0, 1] for i in range(args.N_cav)], dtype=int)
    cavity.calculate_kvector(k_vector_int, update=True)
    return cavity


def build_phonon(args, cavity, xyz = 'z'):

    if xyz == 'x':
        idx = 0; unit_vec = np.array([1,0,0])
    elif xyz == 'y':
        idx = 1; unit_vec = np.array([0,1,0])
    elif xyz == 'z':
        idx = 2; unit_vec = np.array([0,0,1])

    dimension = tuple(np.asarray(cavity.box_dim, dtype=np.float64))

    freq_au = float(convert_wavenumber(args.phonon_freq))
    pin_freq_au = float(convert_wavenumber(args.pin_freq))

    mean_mass_au = float(convert_mass(args.mass))

    rng = np.random.default_rng(seed=args.random_seed)

    phonon_length = float(dimension[idx]) - args.offset * 2
    assert phonon_length > 0
    spacing = args.spacing if args.spacing is not None else phonon_length / args.N

    if spacing <= 0:
        raise ValueError("Dyson phonon spacing must be positive")

    mean_spring = mean_mass_au * freq_au**2

    spring_constants = np.full(args.N - 1, mean_spring, dtype=np.float64)
    masses = np.full(args.N, mean_mass_au, dtype=np.float64)

    if args.random_mass:
        masses = rng.gamma(shape=args.gamma, scale=mean_mass_au, size=args.N)
    if args.random_spring_constant:
        spring_constants = rng.gamma(shape=args.gamma, scale=mean_spring, size=args.N - 1)

    pin_freqs = np.full(args.N, pin_freq_au, dtype=np.float64)
    if args.pin_freq_variance != 0:
        pin_freqs += rng.normal(
                scale = convert_wavenumber(args.pin_freq_variance), 
                size = args.N)
        if np.any(pin_freqs < 0):
            raise ValueError(
                "Sampled pinning frequencies must be non-negative; "
                "reduce --pin-freq-variance or increase --pin-freq"
            )
    pin_spring_constants = mean_mass_au * pin_freqs**2

    phonon = DysonLinearPhonon(
        dimension=dimension,
        N=args.N,
        a=spacing,
        spring_constants=np.asarray(spring_constants, dtype=np.float64),
        pinning=np.asarray(pin_spring_constants, dtype=np.float64),
        masses=np.asarray(masses, dtype=np.float64),
        random_seed=args.random_seed,
        orientation = unit_vec,
        dipole_orientation = None
    )
    phonon.a = spacing
    phonon.M = np.asarray(phonon.masses, dtype=np.float64)
    phonon.wM = np.zeros(args.N, dtype=np.float64)
    return phonon


def compute_omega_r(phonon, phonon_freq_cm, coupling_strength):
    if coupling_strength == 0.0:
        return 0.0

    mean_mass = float(np.mean(np.asarray(phonon.masses, dtype=np.float64)))
    coupling_strength = convert_wavenumber(coupling_strength)

    return float(
        coupling_strength
        * np.sqrt(mean_mass)
        / np.sqrt(phonon.N)
    )


def compute_emax(system):
    if len(system["phonon"]) > 10000:
        raise Exception("Size of the system > 10000. Terminated!")

    hessian = construct_hessian_matrix(
        phonon=system["phonon"],
        field=system["field"],
        Omega_R=system["Omega_R"],
    )
    jk = np.asarray(getJK(hessian()), dtype=np.complex128)
    return float(abs(eigs(-1j * jk, 1, return_eigenvectors=False)[0].real))


def main():
    args = parse_args()

    if args.cavity_path is not None:
        cavity = load_cavity(args.cavity_path)
    else:
        cavity = construct_cavity(args)

    phonon = build_phonon(args, cavity, xyz=args.xyz)
    omega_r = compute_omega_r(
        phonon=phonon,
        phonon_freq_cm=args.phonon_freq,
        coupling_strength=args.coupling_str,
    )

    system = {
        "phonon": phonon,
        "field": cavity,
        "cavity": cavity,
        "Omega_R": omega_r,
        "metadata": {
            "phonon_type": "dyson_phonon",
            "N": args.N,
            "phonon_freq_cm": args.phonon_freq,
            "pin_freq_cm": args.pin_freq,
            "mass_dalton": args.mass,
            "coupling_strength": args.coupling_str,
            "random_seed": args.random_seed,
            "random_mass": args.random_mass,
            "random_spring_constant": args.random_spring_constant,
            "gamma": args.gamma,
            "spacing": args.spacing,
            "xyz": args.xyz,
            "cavity_path": args.cavity_path,
            "N_cav": args.N_cav,
            "cavity_freq_x": args.cavity_freq_x,
            "cavity_freq_z": args.cavity_freq_z,
        },
    }
    #system["Emax"] = compute_emax(system)

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as handle:
        pickle.dump(system, handle)

if __name__ == "__main__":
    main()
