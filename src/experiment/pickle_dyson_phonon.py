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

    parser.add_argument(
        "random-seed", 
        type=int,
        require = True,
        help="Random seed used for phonon disorder and orientation sampling.",
    )

    parser.add_argument(
        "--out-path",
        "-o",
        type=str,
        required=True,
        help="Output path for the system pickle file.",
    )


    # phonon parameters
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
        "--order", action = 'store_true',
        help="Use exponential disorder in the Dyson spring constants and masses.",
    )

    parser.add_argument(
        '--gamma', type = int, default = 1,
        help = 'Shape parameter for the gamma distribution of the spring strengths'
    )

    parser.add_argument(
        "--mass", '-m',
        type=float,
        default=9.6,
        help="Mean oscillator mass in Dalton.",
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
        "--cavity-path",
        "-cav",
        type=str,
        default = None,
        help="Path to the pickled cavity object used as the field geometry.",
    )

    parser.add_argument(
        '--N-cav', type = int
        )

    parser.add_argument(
            '--cavity-freq-z', '-cz',
            type = float, 
            help = 'Frequency of the cavity along the z axis. For computing the cavity length along z-axis.'
            )

    parser.add_argument(
            '--cavity-freq-x', '-cx',
            type = float, 
            help = 'Frequency of the cavity along the z axis. For computing the cavity length along x-axis and y-axis.'
            )

    parser.add_argument(
        "--coupling-str", '-g',
        type=float,
        default=0.0,
        help="Light-matter coupling strength as a fraction of --phonon-freq.",
    )

    args = parser.parse_args()

    if args.N <= 0:
        parser.error("--N must be positive")
    if args.mass <= 0:
        parser.error("--mass must be positive")

    return args

def load_cavity(args):
    with open(args.cavity_path, "rb") as handle:
        return pickle.load(handle)

def construct_cavity(args):
    
    assert isinstance(args.cavity_freq_x, float)
    assert isinstance(args.cavity_freq_z, float)
    assert isinstance(args.N_cav, int)

    Lx = calculate_cavity_length(args.cavity_freq_x)

    Ly = Lx

    Lz = calculate_cavity_length(args.cavity_freq_z)

    cavity = OpticalCavity(Lx, Ly, Lz)

    k_vector_int = np.array([[i,0,1] for i in range(args.N_cav)])

    cavity.calculate_kvector(k_vector_int, update = True)

    return cavity

def build_phonon(args, cavity):

    dimension = tuple(np.asarray(cavity.box_dim, dtype=np.float64))

    Lx, Ly, Lz = [float(value) for value in dimension]

    freq_au = float(convert_wavenumber(args.phonon_freq))

    mean_mass_au = float(convert_mass(args.mass))

    rng = np.random.default_rng(seed=args.random_seed)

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

    if args.cavity_path is not None:
        cavity = load_cavity(args)
    else:
        cavity = construct_cavity(args)

    phonon = build_phonon(args, cavity)
    omega_r = compute_omega_r(
        phonon=phonon,
        phonon_freq_cm=args.phonon_freq,
        coupling_fraction=args.coupling_str,
    )

    system = {
        "phonon": phonon,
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

