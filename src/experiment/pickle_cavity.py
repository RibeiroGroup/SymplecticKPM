import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from core.electromagnetic import OpticalCavity
from core.utils import calculate_cavity_length

def parse_args():
    parser = argparse.ArgumentParser(
                prog = 'pickle_system',
                description = "Generating pickle file that contain the OpticalCavity and Phonon"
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
            '-N', type = int
    )

    parser.add_argument(
            '--out-path', '-o',
            type = str,
            help = 'Output path for the pickle file'
    )

    args = parser.parse_args()

    return args

def construct_cavity(args):

    Lx = calculate_cavity_length(args.cavity_freq_x)

    Ly = Lx

    Lz = calculate_cavity_length(args.cavity_freq_z)

    cavity = OpticalCavity(Lx, Ly, Lz)

    k_vector_int = np.array([[i,0,1] for i in range(args.N)])

    cavity.calculate_kvector(k_vector_int, update = True)

    return cavity

def pickle():
    with open(args.out_path, 'wb') as handle:
        pickle.dump(cavity, handle) 

def main():
    args = parse_args()
    cavity = construct_cavity(arsg)

    metadata = 

    pickle(cavity)

if __name__ == '__main__' :
    main()
