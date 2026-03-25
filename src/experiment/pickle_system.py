import pickle, argparse
import os, sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from phonon import Phonon
from dyson_phonon import DysonLinearPhonon

parser = argparse.ArgumentParser(
            prog = 'pickle_system',
            description = "Generating pickle file that contain the OpticalCavity and Phonon"
        )

parser.add_argument(
        'phonon_type', 
        choices = ['dyson_phonon','phonon'],
        help = 'Type of phonon system.'
        )

parser.add_argument(
        '--N', '-N', 
        type = int, help = 'Number of phonon modes'
        )

parser.add_argument(
        '--phonon-freq', '-f',
        type = float,
        help = 'Phonon frequency'
        )

parser.add_argument(
        '--energetic-disorder', '-ed',
        type = float,
        help = 'energetic disorder, specify in term of fraction of phonon frequency. Ignore for Dyson Phonon.'
        )

parser.add_argument(
        '--isotope-disorder', '-id',
        action = 'store_true',
        help = 'Isotope disorder. Ignore for Dyson Phonon.'
        )

parser.add_argument(
        '--glassy', '-g',
        action = 'store_true',
        help = 'Use Dyson disorder chain insteal of uniform. Ignore for MgO phonon.'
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
        '--coupling-str', '-g',
        type = float,
        help = 'Light-matter coupling strength'
        )

args = parser.parse_args()

if args.phonon == 'MgO':


