import os, sys
import pickle

path = '/'.join(os.getcwd().split('/')[:-1])
sys.path.append(path)

from importlib import reload

import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigs

import core.phonon as PHON
from core.dyson_phonon import DysonLinearPhonon

import core.electromagnetic as EM
import core.constant as CONST
import core.symplectic as SYM

import core.hopfield_kpm as KPM
import core.polariton_hessian_matrix as HessMat
#import hessian_op

from core.utils import GaussianKernelDOS, calculate_cavity_length,\
    convert_wavenumber as convert_wn, to_cm, convert_mass

from run.solve_from_input import load_config

"""
Finding the optimum number of probes vector for performing 
KPM calculation. 
"""