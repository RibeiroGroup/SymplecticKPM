"""
Script for running calculation of multiple system with constant number of molecules
but different cavities with increment wavevectors profile in the in-plane wavevectors. 
More specifically, denote wavevector Kx = [kx, 0, 1], then cavities consider has

"""

import os, sys, pickle
import argparse as args
import numpy as np

import molecule as MOL
import electromagnetic as EM
import polariton as POL
import statmech as STM
import constant as CONST

##########################
### ARGUMENTS DEFINING ###
##########################
parser = args.ArgumentParser()

parser.add_argument('config')
parser.add_argument(
    '-r','--root', default = 'simulation_config',
    help = "Root for simulation configuration file, defualt will be 'simulation_config'"
    )

parser.add_argument(
    '-p', '--prev', default = False, type = bool,
    help = "Get a preview of the simulation. Set it to True does not run the simulation. Default: False."
)

args = parser.parse_args()
#################################
### END OF ARGUMENTS DEFINING ###
#################################

exec('import {}.{} as INP'.format(args.root, args.config))

##############################################
### INITIATING THE MOLECULE AND THE CAVITY ###
##############################################

Lz = CONST.calculate_cavity_length(INP.Lz)
molecule = MOL.MoleculeEnsemble(
    composition = INP.composistions,
    Lx = INP.Lx, Ly = INP.Ly, Lz = Lz,
    gaussian_output = INP.output_dict,
)

cavity = EM.MultiModeOpticalCavity(
    Lx = INP.Lx, Ly = INP.Ly, Lz = Lz,
    k_vector_int = EM.kvec_generator3(max_q = N0, max_kz = 1)
)
