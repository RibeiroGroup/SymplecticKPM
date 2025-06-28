"""
Main scripts for calculating the polariton-induced shift in thermodynamics property of molecules ensemble
"""

import os, sys, pickle, tqdm
import argparse as args
import numpy as np

import core.molecule as MOL
import core.electromagnetic as EM
import core.polariton as POL
import core.statmech as STM
import core.constant as CONST

##########################
### ARGUMENTS DEFINING ###
##########################
parser = args.ArgumentParser()

parser.add_argument('config')
parser.add_argument(
    '-r','--root', default = 'simulation_config',
    help = "Root for simulation configuration file, default will be 'simulation_config'"
    )

parser.add_argument(
    '-p', '--prev', default = 1, type = int,
    help = "Get a preview of the simulation. Set it to 0 to run the simulation. Default: 1."
)

parser.add_argument(
    '-o', '--output', default = None, type = str,
    help =  'Name of the output folder that contain result pickles. If not provided, the value of "config" will be used."'
        )

parser.add_argument(
    '-O', '--output_root', default = 'pickle_jar', type = str,
    help =  'Root for the output. Default: pickle_jar'
        )

parser.add_argument(
    '-f', '--force', default = 0, type = int,
    help = 'Write the output forcefully if the output folder exist.'
        )

args = parser.parse_args()
#################################
### END OF ARGUMENTS DEFINING ###
#################################

# "Import" the simulation input file
exec('import {}.{} as INP'.format(args.root, args.config))

########################################################################################
###### CONFIRM THAT ALL VARIABLES NEEDED ARE DEFINED IN THE SIMULATION INPUT FILE ######
########################################################################################
assert isinstance(INP.random_seed, int)
assert isinstance(INP.T, float) or isinstance(INP.T, int)

assert isinstance(INP.Lx, float) or isinstance(INP.Lx,int)
assert isinstance(INP.Ly, float) or isinstance(INP.Ly, int)
assert isinstance(INP.cavity_frequency, float) or isinstance(INP.cavity_frequency, int)

assert isinstance(INP.max_qx, float) or isinstance(INP.max_qx,int)
assert isinstance(INP.max_qy, float) or isinstance(INP.max_qy,int)
assert isinstance(INP.max_kz, float) or isinstance(INP.max_kz,int)

assert isinstance(INP.output_dict, dict)
assert isinstance(INP.compositions, dict)
########################################################################################
########################################################################################
########################################################################################

Lz = EM.calculate_cavity_length(INP.cavity_frequency)

molecules = MOL.MoleculeEnsemble(
    Lx = INP.Lx, Ly = INP.Ly, Lz = Lz,
    compositions = INP.compositions, 
    gaussian_output_path = INP.output_dict
)

cavity = EM.MultimodeOpticalCavity(
    Lx = INP.Lx, Ly = INP.Ly, Lz = Lz
)


