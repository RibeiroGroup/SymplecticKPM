"""
Script for running calculation of multiple system with constant number of molecules
but different cavities with increment wavevectors profile in the in-plane wavevectors. 
More specifically, denote wavevector Kx = [kx, 0, 1], then cavities consider has

"""

import os, sys, args, pickle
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

parser.add_argument(
    '-T', '--T', help = 'temperature'
    )

parser.add_argument(
    '-m', '--molecule', 
    help = 'Name of the molecule B (benzene) or BI (benzene-iodine complex)'
    )
parser.add_argument(
    '-N', '--N', help = 'Number of molecules'
    )

parser.add_argument(
    '-q','--qmax', 
    help = 'Maximum value of the integer for computing kx = 2*pi*nx/Lx'
    )

parser.add_argument(
    '-Lx', '--Lx', help = 'Dimension of the box along the x axis'
)
parser.add_argument(
    '-Ly', '--Ly', help = 'Dimension of the box along the y axis'
)

parser.add_argument(
    '-f', '--mol_freq', nargs = '+', help = 'Active frequency of molecule'
)
parser.add_argument(
    '-f', '--mol_freq', nargs = '+'
)

args = parser.parse_args()
#################################
### END OF ARGUMENTS DEFINING ###
#################################

##############################################
### INITIATING THE MOLECULE AND THE CAVITY ###
##############################################

output_dict = {
    'B': "gaussian_output/benzenef.out",
    'BI': "gaussian_output/bzcomplexf.out",
}

molecule = MOL.molecule(
    composition = {parser.molecule: parser.N},
    Lx = args.Lx, Ly = args.Ly, Lz = args.Lz,
    gaussian_output = output_dict[parser.molecule],

)

