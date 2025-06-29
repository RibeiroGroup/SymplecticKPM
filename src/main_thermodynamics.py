"""
Main scripts for calculating the polariton-induced shift in thermodynamics property of molecules ensemble
"""

import os, sys, pickle, tqdm
import argparse as args
from tqdm import tqdm as TQDM

import numpy as np

import core.molecule as MOL
import core.electromagnetic as EM
import core.polariton as POL
import core.statmech as STAT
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
assert isinstance(INP.output_type, str)
assert INP.runtype in ['single', 'multiple_cavity_frequency']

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
    gaussian_output_path = INP.output_dict,
    active_frequency = INP.molecule_active_frequency 
)

cavity = EM.MultimodeOpticalCavity(Lx = INP.Lx, Ly = INP.Ly, Lz = Lz)

k_vector_int = EM.kvec_generator(INP.max_qx, INP.max_qy, INP.max_kz)

kvec, omega = cavity.calculate_kvector(k_vector_int, update = False)

k_vector_int = k_vector_int[np.argsort(omega)]
kvec, omega = cavity.calculate_kvector(k_vector_int, update = True)

coupling_strength = np.sqrt(INP.real_molar / molecules.get_molar())

hessian = POL.compute_hessian(
    molecules = molecules, field = cavity, 
    coupling_strength = coupling_strength,
    dipole_interaction = INP.dipole_interaction
)

polariton_frequency = POL.exact_williamson(hessian)
Apol = STAT.Avib(polariton_frequency, INP.T)

mol_frequency = molecules.get_all_sites_active_modes_property('frequency')
Amol = STAT.Avib(mol_frequency, INP.T)

cavity_frequency = np.tile(cavity.omega, 2)
Acavity = STAT.Avib(cavity_frequency, INP.T)

assert len(Apol) == (len(Amol) + len(Acavity))

deltaA_vib = np.sum(Apol) - np.sum(Amol) - np.sum(Acavity)

metadata = {
    'dimension': [INP.Lx, INP.Ly, Lz], 'k_vector_int': k_vector_int,
    'compositions': INP.compositions, 'output_dict':INP.output_dict
}

result = {
    'molecules': molecules, 'field': cavity,
    'cavity_frequency': cavity_frequency,
    'molecules_frequency': mol_frequency,
    'polariton_frequency': polariton_frequency,
    'deltaA_vib': deltaA_vib
}

if os.path.isdir(INP.output):
    try:
        assert args.force
    except AssertionError:
        raise Exception('Output folder detected. Argument -f need to be set to True to overwrite.')

else:
    os.mkdir(INP.output)

with open(INP.output + '/metadata.pkl', 'wb') as handle:
    pickle.dump(metadata, handle)

with open(INP.output + '/result.pkl', 'wb') as handle:
    pickle.dump(result, handle)



