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
from constant import convert_wavenumber_cm as to_cm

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
    '-p', '--prev', default = True, type = bool,
    help = "Get a preview of the simulation. Set it to True does not run the simulation. Default: True."
)

args = parser.parse_args()
#################################
### END OF ARGUMENTS DEFINING ###
#################################

exec('import {}.{} as INP'.format(args.root, args.config))

##############################################
### INITIATING THE MOLECULE AND THE CAVITY ###
##############################################

Lz = CONST.calculate_cavity_length(INP.cavity_frequency)
# defining the molecule
compositions = INP.compositions

molecule = MOL.MoleculeEnsemble(
    compositions = compositions, active_frequency = INP.molecule_active_frequency,
    Lx = INP.Lx, Ly = INP.Ly, Lz = Lz, gaussian_output_path = INP.output_dict,
    maximum_sites = INP.maximum_sites, seed = INP.random_seed
)

all_k_vector_int = EM.kvec_generator(
    max_qx = INP.max_qx, 
    max_qy = INP.max_qy, 
    max_kz = INP.max_kz
    )

#print(all_k_vector_int)

real_molar = INP.real_molar

if args.prev:
    print('\t### META DATA ###')
    print('Simulation box size Lx.Ly.Lz = {} x {} x {}'.format(INP.Lx, INP.Ly, Lz))
    print('\t### MOLECULAR DATA ###')
    for spec, N in molecule.compositions.items():
        
        print('Species: ', spec)
        print('Active modes frequencies (1/cm) and transition dipole strength (e.A0)^2')

        active_modes = molecule.get_modes(spec,'active', raw_data = True)
        dipole_magni = molecule.get_modes(spec,'active', dipole = True, raw_data = True)
        
        for i, mode in enumerate(active_modes):
            print('{:.5f} \t\t\t\t {:.5f}'.format(mode, dipole_magni[i]))

    raise Exception('Terminated as this is Preview. Run the calculation with -p 0.') 

coupling_strength = np.sqrt(INP.real_molar / molecule.get_molar())

result_dict = {
    'polariton_frequency' : [],  'delta_A' : [],
    'last_added_cavity_frequency': [],
    'cavity_frequency' : []
}

STM = reload_mod(STM)

for i in range(1, len(all_k_vector_int) + 1):

    cavity = EM.MultimodeOpticalCavity(
        Lx = INP.Lx, Ly = INP.Ly, Lz = Lz,
        k_vector_int = all_k_vector_int[:i]
        )

    mode_function = cavity.eval_mode_function(molecule)

    hessian = POL.compute_hessian(
        molecule, cavity, mode_function_val = mode_function,
        coupling_strength = coupling_strength, dipole_interaction = True
        )

    pol = POL.exact_williamson(hessian)

    Am  = [] 
    for spec, _ in compositions.items():
        Am.append(vib_tdc.helmholtz(
                molecule.get_modes('B','active',repeat=True), Sum = False
            ))

    Am = np.hstack(Am) 

    Ac = vib_tdc.helmholtz(cavity.get_omega(), Sum = False)
    Apol = vib_tdc.helmholtz(pol_freq, Sum = False)

    assert len(Am) + len(Ac) == len(Apol)

    dA = np.sum(Apol) - np.sum(Am) - np.sum(Ac)    
