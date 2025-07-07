"""
Scripts for calculating the polariton-induced shift in thermodynamics property of molecules ensemble
The number of molecules and active modes are keep constant throughout the simulation.
Once the set of wavevectors are determined, 
"""

import os, sys, pickle, time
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
assert isinstance(INP.output, str)
assert INP.runtype in ['single', 'multiple_cavity_frequency']

assert isinstance(INP.random_seed, int)
assert isinstance(INP.T, float) or isinstance(INP.T, int)

assert isinstance(INP.Lx, float) or isinstance(INP.Lx,int)
assert isinstance(INP.Ly, float) or isinstance(INP.Ly, int)
assert isinstance(INP.cavity_frequency, float) or isinstance(INP.cavity_frequency, int)

assert isinstance(INP.max_qx, float) or isinstance(INP.max_qx,int)
assert isinstance(INP.max_qy, float) or isinstance(INP.max_qy,int)
assert isinstance(INP.max_kz, float) or isinstance(INP.max_kz,int)

try:
    assert isinstance(INP.dipole_threshold, float) or isinstance(INP.dipole_threshold, int)
    dipole_threshold = INP.dipole_threshold
except AssertionError:
    dipole_threshold = 0

try:
    intensity_threshold = INP.intensity_threshold
    assert isinstance(INP.intensity_threshold, float) or isinstance(INP.intensity_threshold, int)
except AssertionError:
    intensity_threshold  = 0

assert isinstance(INP.output_dict, dict)
assert isinstance(INP.compositions, dict)
########################################################################################
########################################################################################
########################################################################################

# calculating the cavity length based on the desired cavity frequency
Lz = EM.calculate_cavity_length(INP.cavity_frequency)

#preparing the molecules
molecules = MOL.MoleculeEnsemble(
    Lx = INP.Lx, Ly = INP.Ly, Lz = Lz, compositions = INP.compositions, 
    gaussian_output_path = INP.output_dict, active_frequency = INP.molecule_active_frequency ,
    dipole_threshold = dipole_threshold, intensity_threshold = intensity_threshold
)

cavity = EM.MultimodeOpticalCavity(Lx = INP.Lx, Ly = INP.Ly, Lz = Lz)

# calculating the frequency
k_vector_int = EM.kvec_generator(INP.max_qx, INP.max_qy, INP.max_kz)
kvec, omega = cavity.calculate_kvector(k_vector_int, update = False)
#  to sorted the wavevectors according to the frequency
k_vector_int = k_vector_int[np.argsort(omega)]

coupling_strength = np.sqrt(INP.real_molar / molecules.get_molar())

metadata = {
    'dimension': [INP.Lx, INP.Ly, Lz],
    'output_dict':INP.output_dict, 
    'real_molar': INP.real_molar,
    'coupling_strength': coupling_strength, 
    'molecules': molecules,
    'k_vector_int': k_vector_int,
    'success': True
}

def single_DeltaA(k_vector_int):

    kvec, omega = cavity.calculate_kvector(k_vector_int, update = True)

    hessian = POL.compute_hessian(
        molecules = molecules, field = cavity, 
        coupling_strength = coupling_strength,
        dipole_interaction = INP.dipole_interaction
    )

    polariton_frequency = POL.exact_williamson(hessian)
    Apol = STAT.Avib(polariton_frequency, INP.T)

    mol_frequency = molecules.get_all_sites_active_modes_property('frequency')
    Amol = STAT.Avib(mol_frequency, INP.T)

    cavity_frequency = np.tile(omega, 2)
    Acavity = STAT.Avib(cavity_frequency, INP.T)

    assert len(Apol) == ( len(Amol) + len(Acavity) )

    deltaA_vib = np.sum(Apol) - np.sum(Amol) - np.sum(Acavity)

    result = {
        'molecules': molecules, 'field': cavity, 'k_vector_int': k_vector_int, 
        'cavity_frequency': omega, 'molecules_frequency': mol_frequency,
        'polariton_frequency': polariton_frequency, 'DeltaA_vib': deltaA_vib
    }

    return result

if os.path.isdir(INP.output):
    try:
        assert args.force
    except AssertionError:
        raise Exception('Output folder detected. Argument -f need to be set to True to overwrite.')

    print('Overwrite data to: ', INP.output,'. Ctrl-C to stop. Program start in 5 seconds.')
    time.sleep(5) 

else:
    os.mkdir(INP.output)

if __name__ == '__main__':
    if INP.runtype == 'single':
        result = single_DeltaA(k_vector_int)

    elif INP.runtype == 'multiple_cavity_frequency':
        result = {'full_result':[], 'DeltaA':[], 'added_cavity_frequency':[]}

        for i in TQDM(range(1,len(k_vector_int))):

            try:
                single_result = single_DeltaA(k_vector_int[:i])
            except Exception:
                print('Error encountered, run terminated.')
                metadata.update({'success': False})
                break 

            result['full_result'].append(single_result)

            result['DeltaA'].append(single_result['DeltaA_vib'])

            result['added_cavity_frequency'].append(single_result['cavity_frequency'][-1])

    with open(INP.output + '/metadata.pkl', 'wb') as handle:
        pickle.dump(metadata, handle)

    with open(INP.output + '/result.pkl', 'wb') as handle:
        pickle.dump(result, handle)



