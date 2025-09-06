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
assert INP.runtype in ['single', 'multiple_cavity_frequency', 'multiple_single_cavity_frequency']

assert isinstance(INP.random_seed, int)
assert isinstance(INP.T, float) or isinstance(INP.T, int)

assert isinstance(INP.Lx, float) or isinstance(INP.Lx,int)
assert isinstance(INP.Ly, float) or isinstance(INP.Ly, int)
assert isinstance(INP.cavity_frequency, float) or isinstance(INP.cavity_frequency, int)

assert isinstance(INP.max_nx, float) or isinstance(INP.max_nx,int)
assert isinstance(INP.max_ny, float) or isinstance(INP.max_ny,int)
assert isinstance(INP.max_nz, float) or isinstance(INP.max_nz,int)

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

try:
    assert INP.run_mode == 'diagonalization' or INP.run_mode == 'trace_polynomial'
    run_mode = INP.run_mode
except AttributeError:
    run_mode = 'diagonalization'

try:
    assert isinstance(INP.pace, int)
    pace = INP.pace
except AttributeError:
    pace = 1

try:
    assert isinstance(INP.tm0_pace, int)
    tm0_pace = INP.tm0_pace
except AttributeError:
    tm0_pace = 1

try:
    assert isinstance(INP.max_nx0, int)
    max_nx0 = INP.max_nx0
except AttributeError:
    max_nx0 = INP.max_nx

try:
    assert isinstance(INP.max_ny0, int)
    max_ny0 = INP.max_ny0
except AttributeError:
    max_ny0 = INP.max_ny

if run_mode == 'trace_polynomial':
    assert isinstance(INP.highest_trace_power, int)
    assert isinstance(INP.stochastic_trace, bool)
    if INP.stochastic_trace:
        assert isinstance(INP.stocvec_hessian_dim_ratio, float)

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
k_vector_int = EM.kvec_generator(
        INP.max_nx, INP.max_ny, INP.max_nz, pace = pace, nz_pace = 1,
        tm0 = INP.tm0_mode, tm0_pace = tm0_pace, 
        max_nx0 = max_nx0, max_ny0 = max_ny0
        )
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
    'nofield_cavity': cavity,
    'k_vector_int': k_vector_int,
    'success': True
}

def single_explicit_diagonalization(k_vector_int):
    """
    Single realization of the explicit diagonalization
    """

    start = time.time()
    kvec, cavity_frequency = cavity.calculate_kvector(k_vector_int, update = True)

    hessian = POL.compute_hessian(
        molecules = molecules, field = cavity, 
        dipole_scalar = coupling_strength,
        dipole_interaction = INP.dipole_interaction
    )

    polariton_frequency = POL.exact_williamson(hessian)

    mol_frequency = molecules.get_all_sites_active_modes_property('frequency')

    assert len(polariton_frequency) == ( len(mol_frequency) + len(cavity_frequency) * 2 )

    return {
            'polariton_frequency': polariton_frequency,
            'runtime': time.time() - start
            }

def single_trace(k_vector_int):

    start = time.time()
    kvec, cavity_frequency = cavity.calculate_kvector(k_vector_int, update = True)

    hessian = POL.compute_hessian(
        molecules = molecules, field = cavity, 
        coupling_strength = coupling_strength,
        dipole_interaction = INP.dipole_interaction
    )

    jhessian = POL.getJH(hessian)

    mainM = - np.matmul(jhessian, jhessian)
    upper_bound_eig = TR.upperbound_eig(mainM)
    mainM /= upper_bound_eig

    if INP.stochastic_trace:
        n_stocvec = int(INP.stocvec_hessian_dim_ratio * mainM.shape[0])
        trace_polynomial = TR.stochastic_trace(mainM, n_stocvec, INP.highest_trace_power)
    else:
        trace_polynomial = TR.exact_trace(mainM, INP.highest_trace_power, False)

    result = {
        'trace_polynomial': trace_polynomial,
        'eigenvalue_upper_bound': upper_bound_eig,
        'runtime': time.time() - start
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
    if run_mode == 'diagonalization':
        if INP.runtype == 'single':
            result = single_explicit_diagonalization(k_vector_int)

        elif INP.runtype == 'multiple_cavity_frequency' or INP.runtype == 'multiple_single_cavity_frequency':
            result = {'polariton_frequency':[], 'runtime':[]}

            for i in TQDM(range(0,len(k_vector_int))):

                if INP.runtype == 'multiple_cavity_frequency':
                    subset_k_vector_int = k_vector_int[:i+1]
                elif INP.runtype == 'multiple_single_cavity_frequency':
                    subset_k_vector_int = np.array([k_vector_int[i]])

                #try:
                single_result = single_explicit_diagonalization(subset_k_vector_int)
                """
                except Exception:
                    print('Error encountered, run terminated.')
                    metadata.update({'success': False})
                    break 
                """

                result['polariton_frequency'].append(single_result['polariton_frequency'])
                result['runtime'].append(single_result['runtime'])

    elif run_mode == 'trace_polynomial':
        if INP.runtype == 'single':
            result = single_trace(k_vector_int)

        elif INP.runtype == 'multiple_cavity_frequency':
            result = {'trace_polynomial':[], 'eigenvalue_upper_bound':[], 'runtime':[]}

            for i in TQDM(range(0,len(k_vector_int))):

                try:
                    single_result = single_trace(k_vector_int[:i+1])
                except Exception:
                    print('Error encountered, run terminated.')
                    metadata.update({'success': False})
                    break 

                result['eigenvalue_upper_bound'].append(single_result['eigenvalue_upper_bound'])
                result['trace_polynomial'].append(single_result['trace_polynomial'])
                result['runtime'].append(single_result['runtime'])

    with open(INP.output + '/metadata.pkl', 'wb') as handle:
        pickle.dump(metadata, handle)

    with open(INP.output + '/result.pkl', 'wb') as handle:
        pickle.dump(result, handle)



