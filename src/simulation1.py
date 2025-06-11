"""
Script for running calculation of multiple system with constant number of molecules
but different cavities with increment wavevectors profile in the in-plane wavevectors. 
More specifically, denote wavevector Kx = [kx, 0, 1], then cavities consider has

"""

import os, sys, pickle, tqdm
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
    max_kz = INP.max_kz,
    tm0 = INP.tm0_mode
    )

cavity = EM.MultimodeOpticalCavity(Lx = INP.Lx, Ly = INP.Ly, Lz = Lz)
kvec, omega = cavity.calculate_kvector(all_k_vector_int, update = False)

real_molar = INP.real_molar
coupling_strength = np.sqrt(INP.real_molar / molecule.get_molar())

### PRINTING FOR PREVIEWING THE SIMULATION SETTING ###

if bool(args.prev):
    print('\t### META DATA ###')
    print('Simulation box size Lx.Ly.Lz = {} x {} x {}'.format(INP.Lx, INP.Ly, Lz))

    print('\t### GENERAL MOLECULAR DATA ###')
    print('Compositions: ', molecule.compositions)
    print('')

    print('\t### SPECTROSCOPY DATA ###')
    for spec, N in molecule.compositions.items():
        
        print('Species: ', spec)
        print('Active modes frequencies (1/cm) and transition dipole strength (e.A0)^2')

        active_modes = molecule.get_modes(spec,'active', raw_data = True)
        dipole_magni = molecule.get_modes(spec,'active', dipole = True, raw_data = True)
        
        for i, mode in enumerate(active_modes):
            print('{:.5f} \t\t\t\t {:.5f}'.format(mode, dipole_magni[i]))

        print('\n')

    print("\t### CAVITY DATA ###")

    print('Maximum values of qx = {}, qy = {}, & kz = {}: '.format(INP.max_qx, INP.max_qy, INP.max_kz))

    print('Number of wavevectors = {}'.format(len(all_k_vector_int)))
    print("Maximum cavity frequency: ", CONST.to_cm(max(omega)))
    print("Minimum cavity frequency: ", CONST.to_cm(min(omega)))

    print('Frequency spacing of kz (1/cm): ', CONST.to_cm(CONST.c * np.pi/ Lz))

    print('\n')

    get_kx2 = lambda x: (2 * np.pi * x / INP.Lx)**2
    get_ky2 = lambda x: (2 * np.pi * x / INP.Ly)**2
    get_kz2 = lambda z: (np.pi * z / Lz)**2
    print('Frequency spacing of kx in TM0 modes (1/cm): ', CONST.to_cm(2 * CONST.c * np.pi/ INP.Lx))
    for i in range(5):
        print('Frequency spacing of kx:{}->{} in TE1 modes (1/cm): '.format(i,i+1), CONST.to_cm(
            CONST.c * (np.sqrt(get_kx2(i+1) + get_kz2(1)) - np.sqrt(get_kx2(i) + get_kz2(1))))
            )

    print('\n')
    print('Frequency spacing of ky in TM0 modes (1/cm): ', CONST.to_cm(2 * CONST.c * np.pi/ INP.Ly))
    for i in range(5):
        print('Frequency spacing of ky:{}->{} in TE1 modes (1/cm): '.format(i,i+1), CONST.to_cm(
            CONST.c * (np.sqrt(get_ky2(i+1) + get_kz2(1)) - np.sqrt(get_ky2(i) + get_kz2(1))))
            )
    print('\n')
    raise Exception('Terminated as this is Preview. Run the calculation with -p 0.') 

### WRITE METADATA ###

metadata = {
    'T':INP.T, 'Lx':INP.Lx, 'Ly':INP.Ly, 'Lz':Lz,
    'coupling_strength': coupling_strength,
    'cavity_constant':False, 'molecule_constant':True
}

### CREATING/CLEAR THE OUTPUT FOLDER ###

if args.output is None:
    output = args.config
else:
    output = args.output

output_path = args.output_root + '/' + output

if os.path.isdir(output_path):
    if not bool(args.force):
        raise Exception("The output folder exist. Add -f 1 for force rewrite. RUn aborted.")
else:
    os.mkdir(output_path)
    
### START OF THE SIMULATION ###

vib_tdc = STM.VibThermoCalculator(INP.T)

cavity_frequency = []
last_added_cavity_frequency = []
polariton_frequency = []
delta_A = []

for i in tqdm.tqdm(range(1, len(all_k_vector_int) + 1)):

    _, omega = cavity.calculate_kvector(
            all_k_vector_int[:i], update = True)

    # add the frequency to the result dictionary
    cavity_frequency.append(omega)
    # as well as the final added frequency
    last_added_cavity_frequency.append(omega[-1])

    # usual procedure for constructing the hessian matrix
    mode_function = cavity.eval_mode_function(molecule)
    hessian = POL.compute_hessian(
        molecule, cavity, mode_function_val = mode_function,
        coupling_strength = coupling_strength, dipole_interaction = True
        )

    # and calculating the polariton frequency via the exact diagonalization
    pol_freq = POL.exact_williamson(hessian)
    polariton_frequency.append(pol_freq)

    Am  = [] 
    for spec, _ in compositions.items():
        Am.append(vib_tdc.helmholtz(
                molecule.get_modes(spec,'active',repeat=True), Sum = False
            ))

    Am = np.hstack(Am) 

    Ac = vib_tdc.helmholtz(cavity.get_omega(), Sum = False)
    Apol = vib_tdc.helmholtz(pol_freq, Sum = False)

    try:
        assert len(Am) + len(Ac) == len(Apol)
    except AssertionError:
        raise Exception("Total number of frequencies of polariton and bare system does not match {} + {} != {} ".format(
                len(Am), len(Ac), len(Apol)
            ))

    dA = np.sum(Apol) - np.sum(Am) - np.sum(Ac)    
    delta_A.append(dA) 

result_dict = {
    'cavity_frequency' : cavity_frequency,
    'last_added_cavity_frequency': last_added_cavity_frequency,
    'delta_A' : delta_A,
    'polariton_frequency' : polariton_frequency
}

with open('{}/metadata.pkl'.format(output_path), 'wb') as handle:
    pickle.dump(metadata, handle)

with open('{}/result.pkl'.format(output_path), 'wb') as handle:
    pickle.dump(result_dict, handle)
