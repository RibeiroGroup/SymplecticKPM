from tqdm import tqdm
import argparse
import numpy as np

import electromagnetic as EM
import molecule as MOL
import hessian as HESS
import constant as CONST
import statmech as STM

import toolbox.finite_diff as diff

parser = argparse.ArgumentParser()
parser.add_argument(
    'gaussian_path', type = str,
    help = ''
    )
parser.add_argument('--mol_name','-n', type = str)
parser.add_argument(
    '--N', '-N', default = 1, type = int
    )

parser.add_argument('--k_int_max', '-k', type = int, default = 1)
parser.add_argument('-cavity_freq', '-c', type = float)
parser.add_argument('-mol_freq', '-m', type = float)
parser.add_argument('--iterations', '-i', type = int, default = 1)

args = parser.parse_args()

### TEMPERATURE ###
T = 298

Ai_list = []
Ao_list = []

dA_list = []
dE_list = []
dS_list = []
for i in tqdm(range(args.iterations)):
    ### SIMULATION BOX DIMENSIONS ###
    # cavity_freq = 2600 if coupling @ 3111
    Lz = np.pi / (CONST.convert_wavenumber(args.cavity_freq) / CONST.c)
    Lx = 1e6
    Ly = 1e6
    V = Lz * Lx * Ly

    ### DEFINE COMPOSITIONS OF THE SYSTEM ###
    N0 = args.N
    compositions = {args.mol_name: args.N}

    molecule = MOL.MoleculeEnsemble(
        compositions = compositions, T=T, Lx=Lx, Ly=Ly, Lz=Lz, 
        maximum_sites = args.N, verbose = False,
        gaussian_output_path = {
            args.mol_name: args.gaussian_path
            }, # path to gaussian output files,
        active_mode_identifier = MOL.active_mode_identifier_generator(
            active_freq = [args.mol_freq], freq_threshold = 2
            ), # define active modes,
    )
    active_nmfreq = molecule.get_modes(args.mol_name,True)

    ### DEFINE CAVITY ###
    cavity = EM.MultimodeOpticalCavity(
        Lx=Lx, Ly=Ly, Lz=Lz, 
        k_vector_int = np.array([[i,0,1] for i in range(args.k_int_max)])
        #EM.generate_kvector_int(args.k_int_max)
    )
    cavity_freq = cavity.get_omega(repeat = True)
    ### CALCULATE THE MODE FUNCTIONS, CONSTRUCT THE HAMILTONIAN AND APPLY THE WILLIAMSON THEOREM ###
    FR = cavity.eval_mode_function(molecule)
    hessian = HESS.get(
        molecule=molecule,field=cavity,
        mode_function_val = FR,
        coupling_strength = 1e-2 / np.sqrt(molecule.get_molar())
        )
    omega = HESS.exact_williamson(hessian)

    ### CALCULATE THERMODYANMICS OUTSIDE THE CAVITY ###

    Ao = (STM.betaAvib(active_nmfreq, T) * args.N + STM.betaAvib(cavity_freq, T)) * CONST.Kb * T

    Ai = STM.betaAvib(omega, T) * CONST.Kb * T

    dA = (Ai - Ao)
    dA_list.append(dA)

print('Active molecular vibrational modes:', 
    CONST.convert_wavenumber_cm(active_nmfreq))

#print('Cavity frequency span: {} to {}'.format(
#    CONST.convert_wavenumber_cm(min(cavity_freq)), 
#    CONST.convert_wavenumber_cm(max(cavity_freq))
#))

#print("Cavity omega's: ", CONST.convert_wavenumber_cm(cavity_freq))

#bare_lnQvib = np.sort(np.hstack([
#    STM.lnQvib(cavity_freq,T), STM.lnQvib(active_nmfreq,T)]
#    ))
#polariton_lnQvib = np.sort(STM.lnQvib(omega,T))
#print("Bare lnQvib: ", bare_lnQvib)
#print("Polariton lnQvib " ,polariton_lnQvib)
#print('Difference: ',bare_lnQvib - polariton_lnQvib)

print('MEAN difference in Avib',np.mean(dA_list))
