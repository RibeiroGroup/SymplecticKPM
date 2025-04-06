from tqdm import tqdm
import numpy as np

import hessian as HESS
import constant as CONST

from toolbox.partition_function import betaAvib

def benzene_iodine_betaA(molecule, T, N0, x, all_modes_dark):
    beta = 1 / (CONST.Kb * T)
    
    lnQ_B = molecule.get_lnQtre(species = 'B', return_mode = 'sum')\
            + molecule.get_lnQvib(species = 'B', all_modes_dark = all_modes_dark) 

    lnQ_I = molecule.get_lnQtre(species = 'I', return_mode = 'sum')\
            + molecule.get_lnQvib(species = 'I', all_modes_dark = all_modes_dark)

    lnQ_BI = molecule.get_lnQtre(species = 'BI', return_mode = 'sum')\
            + molecule.get_lnQvib(species = 'BI', all_modes_dark = all_modes_dark)

    A = -x * lnQ_BI + x * (lnQ_B + lnQ_I) 
    A += x * np.log(x) + (N0 - x) * np.log((N0 - x)**2) + x
    #A += N0 * (lnQ_B + lnQ_I) + 2 * N0

    return A

def benzene_iodine_equilibrium(molecule, T, N0):

    beta = 1 / (CONST.Kb * T)
    
    lnQ_B = molecule.get_lnQtre(species = 'B', return_mode = 'sum')\
            + molecule.get_lnQvib(species = 'B', all_modes_dark = True) 

    lnQ_I = molecule.get_lnQtre(species = 'I', return_mode = 'sum')\
            + molecule.get_lnQvib(species = 'I', all_modes_dark = True)

    lnQ_BI = molecule.get_lnQtre(species = 'BI', return_mode = 'sum')\
            + molecule.get_lnQvib(species = 'BI', all_modes_dark = True)

    K = np.exp(lnQ_BI - lnQ_B - lnQ_I)
    x = (2 * N0 + K**-1 - np.sqrt(4 * N0 * K**-1 + K**-2)) / (2)

    return x

def scan(
    molecule, field, 
    T, N0, coupling_strength, 
    span = 20, x = None
    ):

    if x == None:
        x = benzene_iodine_equilibrium(molecule, T, N0)
        x = int(x)

    minx = max(1, x - span)
    maxx = min(N0-1, x + span + 1)
    X = np.arange(minx, maxx, dtype = int)

    mfv = field.eval_mode_function(molecule)

    bApol = []
    for i, x in tqdm(enumerate(X)):
        molecule.update_composition(
            {'B': N0 - x, 'I': N0-x, 'BI': x}
        )

        hessian = HESS.get(
            molecule=molecule, field=field,
            coupling_strength=coupling_strength,
            mode_function_val = mfv
            )  
        omega = HESS.exact_williamson(hessian)

        bApol.append(betaAvib(omega, T))

    betaAd_list = benzene_iodine_betaA(
        molecule=molecule, N0=N0, T=T,
        x=X, all_modes_dark = False
    )

    total_bA = betaAd_list + np.array(bApol)

    return X, total_bA













