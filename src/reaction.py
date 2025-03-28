from tqdm import tqdm
import numpy as np

import hessian as HESSIAN
import constant as CONST

def scanA(
    N0, reaction, field = None,
    plot_path = None
    ):

    beta = (reaction.T * CONST.Kb) ** -1

    X = np.arange(1, N0, 1)
    A_list = []

    if field == None:
        lnQ_B = reaction.get_lnQ_dark(species = 'B', all_modes_dark = True, return_mode = 'sum')
        lnQ_I = reaction.get_lnQ_dark(species = 'I', all_modes_dark = True, return_mode = 'sum')
        lnQ_BI = reaction.get_lnQ_dark(species = 'BI', all_modes_dark = True, return_mode = 'sum')

        for x in X:
            A = x * lnQ_BI + (- x) * (lnQ_B + lnQ_I) 
            A += - x * np.log(x) - (N0 - x) * np.log((N0 - x)**2) + 2 * N0 - x
            A_list.append(-A)
