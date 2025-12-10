from dataclasses import dataclass

import numpy as np

@dataclass
class PhononPolaritonHessian:
    N_phonon :          int
    N_photon :          int
    diagonal :          np.ndarray
    nearest_neighbor :  np.ndarray
    dse_block :         np.ndarray
    pq_block :          np.ndarray
    qq_block :          np.ndarray

class Phonon1D:
    """
    Phonon with discretization along the Z-axis:
        \phi(x) = \sum_n \phi_n \delta(x - a * n)
    """
    def __init__(self, L, a, frequency, pad = (0,0)):

        lef, right = pad

        self.R = np.arange(L + left, L - right, a) 

        self.wC = frequency

    def __len__(self):

        return len(self.R)

    def get_hessian(self, cavity_field, omega_R):

        diagonal = np.hstack([
                [self.wC**2] * len(self.R) , 
                np.tile(cavity_field.omega, 2)**2,
                np.ones(len(self.R)),
                np.ones(len(cavity_field.omega) * 2)
            ])  

        fte, ftm = cavity_field.eval_mode_function(self.R, return_norm_only = True)

