import os, sys

path = '/'.join(os.getcwd().split('/')[:-1])
sys.path.append(path)

import numpy as np
from scipy.sparse.linalg import LinearOperator

from electromagnetic import WaveGuide
from phonon import LinearPhononChain
import constant as CONST


class InteractionOnlyZ(LinearOperator):
    def __init__(
            self, 
            matter : LinearPhononChain, 
            field : WaveGuide,
            coupling_strength : float,
            dtype = np.complex128
            ):
        
        self.matter = matter
        self.field = field
        self.g = coupling_strength

        n = len(self.field.k) + len(matter)
        super().__init__(shape = (2 * n , 2 * n), dtype = dtype)

    def get_matrices(self):

        R = self.matter.atom_positions[:, 2]

        fTMz = self.field.eval_mode_function_z_projection(R)

        wk = (self.field.k * CONST.c)[:,None]
        uz = self.matter.coupling_coef[None,:]

        I_q_phi = np.imag(fTMz) * uz * wk * self.g

        I_q_pi = np.real(fTMz) * uz * self.g

        return I_q_phi, I_q_pi
    
    def _matmat(self, vec):
        