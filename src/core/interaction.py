import os, sys

path = '/'.join(os.getcwd().split('/')[:-1])
sys.path.append(path)

import numpy as np
from scipy.sparse.linalg import LinearOperator

from core.electromagnetic import WaveGuide
from core.phonon import LinearPhononChain
import core.constant as CONST

def calculate_rabi_splitting(coupling_strength_au, N, masses):

    coupling_strength = float(coupling_strength_au)
    mean_mass = float(np.mean(np.asarray(masses, dtype=np.float64)))
    omega_r = float(coupling_strength * np.sqrt(mean_mass) / np.sqrt(N))

    return omega_r

class Interaction:
    def __init__(
            self, 
            matter : LinearPhononChain, 
            field : WaveGuide,
            coupling_strength : float,
            exclude_edges = True,
            dtype = np.complex128
            ):
        
        self.matter = matter
        self.field = field
        self.g = coupling_strength
        self.exclude_edges = exclude_edges

        #n = len(self.field.k) + len(matter)
        #super().__init__(shape = (2 * n , 2 * n), dtype = dtype)

    def get_matrices(self):

        R = self.matter.atom_positions()
        u = self.matter.u

        if self.exclude_edges:
            R = R[1:-1, :]
            u = u[1:-1, :]

        fTE, fTM = self.field.eval_mode_function(R)
        q_fTE = np.einsum('kni,ni->kn', fTE, u)
        q_fTM = np.einsum('kni,ni->kn', fTM, u)
        q_f = np.vstack([q_fTE, q_fTM])

        wk = np.tile(self.field.k * CONST.c, 2)[:,None]

        I_q_phi = np.imag(q_f) * wk * self.g

        I_q_pi = np.real(q_f) * self.g

        return I_q_phi, I_q_pi
    