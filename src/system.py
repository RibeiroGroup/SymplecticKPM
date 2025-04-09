from tqdm import tqdm
import numpy as np

import hessian as HESS
import constant as CONST

import statmech as STM

class MoleculesInCavity:
    def __init__(self, molecules, cavity, T, coupling_strength):
        self.molecules = molecules
        self.cavity = cavity
        self.T = T
        self.g = coupling_strength

    def betaAD(self):
        
    def betaAcavity(self):

    def betaAvib_active(self):

    def betaApol(self):

class BenzeneIodineComplexationInCavity:
    """
    Class for representing the Benzene - Iodine Complex reaction
    Args:
    + molecule (MoleculeEnsemble objects):
    + cavity (MultimodeOpticalCavity objects):
    + N0 (int): total number of benezenes and benzene-iodine complexes
    + T (float): temperature
    + coupling_strength (float):
    """
    def __init__(self, molecule, cavity, N0, T, coupling_strength):
        self.molecule = molecule
        self.cavity = cavity
        self.mfv = cavity.eval_mode_function(molecule)

        self.N0 = N0
        self.coupling_strength = coupling_strength

        self.update_temperature(T)

    def update_temperature(self, T):
        self.beta = 1 / (CONST.Kb * T)
        self.T = T

    def update_composition(self, composition):
        """
        Update the compositions for the reaction.
        Args:
        + composition (dict): same as the arg composition in MoleculeEnsemble
        """
        self.molecule.update_composition()

    def get_outside_cavity_equi(self):
        K = self.equilibrium_constant()
        x_equi = (2 * self.N0 + K**-1 - np.sqrt(4 * self.N0 * K**-1 + K**-2)) / (2)
        return x_equi

    def equilibrium_constant(self):
        
        lnQ_B = self.molecule.get_lnQtre(species = 'B', return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'B', all_modes_dark = True) 

        lnQ_I = self.molecule.get_lnQtre(species = 'I', return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'I', all_modes_dark = True)

        lnQ_BI = self.molecule.get_lnQtre(species = 'BI', return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'BI', all_modes_dark = True)

        K = np.exp(lnQ_BI - lnQ_B - lnQ_I)
        return K

    def betaAD(self, x, all_modes_dark):
        """
        Calculate beta * A with beta = 1/(k_B*T) and A is the Helmholtz energy
        Args:
        + x (int): number of benzene-iodine complexes, with self.N0-x is the number benzene
            or iodine molecules.
        + all_modes_dark (bool): True if all normal modes are inactive and will be included
            in the "dark" Helmholtz energy
        """
        assert x <= self.N0 

        lnQ_B = self.molecule.get_lnQtre(species = 'B', return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'B', all_modes_dark = all_modes_dark) 

        lnQ_I = self.molecule.get_lnQtre(species = 'I', return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'I', all_modes_dark = all_modes_dark)

        lnQ_BI = self.molecule.get_lnQtre(species = 'BI', return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'BI', all_modes_dark = all_modes_dark)

        betaA = -x * lnQ_BI + x * (lnQ_B + lnQ_I) 
        betaA += x * np.log(x) + (self.N0 - x) * np.log((self.N0 - x)**2) + x
        #A += N0 * (lnQ_B + lnQ_I) + 2 * N0

        return betaA

    def betaApol(self, x):
        self.molecule.update_composition(
            {'B': self.N0 - x, 'I': self.N0-x, 'BI': x}
        )

        hessian = HESS.get(
            molecule=self.molecule, field=self.cavity,
            coupling_strength=self.coupling_strength,
            mode_function_val = self.mfv
            )  
        omega = HESS.exact_williamson(hessian)

        return STM.betaAvib(omega, self.T)

    def betaA(self, x):
        return self.betaApol(x) + self.betaAD(x, all_modes_dark = False)

    def scan(self,x,span = 20):

        if x == None:
            x = int(self.x_equi)

        minx = max(1, x - span)
        maxx = min(self.N0-1, x + span + 1)
        X = np.arange(minx, maxx, dtype = int)

        bApol = []
        for i, x in tqdm(enumerate(X)):
            bApol.append(self.betaApol(x))

        betaAd_list = self.betaAD(X, all_modes_dark = False)

        total_bA = betaAd_list + np.array(bApol)

        return X, total_bA

    #def GDscan(self, x, lr_list = [0.2, 0.15, 0.1, 0.05]):













