from tqdm import tqdm
import numpy as np

from molecule import MoleculeEnsemble
import electromagnetic as EM
import hessian as HESS
import constant as CONST

import statmech as STM

class MoleculesInCavity:
    """
    Class for molecule in the cavity
    """
    def __init__(
        self, molecules, cavity, T, coupling_strength
        ):
        try:
            assert len(molecules.active_species) == 1
        except AssertionError:
            raise Exception(
                'Expect exactly one active species in the MoleculeEnsemble, receive {}'.format(
                    len(molecules.active_species)))

        self.T = T

        self.molecules = molecules
        self.species = molecules.active_species[0]

        self.cavity = cavity
        self.T = T
        self.g = coupling_strength

        self.mode_function_val = self.cavity.eval_mode_function(self.molecules)

    def betaAdark(self, all_modes_dark):
        """
        """
        lnQ_tre = self.molecules.get_lnQtre(
            self.species, T=self.T, return_mode = 'sum'
            )

        lnQ_vib = self.molecules.get_lnQvib(
            self.species, active = False, T=self.T
            )

        return -(lnQ_tre + lnQ_vib)
        
    def get_active_vib_omega(self):
        omega = self.molecules.get_modes(
            species = self.species,
            active = True
            )
        omega = np.tile(
            omega, self.molecules.compositions[self.species]
            )

        return omega

    def betaAactive_vib(self):
        omega = self.get_active_vib_omega()
        lnQ_vib = STM.lnQvib(omega, self.T)
        return -lnQ_vib

    def get_cavity_omega(self):
        omega = self.cavity.get_omega(repeat = True)
        return omega

    def betaAcavity(self):
        omega = self.get_cavity_omega()
        return -STM.lnQvib(omega, self.T)

    def get_pol_omega(self):
        hessian = HESS.get(
            molecule = self.molecules, field = self.cavity,
            coupling_strength = self.g, 
            mode_function_val = self.mode_function_val
        )

        omega = HESS.exact_williamson(hessian)

        return omega

    def betaApol(self):

        omega = self.get_pol_omega()
        lnQpol = STM.lnQvib(omega, self.T)

        return -lnQpol

    def delta_betaA(self, shuffle = False, random_seed = None):
        if shuffle: self.molecules.sample(random_seed)

        betaApol = self.betaApol()

        bare_omega = np.sort(
            np.hstack([self.betaAcavity(), 
                       self.betaAactive_vib()])
                       )
        deltaA = np.sum(betaApol - bare_omega)

        return deltaA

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
        
        lnQ_B = self.molecule.get_lnQtre(species = 'B', T = self.T, return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'B', T = self.T, active = None) 

        lnQ_I = self.molecule.get_lnQtre(species = 'I', T = self.T, return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'I', T = self.T, active = None) 

        lnQ_BI = self.molecule.get_lnQtre(species = 'BI', T = self.T, return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'BI', T = self.T, active = None) 

        K = np.exp(lnQ_BI - lnQ_B - lnQ_I)
        return K

    def betaAD(self, x, outside_cavity = False):
        """
        Calculate beta * A with beta = 1/(k_B*T) and A is the Helmholtz energy
        Args:
        + x (int): number of benzene-iodine complexes, with self.N0-x is the number benzene
            or iodine molecules.
        + all_modes_dark (bool): True if all normal modes are inactive and will be included
            in the "dark" Helmholtz energy
        """
        assert np.all(x <= self.N0)
        if outside_cavity:
            active = None
        else:
            active = False

        lnQ_B = self.molecule.get_lnQtre(species = 'B', T = self.T, return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'B', T = self.T, active = active)

        lnQ_I = self.molecule.get_lnQtre(species = 'I', T = self.T, return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'I', T = self.T, active = active)

        lnQ_BI = self.molecule.get_lnQtre(species = 'BI', T = self.T, return_mode = 'sum')\
                + self.molecule.get_lnQvib(species = 'BI', T = self.T,active = active)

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

        betaAd_list = self.betaAD(X)

        total_bA = betaAd_list + np.array(bApol)

        return X, total_bA

    #def GDscan(self, x, lr_list = [0.2, 0.15, 0.1, 0.05]):


if __name__ == '__main__':
    import argparse
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    #parser.add_argument('gaussian_path', type = str)
    #parser.add_argument('--mol_name','-n', type = str, default = 'A')
    #parser.add_argument(
    #    '--N', '-N', default = 100, type = int
    #    )
    #parser.add_argument('--cavity_freq', '-c', type = float)
    #parser.add_argument('--mol_freq', '-m', type = float)
    parser.add_argument('--figure_name', '-f', type = str)

    args = parser.parse_args()
    species = "B"
    N0 = 200
    T = 298
    path = 'benzenef.out'

    cavity_freq = 3103
    mol_freq = 3103
    Lz = np.pi / (CONST.convert_wavenumber(cavity_freq) / CONST.c)
    Lx = 50e5
    Ly = 50e5
    V = Lz * Lx * Ly

    molecules = MoleculeEnsemble(
        compositions = {species :N0}, Lx = Lx, Ly = Ly, Lz = Lz,
        gaussian_output_path = {species: "gaussian_output/" + path},
        active_frequency = [mol_freq], frequency_span = 2, maximum_sites = N0,
        verbose = False
    )

    cavity = EM.MultimodeOpticalCavity(
        Lx=Lx, Ly=Ly, Lz=Lz,
        k_vector_int = EM.kvec_generator3(max_q = N0, max_kz = 1)
    )

    system = MoleculesInCavity(
        molecules = molecules, cavity = cavity, T = T,
        coupling_strength = 1e-1 / np.sqrt(molecules.get_molar())
    )
    
    #############################
    ### PLOT AVOIDED CROSSING ### 
    #############################
    omega = np.sort(system.get_pol_omega())
    n = int(len(omega) / 2)

    LP_omega = omega[:n]
    UP_omega = omega[n:]

    field_omega = system.get_cavity_omega()
    mol_omega = system.get_active_vib_omega()

    fig,ax = plt.subplots()

    ax.plot(np.arange(n), CONST.convert_wavenumber_cm(LP_omega))
    ax.plot(np.arange(n), CONST.convert_wavenumber_cm(UP_omega))

    ax.plot(
        np.arange(n), CONST.convert_wavenumber_cm(field_omega[:n]), 
        linestyle = 'dashdot')

    ax.hlines(
        CONST.convert_wavenumber_cm(mol_omega), 
        0, n, linestyle = 'dotted', color = 'black')

    ax.set_xlabel('Eigenvalues indices')
    ax.set_ylabel('Frequencies (1/cm)')

    fig.savefig('figure_avoided_crossing/'+args.figure_name+'.jpeg',dpi = 600)

    ###########################
    ### PLOT THERMODYNAMICS ###
    ###########################
    betaApol = np.sort(system.betaApol())

    bare_omega = np.sort(np.hstack([system.betaAcavity(), system.betaAactive_vib()]))
    deltaA = betaApol - bare_omega

    fig, ax = plt.subplots(2, figsize = (6,8))
    ax[0].plot(np.arange(n), betaApol[:n])
    ax[0].plot(np.arange(n), betaApol[n:])

    ax[0].plot(np.arange(n), system.betaAcavity(), linestyle = 'dashdot')

    ax[0].hlines(
        system.betaAactive_vib(),
        0, n, linestyle = 'dotted', color = 'black')

    ax[1].plot(np.arange(n), deltaA[:n])
    ax[1].plot(np.arange(n), deltaA[n:])
    ax[1].plot(np.arange(n), deltaA[:n] + deltaA[n:])
    ax[1].hlines(0, 0, n, linestyles = 'dotted')
    
    print(np.sum(deltaA))

    fig.savefig('figure_thermodynamics/'+args.figure_name+'.jpeg', dpi=600)


