import numpy as np
from sklearn.linear_model import LinearRegression

class BaseModel:
    def __init__(self, molecules, coupling_strength = 1):

        self.omega_mol = []
        self.G = []

        for spec in molecules.active_species:

            N = molecules.compositions[spec]
            if N <= 0: continue

            wmol = molecules.get_property(spec, 'frequency', True)
            mu2 = molecules.get_property(spec, 'dipole_strength', True)
            m = molecules.get_property(spec, 'reduced_mass', True)

            self.omega_mol.append(wmol)
            self.G.append(4 * coupling_strength**2 * mu2 * N * wmol / molecules.V)

        self.omega_mol = np.hstack(self.omega_mol)
        self.G = np.hstack(self.G)

    def fit(self):
        raise Exception('Has not implemented!')

class Model1(BaseModel):
    """
    First model
    """
    def __init__(self, molecules, order, coupling_strength = 1):
        super().__init__(molecules, coupling_strength)
        self.order = order

    def fit(self, cavity_frequency, dDeltaA):
        
