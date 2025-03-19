import numpy as np

class BIcomplexPseudoHessian:
    """
    Construct the Pseudo-Hessian matrix from the dictionary of molecular ensembles
    and the electromagnetic field for the Benzene + Iodine -> BI complex system
        Hessian = [d^2 / (dX_i dX_j)] Hamiltonian
    X = [q_Fi, ... q_Gj, ..., q_kl, ... , p_Fi, ... p_Gj, ..., p_kl, ...]
    with Fi, Gj are i or j-th mode of molecule F or G; kl is the polarization
    l of EM mode k.
    Args:
        + molecular_ensembles_dict (dict): a dictionary with keys: 'benzene',
            'iodine', 'bzcomplex', each correspond to the molecular.MolecularEnsemble
            object
        + EMfield (electromagnetic.MultimodeOpticalCavity object)
    """
    def __init__(self, molecular_ensembles_dict, EMfield):

        self.hessian = np.zeros()



if __name__ == '__main__':
    pass


