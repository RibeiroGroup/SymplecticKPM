import copy
import argparse
import numpy as np
import matplotlib.pyplot as plt

import constant as CONST
from extract_gaussian_out import read_gaussian_out
from toolbox.sampler import sample_rotation_matrix_householder

class MoleculeEnsemble:
    '''
    Construct object to represent molecules ensemble of the same 
    chemical species.
    Args:
    + N (int): number of molecules
    + Lx, Ly, Lz (floats): dimensions along x, y, and z of the box
        that contains the molecular ensemble. This means that the 
        positions of the molecules are randomly sampled within 
        (-Li/2, Li/2), i=x,y,z
    + T (float): the temperature the molecular ensemble is at
    + gaussian_output_path (str): path that point to the gaussian file,
        from which the vibrational and energy data is read.
    + active_mode_sorter (function): a python function that ACCEPT two 
        arrays of normal mode frequencies (nmfreq) and dipole magnitude (mu_list), 
        and RETURNS one array in which i-th element is True if the i-th mode 
        (in the original frequency array) is dipole active and False otherwise
    '''
    def __init__(
        self, N, Lx, Ly, Lz, T, gaussian_output_path, 
        active_mode_identifier
        ):

        self.N = N
        self.T = T

        raw_data = read_gaussian_out(gaussian_output_path)
        self.raw_data = copy.deepcopy(raw_data)

        self.active_modes = active_mode_identifier(
            nmfreq = raw_data['frequency'],
            mu_list = raw_data['dipole_strength']
            )

        self.data = CONST.convert_data(raw_data)

        self.box_dim = np.array([Lx, Ly, Lz])
        self.sample_config()

    def sample_config(self):
        """
        Sample the configuration (e.g. position and orientation) of 
        all molecules in the ensemble.
        """
        self.positions = np.random.uniform(-1,1,size=(self.N , 3)) *\
            np.tile(self.box_dim[np.newaxis,:]/2, (N,1))

        self.rotation_matrices = sample_rotation_matrix_householder(N)

    def get_modes(self, active, raw_data = False):
        """
        Return raw or converted frequencies and dipole moment of dipole-active
        or -inactive vibrational modes.
        Args:
            + active (bool):
            + raw_data (bool, default False):
        """
        if raw_data == True: 
            data = self.raw_data
        elif raw_data == False: 
            data = self.data
        else:
            raise Exception("Only True or False for raw_data arg")

        if active == True:
            return data['frequency'][self.active_modes], data['dipole_moment'][self.active_modes]
        elif active == False:
            return data['frequency'][~self.active_modes], data['dipole_moment'][~self.active_modes]
        else:
            raise Exception("Only True or False for active arg")

    def get_lnQ_dark(self):
        """
        Caculating the natural logarithm of th 'dark' partition function, 
        which consist of electronic, translation, rotation, and dipole-inactive 
        vibration partition functions.
        - Returns:
        + dictionary:
            > translation: translational partition function
            > rotation: rotational partition function
            > electronic: electronic (ground state) partition function
            > vibration: DIPOLE-INACTIVE vibrational partition function
        """
        # define beta = (k_b*T)^-1
        beta = 1 / (CONST.Kb * self.T)

        # electronic partition function
        E_el = float(self.data['energy'])
        lnq_el = -beta * E_el

        # translational partition function
        m = self.data['molecular_mass']
        V = self.box_dim[0] * self.box_dim[1] * self.box_dim[2]
        lnq_trans = np.log(V * (m * CONST.Kb * self.T / (2 * np.pi)) ** 1.5)

        # rotational partition function
        sigma = self.data['rotational_symmetry_number']
        rotational_temperature = self.data['rotational_temperature']
        if  len(rotational_temperature) == 3:
            Theta = rotational_temperature[0] * \
                    rotational_temperature[1] * \
                    rotational_temperature[2]
        elif  len(rotational_temperature) == 1:
            Theta = float(rotational_temperature[0]) ** 3
        else:
            # catch exceptions
            raise Exception('Error in calculating rotational partition function!')
        lnq_rot = np.log((np.pi**0.5 / sigma) * (self.T**3 / Theta)**0.5)

        # vibrational partition function
        omega = self.data['frequency']
        q_vib = np.exp(-beta * omega / 2) / (1 - np.exp(-beta * omega))
        lnq_vib = np.sum(np.log(q_vib))

        dark_parition_function = {
            'eletronic':lnq_el, 'translation':lnq_trans, 
            'rotation':lnq_rot, 'vibration' : lnq_vib
            }

        return dark_parition_function

    def get_hessian_diag(self):
        pass

def all_mode_inactive(nmfreq, mu_list):
    """
    Mode identifier for MoleculeEnsemble object above.
    In this case, all input modes are dipole inactive
    (used for calculating the 'dark' lnQ)
    Args:
    + nmfreq (np.array): array of normal mode frequencies,
        preferabbly in raw_data (cm^-1, from Gaussian output)
    + mu_list (np.array): array of dipole magnitude,
        preferabbly in raw_data (from Gaussian output)
    """
    return np.zeros(len(nmfreq), dtype = bool)

def active_mode_identifier_generator(
    active_freq, mu_threshold, freq_threshold = 1,
    ):
    """
    Generator for 
    """

    def mode_identifier(nmfreq, mu_list):
        nmfreq_ = np.tile(
            np.array(nmfreq)[np.newaxis,:], (len(active_freq),1)
            )

        active_freq_ = np.tile(
            np.array(active_freq)[:,np.newaxis], (1,len(nmfreq))
            )

        truth = np.any(
            np.isclose(nmfreq_, active_freq_,atol = freq_threshold),
            axis = 0)

        truth2 = np.array(mu_list) > mu_threshold
        result = np.zeros(len(nmfreq), dtype = bool)
        result[truth * truth2] = True # and operator

        return result

    return mode_identifier

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    parser.add_argument('--test_rot_mat', default = False)

    args = parser.parse_args()

    if args.test_rot_mat:
        N_sample = 1000

        M = sample_rotation_matrix_householder(N_sample)
        R = np.array([1,0,1])
        R = np.tile(R[np.newaxis,:],(N_sample,1))
        Rp = np.einsum('nij,ni->nj',M,R)

        fig = plt.figure()
        ax = plt.axes(projection = '3d')
        ax.scatter(Rp[:,0], Rp[:,1], Rp[:,2])

        fig.savefig('trivial_plot/householder.jpeg')

    N = 1; T = 100;
    Lx = 100; Ly = 100; Lz = 100;

    mode_identifier = active_mode_identifier_generator(
        [3103,3111], mu_threshold = 1, freq_threshold = 3
        )

    benzene_ens = MoleculeEnsemble(
        N=N, Lx=Lx, Ly=Ly, Lz=Lz, T=T,
        gaussian_output_path = args.path + '/benzenef.out',
        active_mode_identifier = mode_identifier
        )

    bzcom_ens = MoleculeEnsemble(
        N=N, Lx=Lx, Ly=Ly, Lz=Lz, T=T,
        gaussian_output_path = args.path + '/bzcomplexf.out',
        active_mode_identifier = mode_identifier
        )

    iodine_ens = MoleculeEnsemble(
        N=N, Lx=Lx, Ly=Ly, Lz=Lz, T=T,
        gaussian_output_path = args.path + '/iodine.out',
        active_mode_identifier = all_mode_inactive
        )

    active_freq, _ = benzene_ens.get_modes(active = True, raw_data = False)
    print('Benzene active modes:',active_freq)

    active_freq, _ = bzcom_ens.get_modes(active = True, raw_data = False)
    print('Complex active modes:',active_freq)



