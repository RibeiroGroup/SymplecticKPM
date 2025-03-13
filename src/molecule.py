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
        and RETURNS one array in which i-th element is 1 if the i-th mode 
        (in the original frequency array) is dipole active and 0 otherwise
    '''
    def __init__(
        self, N, Lx, Ly, Lz, T, gaussian_output_path, 
        active_mode_identifier
        ):

        self.N = N
        self.T = T

        raw_data = read_gaussian_out(gaussian_output_path)
        active_encode = active_mode_sorter(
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

def all_mode_active(nmfreq, mu_list):
    return np.zeros(len(nmfreq))

def simple_active_mode_identifier_generator(
    active_freq, freq_threshold,
    mu_threshold
    ):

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

    mol_ens = MoleculeEnsemble(
        N=N, Lx=Lx, Ly=Ly, Lz=Lz, T=T,
        gaussian_output_path = args.path,
        active_mode_identifier = all_mode_active
        )

    #calculate the zero point vibration energy in ??? unit
    #print(np.sum(mol_ens.data['frequency']) * 2625e3 / 2)

    print(mol_ens.get_lnQ_dark())







