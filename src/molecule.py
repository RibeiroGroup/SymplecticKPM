import argparse
import numpy as np
import matplotlib.pyplot as plt

import constant as CONST
from extract_gaussian_out import read_gaussian_out

def sample_rotation_matrix_householder(N):
    """
    Generate N random 3x3 rotation matrices based on Householder method:
    https://www.blopig.com/blog/2021/08/uniformly-sampled-3d-rotation-matrices/
    See the test for this method below
    Args:
    + N (int): number of rotation matrices to be generated
    """
    R = np.zeros((N,3,3))
    x1 = np.random.uniform(0, 1, size = N)

    R[:,0,0] = np.cos(2 * np.pi * x1)
    R[:,1,1] = np.cos(2 * np.pi * x1)
    R[:,0,1] = np.sin(2 * np.pi * x1)
    R[:,1,0] = -np.sin(2 * np.pi * x1)
    R[:,2,2] = np.ones(N)

    x2 = np.random.uniform(0, 1, size = N)
    x3 = np.random.uniform(0, 1, size = N)
    v = np.zeros((N,3))

    v[:,0] = np.cos(2 * np.pi * x2) * np.sqrt(x3)
    v[:,1] = np.sin(2 * np.pi * x2) * np.sqrt(x3)
    v[:,2] = np.sqrt(1 - x3)

    vvT = np.einsum('ni,nj->nij',v,v)
    I = np.tile(np.eye(3)[np.newaxis,:,:], (N,1,1))
    H = I - 2 * vvT

    M = - np.einsum('nij,njk->nik', H, R)
    return M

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
    '''
    def __init__(
        self, N, Lx, Ly, Lz, T, 
        gaussian_output_path
        ):

        self.N = N
        self.T = T

        raw_data = read_gaussian_out(gaussian_output_path)

        self.data = {}
        self.data.update({
            "energy": raw_data['energy']
            })

        self.data.update({
            "frequency": CONST.convert_wavenumber(raw_data['frequency'])
            })

        self.data.update({
            "reduced_mass": CONST.convert_mass(raw_data['reduced_mass'])
            })

        self.data.update({
            "dipole_moment": CONST.convert_dipole(raw_data['dipole_moment'])
            })

        self.data.update({
            "rotational_temperature": raw_data['rotational_temperature']
            })

        self.data.update({
            "molecular_mass": CONST.convert_mass(raw_data['molecular_mass'])
            })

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

    def dark_partition_function(self, return_individual = False):
        """
        Caculating the 'dark' partition function, which is the product of 
        electronic, translation, rotation, and dipole-inactive vibration
        partition functions.
        Args:
        + return_individual (bool): if False, will return the float which is 
            the final value of the 'dark' parition function. Else, will return 
            a dict contain value of each partition function, which may be helpful
            for debugging.
        """
        
        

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

    N = 1; T = 292;
    Lx = 100; Ly = 100; Lz = 100;

    benzene_ens = MoleculeEnsemble(
        N=N, Lx=Lx, Ly=Ly, Lz=Lz, T=T,
        gaussian_output_path = args.path
        )

    print(benzene_ens.data)
    print(np.sum(benzene_ens.data['frequency']) * 2625e3 / 2)








