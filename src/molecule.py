import copy
import argparse
import numpy as np
import matplotlib.pyplot as plt

import constant as CONST
from extract_gaussian_out import read_gaussian_out
from toolbox.sampler import sample_rotation_matrix_householder

def active_mode_identifier_generator(
    active_frequency = None, 
    dipole_threshold = 10, 
    frequency_span = 1,
    ):
    """
    Return a function for determining which vibrational modes
    are active.
    Args:
    + active_frequency (list of float): list of 'active' frequency
    + dipole_threshold (float): the lower limit of dipole value for
        a mode to be considered active
    + frequency_span (float): df so that a mode within [f-df,f+df] 
        to be considered active, with f is the specified active frequency
    """

    if active_frequency:
        def mode_identifier(nmfreq, mu_list):
            nmfreq_ = np.tile(
                np.array(nmfreq)[np.newaxis,:], (len(active_frequency),1)
                )

            active_freq_ = np.tile(
                np.array(active_frequency)[:,np.newaxis], (1,len(nmfreq))
                )

            truth = np.any(
                np.isclose(nmfreq_, active_freq_,atol = frequency_span),
                axis = 0)

            truth2 = np.array(mu_list) > dipole_threshold
            result = np.zeros(len(nmfreq), dtype = bool)
            result[truth * truth2] = True # and operator

            return result

    else:
        def mode_identifier(nmfreq, mu_list):
            truth2 = np.array(mu_list) > dipole_threshold
            result = np.zeros(len(nmfreq), dtype = bool)
            result[truth2] = True

            return result

    return mode_identifier

class MoleculeEnsemble:
    '''
    Construct object to represent molecules ensemble of the same 
    chemical species.
    Init Args:
    + compositions (dict): 
    + Lx, Ly, Lz (floats): dimensions along x, y, and z of the box
        that contains the molecular ensemble. This means that the 
        positions of the molecules are randomly sampled within 
        (-Li/2, Li/2), i=x,y,z
    + T (float): the temperature the molecular ensemble is at
    + gaussian_output_path (dict): dictionary of path that point to the gaussian file,
        from which the vibrational and energy data is read.
    + maximum_sites (int): total number of sites that need to 
    Note: the data extract from gaussian_output_path is expected to be a dict
        with keys: 'energy', 'frequency', 'intensity', 'reduced_mass', 'dipole_strength',
        'dipole_moment', 'rotational_temperature', 'rotational_symmetry_number', and
        'molecular_mass'
    '''
    def __init__(
        self, 
        compositions, gaussian_output_path, 
        Lx, Ly, Lz, maximum_sites,
        active_frequency= None, frequency_span = 10, 
        dipole_threshold = 10,
        verbose = True, randomize = True, seed = None
        ):

        self.box_dim = np.array([Lx, Ly, Lz])

        # saving the compositions data
        self.compositions = compositions

        self.raw_data = {}; # for saving raw data from Gaussian output
        self.data = {};     # for saving data that has been converted to atomic units

        self.active_modes = {}  # dict of list of active mode for each species
        self.active_species = [] # list of dipole active species

        # sites are positions where dipole-active molecules of either reactants 
        # or products occupied sites are randomly generated before hand and 
        # fixed throughout the simulation in order to reduce the computation of mode function
        self.maximum_sites = maximum_sites
 
        active_mode_identifier = active_mode_identifier_generator(
            active_frequency = active_frequency, 
            dipole_threshold = dipole_threshold, 
            frequency_span = frequency_span
        )
        for spec in self.compositions.keys():
            # read and convert data
            raw_data = read_gaussian_out(gaussian_output_path[spec])
            self.raw_data.update({spec: raw_data})
            self.data.update(
                {spec: CONST.convert_data(
                    copy.deepcopy(self.raw_data[spec])
                    )})
            # identify active vibrational modes
            active_modes = active_mode_identifier(
                    nmfreq = raw_data['frequency'],
                    mu_list = raw_data['dipole_strength']
                    )
            # keep track of chemical species with active normal modes
            self.active_modes.update({spec: active_modes})
            # register if the species is dipole active
            if np.any(active_modes):
                self.active_species.append(spec)

        if randomize == True:
            self.sample(seed = seed)
        else:
            self.sites = np.zeros((self.maximum_sites, 3))
            self.rotation_matrices = np.tile(
                np.eye(3)[np.newaxis, :,:], (self.maximum_sites, 1,1)
            )

        if verbose:
            print('Density (molecule / atomic volume): ', self.maximum_sites / (Lx * Ly * Lz))

        # The occupations array contains symbols of species: e.g. from species array above
        # The i-th site and rotation matrix is of i-th species in the occupation
        # Sequentially generated based on active_species array, e.g. if [a,b,...] 
        # first N_a positions are occupied by species a, next N_b by b, ...
        self.occupations = []
        for spec in self.active_species:
            self.occupations += [spec] * self.compositions[spec]

        assert len(self.occupations) <= self.maximum_sites
        self.occupations = np.array(self.occupations)

    def get_molar(self):
        """
        Calculate the mol/L concentration based on total numbers occupations
        e.g. total numbers of molecules regardless of species in the Ensemble.
        Return:
            + the molarity of the system in mol/L
        """
        V = self.box_dim[0] * self.box_dim[1] * self.box_dim[2]
        molar = len(self.occupations) / V
        molar = molar / ((10 * CONST.a0)**3 * 6.02e23)
        return molar

    def sample(self, seed = None):
        """
        Sample the molecule position and rotation matrices
        Args:
            + seed (int): random seed
        """
        if seed: np.random.seed(seed)
        self.sites = np.hstack([
            np.random.uniform(low=0,high=self.box_dim[0],size=(self.maximum_sites,1)),
            np.random.uniform(low=0,high=self.box_dim[1],size=(self.maximum_sites,1)),
            np.random.uniform(low=0,high=self.box_dim[2],size=(self.maximum_sites,1)),
            ])
        self.rotation_matrices = sample_rotation_matrix_householder(self.maximum_sites)

    def update_composition(self, compositions):
        """
        Update the compositions of the Ensemble.
        This also updates the occupations of the molecules on 
        all pre-generated random sites
        Args:
        + compositions (dict):
        """
        assert sorted(compositions.keys()) == sorted(self.compositions.keys())
        for val in compositions.values():
            try:
                assert isinstance(val, int) or isinstance(val, np.int64)
            except AssertionError:
                raise Exception('Expect integer, receive', type(val))

        self.compositions = compositions

        self.occupations = []
        for spec in self.active_species:
            self.occupations += [spec] * self.compositions[spec]

        assert len(self.occupations) <= self.maximum_sites
        self.occupations = np.array(self.occupations)

    def lnQ(
        self, species, T , return_mode = 'sum'
        ):
        """
        Caculating the natural logarithm of the translational, rotational, electronic 
        partition function partition functions.
        - Args:
            + species (str): species whose parition function values are return in
                atomic units
            + T (float): temperature, if None provided, used values objects
                T attributes
            + return_modes ('array' or 'dict'): change the returns, see below
        - Returns:
        + return_modes == 'dict': return dictionary with keys as:
            > 'electronic': electronic (ground state) partition function
            > 'translation': translational partition function
            > 'rotation': rotational partition function
        + return_modes == 'array': Return np array with parition function values
            in order listed above
        + return_modes == 'sum: return a float which is the sum of TRE partition function
        """
        # define beta = (k_b*T)^-1
        beta = 1 / (CONST.Kb * T)
        data = self.data[species]

        # electronic partition function
        E_el = float(data['energy'])
        lnq_el = -beta * E_el

        # translational partition function
        m = data['molecular_mass']
        V = self.box_dim[0] * self.box_dim[1] * self.box_dim[2]
        lnq_trans = np.log(V * (m * CONST.Kb * T / (2 * np.pi)) ** 1.5)

        # rotational partition function
        sigma = data['rotational_symmetry_number']
        rotational_temperature = data['rotational_temperature']
        if  len(rotational_temperature) == 3:
            Theta = rotational_temperature[0] * \
                    rotational_temperature[1] * \
                    rotational_temperature[2]
        elif  len(rotational_temperature) == 1:
            Theta = float(rotational_temperature[0]) ** 3
        else:
            # catch exceptions
            raise Exception('Error in calculating rotational partition function!')
        lnq_rot = np.log((np.pi**0.5 / sigma) * (T**3 / Theta)**0.5)

        if return_mode == 'dict':
            dark_parition_function = {
                'eletronic':lnq_el, 'translation':lnq_trans, 
                'rotation':lnq_rot
                }
        elif return_mode == 'sum':
            dark_parition_function = lnq_el + lnq_trans + lnq_rot
        else: raise Exception("return_modes")

        return dark_parition_function

    def lnQvib(self, species, T, vib_type):
        """
        Calculate the vibrational partition function. 
        Args:
        + species (str): species whose parition function values are return in
            atomic units
        + T (float, optional): temperature, if None provided, used values objects
            T attributes
        + all_modes_dark (bool, optional): calculate the vibrational parition 
            function with all vibrational normal mode including inactive ones
        """
        # define beta = (k_b*T)^-1
        beta = 1 / (CONST.Kb * T)
        data = self.data[species]

        omega = self.get_modes(species=species, vib_type = vib_type, raw_data = False)

        q_vib = np.exp(-beta * omega / 2) / (1 - np.exp(-beta * omega))
        lnq_vib = np.sum(np.log(q_vib))

        return lnq_vib

    def get_modes(
        self, species, vib_type, dipole = False,
        raw_data = False, repeat = False
        ):
        """
        Return raw or converted frequencies and dipole moment of dipole-active
        or -inactive vibrational modes.
        Args:
            + active (bool or None): True to get dipole active modes, False for 
                dipole inactive mode, and None to get all modes
            + raw_data (bool, default False):
        Returns:
            + frequency (np.array): shape N for modes that are either bright or dark,
                either converted or not
            + dipole moment (np.array): shape N x 3
        """
        if raw_data == True: 
            data = self.raw_data[species]
        elif raw_data == False:
            data = self.data[species]
        else:
            raise Exception("Only True or False for raw_data arg")

        modes = self.active_modes[species]
        if repeat:
            N = self.compositions[species]
        elif not repeat:
            N = 1

        obs = 'dipole_strength' if dipole else 'frequency'

        if vib_type == 'inactive':
            return np.array(
                    np.tile(data[obs][~modes], N)
                    )
        elif vib_type == 'active': 
            return np.array(
                    np.tile(data[obs][modes], N)
                    )
        elif vib_type == 'all': 
            return np.array(
                    np.tile(data[obs]), N
                    )
        else: raise Exception("MoleculeEnsemble.get_modes expect 'active', 'inactive', and 'all', receive: ", 
            vib_type
            )

    def get_dipole_active_data(self):
        """
        Calculate all the data and arange in array for calculating Hessian 
        matrix.
        Returns:
        + metatdata (list): give information regarding the i-th element of any array in
            the result dict
        + result (dict): contains arrays data corresponding to keys:
                > dipole_moments
                > reduced_mass
                > frequency
            the data is aranged in m11, m12, ..., m1M, m21, ... , mMN with first index 
            (1->M) refer to the vibrational mode and the second index (1->N) refer to 
            the molecule
        """
        dipole_list = []
        omega_list = []
        red_mass_list = []
        spec_list = []
        sites_idx = []

        # iterate over all species with dipole active vibrational modes
        idx_start = 0
        for spec in self.active_species:
            N = self.compositions[spec]
            if N == 0: continue
        
            # get index of active dipole modes
            mode_idx = self.active_modes[spec]

            # get the dipole moment of the active mode index
            # shape M x 3
            trans_dipole = self.data[spec]['dipole_moment'][mode_idx]

            # generate a index that label each data point with index of the site that 
            # the molecule occupy
            spec_list += [spec] * N
            sites_idx_ = np.arange(idx_start, idx_start + N)
            idx_start = sites_idx_[-1]
            sites_idx_ = np.repeat(sites_idx_, trans_dipole.shape[0])
            sites_idx += list(sites_idx_)

            # tile for the number of molecules of that species
            # shape N x M x 3
            trans_dipole_ = np.tile(trans_dipole[np.newaxis,:,:], (N,1,1))

            # get rotation matrix and rotate the dipole
            # note that the i-th rotation apply to all dipole vectors of atoms at sites i-th
            rotation_matrix = self.rotation_matrices[:len(self.occupations),:,:][self.occupations == spec]
            rotated_dipole = np.einsum('nij,nmj->nmi',rotation_matrix,trans_dipole_)
    
            # reshape the dipole array
            # if the original is [[d1,d2],[d'1, d'2], ...]
            # -> [d1, d2, d'1, d'2, ...]
            dipole_list.append(rotated_dipole.reshape(-1,3))

            # reduced mass data
            # [m1, m2] -> [m1, m2, m1, m2, ...]
            red_mass = self.data[spec]['reduced_mass'][mode_idx]
            red_mass_list += list(red_mass) * N

            # omega data
            omega = self.data[spec]['frequency'][mode_idx]
            omega_list += list(omega) * N

        result = {
            'dipole_moment':    np.vstack(dipole_list), 
            'reduced_mass':     np.array(red_mass_list),
            'frequency':        np.array(omega_list)
            }
        return sites_idx, result

    def get_hessian_diag(self):
        """
        Calculate the diagonal element of the Hessian matrix for
        e.g. 2nd order derivative of Hamiltonian for canonical variable
        of matter, d^2 H/dq^2 = 1/m and d^2 H/dp^2 = m*omega^2
        """
        _, data = self.get_dipole_active_data()
        M = data['reduced_mass']
        w = data['frequency']

        dqdq = M * w ** 2
        dpdp = 1 / M

        return dqdq, dpdp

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

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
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

    T = 100;
    Lx = 100; Ly = 100; Lz = 100;

    composition = {
        'B':0, 
        'I':0, 
        'BI':1}
    gaussian_path_dict = {
        'B': 'gaussian_output/benzenef.out',
        'I': 'gaussian_output/iodine.out',
        'BI': 'gaussian_output/bzcomplexf.out',
    }

    molecules = MoleculeEnsemble(
        compositions=composition, 
        Lx=Lx,Ly=Ly,Lz=Lz,
        gaussian_output_path=gaussian_path_dict,
        active_frequency = None,#[3103,3111],
        frequency_span = 1, dipole_threshold = 20,
        maximum_sites = 7,
        verbose = False,
        randomize = False,
    )

    _, data = molecules.get_dipole_active_data()
    print(CONST.convert_wavenumber_cm(data['frequency']))

    #print(molecules.lnQ('B',T = T))
    #print(molecules.lnQvib('B',T = T, vib_type = 'active'))
    #print(molecules.lnQvib('B',T = T, vib_type = 'inactive'))
    #print(molecules.lnQvib('B',T = T, vib_type = 'all'))





