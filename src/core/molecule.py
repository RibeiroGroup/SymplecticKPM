import re
import copy
import argparse
from copy import deepcopy

import numpy as np
import matplotlib.pyplot as plt

from constant import a0, to_cm, convert_wavenumber, \
    convert_mass, convert_mass, convert_dipole

#from utils import sample_rotation_matrix_householder, read_gaussian_out

class GenMoleculeEnsemble:
    def __init__(
        self, quantity, Lx, Ly, Lz, frequency, dipole_moment,
        reduced_mass = 1, verbose = True, randomize = True, seed = None
        ):

        self.box_dim = np.array([Lx, Ly, Lz])
        self.V = Lx * Ly * Lz

        # saving the compositions data
        self.N = quantity
        self.num_active_modes_per_site = 1

        try:
            assert isinstance(dipole_moment, np.ndarray) and dipole_moment.shape[0] == 3\
                and len(dipole_moment.shape) == 1
        except AssertionError:
            raise Exception('Expect dipole_moment to have shape of (3,)')

        self.data = {
            "frequency": frequency,
            "dipole_moment":np.array([dipole_moment]),
            "reduced_mass":reduced_mass
        }

        if randomize == True:
            self.sample(seed = seed)
        else:
            sites = np.array([
                    np.random.uniform(low=0,high=self.box_dim[0]),
                    np.random.uniform(low=0,high=self.box_dim[0]),
                    np.random.uniform(low=0,high=self.box_dim[0])
                    ])
            self.sites = np.tile(
                    sites[np.newaxis, :], (self.N,1)
                    )
            self.rotation_matrices = np.tile(
                np.eye(3)[np.newaxis, :,:], (self.N, 1,1)
            )

    def sample(self, seed = None):
        """
        Sample the molecule position and rotation matrices
        Args:
            + seed (int): random seed
        """
        if seed: np.random.seed(seed)
        self.sites = np.hstack([
            np.random.uniform(low=0,high=self.box_dim[0],size=(self.N,1)),
            np.random.uniform(low=0,high=self.box_dim[1],size=(self.N,1)),
            np.random.uniform(low=0,high=self.box_dim[2],size=(self.N,1)),
            ])
        self.rotation_matrices = sample_rotation_matrix_householder(self.N )

    def get_property(self, prop):
        """
        Get property of species.
        Args:
        + spec (str): name of the species
        + prop (str): name of the property. This should be identical to the 
            key in the data dictionary.
        + dipole_active (True, False, or None): True/False to return data correspond to 
            dipole active/inactive modes, None to return all.
        + tile (True or False):
        """

        data = self.data[prop]

        return data

    def get_all_sites_active_modes_property(self, prop, rotate = True):
        """
        Get dipole active vibrational data for each site. Therefore the property only
        limit to 'reduced_mass', 'frequency', 'dipole_strength', and 'dipole_moment'.
        """
        
        assert prop in ['frequency', 'dipole_moment', 'reduced_mass']
        all_sites_data = [self.get_property(prop) for i in range(self.N)]

        if prop == 'dipole_moment':
            all_sites_data = np.vstack(all_sites_data)
        else:
            all_sites_data = np.hstack(all_sites_data)

        if rotate and prop == 'dipole_moment':
            rotation_matrices = np.repeat(
                self.rotation_matrices, self.num_active_modes_per_site, axis = 0)

            all_sites_data = np.einsum('nij,ni->nj', rotation_matrices, all_sites_data)

        return all_sites_data

class MoleculeEnsemble:
    '''
    Construct object to represent molecules ensemble of the same 
    chemical species.
    Init Args:
    + compositions (dict): 
    + gaussian_output_path (dict): dictionary of path that point to the gaussian file,
        from which the vibrational and energy data is read.
    + Lx, Ly, Lz (floats): dimensions along x, y, and z of the box
        that contains the molecular ensemble. This means that the 
        positions of the molecules are randomly sampled within 
        (-Li/2, Li/2), i=x,y,z
    + maximum_sites (int): total number of sites that need to generated
    + active_frequency (float or None): the frequency that modes will be determined as
        dipole active (also see frequency_span). If given None, all modes will be active.
    + frequency_span (float): 
    + dipole_threshold (float): the minimum threshold of dipole strength for a vibrational modes 
        to be dipole active
    + frequency_threshold (float): the minimum threshold of frequency for a vibrational modes 
        to be dipole active

    Note: the data extract from gaussian_output_path is expected to be a dict
        with keys: 'energy', 'frequency', 'intensity', 'reduced_mass', 'dipole_strength',
        'dipole_moment', 'rotational_temperature', 'rotational_symmetry_number', and
        'molecular_mass'
    '''
    def __init__(
        self, 
        compositions, gaussian_output_path, Lx, Ly, Lz, 
        active_frequency = None, frequency_cutoff = 0, frequency_span = 10, 
        dipole_threshold = 0, intensity_threshold = 0,
        verbose = True, randomize = True, seed = None
        ):

        self.box_dim = np.array([Lx, Ly, Lz])
        self.V = Lx * Ly * Lz

        # saving the compositions data
        self.compositions = compositions

        self.data = {};     # for saving data that has been converted to atomic units

        self.active_modes = {}  # dict of list of active mode for each species
        self.active_species = [] # list of dipole active species

        self.N_active = 0 # Number of dipole active molecule
 
        for spec in self.compositions.keys():
            # read and convert data
            raw_data = read_gaussian_out(gaussian_output_path[spec])
            self.data.update({spec: convert_data(raw_data)})

            # identify active vibrational modes
            nmfreq = np.array(raw_data['frequency'])

            active_modes = nmfreq > frequency_cutoff

            mu_list = np.array(raw_data['dipole_strength'])
            active_modes *= mu_list > dipole_threshold

            intensity = np.array(raw_data['intensity']) 
            active_modes *= intensity > intensity_threshold

            # if active_frequency is not None, only frequency around this arg (up to the 
            # threshold parameter) is chosen to be active
            if active_frequency:
                foo = np.repeat(np.array([active_frequency]), len(nmfreq))
                active_modes *= np.isclose(nmfreq, foo, atol = frequency_span)

            # keep track of chemical species with active normal modes
            self.active_modes.update({spec: active_modes})
            # register if the species is dipole active
            if np.any(active_modes) and self.compositions[spec] > 0:
                self.active_species.append(spec)
                self.N_active += self.compositions[spec]

        # generate random sites (positions) and rotation matrices
        if randomize == True:
            self.sample(seed = seed)
        else:
            self.sites = np.zeros((self.N_active, 3))
            self.rotation_matrices = np.tile(
                np.eye(3)[np.newaxis, :,:], (self.N_active, 1,1)
            )

        # The occupations array contains symbols of species: e.g. from species array above
        # The i-th site and rotation matrix is of i-th species in the occupation
        # Sequentially generated based on active_species array, e.g. if [a,b,...] 
        # first N_a positions are occupied by species a, next N_b by b, ...
        self.occupations = []
        self.num_active_modes_per_site = []

        for spec in self.active_species:
            self.occupations += [spec] * self.compositions[spec]
            self.num_active_modes_per_site += [np.sum(self.active_modes[spec])] * self.compositions[spec]

        self.occupations = np.array(self.occupations)
        self.num_active_modes_per_site = np.array(self.num_active_modes_per_site)

    def get_molar(self):
        """
        Calculate the mol/L concentration based on total numbers occupations
        e.g. total numbers of molecules regardless of species in the Ensemble.
        Return:
            + the molarity of the system in mol/L
        """
        V = self.box_dim[0] * self.box_dim[1] * self.box_dim[2]
        molar = len(self.occupations) / V
        molar = molar / ((10 * a0)**3 * 6.02e23)
        return molar

    def sample(self, seed = None):
        """
        Sample the molecule position and rotation matrices
        Args:
            + seed (int): random seed
        """
        if seed: np.random.seed(seed)
        self.sites = np.hstack([
            np.random.uniform(low=0,high=self.box_dim[0],size=(self.N_active,1)),
            np.random.uniform(low=0,high=self.box_dim[1],size=(self.N_active,1)),
            np.random.uniform(low=0,high=self.box_dim[2],size=(self.N_active,1)),
            ])
        self.rotation_matrices = sample_rotation_matrix_householder(self.N_active)

    def get_property(self, spec, prop, dipole_active = None, tile = False):
        """
        Get property of species.
        Args:
        + spec (str): name of the species
        + prop (str): name of the property. This should be identical to the 
            key in the data dictionary.
        + dipole_active (True, False, or None): True/False to return data correspond to 
            dipole active/inactive modes, None to return all.
        + tile (True or False):
        """
        try:
            assert prop in self.data[spec].keys()
        except AssertionError:
            raise Exception('prop must be in ', list(self.data[spec].keys()))

        data = self.data[spec][prop]

        assert isinstance(dipole_active, bool) or (dipole_active is None)
        if dipole_active is not None:
            filter_ = self.active_modes[spec] if dipole_active else ~self.active_modes[spec]
            data = data[filter_]

        return data

    def get_all_sites_active_modes_property(self, prop, rotate = True):
        """
        Get dipole active vibrational data for each site. Therefore the property only
        limit to 'reduced_mass', 'frequency', 'dipole_strength', and 'dipole_moment'.
        """
        
        assert prop in ['frequency', 'dipole_moment', 'reduced_mass', 'dipole_strength']
        all_sites_data = []
        for i, spec in enumerate(self.occupations):
            data = self.get_property(spec=spec, prop=prop, dipole_active=True)
            all_sites_data.append(data)

        if prop == 'dipole_moment':
            all_sites_data = np.vstack(all_sites_data)
        else:
            all_sites_data = np.hstack(all_sites_data)

        if rotate and prop == 'dipole_moment':
            rotation_matrices = np.repeat(
                self.rotation_matrices, self.num_active_modes_per_site, axis = 0)

            all_sites_data = np.einsum('nij,ni->nj', rotation_matrices, all_sites_data)

        return all_sites_data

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

def read_gaussian_out(PATH):
    with open(PATH,'r') as handle:
       lines = handle.readlines()

    number_pattern = r'[-+]?\d*\.\d+|\d+\.?'

    frequencies = []
    ir_intensity = []
    dip_strength = []
    dip_trans_moment = []
    red_masses = []

    read_elec_dipole_section_flag = False

    for i, line in enumerate(lines):
        if 'SCF Done' in line:
            # for each line with "SCF Done", look for all numbers in the line
            numbers_in_SCF_done_line = re.findall(number_pattern, line)

        if 'Frequencies' in line:
            numbers_in_freq_lines = re.findall(number_pattern, line)
            assert len(numbers_in_freq_lines) <= 3
            frequencies += [float(freq) for freq in numbers_in_freq_lines]

        if 'IR Inten' in line:
            numbers_in_irinten_lines = re.findall(number_pattern, line)
            assert len(numbers_in_freq_lines) == len(numbers_in_irinten_lines)
            ir_intensity += [float(inten) for inten in numbers_in_irinten_lines]

        if 'Dip. str.' in line:
            numbers_in_dipstr_lines = re.findall(number_pattern, line)
            assert len(numbers_in_freq_lines) == len(numbers_in_dipstr_lines)
            dip_strength += [float(dip) for dip in numbers_in_dipstr_lines]

        if 'Red. masses' in line:
            numbers_in_redmass_lines = re.findall(number_pattern, line)
            assert len(numbers_in_freq_lines) == len(numbers_in_redmass_lines)
            red_masses += [float(mass) for mass in numbers_in_redmass_lines]

        if 'Electric dipole transition moment' in line:
            numbers_in_ediptran_lines = (line.split(':')[1]).split()
            numbers_in_ediptran_lines = [float(num.replace('D','e')) for num in numbers_in_ediptran_lines]
            assert len(numbers_in_ediptran_lines) == 3
            dip_trans_moment += [[float(dip) for dip in numbers_in_ediptran_lines]]

        if 'Rotational temperature' in line:
            numbers_in_rottemp_line = re.findall(number_pattern, line)
            rotational_temperature = [float(num) for num in numbers_in_rottemp_line]

        if 'Molecular mass' in line:
            numbers_in_line = re.findall(number_pattern, line)
            assert len(numbers_in_line) == 1
            molecular_mass = float(numbers_in_line[0])

        if 'Rotational symmetry number' in line:
            numbers_in_line = re.findall(number_pattern, line)
            assert len(numbers_in_line) == 1
            rot_sym_number = float(numbers_in_line[0])

        if read_elec_dipole_section_flag:
            def foo(line):
                num = line.split()[1]
                num = num.split('D')
                return float(num[0]) * 10 ** float(num[1])
            if 'x  ' in line:
                electric_dipole[0] = foo(line)
            elif 'y  ' in line:
                electric_dipole[1] = foo(line)
            elif 'z  ' in line:
                electric_dipole[2] = foo(line)
                read_elec_dipole_section_flag = False

        if 'Electric dipole moment (dipole orientation)' in line:
            read_elec_dipole_section_flag = True
            electric_dipole = np.zeros(3)

    assert len(numbers_in_SCF_done_line) <= 3
    if len(numbers_in_SCF_done_line) == 3:
        scf_energy = float(numbers_in_SCF_done_line[1])

    result = {
        'energy':scf_energy,
        'frequency': np.array(frequencies),
        'intensity':np.array(ir_intensity),
        'reduced_mass':np.array(red_masses),
        'dipole_strength':np.array(dip_strength),
        'dipole_moment':np.array(dip_trans_moment),
        'rotational_temperature':np.array(rotational_temperature),
        'rotational_symmetry_number':rot_sym_number,
        'molecular_mass':molecular_mass,
        }

    try:
        result.update({'electric_dipole':electric_dipole})
    except:
        pass

    return result

def convert_data(raw_data):

    data = deepcopy(raw_data)
    data.update({
        "energy": raw_data['energy']
        }) #convert to Hartree

    data.update({
        "frequency": convert_wavenumber(raw_data['frequency'])
        }) #convert to (time a.u)^-1

    data.update({
        "reduced_mass": convert_mass(raw_data['reduced_mass'])
        }) #convert to (mass a.u.)

    data.update({
        "dipole_moment": convert_dipole(raw_data['dipole_moment'])
        }) #convert to e.a_0 (dipole a.u.)

    dipstr = np.array(raw_data['dipole_strength'])
    data.update({
        "dipole_strength": convert_dipole(np.sqrt(dipstr))**2
        }) #convert to (e.a_0)^2

    data.update({
        "molecular_mass": convert_mass(raw_data['molecular_mass'])
        }) #convert to (mass a.u.), caution big number

    return data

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
        'B':2, 
        'I':0, 
        'BI':3}
    ROOT = '/Users/macbook/code/chemeq_optcav/src/gaussian_output'
    gaussian_path_dict = {
        'B': ROOT + '/benzenef.out',
        'I': ROOT + '/iodine.out',
        'BI': ROOT + '/bzcomplexf.out',
    }

    molecules = MoleculeEnsemble(
        compositions=composition, 
        Lx=Lx,Ly=Ly,Lz=Lz,
        gaussian_output_path=gaussian_path_dict,
        active_frequency = 3105,
        frequency_span = 10, dipole_threshold = 20,
        verbose = False,
        randomize = False,
    )

    print(molecules.data['B'].keys())

    freq_list = to_cm(molecules.get_all_sites_active_modes_property('frequency'))
    redmass = molecules.get_all_sites_active_modes_property('reduced_mass')
    mu_list = molecules.get_all_sites_active_modes_property('dipole_moment')

    for i, freq in enumerate(freq_list):
        print('{:.2f} \t {:.2f} \t {}'.format(freq, redmass[i], mu_list[i]))

