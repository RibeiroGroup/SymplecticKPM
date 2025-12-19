import argparse
import re
import math
from tqdm import tqdm

import numpy as np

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
        'molecular_mass':molecular_mass
        }

    return result

class BaseKernelDOS:
    def __init__(self, discrete_points, scale = None):
        self.xref = discrete_points
        self.nref = len(self.xref)
        if scale is None:
            self.scale = np.ones(self.nref)
        else:
            assert scale.shape[0] == self.nref
            self.scale = scale

    def kernel(self, x, xref):
        pass

    def __call__(self, x, batch_size = 100):
    
        num_batch = math.ceil(len(self.xref) / batch_size)

        result = 0

        for i in tqdm(range(num_batch)):

            xref = np.tile(self.xref[np.newaxis , i * batch_size : (i+1) * batch_size], (len(x), 1))

            n = xref.shape[1]

            scale = np.tile(self.scale[np.newaxis, i * batch_size : (i+1) * batch_size], (len(x), 1))

            x_ = np.tile(x[:, np.newaxis], (1 , n))

            result += np.sum(self.kernel(x_, xref) * scale, axis = 1)

        return result

class GaussianKernelDOS(BaseKernelDOS):
    def __init__(self, discrete_points, scale = None, gamma = None):
        if isinstance(gamma, np.ndarray):
            assert len(gamma) == len(discrete_points)
            self.gamma = gamma
        if isinstance(gamma, float):
            self.gamma = gamma
        elif gamma is None:
            pass
        else:
            raise Exception

        super().__init__(discrete_points, scale)

    def kernel(self, x, xref):
        if isinstance(self.gamma, np.ndarray):
            gamma = np.tile(self.gamma[np.newaxis, :], (len(x), 1))

        else:
            gamma = self.gamma

        denom = np.sqrt(2 * np.pi) * gamma

        gauss = np.exp(-0.5 * (x - xref) ** 2 / gamma ** 2)

        return gauss / denom




