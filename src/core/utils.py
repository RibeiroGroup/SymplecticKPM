import argparse
import re
import math
from tqdm import tqdm

import numpy as np
import scipy.constants as CONST

# Hartree energy
Eh,_,_ = CONST.physical_constants['Hartree energy']
m_au,_,_ = CONST.physical_constants['atomic mass constant']
a0,_,_ = CONST.physical_constants['Bohr radius']

# Boltzmann constant in a.u.: Eh/K
Kb = CONST.k / Eh
c = 137

def convert_wavenumber(array):
    """
    Convert wavenumber in cm^-1 to frequency in (time a.u.)^-1
    Args:
    + array (np.array or list): array of wavenumbers
    """
    array = np.array(array)
    freq =  (CONST.c * 10**2) * array * CONST.h / Eh
    return freq

def to_cm(array):
    """
    Convert wavenumber back to  cm^-1 from (time a.u.)^-1
    Args:
    + array (np.array or list): array of wavenumbers
    """
    array = np.array(array)
    freq =  array / ((CONST.c * 10**2) * CONST.h / Eh)
    return freq

def convert_mass(array):
    """
    Convert mass in Dalton to a.u.
    Args:
    + array (np.array or list): array of mass
    """
    array = np.array(array)
    mass =  array * m_au / CONST.m_e
    return mass

def convert_dipole(array):
    """
    Convert dipole from 1e-20 statC.cm (e.g. Gaussian output) to a.u.
    Args:
    + array (np.array or list): array of dipole
    """
    array = np.array(array)
    # Note: dipole strength in Gaussian has 10^-40, not 10^-44
    #dipole =  array * 1e-20 * np.sqrt(4 * np.pi * CONST.epsilon_0) 

    dipole =  array * 1e-20 * np.sqrt(np.pi * 4 * CONST.epsilon_0 * 1e-3 * 1e-6)
    #dipole =  array * 1e-20 * 3.33564e-10
    dipole /= (1e2  * CONST.e * a0)

    return dipole
def calculate_cavity_length(cavity_freq):
    return np.pi / (convert_wavenumber(cavity_freq) / c)

def generate_all_kvector(cavity, max_frequency, min_frequency = 0):

    Lx, Ly, Lz = cavity.box_dim

    nxmax = int(convert_wavenumber(max_frequency) * Lx / (np.pi * c)) + 1
    nymax = int(convert_wavenumber(max_frequency) * Ly / (np.pi * c)) + 1
    nzmax = int(convert_wavenumber(max_frequency) * Lz / (np.pi * c)) + 1

    k_vec_int = np.array(list(itertools.product(
        np.arange(nxmax), np.arange(nymax), np.arange(0, nzmax)
    )))

    #q_comb = np.array(
    #    list(itertools.combinations_with_replacement(np.arange(nxmax), 2))
    #)

    #k_vec_int = np.vstack(
    #    [np.hstack([q_comb, np.ones((q_comb.shape[0], 1)) * z]) for z in np.arange(0,nzmax)]
    #)
    
    k_vec_int = np.delete(k_vec_int, 0, axis = 0)

    _, omega = cavity.calculate_kvector(k_vec_int)
    omega = CONST.to_cm(omega)
    
    k_vec_int = k_vec_int[(omega < max_frequency) * (omega > min_frequency)]

    return k_vec_int
    
def power_iteration(
    operator, vec, max_iter = 100, tol = 1e-5
    ):
    """
    Using of the power iteration to search the largest eigenvalue
    of the operator.
    """
    assert len(vec.shape) == 1 and len(vec) == operator.N * 2

    b_curr = vec[np.newaxis,:]

    eigenvalues = []
    lamb_prev = 100

    for i in range(max_iter):
        Ab = -operator._J(operator.vecdot(operator._J(operator.vecdot(b_curr))))

        b_next = Ab / np.linalg.norm(Ab[0])

        lamb = b_next[0].T @ Ab[0] / np.linalg.norm(b_next[0])
        lamb = np.sqrt(lamb)

        eigenvalues.append(lamb)

        if abs(lamb - lamb_prev) <= tol:
            break

        b_curr = b_next
        lamb_prev = lamb

    return eigenvalues[-1]

def power_iteration_(
    K, J, vec, max_iter = 1000, tol = 1e-10
    ):
    """
    Using of the power iteration to search the largest eigenvalue
    of the operator.
    """
    assert len(vec.shape) == 1

    b_curr = vec[np.newaxis,:]

    eigenvalues = []
    lamb_prev = 100

    for i in range(max_iter):
        Ab = -J(K(J(K(b_curr))))

        b_next = Ab / np.linalg.norm(Ab[0])

        lamb = b_next[0].T @ Ab[0] / np.linalg.norm(b_next[0])
        lamb = np.sqrt(lamb)

        eigenvalues.append(lamb)

        if abs(lamb - lamb_prev) <= tol:
            break

        b_curr = b_next
        lamb_prev = lamb

    return eigenvalues[-1]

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
        elif isinstance(gamma, float):
            self.gamma = gamma
        elif gamma is None:
            pass
        else:
            raise Exception('Not support data type: ', type(gamma))

        super().__init__(discrete_points, scale)

    def kernel(self, x, xref):
        if isinstance(self.gamma, np.ndarray):
            gamma = np.tile(self.gamma[np.newaxis, :], (len(x), 1))

        else:
            gamma = self.gamma

        denom = np.sqrt(2 * np.pi) * gamma

        gauss = np.exp(-0.5 * (x - xref) ** 2 / gamma ** 2)

        return gauss / denom

def getJK(K):
    n = int(K.shape[0] / 2)

    JK = np.zeros(K.shape)
    JK[:n,:n] =  K[n:,:n] #
    JK[n:,n:] = -K[:n,n:] #
    JK[n:,:n] = -K[:n,:n]
    JK[:n,n:] =  K[n:,n:]

    return JK


