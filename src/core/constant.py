from copy import deepcopy
import numpy as np
import scipy.constants as CONST

# Hartree energy
Eh,_,_ = CONST.physical_constants['Hartree energy']
m_au,_,_ = CONST.physical_constants['atomic mass constant']
a0,_,_ = CONST.physical_constants['Bohr radius']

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

def calculate_cavity_length(cavity_freq):
    return np.pi / (convert_wavenumber(cavity_freq) / c)

def calculate_cavity_Lx(maximum_freq, base_freq, max_nx):
    wx = np.sqrt(maximum_freq**2 - base_freq**2) / (2 * max_nx)
    return calculate_cavity_length(wx)

def convert_freq_to_spring_const(freq_au, mass = 1):
    return mass * freq_au**2

def compute_coupling_strength(rabi_splitting_cm, N, masses, frequencies_au):

    coupling_strength = float(convert_wavenumber(rabi_splitting_cm))

    for array in [masses, frequencies_au]:
        assert isinstance(array, float) or \
            (isinstance(array, np.ndarray) and len(array) == N)

    omega_r = coupling_strength * np.sqrt(masses) / np.sqrt(N)
    #omega_r *= np.sqrt(frequencies_au) 

    return omega_r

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

# Boltzmann constant in a.u.: Eh/K
Kb = CONST.k / Eh
c = 137


