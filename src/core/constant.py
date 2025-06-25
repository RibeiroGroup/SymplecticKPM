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
    Convert dipole from 1e-22 statC.cm (e.g. Gaussian output) to a.u.
    Args:
    + array (np.array or list): array of dipole
    """
    array = np.array(array)
    dipole =  array * 1e-22 * np.sqrt(4 * np.pi * CONST.epsilon_0) 
    dipole /= (1e2  * CONST.e * a0)

    return dipole

def convert_data(raw_data, replace_dipole_str_w_magnitude = True):

    data = raw_data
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
    if replace_dipole_str_w_magnitude:
        del data['dipole_strength']
        data.update({
            "dipole_magnitude": convert_dipole(np.sqrt(dipstr))
            }) #convert to (e.a_0)
    else:
        data.update({
            "dipole_strength": convert_dipole(np.sqrt(dipstr))**2
            }) #convert to (e.a_0)^2

    data.update({
        "molecular_mass": convert_mass(raw_data['molecular_mass'])
        }) #convert to (mass a.u.), caution big number

    return data

# Boltzmann constant in a.u.: Eh/K
Kb = CONST.k / Eh
c = 137


