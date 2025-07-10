"""
Collection of function for calculating thermodynamics functions
"""
import numpy as np
import scipy.constants as CONST

Eh,_,_ = CONST.physical_constants['Hartree energy']
Kb = CONST.k / Eh

def beta(T):
    """
    Calculate the invert temperature in atomic unit
    Args:
        + T (float): temperature in K
    Return:
        + float: 1 / (kT) in atomic unit
    """
    return 1 / (Kb * T)

def entropy(A, E, T):
    return (E - A) / T

def zpve(omega):
    """
    Calculating the zero-point vibrational energy
    """
    return omega / 2

def lnQvib(omega, T):
    """
    Calculating ln(Q_vib) with Q_vib is the partition function
    of the quantum harmonic oscillators (QHO)
    Args:
    + omega (np.array of float): array of frequencies of QHO in a.u.
    + T (float): temperature
    Returns:
    + np.array: array of partiton function of all input QHO
    """
    #lnq_vib = np.log(0.5 / np.sinh(beta(T) * omega / 2))
    lnq_vib = np.log(np.exp(-beta(T) * omega / 2) / (1 - np.exp(-beta(T) * omega)))
    return lnq_vib

def lnQel(E_el, T):
    return -beta(T) * E_el

def lnQtrans(m, V, T):
    return np.log(V * (m * Kb * T / (2 * np.pi)) ** 1.5)

def lnQrot(rot_temp, sigma, T):
    """
    Calculating natural logarithm of the rotational partition function
    Args:
    + rot_temp (list): rotational temperature, retrievable from Gaussian 
        calculation output
    + sigma (int): symmetry number, also retrievable from Gaussian 
        calculation output
    + T (float): temperature
    """
    if  len(rot_temp) == 3:
        Theta = rot_temp[0] * rot_temp[1] * rot_temp[2]
    elif  len(rot_temp) == 1:
        Theta = float(rot_temp[0]) ** 3
    else:
        # catch exceptions
        raise Exception('Error in calculating rotational partition function!')
    lnq_rot = np.log((np.pi**0.5 / sigma) * (T**3 / Theta)**0.5)
    return lnq_rot

def helmholtz(lnQ, T):
    return - Kb * T * lnQ

def Avib(frequency, T):
    return helmholtz(lnQvib(frequency, T), T) 

def ATvib(frequency,T, coef = 1):
    """
    Calculate the temperature dependent part of Avib, e.g. Avib - zpve
    """
    return Kb * T * np.log(1 - np.exp(-beta(T) * coef * frequency))

def Evib(omega, beta):
    return zpve(omega) + omega / (np.exp(beta * omega) - 1)
