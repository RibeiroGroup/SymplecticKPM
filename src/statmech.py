import numpy as np
import constant as CONST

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
    beta = 1 / (CONST.Kb * T)
    #q_vib = np.exp(-beta * omega / 2) / (1 - np.exp(-beta * omega))
    q_vib = 0.5 / np.sinh(beta * omega / 2)
    lnq_vib = np.log(q_vib)
    return lnq_vib

def betaAvib(omega, T):
    """
    Calculate A_vib and A_vib is the Helmholtz energy of the Quantum 
    Harmonic Oscillators (QHO).
    Args:
    + omega (np.array of float): array of frequencies of QHO in a.u.
    + T (float): temperature
    Returns:
    + float: the total Helmholtz energy
    """
    return -np.sum(lnQvib(omega, T))

def Evib(omega, T):
    beta = 1 / (CONST.Kb * T)

    E = (omega / 2) * (1 / np.tanh(beta * omega / 2))
    return np.sum(E)
