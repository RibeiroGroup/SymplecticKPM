import numpy as np
import constant as CONST

def lnQvib(omega, T):
    beta = 1 / (CONST.Kb * T)
    q_vib = np.exp(-beta * omega / 2) / (1 - np.exp(-beta * omega))
    lnq_vib = np.log(q_vib)
    return lnq_vib

def betaAvib(omega, T):
    return -np.sum(lnQvib(omega, T))

def Evib(omega, T):
    beta = 1 / (CONST.Kb * T)

    E = omega * (0.5 + np.exp(-beta * omega) / (1 - np.exp(-beta * omega)))
    return np.sum(E)
