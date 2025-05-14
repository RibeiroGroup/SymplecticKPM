import numpy as np
import constant as CONST

class VibThermoCalculator:
    """
    Vibrational Thermodynamics Calculator
    """
    def __init__(self, T):
        self.T = T
        self.beta = 1 / (CONST.Kb * T)

    def zpve(self, omega):
        zpve = omega / 2
        return zpve

    def lnQvib(self, omega):
        """
        Calculating ln(Q_vib) with Q_vib is the partition function
        of the quantum harmonic oscillators (QHO)
        Args:
        + omega (np.array of float): array of frequencies of QHO in a.u.
        + T (float): temperature
        Returns:
        + np.array: array of partiton function of all input QHO
        """
        #q_vib = np.exp(-beta * omega / 2) / (1 - np.exp(-beta * omega))
        q_vib = 0.5 / np.sinh(self.beta * omega / 2)
        lnq_vib = np.log(q_vib)
        return lnq_vib

    def helmholtz(self, omega, Sum = True):
        A = self.zpve(omega) + (1 / self.beta) * np.log(1 - np.exp(-self.beta * omega))

        if Sum:
            return np.sum(A)
        elif Sum is False:
            return A
        else:
            raise Exception('Expect Sum to be a boolean')

    def internal_energy(self, omega, Sum = True):
        E = self.zpve(omega) + omega / (np.exp(self.beta * omega) - 1)

        if Sum:
            return np.sum(E)
        elif Sum is False:
            return E
        else:
            raise Exception('Expect Sum to be a boolean')

    def entropy(self, omega = None, A = None, E = None, Sum = True):
        if (A is None) and (E is None) and (omega is not None):
            A = self.helmholtz(omega, Sum)
            E = self.internal_energy(omega, Sum)

        elif (A is not None) and (E is not None) and (omega is None):
            pass

        else:
            raise Exception('Unexpected arguments pattern!')

        return (E - A) / self.T


