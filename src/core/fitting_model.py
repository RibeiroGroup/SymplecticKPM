import numpy as np

from scipy.optimize import minimize

def mean_field_polariton(omega_f, omega_m, g, up):
    omega_p = np.sqrt(4 * g**2 * omega_f) 

class MeanFieldZPVE:
    """
    This model will attempt to fit ZPVE and A^T     
    """
    def __init__(self):
        pass

    def fit(self, omega, dZPVE, dAT):
        zpve = lambda p: p[0] / (omega + p[1]) 
        at = lambda p: -p[0] * np.exp(p[1] / (p[2] + omega))

    def __call__(self, omega):
        pass

