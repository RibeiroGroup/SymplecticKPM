import numpy as np

from scipy.optimize import minimize

class Basic:
    """
    This model will attempt to fit ZPVE and A^T (all are delta_p, which means that
    they are increment per wavevector). 
    """
    def __init__(self):
        pass

    def fit(self, omega, dZPVE, dAT):
        zpve = lambda p: p[0] / (omega + p[1]) 
        at = lambda p: -p[0] * np.exp(p[1] / (p[2] + omega))

    def __call__(self, omega):
        pass

