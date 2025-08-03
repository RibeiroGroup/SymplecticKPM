import numpy as np

from scipy.optimize import minimize

class CurveFitting:
    def __init__(self, curve_type):
        assert curve_type in ['zpve', 'at']
        self.param = None

    def zpve(self, omega_k, param = None):
        param = self.param if param is None else param
        return param[0] / (param[1] + omega_k)

    def fit(self, omega_k, delta_a):
        model = lambda param: self.zpve(omega_k, param = param)
        loss = np.sum(
            (model(omega_k) - delta_a)**2
        )
        result = minimize(loss, np.zeros(2), tol=1e-9)
        self.param = param

    def __call__(self, omega_k):
        return self.zpve(omega_k) 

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

