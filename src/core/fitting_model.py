import numpy as np

from scipy.optimize import minimize

class CurveFitting:
    def __init__(self, curve_type, order = 1):
        assert curve_type in ['zpve', 'at']
        self.curve_type = curve_type
        assert order >= 1 and isinstance(order, int)
        self.order = order

        if curve_type == 'zpve':
            self.no_params = 1 + self.order

        elif curve_type == 'at':
            self.no_params = 3

        self.param = np.zeros(self.no_params)

    def zpve(self, wf, param = None):
        
        param = self.param if param is None else param
        assert len(param) == self.order + 1
        g = param[0]

        zpve = 0
        for i in range(1,self.order + 1):
            zpve += ((-1)**(i+1)) * g**i / (wf + param[i])**(2 * i - 1)

        return zpve

    def Atvib(self, wf, param = None):

        param = self.param if param is None else param
        assert len(param) == 3
        return -param[0] * np.exp(param[1] / (param[2] + wf))

    def fit(self, omega_k, delta_a):
        if self.curve_type == 'zpve':
            loss = lambda param: np.sum(
                    (self.zpve(omega_k, param = param) - delta_a)**2
                )
        elif self.curve_type == 'at':
            loss = lambda param: np.sum(
                    (self.Atvib(omega_k, param = param) - delta_a)**2
                )

        result = minimize(
            loss, np.zeros(self.no_params) , tol=1e-20,
            #bounds = [(0, np.infty) for i in range(self.no_params)]
            )

        self.param = result['x']
        return result

    def __call__(self, omega_k):
        if self.curve_type == 'zpve':
            return self.zpve(omega_k) 
        elif self.curve_type == 'at':
            return self.Atvib(omega_k) 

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

