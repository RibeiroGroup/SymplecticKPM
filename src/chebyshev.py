import numpy as np

class ChebyshevPolynomial:
    def __init__(self, X, order):
        self.set_X(X)
        self.order = order

    def set_X(self, X):
        self.X = X

    def fit(self, func):
        x = np.linspace(0.01, 0.99, self.order)  

         
