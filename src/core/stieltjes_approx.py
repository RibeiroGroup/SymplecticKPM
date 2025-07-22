"""
This code aim to approximate f(A)b (f:R -> R; A\in R^(NxN); b\in R^N)
"""


import numpy as np

from scipy.interpolate import CubicSpline
from scipy.sparse.linalg import eigs

def geometric_progression():
    pass

class StieltjesApprox:
    """
    Main class for performing Stieltjes approximation
    Args:
        + x (np.array): array of x values (or also called knot) for constructing
            Cubic Spline
        + func (function): function
        + k (int): maximum number of iteration
    """
    def __init__(self, x, func, k):

        self.n = len(x) - 1

        self.xi     = np.zeros(self.n, 4)
        self.sigma  = np.zeros(self.n, k+1)
        self.eta    = np.zeros(self.n, k+1)
        self.mu     = np.zeros(self.n, k+2)
        self.mu1    = np.zeros(self.n, k+2)

        self.h = (x[1:] - x[:-1]) / 2
        self.g = (x[1:] + x[:-1]) / 2

        self.pp = CubicSpline(x, f(x))
        d = self.pp.c[0,:] 
        c = self.pp.c[1,:]
        e = self.pp.c[2,:]
        a = self.pp.c[3,:]

        dh3 = d * self.h ** 3
        ch2 = c * self.h ** 2
        eh1 = e * self.h

        xi[:,0] = 2.5    * dh3 + 1.5 * ch2 + eh + a
        xi[:,1] = (15/4) * dh3 + 2.0 * ch2 + eh
        xi[:,2] = 1.5    * dh3 + 0.5 * ch2
        xi[:,3] = 0.25   * dh3

        beta = np.sqrt(n * np.pi)
        mu[]

    def __call__(self, A, b):

        assert A.shape[0] == A.shape[1] and len(A.shape) == 2
        assert b.shape[0] == A.shape[0] and len(b.shape) == 1
        m = A.shape[0]

