import numpy as np

class ChebyshevPolynomial:
    """
    The Chebyshev polynomial is function T_i(x):
        T_i(x) = a_i0 + a_i1 * x + a_i2 * x^2 + a_i3 * x^3 + ...
    Any function can be expressed by a linear combination of T_i:
        f(x) = c_0 T_0(x) + c_1 T_1(x) + c_2 T_2(x) + ...
    
    """
    def __init__(self, degree):
        self.degree = degree
        self.cheb_coef = np.zeros((degree, degree))
        self.cheb_coef[0,0] = 1
        self.cheb_coef[1,1] = 1

        for i in range(2, degree):
            curr = i - 1
            prev = i - 2
            foo = 2 * np.concatenate([np.array([0]), self.cheb_coef[curr,:-1]])
            self.cheb_coef[i,:] = foo - self.cheb_coef[prev,:]

        self.coef = np.zeros(degree)

    def fit(self, func):
        pass

if __name__ == '__main__':
    chebpoly = ChebyshevPolynomial(10)
    print(chebpoly.cheb_coef)
