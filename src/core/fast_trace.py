import numpy as np
import matplotlib.pyplot as plt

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

    def fit(self, func, domain = (0,1)):
        xmin, xmax = domain
        x = np.linspace(xmin, xmax, self.degree)
        X = np.vstack([x**i for i in range(self.degree)])

        AX = np.einsum('ij,jk->ik',self.cheb_coef,X)

        Y = func(x)
        self.W = np.einsum('i,ij->j', Y, np.linalg.inv(AX))

    def predict(self, x):
        assert isinstance(x, np.ndarray)
        X = np.vstack([x**i for i in range(self.degree)])

        AX = np.einsum('ij,jk->ik',self.cheb_coef,X)

        Y_pred = np.einsum('i,ij->j', self.W, AX)

        return Y_pred

if __name__ == '__main__':
    func = lambda x: np.log(1 / np.sinh(x))
    chebfunc = ChebyshevPolynomial(15)
    chebfunc.fit(func,(0.001,1))

    X = np.linspace(0.001,1,100)
    Y_pred = chebfunc.predict(X)

    fig,ax = plt.subplots()
    ax.plot(X, func(X), c = 'red')
    ax.scatter(X, Y_pred)

    fig.savefig('figure/chebyshev_test.jpeg',dpi=600)
