import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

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

    def fit(self, func, domain = (0,1), n_samples = 100):
        xmin, xmax = domain
        x = np.linspace(xmin, xmax, self.degree)
        X = np.vstack([x**i for i in range(self.degree)])

        AX = np.einsum('ij,jk->ik',self.cheb_coef,X)

        Y = func(x)
        self.lm = LinearRegression(fit_intercept = False)
        self.lm.fit(AX.T, Y)

    def predict_(self, x):
        assert isinstance(x, np.ndarray)
        X = np.vstack([x**i for i in range(self.degree)])

        AX = np.einsum('ij,jk->ik',self.cheb_coef,X)

        Y_pred = self.lm.predict(AX.T)

        return Y_pred

    def predict(self, X):
        assert isinstance(X, np.ndarray)
        assert len(X.shape) == 2
        assert X.shape[0] == self.degree

        AX = np.einsum('ij,jk->ik',self.cheb_coef,X)

        Y_pred = self.lm.predict(AX.T)

        return Y_pred

def stochastic_trace(M, n_vec, order = 1):
    stocvec = np.random.choice([-1,1],size = (M.shape[1], n_vec))
    vec = stocvec
    for i in range(order):
        vec = np.einsum('ij,jk->ik', M, vec)
    foo =  np.einsum('ik,ik->k', stocvec, vec)
    return np.mean(foo)
    

if __name__ == '__main__':
    func1 = lambda x: np.sqrt(x)
    func2 = lambda x: np.log(1 - np.exp(-x))

    fig,ax = plt.subplots(1,3, figsize = (15,4))

    chebfunc = ChebyshevPolynomial(20)
    chebfunc.fit(func1,(0.01,1), n_samples = 1000)

    X = np.linspace(0.01,1,1000)
    Y_pred1 = chebfunc.predict_(X)

    ax[0].plot(X, func1(X), c = 'red')
    ax[0].scatter(X, Y_pred1)

    chebfunc = ChebyshevPolynomial(20)
    chebfunc.fit(func2,(0.01,1), n_samples = 1000)

    Y_pred2 = chebfunc.predict_(X)

    ax[1].plot(X, func2(X), c = 'red')
    ax[1].scatter(X, Y_pred2)

    ax[2].plot(X, func1(X) + func2(X), c = 'red')
    ax[2].scatter(X, Y_pred1 + Y_pred2)

    fig.savefig('figure/chebyshev_test.jpeg',dpi=600)
