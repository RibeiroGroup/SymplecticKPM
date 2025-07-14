import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge

class PowerSeries:
    def __init__(self, degree):
        self.degree = degree

    def poly(self,x):
        return np.array([x**i for i in range(self.degree+1)]).T

    def fit(self,func,domain = (0,10), n_samples = 100):
        x = np.linspace(domain[0], domain[1], n_samples)
        self.coef = np.polyfit(x, func(x), deg = self.degree) 

    def predict(self, x_poly):
        assert len(x_poly.shape) == 2
        return np.einsum('i,ij->j',self.coef,x_poly)

class ChebyshevPolynomial:
    """
    The Chebyshev polynomial is function T_i(x):
        T_i(x) = a_i0 + a_i1 * x + a_i2 * x^2 + a_i3 * x^3 + ...
    Any function can be expressed by a linear combination of T_i:
        f(x) = c_0 T_0(x) + c_1 T_1(x) + c_2 T_2(x) + ...
    
    """
    def __init__(self, degree):
        self.degree = degree
        self.cheb_coef = np.zeros((degree+1, degree+1))
        self.cheb_coef[0,0] = 1
        self.cheb_coef[1,1] = 1

        for i in range(2, degree+1):
            curr = i - 1
            prev = i - 2
            foo = 2 * np.concatenate([np.array([0]), self.cheb_coef[curr,:-1]])
            self.cheb_coef[i,:] = foo - self.cheb_coef[prev,:]

    def fit(self, func, domain = (0,1), n_samples = 100, alpha = 0.1):
        xmin, xmax = domain
        x = np.linspace(xmin, xmax, self.degree)
        X = np.vstack([x**i for i in range(self.degree+1)])

        AX = np.einsum('ij,jk->ik',self.cheb_coef,X)

        Y = func(x)
        self.lm = LinearRegression(fit_intercept = False)
        self.lm.fit(AX.T, Y)

    def kernelize(self):
        N = self.degree
        kernel = np.array([
            ((N - n) * np.cos(np.pi*n/(N+1)) + np.sin(np.pi*n/(N))/np.tan(np.pi/(N))) / (N)\
            for n in range(N+1)
        ])
        self.lm.coef_ = self.lm.coef_ * kernel

    def predict_(self, x):
        assert isinstance(x, np.ndarray)
        X = np.vstack([x**i for i in range(self.degree+1)])

        AX = np.einsum('ij,jk->ik',self.cheb_coef,X)

        Y_pred = self.lm.predict(AX.T)

        return Y_pred

    def predict(self, X):
        assert isinstance(X, np.ndarray)
        assert len(X.shape) == 2

        AX = np.einsum('ij,jk->ik',self.cheb_coef,X)

        Y_pred = self.lm.predict(AX.T)

        return Y_pred

class ChebyshevPolynomialNp:
    """
    The Chebyshev polynomial is function T_i(x):
        T_i(x) = a_i0 + a_i1 * x + a_i2 * x^2 + a_i3 * x^3 + ...
    Any function can be expressed by a linear combination of T_i:
        f(x) = c_0 T_0(x) + c_1 T_1(x) + c_2 T_2(x) + ...
    
    """
    def __init__(self, degree):
        """
        T_i = a_i0 + a_i1 * x + a_i2 * x^2 + ... 
        cheb_coef table has the form of 
        +-------------------------------+
        | a_00 | a_01 | a_02 | ... a_0N |
        +-------------------------------+

        """
        self.degree = degree
        self.cheb_coef = np.zeros((degree+1, degree+1))
        self.cheb_coef[0,0] = 1
        self.cheb_coef[1,1] = 1

        for i in range(2, degree + 1):
            curr = i - 1
            prev = i - 2
            foo = 2 * np.concatenate([np.array([0]), self.cheb_coef[curr,:-1]])
            self.cheb_coef[i,:] = foo - self.cheb_coef[prev,:]

    def fit(self, func, domain = (0,1), n_samples = 1000):
        xmin, xmax = domain
        x = np.linspace(xmin, xmax, self.degree)
        Y = func(x)
        """
        X = np.vstack([x**i for i in range(self.degree)])

        AX = np.einsum('ij,jk->ik',self.cheb_coef,X)

        self.lm = LinearRegression(fit_intercept = False)
        self.lm.fit(AX.T, Y)
        """
        self.coef = np.polynomial.chebyshev.chebfit(x, Y ,self.degree)

    def poly(self, x):
        return np.vstack([x**i for i in range(self.degree+1)]) 

    def kernel(self):
        N = self.degree
        kernel = np.array([
            ((N - n) * np.cos(np.pi*n/(N+1)) + np.sin(np.pi*n/(N))/np.tan(np.pi/(N))) / (N)\
            for n in range(N+1)
        ])
        return kernel

    def predict(self, X, kernel = False):
        assert isinstance(X, np.ndarray)
        try:
            assert len(X.shape) == 2
            assert X.shape[0] == self.degree + 1
        except AssertionError:
            raise Exception('Wrong array shape. Use .reshape(-1,1) if needed.')

        AX = np.einsum('ij,jk->ik',self.cheb_coef,X)

        coef = self.coef
        if kernel:
            coef *= self.kernel()

        Y_pred = np.einsum('i,ik->k',coef,AX)

        return Y_pred

def exact_trace(M, order, return_last_matrix = True):
    """
    Calculating the trace of M^n, n = 0, 1, ..., order - 1
    by explicit matrix multiplication
    """
    trace_poly = [M.shape[0], np.trace(M)]
    MM = M
    for i in range(2, order+1):
        MM = np.matmul(M, MM)
        trace_poly.append(np.trace(MM))

    trace_poly = np.array(trace_poly)
    if return_last_matrix:
        return trace_poly, MM
    else:
        return trace_poly

def stochastic_trace(M, n_vec, highest_power = 1):
    trace_poly = [M.shape[0], np.trace(M)]

    stocvec = np.random.choice([-1,1],size = (M.shape[1], n_vec))

    vec = np.matmul(M,stocvec)

    for i in range(2, highest_power + 1):
        vec = np.matmul(M, vec)

        trace =  np.mean(
            np.einsum('ik,ik->k', stocvec, vec)
            )
        trace_poly.append(trace)

    return np.array(trace_poly)
    
def upperbound_eig(matrix, method = 'Gershgorin'):
    if method == 'Gershgorin':
        return np.max(np.sum(matrix,axis = 1))
    else:
        raise Exception("Method {} is not implemented!".format(method))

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
