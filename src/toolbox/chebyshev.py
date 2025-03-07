import numpy as np
import matplotlib.pyplot as plt

def eval_chebyshev_poly(X, Nmax):
    M = np.zeros((len(X), Nmax))
    Tpprev = np.ones(len(X))
    M[:,0] = Tpprev

    Tprev = X
    M[:,1] = Tprev

    for i in range(2, Nmax):
        T = 2 * X * Tprev - Tpprev
        M[:,i] = T

        Tpprev = Tprev
        Tprev = T

    return M

def get_chebyshev_coeff(func, X, Nmax, Xlim = None, func_args = {}):
    
    Xmin, Xmax = Xlim
    X = np.linspace(Xmin,Xmax,Nmax)
    Y = func(X, **func_args)

    M = eval_chebyshev_poly(X,Nmax)
    C = np.matmul(np.linalg.inv(M), Y) 


if __name__ == '__main__':
    def ho_partition_func(X, norm):
        return np.log(np.exp(-np.sqrt(norm * X)/2) \
            / (1 - np.exp(-np.sqrt(norm * X))))

    fig, ax = plt.subplots()
    X_test = np.random.uniform(0.01,10,size = 100)
    X_test = np.sort(X_test)

    for Nmax in range(4,15,2):
        X = np.linspace(0.01,1,Nmax)
        Y = ho_partition_func(X, norm = 10)

        M = eval_chebyshev_poly(X,Nmax)
        C = np.matmul(np.linalg.inv(M), Y) 

        M = eval_chebyshev_poly(X_test/10,Nmax)
        Ypred = np.einsum('xm,m->x',M,C)
        ax.plot(X_test, Ypred, label = 'Cheb. {}-order'.format(Nmax))

    ax.plot(X_test, ho_partition_func(X_test , 1), label = 'True func', linestyle = 'dotted')
    ax.legend()
    fig.savefig('trivial_plot/chebyshev.jpeg', dpi = 600)






