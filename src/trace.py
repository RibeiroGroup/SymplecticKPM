import numpy as np

def chebyshev_coeff_table(N):
    """
    Generate table of chebyshev poly coeff
        x^0 x^1 x^2 x^3 ... x^N
    T0  .......................
    T1  .......................
    T2  .......................
    T3  .......................
    ... .......................
    """
    table = np.zeros((N, N))
    
    table[0,0] = 1
    table[1,1] = 1

    for i in range(2,N):
        T_prev = np.zeros(N)
        T_prev[1:] = table[i-1, :][0:-1]

        table[i,:] = T_prev * 2 - table[i-2,:]

    return table

def compute_chebyshev_poly(x, basis_size):
    """
    Generate basis for chebyshev
    # generate matrix T
    #
    # T1(X1) T2(X1) ... Tm(X1)
    # T1(X2) T2(X2) ... Tm(X2)
    # ........................
    # T1(Xn) T2(Xn) ... Tm(Xn)
    """

    T = np.tile(x[:,np.newaxis], (1, basis_size-1))
    T = np.hstack([np.ones((len(x),1)), T])
    
    for i in range(2, basis_size):
        T[:,i] = 2 * x * T[:,i-1] - T[:,i-2]
    
    return T

