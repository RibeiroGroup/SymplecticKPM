import numpy as np
def trace_estimate(l,m):
    """
    Parameters
    ----------
    l : integer
            Number of steps
    m : matrix
        The matrix that wants its trace to be estimated
    """
    sum = 0 #inital value of the trace as 0
    n = len(m) #get the size of matrix m
    for i in range(l):
        v = []
        for j in range(n): 
        #obtain a random vector with dimension n and random entris of +1, -1. 
            a = np.random.choice([-1,1])
            v.append(a)
        v = np.array(v)
        vT = v[np.newaxis]
        vT = vT.T
        a = np.matmul(v,m)
        sum = sum + np.matmul(a,vT)
    sum = sum/l
    eTrace = sum[0]
    return eTrace
