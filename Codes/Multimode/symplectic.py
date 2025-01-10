import numpy as np


def get_symplectic(dim):
    mat = np.zeros((dim,dim))
    for i in range(int(dim/2)):
        mat[2*i,2*i+1] = -1
        mat[2*i+1,2*i] = 1

    return mat

