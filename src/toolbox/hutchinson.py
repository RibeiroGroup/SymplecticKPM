import numpy as np

def trace(matrix, num_vec = None):
    #assert that the input matrix is 2D square matrix
    assert len(matrix.shape) == 2 and matrix.shape[0] == matrix.shape[1]
    n = matrix.shape[1]

    if num_vec == None:
        num_vec = matrix.shape[0]

    #stoc_vec = np.random.normal(size = (n, num_vec))
    stoc_vec = np.random.choice([-1,1], size = (n, num_vec))

    E = np.einsum('nm,mv->nv', matrix, stoc_vec)
    E = np.einsum('nv,nv->v', stoc_vec, E)

    return np.mean(E)


