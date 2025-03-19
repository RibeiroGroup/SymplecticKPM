import numpy as np

def sample_rotation_matrix_householder(N):
    """
    Generate N random 3x3 rotation matrices based on Householder method:
    https://www.blopig.com/blog/2021/08/uniformly-sampled-3d-rotation-matrices/
    See the test for this method below
    Args:
    + N (int): number of rotation matrices to be generated
    """
    R = np.zeros((N,3,3))
    x1 = np.random.uniform(0, 1, size = N)

    R[:,0,0] = np.cos(2 * np.pi * x1)
    R[:,1,1] = np.cos(2 * np.pi * x1)
    R[:,0,1] = np.sin(2 * np.pi * x1)
    R[:,1,0] = -np.sin(2 * np.pi * x1)
    R[:,2,2] = np.ones(N)

    x2 = np.random.uniform(0, 1, size = N)
    x3 = np.random.uniform(0, 1, size = N)
    v = np.zeros((N,3))

    v[:,0] = np.cos(2 * np.pi * x2) * np.sqrt(x3)
    v[:,1] = np.sin(2 * np.pi * x2) * np.sqrt(x3)
    v[:,2] = np.sqrt(1 - x3)

    vvT = np.einsum('ni,nj->nij',v,v)
    I = np.tile(np.eye(3)[np.newaxis,:,:], (N,1,1))
    H = I - 2 * vvT

    M = - np.einsum('nij,njk->nik', H, R)
    return M






