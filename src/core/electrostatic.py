import numpy as np

def pair_array(array):
    """
    Given array with shape N, generate two array array1 & array2
    """
    n = array.shape[0]
    array1 = np.repeat(array[:-1], np.arange(n-1, 0, -1), axis = 0)
    array2 = np.concatenate([array[i:] for i in range(1,n)])
    return array1, array2
    
def pair_vector(r):
    """
    Given array of position r with shape N x 3, generate two array r1 & r2
    such that r1[i] and r2[i] for all i = 0:N-1 given all unique vector pairs.
    Useful for exhaustively calculating the 
    Args:
        + r (np.array): array with shape N x 3
    Returns:
        + r1 & r2 (np.array)
    """
    n = r.shape[0]
    r1 = np.repeat(r[:-1, :], np.arange(n-1, 0, -1), axis = 0)
    r2 = np.concatenate([r[i:,:] for i in range(1,n)])
    return r1, r2

def image_dipole(mu, r):
    """
    Caculating the dipole moment and the position of the image charge of 
    """
    mu[:, :-1] *= -1 
    r[:, -1] *= -1
    return mu, r

def get_dipole_distance_matrix(r1, r2):
    """
    Calculating the matrix:
        M = (I/R**3) - 3*[(r . r^T)/R**5}
    for R = |r1 - r2|, r = r1 - r2 and r^T is transpose of r.
    This matrix is then used to calculate the electrostatic potential 
    between dipole:
        U = mu1^T . M . mu2
    Args:
        r1 & r2 (np.array): array of position 
    Returns
        np.array M
    """
    assert r1.shape[0] == r2.shape[0]
    assert r1.shape[1] == r2.shape[1] and r1.shape[1] == 3

    r12 = r1 - r2
    R = np.sqrt(np.einsum('ni,ni->n',r12,r12))
    R = np.tile(R[:,np.newaxis,np.newaxis], (1,3,3))

    I = np.tile(np.eye(3)[np.newaxis,:,:], (R.shape[0],1,1))

    M = I/R**3 - 3*np.einsum('ni,nj->nij', r12, r12)/R**5

    return M

def dipole_potential(mu1, mu2, M):
    """
    Calculating the dipole potential between two sets of dipole with 
    array of dipole value mu1 & mu2
    Args:
    + mu1 & mu2 (np.array): arrays of dipole moment of pairs of dipoles,
        shape N x 3 with N is the same for both
    + M (np.array): array of distance matrix calculating from dipoles' 
        pairwise position. Shape N x 3 x 3 with N is the same as mu1 & mu2
    Returns:
    + U (np.array): array of pairwise potential energy
    """
    assert mu1.shape[0] == mu2.shape[0]
    assert mu1.shape[1] == mu2.shape[1] and mu1.shape[1] == 3

    assert M.shape[0] == mu1.shape[0] and M.shape[1] == 3 and M.shape[2] == 3

    U = np.einsum('ni,ni->n', mu1, np.einsum('nij,nj->ni',M, mu2))

    return U
