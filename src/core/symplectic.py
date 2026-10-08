import copy
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from core.precision import resolve_precision
import matplotlib.pyplot as plt
from scipy.linalg import sqrtm, block_diag, polar, schur,\
    inv as invm, eig, cholesky

from scipy.sparse.linalg import LinearOperator
try:
    from cupyx.scipy.sparse.linalg import LinearOperator as CuPyLinearOperator
except ImportError:
    CuPyLinearOperator = None


class symplecticJ_Mixin:
    """
    Operator for apply the symplectic J matrix.
    Not that either N or N_half has to be provided. Not both at the same time.
    Args:
        N (int or None): the size of the matrix
        N_half (int or None): half the size of the matrix. Often corresponding
            to the number of positions (or momenta) of a pseudo-Hessian matrix.
        dtype : data type.
    """
    def _init_J(
            self, 
            N = None, 
            N_half = None,
            ):
        
        if N is None and N_half is not None:
            assert isinstance(N_half, int)
            N = 2 * N_half
        elif N is not None and N_half is None:
            assert isinstance(N, int)
            N_half = N // 2
        else:
            raise Exception("Either N or N_half is not None. They can be not be both None or not None.")
        
        self.N = N
        self.N_half = N_half

    def _matvec(self, x):
        x = self.xp.asarray(x)
        return_vec = self.xp.hstack(
            [x[self.N_half :], -x[: self.N_half]]
        )
        return return_vec
    
    def _rmatvec(self, x):
        return -self._matvec(x)

    def _matmat(self, X):
        X = self.xp.asarray(X)
        mat = self.xp.vstack([
            X[self.N_half : , :], -X[: self.N_half, :]
        ])
        return mat
    
    def _rmatmat(self, X):
        return -self._matmat(X)
    
class symplecticJ_CPU(symplecticJ_Mixin, LinearOperator):
    def __init__(
            self, 
            N = None, 
            N_half = None, 
            dtype = np.complex64
            ):
        
        self.xp = np
        
        self._init_J(N = N, N_half = N_half)
        super().__init__(dtype = dtype, shape = (self.N, self.N))


class symplecticJ_GPU(symplecticJ_Mixin, CuPyLinearOperator if CuPyLinearOperator is not None else LinearOperator):
    def __init__(
            self, 
            N = None, 
            N_half = None, 
            dtype = np.complex64
            ):
        
        if CuPyLinearOperator is None:
            raise ImportError("cupy/cupyx is required for symplecticJ_GPU")

        import cupy as cp
        self.xp = cp
        
        self._init_J(N = N, N_half = N_half)
        super().__init__(dtype = dtype, shape = (self.N, self.N))


def symplecticJ(N = None, N_half = None, backend = 'numpy', dtype = np.complex64):
    if backend == 'numpy':
        return symplecticJ_CPU(N, N_half, dtype)
    elif backend == 'cupy':
        return symplecticJ_GPU(N,N_half, dtype)
    else:
        raise Exception("symplecticJ accept only backend as 'numpy' or 'cupy'!")

def getJH(hessian):
    n = int(hessian.shape[0] / 2)

    JH_ = np.zeros(hessian.shape)
    JH_[:n,:n] =  hessian[n:,:n] #
    JH_[n:,n:] = -hessian[:n,n:] #
    JH_[n:,:n] = -hessian[:n,:n]
    JH_[:n,n:] =  hessian[n:,n:]

    return JH_

def exact_williamson(hessian):
    """
    Using Williamson theorem on the Hessian matrix.
    Args:
    + hessian (np.array):
    Returns: 
    + omega (np.array): normal modes frequnecies, expected
        the array to be half the size of the hessian matrix
    """

    # assert that the hessian is positive by cholesky decomposition
    np.linalg.cholesky(hessian)

    JH = getJH(hessian)
    omega, _ = np.linalg.eig(JH) 

    assert np.isclose(np.sum(np.real(omega)), 0) 
    omega = np.imag(omega)

    assert np.all(np.sort(omega[omega > 0]) == np.sort(-omega[omega < 0]))

    Lambda = deepcopy(abs(omega))

    omega = omega[omega > 0]

    assert omega.shape[0] == int(hessian.shape[0] / 2)

    return omega

def xxpp_to_xpxp(S):
    """Permutes the entries of the input from xxpp ordering to xpxp ordering.

    Args:
        S (array): input even dimensional square matrix or array

    Returns:
        (array): permuted matrix or array
    """
    shape = S.shape
    n = shape[0]

    if n % 2 != 0:
        raise ValueError("The input array is not even-dimensional")

    n = n // 2
    ind = np.arange(2 * n).reshape(2, -1).T.flatten()

    if len(shape) == 2:
        if shape[0] != shape[1]:
            raise ValueError("The input matrix is not square")
        return S[:, ind][ind]

    return S[ind]

def xpxp_to_xxpp(S):
    """Permutes the entries of the input from xpxp ordering to xxpp ordering.

    Args:
        S (array): input even dimensional square matrix or vector

    Returns:
        (array): permuted matrix or vector
    """
    shape = S.shape
    n = shape[0]

    if n % 2 != 0:
        raise ValueError("The input array is not even-dimensional")

    n = n // 2
    ind = np.arange(2 * n).reshape(-1, 2).T.flatten()

    if len(shape) == 2:
        if shape[0] != shape[1]:
            raise ValueError("The input matrix is not square")
        return S[:, ind][ind]

    return S[ind]

def full_williamson(hessian):
    """
    Calculating the symplectic eigenvalues and the symplectic matrix via Williamson theorem.
    Adapted from: 
        https://strawberryfields.readthedocs.io/en/stable/_modules/strawberryfields/decompositions.html#williamson
    Also see this link for implementation using Schur decomposition:
       https://math.stackexchange.com/questions/1171842/how-do-i-construct-the-symplectic-matrix-in-williamsons-theorem/2682630#2682630 

    Args:
        + hessian (np.ndarray):
    Return:
        + diagonal matrix D and symplectic matrix S such that:
            S @ D @ S.T = hessian
    """

    # utilizing cholesky decomposition to assert that the Hessian is positive-definite
    np.linalg.cholesky(hessian)

    (n, m) = hessian.shape
    n = n // 2

    # calculating H^{-1/2}
    Mm12 = sqrtm(np.linalg.inv(hessian)).real

    # calculating H^{-1/2} J H^{-1/2}
    r1 = Mm12 @ getJH(Mm12)

    s1, K = schur(r1)

    X = np.array([[0, 1], [1, 0]])
    I = np.identity(2)
    seq = []

    # In what follows they construct a permutation matrix p  so that the Schur matrix has
    # only positive elements above the diagonal
    for i in range(n):
        if s1[2 * i, 2 * i + 1] > 0:
            seq.append(I)
        else:
            seq.append(X)

    p = block_diag(*seq)
    Kt = K @ p
    s1t = p @ s1 @ p

    # Also the Schur matrix uses the x_1,p_1, ..., x_n,p_n  ordering thus they use rotmat to
    # go to the ordering x_1, ..., x_n, p_1, ... , p_n
    dd = xpxp_to_xxpp(s1t)
    perm_indices = xpxp_to_xxpp(np.arange(2 * n))

    Ktt = Kt[:, perm_indices]
    Db = np.diag([1 / dd[i, i + n] for i in range(n)] + [1 / dd[i, i + n] for i in range(n)])
    S = Mm12 @ Ktt @ sqrtm(Db)

    return Db, invm(S).T

def full_williamson_optimized(hessian):
    """Return dense ``D, S`` with ``S @ D @ S.T == hessian``.

    For a real, symmetric positive-definite Hessian in xxpp ordering, use
    its Cholesky factor rather than an inverse matrix square root. Only
    vectors are used for permutations and diagonal scaling. The input is
    never modified; float32 and float64 precision are preserved.

    Frequencies are repeated in the two halves of D. Their ordering and
    the basis within degenerate modes may differ from ``full_williamson``.
    Dense outputs and Schur workspaces still require O(N**2) memory.
    """
    H = np.asarray(hessian)
    if H.ndim != 2 or H.shape[0] != H.shape[1] or H.shape[0] % 2 or not H.shape[0]:
        raise ValueError("hessian must be a nonempty even-dimensional square matrix")
    if np.iscomplexobj(H):
        raise ValueError("hessian must be real")
    if H.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        H = np.asarray(H, dtype=np.float64)

    # Check in strips so validation does not allocate an N x N boolean array.
    tolerance = 100 * np.finfo(H.dtype).eps
    for start in range(0, H.shape[0], 64):
        rows = H[start:start + 64]
        if not np.isfinite(rows).all():
            raise ValueError("hessian must contain only finite values")
        if not np.allclose(rows, H[:, start:start + 64].T,
                           rtol=tolerance, atol=tolerance):
            raise ValueError("hessian must be symmetric")

    L = cholesky(H, lower=True, check_finite=False)
    n = H.shape[0] // 2
    # A = L.T J L, with J applied by copying and negating row blocks.
    JL = np.empty_like(L)
    JL[:n] = L[n:]
    np.negative(L[:n], out=JL[n:])
    A = L.T @ JL
    del JL
    T, K = schur(A, output="real", overwrite_a=True, check_finite=False)
    del A

    # Orient each Schur pair so its upper off-diagonal entry is positive,
    # then gather all x columns followed by all p columns in one copy.
    pairs = np.arange(2 * n).reshape(n, 2)
    upper = T[2 * np.arange(n), 2 * np.arange(n) + 1]
    frequencies = np.abs(upper)
    if not np.all(frequencies > 0):
        raise np.linalg.LinAlgError("Schur decomposition produced a zero symplectic frequency")
    flip = upper < 0
    pairs[flip] = pairs[flip, ::-1]
    del T, upper
    ordered_K = K[:, pairs.T.reshape(-1)]
    del K
    S = L @ ordered_K
    del L, ordered_K
    diagonal = np.tile(frequencies, 2)
    S /= np.sqrt(diagonal)[None, :]
    D = np.diag(diagonal)
    return D, S


def getWZ(hessian, dtype=None):
    """
    Get WZ matrix such that 
        X = WZ @ zeta
    given that X is the vector of operator [xi,..., pi,...] for position and momentum 
    operator xi, pi of particle i; 
    zeta is the vector of operator [ai,...,aTi,...] for annihilation and creation 
    operator ai, aTi of particle i; 
    """
    #if isinstance(hessian, np.ndarray):
    #    n = hessian.shape[0] // 2
    #    mw = np.diag(hessian)[:n]
    #else: raise Exception
    try:
        n = len(hessian.diagonal) // 2
        mw = hessian.diagonal[:n]
    except TypeError:
        diagonal = np.diag(hessian)
        n = len(diagonal) // 2
        mw = diagonal[:n]
    
    if dtype is None:
        dtype = np.complex64 if np.asarray(mw).dtype.itemsize <= 4 else np.complex128
    dtype = resolve_precision(dtype).complex_dtype
    WZ = np.zeros((n * 2, n * 2), dtype=dtype)

    x_coeff = np.array(np.sqrt(1 / (2 * mw)), dtype=dtype)
    p_coeff = 1j * np.array(np.sqrt(mw / 2), dtype=dtype)
    
    for i in range(n):
        WZ[i,i] = x_coeff[i]
        WZ[i,i + n] = x_coeff[i]

        WZ[n + i,i] = - p_coeff[i]
        WZ[n + i,i+n] = p_coeff[i]

    return WZ / np.sqrt(2)

def get_mode_content(hessian, S):
    """
    Return the content of original mode in the normal modes obtained from 
    symplectic diagonalization. 
    """

    WZ = getWZ(hessian)

    N = S.shape[0] // 2
    
    part = S.T @ WZ

    part = part[:N,:] + 1j * part[N:,:]

    part = part * np.conjugate(part)

    part = part[:,:N] - part[:,N:]
    
    return part

def get_photon_content(hessian, S, qf_slice = None):
    """
    Return the matrix of mode content where element ij is 
    the participation of the j-th original mode in the 
    i-th new normal mode 
    """

    mode_content = get_mode_content(hessian, S)

    if qf_slice is None:
        if not hasattr(hessian, "N_phonon") or not hasattr(hessian, "N_photon"):
            raise AttributeError(
                "hessian must define N_phonon and N_photon when qf_slice is not provided"
            )
        qf_slice = slice(hessian.N_phonon, hessian.N_phonon + hessian.N_photon)

    photon_content = np.sum(
        mode_content[:, qf_slice],
        axis = 1
    )

    return photon_content
