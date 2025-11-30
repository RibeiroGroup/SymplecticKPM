from dataclasses import dataclass
import numpy as np

from scipy.sparse.linalg import eigs

@dataclass
class KpmResult:
    moment : np.ndarray

@dataclass
class DebugOut:
    PiJPi : np.ndarray
    PiJPiK_JKp : np.ndarray
    cheb_coef : np.ndarray
    Hw_scalar : float

def get_cheb_coeff(M, odd_only = False):
    """
    Generate 
    """
    cheb_coeff = np.zeros((M,M))

    cheb_coeff[0,0] = 1
    cheb_coeff[1,1] = 1

    for i in range(2, M):
        cheb_coeff[i,1:] += 2 * cheb_coeff[i-1,:-1]
        cheb_coeff[i,:] -=  cheb_coeff[i-2,:]

    if odd_only:
        cheb_coeff = cheb_coeff[np.arange(1, M, 2) , :]
        cheb_coeff = cheb_coeff[: , np.arange(1, M, 2)]

    return cheb_coeff

def getJK(K):
    n = int(K.shape[0] / 2)

    JH_ = np.zeros(K.shape)
    JH_[:n,:n] =  K[n:,:n] #
    JH_[n:,n:] = -K[:n,n:] #
    JH_[n:,:n] = -K[:n,:n]
    JH_[:n,n:] =  K[n:,n:]

    return JH_

def get_probe_vector(shape, seed):

    nvecs, n = shape

    rng = np.random.default_rng(seed)
    stoc_vecs = np.array(
            [rng.choice([-1.0, 1.0], size=n) for _ in range(nvecs)],
            dtype = np.float64
            ) # shape = nvecs x 2n (shape of hessian)

    return stoc_vecs

def exact_trace(PiJPi, k, jk, jkjk, scalar, output_shape):
    output = np.zeros(output_shape)

    foo = -(PiJPi @ k @ jk) * scalar
    output[0] = np.trace(foo)
    for i in range(1, output_shape):
        foo = -(foo @ jkjk) * scalar ** 2
        output[i] = np.trace(foo)

    return output

def hutchinson_trace(PiJPi, k, jk, jkjk, scalar, output_shape, nvecs, seed):

    stoc_vecs = get_probe_vector((nvecs, k.shape[0]), seed)

    output = np.zeros(output_shape)

    def _trace(alpha):
        return np.mean(np.einsum('ij,ji->i',stoc_vecs, alpha))

    alpha = (- PiJPi @ k @ jk @ stoc_vecs.T) * scalar
    
    output[0] = _trace(alpha)

    for i in range(1, output_shape):
        alpha = - (jkjk @ alpha) * (scalar ** 2)
        output[i] = _trace(alpha)

    return output

def kpm(hessian, diag_proj, M, nvecs = 64, pad = 1.05, seed = 1, stochastic_trace_eval = True):
    """
    Perform Kernel Polynomial Method (KPM)
    Input:
    + hessian (np.ndarray): hessian matrix
    + diag_proj (np.ndarray): diagonal element of the projection matrix.
        Expecting the projection operator to be a diagonal matrix
    """

    # get Chebyshev coefficient C^n_p for Tn(x) = \sum^n_{p = 1} C^n_p x^p
    cheb_coeff = get_cheb_coeff(M, odd_only = True)
    #---------------------------------------------------------------------#
    # process the hessian and compute the J matrix
    assert hessian.shape[0] == hessian.shape[1] and len(hessian.shape) == 2
    n = hessian.shape[0] // 2

    J = np.block([
        [np.zeros((n,n)), np.eye(n)],
        [-np.eye(n), np.zeros((n,n))]
    ])
    #---------------------------------------------------------------------#
    # estimate the largest eigenvalue
    jk = J @ hessian #getJK(hessian)
    jkjk = jk @ jk
    Emax = np.sqrt(
        eigs(-jkjk, 1, return_eigenvectors = False)
        )
    # calculate the scalar that is applied to Hw, even though Hw is not used here
    Hw_scalar = 1 / (pad * Emax)
    #
    #---------------------------------------------------------------------#
    # Calculating the Pi @ J @ Pi 
    assert len(diag_proj) == n * 2 and len(diag_proj.shape) == 1
    foo = diag_proj[:n] * diag_proj[n:]
    PiJPi = np.block([
        [np.zeros((n,n)) , np.diag(foo)],
        [-np.diag(foo), np.zeros((n,n))]
    ])
    #---------------------------------------------------------------------#

    if stochastic_trace_eval:
        # generate the stochastic vector for evaluating traces
        PiJPiK_JKp = hutchinson_trace(
            PiJPi = PiJPi, k = hessian, jk = jk, jkjk = jkjk, 
            scalar = Hw_scalar, output_shape = cheb_coeff.shape[0],
            nvecs = nvecs, seed = seed
            )
    else:
        PiJPiK_JKp = exact_trace(
            PiJPi = PiJPi, k = hessian, jk = jk, jkjk = jkjk, scalar = Hw_scalar, 
            output_shape = cheb_coeff.shape[0]
            )

    result = KpmResult(moment = cheb_coeff @ PiJPiK_JKp)
    debug = DebugOut(
        PiJPi = PiJPi, PiJPiK_JKp = PiJPiK_JKp, cheb_coef = cheb_coeff,
        Hw_scalar = Hw_scalar
        )

    return result, debug

    
    

