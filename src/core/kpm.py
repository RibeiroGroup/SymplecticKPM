import time
import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import hadamard
from scipy.sparse.linalg import eigs
from numba import jit

@dataclass
class KpmResult:
    moment : np.ndarray  # moment of the KPM
    E : np.ndarray       # energy/frequency grid
    Emax : np.float64    # maximum energy/frequency
    rho_A : np.ndarray   # DOS prior to division by omega, given as array of values
                         # corresponding to grid of energy/frequency
    rho_ph : np.ndarray  # projected (photonic) DOS, given as array of values
                         # corresponding to grid of energy/frequency
    runtime : dict       # runtime

##############################################################
######## THE ONE AND ONLY FUNCTION FOR KPM METHOD ############
##############################################################

def kpm(
    K, Pi, M, nvecs = 64, seed = 1, pad = 1.01,
    trace_eval_mode = 'stochastic', grid_size = 4000
    ):
    """
    Main function for computing the projected DOS via Kernel Polynomial Method.
    Args:
        + K (np.ndarray): Pseudo-Hessian matrix, which is a 2D square matrix
        + Pi (np.ndarray): Projection matrix. This argument can be both 2D or 1D matrix.
            If the 1D matrix is given, the diagonal matrix will be constructed.
        + M (int): number of Chebyshev terms
        + nvecs (np.ndarray): number of stochastic probe vectors
        + seed (int): random seed
        + pad (float): padding for re-scaling of the Hessian matrix
        + trace_eval_mode (str):
            -- 'exact' for exact calculation of the matrix trace
            -- 'stochastic' or 'hutch' for trace estimation with Hutchinson's trick
        + grid_size (int): grid size for generating grid of energy/frequency ranging from 
            0 to maximum energy/frequency

    Returns:
        + KpmResult (see above)
    """
    runtime = {}

    #---------------------------------------------------------------------#
    start = time.time()

    n = K.shape[0] // 2
    jk = np.array(
        getJK(K), dtype = np.complex128
        )

    Emax = abs(eigs(-1j * jk, 1, return_eigenvectors = False)[0].real)
    Hw_scalar = 1 / (Emax * pad)
    #---------------------------------------------------------------------#
    if len(Pi.shape) == 1:
        assert len(Pi) == n * 2
        foo = Pi[:n] * Pi[n:]
        PiJPi = np.block([
            [np.zeros((n,n)) , np.diag(foo)],
            [-np.diag(foo), np.zeros((n,n))]
        ])
    elif len(Pi.shape) == 2:
        J = np.block([
            [np.zeros((n,n)), np.eye(n)],
            [-np.eye(n), np.zeros((n,n))]
        ])
        PiJPi = Pi @ J @ Pi
    else:
        raise Exception('Unexpected Pi. Expected 1D or 2D np.ndarray!')

    initial_matrix = 1j * np.array(PiJPi @ K, dtype=np.complex128)
    runtime.update({'construct initial_matrix':time.time()-start})
    #---------------------------------------------------------------------#
    start = time.time()
    if trace_eval_mode == 'exact':
        mu = exact_trace(
            initial_matrix = initial_matrix, M = M, 
            jk = jk, scalar = Hw_scalar
        )

    elif trace_eval_mode == 'stochastic' or trace_eval_mode == 'hutch':
        mu = hutchinson_trace(
            initial_matrix = initial_matrix, M = M, 
            jk = jk, scalar = Hw_scalar, nvecs = nvecs, seed = seed
        )

    else:
        raise Exception('Requested method is not implemented!')

    mu = mu.real
    runtime.update({'eval moment': time.time() - start})
    #---------------------------------------------------------------------#
    start = time.time()
    
    E, rho_A, rho_ph = construct_approx_func(
            M = M, mu = mu, grid_size = grid_size, scalar = Hw_scalar
            )

    runtime.update({'eval DOS': time.time() - start})

    #---------------------------------------------------------------------#

    result = KpmResult(
            moment = mu,
            E = E,
            Emax = Emax,
            rho_A = rho_A,
            rho_ph = rho_ph,
            runtime = runtime
            )
    
    return result

def kpm_wsqrtK(K, Pi, M, nvecs = 64, seed = 1, pad = 1.01, grid_size = 4000):

    D, U = np.linalg.eigh(K)

    try: 
        assert np.all(D > 0)
    except AssertionError:
        raise Exception('The Hessian is not positive-definite!')

    # reassemble for the square of the Hessian matrix
    sqrtK = U @ np.diag(np.sqrt(D)) @ U.T

    Hw = 1j * sqrtK @ getJK(sqrtK)

    Emax = abs(eigs(Hw, 1, return_eigenvectors = False)[0].real)
    Hw_scalar = 1 / (Emax * pad)

    Hw *= Hw_scalar

    Nw = 1j * sqrtK @ Pi @ getJK(Pi) @ sqrtK

    stoc_vecs = rademacher_probe(rows = nvecs, columns = Hw.shape[0], seed = seed)
        
    # ===== CALCULATING THE CHEBYSHEV MOMENT =====
    mu = np.zeros(M, dtype = np.complex128)

    # shape Hw.shape[0] x nvecs
    alpha_prev = stoc_vecs.T
    # the minus sign is due to that we need to take beta.T. 
    # Note the transpose of Nw have invserse sign since it contain J
    beta = - Nw @ stoc_vecs.T

    mu[0] = np.mean(inner(beta, alpha_prev))

    if M >= 1:
        alpha_curr = Hw @ alpha_prev
        mu[1] = np.mean(inner(beta , alpha_curr))

    mu[2:] = compute_cheb_moment(
            M = M, alpha = beta, alpha0 = alpha_prev, alpha1 = alpha_curr, mat = Hw
            )

    mu = np.real(mu)

    start = time.time()
    
    E, rho_A, rho_ph = construct_approx_func(
            M = M, mu = mu, grid_size = grid_size, scalar = Hw_scalar
            )

    result = KpmResult(
            moment = mu,
            E = E,
            Emax = Emax,
            rho_A = rho_A,
            rho_ph = rho_ph,
            runtime = None
            )
    return result


######################################
### HELPER FUNCTION ONLY FROM HERE ###
######################################

@jit
def compute_cheb_moment(M, alpha, alpha0, alpha1, mat = None):
    """
    Loop for computing
    """

    result = [] #np.zeros(M - 2)

    alpha_prev = alpha0
    alpha_curr = alpha1

    for i in range(0, M - 2):
        alpha_next = 2 * mat @ alpha_curr - alpha_prev

        inner_prod = np.array(
                [np.dot(alpha[:,i], alpha_next[:,i]) for i in range(alpha.shape[1])]
                )

        result.append(np.mean(inner_prod))

        alpha_curr, alpha_prev = alpha_next, alpha_curr

    return result

def getJK(K):
    n = int(K.shape[0] / 2)

    JK = np.zeros(K.shape)
    JK[:n,:n] =  K[n:,:n] #
    JK[n:,n:] = -K[:n,n:] #
    JK[n:,:n] = -K[:n,:n]
    JK[:n,n:] =  K[n:,n:]

    return JK

def construct_approx_func(M, mu, grid_size, scalar):

    # Reconstruct spectral density on ε ∈ (-1,1)
    g = jackson_kernel(M)
    eps = np.linspace(0.000001, 0.999999, grid_size)

    # Chebyshev polynomials T_m(ε) via recurrence
    T = np.zeros((M, grid_size))
    T[0, :] = 1.0
    if M > 1:
        T[1, :] = eps
    for m in range(2, M):
        T[m, :] = 2 * eps * T[m - 1, :] - T[m - 2, :]

    # KPM reconstruction (note the 1/(π√(1-ε^2)) weight)
    denom_w = np.pi * np.sqrt(1.0 - eps**2)
    f_eps = (g[0] * mu[0] + 2.0 * np.sum((g[1:, None] * mu[1:, None]) * T[1:, :], axis=0)) / denom_w
    
    E = eps / scalar #* Emax
    rho_A = f_eps * scalar #/ Emax

    # Photon-weighted DOS: ρ_ph(E) = ρ_A(E)/E for E>0, else 0.
    eps_floor = 1e-14
    rho_ph = np.where(E > 0.0, rho_A / np.maximum(E, eps_floor), 0.0)

    return E, rho_A, rho_ph

def rademacher_probe(rows, columns, seed):
    rng = np.random.default_rng(seed)

    stoc_vecs = np.array(
            [rng.choice([-1.0, 1.0], size=columns) for _ in range(rows)],
            dtype = np.complex128
            ) # shape = nvecs x n (shape of hessian)

    return stoc_vecs

def normal_probe(rows, columns, seed):
    rng = np.random.default_rng(seed)

    stoc_vecs = np.array(
            [rng.standard_normal(columns) for _ in range(rows)],
            dtype = np.complex128
            ) # shape = nvecs x n (shape of hessian)

    return stoc_vecs

@jit
def inner(bra, ket):
    """
    Inner product between two sets of vectors.
    If bra = [b1, b2, ..., bN] and ket = [k1, k2, ..., kN]
    Return [b1.k1, b2.k2,..., bN.kN]
    """
    result = np.array([np.dot(bra[:,i], ket[:,i]) for i in range(bra.shape[1])])
    return result

def hutchinson_trace(M, initial_matrix, jk, scalar, nvecs, seed):

    result = np.zeros(M, dtype = np.complex128)

    #Q = rademacher_probe(
    #    rows = initial_matrix.shape[0], columns = nvecs, seed = seed
    #    )

    Q = normal_probe(
        rows = nvecs, columns = initial_matrix.shape[0], seed = seed
        ).T # shape = n x nvecs (n is shape of hessian) 

    alpha_prev = initial_matrix @ Q #n x nvecs 

    result[0] = np.mean(inner(Q , alpha_prev))

    if M >= 1:
        alpha_curr = 1j * scalar * jk @ alpha_prev
        result[1] = np.mean(inner(Q , alpha_curr))
    
    result[2:] = compute_cheb_moment(
            M = M, alpha = Q, alpha0 = alpha_prev, alpha1 = alpha_curr, 
            mat = 1j * scalar * jk
            )

    return result

def exact_trace(M, initial_matrix, jk, scalar):

    result = np.zeros(M, dtype = np.complex128)

    M_prev = initial_matrix
    M_curr = 1j * scalar * (initial_matrix @ jk)

    result[0] = np.trace(M_prev)
    result[1] = np.trace(M_curr)
    
    for i in range(2, M):
        M_next = 2j * scalar * (jk @ M_curr) - M_prev
        result[i] = np.trace(M_next)
        M_curr, M_prev = M_next, M_curr

    return result

def jackson_kernel(M: int) -> np.ndarray:
    """Jackson kernel coefficients to suppress Gibbs oscillations."""
    m = np.arange(M)
    N = M - 1
    g = ((N - m + 1) * np.cos(np.pi * m / (N + 1)) +
         np.sin(np.pi * (m + 1) / (N + 1)) / np.tan(np.pi / (N + 1))) / (N + 1)
    return g
    

