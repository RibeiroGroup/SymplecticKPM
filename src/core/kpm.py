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

def kpm(
    K, Pi, M, nvecs = 64, seed = 1, pad = 1.01,
    trace_eval_mode = 'stochastic', grid_size = 4000
    ):
    """
    Main function for computing the projected DOS via Kernel Polynomial Method.
    Args:
        + K (np.ndarray): Pseudo-Hessian matrix, which is a 2D square matrix
        + Pi (np.ndarray): Projection matrix, which is also a square matrix with
            the same size as K. 
        + nvecs (np.ndarray): number of stochastic probe vectors
        + seed (int): random seed
        + pad (float): padding for re-scaling of the Hessian matrix
        + trace_eval_mode (str):
            -- 'exact' for exact calculation of the matrix trace
            -- 'stochastic' or 'hutchinson' for trace estimation with Hutchinson's trick
            -- 'NA-Hutch++' for non-adaptive Hutch++ algorithm 
            -- 'Hutch++' for Hutch++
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

    elif trace_eval_mode == 'stochastic' or trace_eval_mode == 'hutchinson':
        mu = hutchinson_trace(
            initial_matrix = initial_matrix, M = M, 
            jk = jk, scalar = Hw_scalar, nvecs = nvecs, seed = seed
        )

    elif trace_eval_mode == 'NA-Hutch++':
        mu = na_hutchpp_trace(
            initial_matrix = initial_matrix, M = M, 
            jk = jk, scalar = Hw_scalar, nvecs = nvecs, seed = seed
        )

    elif trace_eval_mode == 'Hutch++':
        mu = hutchpp_trace(
            initial_matrix = initial_matrix, M = M, 
            jk = jk, scalar = Hw_scalar, nvecs = nvecs, seed = seed
        )

    mu = mu.real
    runtime.update({'eval moment': time.time() - start})
    #---------------------------------------------------------------------#
    start = time.time()
    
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
    
    E = eps * Emax
    rho_A = f_eps / Emax

    # Photon-weighted DOS: ρ_ph(E) = ρ_A(E)/E for E>0, else 0.
    eps_floor = 1e-14
    rho_ph = np.where(E > 0.0, rho_A / np.maximum(E, eps_floor), 0.0)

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

### DRIVER FUNCTION ONLY FROM HERE ###

def getJK(K):
    n = int(K.shape[0] / 2)

    JK = np.zeros(K.shape)
    JK[:n,:n] =  K[n:,:n] #
    JK[n:,n:] = -K[:n,n:] #
    JK[n:,:n] = -K[:n,:n]
    JK[:n,n:] =  K[n:,n:]

    return JK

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
    
    @jit
    def compute_cheb_moment(M, alpha, alpha0, alpha1, mat):
        result = [] #np.zeros(M - 2)

        alpha_prev = alpha0
        alpha_curr = alpha1

        for i in range(0, M - 2):
            alpha_next = mat @ alpha_curr - alpha_prev

            inner_prod = np.array(
                    [np.dot(alpha[:,i], alpha_next[:,i]) for i in range(alpha.shape[1])]
                    )

            result.append(np.mean(inner_prod))

            alpha_curr, alpha_prev = alpha_next, alpha_curr

        return result

    result[2:] = compute_cheb_moment(
            M = M, alpha = Q, alpha0 = alpha_prev, alpha1 = alpha_curr, 
            mat = 2j * scalar * jk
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

def na_hutchpp_trace(M, initial_matrix, jk, scalar, nvecs, seed):

    result = np.zeros(M, dtype = np.complex128)

    c1 = int(0.25 * nvecs)
    c2 = int(0.50 * nvecs)
    c3 = int(0.25 * nvecs)
    m = c1 + c2 + c3

    result = np.zeros(M)

    S = rademacher_probe(
            rows = initial_matrix.shape[0],
            columns = c1, seed = seed
            ) #shape = N x m3

    R = rademacher_probe(
            rows = initial_matrix.shape[0],
            columns = c2, seed = seed + 1
            ) #shape = N x m3

    G = rademacher_probe(
            rows = initial_matrix.shape[0],
            columns = c3, seed = seed + 2
            ) #shape = N x m3

    def trace(Z, W, AG):
        trace = np.trace(np.linalg.pinv(S.T @ Z) @ (W.T @ Z))
        tr_res = np.trace(G.T @ AG)
        tr_res -= np.trace(G.T @ Z @ np.linalg.pinv(S.T @ Z) @ W.T @ G)
        return trace + (3 / m) * tr_res

    Z_prev = initial_matrix @ R
    W_prev = initial_matrix @ S
    AG_prev = initial_matrix @ G

    result[0] = trace(Z_prev, W_prev, AG_prev)

    Z_curr = 1j * jk @ Z_prev * scalar
    W_curr = 1j * jk @ W_prev * scalar
    AG_curr = 1j * jk @ AG_prev * scalar

    result[1] = trace(Z_curr, W_curr, AG_curr)

    for i in range(2,M):

        Z_next = 2j * scalar * jk @ Z_curr - Z_prev
        W_next = 2j * scalar * jk @ W_curr - W_prev
        AG_next = 2j * scalar * jk @ AG_curr - AG_prev

        result[i] = trace(Z_next, W_next, AG_next)

        Z_curr, Z_prev = Z_next, Z_curr
        W_curr, W_prev = W_next, W_curr
        AG_curr, AG_prev = AG_next, AG_curr

    return result

def hutchpp_trace(M, initial_matrix, jk, scalar, nvecs, seed):

    result = np.zeros(M, dtype = np.complex128)

    S = rademacher_probe(
            rows = initial_matrix.shape[0],
            columns = nvecs, seed = seed
            ) #shape = N x m3

    G = rademacher_probe(
            rows = initial_matrix.shape[0],
            columns = nvecs, seed = seed + 1
            ) #shape = N x m3

    def trace(A, AS):
        qr = np.linalg.qr(AS)
        Q = qr.Q

        AQ = A @ Q
        tr = np.trace(Q.T @ AQ)
        
        prod = G - Q @ (Q.T @ G)
        tr_res = np.trace(prod.T @ (A @ prod))

        return tr + tr_res / nvecs

    AS_prev = initial_matrix @ S
    A_prev = initial_matrix
    result[0] = trace(A_prev, AS_prev)

    AS_curr = 1j * scalar * jk @ AS_prev
    A_curr = 1j * scalar * jk @ A_prev
    result[1] = trace(A_curr, AS_curr)

    for i in range(2, M):
        AS_next = 2j * scalar * jk @ AS_curr - AS_prev
        A_next = 2j * scalar * jk @ A_curr - A_prev

        result[i] = trace(A_next, AS_next)

        A_curr, A_prev = A_next, A_curr
        AS_curr, AS_prev = AS_next, AS_curr

    return result

def jackson_kernel(M: int) -> np.ndarray:
    """Jackson kernel coefficients to suppress Gibbs oscillations."""
    m = np.arange(M)
    N = M - 1
    g = ((N - m + 1) * np.cos(np.pi * m / (N + 1)) +
         np.sin(np.pi * (m + 1) / (N + 1)) / np.tan(np.pi / (N + 1))) / (N + 1)
    return g
    

