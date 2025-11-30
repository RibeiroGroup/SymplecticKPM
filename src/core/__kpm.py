import numpy as np
from scipy.linalg import hadamard
from scipy.sparse.linalg import eigs

def getJK(K):
    n = int(K.shape[0] / 2)

    JK = np.zeros(K.shape)
    JK[:n,:n] =  K[n:,:n] #
    JK[n:,n:] = -K[:n,n:] #
    JK[n:,:n] = -K[:n,:n]
    JK[:n,n:] =  K[n:,n:]

    return JK

def rademacher(nvecs, length, seed):
    rng = np.random.default_rng(seed)

    stoc_vecs = np.array(
            [rng.choice([-1.0, 1.0], size=length) for _ in range(nvecs)],
            dtype = np.complex128
            ) # shape = nvecs x n (shape of hessian)

    return stoc_vecs

def inner(bra, ket):
    
    return np.einsum('ij,ji->i', bra, ket)

def hutchpp_trace(
    M, initial_matrix, jk, scalar, nvecs, seed
    ):

    c1 = 0.25
    c2 = 0.5
    c3 = 0.25

    m3 = nvecs
    D = initial_matrix.shape[0]

    S = rademacher(nvecs = D, length = int(c1 * m3), seed = seed)
    R = rademacher(nvecs = D, length = int(c2 * m3), seed = seed + 1)
    G = rademacher(nvecs = D, length = int(c3 * m3), seed = seed + 2)

    def _trace(W, Z, KG):
        STZp = np.linalg.pinv(S.T @ Z)

        trace = np.trace(STZp @ np.conjugate(W.T) @ Z)
        trace += (np.trace(G.T @ KG) \
            - np.trace(G.T @ Z @ STZp @ W.T @ G)) / (c3 * m3)
        return trace

    result = np.zeros(M, dtype = np.complex128)

    Z_prev = initial_matrix @ R
    W_prev = initial_matrix @ S
    KG_prev = initial_matrix @ G

    result[0] = _trace(W = W_prev, Z = Z_prev, KG = KG_prev)

    if M >= 1:
        Z_curr = 1j * scalar * (jk @ Z_prev)
        W_curr = 1j * scalar * (jk @ W_prev)
        KG_curr = 1j * scalar * (jk @ KG_prev)
        result[1] = _trace(W = W_curr, Z = Z_curr, KG = KG_curr)

        for i in range(2, M):
            W_next = 2j * scalar * (jk @ W_curr) - W_prev
            Z_next = 2j * scalar * (jk @ Z_curr) - Z_prev
            KG_next = 2j * scalar * (jk @ KG_curr) - KG_prev

            result[i] = _trace(W = W_next, Z = Z_next, KG = KG_next)
            Z_curr, Z_prev = Z_next, Z_curr
            W_curr, W_prev = W_next, W_curr
            KG_curr, KG_prev = KG_next, KG_curr

    return result

def hutchinson_trace(M, initial_matrix, jk, scalar, nvecs, seed):

    result = np.zeros(M, dtype = np.complex128)

    Q = rademacher(
        nvecs = nvecs, length = initial_matrix.shape[0], seed = seed
        ).T

    alpha_prev = initial_matrix @ Q 
    result[0] = np.mean(inner(Q.T , alpha_prev))

    if M >= 1:
        alpha_curr = 1j * scalar * jk @ alpha_prev
        result[1] = np.mean(inner(Q.T , alpha_curr))
    
    for i in range(2, M):
        alpha_next = 2j * scalar * jk @ alpha_curr - alpha_prev
        result[i] = np.mean(inner(Q.T , alpha_next))
        alpha_curr, alpha_prev = alpha_next, alpha_curr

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

def kpm(
    K, Pi, M, nvecs = 64, seed = 1, pad = 1.01,
    trace_eval_mode = 'stochastic'
    ):
    """
    """

    #---------------------------------------------------------------------#
    n = K.shape[0] // 2
    jk = np.array(
        getJK(K), dtype = np.complex128
        )

    Emax = eigs(-1j * jk, 1, return_eigenvectors = False)
    Hw_scalar = 1 / (abs(Emax.real) * pad)
    #---------------------------------------------------------------------#
    if len(Pi.shape) == 1:
        assert len(diag_proj) == n * 2
        foo = diag_proj[:n] * diag_proj[n:]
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

    if trace_eval_mode == 'exact':
        moment = exact_trace(
            initial_matrix = initial_matrix, M = M, 
            jk = jk, scalar = Hw_scalar
        )
    elif trace_eval_mode == 'stochastic' or trace_eval_mode == 'hutchinson':
        moment = hutchinson_trace(
            initial_matrix = initial_matrix, M = M, 
            jk = jk, scalar = Hw_scalar, nvecs = nvecs, seed = seed
        )
    elif trace_eval_mode == 'hutchpp':
        moment = hutchpp_trace(
            initial_matrix = initial_matrix, M = M, 
            jk = jk, scalar = Hw_scalar, nvecs = nvecs, seed = seed
        )

    return moment.real
