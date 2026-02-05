import time
from scipy.sparse.linalg import LinearOperator, eigs

def apply_J(v):
    """J @ v for J = [[0,I],[-I,0]] with v split into (q,p)."""
    n2 = v.shape[0]
    n = n2 // 2
    return np.concatenate([v[n:], -v[:n]])

def kpm_matfree(Kop_matvec, dim, Pi_diag, M, nvecs=64, seed=1, pad=1.01, grid_size=4000):
    """
    Matrix-free analogue of kpm.kpm() :contentReference[oaicite:26]{index=26}
    Inputs:
      - Kop_matvec: function v->K@v
      - dim: dimension of K (2n)
      - Pi_diag: 1D array of length dim (0/1 like your Pi diagonal in systemA)
    """
    rng = np.random.default_rng(seed)
    Pi_diag = np.asarray(Pi_diag, dtype=np.float64)

    def Pi_apply(v):
        return Pi_diag * v

    # Define operator A = -i * (J K) whose extremal eigenvalue gives Emax, like your code does with -1j*jk :contentReference[oaicite:27]{index=27}
    def A_mv(v):
        return (-1.0j) * apply_J(Kop_matvec(v))

    A = LinearOperator((dim, dim), matvec=A_mv, dtype=np.complex128)

    t0 = time.time()
    # largest magnitude eigenvalue (complex); take real part magnitude like you do
    lam = eigs(A, k=1, return_eigenvectors=False)[0]
    Emax = abs(lam.real)
    Hw_scalar = 1.0 / (Emax * pad)
    runtime = {"Emax": time.time() - t0}

    # initial operator B = i * (Pi J Pi) K, matching your initial_matrix :contentReference[oaicite:28]{index=28}
    def B_mv(v):
        w = Kop_matvec(v)
        w = Pi_apply(w)
        w = apply_J(w)
        w = Pi_apply(w)
        return 1.0j * w

    B = LinearOperator((dim, dim), matvec=B_mv, dtype=np.complex128)

    # Chebyshev recursion uses operator C = i * scalar * (J K)  (see hutchinson_trace: alpha_curr = 1j*scalar*jk@... :contentReference[oaicite:29]{index=29})
    def C_mv(v):
        return 1.0j * Hw_scalar * apply_J(Kop_matvec(v))

    C = LinearOperator((dim, dim), matvec=C_mv, dtype=np.complex128)

    # Hutchinson probes (real but stored complex like your normal_probe) :contentReference[oaicite:30]{index=30}
    Q = rng.standard_normal((dim, nvecs)).astype(np.complex128)

    t0 = time.time()
    alpha_prev = B @ Q                      # dim x nvecs
    mu = np.zeros(M, dtype=np.complex128)
    mu[0] = np.mean(np.sum(np.conj(Q) * alpha_prev, axis=0))

    if M > 1:
        alpha_curr = C @ alpha_prev
        mu[1] = np.mean(np.sum(np.conj(Q) * alpha_curr, axis=0))
    else:
        alpha_curr = None

    # recurrence
    for m in range(2, M):
        alpha_next = 2.0 * (C @ alpha_curr) - alpha_prev
        mu[m] = np.mean(np.sum(np.conj(Q) * alpha_next, axis=0))
        alpha_prev, alpha_curr = alpha_curr, alpha_next

    runtime["moments"] = time.time() - t0

    # reuse your spectral reconstruction (copied from your kpm.py)
    g = jackson_kernel(M)
    eps = np.linspace(1e-6, 1.0 - 1e-6, grid_size)
    T = np.zeros((M, grid_size))
    T[0, :] = 1.0
    if M > 1:
        T[1, :] = eps
    for m in range(2, M):
        T[m, :] = 2 * eps * T[m - 1, :] - T[m - 2, :]

    mu = mu.real
    denom_w = np.pi * np.sqrt(1.0 - eps**2)
    f_eps = (g[0] * mu[0] + 2.0 * np.sum((g[1:, None] * mu[1:, None]) * T[1:, :], axis=0)) / denom_w

    E = eps / Hw_scalar
    rho_A = f_eps * Hw_scalar
    rho_ph = np.where(E > 0.0, rho_A / np.maximum(E, 1e-14), 0.0)

    return dict(mu=mu, E=E, Emax=Emax, rho_A=rho_A, rho_ph=rho_ph, runtime=runtime)


def jackson_kernel(M: int) -> np.ndarray:
    m = np.arange(M)
    N = M - 1
    g = ((N - m + 1) * np.cos(np.pi * m / (N + 1)) +
         np.sin(np.pi * (m + 1) / (N + 1)) / np.tan(np.pi / (N + 1))) / (N + 1)
    return g

