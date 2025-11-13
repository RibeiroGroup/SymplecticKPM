# hopfield_kpm.py
# ----------------------------------------------------------------------
# Kernel Polynomial Method for Hopfield-weighted DOS
#     ρ_ph(ω) = (1/ω) Tr[ N_em δ(ω - H_ω) ],  ω > 0
#
# where H_ω = i K^{1/2} J K^{1/2} (Hermitian) and
#       N_em = i K^{1/2} Π J Π K^{1/2}.
#
# This file provides:
#   - Builders for H_ω and N_em from (K, Π)
#   - Exact evaluation of Hopfield weights
#   - KPM evaluation of ρ_ph(ω) with Jackson kernel
#   - Example constructors for A and B
#   - Utilities for comparison/integration around peaks
# ----------------------------------------------------------------------

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Tuple

# ---------- Symplectic basics ----------

def symplectic_J(n: int) -> np.ndarray:
    """J = [[0, I],[-I, 0]] with I(n×n)"""
    Z = np.zeros((n, n))
    I = np.eye(n)
    return np.block([[Z, I], [-I, Z]])

def K_half(K: np.ndarray) -> np.ndarray:
    """Symmetric square root of positive-definite K."""
    vals, vecs = np.linalg.eigh(K)
    return vecs @ np.diag(np.sqrt(vals)) @ vecs.T

def build_H_and_Nem(K: np.ndarray, Pi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """self.
    Given K (4N×4N in [q, p] ordering) and the EM projector Π (same shape),
    returns H_ω = i K^{1/2} J K^{1/2} and N_em = i K^{1/2} Π J Π K^{1/2}.
    """
    # infer n from K size: K is (2N+2N)×(2N+2N) in [q; p]
    d = K.shape[0]
    if d % 2 != 0:
        raise ValueError("K must have even dimension (q+p).")
    n = d // 2
    J = symplectic_J(n)
    Kh = K_half(K)
    H = 1j * (Kh @ J @ Kh)                       # Hermitian
    Nem = 1j * (Kh @ (Pi @ J @ Pi) @ Kh)         # Hermitian (may be indefinite)
    return H, Nem

# ---------- Exact Hopfield weights ----------

@dataclass
class ExactHopfieldResult:
    omegas: np.ndarray          # positive eigenfrequencies ω_j
    uvecs: np.ndarray           # Euclidean-orthonormal eigenvectors u_j
    w_ph: np.ndarray            # Hopfield photon weights w_j^ph = <u_j,N_em u_j>/ω_j

def exact_hopfield_weights(H: np.ndarray, Nem: np.ndarray, tol: float = 1e-12) -> ExactHopfieldResult:
    """Diagonalize H and compute positive-spectrum Hopfield weights."""
    w, U = np.linalg.eigh(H)  # w real, U unitary
    sel = w > tol
    wpos = w[sel]
    Upos = U[:, sel]
    w_ph = np.array([ (np.vdot(Upos[:,j], Nem @ Upos[:,j]) / wpos[j]).real for j in range(len(wpos)) ])
    return ExactHopfieldResult(omegas=wpos, uvecs=Upos, w_ph=w_ph)

# ---------- KPM core (Jackson kernel) ----------

def jackson_kernel(M: int) -> np.ndarray:
    """Jackson kernel coefficients to suppress Gibbs oscillations."""
    m = np.arange(M)
    N = M - 1
    g = ((N - m + 1) * np.cos(np.pi * m / (N + 1)) +
         np.sin(np.pi * (m + 1) / (N + 1)) / np.tan(np.pi / (N + 1))) / (N + 1)
    return g

@dataclass
class KPMParams:
    M: int = 512               # number of Chebyshev moments
    grid_size: int = 4000      # energy grid resolution
    pad: float = 1.05          # spectrum padding for scaling
    seed: int = 0              # RNG seed for stochastic traces
    method: str = "stochastic" # 'stochastic' or 'exact'
    nvec: int = 32             # number of random vectors (ignored if method='exact')

@dataclass
class KPMResult:
    E: np.ndarray              # energy grid
    rho_A: np.ndarray          # Tr[A δ(E-H)] KPM estimate
    rho_ph: np.ndarray         # photon-weighted DOS = rho_A(E)/E for E>0 (else 0)
    scale: Tuple[float, float, float, float]  # (a, b, Emin, Emax)

def _scale_to_interval(H: np.ndarray, pad: float) -> Tuple[np.ndarray, float, float, float, float]:
    """Map H -> Hs in [-1,1]: Hs = (H - b I) / a with slight padding."""
    evals = np.linalg.eigvalsh(H)
    Emin, Emax = evals.min(), evals.max()
    a = 0.5 * (Emax - Emin) * pad
    b = 0.5 * (Emax + Emin)
    Hs = (H - b * np.eye(H.shape[0])) / a
    return Hs, a, b, Emin, Emax

def kpm_projected_dos(H: np.ndarray,
                      A: np.ndarray,
                      params: KPMParams = KPMParams()) -> KPMResult:
    """
    KPM estimator for ρ_A(E) = Tr[A δ(E - H)] and ρ_ph(E) = ρ_A(E)/E (E>0), 0 for E<=0.
    Works for general Hermitian H and Hermitian A (projection/observable).
    """
    n = H.shape[0]
    Hs, a, b, Emin, Emax = _scale_to_interval(H, params.pad)

    # Prepare vectors for Hutchinson trace estimator
    rng = np.random.default_rng(params.seed)
    if params.method == "exact":
        vecs = [np.eye(n)[:, i] for i in range(n)]  # exact canonical basis (sum, not average)
        denom = 1.0
    else:
        vecs = [rng.choice([-1.0, 1.0], size=n).astype(np.complex128) for _ in range(params.nvec)]
        denom = float(len(vecs))

    M = params.M
    mu = np.zeros(M, dtype=np.complex128)

    # Chebyshev recurrence per probe vector:
    # alpha_0 = r
    # alpha_1 = Hs r
    # alpha_{m+1} = 2 Hs alpha_m - alpha_{m-1}
    for r in vecs:
        alpha_prev = r
        alpha = Hs @ r
        mu[0] += np.vdot(r, A @ alpha_prev)
        if M > 1:
            mu[1] += np.vdot(r, A @ alpha)
        for m in range(2, M):
            alpha_next = 2 * (Hs @ alpha) - alpha_prev
            mu[m] += np.vdot(r, A @ alpha_next)
            alpha_prev, alpha = alpha, alpha_next

    # Average for stochastic; exact method uses denom=1.0 (sum over basis)
    mu = (mu / denom).real
    #print(mu)

    # Reconstruct spectral density on ε ∈ (-1,1)
    g = jackson_kernel(M)
    eps = np.linspace(-0.999999, 0.999999, params.grid_size)

    # Chebyshev polynomials T_m(ε) via recurrence
    T = np.zeros((M, params.grid_size))
    T[0, :] = 1.0
    if M > 1:
        T[1, :] = eps
    for m in range(2, M):
        T[m, :] = 2 * eps * T[m - 1, :] - T[m - 2, :]

    # KPM reconstruction (note the 1/(π√(1-ε^2)) weight)
    denom_w = np.pi * np.sqrt(1.0 - eps**2)
    f_eps = (g[0] * mu[0] + 2.0 * np.sum((g[1:, None] * mu[1:, None]) * T[1:, :], axis=0)) / denom_w

    # Map back to physical energies E = a ε + b, and scale δ by 1/a
    E = a * eps + b
    rho_A = f_eps / a

    # Photon-weighted DOS: ρ_ph(E) = ρ_A(E)/E for E>0, else 0.
    eps_floor = 1e-14
    rho_ph = np.where(E > 0.0, rho_A / np.maximum(E, eps_floor), 0.0)

    return KPMResult(E=E, rho_A=rho_A, rho_ph=rho_ph, scale=(a, b, Emin, Emax))

# ---------- Examples ----------

def example_A(Omega_c: float, Omega_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Example A (uncoupled): K = diag(Ω_c^2, Ω_m^2, 1, 1), Π selects EM (q_c, p_c).
    """
    K = np.diag([Omega_c**2, Omega_m**2, 1.0, 1.0])
    Pi = np.diag([1, 0, 1, 0])
    return K, Pi

def example_B() -> Tuple[np.ndarray, np.ndarray]:
    """
    Example B (with q–q and p–q mixing).
    """
    K = np.array([
        [1.69, 0.70, 0.00, 0.20],
        [0.70, 0.81, 0.00, 0.00],
        [0.00, 0.00, 1.00, 0.25],
        [0.20, 0.00, 0.25, 1.10],
    ])
    Pi = np.diag([1, 0, 1, 0])
    return K, Pi

def example_C() -> Tuple[np.ndarray, np.ndarray]:
    """
    Example C (with q–q and p–q mixing).
    """
    mol_freq = 0.007
    cav_freq = 0.007
    g = 0.0008

    hessian = np.zeros((4,4))
        
    hessian[0,0] = mol_freq**2 + g**2
    hessian[1,1] = cav_freq**2
    hessian[2,2] = 1
    hessian[3,3] = 1

    hessian[0,1] = g * cav_freq
    hessian[1,0] = g * cav_freq

    Pi = np.diag([0,1,0,1])
    return hessian, Pi

# ---------- Utilities ----------

def integrate_positive(E: np.ndarray, y: np.ndarray) -> float:
    """∫_{E>0} y(E) dE via trapezoidal rule."""
    sel = E > 0.0
    return float(np.trapz(y[sel], E[sel]))

def integrate_windows(E: np.ndarray, y: np.ndarray,
                      centers: np.ndarray, half_width: float = 0.08) -> np.ndarray:
    """Integrate y(E) over small windows around each center frequency."""
    out = []
    for c in centers:
        sel = (E > (c - half_width)) & (E < (c + half_width))
        out.append(float(np.trapz(y[sel], E[sel])))
    return np.array(out)
