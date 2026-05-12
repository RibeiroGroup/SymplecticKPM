import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from dataclasses import dataclass

from tqdm import tqdm

import numpy as np
from scipy.linalg import hadamard
import sympy as sm

import core.utils as utils

@dataclass
class KpmResult:
    moment : np.ndarray
    E : np.ndarray
    Emax : np.float64 | None
    Hw_scalar : np.float64
    rho_A : np.ndarray
    rho_ph : np.ndarray
    runtime : dict


class BaseKPM:
    def __init__(self, seed, nvecs, K_dim, probe_type='hutchinson'):
        self.seed = seed
        self.nvecs = nvecs
        self.K_dim = K_dim

        self.alpha = None
        self.alpha_prev = None
        self.alpha_curr = None
        self.beta = None

        self.curr_moment = 0
        self.moment = []

        assert probe_type in [
            'hutchinson',
            'orthogonal',
            'hadamard',
            'complex',
            'discrete_complex',
            'mub'
            ]
        self.probe_type = probe_type

        self.reset(seed=seed, nvecs=nvecs)

    def reset(self, seed, nvecs):
        if seed is not None:
            self.seed = seed
        elif self.seed is None:
            raise ValueError("A seed must be provided when initializing KPM state.")

        assert isinstance(nvecs, int) and nvecs > 0
        self.nvecs = nvecs // 2

        rng = np.random.default_rng(self.seed)
        if self.probe_type == 'hutchinson':
            alpha = _build_hutchinson_probe_vectors(
                rng=rng,
                nvecs=nvecs,
                K_dim=self.K_dim
            )
        elif self.probe_type == 'orthogonal':
            alpha = _build_orthogonal_probe_vectors(
                rng=rng,
                nvecs=nvecs,
                K_dim=self.K_dim
            )
        elif self.probe_type == 'hadamard':
            alpha = _build_hadamard_probe_vectors(
                rng=rng,
                nvecs=nvecs,
                K_dim=self.K_dim
            )
        elif self.probe_type == 'complex':
            alpha = _build_complex_probe_vectors(
                rng=rng,
                nvecs=nvecs,
                K_dim=self.K_dim
            )
        elif self.probe_type == 'discrete_complex':
            alpha = _build_discrete_complex_probe_vectors(
                rng=rng,
                nvecs=nvecs,
                K_dim=self.K_dim
            )
        elif self.probe_type == 'mub':
            alpha = _build_mub_probe_vectors(
                rng=rng,
                nvecs=nvecs,
                K_dim=self.K_dim
            )
        else:
            raise NotImplementedError
        
        self.alpha = np.vstack([alpha, _J(alpha, half_dim=self.K_dim // 2)])
        self.alpha = np.asarray(self.alpha, dtype=np.complex128)

        self.alpha_prev = None
        self.alpha_curr = None
        self.beta = None
        self.curr_moment = 0
        self.moment = []

    def _J(self, vec):
        return _J(vec=vec, half_dim=self.K_dim // 2)

    def __call__(self, max_moment, grid_size=2000):
        if self.curr_moment == 0:
            self.get_moment(num_moments=max_moment)
        elif self.curr_moment < max_moment:
            self.get_moment(num_moments=max_moment - self.curr_moment)

        moment = np.asarray(self.moment, dtype=np.complex128).real
        return construct_approximator(
            moment=moment[:max_moment],
            grid_size=grid_size,
            Hw_scalar=self.Hw_scalar,
            Emax=self.Emax,
        )


class OriginalKPM(BaseKPM):
    def __init__(self, seed, nvecs, K, K_dim, Pi, pad=1.01, probe_type='hutchinson'):
        super().__init__(seed, nvecs, K_dim, probe_type=probe_type)
        self.pad = pad

        assert isinstance(K, np.ndarray) and K.shape == (K_dim, K_dim)
        assert isinstance(Pi, np.ndarray) and Pi.shape == K.shape

        D, U = np.linalg.eigh(K)
        if not np.all(D > 0):
            raise Exception("The Hessian is not positive-definite!")

        sqrtK = U @ np.diag(np.sqrt(D)) @ U.T

        self.Hw = 1j * sqrtK @ getJK(sqrtK)
        omega, _ = np.linalg.eigh(self.Hw)
        self.Emax = float(np.max(np.abs(omega)))

        self.Hw_scalar = 1 / (self.Emax * self.pad)
        self.Hw *= self.Hw_scalar
        self.Nw = 1j * sqrtK @ Pi @ getJK(Pi) @ sqrtK

    def _Hw(self, alpha):
        return alpha @ self.Hw.T

    def _Nw(self, alpha):
        return alpha @ self.Nw.T

    def get_moment(self, num_moments):
        assert isinstance(num_moments, int) and num_moments > 0

        moments_to_add = num_moments

        if self.curr_moment == 0 and moments_to_add > 0:
            self.beta = -self._Nw(self.alpha.conj())
            self.alpha_prev = self.alpha
            self.moment.append(_trace(self.beta, self.alpha_prev))
            self.curr_moment = 1
            moments_to_add -= 1

        if self.curr_moment == 1 and moments_to_add > 0:
            self.alpha_curr = self._Hw(self.alpha_prev)
            self.moment.append(_trace(self.beta, self.alpha_curr))
            self.curr_moment = 2
            moments_to_add -= 1

        for _ in tqdm(range(moments_to_add)):
            alpha_next = 2 * self._Hw(self.alpha_curr) - self.alpha_prev
            self.moment.append(_trace(self.beta, alpha_next))
            self.curr_moment += 1
            self.alpha_prev, self.alpha_curr = self.alpha_curr, alpha_next

        return self.moment


class DenseFastKPM(BaseKPM):
    def __init__(self, seed, nvecs, K, K_dim, Pi, pad=1.05, probe_type='hutchinson'):
        self.pad = pad
        self.K = K
        self.Pi = Pi
        self.Kt = None
        self.JKt = None
        self.Pit = None

        assert isinstance(K, np.ndarray) and K.shape == (K_dim, K_dim)
        self.K = np.asarray(K, dtype=np.float64)
        self.Kt = np.ascontiguousarray(self.K.T)

        if isinstance(Pi, np.ndarray):
            assert Pi.shape == (K_dim, K_dim)
            self.Pi = np.asarray(Pi, dtype=np.float64)
            self.Pit = np.ascontiguousarray(self.Pi.T)
        elif not hasattr(Pi, "vecdot"):
            raise TypeError("Pi must be an ndarray or provide vecdot().")

        super().__init__(seed, nvecs, K_dim, probe_type=probe_type)

        self._compute_Emax()
        self.JKt = np.ascontiguousarray((1j * self.Hw_scalar) * getJK(self.K).T)

    def _K(self, vec):
        return vec @ self.Kt

    def _Pi(self, vec):
        if self.Pit is not None:
            return vec @ self.Pit

        vec = np.asarray(vec, dtype=np.result_type(vec.dtype, np.float64))
        out = self.Pi.vecdot(vec)
        if out.shape != vec.shape:
            raise ValueError(
                "Pi.vecdot returned unexpected shape: "
                f"{out.shape} for input {vec.shape}"
            )
        return out

    def _JK(self, vec):
        return vec @ self.JKt

    def _compute_Emax(self):
        vec = np.random.normal(size=(self.K_dim,))
        self.Emax = utils.symplectic_power_iteration(self._K, vec, J=self._J)
        assert self.Emax > 0
        self.Hw_scalar = 1 / (self.Emax * self.pad)

    def get_moment(self, num_moments):
        assert isinstance(num_moments, int) and num_moments > 0

        moments_to_add = num_moments

        if self.curr_moment == 0 and moments_to_add > 0:
            alpha0 = 1j * self._Pi(self._J(self._Pi(self._K(self.alpha))))
            self.moment.append(_trace(self.alpha.conj(), alpha0))
            self.curr_moment = 1
            self.alpha_prev = alpha0
            moments_to_add -= 1

        if self.curr_moment == 1 and moments_to_add > 0:
            alpha1 = self._JK(self.alpha_prev)
            self.moment.append(_trace(self.alpha.conj(), alpha1))
            self.curr_moment = 2
            self.alpha_curr = alpha1
            moments_to_add -= 1

        for _ in tqdm(range(moments_to_add)):
            alpha_next = 2 * self._JK(self.alpha_curr) - self.alpha_prev
            self.moment.append(_trace(self.alpha.conj(), alpha_next))
            self.curr_moment += 1
            self.alpha_prev, self.alpha_curr = self.alpha_curr, alpha_next

        return self.moment


class FastKPM(BaseKPM):
    def __init__(self, seed, nvecs, K, K_dim, Pi, pad=1.01, probe_type='hutchinson'):
        super().__init__(seed, nvecs, K_dim, probe_type=probe_type)

        self.K = K
        self.Pi = Pi

        try:
            self.Emax = float(K.compute_Emax())
        except AttributeError:
            raise Exception("Expect the Hessian object to have compute_Emax method.")

        self.pad = pad
        assert self.Emax > 0
        self.Hw_scalar = 1 / (self.Emax * pad)

        if not hasattr(self.K, "vecdot"):
            raise Exception("Provided K_operator does not have vecdot method!")
        if not hasattr(self.Pi, "vecdot"):
            raise Exception("Provided Pi_operator does not have vecdot method!")

    def _K(self, vec):
        out = self.K.vecdot(vec)
        if out.shape != vec.shape:
            raise ValueError(
                "K_operator.vecdot returned unexpected shape: "
                f"{out.shape} for input {vec.shape}"
            )
        return out

    def _Pi(self, vec):
        out = self.Pi.vecdot(vec)
        if out.shape != vec.shape:
            raise ValueError(
                "Pi_operator.vecdot returned unexpected shape: "
                f"{out.shape} for input {vec.shape}"
            )
        return out

    def get_moment(self, num_moments):
        assert isinstance(num_moments, int) and num_moments > 0

        moments_to_add = num_moments

        if self.curr_moment == 0 and moments_to_add > 0:
            alpha0 = 1j * self._Pi(self._J(self._Pi(self._K(self.alpha))))
            self.moment.append(_trace(self.alpha, alpha0))
            self.curr_moment = 1
            self.alpha_prev = alpha0
            moments_to_add -= 1

        if self.curr_moment == 1 and moments_to_add > 0:
            alpha1 = (1j * self.Hw_scalar) * self._J(self._K(self.alpha_prev))
            self.moment.append(_trace(self.alpha, alpha1))
            self.curr_moment = 2
            self.alpha_curr = alpha1
            moments_to_add -= 1

        for _ in tqdm(range(moments_to_add)):
            alpha_next = (2j * self.Hw_scalar) * self._J(self._K(self.alpha_curr)) - self.alpha_prev
            self.moment.append(_trace(self.alpha, alpha_next))
            self.curr_moment += 1
            self.alpha_prev, self.alpha_curr = self.alpha_curr, alpha_next

        return self.moment


def _trace(alpha, beta):
    return np.mean(np.einsum("ij,ij->i", alpha, beta))

def _build_hutchinson_probe_vectors(rng, nvecs, K_dim):
    Z = rng.choice([-1.0, 1.0], size=(nvecs, K_dim))
    return Z

def _build_orthogonal_probe_vectors(rng, nvecs, K_dim):
    Z = rng.choice([-1.0, 1.0], size=(nvecs, K_dim))

    Q, R = np.linalg.qr(Z.T, mode="reduced")
    diag = np.abs(np.diag(R))

    if diag.size == 0:
        raise ValueError("Probe QR factorization failed to produce any basis vectors.")

    rank_tol = np.finfo(diag.dtype).eps * max(Z.shape) * diag.max()
    rank = max(1, int(np.sum(diag > rank_tol)))

    return Q[:, :rank].T.astype(np.complex128)

def _build_hadamard_probe_vectors(rng, nvecs, K_dim):
    order = 1
    while order < max(nvecs, K_dim):
        order <<= 1

    hadamard_mat = hadamard(order, dtype=np.float64)
    row_idx = rng.choice(order, size=nvecs, replace=False)
    signs = rng.choice([-1.0, 1.0], size=(nvecs, 1))
    return signs * hadamard_mat[row_idx, :K_dim]

def _build_complex_probe_vectors(rng, nvecs, K_dim):

    phi = rng.uniform(0, 2 * np.pi, size = (nvecs, K_dim))

    ei_phi = np.exp(1j * phi)
        
    return ei_phi

def _build_discrete_complex_probe_vectors(rng, nvecs, K_dim):

    probe = rng.choice([1,-1,1j,-1j], size = (nvecs, K_dim))
        
    return probe

def _build_mub_probe_vectors(rng, nvecs, K_dim):
    N = max(nvecs, K_dim)

    N = sm.nextprime(N)

    probes = np.zeros((nvecs, N))
    probes = np.asarray(probes, dtype = np.complex128)

    for i in range(nvecs):
        k = rng.integers(0, N+1)
        v = rng.integers(0, N)
        probes[i,:] = _mub_single_probe(N, k, v)

    padded_probes = probes[:,:K_dim]

    return padded_probes

def _mub_single_probe(N, k, v):
    assert k <= N and v < N

    if k == 0:
        x = np.zeros(N)
        x[v] = np.sqrt(N)
        return x
    
    j = np.arange(N)

    phase_integer = j * v + ((j + 1) * (j + 2) // 2) * k

    x = np.exp(2j * np.pi * phase_integer / N)

    return x

def _J(
        vec : np.ndarray,
        half_dim : int | None = None,
        ):
    if vec.ndim == 2:
        out = np.empty_like(vec)
        if half_dim is None:
            half_dim = vec.shape[1] // 2
        out[:, :half_dim] = vec[:, half_dim:]
        out[:, half_dim:] = -vec[:, :half_dim]
        return out

    if vec.ndim == 1:
        out = np.empty_like(vec)
        if half_dim is None:
            half_dim = vec.shape[0] // 2
        out[:half_dim] = vec[half_dim:]
        out[half_dim:] = -vec[:half_dim]
        return out

    raise Exception("_J only accept 1D or 2D array!")


def getJK(K):
    n = K.shape[0] // 2

    JK = np.zeros(K.shape, dtype=K.dtype)
    JK[:n, :n] = K[n:, :n]
    JK[n:, n:] = -K[:n, n:]
    JK[n:, :n] = -K[:n, :n]
    JK[:n, n:] = K[n:, n:]

    return JK


def construct_approximator(moment, grid_size, Hw_scalar, Emax, eps_max = 0.999999):
    M = len(moment)

    g = jackson_kernel(M)
    eps = np.linspace(0.000001, eps_max, grid_size)

    T = np.zeros((M, grid_size))
    T[0, :] = 1.0
    if M > 1:
        T[1, :] = eps
    for m in range(2, M):
        T[m, :] = 2 * eps * T[m - 1, :] - T[m - 2, :]

    denom_w = np.pi * np.sqrt(1.0 - eps**2)
    f_eps = (g[0] * moment[0] + 2.0 * np.sum((g[1:, None] * moment[1:, None]) * T[1:, :], axis=0)) / denom_w

    E = eps / Hw_scalar
    rho_A = f_eps * Hw_scalar

    eps_floor = 1e-14
    rho_ph = np.where(E > 0.0, rho_A / np.maximum(E, eps_floor), 0.0)

    return KpmResult(
        moment=moment,
        E=E,
        Emax=Emax,
        Hw_scalar=Hw_scalar,
        rho_A=rho_A,
        rho_ph=rho_ph,
        runtime=None,
    )


def jackson_kernel(M: int) -> np.ndarray:
    m = np.arange(M)
    N = M - 1
    g = ((N - m + 1) * np.cos(np.pi * m / (N + 1)) +
         np.sin(np.pi * (m + 1) / (N + 1)) / np.tan(np.pi / (N + 1))) / (N + 1)
    return g
