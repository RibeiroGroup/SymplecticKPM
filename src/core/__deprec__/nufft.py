import os
import numpy as np

try:
    import finufft
except ImportError:
    finufft = None

class NUFFT:
    """
    Matrix-free replacement for q_phi_block and p_phi_block contractions.

    Assumptions:
      - coupling_disorder == 0 (i.e. Omega_R is a scalar, not Omega_R[k,n]).
        If you later add coupling disorder, this transform structure breaks.
      - uses the same TE/TM structure as electromagnetic.eval_mode_function :contentReference[oaicite:11]{index=11}
    """

    def __init__(self, R, K, Lx, Ly, Lz, Omega_R, eps=1e-9, nthreads=None):
        if finufft is None:
            raise ImportError("finufft is required for NUFFT coupling: pip install finufft")

        self.Omega_R = float(Omega_R)
        self.eps = eps
        self.nthreads = self._resolve_nthreads(nthreads)
        print('FiNUFFT using ', self.nthreads, ' threads.')

        # mode integer triplets [nx, ny, nz]
        K = np.asarray(K, dtype=np.int64)
        self.nx = K[:, 0].astype(np.float64)
        self.ny = K[:, 1].astype(np.float64)
        self.nz = K[:, 2].astype(np.float64)  # integer nz used with kz = pi*nz/Lz :contentReference[oaicite:12]{index=12}

        # cavity dims
        self.Lx = Lx
        self.Ly = Ly
        self.Lz = Lz

        # scaled coordinates for NUFFT phase:
        # exp(i*(nx*x + ny*y + nz*z)), with
        #   x = 2π X/Lx, y = 2π Y/Ly, z = π Z/Lz  (because kz = π*nz/Lz) :contentReference[oaicite:13]{index=13}
        self.x = (2.0 * np.pi * R[:, 0] / Lx)
        self.y = (2.0 * np.pi * R[:, 1] / Ly)
        self.z = (1.0 * np.pi * R[:, 2] / Lz)

        # Map x,y to [-pi, pi) for finufft stability
        self.x = (self.x + np.pi) % (2 * np.pi) - np.pi
        self.y = (self.y + np.pi) % (2 * np.pi) - np.pi
        # z is already in [0, pi] usually; keep as-is.

    @staticmethod
    def _read_nthreads():
        value = os.environ.get("OMP_NUM_THREADS")
        if value is None:
            return None
        try:
            nthreads = int(value)
        except ValueError:
            return None
        return nthreads if nthreads > 0 else None

    @classmethod
    def _resolve_nthreads(cls, nthreads):
        if nthreads is None:
            return cls._read_nthreads()
        try:
            nthreads = int(nthreads)
        except (TypeError, ValueError):
            return None
        return nthreads if nthreads > 0 else None

    # ---------- helpers: build sin/cos transforms via ±nz ----------
    def sum_over_kvector(self, strengths_point: np.ndarray):
        """
        strengths_point: complex array (N,)
        Returns sin_modes, cos_modes (both complex arrays length K)
        """

        """
        # deprecated for loop
        if strengths_point.ndim == 2:
            sin_list = []
            cos_list = []
            for row in strengths_point:
                sin_row, cos_row = self.sum_over_kvector(row)
                sin_list.append(sin_row)
                cos_list.append(cos_row)
            return np.vstack(sin_list), np.vstack(cos_list)
        """

        M = len(self.x)
        if len(strengths_point.shape) == 2:
            assert strengths_point.shape[1] == M
        elif len(strengths_point.shape) == 1:
            assert len(strengths_point) == M
        else:
            raise Exception
        strengths_point = np.ascontiguousarray(strengths_point, dtype=np.complex128)

        # F(+nz): Σ_n c_n exp(i(nx x_n + ny y_n + nz z_n))
        kwargs = {
            "nthreads": self.nthreads
            } if self.nthreads is not None else {}
        Fp = finufft.nufft3d3(
            self.x, self.y, self.z, strengths_point,
            self.nx, self.ny, self.nz,
            isign=+1, eps=self.eps, **kwargs
        )

        # F(-nz)
        Fn = finufft.nufft3d3(
            self.x, self.y, self.z, strengths_point,
            self.nx, self.ny, -self.nz,
            isign=+1, eps=self.eps, **kwargs
        )

        sin_modes = (Fp - Fn) / (2.0j)   # corresponds to sin(kz z) * exp(i kappa·r)
        cos_modes = (Fp + Fn) / 2.0      # corresponds to cos(kz z) * exp(i kappa·r)
        return sin_modes, cos_modes

    def sum_over_position(self, coeff_modes: np.ndarray):
        """
        coeff_modes: complex array (K,) living on (nx,ny,nz).
        Returns sin_points, cos_points (complex arrays length N)
        """
        """
        if coeff_modes.ndim == 2:
            sin_list = []
            cos_list = []
            for row in coeff_modes:
                sin_row, cos_row = self.sum_over_position(row)
                sin_list.append(sin_row)
                cos_list.append(cos_row)
            return np.vstack(sin_list), np.vstack(cos_list)
        """
        
        N = len(self.nx)
        if len(coeff_modes.shape) == 2:
            assert coeff_modes.shape[1] == N
        elif len(coeff_modes.shape) == 1:
            assert len(coeff_modes) == N
        else:
            raise Exception
        coeff_modes = np.ascontiguousarray(coeff_modes, dtype=np.complex128)

        # Swap roles: treat modes as "sources" at (nx,ny,±nz) and evaluate at target "freq" = (x,y,z).
        kwargs = {"nthreads": self.nthreads} if self.nthreads is not None else {}
        Fp = finufft.nufft3d3(
            self.nx, self.ny, self.nz, coeff_modes,
            self.x, self.y, self.z,
            isign=+1, eps=self.eps, **kwargs
        )
        Fn = finufft.nufft3d3(
            self.nx, self.ny, -self.nz, coeff_modes,
            self.x, self.y, self.z,
            isign=+1, eps=self.eps, **kwargs
        )

        sin_points = (Fp - Fn) / (2.0j)
        cos_points = (Fp + Fn) / 2.0
        return sin_points, cos_points
