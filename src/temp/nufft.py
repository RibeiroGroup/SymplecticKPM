import numpy as np

try:
    import finufft
except ImportError:
    finufft = None


class NUFFTCoupling:
    """
    Matrix-free replacement for q_phi_block and p_phi_block contractions.

    Assumptions:
      - coupling_disorder == 0 (i.e. Omega_R is a scalar, not Omega_R[k,n]).
        If you later add coupling disorder, this transform structure breaks.
      - uses the same TE/TM structure as electromagnetic.eval_mode_function :contentReference[oaicite:11]{index=11}
    """

    def __init__(self, phonon, field, k_int, Omega_R_scalar: float, eps=1e-9):
        if finufft is None:
            raise ImportError("finufft is required for NUFFT coupling: pip install finufft")

        self.phonon = phonon
        self.field = field
        self.Omega_R = float(Omega_R_scalar)
        self.eps = eps

        # mode integer triplets [nx, ny, nz]
        k_int = np.asarray(k_int, dtype=np.int64)
        self.nx = k_int[:, 0].astype(np.float64)
        self.ny = k_int[:, 1].astype(np.float64)
        self.nz = k_int[:, 2].astype(np.float64)  # integer nz used with kz = pi*nz/Lz :contentReference[oaicite:12]{index=12}

        # cavity dims
        Lx, Ly, Lz = field.box_dim

        # scaled coordinates for NUFFT phase:
        # exp(i*(nx*x + ny*y + nz*z)), with
        #   x = 2π X/Lx, y = 2π Y/Ly, z = π Z/Lz  (because kz = π*nz/Lz) :contentReference[oaicite:13]{index=13}
        R = phonon.sites
        self.x = (2.0 * np.pi * R[:, 0] / Lx)
        self.y = (2.0 * np.pi * R[:, 1] / Ly)
        self.z = (1.0 * np.pi * R[:, 2] / Lz)

        # Map x,y to [-pi, pi) for finufft stability
        self.x = (self.x + np.pi) % (2 * np.pi) - np.pi
        self.y = (self.y + np.pi) % (2 * np.pi) - np.pi
        # z is already in [0, pi] usually; keep as-is.

        # TE polarization eta (K,3) 
        self.eta = np.asarray(field.eta, dtype=np.float64)

        # TM vectors use the scaled z_vec and kappa vectors exactly like eval_mode_function :contentReference[oaicite:15]{index=15}
        kappa_over_k = (field.kappa / field.k_val)  # (K,)
        kz_over_k = (field.kz / field.k_val)        # (K,)

        self.z_vec_scaled = field.z_vec * kappa_over_k[:, None]         # (K,3)
        self.kappa_scaled = field.kappa_unit * kz_over_k[:, None]       # (K,3)

        # photon frequencies ω (K,) and the tiled ωC used in your Hessian :contentReference[oaicite:16]{index=16}
        self.w = np.asarray(field.omega, dtype=np.float64)
        self.wC = np.tile(self.w, 2)  # (2K,)

        # dipole orientations u (N,3)
        self.u = np.asarray(phonon.u, dtype=np.float64)

    # ---------- helpers: build sin/cos transforms via ±nz ----------
    def _point_to_modes(self, strengths_point: np.ndarray):
        """
        strengths_point: complex array (N,)
        Returns sin_modes, cos_modes (both complex arrays length K)
        """
        # F(+nz): Σ_n c_n exp(i(nx x_n + ny y_n + nz z_n))
        Fp = finufft.nufft3d3(self.x, self.y, self.z, strengths_point,
                              self.nx, self.ny, self.nz,
                              isign=+1, eps=self.eps)
        # F(-nz)
        Fn = finufft.nufft3d3(self.x, self.y, self.z, strengths_point,
                              self.nx, self.ny, -self.nz,
                              isign=+1, eps=self.eps)

        sin_modes = (Fp - Fn) / (2.0j)   # corresponds to sin(kz z) * exp(i kappa·r)
        cos_modes = (Fp + Fn) / 2.0      # corresponds to cos(kz z) * exp(i kappa·r)
        return sin_modes, cos_modes

    def _modes_to_points(self, coeff_modes: np.ndarray):
        """
        coeff_modes: complex array (K,) living on (nx,ny,nz).
        Returns sin_points, cos_points (complex arrays length N)
        """
        # Swap roles: treat modes as "sources" at (nx,ny,±nz) and evaluate at target "freq" = (x,y,z).
        Fp = finufft.nufft3d3(self.nx, self.ny, self.nz, coeff_modes,
                              self.x, self.y, self.z,
                              isign=+1, eps=self.eps)
        Fn = finufft.nufft3d3(self.nx, self.ny, -self.nz, coeff_modes,
                              self.x, self.y, self.z,
                              isign=+1, eps=self.eps)

        sin_points = (Fp - Fn) / (2.0j)
        cos_points = (Fp + Fn) / 2.0
        return sin_points, cos_points

    # ---------- public API used by Hessian matvec ----------
    def forward(self, x_qphi: np.ndarray):
        """
        Compute:
          q_part = q_phi_block @ x_qphi
          p_part = p_phi_block @ x_qphi
        without building q_phi_block / p_phi_block.
        Returns (q_part, p_part) each of shape (N_photon=2K,)
        """
        x_qphi = np.asarray(x_qphi, dtype=np.float64)

        # point strengths for each Cartesian component: x_qphi * u_comp
        sx = (x_qphi * self.u[:, 0]).astype(np.complex128)
        sy = (x_qphi * self.u[:, 1]).astype(np.complex128)
        sz = (x_qphi * self.u[:, 2]).astype(np.complex128)

        sinx, cosx = self._point_to_modes(sx)
        siny, cosy = self._point_to_modes(sy)
        sinz, cosz = self._point_to_modes(sz)

        # TE: exp(i kappa·r) * sin(kz z) * eta  :contentReference[oaicite:17]{index=17}
        te = (self.eta[:, 0] * sinx +
              self.eta[:, 1] * siny +
              self.eta[:, 2] * sinz)

        # TM: cos(kz z)*z_vec_scaled - i sin(kz z)*kappa_scaled  :contentReference[oaicite:18]{index=18}
        tm_cos = (self.z_vec_scaled[:, 0] * cosx +
                  self.z_vec_scaled[:, 1] * cosy +
                  self.z_vec_scaled[:, 2] * cosz)
        tm_sin = (self.kappa_scaled[:, 0] * sinx +
                  self.kappa_scaled[:, 1] * siny +
                  self.kappa_scaled[:, 2] * sinz)

        tm = tm_cos - 1.0j * tm_sin

        fk_dot_u = np.concatenate([te, tm])  # (2K,)

        # match your construction: q_phi ~ Ω_R * ω * Im(fk·u), p_phi ~ Ω_R * Re(fk·u) :contentReference[oaicite:19]{index=19}
        q_part = self.Omega_R * self.wC * np.imag(fk_dot_u)
        p_part = self.Omega_R * np.real(fk_dot_u)
        return q_part, p_part

    def backward(self, y_qph: np.ndarray, y_pph: np.ndarray):
        """
        Compute phonon-side contribution:
          y = q_phi_block.T @ y_qph  +  p_phi_block.T @ y_pph
        without building the blocks.

        Uses identity (for real y_qph,y_pph):
          Re(f * (y_pph - i ω y_qph)) = Re(f)*y_pph + Im(f)*ω*y_qph
        """
        y_qph = np.asarray(y_qph, dtype=np.float64)
        y_pph = np.asarray(y_pph, dtype=np.float64)

        K = self.w.shape[0]
        yq_te, yq_tm = y_qph[:K], y_qph[K:]
        yp_te, yp_tm = y_pph[:K], y_pph[K:]

        # complex coefficients d_k = y_p - i ω y_q
        d_te = (yp_te - 1.0j * self.w * yq_te).astype(np.complex128)
        d_tm = (yp_tm - 1.0j * self.w * yq_tm).astype(np.complex128)

        # --- TE inverse: sum_k d_k * exp(i kappa·r)*sin(kz z) * (eta_k · u(r)) ---
        # Compute h_comp(r) = sum_k (d_k * eta_k_comp) * exp(i...)*sin(...)
        hx_sin, _ = self._modes_to_points(d_te * self.eta[:, 0])
        hy_sin, _ = self._modes_to_points(d_te * self.eta[:, 1])
        hz_sin, _ = self._modes_to_points(d_te * self.eta[:, 2])

        g_te = (self.u[:, 0] * hx_sin +
                self.u[:, 1] * hy_sin +
                self.u[:, 2] * hz_sin)

        # --- TM inverse: sum_k d_k * exp(i kappa·r) * [cos*z_vec_scaled - i sin*kappa_scaled]·u(r) ---
        # A (cos) parts:
        _, ax_cos = self._modes_to_points(d_tm * self.z_vec_scaled[:, 0])
        _, ay_cos = self._modes_to_points(d_tm * self.z_vec_scaled[:, 1])
        _, az_cos = self._modes_to_points(d_tm * self.z_vec_scaled[:, 2])

        # B (sin) parts:
        bx_sin, _ = self._modes_to_points(d_tm * self.kappa_scaled[:, 0])
        by_sin, _ = self._modes_to_points(d_tm * self.kappa_scaled[:, 1])
        bz_sin, _ = self._modes_to_points(d_tm * self.kappa_scaled[:, 2])

        g_tm = (self.u[:, 0] * (ax_cos - 1.0j * bx_sin) +
                self.u[:, 1] * (ay_cos - 1.0j * by_sin) +
                self.u[:, 2] * (az_cos - 1.0j * bz_sin))

        # final real phonon contribution:
        y_phi = self.Omega_R * np.real(g_te + g_tm)
        return y_phi

