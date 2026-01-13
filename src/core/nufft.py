import numpy as np

import finufft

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

