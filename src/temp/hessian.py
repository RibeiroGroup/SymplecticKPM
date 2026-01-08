class HessianMatFree:
    """
    Matrix-free Hessian matvec consistent with PhononPolaritonHessian.__call__ :contentReference[oaicite:20]{index=20}
    but avoids q_phi_block / p_phi_block storage.
    """

    def __init__(self, hess_like, coupling: NUFFTCoupling):
        """
        hess_like: your PhononPolaritonHessian object returned by get_hessian()
                  but you should *not* call hess_like() (that builds the full matrix).
        coupling: NUFFTCoupling instance
        """
        self.h = hess_like
        self.cpl = coupling

        self.Np = self.h.N_phonon
        self.Nc = self.h.N_photon
        self.n = self.Np + self.Nc
        self.dim = 2 * self.n

        # diagonal stored already :contentReference[oaicite:21]{index=21}
        d = np.asarray(self.h.diagonal, dtype=np.float64)
        self.d_qphi  = d[:self.Np]
        self.d_qph   = d[self.Np:self.Np+self.Nc]
        self.d_pphi  = d[self.n:self.n+self.Np]
        self.d_pph   = d[self.n+self.Np:]

        self.dse = self.h.dse_block  # (Np,Np)
        self.nn  = self.h.nn_block   # (Np,Np) or None :contentReference[oaicite:22]{index=22}

    def matvec(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        assert x.shape == (self.dim,)

        Np, Nc, n = self.Np, self.Nc, self.n

        x_qphi = x[:Np]
        x_qph  = x[Np:Np+Nc]
        x_pphi = x[n:n+Np]
        x_pph  = x[n+Np:]

        # phonon coordinate block
        y_qphi = self.d_qphi * x_qphi
        y_qphi = y_qphi + self.dse @ x_qphi
        if self.nn is not None:
            y_qphi = y_qphi + self.nn @ x_qphi

        # coupling transpose contributions: q_phi^T x_qph + p_phi^T x_pph
        y_qphi = y_qphi + self.cpl.backward(x_qph, x_pph)

        # photon coordinate block: diag + q_phi x_qphi
        q_from_phi, p_from_phi = self.cpl.forward(x_qphi)
        y_qph = self.d_qph * x_qph + q_from_phi

        # phonon momentum block is diagonal only in your assembly :contentReference[oaicite:23]{index=23}
        y_pphi = self.d_pphi * x_pphi

        # photon momentum block: diag + p_phi x_qphi
        y_pph = self.d_pph * x_pph + p_from_phi

        y = np.concatenate([y_qphi, y_qph, y_pphi, y_pph])
        return y

