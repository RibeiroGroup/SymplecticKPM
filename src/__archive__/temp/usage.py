# after you have:
#   phonon = PHON.Phonon(...)
#   field.calculate_kvector(kvector_int, update=True)
#   hessian = phonon.get_hessian(...)

# 1) Build NUFFT coupling
coupling = NUFFTCoupling(
    phonon=phonon,
    field=field,
    k_int=kvector,            # the integer k-vector list you passed into calculate_kvector
    Omega_R_scalar=CONST.convert_wavenumber(wM * args.g) * np.sqrt(red_mass) / np.sqrt(N_phonon),
    eps=1e-9
)

# 2) Build matrix-free Hessian operator
Hmf = HessianMatFree(hessian, coupling)

# 3) Pi diagonal (same as your Pi construction, but 1D is enough)
Pi_diag = np.hstack([
    np.zeros(hessian.N_phonon),
    np.ones(hessian.N_photon),
    np.zeros(hessian.N_phonon),
    np.ones(hessian.N_photon),
])

# 4) Run matrix-free KPM
res = kpm_matfree(
    Kop_matvec=Hmf.matvec,
    dim=Hmf.dim,
    Pi_diag=Pi_diag,
    M=args.M,
    nvecs=args.nvecs,
    seed=args.seed,
    pad=1.01,
    grid_size=4000
)

