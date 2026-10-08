# Signed GPR diagnostics for the corrected RunPod result

Inspected `datadump_runpod/wco6-ipr-lanczos-fft-M7000-R8-ab9866209299777e5a8ef4bc8bc209e33fc6bb2baa73ababca801a9f3949c8e4.pkl`.

Configuration: cavity_freq_cutoff=5000 cm^-1, N_yz=335, moments=7000,
8 probes per independent set, seed=20, double precision, NUFFT tolerance=0.001,
5000 frequency grid points. Each molecular species contains 51423 molecules;
the photon channel contains 154269 wavevector groups. Analysis uses raw saved
arrays, without absolute values, interpolation, or clipping. Density values
below use the notebook's conversion to inverse-wavenumber units.

| Channel | Negative rho2 bins | Minimum rho2 | Peak rho2 | abs(minimum)/peak |
|---|---:|---:|---:|---:|
| All matter | 1213 | -4.8053371e-5 | 11072.6125 | 4.33984e-9 |
| WCO6 | 1297 | -6.0140469e-5 | 11072.6100 | 5.43146e-9 |
| W13CO6 | 1237 | -8.6217693e-5 | 10940.1362 | 7.88086e-9 |
| Photon | 0 | 7.3828673e-20 | 119.9674 | Not applicable |

All negative molecular rho2 bins have rho_sum below the notebook's current
matter threshold, 51423 * 1e-4 = 5.1423. The largest rho_sum at a negative
rho2 bin is 3.16751 for all matter, 1.89933 for WCO6, and 2.42324 for W13CO6.
Those values are respectively 0.01327%, 0.00796%, and 0.01022% of their
channel LDOS peaks. Thus none of the negative rho2 values survives the
current density filters; removing abs does not change retained grid-point
GPR values in this run. This comparison reproduces current helper thresholds,
not a recommendation for its all-matter/photon threshold conventions.

Positive denominator tails still produce bound violations. With the current
matter and photon thresholds (photon rho_sum > 154269 * 2e-4):

| Channel | Retained bins | Negative rho2 retained | GPR above group count | Maximum retained GPR |
|---|---:|---:|---:|---:|
| All matter | 103 | 0 | 13 | 203864.48 (group count 102846) |
| WCO6 | 75 | 0 | 8 | 62943.86 (group count 51423) |
| W13CO6 | 27 | 0 | 0 | 51406.55 (group count 51423) |

The largest all-matter ratio occurs at 2080.4541 cm^-1: rho_sum=7.45176,
rho2=0.000272380, GPR=1.98223 times the group count. Its rho_sum is only
0.03123% of its peak. The largest WCO6 ratio occurs at 2054.3123 cm^-1:
rho_sum=8.72522, rho2=0.00120948, GPR=1.22404 times the group count;
rho_sum is 0.03658% of its peak. These are weak-signal tails.

For exact real grouped densities, Cauchy-Schwarz requires
sum_g rho_g^2 >= (sum_g rho_g)^2 / N_groups, independently of their signs.
The separately estimated numerator and denominator need not obey that
inequality at finite sampling. These violations therefore diagnose
inconsistency of the finite estimates (or numerical errors), not super-extensive
participation. This one realization cannot separate probe noise, NUFFT error,
and reconstruction error or supply confidence intervals.

Recommendation: preserve signs; mask nonpositive denominators and weak
spectral support with NaN. Small negatives outside retained support need not
invalidate the resolved spectra. Do not take abs, floor the denominator, or
clip ratios to the group count. Flag bound violations and establish sampling
convergence if those tails are needed. Global peak-relative smallness alone
does not establish that a denominator is resolved locally.

Source files were read only. The result was loaded through the catalog with
a process-local NumPy pickle-module compatibility alias, since it was written
with a newer NumPy namespace than the local installation.
