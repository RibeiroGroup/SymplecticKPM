# Comparison of the manuscript matrix-vector algorithm with the current code

Compared `Manuscript.pdf`, pp. 6–7, with Section 4 of
`HopfieldKpm_Audit.pdf`, pp. 9–10, and the current source. The last table row
is on audit p. 10. Its location ranges refer to manuscript section lines,
not Python lines or the numbered statements of Algorithm 3.

## What needs correction

1. **Eq. (28): missing transpose.** In manuscript notation,
   `I_qphi` and `I_qpi` are N_M by N_F. The bottom-left block must be
   `I_qpi^T`, just as the second-row first block is `I_qphi^T`.
   The code uses the opposite storage convention: B = I_q_phi and
   C = I_q_pi are N_F by N_M. Thus manuscript I_qphi = B^T and
   I_qpi = C^T. These are ordinary transposes of real Hessian blocks.

2. **Eq. (30): paired coordinates.** Replace the two independent sums by
   `F(k_y,k_z) = sum_n c_n exp(i(k_y y_n + k_z z_n))`.
   Each dipole supplies one pair (y_n,z_n). Independent sums over distinct
   y and z lists would introduce nonexistent cross-pairs unless a Cartesian
   product grid and its coefficient array were explicitly intended. Also,
   `c(R_x,R_y)` is inconsistent with the displayed y,z transform; use `c_n`
   or `c(y_n,z_n)`.

3. **Algorithm 3, lines 2–13 and 14–25: move transforms outside individual
   site and mode loops.** Explicit loops are perfectly suitable for readable
   pseudocode. But the first nest builds N_F coefficients independently for
   every dipole; the second builds N_M coefficients independently for every
   mode. Each nest entails O(N_M N_F) coefficient work even before the
   transforms. Merely vectorizing these nests does not change that cost.
   Instead, factor out the dipole orientation and use common x-position
   slices and longitudinal-mode blocks. Each transform evaluates all targets.

4. **Algorithm 3 needs the real Hessian coupling convention.** Define
   G_{kappa n} = g_n u_n dot f_kappa(R_n),
   B_{kappa n} = omega_kappa Im(G_{kappa n}), and
   C_{kappa n} = Re(G_{kappa n}). These match the code. Lines 7–8 and
   19–20 currently differ only by omega, so they do not specify the
   different quadratures. A different canonical quadrature convention is
   possible, but must be applied consistently to the Hamiltonian and algorithm.

5. **The current full dipole self-energy is not diagonal.** The code uses
   D = B^T W^{-1} B + C^T C, where W = diag(omega_kappa^2).
   Therefore K_M^q = K_{M,0}^q + D, and the assertion that all four
   diagonal blocks are diagonal is incorrect for the current calculation.
   Algorithm 3 line 26 must include D v_1. Only the bare molecular
   coordinate block is diagonal in this independent-oscillator model.

6. **Algorithm 3 line 1 has two small errors.** The final allocated product
   should be I_qpi^T v_1, not I_qpi^T v_2. Since the input vector is
   complex, intermediate/output vectors must be allowed to be complex.

## Correct block matrix and outer algorithm

Use the code's convention B,C in R^{N_F x N_M}, and let the vector be
v = (q,Q,p,P). For the independent molecular oscillators and free field:

```text
W = diag(omega_kappa^2)
D = B^T W^{-1} B + C^T C

    [ K_M,0^q + D   B^T     0      C^T ]
K = [ B             W       0      0   ]
    [ 0             0       K_M^p  0   ]
    [ C             0       0      I   ]
```

The manuscript may retain I_qphi,I_qpi by replacing B^T,C^T with those
symbols. No explicit B,C,D matrices need to be formed.

```text
Algorithm: matrix-free evaluation of K v
Require: v = q ⊕ Q ⊕ p ⊕ P, geometry, mode data, coupling g

1. b ← ApplyB(q)                  # b = B q, all photon targets
2. c ← ApplyC(q)                  # c = C q, all photon targets
3. Q_eff ← Q + W^{-1} b
4. P_eff ← P + c
5. w_q ← K_M,0^q q + ApplyBT(Q_eff) + ApplyCT(P_eff)
6. w_Q ← W Q + b
7. w_p ← K_M^p p
8. w_P ← P + c
9. return w_q ⊕ w_Q ⊕ w_p ⊕ w_P
```

Here W^{-1} is elementwise division by omega_kappa^2; the retained modes
must have nonzero frequency. If the bare blocks are diagonal, steps 5–8
use elementwise products. The generic operator code also supports bare
blocks through their matrix-free actions.

This ordering includes the full DSE with the same two outward coupling
applications and two return applications. Do not also include D in
K_M,0^q or it would be counted twice.

## Readable loops for the NUFFT helpers

The following factorization retains explicit loops without looping over
every site–mode pair. Use physical coordinates here; the code performs
the equivalent centered/scaled transforms with phase corrections.

Group sites into x-slices r, with sites n in each slice and x_n = x_r.
Write a mode as kappa = (h,j,lambda), where h labels k_x, j labels the
paired transverse wavevector (k_yj,k_zj), and lambda is TE or TM. Define

    f_{hjlambda,i}(R_n)
      = t_{rhjlambda,i} exp(i(k_yj y_n + k_zj z_n)),

where t contains the standing-wave sine/cosine, polarization components,
and the chosen mode normalization. It may be complex; in particular the
TM parallel component contains -i in the current convention.

Define the paired transforms

    NUFT_atoms(a)_j = sum_{n in slice r} a_n exp(i(k_yj y_n+k_zj z_n)),
    NUFT_modes(d)_n = sum_j d_j exp(i(k_yj y_n+k_zj z_n)).

Each call returns an array for ALL target j or ALL target n.

For real input z, the outward applications are:

```text
Allocate b,c as zero vectors on photon modes.
for each distinct x-slice r:
    for i in {x,y,z}:
        for each site n in slice r:
            a_i[n] ← g_n u_{n,i} z_n
        S_i[:] ← NUFT_atoms(a_i)       # all transverse target modes
    for each h,j,lambda:
        s ← sum_i t_{rhjlambda,i} S_i[j]
        b[h,j,lambda] += omega_{hjlambda} Im(s)
        c[h,j,lambda] += Re(s)
return b,c
```

The same S_i can be shared mathematically by B and C. The current code
calls separate phi and pi helpers, so this shared-transform optimization
is not a claim about its exact call count.

For real photon inputs u,v, the return applications are:

```text
Allocate output a on molecular coordinates.
for each distinct x-slice r:
    for i in {x,y,z}:
        for each transverse wavevector j:
            d_phi_i[j] ← sum_{h,lambda} omega_{hjlambda}
                           t_{rhjlambda,i} u[h,j,lambda]
            d_pi_i[j]  ← sum_{h,lambda}
                           t_{rhjlambda,i} v[h,j,lambda]
        F_phi_i[:] ← NUFT_modes(d_phi_i)   # all site targets in slice
        F_pi_i[:]  ← NUFT_modes(d_pi_i)
    for each site n in slice r:
        a[n] ← g_n sum_i u_{n,i} (Im(F_phi_i[n]) + Re(F_pi_i[n]))
return a
```

This returns B^T u + C^T v. Both transforms use the positive exponential:
the required operation is a transpose of real coupling blocks, not a
Hermitian adjoint of G.

For complex inputs, apply every real coupling operator separately to the
real and imaginary parts, then recombine: L(z_R+i z_I)=L(z_R)+i L(z_I).
Taking Im(G z) or Re(G z) directly for complex z does NOT implement Bz
or Cz. The implementation explicitly makes this separation.

The current Fabry–Perot helpers further specialize this factorization:

- Atom-to-mode: three component transforms per input vector per x-slice,
  batched together; standing-wave and polarization factors are applied
  after the transforms to obtain all k_x and TE/TM blocks.
- Mode-to-atom: longitudinal modes are contracted before the transform;
  five channels (TE y,z and TM x,y,z) per input vector are batched, then
  contracted with dipole orientations after the transforms.
- Multiple vectors are batched as extra transform channels. Each helper
  invocation can execute multiple transforms; four coupling applications
  does not mean four scalar NUFFT transforms for arbitrary complex input
  and multiple x-slices.

The simplified quasi-linear scaling assumes that the counts of distinct
x-slices and longitudinal mode blocks remain bounded. Arbitrary growth
of both counts adds work that should not be omitted from a complexity claim.

Suggested manuscript sentence:

> The loops over Cartesian components, distinct longitudinal positions,
> and longitudinal mode blocks specify the coefficient factorization.
> Each NUFFT evaluates the complete array of transverse targets, with
> independent component channels and probe vectors batched together;
> no transform is performed separately for each molecular site or photon mode.

## Source mapping and verification

- `src/core/hessian.py:362`: real coupling definitions.
- `src/core/hessian.py:745`: real/imaginary input separation.
- `src/core/hessian.py:775`: outward coupling helpers.
- `src/core/hessian.py:796`: return coupling helpers.
- `src/core/hessian.py:816`: full matrix-free action and DSE reuse.
- `src/core/hessian.py:1023`: explicit dense full-DSE reference.
- `src/core/field2D.py:576`: mode-to-atom paired transforms.
- `src/core/field2D.py:631`: atom-to-mode paired transforms.
- `src/core/field2D.py:1301`: five-channel mode-to-atom batching.
- `src/core/field2D.py:1392`: three-channel atom-to-mode batching.

Executed `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest
discover -s tests -p test_hessian_consistency.py -v`: all four tests pass.
Includes actual CPU NUFFT versus the explicit dense matrix for complex
inputs in both precisions, site-dependent coupling, full-DSE checks, and
agreement of vector/batched-vector actions. GPU execution was not tested.

The supplied manuscript has already incorporated part of the older audit:
Algorithm 1 uses iKJ and contracts against alpha[0], and its leading
reconstruction includes 2, pi, and the scale. The remaining visible
Algorithm 1 errors include M+1 coefficients despite specifying M moments,
and sqrt(1-omega/lambda) instead of sqrt(1-(omega/lambda)^2).
For M moments use m=0,...,M-1, recurrence updates producing indices
2,...,M-1, and Jackson coefficients g_0,...,g_{M-1}.
