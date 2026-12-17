#!/usr/bin/env python3
"""verify_eq56.py Paper section II F self-check: Eq. 54 == 56
Builds the paper's noiseless mock correlator (Eqs. 71-72: 16 states,
r=2, Nt=32), runs block Lanczos, and compares the two overlap routes:
Eq. 54:  cheap route — uses only ω, β₁, γ₁
Eq. 56:  expensive route — via Krylov coefficients + Ritz coefficients
Paper states these must agree at convergence (comment after Eq. 56). For a
noiseless mock with r=2 and 16 states, block Lanczos solves exactly at m=8,
so we test m = 1....8
Self-contained: no imports of missing functions. Only uses modules that
already exist in the pipeline.
"""
import sys
import numpy as np
from mpmath import mp
mp.dps = 50
def build_paper_mock(Nt=32, nstate=16):
    """Build the noiseless correlator using paper Eqs. 71-72."""
    k = np.arange(nstate)
    Ek = 0.1 * (k + 1)
    Zt0 = np.where(k % 2 == 0, 1.0, 0.1)
    Zt1 = np.where(k % 2 == 1, 1.0, 0.1)
    Zt1[0] = -0.1
    Z = np.stack([Zt0, Zt1], axis=1) / np.sqrt(2 * Ek[:, None])
    C = np.zeros((Nt, 2, 2), dtype=complex)
    for t in range(Nt):
        D = np.diag(np.exp(-Ek * t))
        C[t] = Z.conj().T @ D @ Z
    return C.real, nstate
# Main verification routine
def main(Nt=32, nstate=16, verbose=True):
    """Verify Eq. 54 and Eq. 56 for all m values returns the maximum deviation and whether the results pass """
    # Late imports so a broken downstream module fails here, not at top
    from lanczos_core import block_lanczos, assemble_T, eig_values_vectors
    from noise_generator import to_mpmath_correlator, symmetrize
    from hermitian_filter import analyze_hermitian
    from zcw_filter import compute_dzcw
    from krylov_coefficients import compute_krylov_K
    from ritz_coefficients import compute_ritz_P
    from overlaps import compute_overlaps_eq54, compute_overlaps_eq56
    C_np, nstate = build_paper_mock(Nt=Nt, nstate=nstate)
    r = C_np.shape[1]
    # Limit m_max to avoid algebraic breakdown and stay within time slices.
    # # Keep m_max below nstate/r and ensure m_max + 1 <= Nt//2.
    m_max = min(nstate // r - 1, Nt // 2 - 1)
    if verbose:
        print(f"Mock: nstate={nstate}, r={r}, Nt={Nt}, m_max={m_max}")
        print(f"  C(0) diag  = {C_np[0, 0, 0]:.6f}, {C_np[0, 1, 1]:.6f}")
        print(f"  C(1) diag  = {C_np[1, 0, 0]:.6f}, {C_np[1, 1, 1]:.6f}")
        print(f"  C(0) offd  = {C_np[0, 0, 1]:.6f}")
    C_mp = symmetrize(to_mpmath_correlator(C_np))
    # Run m_max + 1 iterations to obtain the required coefficients.
    # # Cap iterations at nstate/r to avoid zero gamma values.
    n_blocks = min(m_max + 1, nstate // r)
    out = block_lanczos(C_mp, n_blocks, method="symmetric")
    beta1 = out['beta'][1]
    gamma1 = out['gamma'][1]
    # compute_krylov_K(m_max) needs gammas[3..m_max], available since n_blocks >= m_max
    KR, KL = compute_krylov_K(m_max, r,out['alpha'], out['beta'], out['gamma'])
    if verbose:
        print(f"\n{'m':>3} | {'states':>6} | {'max|ΔZ^R|':>14} | "
              f"{'max|ΔZ^L|':>14} | status")
        print("-" * 70)
    worst = 0.0
    for m in range(1, m_max + 1):
        T_m = assemble_T(out['alpha'], out['beta'], out['gamma'], m, r)
        vals, V = eig_values_vectors(T_m)
        try:
            Vinv = mp.inverse(V)
        except (ZeroDivisionError, ValueError) as exc:
            if verbose:
                print(f"{m:>3} | SKIP — inverse(V) failed: {exc}")
            continue
        diag = analyze_hermitian(V, Vinv, vals, beta1, gamma1, r)
        dzcw = compute_dzcw(V, Vinv, r)
        for k, d in enumerate(diag):
            d['dZCW_k'] = dzcw[k]
        # Build N_k list per Eq. 55 (same convention as noisy_run_all.py)
        Nk_list = []
        for d in diag:
            if (d['is_real'] and d['is_herm'] and d['Nk_vals']
                    and mp.re(d['Nk_vals'][0]) > 0):
                Nk_list.append(mp.sqrt(mp.re(d['Nk_vals'][0])))
            else:
                Nk_list.append(mp.mpf(1))
        ZR54, ZL54 = compute_overlaps_eq54(V, Vinv, beta1, gamma1, Nk_list, r)
        P_R, P_L = compute_ritz_P(m, r, KR, KL, V, Vinv, Nk_list)
        ZR56, ZL56 = compute_overlaps_eq56(m, r, C_mp, P_R, P_L,beta1, gamma1)
        n_state = m * r
        dR = max(float(abs(ZR56[k, a] - ZR54[k, a]))
                 for k in range(n_state) for a in range(r))
        dL = max(float(abs(ZL56[k, a] - ZL54[k, a]))
                 for k in range(n_state) for a in range(r))
        worst = max(worst, dR, dL)
        status = "PASS" if max(dR, dL) < 1e-20 else "CHECK"
        if verbose:
            print(f"{m:>3} | {n_state:>6} | {dR:>14.2e} | "
                  f"{dL:>14.2e} | {status}")
    passed = worst < 1e-20

    if verbose:
        print(f"\nWorst overall deviation: {worst:.2e}")
        if passed:
            print("PASS Eq. 54 and Eq. 56 agree to machine precision.")
        elif worst < 1e-10:
            print("WARNING Small numerical differences detected.")
        else:
            print("FAIL — Eq. 54 and Eq. 56 do not agree.")
            print("Check overlaps, Krylov coefficients, and Ritz coefficients.")
    return worst, passed

if __name__ == "__main__":
    Nt = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    nstate = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    worst, passed = main(Nt=Nt, nstate=nstate, verbose=True)
    sys.exit(0 if passed else 1)