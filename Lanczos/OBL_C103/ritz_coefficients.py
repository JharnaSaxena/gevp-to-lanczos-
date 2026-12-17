#!/usr/bin/env python3
"""ritz_coefficients.py — Sec II.E, Eq 48: P^R/L_kta.
P^R(m)_kta ≡ N_k Σ_{i} Σ_b K^R_taib ω(m)_ibk
P^L(m)_kta ≡ (1/N_k) Σ_i Σ_b (ω⁻¹)(m)_kib K^L_ibta
Requires KR, KL from krylov_coefficients (Step 3) and ω, ω⁻¹ from eigendecomposition (Step 2).
"""
from mpmath import mp
def compute_ritz_P(m, r, KR, KL, omega, omega_inv, Nk_list):
    """Compute P^R_kta, P^L_kta for all k, t, a.
    Args:
        m        : Lanczos iteration
        r        : block size
        KR, KL   : Krylov coefficients from compute_krylov_K
        omega    : eigenvectors V of T^(m) (m*r × m*r)
        omega_inv: V⁻¹
        Nk_list  : Nk_list[k] = N_k = sqrt(re(|N_k|²)) as positive real
    Returns:
        P_R, P_L : dicts keyed by (k, t) with mp.matrix(1, r) values.
                   P_R[(k,t)][0, a] = P^R(m)_kta
    """
    num_states = m * r
    P_R, P_L = {}, {}
    for k in range(num_states):
        Nk = Nk_list[k]
        inv_Nk = mp.mpf(1) / Nk if Nk != 0 else mp.mpf(0)
        for t in range(m):
            P_R[(k, t)] = mp.matrix(1, r)
            P_L[(k, t)] = mp.matrix(1, r)
            for a in range(r):
                sum_R = mp.mpf(0)
                sum_L = mp.mpf(0)
                for i in range(t + 1, m + 1):
                    if (t, i) in KR:
                        for b in range(r):
                            sum_R += KR[(t, i)][a, b] * omega[(i - 1) * r + b, k]
                    if (t, i) in KL:
                        for b in range(r):
                            sum_L += omega_inv[k, (i - 1) * r + b] * KL[(t, i)][b, a]
                P_R[(k, t)][0, a] = Nk * sum_R
                P_L[(k, t)][0, a] = inv_Nk * sum_L
    return P_R, P_L