#!/usr/bin/env python3
"""residual_bounds.py section IV eqs (90-95) Lanczos norms and residual bounds"""
import math
from mpmath import mp
def lanczos_norms(C_mp, KR, gamma1, m_max, r):
    """Eq. (47): <v^R_{i,a} | v^R_{j,b}>."""
    g1_inv = mp.inverse(gamma1)
    NR = {}
    for i in range(1, m_max + 1):
        for j in range(1, m_max + 1):
            M = mp.zeros(r, r)
            for t1 in range(i):
                if (t1, i) not in KR:
                    continue
                for t2 in range(j):
                    if (t2, j) not in KR:
                        continue
                    M += KR[(t1, i)].H * g1_inv.H * C_mp[t1 + t2] * g1_inv * KR[(t2, j)]
            NR[(i, j)] = M
    return NR
def bound_right(V, gammas, NR, m, r):
    """eq (93-95): B_k^(m) for each Ritz state k = 0....mr-1."""
    if m + 1 >= len(gammas) or gammas[m + 1] is None or (m + 1, m + 1) not in NR:
        return [None] * (m * r)
    gm1 = gammas[m + 1]
    out = []
    for k in range(m * r):
        denom = sum(
            mp.conj(V[i * r + a, k]) * NR[(i + 1, j + 1)][a, b] * V[j * r + b, k]
            for i in range(m) for j in range(m)
            for a in range(r) for b in range(r)
        )
        if abs(denom) < mp.mpf("1e-80"):
            out.append(float("inf"))
            continue
        w = [V[(m - 1) * r + a, k] for a in range(r)]  # Eq. (93): bottom block
        Vk = mp.matrix(r, r)  # Eq. (95)
        for a in range(r):
            for b in range(r):
                Vk[a, b] = NR[(m + 1, m + 1)][a, b] / denom
        M = gm1.H * Vk * gm1  # Eq. (94)
        B = mp.re(sum(mp.conj(w[a]) * M[a, b] * w[b]
                      for a in range(r) for b in range(r)))
        out.append(float(abs(B)))
    return out
def energy_window(lam, B):
    """Eqs. (92)-(93)"""
    import numpy as np
    if not np.isfinite(lam) or not np.isfinite(B) or lam <= 0 or B < 0:
        return np.nan, np.nan
    s = np.sqrt(B)
    # Restore the physical clamp: lambda must be <= 1
    lambda_max = min(lam + s, 1.0) 
    lambda_min = lam - s
    E_lo = -np.log(lambda_max)
    E_hi = -np.log(lambda_min) if lambda_min > 0 else np.nan
    return float(E_lo), float(E_hi)