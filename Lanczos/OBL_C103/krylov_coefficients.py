#!/usr/bin/env python3
"""Compute Krylov coefficients using Eqs. 44-46."""

from mpmath import mp
def compute_krylov_K(m, r, alphas, betas, gammas):
    KR, KL = {}, {}
    # Initial coefficients
    KR[(0, 1)] = mp.eye(r)
    KL[(0, 1)] = mp.eye(r)
    if m == 1:
        return KR, KL
    # Second iteration
    g2_inv = mp.inverse(gammas[2])
    b2_inv = mp.inverse(betas[2])
    KR[(1, 2)] = g2_inv
    KL[(1, 2)] = b2_inv
    KR[(0, 2)] = -alphas[1] * g2_inv
    KL[(0, 2)] = -b2_inv * alphas[1]
    for j in range(2, m):
        gj1_inv = mp.inverse(gammas[j + 1])
        bj1_inv = mp.inverse(betas[j + 1])
        for t in range(j + 1):
            term_R = mp.zeros(r, r)
            term_L = mp.zeros(r, r)
            if (t - 1, j) in KR:
                term_R += KR[(t - 1, j)]
            if (t, j) in KR:
                term_R -= KR[(t, j)] * alphas[j]
            if (t, j - 1) in KR:
                term_R -= KR[(t, j - 1)] * betas[j]
            if (t - 1, j) in KL:
                term_L += KL[(t - 1, j)]
            if (t, j) in KL:
                term_L -= alphas[j] * KL[(t, j)]
            if (t, j - 1) in KL:
                term_L -= gammas[j] * KL[(t, j - 1)]
            KR[(t, j + 1)] = term_R * gj1_inv
            KL[(t, j + 1)] = bj1_inv * term_L
    return KR, KL