#!/usr/bin/env python3
"""Calculate overlaps using Eqs 54 and 56"""
from mpmath import mp

def compute_overlaps_eq54(omega, omega_inv, beta1, gamma1, Nk_list, r):
    """Calculate right and left overlaps using Eq 54"""
    num_states = omega.rows
    ZR = mp.matrix(num_states, r)
    ZL = mp.matrix(num_states, r)

    for k in range(num_states):
        Nk = Nk_list[k]
        inv_Nk = 1 / Nk if Nk != 0 else mp.mpf(0)

        for a in range(r):
            ZR[k, a] = mp.conj(
                Nk * sum(beta1[a, b] * omega[b, k] for b in range(r))
            )
            ZL[k, a] = inv_Nk * sum(
                omega_inv[k, b] * gamma1[b, a] for b in range(r)
            )

    return ZR, ZL

def compute_overlaps_eq56(m, r, C_list, P_R, P_L, beta1, gamma1):
    """Calculate right and left overlaps using Eq. 56"""
    num_states = m * r
    ZR = mp.matrix(num_states, r)
    ZL = mp.matrix(num_states, r)
    beta1_inv = mp.inverse(beta1)
    gamma1_inv = mp.inverse(gamma1)
    for k in range(num_states):
        for a in range(r):
            sum_R = mp.mpf(0)
            sum_L = mp.mpf(0)
            for t in range(m):
                for b in range(r):
                    for c in range(r):
                        sum_R += (
                            C_list[t][a, c]
                            * gamma1_inv[c, b]
                            * P_R[(k, t)][0, b]
                        )
                        sum_L += (
                            P_L[(k, t)][0, b]
                            * beta1_inv[b, c]
                            * C_list[t][c, a]
                        )
            ZR[k, a] = mp.conj(sum_R)
            ZL[k, a] = sum_L
    return ZR, ZL