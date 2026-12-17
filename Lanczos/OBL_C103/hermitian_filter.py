#!/usr/bin/env python3
"""Hermitian filtering using Eqs 107 and 108"""
from mpmath import mp
EPS_FLOAT = 1e-8
def analyze_hermitian(omega, omega_inv, lam, beta1, gamma1, r,eps_real=EPS_FLOAT, eps_imag=EPS_FLOAT,eps_indep=EPS_FLOAT):
    out = []
    for k in range(len(lam)):
        lam_k = lam[k]
        lam_abs = abs(lam_k)
        if lam_abs == 0 or float(abs(mp.im(lam_k)) / lam_abs) >= eps_real:
            out.append({
                "k": k, "lam": lam_k,
                "is_real": False, "is_herm": False, "Nk_vals": []
            })
            continue
        Nk_vals = []
        for a in range(r):
            num = sum(omega_inv[k, b] * gamma1[b, a] for b in range(r))
            den = sum(beta1[a, c] * omega[c, k] for c in range(r))
            Nk = num / mp.conj(den) if abs(den) >= mp.mpf("1e-40") else mp.mpf(0)
            Nk_vals.append(Nk)
        is_herm = True
        for Nk in Nk_vals:
            if abs(mp.im(Nk)) > eps_imag * max(abs(Nk), mp.mpf("1e-40")):
                is_herm = False
                break
            if mp.re(Nk) <= 0:
                is_herm = False
                break
        if is_herm and len(Nk_vals) > 1:
            ref = mp.re(Nk_vals[0])
            for Nk in Nk_vals[1:]:
                diff = abs(mp.re(Nk) - ref) / max(abs(ref), mp.mpf("1e-40"))
                if float(diff) > eps_indep:
                    is_herm = False
                    break
        out.append({
            "k": k,
            "lam": lam_k,
            "is_real": True,
            "is_herm": is_herm,
            "Nk_vals": Nk_vals
        })
    return out