#!/usr/bin/env python3
"""zcw_filter.py section V C, Eqs. (113), (116), (117), (119)"""
from mpmath import mp

def compute_dzcw(omega, omega_inv, r):
    """Eq. (119): Delta^ZCW_k = sum_a omega_{1ak} (omega^-1)_{k1a}"""
    out = []
    for k in range(omega.rows):
        s = mp.mpf(0)
        for a in range(r):
            s += mp.re(omega[a, k] * omega_inv[k, a])
        out.append(s)
    return out

def _all_physical(diag):
    """Eq. (116) bracket: every k real, Hermitian, and 0 < lam < 1"""
    return bool(diag) and all(d['is_real'] and d['is_herm'] and 0 < float(mp.re(d['lam'])) < 1 for d in diag)

def find_m_H_strict(per_m_diag, m_max):
    """Eq. (116), max over all m"""
    m_H = 0
    for m in range(1, m_max + 1):
        if _all_physical(per_m_diag.get(m, [])):
            m_H = m
    return m_H

def find_m_H_contiguous(per_m_diag, m_max):
    """Eq. (116) restricted to the initial clean run."""
    m_H, broke = 0, False
    for m in range(1, m_max + 1):
        ok = _all_physical(per_m_diag.get(m, []))
        if ok and not broke:
            m_H = m
        elif not ok:
            broke = True
    return m_H

import numpy as np
def compute_eps_ZCW(per_m_diag, m_H, F_ZCW=10):
    """Eq. (117) with the m_H <= 1 fallback of Sec. V C 3."""
    if m_H <= 1:
        return 1e-2
    d = [float(mp.re(x['dZCW_k'])) for x in per_m_diag.get(m_H, [])
         if x['is_real'] and x['is_herm']]
    # Paper-faithful strict minimum
    return 1e-2 if not d else max(min(d) / F_ZCW, 1e-15)

def apply_cut(diag_at_m, eps_ZCW):
    """Eq. (113) cut plus the reporting region 0 < Re(lam) < 1 the region test is not part of ZCW it is where E = -ln(lam) is defined"""
    phys = []
    for d in diag_at_m:
        if not (d['is_real'] and d['is_herm']):
            continue
        if float(mp.re(d['dZCW_k'])) < eps_ZCW:
            continue
        lam = float(mp.re(d['lam']))
        if 0.0 < lam < 1.0:
            phys.append(lam)
    phys.sort(reverse=True)
    return phys
