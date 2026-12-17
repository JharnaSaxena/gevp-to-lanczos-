#!/usr/bin/env python3
"""noisy_run_all.py — Sec. V B-E filter chain on one bootstrap correlator."""
from mpmath import mp
import numpy as np
from lanczos_core import block_lanczos, assemble_T, eig_values_vectors
from noise_generator import to_mpmath_correlator, symmetrize
from hermitian_filter import analyze_hermitian
from zcw_filter import (compute_dzcw, find_m_H_strict, find_m_H_contiguous,compute_eps_ZCW)
from krylov_coefficients import compute_krylov_K
from ritz_coefficients import compute_ritz_P
from overlaps import compute_overlaps_eq54, compute_overlaps_eq56
from residual_bounds import lanczos_norms, bound_right

def _apply_cut_with_Z(diag_m, eps_ZCW):
    """Eq. (113) ZCW cut, then the reporting region 0 < lam < 1."""
    keep = []
    for d in diag_m:
        if not (d['is_real'] and d['is_herm']):
            continue
        if float(mp.re(d['dZCW_k'])) < eps_ZCW:
            continue
        lam = float(mp.re(d['lam']))
        if not (0.0 < lam < 1.0):
            continue
        keep.append({'lam': lam,
                     'ZR': [complex(mp.re(z), mp.im(z)) for z in d['ZR']],
                     'ZL': [complex(mp.re(z), mp.im(z)) for z in d['ZL']],
                     'dZCW': float(mp.re(d['dZCW_k'])),
                     'B': d.get('B_R')})
    keep.sort(key=lambda x: -x['lam'])
    return keep


def filter_one_bootstrap(C_boot_np, m_max=20, F_ZCW=10, overlap_route="eq54",
                         bounds=True):
    r = C_boot_np.shape[1]
    Nt = C_boot_np.shape[0]
    m_max = min(m_max, Nt // 2 - 1)     # Sec. IV: B_k^(m) needs Nt >= 2(m+1)
    err = dict(error=None, m_H=0, m_H_strict=0, m_H_contig=0, eps_ZCW=1e-2,
               survivors={}, diagnostics={}, overlap_route=overlap_route)
    if m_max < 1:
        return {**err, "error": f"need Nt >= 4; got Nt={Nt}"}
    try:
        C_mp = symmetrize(to_mpmath_correlator(C_boot_np))
        out = block_lanczos(C_mp, m_max + 1, method="symmetric")   # +1 for Eq. (90)

        beta1, gamma1 = out['beta'][1], out['gamma'][1]

        need_krylov = (overlap_route == "eq56") or bounds
        KR, KL = (compute_krylov_K(m_max + 1, r, out['alpha'],
                                   out['beta'], out['gamma'])
                  if need_krylov else (None, None))
        NR = lanczos_norms(C_mp, KR, gamma1, m_max + 1, r) if bounds else None

        per_m_diag = {}
        for m in range(1, m_max + 1):
            T_m = assemble_T(out['alpha'], out['beta'], out['gamma'], m, r)
            vals, V = eig_values_vectors(T_m)
            n = V.rows
            V_np = np.array([[complex(V[i, j]) for j in range(n)]
                             for i in range(n)], dtype=complex)
            try:
              Vinv_np = np.linalg.inv(V_np)
            except np.linalg.LinAlgError:
              cond = np.linalg.cond(V_np)
              raise RuntimeError(f"Singular eigenvector matrix at m={m}, cond={cond:.2e}. Likely state misidentification; check filtering.")
            Vinv = mp.matrix(n, n)
            for i in range(n):
                for j in range(n):
                    z = Vinv_np[i, j]
                    Vinv[i, j] = mp.mpf(z.real) if abs(z.imag) < 1e-12 else mp.mpc(z)

            diag = analyze_hermitian(V, Vinv, vals, beta1, gamma1, r)   # (107),(108)
            for d, dz in zip(diag, compute_dzcw(V, Vinv, r)):           # (119)
                d['dZCW_k'] = dz

            Nk_list = [mp.sqrt(mp.re(d['Nk_vals'][0]))                   # Eq. (55)
                       if (d['is_real'] and d['is_herm'] and d['Nk_vals']
                           and mp.re(d['Nk_vals'][0]) > 0) else mp.mpf(1)
                       for d in diag]

            if overlap_route == "eq54":
                ZR, ZL = compute_overlaps_eq54(V, Vinv, beta1, gamma1, Nk_list, r)
            else:
                P_R, P_L = compute_ritz_P(m, r, KR, KL, V, Vinv, Nk_list)
                ZR, ZL = compute_overlaps_eq56(m, r, C_mp, P_R, P_L, beta1, gamma1)

            Bs = bound_right(V, out['gamma'], NR, m, r) if bounds else [None] * len(diag)
            for k, d in enumerate(diag):
                d['ZR'] = [ZR[k, a] for a in range(r)]
                d['ZL'] = [ZL[k, a] for a in range(r)]
                d['raw_lam'] = float(mp.re(d['lam']))
                d['raw_dZCW'] = float(mp.re(d['dZCW_k']))
                d['B_R'] = Bs[k]
            per_m_diag[m] = diag

        m_H_strict = find_m_H_strict(per_m_diag, m_max)
        m_H_contig = find_m_H_contiguous(per_m_diag, m_max)
        eps_ZCW = compute_eps_ZCW(per_m_diag, m_H_strict, F_ZCW)            # (117)
        survivors = {m: _apply_cut_with_Z(per_m_diag.get(m, []), eps_ZCW)
                     for m in range(1, m_max + 1)}
        return dict(m_H=m_H_strict, m_H_strict=m_H_strict,
                    m_H_contig=m_H_contig, eps_ZCW=eps_ZCW,
                    survivors=survivors, diagnostics=per_m_diag,
                    error=None, overlap_route=overlap_route)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return {**err, "error": str(exc)}
