#!/usr/bin/env python3
"""bootstrap_stats.py — Sec. V E, Eqs. (124)-(126): nested-bootstrap estimators."""
import numpy as np

def _survivor(res, m, n):
    if res.get("error"):
        return None
    s = res["survivors"].get(m, [])
    return s[n] if n < len(s) else None

def bootstrap_variance(samples):
    """Eq. (124): sample variance (ddof=1) of an ensemble."""
    arr = np.asarray(samples, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return float("nan")
    return float(np.var(arr, ddof=1))

def energy_estimator(outer, inner_res, m, n):
    """Eqs. (125)-(126)."""
    #1. For each outer draw, compute the inner median lambda
    inner_medians = []
    for b in range(len(outer)):
        inner_lams = []
        for res_b2 in inner_res[b]:
            s_in = _survivor(res_b2, m, n)
            if s_in is not None and 0.0 < s_in["lam"] < 1.0:
                inner_lams.append(s_in["lam"])
        if inner_lams:
            inner_medians.append(float(np.median(inner_lams)))
    if not inner_medians:
        return float("nan"), float("nan"), []
    #2. Take the median of those lambdas, and apply -ln (Eq. 125)
    E_est = -np.log(np.median(inner_medians))
    dE_est = float(np.sqrt(bootstrap_variance(inner_medians)))
    return E_est, dE_est, inner_medians

def E_n_with_error(outer, inner_res, m, n):
    E_est, dE_est, _ = energy_estimator(outer, inner_res, m, n)
    return E_est, dE_est

def _collect_z_vectors(results, m, n, side):
    key = "ZR" if side == "R" else "ZL"
    vecs = []
    for r in results:
        s = _survivor(r, m, n)
        if s is None or key not in s:
            continue
        z = np.real(np.asarray(s[key], dtype=complex))
        if np.all(np.isfinite(z)):
            vecs.append(z)
    return vecs

def Z_n_with_error(outer, inner_res, m, n, a=0, side="R"):
    """Nested bootstrap median & error for overlap factor Z_{n,a}^(m) with shared ref alignment"""
    outer_vecs = _collect_z_vectors(outer, m, n, side)
    if not outer_vecs or a >= len(outer_vecs[0]):
        return float("nan"), float("nan")
    # Fixed reference direction across all outer & inner draws
    v0 = outer_vecs[0]
    ref = v0 if v0[int(np.argmax(np.abs(v0)))] >= 0 else -v0
    outer_Z = []
    for b, res_b in enumerate(outer):
        s_out = _survivor(res_b, m, n)
        if s_out is None:
            continue
        in_vecs = _collect_z_vectors(inner_res[b], m, n, side)
        if not in_vecs:
            continue
        aligned_in = [(z if np.dot(z, ref) >= 0 else -z)[a] for z in in_vecs]
        outer_Z.append(float(np.median(aligned_in)))
    if not outer_Z:
        return float("nan"), float("nan")
    Z_est = float(np.median(outer_Z))
    dZ_est = float(np.sqrt(bootstrap_variance(outer_Z)))
    return Z_est, dZ_est