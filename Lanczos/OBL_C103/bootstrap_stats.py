#!/usr/bin/env python3
"""bootstrap_stats.py : section V E, eqs (124)-(126) nested-bootstrap estimators"""
import numpy as np
def _survivor(res, m, n):
    """Handle both int keys (in-memory) and str keys (JSON-loaded)."""
    if res.get("error"):
        return None
    surv = res.get("survivors", {})
    s = surv.get(m)
    if s is None:
        s = surv.get(str(m))
    if s is None:
        return None
    return s[n] if n < len(s) else None
def bootstrap_variance(samples):
    """eq (124): population variance (1/N_boot) not ddof=1"""
    arr = np.asarray(samples, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return float("nan")
    return float(np.mean(arr ** 2) - np.mean(arr) ** 2)
def energy_estimator(outer, inner_res, m, n):
    """eqs (125-126)"""
    lam_medians = []   # lambda^(b,m) = median over inner draws b'
    E_samples = []     # E^(b,m) = -ln lambda^(b,m); these are X^(b) of eq (126)
    for b in range(len(outer)):
        inner_lams = []
        for res_b2 in inner_res[b]:
            s_in = _survivor(res_b2, m, n)
            if s_in is not None and 0.0 < s_in["lam"] < 1.0:
                inner_lams.append(s_in["lam"])
        if inner_lams:
            lam_med = float(np.median(inner_lams))
            lam_medians.append(lam_med)
            E_samples.append(-np.log(lam_med))
    if not lam_medians:
        return float("nan"), float("nan"), []
    # Eq 125: E = -ln(median_b lambda^(b,m))
    E_est = -np.log(np.median(lam_medians))
    # Eq 124: delta^2 X = <X^2> - <X>^2 with X = E^(b,m)
    E_arr = np.asarray(E_samples, dtype=float)
    E_arr = E_arr[np.isfinite(E_arr)]
    if E_arr.size < 2:
        return E_est, float("nan"), lam_medians
    dE_est = float(np.sqrt(np.mean(E_arr ** 2) - np.mean(E_arr) ** 2))
    return E_est, dE_est, lam_medians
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
    """Nested bootstrap median & error for overlap factor Z_{n,a}^(m)"""
    outer_vecs = _collect_z_vectors(outer, m, n, side)
    if not outer_vecs or a >= len(outer_vecs[0]):
        return float("nan"), float("nan")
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
