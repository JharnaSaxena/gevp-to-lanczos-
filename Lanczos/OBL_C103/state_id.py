#!/usr/bin/env python3
"""State census and N_max calculations."""

import numpy as np
def census(results, m_max):
    ok = [r for r in results if not r.get("error")]
    out = {}
    for m in range(1, m_max + 1):
        R, H, S = [], [], []
        for r in ok:
            diag = r["diagnostics"].get(m, [])
            R.append(sum(d["is_real"] for d in diag))
            H.append(sum(d["is_real"] and d["is_herm"] for d in diag))
            S.append(len(r["survivors"].get(m, [])))
        out[m] = {
            "R": float(np.mean(R)) if R else np.nan,
            "H": float(np.mean(H)) if H else np.nan,
            "S": float(np.mean(S)) if S else np.nan
        }
    return out
def compute_N_max(outer_results, inner_results_list, m, threshold=0.95):
    """Calculate N_max using the minimum across outer draws"""
    if len(outer_results) != len(inner_results_list):
        raise ValueError("Outer and inner bootstrap counts do not match")
    per_outer = []
    for outer, inner in zip(outer_results, inner_results_list):
        if outer is None or outer.get("error") or not inner:
            per_outer.append(0)
            continue
        total = len(inner)
        top = max(
            (0 if r is None or r.get("error")
             else len(r.get("survivors", {}).get(m, [])))
            for r in inner
        )

        best = 0

        for n in range(1, top + 1):
            have = sum(
                1 for r in inner
                if r is not None
                and not r.get("error")
                and len(r.get("survivors", {}).get(m, [])) >= n
            )
            if have >= threshold * total:
                best = n
            else:
                break
        per_outer.append(best)
    return min(per_outer) if per_outer else 0
def coverage(outer_results, m, n):
    """Calculate the fraction of outer draws containing at least n states"""
    ok = [r for r in outer_results if not r.get("error")]
    if not ok:
        return 0.0
    return sum(
        len(r.get("survivors", {}).get(m, [])) >= n
        for r in ok
    ) / len(ok)