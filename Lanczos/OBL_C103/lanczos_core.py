#!/usr/bin/env python3
"""lanczos_core.py — Sec. II. Eqs. (8), (15-32)."""
from mpmath import mp
mp.dps = 40

def eig_values_vectors(A):
    """Double-precision eigensolve, promoted back to mpmath and then.
    Sec. III: recursions need high precision; T^(m) eigensolves do not, except for thermal modes (Sec. V F), which are out of scope."""
    import numpy as np
    n = A.rows
    A_np = np.array([[complex(A[i, j]) for j in range(n)] for i in range(n)])
    try:
        w, V = np.linalg.eig(A_np)
    except np.linalg.LinAlgError:
        E, ER = mp.eig(A)
        vals = [E[k, 0] for k in range(E.rows)] if hasattr(E, "rows") else list(E)
        return vals, (ER if hasattr(ER, "rows") else mp.matrix(ER))
    vals = [mp.mpf(x.real) if abs(x.imag) < 1e-12 else mp.mpc(x) for x in w]
    V_mp = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            z = V[i, j]
            V_mp[i, j] = mp.mpf(z.real) if abs(z.imag) < 1e-12 else mp.mpc(z)
    return vals, V_mp


def factor_delta(Delta, method="symmetric"):
    """
    Eqs (8-11): Delta = beta @ gamma.
    Uses general invertible factorization (Sec. II A: Delta need not be symmetric in the oblique recursion)"""
    r = Delta.rows
    tol = mp.mpf("1e-40")
    if Delta.cols != r:
        raise ValueError("Delta must be square")
    if r == 1:
        d = mp.re(Delta[0, 0])
        if abs(d) <= tol:
            raise ValueError("Lanczos breakdown: scalar Delta is singular")
        s = mp.sqrt(abs(d))
        if d < 0:
            return mp.matrix([[s]]), mp.matrix([[-s]])
        return mp.matrix([[s]]), mp.matrix([[s]])
    scale = max(
        abs(Delta[i, j])
        for i in range(r)
        for j in range(r)
    )
    if scale == 0:
        raise ValueError("Lanczos breakdown: block Delta is zero")
    try:
        mp.inverse(Delta)
    except Exception as exc:
        raise ValueError("Lanczos breakdown: block Delta is singular") from exc
    s = mp.sqrt(scale)
    beta = s * mp.eye(r)
    gamma = Delta / s
    reconstructed = beta * gamma
    error = max(
        abs(reconstructed[i, j] - Delta[i, j])
        for i in range(r)
        for j in range(r)
    )
    if error > mp.mpf("1e-30") * scale:
        raise ArithmeticError(f"Delta factorization failed: error={error}")
    return beta, gamma


def block_lanczos(C, m, method="symmetric"):
    """Eqs. (12-32). Needs Nt >= 2m"""
    Nt, r = len(C), C[0].rows
    if Nt < 2 * m:
        raise ValueError(f"need Nt >= 2m; got Nt={Nt}, m={m}")
    a = [None] * (m + 1); b = [None] * (m + 1); g = [None] * (m + 1)
    A = [None] * (m + 1); G = [None] * (m + 1); B = [None] * (m + 1)
    b1, g1 = factor_delta(C[0], method=method)                         # Eq. (15)
    b[1], g[1] = b1, g1
    ib1, ig1 = mp.inverse(b1), mp.inverse(g1)
    A1 = [ib1 * C[t] * ig1 for t in range(Nt)]                         # Eq. (20)
    A[1] = A1
    a[1] = A1[1]                                                       # Eq. (16)
    if m == 1:
        return dict(alpha=a, beta=b, gamma=g, A=A, G=G, B=B)

    a1 = a[1]
    b2, g2 = factor_delta(A1[2] - a1 * a1, method=method)              # Eq. (21)
    b[2], g[2] = b2, g2
    ib2, ig2 = mp.inverse(b2), mp.inverse(g2)
    G[2] = [ib2 * (A1[t + 1] - a1 * A1[t]) for t in range(Nt - 1)]     # Eq. (23)
    B[2] = [(A1[t + 1] - A1[t] * a1) * ig2 for t in range(Nt - 1)]
    A2 = [ib2 * (A1[t + 2] + a1 * A1[t] * a1
                 - (a1 * A1[t + 1] + A1[t + 1] * a1)) * ig2
          for t in range(Nt - 2)]                                      # Eq. (24)
    A[2] = A2
    a[2] = A2[1]

    for j in range(2, m):
        Aj, Gj, Bj, Ajm1 = A[j], G[j], B[j], A[j - 1]
        aj, bj, gj = a[j], b[j], g[j]
        bn, gn = factor_delta(Aj[2] - aj * aj - gj * bj, method=method)  # Eq. (25)
        b[j + 1], g[j + 1] = bn, gn
        ibn, ign = mp.inverse(bn), mp.inverse(gn)
        G[j + 1] = [ibn * (Aj[t + 1] - aj * Aj[t] - gj * Bj[t])
                    for t in range(len(Aj) - 1)]
        B[j + 1] = [(Aj[t + 1] - Aj[t] * aj - Gj[t] * bj) * ign
                    for t in range(len(Aj) - 1)]
        LA = min(len(Aj) - 2, len(Ajm1), len(Bj) - 1, len(Gj) - 1)
        A[j + 1] = []
        for t in range(LA):
            term = (Aj[t + 2] - (aj * Aj[t + 1] + Aj[t + 1] * aj)
                    + aj * Aj[t] * aj + gj * Ajm1[t] * bj
                    - (gj * Bj[t + 1] + Gj[t + 1] * bj)
                    + gj * Bj[t] * aj + aj * Gj[t] * bj)
            A[j + 1].append(ibn * term * ign)
        a[j + 1] = A[j + 1][1]
    return dict(alpha=a, beta=b, gamma=g, A=A, G=G, B=B)


def assemble_T(a, b, g, m, r):
    """Eq (32) block-tridiagonal T^(m)"""
    T = mp.matrix(m * r, m * r)
    for i in range(m):
        for u in range(r):
            for v in range(r):
                T[i * r + u, i * r + v] = a[i + 1][u, v]
    for i in range(m - 1):
        for u in range(r):
            for v in range(r):
                T[i * r + u, (i + 1) * r + v] = b[i + 2][u, v]
                T[(i + 1) * r + u, i * r + v] = g[i + 2][u, v]
    return T