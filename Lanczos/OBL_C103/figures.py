#!/usr/bin/env python3
"""figures.py â€” Figs. 16-24 from the state_*.json files written by run_one.py.

Usage
-----
    python figures.py                                    # every figure the data supports
    python figures.py --figs 16 17 18 19 22              # subset
    python figures.py --pair block_nplqcd_24x48,scalar_block_nplqcd_24x48_a0,scalar_block_nplqcd_24x48_a1
    python figures.py --values values.txt                # also dump a text table

Missing data never raises: each figure prints a one-line reason and returns.
"""
from __future__ import annotations

import argparse, json, pathlib, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = ["#1f77b4", "#d99b26", "#2ca02c", "#d62728", "#9467bd",
       "#8c564b", "#e377c2", "#bcbd22"]
MARK = ["s", "o", "D", "^", "v", "<", ">", "p"]
NSTATE = 5
MIN_COV = 0.90          # Figs. 17/21/22 truncation: >=90% of outer draws hold state n
MMIN_DEFAULT = 6        # Fig. 16: m >= 6

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 9,
    "axes.linewidth": 0.8, "lines.linewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})

REFERENCE = {
    "arxiv:2406.20009 E_0": 0.429,   # 48x96 nucleon, ref [1] of this paper, scale 0.020
}

def _user_argv():
    """sys.argv[1:] minus Colab/Jupyter kernel launcher flags."""
    FLAGS = {"-f", "--ip", "--stdin", "--control", "--hb", "--Session.key",
             "--user", "--keyfile", "--shell", "--iopub", "--HistoryManager",
             "--protocol", "--kernel", "--parent"}
    out, skip = [], False
    for a in sys.argv[1:]:
        if skip:
            skip = False
            continue
        if a in FLAGS:
            skip = True
            continue
        if any(a.startswith(f + "=") for f in FLAGS):
            continue
        out.append(a)
    return out

def _pool(v, L):
    v = np.asarray(v, float).ravel()
    out = np.full(L, np.nan)
    out[:min(L, v.size)] = v[:L]
    return out

def _corr(samples_by_m, ms):
    if not ms:
        return None
    L = max(len(np.asarray(samples_by_m[m]).ravel()) for m in ms)
    if L < 3:
        return None
    S = np.vstack([_pool(samples_by_m[m], L) for m in ms])
    n = len(ms)
    C = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            mask = np.isfinite(S[i]) & np.isfinite(S[j])
            if mask.sum() < 3:
                continue
            a, b = S[i][mask], S[j][mask]
            if a.std() > 1e-15 and b.std() > 1e-15:
                C[i, j] = float(np.corrcoef(a, b)[0, 1])
    return C
def _survivor_lams(r, m, cap=NSTATE):
    if not ok(r):
        return []
    sl = (r.get("survivors") or {}).get(str(m)) or []
    out = []
    for s in sl[:cap]:
        v = _float(s.get("lam"))
        if 0.0 < v <= 1.0:
            out.append(v)
    return out

def ok(r):
    return isinstance(r, dict) and not r.get("error")

def surv(r, m, n):
    if not ok(r):
        return None
    s = (r.get("survivors") or {}).get(str(m)) or []
    return s[n] if len(s) > n else None

def _float(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan

def lam(r, m, n):
    s = surv(r, m, n)
    if s is None:
        return np.nan
    v = _float(s.get("lam"))
    return v if 0.0 < v <= 1.0 else np.nan

def _align(z):
    j = int(np.argmax(np.abs(z)))
    return z if z[j] >= 0 else -z

def zval(r, m, n, a, side="R"):
    s = surv(r, m, n)
    if s is None:
        return np.nan
    raw = s.get("ZR" if side == "R" else "ZL")
    if raw is None:
        return np.nan
    z = np.real(np.asarray(raw, dtype=complex))
    if a >= z.size or not np.all(np.isfinite(z)):
        return np.nan
    return float(_align(z)[a])

def bval(r, m, n):
    s = surv(r, m, n)
    if s is None:
        return np.nan
    b = s.get("B")
    if b is None:
        return np.nan
    b = _float(b)
    return b if b >= 0 else np.nan

def outer(st):
    return [r for r in (st.get("outer") or []) if ok(r)]

def m_range(st, m_min=1):
    ms = set()
    for r in outer(st):
        for k in (r.get("survivors") or {}):
            try:
                ms.add(int(k))
            except (TypeError, ValueError):
                pass
    if not ms:
        return []
    lo, hi = max(1, int(m_min)), max(ms)
    return [m for m in range(lo, hi + 1) if m in ms]

def r_size(st):
    cfg = st.get("config") or {}
    for r in outer(st):
        for sl in (r.get("survivors") or {}).values():
            if sl:
                return max(1, len(sl[0].get("ZR") or [1]))
    return 1

def role_of(path):
    stem = pathlib.Path(path).stem
    return stem[len("state_"):].rsplit("_", 2)[0] if stem.startswith("state_") else stem

def E_central(st, m, n):
    """Eq. (125): -ln median_b lambda^(b,m) where
    lambda^(b,m) = median over inner draws b' of lambda^(b,b',m)."""
    inner_medians = []
    for inner in st.get("inner") or []:
        v = [lam(r, m, n) for r in inner if ok(r)]
        v = [x for x in v if np.isfinite(x)]
        if v:
            inner_medians.append(float(np.median(v)))
    return float(-np.log(np.median(inner_medians))) if inner_medians else np.nan


def E_err(st, m, n):
    """Eq. (124): population std of E^(b,m) samples (Eq. 126)."""
    s = E_samples(st, m, n)
    s = s[np.isfinite(s)]
    if s.size < 2:
        return np.nan
    return float(np.sqrt(np.mean(s ** 2) - np.mean(s) ** 2))

def E_samples(st, m, n):
    """Eq. (126): -ln median_b' lambda^(b,b',m)_n, one per outer draw."""
    out = []
    for inner in st.get("inner") or []:
        v = [lam(r, m, n) for r in inner if ok(r)]
        v = [x for x in v if np.isfinite(x)]
        out.append(-np.log(np.median(v)) if v else np.nan)
    return np.asarray(out, float)

def E_samples_mean(st, m, n):
    """Sample-mean estimator: -ln of the largest surviving lambda per outer draw."""
    v = [lam(r, m, n) for r in outer(st)]
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return -np.log(v) if v.size else np.asarray([], float)

def coverage(st, m, n):
    o = outer(st)
    if not o:
        return 0.0
    return sum(1 for r in o
               if len((r.get("survivors") or {}).get(str(m)) or []) > n) / len(o)

def Z_central(st, m, n, a, side="R"):
    v = [zval(r, m, n, a, side) for r in outer(st)]
    v = [x for x in v if np.isfinite(x)]
    return float(np.median(v)) if v else np.nan

def Z_err(st, m, n, a, side="R"):
    s = []
    for inner in st.get("inner") or []:
        v = [zval(r, m, n, a, side) for r in inner if ok(r)]
        v = [x for x in v if np.isfinite(x)]
        s.append(np.median(v) if v else np.nan)
    s = np.asarray(s, float)
    s = s[np.isfinite(s)]
    if s.size < 2:
        return np.nan
    return float(np.std(s, ddof=1)) if s.size >= 2 else np.nan

def B_central(st, m, n):
    v = np.asarray([bval(r, m, n) for r in outer(st)], float)
    v = v[np.isfinite(v)]
    if not v.size:
        return np.nan, np.nan
    return float(np.median(v)), float(np.std(v))

def median_lambda(st, m, n):
    """lambda_n^(b,m) -> the per-outer median, pooled over m (Fig. 16 bottom)."""
    v = [lam(r, m, n) for r in outer(st)]
    v = [x for x in v if np.isfinite(x)]
    return float(np.median(v)) if v else np.nan

# io helpers
def _save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png",):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}: OK")

def _skip(name, why):
    print(f"  {name}: SKIP â€” {why}")

def _mh(st):
    v = [r.get("m_H") for r in outer(st) if r.get("m_H")]
    return int(round(float(np.median(v)))) if v else 0

# Fig 16
def fig16(st, out, m_min=MMIN_DEFAULT):
    ms = m_range(st, m_min)
    if not ms:
        return _skip("fig16", "no iterations with m >= %d" % m_min)
    top = {n: [] for n in range(NSTATE)}
    bot = {n: [] for n in range(NSTATE)}
    for inner in st.get("inner") or []:
        for r in inner:
            if not ok(r):
                continue
            for m in ms:
                for n, v in enumerate(_survivor_lams(r, m)):
                    top[n].append(v)

    for m in ms:
        for n in range(NSTATE):
            v = median_lambda(st, m, n)
            if np.isfinite(v):
                bot[n].append(v)

    alltop = (
        np.concatenate([
            np.asarray(top[n])
            for n in range(NSTATE)
            if len(top[n]) > 0
        ])
        if any(len(top[n]) > 0 for n in range(NSTATE))
        else np.array([])
    )

    allbot = (
        np.concatenate([
            np.asarray(bot[n])
            for n in range(NSTATE)
            if len(bot[n]) > 0
        ])
        if any(len(bot[n]) > 0 for n in range(NSTATE))
        else np.array([])
    )

    if alltop.size == 0 and allbot.size == 0:
        return _skip("fig16", "no survivors recorded")

    pool = np.concatenate([a for a in (alltop, allbot) if a.size])
    lo = max(-0.02, np.percentile(pool, 0.05))
    hi = np.percentile(pool, 99.9)
    hi = max(hi, lo + 0.05)
    bins = np.linspace(lo, hi, 61)


    fig, axes = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True,
                             gridspec_kw=dict(hspace=0.06))
    for ax, data, lab in ((axes[0], top, "All inner"), (axes[1], bot, "Median")):
        if alltop.size if lab == "All inner" else allbot.size:
            allv = np.concatenate([np.asarray(data[n]) for n in range(NSTATE)])
            ax.hist(allv, bins=bins, histtype="stepfilled", color="0.85",
                    edgecolor="0.55", linewidth=0.6, label="all")
        for n in range(NSTATE):
            v = np.asarray(data[n])
            if v.size:
                ax.hist(v, bins=bins, histtype="stepfilled", alpha=0.55,
                        color=COL[n], edgecolor=COL[n], linewidth=0.8,
                        label=rf"$n={n}$")
        ax.set_ylabel(lab)
        ax.set_yticks([])
        ax.set_xlim(lo, hi)
    axes[1].set_xlabel(r"$\lambda$")
    axes[0].set_title(rf"non-spurious Ritz values, $m\geq{m_min}$", loc="left")
    axes[0].legend(ncol=3, fontsize=7, loc="upper right")
    _save(fig, out, "fig16_ritz_distributions")


# Fig 17
def fig17(st, out, eref=None, nstate=4):
    ms = m_range(st, 1)
    if not ms:
        return _skip("fig17", "no iterations")
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    drew = False
    for n in range(nstate):
        xs, ys, es = [], [], []
        for m in ms:
            if coverage(st, m, n) < MIN_COV:
                continue
            e, de = E_central(st, m, n), E_err(st, m, n)
            if not np.isfinite(e):
                continue
            xs.append(2 * m - 1)
            ys.append(e)
            es.append(de if np.isfinite(de) else 0.0)
        if xs:
            ax.errorbar(xs, ys, yerr=es, fmt=MARK[n], ms=3.2, lw=0.8,
                        capsize=2, elinewidth=0.7, color=COL[n], label=rf"$n={n}$")
            drew = True
    if not drew:
        plt.close(fig)
        return _skip("fig17", "no state reaches %.0f%% coverage" % (100 * MIN_COV))
    mh = _mh(st)
    if mh:
        ax.axvline(2 * mh - 1, ls=":", color="0.4", lw=1.1)
        ax.annotate(rf"$m_H={mh}$", xy=(2 * mh - 1, 0.96), xycoords=("data", "axes fraction"),
                    fontsize=7, color="0.35", ha="left", va="top")
    if eref is not None:
        ax.axhline(eref, color="black", lw=0.9)
    ax.set_xlabel(r"$t=2m-1$")
    ax.set_ylabel(r"$E_n^{(m)}=-\ln\lambda_n^{(m)}$")
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    _save(fig, out, "fig17_energy_estimators")


# Fig 18
def fig18(st, out, nstate=2):
    ms = m_range(st, 1)
    if not ms:
        return _skip("fig18", "no iterations")
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    drew = False
    for n in range(nstate):
        xs, ys, es = [], [], []
        for m in ms:
            if coverage(st, m, n) < MIN_COV:
                continue
            b, db = B_central(st, m, n)
            if not np.isfinite(b):
                continue
            xs.append(2 * m - 1)
            ys.append(max(b, 1e-30))
            es.append(db if np.isfinite(db) else 0.0)
        if xs:
            ys = np.asarray(ys)
            es = np.minimum(np.asarray(es), ys * 0.9)   # keep error bars on-scale
            ax.errorbar(xs, ys, yerr=es, fmt=MARK[n], ms=3.2, lw=0.8,
                        capsize=2, elinewidth=0.7, color=COL[n], label=rf"$n={n}$")
            drew = True
    if not drew:
        plt.close(fig)
        return _skip("fig18", "no B_n^(m) in survivors â€” apply Patch 1 and re-run")
    ax.set_yscale("log")
    mh = _mh(st)
    if mh:
        ax.axvline(2 * mh - 1, ls=":", color="0.4", lw=1.1)
    ax.set_xlabel(r"$t=2m-1$")
    ax.set_ylabel(r"$B_n^{(m)}$")
    ax.legend(fontsize=8)
    _save(fig, out, "fig18_residual_bounds")


# Figs 19/20



def _heat(ax, C, ms, title):
    im = ax.imshow(C, origin="lower", vmin=-1, vmax=1, cmap="RdBu_r",
                   aspect="equal", interpolation="nearest",
                   extent=[ms[0] - 0.5, ms[-1] + 0.5, ms[0] - 0.5, ms[-1] + 0.5])
    ax.set_xlabel(r"$m$")
    ax.set_ylabel(r"$m'$")
    ax.set_title(title, loc="left")
    ax.grid(False)
    return im


def _pair_panels(states, titles, name, out):
    """Two stacked correlation heatmaps from lists of (samples_by_m, ms)."""
    fig, axes = plt.subplots(2, 1, figsize=(5.6, 9.0))
    for ax, (sbm, ms), ttl in zip(axes, states, titles):
        im = _heat(ax, _corr(sbm, ms), ms, ttl)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Pearson $r$")
    _save(fig, out, name)


def fig19(st, out, n=0, m_min=MMIN_DEFAULT):
    ms = m_range(st, m_min)
    if len(ms) < 4:
        return _skip("fig19", "need >= 4 iterations above m=%d" % m_min)
    mean_s = {m: E_samples_mean(st, m, n) for m in ms}
    med_s = {m: E_samples(st, m, n)[np.isfinite(E_samples(st, m, n))] for m in ms}
    if all(v.size == 0 for v in mean_s.values()):
        return _skip("fig19", "no survivors")
    _pair_panels([(mean_s, ms), (med_s, ms)],
                 ["Sample mean", "Bootstrap median"],
                 "fig19_block_correlations", out)


def fig20(a, b, out, n=0, m_min=MMIN_DEFAULT):
    panels, titles = [], []
    for st, lab in ((a, "Scalar 0"), (b, "Scalar 1")):
        ms = m_range(st, m_min)
        if len(ms) < 4:
            return _skip("fig20", f"{lab} has < 4 iterations above m={m_min}")
        s = {m: E_samples(st, m, n)[np.isfinite(E_samples(st, m, n))] for m in ms}
        panels.append((s, ms))
        titles.append(f"Bootstrap median â€” {lab}")
    _pair_panels(panels, titles, "fig20_scalar_correlations", out)


# Fig 21
def fig21(block, s0, s1, out, nstate=2):
    series = [("Block", block, "s", COL[0], COL[0], "full"),
              ("Scalar 0", s0, "o", "none", COL[3], "none"),
              ("Scalar 1", s1, "D", "none", COL[4], "none")]
    offs = [-0.25, 0.0, 0.25]
    fig, axes = plt.subplots(nstate, 1, figsize=(7.0, 3.4 * nstate), sharex=True)
    axes = np.atleast_1d(axes)
    drew = False
    for i, (lab, st, mk, mfc, col, _) in enumerate(series):
        for n in range(nstate):
            xs, ys, es = [], [], []
            for m in m_range(st, 1):
                if coverage(st, m, n) < MIN_COV:
                    continue
                e, de = E_central(st, m, n), E_err(st, m, n)
                if not np.isfinite(e):
                    continue
                xs.append(2 * m - 1 + offs[i])
                ys.append(e)
                es.append(de if np.isfinite(de) else 0.0)
            if xs:
                axes[n].errorbar(xs, ys, yerr=es, fmt=mk, ms=4, lw=0, capsize=2,
                                 elinewidth=0.7, color=col, mfc=mfc, label=lab)
                drew = True
    if not drew:
        plt.close(fig)
        return _skip("fig21", "no comparable estimates")
    for n, ax in enumerate(axes):
        ax.set_ylabel(rf"$E_{n}^{{(m)}}$")
        ax.legend(fontsize=8, ncol=3)
    axes[-1].set_xlabel(r"$t=2m-1$")
    _save(fig, out, "fig21_energy_comparison")


# Fig 22
def fig22(st, out, nstate=2):
    r = r_size(st)
    ms = m_range(st, 1)
    if not ms:
        return _skip("fig22", "no iterations")
    fig, axes = plt.subplots(max(r, 1), 1, figsize=(7.0, 3.2 * max(r, 1)), sharex=True)
    axes = np.atleast_1d(axes)
    drew = False
    for a in range(r):
        for n in range(nstate):
            xs, ys, es = [], [], []
            for m in ms:
                if coverage(st, m, n) < MIN_COV:
                    continue
                z, dz = Z_central(st, m, n, a), Z_err(st, m, n, a)
                if not np.isfinite(z):
                    continue
                xs.append(2 * m - 1)
                ys.append(z)
                es.append(dz if np.isfinite(dz) else 0.0)
            if xs:
                axes[a].errorbar(xs, ys, yerr=es, fmt=MARK[n], ms=3.2, lw=0.8,
                                 capsize=2, elinewidth=0.7, color=COL[n], label=rf"$n={n}$")
                drew = True
        axes[a].axhline(0.0, ls=":", color="0.6", lw=0.8)
        axes[a].set_ylabel(rf"$Z_{{n{a}}}^{{(m)}}$")
        axes[a].legend(fontsize=8, ncol=2)
    if not drew:
        plt.close(fig)
        return _skip("fig22", "no overlap factors")
    mh = _mh(st)
    if mh:
        for ax in axes:
            ax.axvline(2 * mh - 1, ls=":", color="0.4", lw=1.0)
    axes[-1].set_xlabel(r"$t=2m-1$")
    _save(fig, out, "fig22_overlap_factors")


# Figs 23/24
def _zcompare(block, scal, a, out, name):
    ms = m_range(block, 1)
    if not ms:
        return _skip(name, "block state empty")
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.2), sharex=True)
    drew = False
    for n, ax in enumerate(axes):
        for i, (lab, st, aa, mk, mfc, col) in enumerate(
                [("Block", block, a, "s", COL[0], COL[0]),
                 ("Scalar", scal, 0, "o", "none", COL[3])]):
            xs, ys, es = [], [], []
            for m in ms:
                if coverage(st, m, n) < MIN_COV:
                    continue
                z, dz = Z_central(st, m, n, aa), Z_err(st, m, n, aa)
                if not np.isfinite(z):
                    continue
                xs.append(2 * m - 1 + (i - 0.5) * 0.5)
                ys.append(z)
                es.append(dz if np.isfinite(dz) else 0.0)
            if xs:
                ax.errorbar(xs, ys, yerr=es, fmt=mk, ms=3.6, lw=0, capsize=2,
                            elinewidth=0.7, color=col, mfc=mfc, label=lab)
                drew = True
        ax.axhline(0.0, ls=":", color="0.6", lw=0.8)
        ax.set_ylabel(rf"$Z_{{n{a}}}^{{(m)}}$")
        ax.legend(fontsize=8)
    if not drew:
        plt.close(fig)
        return _skip(name, "no comparable overlaps")
    axes[-1].set_xlabel(r"$t=2m-1$")
    _save(fig, out, name)


# values dump
def write_values(roles, out_dir, path, m_min=1):
    lines = ["# Lanczos analysis values", f"# written {time.strftime('%Y-%m-%d %H:%M')}", ""]
    for role, p in sorted(roles.items()):
        try:
            st = json.load(open(p))
        except Exception as exc:
            lines.append(f"## {role}  (unreadable: {exc})\n")
            continue
        cfg = st.get("config") or {}
        ms = m_range(st, m_min)
        lines += [f"## {role}",
                  f"source : {p}",
                  f"path   : {cfg.get('path')}   key: {cfg.get('key') or cfg.get('dataset')}",
                  f"t      : {cfg.get('t_start')}..{(cfg.get('t_stop') or 0) - 1}   "
                  f"m_max: {cfg.get('m_max')}   r: {r_size(st)}",
                  f"Nboot  : {len(st.get('outer') or [])} x "
                  f"{len((st.get('inner') or [[]])[0])}", ""]
        lines.append(f"{'m':>3} {'R':>4} {'H':>4} {'S':>4} {'Nmax':>5} "
                     + " ".join(f"cov{n}" for n in range(4)))
        for m in ms:
            c = ((st.get("summary") or {}).get("census") or {}).get(str(m)) or {}
            nm = ((st.get("summary") or {}).get("N_max") or {}).get(str(m), "")
            lines.append(f"{m:>3} {c.get('R', float('nan')):>4.1f} "
                         f"{c.get('H', float('nan')):>4.1f} {c.get('S', float('nan')):>4.1f} "
                         f"{str(nm):>5} "
                         + " ".join(f"{coverage(st, m, n):>4.2f}" for n in range(4)))
        lines += ["", "energies  E_n = -ln median lambda   [Eq. (125)]",
                  f"{'m':>3} " + " ".join(f"{'E_%d' % n:>16}" for n in range(4))]
        for m in ms:
            cells = []
            for n in range(4):
                e, de = E_central(st, m, n), E_err(st, m, n)
                cells.append(f"{e:9.4f}({int(round(de*1e4)):>3})"
                             if np.isfinite(e) and np.isfinite(de) else f"{'--':>16}")
            lines.append(f"{m:>3} " + " ".join(f"{c:>16}" for c in cells))
        r = r_size(st)
        lines += ["", "overlaps  Z_na = median_b Z  [Eqs. (54)-(55)]",
                  f"{'m':>3} " + " ".join(f"{'Z_%d%s' % (n, 'WT'[a] if r == 2 else a):>16}"
                                          for n in range(2) for a in range(r))]
        for m in ms:
            cells = []
            for n in range(2):
                for a in range(r):
                    z, dz = Z_central(st, m, n, a), Z_err(st, m, n, a)
                    cells.append(f"{z:9.4f}({int(round(dz*1e4)):>3})"
                                 if np.isfinite(z) and np.isfinite(dz) else f"{'--':>16}")
            lines.append(f"{m:>3} " + " ".join(f"{c:>16}" for c in cells))
        lines += ["", "residual bounds  B_n^(m)  [Eqs. (92)-(95)]",
                  f"{'m':>3} " + " ".join(f"{'B_%d' % n:>14}" for n in range(2))]
        for m in ms:
            cells = []
            for n in range(2):
                b, db = B_central(st, m, n)
                cells.append(f"{b:8.3e}+-{db:.1e}" if np.isfinite(b) else f"{'--':>14}")
            lines.append(f"{m:>3} " + " ".join(f"{c:>14}" for c in cells))
        lines.append("")

    lines += ["## paper reference values",
              "This paper, 2x2 thin/wide nucleon matrix, N_cfg = 80:",
              "  Table III  +ZCW   E_0 = 0.4170(22)   E_1 = 0.735(25)",
              "  Sec. VI          E_0 = 0.4150(59) weighted GEVP average",
              "arXiv:2406.20009, 48x96 nucleon:  E_0 = 0.429(20)",
              "Only the 48x96 lane above is directly comparable to a dataset you have."]
    pathlib.Path(path).write_text("\n".join(lines) + "\n")
    print(f"  values: {path}")


# driver
def detect(state_dir):
    roles = {}
    d = pathlib.Path(state_dir)
    if not d.is_dir():
        return roles
    for f in sorted(d.glob("state_*.json"), key=lambda p: p.stat().st_mtime):
        roles[role_of(f)] = f          # newest wins
    return roles


def pick(roles, name, prefer=("block_", "scalar_")):
    if name:
        if name not in roles:
            sys.exit(f"--primary {name!r} not in {sorted(roles)}")
        return roles[name]
    for p in prefer:
        for k, v in roles.items():
            if k.startswith(p):
                return v
    return next(iter(roles.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", default="output")
    ap.add_argument("--out-dir", default="figs")
    ap.add_argument("--primary", default=None, help="role name for Figs 16/17/18/19/22")
    ap.add_argument("--figs", nargs="+", default=None)
    ap.add_argument("--m-min-ritz", type=int, default=MMIN_DEFAULT)
    ap.add_argument("--eref", type=float, default=None,
                    help="horizontal reference energy, e.g. 0.429 for the 48x96 set")
    ap.add_argument("--pair", default=None,
                    help="ROLE_BLOCK,ROLE_SCALAR0,ROLE_SCALAR1 -> Figs 20,21,23,24")
    ap.add_argument("--values", default="values.txt")
    ap.add_argument("--no-values", action="store_true")
    args = ap.parse_args(_user_argv())

    roles = detect(args.state_dir)
    print("\n=== state files ===")
    if not roles:
        sys.exit(f"no state_*.json in {args.state_dir!r}; run run_one.py first")
    for k, v in roles.items():
        print(f"  {k:<32} {pathlib.Path(v).name}")

    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    want = set(args.figs) if args.figs else None
    def W(n):
        return want is None or str(n) in want

    if not args.no_values:
        write_values(roles, out, args.values, m_min=args.m_min_ritz)

    st = json.load(open(pick(roles, args.primary)))
    print(f"\n=== figures (primary: {pathlib.Path(pick(roles, args.primary)).name}) ===")

    if W(16):
        fig16(st, out, args.m_min_ritz)
    if W(17):
        fig17(st, out, eref=args.eref)
    if W(18):
        fig18(st, out)
    if W(19):
        fig19(st, out)
    if W(22):
        fig22(st, out)

    pair = None
    if args.pair:
        names = [x.strip() for x in args.pair.split(",")]
        if len(names) != 3 or any(n not in roles for n in names):
            print(f"\n  --pair {args.pair!r}: need three known roles; have {sorted(roles)}")
        else:
            pair = tuple(json.load(open(roles[n])) for n in names)
    elif sum(1 for k in roles if k.startswith("block_")) >= 1 and \
            sum(1 for k in roles if k.startswith("scalar_")) >= 2:
        blk = next(k for k in roles if k.startswith("block_"))
        sca = [k for k in roles if k.startswith("scalar_") and k != blk]
        if len(sca) >= 2 and sca[0].startswith(blk) and sca[1].startswith(blk):
            pair = tuple(json.load(open(roles[n])) for n in (blk, sca[0], sca[1]))
            print(f"  auto-pair: {blk} | {sca[0]} | {sca[1]}")

    if pair:
        print("\n++++++ comparison figures ++++++")
        blk, s0, s1 = pair
        if W(20):
            fig20(load0 := s0, s1, out)
        if W(21):
            fig21(blk, s0, s1, out)
        if W(23):
            _zcompare(blk, s0, 0, out, "fig23_overlaps_W")
        if W(24):
            _zcompare(blk, s1, min(1, r_size(blk) - 1), out, "fig24_overlaps_T")
    else:
        print("\n  Figs 20/21/23/24 need a block state plus two scalar-diagonal states")
        print("  from the same ensemble. Produce them with:")
        print("    python run_one.py --name nplqcd24_NN --diag 0")
        print("    python run_one.py --name nplqcd24_NN --diag 1")
        print("  then rerun, or pass")
        print("    --pair block_<x>,scalar_block_<x>_a0,scalar_block_<x>_a1")

    print(f"\nOutputs in {out.resolve()}/")


if __name__ == "__main__":
    main()

