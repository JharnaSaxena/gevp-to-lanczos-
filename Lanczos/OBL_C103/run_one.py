#!/usr/bin/env python3
import argparse, json, os, time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
from noisy_run_all import filter_one_bootstrap
from noise_generator import load_real_correlator, nested_bootstrap
from bootstrap_stats import E_n_with_error, Z_n_with_error
from state_id import census, compute_N_max, coverage
from run_logging import setup_logging, dump_state
H5_PATH = r"C:\Users\Admin\C103_MEGA\data\c103_nn_swave_2505.05547.h5"

DATASETS = {
    "dd_0_r2": dict(path=H5_PATH, key="dineutron/PSQ0_A1g", t=(2,26), n_ops=2, normalize_t=2, role="block_dd_0_r2"),
    "dd_1_r2": dict(path=H5_PATH, key="dineutron/PSQ1_A1",  t=(2,26), n_ops=2, normalize_t=2, role="block_dd_1_r2"),
    "dd_2_r2": dict(path=H5_PATH, key="dineutron/PSQ2_A1",  t=(2,26), n_ops=2, normalize_t=2, role="block_dd_2_r2"),
    "dd_3_r2": dict(path=H5_PATH, key="dineutron/PSQ3_A1",  t=(2,26), n_ops=2, normalize_t=2, role="block_dd_3_r2"),
    "dd_4_r2": dict(path=H5_PATH, key="dineutron/PSQ4_A1",  t=(2,26), n_ops=2, normalize_t=2, role="block_dd_4_r2"),
    "dd_0_full": dict(path=H5_PATH, key="dineutron/PSQ0_A1g", t=(2,26), n_ops=None, normalize_t=2, role="block_dd_0_full"),
    "dd_1_full": dict(path=H5_PATH, key="dineutron/PSQ1_A1",  t=(2,26), n_ops=None, normalize_t=2, role="block_dd_1_full"),
    "dd_2_full": dict(path=H5_PATH, key="dineutron/PSQ2_A1",  t=(2,26), n_ops=None, normalize_t=2, role="block_dd_2_full"),
    "dd_3_full": dict(path=H5_PATH, key="dineutron/PSQ3_A1",  t=(2,26), n_ops=None, normalize_t=2, role="block_dd_3_full"),
    "dd_4_full": dict(path=H5_PATH, key="dineutron/PSQ4_A1",  t=(2,26), n_ops=None, normalize_t=2, role="block_dd_4_full"),
    "dt_0_r2": dict(path=H5_PATH, key="deuteron/PSQ0_T1g", t=(2,26), n_ops=2, normalize_t=2, role="block_dt_0_r2"),
    "dt_1_r2": dict(path=H5_PATH, key="deuteron/PSQ1_A2",  t=(2,26), n_ops=2, normalize_t=2, role="block_dt_1_r2"),
    "dt_2_r2": dict(path=H5_PATH, key="deuteron/PSQ1_E",   t=(2,26), n_ops=2, normalize_t=2, role="block_dt_2_r2"),
    "dt_3_r2": dict(path=H5_PATH, key="deuteron/PSQ2_A2",  t=(2,26), n_ops=2, normalize_t=2, role="block_dt_3_r2"),
    "dt_4_r2": dict(path=H5_PATH, key="deuteron/PSQ2_B1",  t=(2,26), n_ops=2, normalize_t=2, role="block_dt_4_r2"),
    "dt_5_r2": dict(path=H5_PATH, key="deuteron/PSQ2_B2",  t=(2,26), n_ops=2, normalize_t=2, role="block_dt_5_r2"),
    "dt_6_r2": dict(path=H5_PATH, key="deuteron/PSQ3_A2",  t=(2,26), n_ops=2, normalize_t=2, role="block_dt_6_r2"),
    "dt_7_r2": dict(path=H5_PATH, key="deuteron/PSQ3_E",   t=(2,26), n_ops=2, normalize_t=2, role="block_dt_7_r2"),
    "dt_8_r2": dict(path=H5_PATH, key="deuteron/PSQ4_A2",  t=(2,26), n_ops=2, normalize_t=2, role="block_dt_8_r2"),
    "dt_9_r2": dict(path=H5_PATH, key="deuteron/PSQ4_E",   t=(2,26), n_ops=2, normalize_t=2, role="block_dt_9_r2"),
    "dt_0_full": dict(path=H5_PATH, key="deuteron/PSQ0_T1g", t=(2,26), n_ops=None, normalize_t=2, role="block_dt_0_full"),
    "dt_1_full": dict(path=H5_PATH, key="deuteron/PSQ1_A2",  t=(2,26), n_ops=None, normalize_t=2, role="block_dt_1_full"),
    "dt_2_full": dict(path=H5_PATH, key="deuteron/PSQ1_E",   t=(2,26), n_ops=None, normalize_t=2, role="block_dt_2_full"),
    "dt_3_full": dict(path=H5_PATH, key="deuteron/PSQ2_A2",  t=(2,26), n_ops=None, normalize_t=2, role="block_dt_3_full"),
    "dt_4_full": dict(path=H5_PATH, key="deuteron/PSQ2_B1",  t=(2,26), n_ops=None, normalize_t=2, role="block_dt_4_full"),
    "dt_5_full": dict(path=H5_PATH, key="deuteron/PSQ2_B2",  t=(2,26), n_ops=None, normalize_t=2, role="block_dt_5_full"),
    "dt_6_full": dict(path=H5_PATH, key="deuteron/PSQ3_A2",  t=(2,26), n_ops=None, normalize_t=2, role="block_dt_6_full"),
    "dt_7_full": dict(path=H5_PATH, key="deuteron/PSQ3_E",   t=(2,26), n_ops=None, normalize_t=2, role="block_dt_7_full"),
    "dt_8_full": dict(path=H5_PATH, key="deuteron/PSQ4_A2",  t=(2,26), n_ops=None, normalize_t=2, role="block_dt_8_full"),
    "dt_9_full": dict(path=H5_PATH, key="deuteron/PSQ4_E",   t=(2,26), n_ops=None, normalize_t=2, role="block_dt_9_full"),
    "dt_0_front": dict(path=H5_PATH, key="deuteron/PSQ0_T1g", t=(2,26), n_ops=[5, 0], normalize_t=2, role="block_dt_0_front"),
}
def _init_worker(dps=50):
    from mpmath import mp
    mp.dps = dps
def _fmt(E, dE):
    if np.isfinite(E) and np.isfinite(dE):
        return f"{E:7.4f}({int(round(dE * 1e4)):>3})"
    return f"{E:7.4f}( --)" if np.isfinite(E) else f"{'—':>14}"
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, choices=list(DATASETS))
    ap.add_argument("--diag", type=int, default=None)
    ap.add_argument("--n_outer", type=int, default=40)
    ap.add_argument("--n_inner", type=int, default=40)
    ap.add_argument("--m_max", type=int, default=None)
    ap.add_argument("--F_ZCW", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overlap_route", default="eq54", choices=["eq54", "eq56"])
    ap.add_argument("--no_bounds", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out_dir", default=r"C:\Users\Admin\C103_MEGA\results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    ds = DATASETS[args.name]
    t0_, t1_ = ds["t"]
    m_max = min(args.m_max, (t1_ - t0_) // 2 - 1) if args.m_max else (t1_ - t0_) // 2 - 1
    role = ds["role"]
    if args.diag is not None:
        role = role.replace("block_", "scalar_", 1) + f"_a{args.diag}"
    log, log_path = setup_logging(log_dir=args.out_dir)
    stamp = os.path.basename(log_path).replace("run_", "").replace(".log", "")
    state_path = os.path.join(args.out_dir, f"state_{role}_{stamp}.json")
    summary_path = os.path.join(args.out_dir, f"summary_{role}_{stamp}.txt")
    config = dict(vars(args), role=role, m_max=m_max, path=ds["path"], key=ds["key"], t_start=t0_, t_stop=t1_, log_path=log_path, state_path=state_path)
    log(f"  {args.name}  {ds['key']}  t={t0_}..{t1_-1}  m_max={m_max}  role={role}")
    ops = ds["n_ops"]; is_idx = isinstance(ops, (list, tuple)); corr = load_real_correlator(ds["path"], ds["key"], t_start=t0_, t_stop=t1_, n_ops=None if is_idx else ops, normalize_t=ds.get("normalize_t", 0)); corr = np.ascontiguousarray(corr[:, :, ops, :][:, :, :, ops]) if is_idx else corr
    if args.diag is not None:
        corr = np.ascontiguousarray(corr[:, :, args.diag, args.diag])
    log(f"Loaded {corr.shape}; first retained correlator = {corr[:, 0].mean():.6g}")
    outer_means, inner_list = nested_bootstrap(corr, args.n_outer, args.n_inner, args.seed)
    n_workers = args.workers or os.cpu_count() or 4
    worker_fn = partial(filter_one_bootstrap, m_max=m_max, F_ZCW=args.F_ZCW, overlap_route=args.overlap_route, bounds=not args.no_bounds)
    log(f"Using {n_workers} parallel worker processes")
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(50,)) as pool:
        log(f"\nFiltering {args.n_outer} outer draws...")
        outer, t_start = [], time.time()
        chunk_out = max(1, args.n_outer // (n_workers * 2))
        for b, res in enumerate(pool.map(worker_fn, outer_means, chunksize=chunk_out)):
            outer.append(res)
            log(f"  outer {b:2d}: m_H={res['m_H']} ({res['m_H_contig']} contig)  eps_ZCW={res['eps_ZCW']:.2e}  n_surv={len(res['survivors'].get(m_max, []))}")
            if (b + 1) % 5 == 0:
                log(f"  {b+1}/{args.n_outer}  ({time.time()-t_start:.1f}s)")
                dump_state(state_path, config, outer, [])
        log(f"\nFiltering {args.n_outer}x{args.n_inner} inner draws...")
        flat_inner = [inner_list[b][b2] for b in range(args.n_outer) for b2 in range(args.n_inner)]
        inner_res, t_start = [], time.time()
        chunk_in = max(1, min(64, len(flat_inner) // (n_workers * 4)))
        flat_iter = pool.map(worker_fn, flat_inner, chunksize=chunk_in)
        for b in range(args.n_outer):
            row_res = [next(flat_iter) for _ in range(args.n_inner)]
            inner_res.append(row_res)
            if (b + 1) % 5 == 0 or (b + 1) == args.n_outer:
                log(f"  {b+1}/{args.n_outer}  ({time.time()-t_start:.0f}s)")
                dump_state(state_path, config, outer, inner_res)
    cen = census(outer, m_max)
    summary = dict(config=config, census={}, N_max={}, coverage={}, E_n=[], Z_n=[], bounds=[])
    log(f"\n[V D] m  |  R   |  H   |  S   | N_max | cov(n=0) cov(n=1) cov(n=2)")
    for m in range(2, m_max + 1):
        nm = compute_N_max(outer, inner_res, m)
        cov = [coverage(outer, m, n) for n in range(3)]
        log(f"  {m:>2}  | {cen[m]['R']:>4.1f} | {cen[m]['H']:>4.1f} | {cen[m]['S']:>4.1f} | {nm:>5} | {cov[0]:.3f}  {cov[1]:.3f}  {cov[2]:.3f}")
        summary["census"][str(m)] = cen[m]
        summary["N_max"][str(m)] = nm
        summary["coverage"][str(m)] = cov
    log(f"\n[V E] E_n = -ln median lambda  (Eqs. 124-126);  * = n >= N_max")
    log(f"  {'m':>2} | {'Nmax':>4} | {'E_0':>14} | {'E_1':>14} | {'E_2':>14}")
    for m in range(2, m_max + 1):
        nm = summary["N_max"][str(m)]
        ent = {"m": m, "N_max": nm}
        row = f"  {m:>2} | {nm:>4} | "
        for n in range(3):
            if n >= nm:
                ent[f"E_{n}"], ent[f"dE_{n}"] = float("nan"), float("nan")
                row += f"{'—':>14} * | "
                continue
            E, dE = E_n_with_error(outer, inner_res, m, n)
            ent[f"E_{n}"], ent[f"dE_{n}"] = float(E), float(dE)
            row += _fmt(E, dE) + "   | "
        log(row.rstrip(" |"))
        summary["E_n"].append(ent)
    r = 1 if corr.ndim == 2 else corr.shape[2]
    tag = "WT" if r == 2 else "".join(str(a) for a in range(r))
    log(f"\n[II F] Z_n per interpolator (Eqs. 54/56), a=0..{r-1} = '{tag}'")
    for m in range(2, m_max + 1):
        ent = {"m": m}
        for n in range(3):
            for a in range(r):
                Z, dZ = Z_n_with_error(outer, inner_res, m, n, a=a)
                ent[f"Z_{n}{tag[a]}"] = float(Z)
                ent[f"dZ_{n}{tag[a]}"] = float(dZ)
        summary["Z_n"].append(ent)
    dump_state(state_path, config, outer, inner_res, summary=summary)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"# {args.name}  {role}  {stamp}\n\n")
        f.write(json.dumps(summary, indent=2, default=str))
    log(f"\n[saved] {log_path}\n        {state_path}\n        {summary_path}")

if __name__ == "__main__":
    main()
