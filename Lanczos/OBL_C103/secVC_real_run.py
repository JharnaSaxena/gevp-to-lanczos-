#!/usr/bin/env python3
"""secVC_real_run.py — Section V.B-C on Lanczos_PRL_data.h5
Usage:
python secVC_real_run.py
python secVC_real_run.py --n_boot 100 --m_max 20 --t_start 2 --t_stop 48
"""
import argparse
import time
import numpy as np
from mpmath import mp
from noisy_run_all import filter_one_bootstrap
from noise_generator import load_real_correlator, bootstrap_from_measurements

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", default="Lanczos_PRL_data.h5")
    p.add_argument("--dataset", default="lqcd_baryon_2pt")
    p.add_argument("--t_start", type=int, default=2,help="MUST be >=2 for contact-dominated QCD correlators")
    p.add_argument("--t_stop", type=int, default=48)
    p.add_argument("--m_max", type=int, default=20)
    p.add_argument("--n_boot", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    print(f"  Section V.B-C  t={args.t_start}..{args.t_stop-1}  "
          f"m_max={args.m_max}  n_boot={args.n_boot}")
    corr = load_real_correlator(args.path, args.dataset,t_start=args.t_start, t_stop=args.t_stop)
    print(f"\nLoaded: {corr.shape}  C(0)={corr[:,0].mean():.4f}  "
          f"C(2)={corr[:,min(2,corr.shape[1]-1)].mean():.4f}")
    boot = bootstrap_from_measurements(corr, n_boot=args.n_boot, seed=args.seed)
    t0 = time.time()
    results = [filter_one_bootstrap(boot[b], m_max=args.m_max)
               for b in range(args.n_boot)]
    print(f"Filtered {args.n_boot} draws in {time.time()-t0:.1f}s, "
          f"errors: {sum(1 for r in results if r.get('error'))}/{args.n_boot}")
    ok = [r for r in results if not r.get("error")]
    if not ok:
        print("All draws failed. First error:", results[0].get("error"))
        return
    m_Hs = [r['m_H'] for r in ok]
    epss = [r['eps_ZCW'] for r in ok]
    print(f"\n[diag] m_H = {min(m_Hs)}..{max(m_Hs)}   "
          f"eps_ZCW = {min(epss):.2e}..{max(epss):.2e}")
    # Filtering table from draw 0
    print(f"\n[filtering table, draw 0]")
    first = ok[0]
    print(f"  {'m':>3} | {'k':>3} | {'lam':>10} | {'dZCW':>10} | status")
    print("  " + "-"*48)
    for m in (4, 8, 12, 16, 20):
        if m > args.m_max:
            continue
        for d in first['diagnostics'].get(m, []):
            lam = float(mp.re(d['lam']))
            dz = float(mp.re(d['dZCW_k']))
            keep = ("keep" if (d['is_real'] and d['is_herm']
                               and dz >= first['eps_ZCW']
                               and 0 < lam < 1) else "cut")
            print(f"  {m:>3} | {d['k']:>3} | {lam:>10.4f} | "
                  f"{dz:>10.2e} | {keep}")
    # E_0 vs m
    print(f"\n[E_0 vs m, median ± std over {len(ok)} draws]")
    for m in (4, 6, 8, 10, 12, 16, 20):
        if m > args.m_max:
            continue
        Es = [-np.log(r['survivors'][m][0]) for r in ok
              if len(r['survivors'].get(m, [])) > 0]
        if Es:
            print(f"  m={m:>2}: E_0 = {np.median(Es):.4f} "
                  f"± {np.std(Es):.4f}   (n={len(Es)})")
    # N_max at final m
    print(f"\n[N_max at m={args.m_max}]")
    for n in range(1, 11):
        cnt = sum(1 for r in ok if len(r['survivors'].get(args.m_max, [])) >= n)
        tag = "Yes" if cnt >= 0.95 * len(ok) else "No"
        print(f"  N_max >= {n}: {cnt}/{len(ok)} {tag}")
        if tag == "No":
            print(f"  -> N_max = {n-1}")
            break
    print(f"\nReference: paper Scalar TT  E_0 = 0.4240(91)  "
          f"tutorial 7  M_N = 0.46(2)")

if __name__ == "__main__":
    main()