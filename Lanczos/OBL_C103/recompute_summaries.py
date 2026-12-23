#!/usr/bin/env python3
"""recompute_summaries.py — fix dE in existing summary files without re-running.
Reads state_*.json, recomputes E_n, dE_n per Eqs. (124)-(126) rewrites summary_*.txt with corrected dE. Central values unchanged.
"""
import glob
import json
import math
import os
import sys
from bootstrap_stats import E_n_with_error
def convert_keys(result):
    if "survivors" in result and isinstance(result["survivors"], dict):
        result["survivors"] = {int(k): v for k, v in result["survivors"].items()}
    return result
def recompute_for_channel(state_path, summary_path):
    with open(state_path, encoding="utf-8") as f:
        st = json.load(f)
    config = st["config"]
    outer = [convert_keys(r) for r in st["outer"]]
    inner = [[convert_keys(r) for r in row] for row in st["inner"]]
    summary = st.get("summary", {})
    changed = 0
    for entry in summary.get("E_n", []):
        m = entry["m"]
        nmax = entry.get("N_max", 0)
        for n in range(min(3, nmax)):
            try:
                E, dE = E_n_with_error(outer, inner, m, n)
            except Exception as e:
                print(f"  [m={m} n={n}] error: {e}")
                continue
            old_dE = entry.get(f"dE_{n}")
            entry[f"E_{n}"] = float(E)
            entry[f"dE_{n}"] = float(dE)
            if old_dE is not None and math.isfinite(old_dE):
                ratio = float(dE) / old_dE if old_dE != 0 else 0
                if 0.5 < ratio < 5:
                    changed += 1
                    if changed <= 3:  # show first few for sanity
                        print(f"  m={m} n={n}: dE {old_dE:.6f} -> {dE:.6f} (ratio {ratio:.2f})")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"# {config.get('name','')}  {config.get('role','')}  corrected\n\n")
        f.write(json.dumps(summary, indent=2, default=str))
    print(f"[fixed] {os.path.basename(summary_path)} ({changed} entries changed)")
if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    n_done = 0
    for state_path in sorted(glob.glob(os.path.join(root, "state_*.json"))):
        role = os.path.basename(state_path).replace("state_", "").rsplit("_", 2)[0]
        summary_matches = glob.glob(os.path.join(root, f"summary_{role}_*.txt"))
        if not summary_matches:
            print(f"[skip] no summary for {state_path}")
            continue
        recompute_for_channel(state_path, sorted(summary_matches)[-1])
        n_done += 1
    print(f"\ndone. {n_done} summaries fixed in {root}")
