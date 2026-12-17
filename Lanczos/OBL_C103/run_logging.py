"""run_logging.py callable logger and JSON state dumps"""
import json
import logging
import os
from datetime import datetime


class _CallableLogger:
    def __init__(self, logger):
        self._log = logger

    def __call__(self, msg):
        self._log.info(msg)

    def __getattr__(self, name):
        return getattr(self._log, name)
def setup_logging(log_dir="output"):
    """Returns (callable logger, log file path). Every msg goes to stdout + file."""
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"run_{stamp}.log")
    logger = logging.getLogger("lanczos_run")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(message)s")
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt); logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt); logger.addHandler(sh)
    log = _CallableLogger(logger)
    log(f"[log] {log_path}")
    return log, log_path

def _survivor_to_dict(s):
    return {"lam": s["lam"], "dZCW": s["dZCW"], "B": s.get("B"),
            "ZR": [complex(z).real if abs(complex(z).imag) < 1e-12 else complex(z)
                   for z in s["ZR"]],
            "ZL": [complex(z).real if abs(complex(z).imag) < 1e-12 else complex(z)
                   for z in s["ZL"]]}

def result_to_dict(r):
    if r.get("error"):
        return {"error": r["error"]}
    return {
        "m_H": r["m_H"],
        "m_H_strict": r.get("m_H_strict"),
        "m_H_contig": r.get("m_H_contig"),
        "eps_ZCW": r["eps_ZCW"],
        "survivors": {str(m): [_survivor_to_dict(s) for s in sl]
                      for m, sl in r["survivors"].items()},
        "raw_lam": {str(m): [d["raw_lam"] for d in diag if "raw_lam" in d]
                    for m, diag in r["diagnostics"].items()},
        "raw_dZCW": {str(m): [d["raw_dZCW"] for d in diag if "raw_dZCW" in d]
                     for m, diag in r["diagnostics"].items()},
        "raw_B_R": {str(m): [d.get("B_R") for d in diag]
                    for m, diag in r["diagnostics"].items()},
        "diagnostics_summary": {
            str(m): {"n_real": sum(1 for d in diag if d["is_real"]),
                     "n_herm": sum(1 for d in diag if d["is_real"] and d["is_herm"]),
                     "n_surv": len(r["survivors"].get(m, []))}
            for m, diag in r["diagnostics"].items()},
    }

def dump_state(path, config, outer_results, inner_results_list, summary=None):
    payload = {
        "config": config,
        "outer": [result_to_dict(r) for r in outer_results],
        "inner": [[result_to_dict(r) for r in inner] for inner in inner_results_list],
        "summary": summary or {},
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)