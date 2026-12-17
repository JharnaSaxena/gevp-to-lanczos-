from concurrent.futures import ThreadPoolExecutor
import glob, json, os, subprocess, sys, zipfile

MEGA = r"C:\Users\Admin\C103_MEGA"
CODE_DIR = os.path.join(MEGA, "code")
RES_DIR = os.path.join(MEGA, "results")

DIRS = {
    "dd_r2": os.path.join(RES_DIR, "1_dineutron_2x2"),
    "dd_full": os.path.join(RES_DIR, "2_dineutron_exhaustive"),
    "dt_r2": os.path.join(RES_DIR, "3_deuteron_2x2"),
    "dt_full": os.path.join(RES_DIR, "4_deuteron_exhaustive"),
}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

WORKERS_PER_JOB = max(1, (os.cpu_count() or 20))
JOBS = []
for i in range(5):
    JOBS.append((f"dd_{i}_r2", DIRS["dd_r2"], ["--name", f"dd_{i}_r2", "--n_outer", "200", "--n_inner", "200", "--workers", str(WORKERS_PER_JOB), "--out_dir", DIRS["dd_r2"]]))
for i in range(5):
    JOBS.append((f"dd_{i}_full", DIRS["dd_full"], ["--name", f"dd_{i}_full", "--n_outer", "200", "--n_inner", "200", "--no_bounds", "--workers", str(WORKERS_PER_JOB), "--out_dir", DIRS["dd_full"]]))
for i in range(10):
    JOBS.append((f"dt_{i}_r2", DIRS["dt_r2"], ["--name", f"dt_{i}_r2", "--n_outer", "200", "--n_inner", "200", "--workers", str(WORKERS_PER_JOB), "--out_dir", DIRS["dt_r2"]]))
for i in range(10):
    JOBS.append((f"dt_{i}_full", DIRS["dt_full"], ["--name", f"dt_{i}_full", "--n_outer", "200", "--n_inner", "200", "--no_bounds", "--workers", str(WORKERS_PER_JOB), "--out_dir", DIRS["dt_full"]]))
JOBS.append(("dt_0_front", DIRS["dt_r2"], ["--name", "dt_0_front", "--n_outer", "200", "--n_inner", "200", "--workers", str(WORKERS_PER_JOB), "--out_dir", DIRS["dt_r2"]]))
def is_done_200(folder, name):
    for p in glob.glob(os.path.join(folder, f"summary_block_{name}_*.txt")):
        try:
            txt = open(p, encoding="utf-8").read()
            data = json.loads(txt[txt.index("{"):])
            if data.get("config", {}).get("n_outer") == 200 and data.get("config", {}).get("n_inner") == 200:
                return True
        except Exception:
            pass
    return False
def run_job(item):
    name, folder, args = item
    if is_done_200(folder, name):
        print(f"[{name}] SKIP (200x200 already finished)", flush=True)
        return
    print(f"[{name}] START (200x200) -> {folder}", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-u", os.path.join(CODE_DIR, "run_one.py")] + args,
        cwd=CODE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    for line in proc.stdout:
        print(f"[{name}] {line}", end="", flush=True)
    proc.wait()
    print(f"[{name}] {'DONE' if proc.returncode == 0 else 'FAIL'}", flush=True)

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=1) as ex:
        list(ex.map(run_job, JOBS))

    print("\nFINAL VERIFICATION (200x200)", flush=True)
    for name, folder, _ in JOBS:
        ok = is_done_200(folder, name)
        print(f"{name:12s} {'OK' if ok else 'MISSING'}", flush=True)

    zip_path = os.path.join(MEGA, "c103_all_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(RES_DIR):
            for fn in files:
                full = os.path.join(root, fn)
                zf.write(full, os.path.relpath(full, MEGA))
    print(f"\nPackaged all results into {zip_path}", flush=True)

