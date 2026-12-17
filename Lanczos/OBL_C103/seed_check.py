# Run three seeds and compare E_0 across the resulting state files.
for seed in [42, 43, 44]:
    subprocess.run(["python", "run_one.py", "--name", "c103_dd",
                    "--seed", str(seed)])