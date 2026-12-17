def check_stability(state_path, n_check=3):
    """Report E_n(m_max), E_n(m_max-1), ..., flag if inconsistent."""
    st = json.load(open(state_path))
    ms = sorted(int(m) for m in st["summary"]["census"].keys())
    tail = ms[-n_check:]
    for n in range(3):
        es = [(m, st["summary"]["E_n"][m-2][f"E_{n}"]) for m in tail
              if f"E_{n}" in st["summary"]["E_n"][m-2]]
        print(f"n={n}: {es}")
        # flag if any pair differs by > 2σ