#!/usr/bin/env python3
"""noise_generator.py — real-data preprocessing + (nested) bootstrap.

One loader for every dataset. Sections V A (data), V B (symmetrisation),
Eq. (100) (normalisation).
"""
import numpy as np
from mpmath import mp


def to_mpmath_correlator(C_np):
    """numpy (Nt, r, r) -> list[mp.matrix] Real by construction"""
    Nt, r, _ = C_np.shape
    return [mp.matrix([[mp.mpf(float(np.real(C_np[t, a, b]))) for b in range(r)]
                       for a in range(r)]) for t in range(Nt)]

def symmetrize(C_mp):
    """Eq. (99): C'_ab(t) = (1/2) Re[C_ab(t) + C_ba(t)].
    Real symmetric, NOT complex Hermitian the a-independence half of the
    Hermitian-subspace filter fails outright otherwise"""
    out = []
    for Ct in C_mp:
        r = Ct.rows
        Cs = mp.matrix(r, r)
        for a in range(r):
            for b in range(r):
                Cs[a, b] = (mp.re(Ct[a, b]) + mp.re(Ct[b, a])) / 2
        out.append(Cs)
    return out

def nested_bootstrap(corr, n_outer=40, n_inner=40, seed=42):
    """Sec VA-VE: outer resample, then inner resample of the outer"""
    rng = np.random.default_rng(seed)
    if corr.ndim == 2:
        corr = corr[:, :, None, None]
    N, T, r, _ = corr.shape
    outer_means = np.empty((n_outer, T, r, r))
    inner_list = []
    for b in range(n_outer):
        idx_outer = rng.integers(0, N, size=N)
        outer_samples = corr[idx_outer]
        outer_means[b] = outer_samples.mean(axis=0)
        idx_inner = rng.integers(0, N, size=(n_inner, N))
        inner_list.append(outer_samples[idx_inner].mean(axis=1))
    return outer_means, inner_list

def load_real_correlator(
    path,
    dataset,
    t_start=0,
    t_stop=96,
    n_ops=None,
    normalize=True,
    normalize_t=0
):
    """
    Load and preprocess correlator data
    Symmetrization follows Eq. (99)
    Normalization follows Eq. (100) when normalize_t=0
    normalize_t can be changed for datasets whose earlier
    time slices are zero padded.
    """
    import h5py
    import numpy as np
    with h5py.File(path, "r") as f:
        if dataset not in f:
            raise KeyError(
                f"{dataset} not found in {path}"
            )
        raw = np.real(f[dataset][()])
    if raw.ndim == 2:
        pass
    elif raw.ndim == 4:
        if raw.shape[-1] == 1 and raw.shape[-2] == 1:
            raw = raw[:, :, 0, 0]
        elif n_ops is not None:
            raw = raw[:, :, :n_ops, :n_ops]
    elif raw.ndim == 6:
        raw = raw[:, :, 0, :, 0, :]
        raw = np.transpose(raw, (0, 3, 1, 2))
        if n_ops is not None:
            if isinstance(n_ops, list):
                # Slice specifically requested operators by index
                idx = np.array(n_ops)
                raw = raw[:, :, idx[:, None], idx] 
            else:
                # Default behavior (take first n_ops)
                raw = raw[:, :, :n_ops, :n_ops]
    else:
        raise ValueError(
            f"{dataset}: unsupported ndim={raw.ndim}, "
            f"shape={raw.shape}"
        )
    if not 0 <= normalize_t < raw.shape[1]:
        raise ValueError("normalize_t outside correlator range")
    # Eq (99) real symmetric correlator
    if raw.ndim == 4:
        raw = 0.5 * (
            raw + np.swapaxes(raw, -1, -2)
        )
    if normalize:
        if raw.ndim == 2:
            c0 = raw[:, normalize_t].mean()
            if abs(c0) < 1e-15:
                raise ValueError(
                    "Scalar normalization reference is zero"
                )
            raw = raw / c0
        else:
            d0 = np.array([
                raw[:, normalize_t, a, a].mean()
                for a in range(raw.shape[2])
            ])
            if np.any(np.abs(d0) < 1e-15):
                raise ValueError(
                    "Block normalization reference is zero"
                )
            norm = np.sqrt(np.outer(d0, d0))
            raw = raw / norm[None, None, :, :]
    return raw[:, t_start:t_stop]
