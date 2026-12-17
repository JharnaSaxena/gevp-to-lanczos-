#!/usr/bin/env python3
r"""Fetch the BaSc C103 two-nucleon correlators (arXiv:2505.05547) and repack them in korr's layout.

Self-contained: needs only ``numpy`` and ``h5py`` (``pip install numpy h5py``); korr itself is
not required.

The dataset "LQCD NN S-wave @ SU(3) on C103" (A. Walker-Loud et al., doi:10.13139/OLCF/2568428,
no reuse restrictions) is mirrored at
https://portal.nersc.gov/cfs/m2986/cosmon/nn_c103_2505.05547/ as three two-point files,
``cosmon_c103_r005-8_{nucleon,dineutron_Swave,deuteron_Swave}.hdf5`` (68 MB, 448 MB, 1.34 GB).
Each holds one HDF5 group per (total momentum, irrep[, row]) with ``data`` stored ``(cfg, t)``
for the nucleon and ``(cfg, a, b, t)`` for the NN matrices, and the operator names in the
group's ``op_list`` attribute.  Timeslices 0 and 1 are zeros (not computed); the correlators
are complex with a negligible imaginary part.

This script writes one file, ``c103_nn_swave_2505.05547.h5``, in korr's layout -- batch first,
time, then operator indices, ``(cfg, t, a, b)`` -- which is what ``korr.analysis.spectroscopy``
and the korr tutorials take (tutorial 9 builds the same shape from the NPLQCD file):

.. code-block:: text

    /                            attrs: ensemble, lattice, a_fm, m_pi_MeV, n_cfg, n_t, t_start,
                                        source_url, doi, citation, layout, note, channels
    /nucleon/<P>_<irrep>_<row>   complex128 (1490, 26)         attrs: op_list, momentum, irrep, row
    /nucleon_rowavg/<P>_<irrep>  complex128 (1490, 26)         the irrep rows averaged
    /dineutron/PSQ<d2>_<irrep>   complex128 (1490, 26, n, n)   I=1 (spin singlet); attrs: op_list
    /deuteron/PSQ<d2>_<irrep>    complex128 (1490, 26, n, n)   I=0 (spin triplet); attrs: op_list

Usage::

    python c103_to_korr.py --download        # fetch all three files into ./c103_raw, convert
    python c103_to_korr.py --download --channels nucleon dineutron   # skip the 1.3 GB deuteron file
    python c103_to_korr.py --raw-dir <dir> --out my.h5              # files already downloaded

The output goes next to the raw files unless ``--out`` is given.  Reading it back (real part,
t >= 2, the NN matrix symmetrized, as the korr tutorials do for their own data)::

    import h5py, numpy as np
    from korr.analysis import Config, spectroscopy
    from korr.analysis.preprocess import prepare_2pt

    with h5py.File("c103_nn_swave_2505.05547.h5") as h:
        nucleon = np.real(h["nucleon_rowavg/P000_G1g"][()])[:, 2:]   # (1490, 24)
        block = h["dineutron/PSQ0_A1g"][()]                          # (1490, 26, 6, 6)
    block, _ = prepare_2pt(block, t_slice=(2, 26), real=True, symmetrize=True, unit_normalize=True)
    res_N = spectroscopy(nucleon, Config())    # aM_N = 0.703
    res_NN = spectroscopy(block, Config())     # E_0 = 1.404 = 2 M_N: no bound dineutron

Without korr, the same preprocessing in numpy is ``np.real(block[:, 2:])`` followed by
``0.5 * (b + np.swapaxes(b, -1, -2))``.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
import urllib.request

import h5py
import numpy as np

BASE_URL = "https://portal.nersc.gov/cfs/m2986/cosmon/nn_c103_2505.05547/"
FILES = {
    "nucleon": "cosmon_c103_r005-8_nucleon.hdf5",
    "dineutron": "cosmon_c103_r005-8_dineutron_Swave.hdf5",
    "deuteron": "cosmon_c103_r005-8_deuteron_Swave.hdf5",
}
SIZES = {"nucleon": 71_371_136, "dineutron": 469_870_096, "deuteron": 1_438_091_176}
MD5 = {
    "nucleon": "97687e25280d95ea00f5adb74c725b12",
    "dineutron": "3a0d49124242e1b1e2e676b8753881cc",
    "deuteron": "d8a5f35861af55cabbf034d04e039c3e",
}
OUT_NAME = "c103_nn_swave_2505.05547.h5"

ROOT_ATTRS = {
    "ensemble": "C103 (CLS, N_f=2+1 clover-Wilson, Luescher-Weisz gauge action, periodic)",
    "lattice": "48^3 x 96",
    "a_fm": 0.086,
    "m_pi_MeV": 714.0,
    "m_pi_L": 15.0,
    "n_cfg": 1490,
    "n_t": 26,
    "t_start": 2,
    "sources": "16 time sources per configuration (23840 in total), sLapH N_ev=384",
    "source_url": BASE_URL,
    "doi": "10.13139/OLCF/2568428",
    "citation": (
        "J. Bulava et al. (Baryon Scattering Collaboration), 'Di-nucleons do not form bound "
        "states at heavy pion mass', Phys. Rev. C 113, 024002 (2026), arXiv:2505.05547"
    ),
    "layout": "(cfg, t) for the nucleon, (cfg, t, a, b) for the NN matrices; korr convention",
    "note": (
        "timeslices 0 and 1 are zero in the published files (not computed): start at t=2. "
        "Converted with korr examples/data/c103_to_korr.py; values copied unchanged."
    ),
}


def _md5(path: pathlib.Path) -> str:
    import hashlib

    digest = hashlib.md5()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def download(channel: str, raw_dir: pathlib.Path) -> pathlib.Path:
    """Fetch one published file into ``raw_dir`` (skipped if already there and complete)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / FILES[channel]
    if target.is_file() and target.stat().st_size == SIZES[channel]:
        print(f"{target.name}: already present", file=sys.stderr)
        return target
    url = BASE_URL + FILES[channel]
    print(f"downloading {url} ({SIZES[channel] / 2**20:.0f} MiB)", file=sys.stderr)
    done = 0
    with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
            done += len(block)
            print(
                f"\r  {done / 2**20:7.0f} / {SIZES[channel] / 2**20:.0f} MiB",
                end="",
                file=sys.stderr,
            )
    print(file=sys.stderr)
    if done != SIZES[channel]:
        raise ConnectionError(f"{target.name}: received {done} of {SIZES[channel]} bytes")
    if _md5(target) != MD5[channel]:
        raise ValueError(f"{target.name}: md5 mismatch; delete it and download again")
    return target


def _nucleon_groups(src: h5py.File, out: h5py.File) -> None:
    g = out.create_group("nucleon")
    avg = out.create_group("nucleon_rowavg")
    rows: dict[str, list[np.ndarray]] = {}
    for name in sorted(src):
        m = re.fullmatch(r"(P[m0-9]+)_([A-Za-z0-9]+)_(\d+)", name)
        if m is None:
            raise ValueError(f"unexpected nucleon group {name!r}")
        data = src[name]["data"][()]
        if data.ndim != 2:
            raise ValueError(f"{name}: expected (cfg, t), got {data.shape}")
        d = g.create_dataset(name, data=data)
        d.attrs["op_list"] = [str(s) for s in src[name].attrs["op_list"]]
        d.attrs["momentum"], d.attrs["irrep"] = m.group(1), m.group(2)
        d.attrs["row"] = int(m.group(3))
        rows.setdefault(f"{m.group(1)}_{m.group(2)}", []).append(data)
    for key, arrays in rows.items():
        d = avg.create_dataset(key, data=np.mean(arrays, axis=0))
        d.attrs["n_rows"] = len(arrays)


def _nn_groups(src: h5py.File, out: h5py.File, channel: str) -> None:
    g = out.create_group(channel)
    for name in sorted(src):
        data = src[name]["data"][()]  # (cfg, a, b, t)
        if data.ndim != 4 or data.shape[1] != data.shape[2]:
            raise ValueError(f"{channel}/{name}: expected (cfg, a, b, t), got {data.shape}")
        d = g.create_dataset(name, data=np.ascontiguousarray(np.transpose(data, (0, 3, 1, 2))))
        d.attrs["op_list"] = [str(s) for s in src[name].attrs["op_list"]]
        d.attrs["irrep"] = name.split("_", 1)[1]
        d.attrs["PSQ"] = int(name.split("_", 1)[0][3:])


def convert(raw_dir: pathlib.Path, out: pathlib.Path, channels: list[str]) -> list[str]:
    """Write ``out`` from the published files in ``raw_dir``; returns the channels found."""
    out.parent.mkdir(parents=True, exist_ok=True)
    done = []
    with h5py.File(out, "w") as fo:
        fo.attrs.update(ROOT_ATTRS)
        for channel in channels:
            path = raw_dir / FILES[channel]
            if not path.is_file():
                print(f"skipped {channel}: {path} not found", file=sys.stderr)
                continue
            with h5py.File(path) as fi:
                if channel == "nucleon":
                    _nucleon_groups(fi, fo)
                else:
                    _nn_groups(fi, fo, channel)
            done.append(channel)
        fo.attrs["channels"] = done
    return done


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], epilog=f"See the module docstring: {__file__}"
    )
    p.add_argument(
        "--raw-dir",
        type=pathlib.Path,
        default=pathlib.Path("c103_raw"),
        help="where the published files are (default ./c103_raw)",
    )
    p.add_argument(
        "--download", action="store_true", help="fetch the published files into --raw-dir first"
    )
    p.add_argument(
        "--channels",
        nargs="+",
        choices=list(FILES),
        default=list(FILES),
        help="which files to fetch/convert (default all)",
    )
    p.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help=f"output file (default <raw-dir>/../{OUT_NAME})",
    )
    args = p.parse_args(argv)
    if args.download:
        for channel in args.channels:
            download(channel, args.raw_dir)
    out = args.out if args.out is not None else args.raw_dir.resolve().parent / OUT_NAME
    done = convert(args.raw_dir, out, args.channels)
    if not done:
        sys.exit(f"nothing converted: no published files in {args.raw_dir} (use --download)")
    print(f"wrote {out} ({out.stat().st_size / 2**20:.1f} MiB): {', '.join(done)}")


if __name__ == "__main__":
    main()
