"""The local noise estimate against an independent noise reference: the embedding medium around a brain.

README claim (Method, "The local noise and K"): against LADAF-2021-17's medium the estimate reads
0.88-0.98 of the true gradient noise in pure medium, within about 5% above 0.55 cycles/voxel, and
2.6x too high in dense deep grey matter.

RECONSTRUCTION. The script that produced those numbers (21 Nov 2026, adaptiveST 0.2.1) was not kept,
and the windows it used were not recorded. This script re-implements the comparison as the README
and the 0.2 / 0.2.1 commit messages describe it, with the current package's noise model
(`adaptivest.local_noise.LocalNoise`, which has not changed since 0.2.1 except for the optional
positioned draw), on windows you choose:

- the reference spectrum M(k): the band powers of a window of pure medium, which holds noise only;
- in that medium window: the estimated over the true gradient noise power at sigma 0.5,
  sum_k w(k) Pn(k) / sum_k w(k) Pt(k), with w(k) = (2 pi k)^2 exp(-(2 pi k 0.5)^2) the gradient
  filter's power gain (the package's own `share` weights), Pn the estimated noise and Pt the total
  band power, averaged over the core's cells;
- in each tissue window: the reference scaled to the window's own power above 0.55 cycles/voxel,
  where tissue has no signal left, R(k) = M(k) * sum_{k>0.55} Pt / sum_{k>0.55} M; then the
  estimate's ratio to it band by band above 0.55 cycles/voxel, and at sigma 0.5 over all bands,
  sum w Pn / sum w R.

    python validation/noise_reference.py --data ladaf_23um=/path/to/LADAF-2021-17 \
        --medium z,y,x --tissue z,y,x [--tissue z,y,x ...] [--gpu]

The data should be the public 23.42 um scan (Human Organ Atlas, DOI 10.15151/ESRF-DC-1773964905),
read at full bit depth; in the 8-bit local export the medium is mostly clipped at 0 (see
datasets.toml). Windows: a core of --core voxels (default 64) read with the package halo (166)
around it.

Smoke test without data (synthetic medium and texture, CPU, about 10 s; the numbers only show the
script runs, the synthetic texture is not the brain's):

    python validation/noise_reference.py --quick --cpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

HIGH = 0.55  # cycles/voxel: tissue has no signal left above this


def band_powers(tile, sc, gf, xp, core, margin):
    """(kmid, Pn, Pt): the noise model's estimated noise and total band powers, averaged over the cells of
    the core ``[margin, margin + core)^3`` of *tile*."""
    from adaptivest.local_noise import LocalNoise

    ln = LocalNoise(xp.asarray(tile, dtype=xp.float32), sc.rho_max, sc.noise_window, gf, xp)
    c = ln.c
    lo, hi = margin // c, -(-(margin + core) // c)
    sl = (slice(None),) + (slice(lo, hi),) * 3
    nb = ln.nb
    Pn = C.to_host(ln.Pn[sl]).reshape(nb, -1).mean(1).astype(np.float64)
    Pt = C.to_host(ln.Pt[sl]).reshape(nb, -1).mean(1).astype(np.float64)
    return np.asarray(ln.kmid, dtype=np.float64), Pn, Pt


def gradient_weight(k, sigma0=0.5):
    return (2 * np.pi * k) ** 2 * np.exp(-((2 * np.pi * k * sigma0) ** 2))


def coloured_noise(n, rng):
    """Unit-variance noise with a smooth, falling spectrum (white noise plus a blurred copy)."""
    from scipy.ndimage import gaussian_filter

    w = rng.standard_normal((n, n, n)).astype(np.float32)
    v = 0.5 * w + 2.0 * gaussian_filter(w, 0.8)
    return (v / v.std()).astype(np.float32)


def texture(n, rng, density=0.004, radius=2.0):
    """Dense isotropic texture: random Gaussian blobs of s.d. *radius*."""
    from scipy.ndimage import gaussian_filter

    spikes = (rng.random((n, n, n)) < density).astype(np.float32)
    t = gaussian_filter(spikes, radius)
    return (t / t.std()).astype(np.float32)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", action="append", help="ladaf_23um=PATH (or another datasets.toml key)")
    p.add_argument("--dataset", default="ladaf_23um")
    p.add_argument("--medium", help="z,y,x of a pure-medium core")
    p.add_argument("--tissue", action="append", help="z,y,x of a tissue core (repeatable)")
    p.add_argument("--core", type=int, default=64)
    p.add_argument("--rho-max", type=float)
    p.add_argument("--noise-window", type=float)
    p.add_argument("--quick", action="store_true", help="synthetic medium and texture, reduced settings")
    C.add_backend_args(p)
    a = p.parse_args(argv)

    from adaptivest import AdaptiveScales

    xp, gf = C.setup_backend(a)
    kw = {}
    if a.quick:
        kw = dict(rho_max=8.0, noise_window=64.0)
        a.core = min(a.core, 32)
    if a.rho_max:
        kw["rho_max"] = a.rho_max
    if a.noise_window:
        kw["noise_window"] = a.noise_window
    sc = AdaptiveScales(**kw)
    margin = sc.halo()
    n = a.core + 2 * margin
    C.log(C.versions(), "device", C.device_name(xp), "settings", sc.as_dict(), "window", n, "core", a.core)

    if a.quick:
        rng = np.random.default_rng(0)
        level = 0.3
        windows = {"medium (synthetic noise)": level * coloured_noise(n, rng) + 100.0,
                   "texture + the same noise": texture(n, rng) + level * coloured_noise(n, rng) + 100.0}
    else:
        paths = C.parse_data_args(a.data)
        if a.dataset not in paths or not a.medium or not a.tissue:
            sys.exit("give --data KEY=PATH, --medium z,y,x and at least one --tissue z,y,x (or --quick)")
        src = C.open_dataset(a.dataset, paths[a.dataset])
        windows = {}
        for name, centre in [("medium", a.medium)] + [(f"tissue {t}", t) for t in a.tissue]:
            cube, _ = src.cube(C.parse_zyx(centre), n)
            if name == "medium":
                lo, hi = cube.min(), cube.max()
                clip = float(np.mean((cube == lo) | (cube == hi)))
                C.log(f"medium core: {100 * clip:.1f}% of voxels at the window's min or max (clipping)")
            windows[name] = cube

    spectra = {name: band_powers(v, sc, gf, xp, a.core, margin) for name, v in windows.items()}
    names = list(spectra)
    k, Pn_m, M = spectra[names[0]]
    w = gradient_weight(k)
    hi = k > HIGH
    print(f"\nbands: {len(k)}, {hi.sum()} above {HIGH} cycles/voxel")
    print(f"\n{names[0]} (the reference):")
    print(f"  estimated / true gradient noise at sigma 0.5: {np.sum(w * Pn_m) / np.sum(w * M):.3f}   [README: 0.88-0.98]")
    r = Pn_m[hi] / M[hi]
    print(f"  estimated / true band power above {HIGH} c/v: {r.min():.3f}-{r.max():.3f} (median {np.median(r):.3f})")
    for name in names[1:]:
        _, Pn, Pt = spectra[name]
        R = M * (Pt[hi].sum() / M[hi].sum())
        rb = Pn[hi] / R[hi]
        print(f"\n{name}:")
        print(f"  estimate / reference above {HIGH} c/v, band by band: {rb.min():.3f}-{rb.max():.3f} "
              f"(median {np.median(rb):.3f})   [README: within about 5%]")
        print(f"  estimate / reference, gradient noise at sigma 0.5: {np.sum(w * Pn) / np.sum(w * R):.2f}   "
              f"[README: 2.6 in dense deep grey matter]")
        print(f"  noise share of the gradient power (package's maps['noise']): {np.sum(w * Pn) / np.sum(w * Pt):.3f}")


if __name__ == "__main__":
    main()
