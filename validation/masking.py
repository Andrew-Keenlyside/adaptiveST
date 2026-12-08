"""Masking: the adaptive tensor with and without a white-matter mask, against the distance to the mask's edge.

README claim (Masking): "On I74 at 20 um, more than 40 voxels inside a white-matter mask nothing
changes; within 5 voxels of its edge an unmasked tensor follows the edge's contrast (direction 6 deg
away, median)." The earlier README (0.2-0.6) gave the details: a sagittal 128^3 core of I74 at 20 um
on the edge of the internal capsule; mask = intensity smoothed at 3 voxels, above its Otsu threshold;
more than 40 voxels in, rho 4.2 in both and the direction moves 0.0 deg (median; 0.1 at the 90th
percentile); within 5 voxels of the edge rho 7.8 unmasked against 13.1 masked, direction 6.0 deg
away (median; 26 at the 90th percentile).

RECONSTRUCTION. The script and the core's position were not kept (the numbers date from adaptiveST
0.2.x, 21 Nov 2026; the README text was not rerun since). This script repeats the comparison on a
core you choose, with the current package: one tile (core + halo of real image), computed as
`adaptive_structure_tensor(..., mask=...)` computes a chunk, and the same tile without the mask.

    python validation/masking.py --dataset i74_20um --data i74_20um=/path/20.07um_overview_bm18.ome.zarr \
        --centre z,y,x [--gpu]

Smoke test without data (a fibre region beside a bright slab, CPU, reduced settings):

    python validation/masking.py --quick --cpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402


def otsu(values, bins=256):
    h, edges = np.histogram(values, bins=bins)
    mids = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * mids) / np.maximum(w0, 1)
    m1 = (np.sum(h * mids) - np.cumsum(h * mids)) / np.maximum(w1, 1)
    return float(mids[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def synthetic(n, seed=0):
    """Fibres (d 3, contrast 1, noise 0.4) in x < n/2 + 0.3 (y - n/2); a bright flat slab (+3) beyond."""
    rng = np.random.default_rng(seed)
    _, e1, e2 = C.random_frame(rng)
    v = C.line_pair_phantom(n, 3.0, e1, e2, rng.uniform(0, 1, 2), np)
    y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    out = (x > n / 2 + 0.3 * (y - n / 2))[None].repeat(n, 0)
    v = np.where(out, 9.0, v + 2.0).astype(np.float32)  # fibres brighter than the slab outside
    return (v + 0.4 * rng.standard_normal(v.shape)).astype(np.float32)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="i74_20um")
    p.add_argument("--data", action="append")
    p.add_argument("--centre", help="z,y,x of the core")
    p.add_argument("--core", type=int, default=128)
    p.add_argument("--smooth", type=float, default=3.0, help="smoothing before the Otsu threshold (voxels)")
    p.add_argument("--quick", action="store_true")
    C.add_backend_args(p)
    a = p.parse_args(argv)

    from scipy import ndimage as ndi

    import adaptivest as ast
    from adaptivest.adaptive import _free, adaptive_tensor_block

    xp, gf = C.setup_backend(a)
    sc = ast.AdaptiveScales(rho_max=8.0, noise_window=64.0) if a.quick else ast.AdaptiveScales()
    core_n = 48 if a.quick else a.core
    H = sc.halo()
    n = core_n + 2 * H
    if a.quick:
        tile = synthetic(n)
    else:
        paths = C.parse_data_args(a.data)
        if a.dataset not in paths or not a.centre:
            sys.exit("give --data KEY=PATH and --centre z,y,x (or --quick)")
        tile, _ = C.open_dataset(a.dataset, paths[a.dataset]).cube(C.parse_zyx(a.centre), n)
    sm = ndi.gaussian_filter(tile, a.smooth)
    thr = otsu(sm[::2, ::2, ::2].ravel())
    mask = sm > thr
    C.log(C.versions(), "device", C.device_name(xp), "settings", sc.as_dict(), "tile", n, "Otsu threshold", round(thr, 2))
    core = (slice(H, H + core_n),) * 3
    out = {}
    for name, support in (("unmasked", None), ("masked", mask.astype(np.float32))):
        maps = {}
        S = adaptive_tensor_block(xp.asarray(tile), sc, gaussian_filter=gf, tensor_dtype=xp.float32, xp=xp, maps=maps,
                                  margin=H, support=None if support is None else xp.asarray(support))
        out[name] = dict(dir=ast.eigen(C.to_host(S[(slice(None),) + core]))["direction"],
                         rho=C.to_host(maps["rho"][core]))
        del S, maps
        _free(xp)
    inside = ndi.distance_transform_edt(mask)[core]
    keep = mask[core]
    ang = C.pairwise_angle_deg(out["unmasked"]["dir"], out["masked"]["dir"]).reshape(inside.shape)
    print(f"\ncore {core_n}^3, {100 * keep.mean():.0f}% inside the mask")
    print(f"{'zone (distance inside the mask)':34s} {'voxels':>8s} {'rho unmasked':>13s} {'rho masked':>11s} "
          f"{'angle median':>13s} {'p90':>6s}")
    for lab, sel in (("more than 40 voxels", keep & (inside > 40)), ("20-40", keep & (inside > 20) & (inside <= 40)),
                     ("5-20", keep & (inside > 5) & (inside <= 20)), ("within 5 voxels", keep & (inside <= 5))):
        if sel.sum() == 0:
            print(f"{lab:34s} {0:8d}")
            continue
        print(f"{lab:34s} {int(sel.sum()):8d} {np.nanmedian(out['unmasked']['rho'][sel]):13.2f} "
              f"{np.nanmedian(out['masked']['rho'][sel]):11.2f} {np.nanmedian(ang[sel]):12.2f}° {np.nanpercentile(ang[sel], 90):5.1f}°")
    print("[README: > 40 voxels in: rho 4.2 in both, 0.0 deg (0.1 at p90); within 5: rho 7.8 vs 13.1, 6.0 deg (26 at p90)]")


if __name__ == "__main__":
    main()
