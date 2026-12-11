"""Speed options against the published path, on real tiles: time per stage, GPU-busy seconds, memory, and how far
each option moves sigma, rho and the direction.

    python validation/speed.py --image IMG.ome.zarr --mask MASK.ome.zarr --origin z,y,x --box 192 \\
        --variants published fold stride4 blend2 grad4 devnoise fast --out speed.json

Every variant runs the same tile (the box at *origin*, its halo read from the volume, mirrored beyond the
faces) with the settings of FibreGraph's maps stage (precision 15 deg, truncate 3, rho_max 16, noise window
32, one pass, sigma integrated, scale window 1) plus the variant's options:

    published  the route before this branch: sigma from its own step, the rho search over the whole block,
               the noise bands unfused, the host noise draw made inside the tile's computation, one thread
    exact      every change that keeps the numbers (to rounding): sigma read off the integrated tensor's
               sums, the rho search only where the core reads it, fused noise-band kernels, the host draw
               made ahead (stream_maps's reader thread does it alongside the GPU; timed apart here)
    stride4    exact + rho search windows on lattices (stride 4)
    blend2/4   exact + integrated tensor windows on lattices (blend_stride 2 / 4)
    grad2/4    exact + large derivative scales on lattices (gradient_stride 2 / 4)
    devnoise   exact + noise layer drawn on the GPU (a different draw)
    bands25/12 exact + 25 / 12 noise bands instead of 50
    fast25/12  fast + 25 / 12 noise bands
    seed1      exact with another seed for the noise draw: the spread of a different draw (the yardstick)
    fast       exact + stride4 + blend2 + grad4 (host noise draw)
    fastdev    fast + devnoise

Times: wall seconds with the GPU synchronised per stage, and GPU-busy seconds (this process's share of the
GPU's active time, from nvidia-smi pmon, summed per second): on a shared GPU the wall time includes the other
jobs; GPU-busy estimates what a dedicated GPU would take. Accuracy: against "published" on the tile's mask
voxels; direction from the eigen-analysis on the GPU for both.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time

import numpy as np

BASE = dict(precision_deg=15.0, truncate=3.0, rho_max=16.0, noise_window=32.0, passes=1, stride=1,
            sigma_rule="integrate", scale_window=1.0)
VARIANTS = {
    "published": {}, "exact": {}, "stride2": {"stride": 2}, "stride4": {"stride": 4},
    "blend2": {"blend_stride": 2}, "blend4": {"blend_stride": 4},
    "grad2": {"gradient_stride": 2}, "grad4": {"gradient_stride": 4},
    "devnoise": {"noise_draw": "device"},
    "fast": {"stride": 4, "blend_stride": 2, "gradient_stride": 4},
    "fastdev": {"stride": 4, "blend_stride": 2, "gradient_stride": 4, "noise_draw": "device"},
    "bands25": {"noise_bands": 25}, "bands12": {"noise_bands": 12},
    "fast25": {"stride": 4, "blend_stride": 2, "gradient_stride": 4, "noise_bands": 25},
    "fast12": {"stride": 4, "blend_stride": 2, "gradient_stride": 4, "noise_bands": 12},
    "seed1": {},
}
#: Variants that change the noise draw's seed (the exact route otherwise): the spread a different draw of
#: the same noise gives, the yardstick for the approximations.
SEEDS = {"seed1": 1}


class Pmon:
    """This process's GPU-busy seconds: nvidia-smi pmon's SM % for our pid, one sample a second."""

    def __init__(self, index):
        self.index, self.pid, self.sm, self.others, self.n = index, os.getpid(), 0.0, [], 0

    def __enter__(self):
        self.p = subprocess.Popen(["nvidia-smi", "pmon", "-i", str(self.index), "-s", "u", "-d", "1"],
                                  stdout=subprocess.PIPE, text=True)

        self.other = 0.0

        def read():
            for line in self.p.stdout:
                f = line.split()
                if len(f) < 4 or f[0].startswith("#"):
                    continue
                v = (float(f[3]) if f[3] != "-" else 0.0) / 100.0
                if f[1] == str(self.pid):
                    self.sm += v
                    self.n += 1
                else:
                    self.other += v
        self.t = threading.Thread(target=read, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *exc):
        time.sleep(1.5)
        self.p.terminate()


_SAVED = {}


def unfused(LN, cp, on):
    """*on*: the noise stage as before this branch (band masks, squares and interpolation unfused; the host
    draw by one thread); off: as now."""
    if not _SAVED:
        _SAVED.update(band=LN._band_field, cell=LN._cell_power, axpy=LN.Upsampler.axpy, white=LN.white_noise)
    if not on:
        LN._band_field, LN._cell_power = _SAVED["band"], _SAVED["cell"]
        LN.Upsampler.axpy, LN.white_noise = _SAVED["axpy"], _SAVED["white"]
        return
    LN._band_field = lambda F, shell, b, pshape, buf: cp.fft.irfftn(F * (shell == b), s=pshape,
                                                                     axes=(0, 1, 2)).astype(cp.float32)
    LN._cell_power = lambda band, c, xp: LN._bsum(band * band, c) / float(c**3)

    def axpy(self, a, fld, acc):
        acc += fld * self(a)
        return acc
    LN.Upsampler.axpy = axpy
    LN.white_noise = lambda origin, shape, workers=1: _SAVED["white"](origin, shape, workers=1)


STATE = {"stage": "other", "peaks": {}}


def profile_hooks(AD, LN, xp, acc):
    """Wraps the stages so each records its synchronised wall time into *acc* (and names the stage running,
    for the memory watcher); returns an undo."""
    names = [(LN.LocalNoise, "__init__", "noise spectrum"), (LN.LocalNoise, "layer", "noise layer"),
             (LN.KMaps, "prepare", "K"), (AD, "rho_map", "rho search"), (AD, "_sigma_step", "sigma step"),
             (AD, "_rho_map_cropped", "rho search"), (AD, "_integrated_blend", "blend (tensor and sigma)")]
    saved = []
    for owner, attr, label in names:
        fn = getattr(owner, attr)
        saved.append((owner, attr, fn))

        def wrap(*a, _fn=fn, _label=label, **k):
            xp.cuda.Device().synchronize()
            prev, STATE["stage"] = STATE["stage"], _label
            t0 = time.time()
            xp.cuda.nvtx.RangePush(_label)
            r = _fn(*a, **k)
            xp.cuda.Device().synchronize()
            xp.cuda.nvtx.RangePop()
            acc[_label] = acc.get(_label, 0.0) + time.time() - t0
            STATE["stage"] = prev
            return r
        setattr(owner, attr, wrap)
    # tile_scales imports rho_map/_sigma_step from the module at call time: the module attributes are enough

    def undo():
        for owner, attr, fn in saved:
            setattr(owner, attr, fn)
    return undo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--mask")
    ap.add_argument("--origin", required=True, help="z,y,x of the box")
    ap.add_argument("--box", type=int, default=192)
    ap.add_argument("--variants", nargs="+", default=["published", "exact", "fast"])
    ap.add_argument("--gpu-index", type=int, default=1, help="nvidia-smi index of the GPU (for pmon)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", default="speed.json")
    ap.add_argument("--leave-gb", type=float, default=6.0,
                    help="GPU memory left free for other jobs: the pool is capped at the free memory less this")
    a = ap.parse_args(argv)

    import cupy as cp

    free = cp.cuda.runtime.memGetInfo()[0]
    cap = int(free - a.leave_gb * 1e9)
    if cap < 2e9:
        raise SystemExit(f"only {free / 1e9:.1f} GB free on the GPU")
    cp.get_default_memory_pool().set_limit(size=cap)
    print(f"pool capped at {cap / 1e9:.1f} GB ({free / 1e9:.1f} GB free)", flush=True)
    import cupyx.scipy.ndimage as cndi
    import zarr

    import adaptivest as ast
    from adaptivest import adaptive as AD
    from adaptivest import local_noise as LN

    img = zarr.open_group(a.image, mode="r")["0"]
    msk = None if a.mask is None else zarr.open_group(a.mask, mode="r")["0"]
    origin = tuple(int(v) for v in a.origin.split(","))
    size = (a.box,) * 3
    sl = tuple(slice(o, o + n) for o, n in zip(origin, size))
    tissue = np.ones(size, bool) if msk is None else np.asarray(msk[sl]) != 0
    out, ref = {"origin": origin, "box": a.box, "tissue_voxels": int(tissue.sum()), "variants": {}}, None
    for name in a.variants:
        for rep in range(a.repeat):
            sc = ast.AdaptiveScales(**{**BASE, **VARIANTS[name]})
            H = sc.halo()
            old = name == "published"
            AD._SIGMA_FROM_BLEND = AD._RHO_CROPPED = AD._LOG_WEIGHTS_FUSED = not old
            LN.SEED = SEEDS.get(name, 0)
            unfused(LN, cp, old)
            pad = AD._read_padded(img, origin, size, H)
            sup = None if msk is None else (AD._read_padded(msk, origin, size, H) != 0).astype(np.float32)
            # the host draw is made ahead, as stream_maps's reader thread does (timed apart: overlapped there)
            th = time.time()
            white = None if (old or sc.noise_draw != "host") else LN.white_noise(
                tuple(o - H for o in origin), LN.padded_shape(pad.shape, sc.noise_window))
            th = time.time() - th
            cp.get_default_memory_pool().free_all_blocks()
            stages = {}
            undo = profile_hooks(AD, LN, cp, stages)
            pool = cp.get_default_memory_pool()
            peak = [0]
            stop = threading.Event()

            STATE["peaks"] = {}

            def watch():
                while not stop.is_set():
                    b = pool.used_bytes()
                    peak[0] = max(peak[0], b)
                    st = STATE["stage"]
                    STATE["peaks"][st] = max(STATE["peaks"].get(st, 0), b)
                    time.sleep(0.01)
            wt = threading.Thread(target=watch, daemon=True)
            wt.start()
            with Pmon(a.gpu_index) as pm:
                t0 = time.time()
                got = {}
                S = AD.adaptive_tensor_block(cp.asarray(pad), sc, gaussian_filter=cndi.gaussian_filter,
                                             tensor_dtype=cp.float32, xp=cp, maps=got, margin=H,
                                             support=None if sup is None else cp.asarray(sup),
                                             origin=tuple(o - H for o in origin), white=white)
                cp.cuda.Device().synchronize()
                t1 = time.time()
                core = tuple(slice(H, H + n) for n in size)
                E = ast.eigen_gpu(cp.ascontiguousarray(S[(slice(None), *core)]))
                cp.cuda.Device().synchronize()
                t2 = time.time()
            stop.set()
            undo()
            reserved = pool.total_bytes()  # the pool's high-water mark since its last release: an upper bound
            res = dict(halo=H, padded=list(pad.shape), host_draw_s=round(th, 2), wall_tensor_s=round(t1 - t0, 2),
                       wall_eigen_s=round(t2 - t1, 3),
                       gpu_busy_s=round(pm.sm, 1), other_jobs_busy_s=round(pm.other, 1), pmon_samples=pm.n, peak_GB=round(peak[0] / 1e9, 2),
                       peak_bytes_per_padded_voxel=round(peak[0] / float(np.prod(pad.shape)), 1),
                       stage_peak_GB={k: round(v / 1e9, 2) for k, v in STATE["peaks"].items()},
                       reserved_GB=round(reserved / 1e9, 2),
                       reserved_bytes_per_padded_voxel=round(reserved / float(np.prod(pad.shape)), 1),
                       core_voxels=int(np.prod(size)), ns_per_core_voxel=round((t2 - t0) / float(np.prod(size)) * 1e9, 1),
                       stages_s={k: round(v, 2) for k, v in stages.items()},
                       when_gmt=time.strftime("%H:%M:%S", time.gmtime()))
            maps = {k: got[k][core].get() for k in ("sigma", "rho", "noise")}
            d = cp.moveaxis(E["direction"], 0, -1).get()
            del S, E, got
            pool.free_all_blocks()
            if ref is None and old:
                ref = dict(maps=maps, d=d)
            elif ref is not None:
                m = tissue & np.isfinite(d).all(-1) & np.isfinite(ref["d"]).all(-1)
                acc = {}
                for k in ("sigma", "rho", "noise"):
                    r = np.abs(maps[k][m] / ref["maps"][k][m] - 1)
                    acc[k] = dict(rel_median=float(np.median(r)), rel_p99=float(np.percentile(r, 99)))
                ang = np.degrees(np.arccos(np.clip(np.abs((d[m] * ref["d"][m]).sum(-1)), 0, 1)))
                acc["dir"] = dict(median_deg=float(np.median(ang)), p99_deg=float(np.percentile(ang, 99)),
                                  over_5deg=float((ang > 5).mean()))
                res["vs_published"] = acc
            key = name if a.repeat == 1 else f"{name}#{rep}"
            out["variants"][key] = res
            print(key, json.dumps(res), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)
    AD._SIGMA_FROM_BLEND = AD._RHO_CROPPED = AD._LOG_WEIGHTS_FUSED = True
    LN.SEED = 0
    unfused(LN, cp, False)
    return out


if __name__ == "__main__":
    main()
