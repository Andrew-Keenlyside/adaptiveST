"""Cost: halo, memory and speed per 128^3 chunk, and what the speed options change.

    static  numbers that follow from the settings alone, no data: the halo (166 = 94 + 72), the
            blend halo (82), the fixed-scale halo at sigma 1, rho 3 (12), the chunk "auto" picks on
            a 12 GB GPU (128, a 460^3 tile), the grids, and theta from a tracker's tolerance
    chunk   time and peak memory of one chunk (default settings) and of the variants: sigma_rule
            "select" (0.6.1), unfused GPU kernels, stride 2, passes 1; for stride 2 also how far its
            rho map is from stride 1's, in log rho; with --profile-k, the share of the time in K

README claims checked here: "Halo: 166 voxels at the defaults (94 + 72); fixed sigma 1, rho 3 needs
12", "about 100 bytes per voxel of the padded tile; chunk='auto' picks 128 on a 12 GB GPU (460^3
tile, 9.0 GB peak)", "about 95 s per 128^3 chunk on an RTX A2000 (12 GB) with 0.6.1", "About half
is K", "Integrating sigma ... cost about the same overall (within +-20% per dataset)", "Fused GPU
kernels (default) give 1.17x; stride=2 about 1.4x more", "passes=1 ... about 5x faster", "stride=2
... maps within 0.01 in log rho". Times depend on the GPU and on the image (the searches stop
early where they can): run on the hardware and data you want to compare.

    python validation/benchmark.py static
    python validation/benchmark.py chunk --gpu --dataset i74_20um --data i74_20um=/path/20.07um_overview_bm18.ome.zarr \
        --variants default select unfused stride2 passes1 --profile-k

Without --dataset the chunk is a synthetic phantom. Smoke test (CPU, reduced settings):

    python validation/benchmark.py chunk --quick --cpu
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

VARIANTS = {
    "default": {},
    "select": {"sigma_rule": "select"},
    "unfused": {},  # default settings with the fused cupy kernels switched off (GPU only)
    "stride2": {"stride": 2},
    "stride4": {"stride": 4},
    "passes1": {"passes": 1},
}


def cmd_static(args):
    import adaptivest as ast
    from adaptivest.adaptive import BYTES_PER_TILE_VOXEL, MEMORY_FRACTION, chain_halo
    from adaptivest.local_noise import pool_reach
    from adaptivest.tensor import radius

    sc = ast.AdaptiveScales()
    print(f"settings {sc.as_dict()}")
    print(f"halo {sc.halo()} = scale chain {chain_halo(sc.rho_max, sc.truncate, sc.passes)} + noise-window pooling "
          f"{pool_reach(sc.noise_window)}   [README: 166 = 94 + 72]")
    print(f"halo with passes=1: {ast.AdaptiveScales(passes=1).halo()}")
    print(f"blend halo (tensor_from_scales) {ast.blend_halo(sc)}   [README: 82]")
    print(f"fixed sigma 1, rho 3, truncate 3: {radius(1.0, 3) + radius(3.0, 3)} voxels   [README: 12]")
    print(f"rho grid {[round(r, 3) for r in sc.rho_grid]}")
    print(f"sigma grid {[round(s, 3) for s in sc.sigma_grid]}")
    gb = args.free_gb
    tile = int((MEMORY_FRACTION * gb * 1e9 / BYTES_PER_TILE_VOXEL) ** (1 / 3))
    chunk = max(32, (tile - 2 * sc.halo()) // 32 * 32)
    t = chunk + 2 * sc.halo()
    print(f"chunk='auto' with {gb:g} GB free: chunk {chunk} (tile {t}^3, planned peak {t ** 3 * BYTES_PER_TILE_VOXEL / 1e9:.1f} GB = "
          f"{t ** 3 * BYTES_PER_TILE_VOXEL / 2 ** 30:.2f} GiB at {BYTES_PER_TILE_VOXEL} B/voxel)   [README: 128 on a 12 GB GPU, 460^3 tile, 9.0 GB peak]")
    alpha, p = 40.0, 0.05
    print(f"theta from a tracker's tolerance: alpha {alpha:g} deg, p {p:g} -> theta = alpha / sqrt(2 ln(1/p)) = "
          f"{alpha / math.sqrt(2 * math.log(1 / p)):.1f} deg   [README: about 16]")


class Peak:
    """Peak bytes in use while a block runs: cupy's pool (polled) on the GPU, tracemalloc on the CPU."""

    def __init__(self, xp):
        self.xp, self.peak = xp, 0

    def __enter__(self):
        if self.xp is np:
            tracemalloc.start()
        else:
            pool = self.xp.get_default_memory_pool()
            pool.free_all_blocks()
            base = pool.used_bytes()
            self.stop = threading.Event()

            def poll():
                while not self.stop.is_set():
                    self.peak = max(self.peak, pool.used_bytes() - base)
                    time.sleep(0.002)

            self.th = threading.Thread(target=poll, daemon=True)
            self.th.start()
        return self

    def __exit__(self, *exc):
        if self.xp is np:
            self.peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        else:
            self.xp.cuda.Device().synchronize()
            self.stop.set()
            self.th.join()
        return False


def set_fused(on: bool):
    import adaptivest.adaptive as A
    import adaptivest.local_noise as L

    orig = A.__dict__.setdefault("_fused_orig", A._fused)
    f = orig if on else (lambda xp: False)
    A._fused = f
    L._fused = f


def profile_k(on: bool, xp, acc):
    """Wrap the K stages (KMaps construction, prepare, at) with synchronised timers."""
    import adaptivest.local_noise as L

    if not hasattr(L.KMaps, "_orig"):
        L.KMaps._orig = {n: getattr(L.KMaps, n) for n in ("__init__", "prepare", "at")}
    for name, fn in L.KMaps._orig.items():
        if not on:
            setattr(L.KMaps, name, fn)
            continue

        def wrap(fn=fn):
            def w(*a, **k):
                if xp is not np:
                    xp.cuda.Device().synchronize()
                t = time.perf_counter()
                try:
                    return fn(*a, **k)
                finally:
                    if xp is not np:
                        xp.cuda.Device().synchronize()
                    acc[0] += time.perf_counter() - t
            return w

        setattr(L.KMaps, name, wrap())


def cmd_chunk(args):
    import adaptivest as ast
    from adaptivest.adaptive import _free, adaptive_tensor_block

    xp, gf = C.setup_backend(args)
    base = {}
    if args.quick:
        base = dict(rho_max=8.0, noise_window=64.0)
        args.core = args.core or 32
        args.variants = args.variants or ["default", "select", "stride2", "passes1"]
    core_n = args.core or 128
    variants = args.variants or ["default"]
    if xp is np and "unfused" in variants:
        C.log("unfused: the CPU path has no fused kernels - skipped")
        variants = [v for v in variants if v != "unfused"]
    # One block read with the largest halo of the variants (stride adds to it, passes 1 takes from it);
    # each variant reads its own halo from the block's centre.
    H0 = max(ast.AdaptiveScales(**{**base, **VARIANTS[v]}).halo() for v in variants)
    n = core_n + 2 * H0
    if args.dataset:
        cfg = C.load_datasets()
        paths = C.parse_data_args(args.data)
        src = C.open_dataset(args.dataset, paths[args.dataset], cfg)
        centre = C.parse_zyx(args.centre) if args.centre else tuple(cfg[args.dataset]["cores"][args.core_name])
        big, _ = src.cube(centre, n)
        what = f"{args.dataset} core {centre}"
    else:
        rng = np.random.default_rng(0)
        _, e1, e2 = C.random_frame(rng)
        big = C.line_pair_phantom(n, 3.0, e1, e2, rng.uniform(0, 1, 2), np) + 0.5 * rng.standard_normal((n,) * 3).astype(np.float32)
        what = "synthetic line-pair phantom (d 3, noise 0.5)"
    C.log(C.versions(), "device", C.device_name(xp))
    C.log(f"chunk {core_n}^3 of {what}")
    res = {}
    for v in variants:
        sc = ast.AdaptiveScales(**{**base, **VARIANTS[v]})
        H = sc.halo()
        off = H0 - H
        pad_h = big[off:off + core_n + 2 * H, off:off + core_n + 2 * H, off:off + core_n + 2 * H]
        set_fused(v != "unfused")
        kacc = [0.0]
        profile_k(args.profile_k and v == "default", xp, kacc)
        if args.warmup and xp is not np:  # compile the kernels outside the timing
            w = xp.asarray(pad_h[: 2 * H + 32, : 2 * H + 32, : 2 * H + 32])
            adaptive_tensor_block(w, sc, gaussian_filter=gf, tensor_dtype=xp.float32, xp=xp, margin=H)
            del w
            _free(xp)
            kacc[0] = 0.0
        maps = {}
        with Peak(xp) as pk:
            t = time.perf_counter()
            pad = xp.asarray(pad_h)
            adaptive_tensor_block(pad, sc, gaussian_filter=gf, tensor_dtype=xp.float32, xp=xp, maps=maps, margin=H)
            if xp is not np:
                xp.cuda.Device().synchronize()
            dt = time.perf_counter() - t
        rho = C.to_host(maps["rho"][(slice(H, H + core_n),) * 3])
        res[v] = dict(seconds=dt, peak=pk.peak, tile=pad.shape[0], rho=rho, k=kacc[0])
        del pad, maps
        _free(xp)
        if v.startswith("stride"):
            # The map comparison needs the same tile: a tile of another size has another noise draw
            # (and another noise-cell grid), which moves rho by more than the stride does. So stride 1
            # is run again, untimed, on this variant's block and margin.
            ref = {}
            adaptive_tensor_block(xp.asarray(pad_h), ast.AdaptiveScales(**base), gaussian_filter=gf,
                                  tensor_dtype=xp.float32, xp=xp, maps=ref, margin=H)
            res[v]["rho_ref"] = C.to_host(ref["rho"][(slice(H, H + core_n),) * 3])
            del ref
            _free(xp)
        msg = (f"{v:8s} {dt:8.1f} s   tile {res[v]['tile']}^3   peak {pk.peak / 1e9:.2f} GB = "
               f"{pk.peak / res[v]['tile'] ** 3:.0f} B/padded voxel")
        if args.profile_k and v == "default":
            msg += f"   K {kacc[0]:.1f} s ({100 * kacc[0] / dt:.0f}%)"
        C.log(msg)
    set_fused(True)
    profile_k(False, xp, [0.0])
    if "default" in res:
        d = res["default"]
        print("\nagainst default:")
        for v, r in res.items():
            if v == "default":
                continue
            line = f"  {v:8s} {d['seconds'] / r['seconds']:.2f}x faster"
            if v.startswith("stride"):
                dl = np.abs(np.log(r["rho"]) - np.log(r["rho_ref"]))
                line += (f"; |log rho - log rho(stride 1, same tile)|: median {np.nanmedian(dl):.4f}, "
                         f"p99 {np.nanpercentile(dl, 99):.4f}, max {np.nanmax(dl):.4f}")
            print(line)
        print("  [README: select ~1x (within +-20%); unfused 1/1.17x; stride2 ~1.4x; passes1 ~5x; stride maps within 0.01 in log rho]")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("static")
    q.add_argument("--free-gb", type=float, default=12.0, help="free device memory for chunk='auto' (default 12)")
    q.set_defaults(func=cmd_static)
    q = sub.add_parser("chunk")
    q.add_argument("--dataset")
    q.add_argument("--data", action="append")
    q.add_argument("--core-name", default="convergence")
    q.add_argument("--centre")
    q.add_argument("--core", type=int, help="chunk side (default 128)")
    q.add_argument("--variants", nargs="+", choices=list(VARIANTS))
    q.add_argument("--profile-k", action="store_true")
    q.add_argument("--warmup", action="store_true", help="compile the GPU kernels on a small block first")
    q.add_argument("--quick", action="store_true", help="core 32, rho_max 8, noise window 64, four variants")
    C.add_backend_args(q)
    q.set_defaults(func=cmd_chunk)
    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
