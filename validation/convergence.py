"""Convergence of the scale passes: how far each further rho pass and sigma pass moves the directions.

The scale chain alternates rho(x) at the current sigma(x) and sigma(x) over the current rho(x):

    A0 = (0.5, rho0) -> B0 = (sigma0, rho0) -> A1 = (sigma0, rho1) -> B1 = (sigma1, rho1) -> ...

Each step changes one map. The tensor is blended at both states and the angle between the two
directions is taken at every core voxel (chord form, float64). sigma update n is A(n-1) -> B(n-1);
rho update n is B(n-1) -> An. The default (passes=2) computes A1. The README's panels h-j and its
convergence paragraph come from three 128^3 cores with 192 voxels of image around them, 6
iterations, adaptiveST 0.6.0 (sigma selected; the code is identical to 0.6.1 and to
`sigma_rule="select"` here).

    run      one core: the chain, the angles, the per-pass maps (JSON + NPZ)
    summary  the README's numbers from the JSONs
    plot     panels h-j

Reproduce the README (about 15 min per core on an RTX A6000; 512^3 tiles):

    python validation/convergence.py run --dataset macaque_7um --data macaque_7um=/path/7um.ome.zarr \
        --name macaque_stn_7um --out runs/convergence
    python validation/convergence.py run --dataset mouse_1p7um --data mouse_1p7um=/path/1.7um.ome.zarr \
        --name mouse_stn_1p7um --out runs/convergence
    python validation/convergence.py run --dataset i74_20um --data i74_20um=/path/20.07um_overview_bm18.ome.zarr \
        --name human_i74_deep_20um --out runs/convergence
    python validation/convergence.py summary runs/convergence/*.json
    python validation/convergence.py plot runs/convergence/*.json --out runs/convergence.png

The README's own JSONs are in validation/reference/convergence/:

    python validation/convergence.py summary validation/reference/convergence/*.json

Smoke test on a synthetic phantom (CPU, a few minutes; reduced settings, not the README's):

    python validation/convergence.py run --quick --cpu --out /tmp/conv_quick
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

ORDER = ("macaque_stn_7um", "mouse_stn_1p7um", "human_i74_deep_20um")


def synthetic_tile(n, seed=0):
    """A stand-in volume: a line-pair phantom (d 3, random direction) in noise of s.d. 0.5."""
    rng = np.random.default_rng(seed)
    u, e1, e2 = C.random_frame(rng)
    v = C.line_pair_phantom(n, 3.0, e1, e2, rng.uniform(0, 1, 2), np)
    return (v + 0.5 * rng.standard_normal(v.shape).astype(np.float32)).astype(np.float32), u


def cmd_run(args):
    import adaptivest
    from adaptivest import AdaptiveScales
    from adaptivest.adaptive import SIGMA0, _free, blend_halo, scale_maps, tensor_from_scales
    from adaptivest.local_noise import KMaps, LocalNoise

    if args.quick:
        args.synthetic = True
        args.core = args.core or 32
        args.context = args.context or 64
        args.iterations = args.iterations or 3
        args.rho_max = args.rho_max or 8.0
        args.noise_window = args.noise_window or 64.0
    core_n = args.core or 128
    context = args.context or 192
    n_iter = args.iterations or 6
    xp, gf = C.setup_backend(args)
    kw = dict(sigma_rule=args.sigma_rule)
    if args.rho_max:
        kw["rho_max"] = args.rho_max
    if args.noise_window:
        kw["noise_window"] = args.noise_window
    sc = AdaptiveScales(**kw)
    n = core_n + 2 * context
    if args.synthetic:
        tile_h, _ = synthetic_tile(n)
        start, label, name = [0, 0, 0], "synthetic line-pair phantom", args.name or "synthetic"
    else:
        cfg = C.load_datasets()
        paths = C.parse_data_args(args.data)
        if args.dataset not in paths:
            sys.exit(f"give --data {args.dataset}=PATH")
        src = C.open_dataset(args.dataset, paths[args.dataset], cfg)
        centre = C.parse_zyx(args.centre) if args.centre else tuple(cfg[args.dataset]["cores"][args.core_name])
        tile_h, start = src.cube(centre, n)
        label, name = cfg[args.dataset]["label"], args.name or f"{args.dataset}_{args.core_name}"
    C.log(name, C.versions(), "device", C.device_name(xp))
    C.log("tile", tile_h.shape, "start", list(start), "settings", sc.as_dict())
    tile = xp.asarray(tile_h)

    # The noise and K over the whole tile, as tile_scales does (no pooling margin: K reads edge cells).
    t0 = time.time()
    ln = LocalNoise(tile, sc.rho_max, sc.noise_window, gf, xp)  # one draw per tile, as 0.6.0-0.7.0
    noisy = tile + ln.layer()
    del ln
    km = KMaps(tile, noisy, None, sc, gf, xp)
    del noisy
    _free(xp)
    full = tuple(slice(0, m) for m in tile.shape)

    def kmap(s, k, km=km):
        return km.at(s, k, full)

    trace = []
    scale_maps(tile, sc, gf, xp, kmap=kmap, iterations=n_iter, trace=trace)
    C.log("scale chain", n_iter, "iterations", f"{time.time() - t0:.0f} s")
    del kmap, km
    _free(xp)

    H = blend_halo(sc)
    lo, hi = context - H, context + core_n + H
    blk = tile[lo:hi, lo:hi, lo:hi]
    core = (slice(context, context + core_n),) * 3
    sig = [s for s, _ in trace]
    rho = [r for _, r in trace]
    states = [("A0", xp.full_like(rho[0], SIGMA0), rho[0])]
    for k in range(n_iter + 1):
        states.append((f"B{k}", sig[k], rho[k]))
        if k < n_iter:
            states.append((f"A{k + 1}", sig[k], rho[k + 1]))

    def direction(s, r):
        S = tensor_from_scales(blk, s[core], r[core], sc, gaussian_filter=gf, tensor_dtype=xp.float32,
                               xp=xp, margin=H)[(slice(None),) + (slice(H, H + core_n),) * 3]
        return adaptivest.eigen(C.to_host(S))["direction"]

    img_core = tile_h[core]
    steps, prev = [], None
    for lab, s, r in states:
        d = direction(s, r)
        if prev is not None:
            plab, ps, pr, pd = prev
            which = "sigma" if lab.startswith("B") else "rho"
            k = int(lab[1:]) + (1 if which == "sigma" else 0)
            ang = C.pairwise_angle_deg(d, pd)
            ok = np.isfinite(ang) & (img_core.ravel() > 0)
            ang = ang[ok]
            changed = C.to_host((s if which == "sigma" else r)[core])
            before = C.to_host((ps if which == "sigma" else pr)[core])
            dl = np.abs(np.log(changed) - np.log(before))
            rec = dict(update=which, n=k, frm=plab, to=lab, voxels=int(ok.sum()),
                       median_deg=float(np.median(ang)), mean_deg=float(ang.mean()),
                       p90_deg=float(np.percentile(ang, 90)), p99_deg=float(np.percentile(ang, 99)),
                       max_deg=float(ang.max()), frac_over_1deg=float((ang > 1).mean()),
                       map_median_abs_dlog=float(np.nanmedian(dl)), map_p90_abs_dlog=float(np.nanpercentile(dl, 90)),
                       map_frac_changed_1pct=float(np.nanmean(dl > 0.01)))
            steps.append(rec)
            C.log(f"{which:5s} update {k}: {plab}->{lab}  median {rec['median_deg']:.4f} deg  "
                  f"p90 {rec['p90_deg']:.4f}  over 1 deg {100 * rec['frac_over_1deg']:.2f}%")
        prev = (lab, s, r, d)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}_maps.npz", image=img_core,
                        sigma=np.stack([C.to_host(x[core]) for x in sig]), rho=np.stack([C.to_host(x[core]) for x in rho]))
    summ = dict(name=name, label=label, start_zyx=[int(v) for v in start], core=core_n, context=context,
                iterations=n_iter, settings=sc.as_dict(), adaptivest=adaptivest.__version__,
                device=C.device_name(xp),
                sigma_core_median=[float(np.median(C.to_host(s[core]))) for s in sig],
                rho_core_median=[float(np.median(C.to_host(r[core]))) for r in rho], steps=steps)
    C.write_json(out / f"{name}.json", summ)
    C.log("written", out / f"{name}.json")


def load_runs(paths):
    runs = [json.load(open(p)) for p in paths]
    key = {n: i for i, n in enumerate(ORDER)}
    return sorted(runs, key=lambda r: key.get(r["name"], 99))


def cmd_summary(args):
    runs = load_runs(args.jsons)

    def step(r, upd, n):
        return next((s for s in r["steps"] if s["update"] == upd and s["n"] == n), None)

    print(f"{'core':24s} {'sigma 1':>9s} {'rho 1':>9s} {'max later':>10s}   (median angle, deg)")
    for r in runs:
        later = [s["median_deg"] for s in r["steps"] if s["n"] >= 2]
        print(f"{r['name']:24s} {step(r, 'sigma', 1)['median_deg']:9.3f} {step(r, 'rho', 1)['median_deg']:9.3f} "
              f"{max(later):10.4f}")
    s1 = [step(r, "sigma", 1)["median_deg"] for r in runs]
    r1 = [step(r, "rho", 1)["median_deg"] for r in runs]
    later = [s["median_deg"] for r in runs for s in r["steps"] if s["n"] >= 2]
    print(f"\nfirst sigma update: median {min(s1):.2f}-{max(s1):.2f} deg   [README: 3-4]")
    print(f"first rho update:   median {min(r1):.2f}-{max(r1):.2f} deg   [README: 0.5-1.4]")
    print(f"every later update: median at most {max(later):.4f} deg   [README: under 0.03]")
    print("\nfactor between the first and the second update of each map [README: about 50-100 times less per pass]:")
    for r in runs:
        parts = []
        for upd in ("sigma", "rho"):
            a, b = step(r, upd, 1), step(r, upd, 2)
            if a and b:
                parts.append(f"{upd} median {a['median_deg'] / max(b['median_deg'], 1e-12):.0f}x, "
                             f"p90 {a['p90_deg'] / max(b['p90_deg'], 1e-12):.0f}x")
        print(f"  {r['name']:24s} " + "; ".join(parts))
    print("\nshare of core voxels moved by more than 1 deg, last pass of each map "
          "[README: on I74, 0.4% keep moving by more than 1 deg per pass]:")
    for r in runs:
        last = {u: max((s for s in r["steps"] if s["update"] == u), key=lambda s: s["n"]) for u in ("sigma", "rho")}
        print(f"  {r['name']:24s} sigma {100 * last['sigma']['frac_over_1deg']:.2f}%  rho {100 * last['rho']['frac_over_1deg']:.2f}%")
    print("\ncore median of rho after each pass (an alternation between two states shows as a 2-cycle):")
    for r in runs:
        rm = r["rho_core_median"]
        print(f"  {r['name']:24s} " + " ".join(f"{v:.3f}" for v in rm))


def cmd_plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    runs = load_runs(args.jsons)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    draw_panels(axes, runs)
    handles = [Line2D([], [], color=c, lw=1.6, label=r["label"]) for r, c in zip(runs, COLOURS)]
    handles += [Line2D([], [], color=MUTED, lw=1.6, marker="o", ms=4, label="ρ update"),
                Line2D([], [], color=MUTED, lw=1.6, ls="--", marker="o", ms=4, markerfacecolor="white", label="σ update")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(args.out, dpi=150)
    C.log("written", args.out)


COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MUTED, GRID = "#52514e", "#e8e7e3"
FLOOR = 1e-6  # degrees; exact zeros (maps unchanged) are drawn here
STATS = (("median_deg", "Median"), ("p90_deg", "90th percentile"), ("p99_deg", "99th percentile"))


def draw_panels(axes, runs):
    """The README's panels h-j: one per statistic, colour = core, solid rho / dashed sigma updates."""
    for ax, (stat, title) in zip(axes, STATS):
        for run, col in zip(runs, COLOURS):
            for upd, ls in (("rho", "-"), ("sigma", "--")):
                st = [s for s in run["steps"] if s["update"] == upd]
                ax.plot([s["n"] for s in st], [max(s[stat], FLOOR) for s in st], ls, color=col, lw=1.6, marker="o",
                        ms=4, markerfacecolor=col if upd == "rho" else "white", markeredgewidth=1.2)
        ax.axvspan(0.5, 1.5, color=GRID, zorder=0, lw=0)
        ax.text(1, 0.03, "default\n(passes 2)", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=8.6, color=MUTED)
        ax.axhline(1, color="#9a9890", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(FLOOR * 0.7, 60)
        nmax = max(s["n"] for r in runs for s in r["steps"])
        ax.set_xticks(range(1, nmax + 1))
        ax.set_xlim(0.5, nmax + 0.5)
        ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_title(title, fontsize=10.9, loc="left", pad=4)
        ax.set_xlabel("Update n (n-th ρ pass, n-th σ pass)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Angle the update moves\nthe direction (°)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("run")
    q.add_argument("--dataset", help="a key of datasets.toml")
    q.add_argument("--core-name", default="convergence", help="which of the dataset's cores (default: convergence)")
    q.add_argument("--centre", help="z,y,x instead of the dataset's core")
    q.add_argument("--data", action="append", help="KEY=PATH (repeatable)")
    q.add_argument("--synthetic", action="store_true", help="a synthetic phantom instead of data")
    q.add_argument("--quick", action="store_true", help="synthetic, core 32, context 64, 3 iterations, rho_max 8, noise window 64")
    q.add_argument("--name")
    q.add_argument("--out", required=True, help="output folder")
    q.add_argument("--core", type=int, help="core side (default 128)")
    q.add_argument("--context", type=int, help="voxels of image around the core (default 192)")
    q.add_argument("--iterations", type=int, help="default 6")
    q.add_argument("--sigma-rule", default="select", choices=("select", "integrate"),
                   help="select (default): the rule the README measured (0.6.0); integrate: 0.7.0's default")
    q.add_argument("--rho-max", type=float)
    q.add_argument("--noise-window", type=float)
    C.add_backend_args(q)
    q.set_defaults(func=cmd_run)
    q = sub.add_parser("summary")
    q.add_argument("jsons", nargs="+")
    q.set_defaults(func=cmd_summary)
    q = sub.add_parser("plot")
    q.add_argument("jsons", nargs="+")
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_plot)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
