"""The README's five-dataset example: the table (noise share, rho, sigma, share at rho_max) and figure a-j.

Each core is 128^3, computed inside a tile with the package halo (166 voxels at the defaults) of real
image around it; default settings (0.7.0: sigma integrated). Per core the JSON records the 5-95%
range of the noise share, the median and 10-90% range of rho, the median of sigma, the share of
voxels at rho_max and the core means of sigma and rho (the fixed scales of column f); the NPZ keeps
the centre (z, y) plane of each map for the figure.

    run    compute the cores (about 1 min per core on an RTX A6000; 460^3 tiles, about 9 GB)
    table  the README table from the JSONs
    plot   the README figure (a-g from the NPZs; h-j from convergence.py's JSONs when given)

Reproduce the README:

    python validation/datasets.py run --out runs/datasets \
        --data s2146_cortex_20um=/path/... --data s2146_deep_20um=/path/... --data macaque_7um=/path/... \
        --data mouse_1p7um=/path/... --data i74_0p85um=/path/...
    python validation/datasets.py table runs/datasets
    python validation/datasets.py plot runs/datasets --convergence runs/convergence --out runs/local_noise.png

The README's own JSONs are in validation/reference/datasets/ (the NPZ slices are not distributed):

    python validation/datasets.py table validation/reference/datasets

The noise layer: the README run drew one noise array per tile (adaptiveST 0.7.0). Since the noise
is drawn by position in the volume (this branch), `adaptive_structure_tensor` passes each tile's
origin; `--positioned-noise` does the same here. Without it this script reproduces 0.7.0's numbers.

Smoke test without data (a synthetic stand-in volume, CPU, reduced settings; not the README's):

    python validation/datasets.py run --quick --cpu --out /tmp/datasets_quick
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

KEYS = ("s2146_cortex_20um", "s2146_deep_20um", "macaque_7um", "mouse_1p7um", "i74_0p85um")
SHORT = {"s2146_cortex_20um": "S-21-46 20 µm, cortex", "s2146_deep_20um": "S-21-46 20 µm, deep brain",
         "macaque_7um": "Macaque 7 µm", "mouse_1p7um": "Mouse 1.7 µm", "i74_0p85um": "I74 0.85 µm"}
ROW_LABEL = {"s2146_cortex_20um": "S-21-46  20 µm\ncortex, grey/white", "s2146_deep_20um": "S-21-46  20 µm\ndeep brain",
             "macaque_7um": "Macaque  7 µm\nsubthalamic region", "mouse_1p7um": "Mouse  1.7 µm\nsubthalamic region",
             "i74_0p85um": "I74  0.85 µm", "synthetic": "synthetic"}


def synthetic_volume(n, seed=0):
    """A stand-in: thin fibres in light noise in one half, thick fibres in heavy noise in the other."""
    rng = np.random.default_rng(seed)
    _, a1, a2 = C.random_frame(rng)
    _, b1, b2 = C.random_frame(rng)
    v = C.line_pair_phantom(n, 2.0, a1, a2, rng.uniform(0, 1, 2), np)
    w = C.line_pair_phantom(n, 5.0, b1, b2, rng.uniform(0, 1, 2), np)
    half = np.arange(n)[None, None, :] >= n // 2
    noise = np.where(half, 1.0, 0.2).astype(np.float32)
    return np.where(half, w, v) + noise * rng.standard_normal((n, n, n)).astype(np.float32)


def cmd_run(args):
    import adaptivest as ast
    from adaptivest.adaptive import _free, adaptive_tensor_block

    xp, gf = C.setup_backend(args)
    kw = {}
    if args.quick:
        args.core = args.core or 32
        kw = dict(rho_max=8.0, noise_window=64.0)
    if args.rho_max:
        kw["rho_max"] = args.rho_max
    if args.noise_window:
        kw["noise_window"] = args.noise_window
    sc = ast.AdaptiveScales(**kw)
    core_n = args.core or 128
    H = sc.halo()
    n = core_n + 2 * H
    core = (slice(H, H + core_n),) * 3
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = C.load_datasets()
    paths = C.parse_data_args(args.data)
    if args.quick or args.synthetic:
        jobs = [("synthetic", None)]
    else:
        jobs = [(k, paths[k]) for k in (args.only or KEYS) if k in paths]
        missing = [k for k in (args.only or KEYS) if k not in paths]
        if missing:
            C.log("no --data for", ", ".join(missing), "- skipped")
    C.log(C.versions(), "device", C.device_name(xp), "settings", sc.as_dict(), "halo", H, "tile", n)
    for key, path in jobs:
        t = time.time()
        if key == "synthetic":
            tile_h, start, um, centre = synthetic_volume(n), (0, 0, 0), 1.0, (n // 2,) * 3
        else:
            src = C.open_dataset(key, path, cfg)
            centre = tuple(cfg[key]["cores"][args.core_name])
            tile_h, start = src.cube(centre, n)
            um = cfg[key]["voxel_um"]
        tile = xp.asarray(tile_h)
        maps = {}
        origin = tuple(int(s) for s in start) if args.positioned_noise else None
        S = adaptive_tensor_block(tile, sc, gaussian_filter=gf, tensor_dtype=xp.float32, xp=xp, maps=maps,
                                  margin=H, origin=origin)
        S = C.to_host(S[(slice(None),) + core])
        mp = {k: C.to_host(maps[k][core]) for k in ("sigma", "rho", "noise")}
        del maps, tile
        _free(xp)
        s_bar, r_bar = float(np.nanmean(mp["sigma"])), float(np.nanmean(mp["rho"]))
        Sf = ast.structure_tensor(tile_h, sigma=s_bar, rho=r_bar, gpu=xp is not np)[(slice(None),) + core]
        e, ef = ast.eigen(S), ast.eigen(Sf)
        c = core_n // 2
        np.savez_compressed(out / f"{key}.npz", image=tile_h[core][:, :, c], sigma=mp["sigma"][:, :, c],
                            rho=mp["rho"][:, :, c], noise=mp["noise"][:, :, c], dir=e["direction"][:, :, :, c],
                            dir_fixed=ef["direction"][:, :, :, c])
        st = dict(key=key, um=um, centre=list(centre), sigma_mean=s_bar, rho_mean=r_bar,
                  noise_p5=float(np.nanpercentile(mp["noise"], 5)), noise_p95=float(np.nanpercentile(mp["noise"], 95)),
                  rho_median=float(np.nanmedian(mp["rho"])), rho_p10=float(np.nanpercentile(mp["rho"], 10)),
                  rho_p90=float(np.nanpercentile(mp["rho"], 90)), sigma_median=float(np.nanmedian(mp["sigma"])),
                  sigma_max_slice=float(np.nanmax(mp["sigma"][:, :, c])),
                  rho_at_max=float(np.nanmean(mp["rho"] >= sc.rho_max * 0.999)),
                  seconds=round(time.time() - t), adaptivest=ast.__version__, settings=sc.as_dict(),
                  core=core_n, halo=H, positioned_noise=bool(args.positioned_noise), device=C.device_name(xp))
        C.write_json(out / f"{key}.json", st)
        C.log(key, json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in st.items()
                               if k not in ("settings", "centre", "device")}))
        del S, Sf
        _free(xp)


def load_stats(folder):
    folder = Path(folder)
    out = []
    for k in KEYS + ("synthetic",):
        p = folder / f"{k}.json"
        if p.exists():
            out.append(json.load(open(p)))
    return out


def cmd_table(args):
    rows = load_stats(args.folder)
    print("| | noise share (5–95%) | ρ median (10–90%) | σ median | at `rho_max` |")
    print("|---|---|---|---|---|")
    for st in rows:
        print(f"| {SHORT.get(st['key'], st['key'])} | {st['noise_p5']:.2f}–{st['noise_p95']:.2f} | "
              f"{st['rho_median']:.1f} ({st['rho_p10']:.1f}–{st['rho_p90']:.1f}) | {st['sigma_median']:.2f} | "
              f"{100 * st['rho_at_max']:.0f}% |")
    print()
    for st in rows:
        extra = f", sigma max on the centre plane {st['sigma_max_slice']:.1f}" if "sigma_max_slice" in st else ""
        npz = Path(args.folder) / f"{st['key']}.npz"
        if "sigma_max_slice" not in st and npz.exists():
            extra = f", sigma max on the centre plane {float(np.nanmax(np.load(npz)['sigma'])):.1f}"
        print(f"{st['key']}: core means sigma {st['sigma_mean']:.2f}, rho {st['rho_mean']:.1f} (column f){extra}; "
              f"adaptiveST {st['adaptivest']}, {st['seconds']} s")


def cmd_plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import convergence as CV
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    import adaptivest as ast

    folder = Path(args.folder)
    rows = [st for st in load_stats(folder) if (folder / f"{st['key']}.npz").exists()]
    if not rows:
        sys.exit(f"no NPZ slices in {folder}: run `datasets.py run` first (the reference folder has JSONs only)")
    conv = []
    if args.convergence:
        conv = CV.load_runs(sorted(str(p) for p in Path(args.convergence).glob("*.json")))
    MUTED = "#52514e"
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": "#0b0b0b", "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.linewidth": 0.7})
    W, ML, S, G, TT, CB, GL, CH, CB2, CL, CG = 14.0, 0.78, 1.78, 0.09, 0.62, 0.78, 0.5, 2.5, 0.62, 1.06, 0.62
    NR, NC = len(rows), 7
    GH = NR * S + (NR - 1) * G
    H = TT + GH + CB + ((GL + CH + CB2) if conv else 0.3)
    fig = plt.figure(figsize=(W, H))

    def X(x):
        return x / W

    def Y(y):
        return 1 - y / H

    cols = ["Image", "Noise share of\nσ 0.5 gradient power", "Integration scale ρ", "Derivative scale σ",
            "DEC, adaptive", "DEC, fixed σ and ρ", "DEC × intensity,\nadaptive"]
    ims, grid = {}, np.empty((NR, NC), dtype=object)
    for r, st in enumerate(rows):
        d = np.load(folder / f"{st['key']}.npz")
        img = d["image"]
        lo, hi = np.percentile(img, [1, 99])
        g = np.clip((img - lo) / (hi - lo + 1e-9), 0, 1)
        panels = [(g, dict(cmap="gray", vmin=0, vmax=1)), (d["noise"], dict(cmap="magma", vmin=0, vmax=1)),
                  (d["rho"], dict(cmap="viridis", vmin=1.4, vmax=16)), (d["sigma"], dict(cmap="cividis", vmin=0.5, vmax=3.5)),
                  (ast.dec(d["dir"]), {}), (ast.dec(d["dir_fixed"]), {}), (ast.dec(d["dir"], weight=g), {})]
        for c, (a, kw) in enumerate(panels):
            x0, y0 = ML + c * (S + G), TT + r * (S + G)
            ax = fig.add_axes([X(x0), Y(y0 + S), X(S), S / H])
            grid[r, c] = ax
            im = ax.imshow(a, origin="lower", interpolation="nearest", **kw)
            if c in (1, 2, 3):
                ims[c] = im
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(cols[c], fontsize=10.9, loc="left", pad=4)
                fig.text(X(x0), Y(0.06), "abcdefg"[c], fontsize=14.9, fontweight="bold", va="top", ha="left")
        grid[r, 0].set_ylabel(ROW_LABEL.get(st["key"], st["key"]), fontsize=10.9, labelpad=6)
        bar_um = {20.0: 500, 7.0: 200, 1.708: 50, 0.85: 25}.get(st["um"])
        if bar_um:
            L = bar_um / st["um"]
            grid[r, 0].plot([8, 8 + L], [10, 10], color="white", lw=2.5)
            grid[r, 0].text(8, 16, f"{bar_um} µm", color="white", fontsize=9.2, fontweight="bold",
                            bbox=dict(facecolor="black", alpha=0.55, lw=0, pad=1.5))
        n = img.shape[0]
        grid[r, 5].text(n - 3, 4, f"σ {st['sigma_mean']:.2f}  ρ {st['rho_mean']:.1f}", color="white", fontsize=8.6,
                        ha="right", va="bottom", bbox=dict(facecolor="black", alpha=0.55, lw=0, pad=1.5))
    for c, lab in ((1, "Noise share"), (2, "ρ (voxels)"), (3, "σ (voxels)")):
        x0 = ML + c * (S + G)
        cax = fig.add_axes([X(x0 + 0.12 * S), Y(TT + GH + 0.31), X(0.76 * S), 0.11 / H])
        cb = fig.colorbar(ims[c], cax=cax, orientation="horizontal")
        cb.set_label(lab, fontsize=9.8)
        cb.outline.set_linewidth(0.5)
        cax.tick_params(labelsize=9.2, width=0.5, length=2)
    fig.text(X(ML + 4 * (S + G)), Y(TT + GH + 0.26), "DEC: R = x, G = y, B = z (direction × intensity in g)",
             fontsize=9.8, va="center", color=MUTED)
    if conv:
        ytop = TT + GH + CB + GL
        cw = (W - 0.2 - CL - 2 * CG) / 3
        caxes = []
        for i in range(3):
            x0 = CL + i * (cw + CG)
            caxes.append(fig.add_axes([X(x0), Y(ytop + CH), X(cw), CH / H]))
            fig.text(X(x0 - (0.72 if i == 0 else 0.55)), Y(ytop - 0.02), "hij"[i], fontsize=15, fontweight="bold",
                     va="bottom", ha="left")
        CV.draw_panels(caxes, conv)
        for ax in caxes[1:]:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        handles = [Line2D([], [], color=c, lw=1.6, label=r["label"]) for r, c in zip(conv, CV.COLOURS)]
        handles += [Line2D([], [], color=MUTED, lw=1.6, marker="o", ms=4, label="ρ update"),
                    Line2D([], [], color=MUTED, lw=1.6, ls="--", marker="o", ms=4, markerfacecolor="white", label="σ update")]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, Y(ytop - GL / 2 - 0.08)), ncol=len(handles) + 1,
                   frameon=False, fontsize=9.8, handlelength=2.2, columnspacing=1.4)
        rules = {r["settings"].get("sigma_rule", "select") for r in conv}
        fig.text(X(W - 0.2), Y(ytop - GL / 2 - 0.08), f"adaptiveST {conv[0]['adaptivest']} (σ {'/'.join(rules)}), "
                 f"{conv[0]['core']}³ cores", fontsize=9.2, color=MUTED, ha="right", va="center")
    fig.savefig(args.out, dpi=150)
    C.log("written", args.out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("run")
    q.add_argument("--data", action="append", help="KEY=PATH (repeatable); keys as in datasets.toml")
    q.add_argument("--only", nargs="+", choices=KEYS)
    q.add_argument("--core-name", default="example")
    q.add_argument("--out", required=True)
    q.add_argument("--core", type=int, help="core side (default 128)")
    q.add_argument("--rho-max", type=float)
    q.add_argument("--noise-window", type=float)
    q.add_argument("--positioned-noise", action="store_true", help="draw the noise layer by position, as this branch's API does")
    q.add_argument("--synthetic", action="store_true", help="a synthetic stand-in volume instead of data")
    q.add_argument("--quick", action="store_true", help="synthetic, core 32, rho_max 8, noise window 64")
    C.add_backend_args(q)
    q.set_defaults(func=cmd_run)
    q = sub.add_parser("table")
    q.add_argument("folder")
    q.set_defaults(func=cmd_table)
    q = sub.add_parser("plot")
    q.add_argument("folder")
    q.add_argument("--convergence", help="folder of convergence.py JSONs (panels h-j)")
    q.add_argument("--out", required=True)
    q.set_defaults(func=cmd_plot)
    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
